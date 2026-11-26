"""Roofs from the LiDAR grid: which footprints are buildings, where they
stand, what the footprint file missed, and each building's shape.

The footprint layer gives outlines; the December 2024 LiDAR gives what stands
there now. Five steps, each usable on its own and each switched by an option
of build() (OPTIONS):

1. roof_layers      the roof mask and the roof surface of the grid, cell by
                    cell: the highest return, or the lowest class-1 return
                    where bare branches hang over the roof.
2. roof_evidence,   keep or drop: a footprint with no roof evidence under it is
   roofed_part      no building (a demolished block, a slab, a car park), and
                    of a footprint that is only partly roof the building is
                    the roofed part.
3. snap_offsets,    each structure (touching footprints move as one) is moved
   snapped          onto its roof, within a limit per footprint source.
4. missed_roofs     roofs no footprint covers become buildings of source
                    "lidar", with square corners; bridge decks, vehicles,
                    hedges and tree crowns are left out.
5. shape_building   a building becomes a few prisms {"polys", "h", "z0",
                    "kind"}: "body" and "block" carry the walls, "roof" is
                    one tier of a pitched roof starting at the eaves, "gable"
                    the wall slab at a gable end ("spire": see "shapes").

build() runs them for a list of footprints; for_area(cfg) reads an area's
files and calls it. Everything is in local metres (projection.LocalFrame) on
the LiDAR lattice of pixelmedia.lidar: [row, col], row 0 at the north edge,
origin = (west edge, north edge).

Between steps 4 and 5 build() settles what each building stands on (the
scene's ground is flat; heights are metres above the building's base). By
default that is the low side of its site. Options of build() change it and
the outlines (all off by default; an area switches them on under "roofs" in
its config):
- "base": "visible_walls"  the base rises to the ground at the walls the
                    camera sees (wall_ground), so those walls stand at their
                    own height and not at the fall of the site.
- "shared_base"     buildings that share a wall under one level roof stand
                    on one base (adjoining, level_groups), and an added
                    building on the base of the footprint building it
                    stands against.
- "straight_added", "straight_levels"  outlines traced from the grid's cells
                    (added buildings; the segments of a roof inside a
                    building) get straight walls (straight_walls) instead of
                    the cells' steps.
- "pitched_groups"  a pitched roof that meets a flat one without a step (a
                    pavilion's pyramid, a gabled wing) is a pitched roof of
                    its own, not a part of the flat roof.
- "shapes"          reviewed shapes: a round plan for a tank or a dome
                    (round_plan), prisms for a steeple up to its peak
                    (with_spire: its tower as blocks from the ground, what
                    tapers above as parts of kind "spire").

Two more sources say what the LiDAR cannot, when build() is given them:
the land cover (a tree mapped as canopy where the LiDAR has something solid
and rough: roof_evidence, shape_building) and the NDVI of the winter photo
(`ndvi`: an evergreen that passes for a shed, what is left of a crown on a
roof, and whether a roof without a footprint was there when the photo was
taken: missed_roofs, shape_building, new_since_photo).

How a scene uses the parts (scripts/05_build_scene.py writes them as
buildings {"id", "h", "polys", "color", "z0"?, "facade"?}):
- "body", "block": the building's wall colour and its facade. "z0" is 0 for
  all bodies and most blocks (written only when not 0).
- "spire": the building's wall colour, plain like a gable slab: the prisms
  of a reviewed spire where it tapers, each on the one below. The tower
  under them is a "block" from the ground like any other, with the facade.
- "gable": the building's wall colour, without the facade: every slab is
  half a metre high, and the facade's cornice band at each part's own top
  would stripe the gable.
- "roof": no facade; "color" = riser_color(mean colour of the photo inside
  the part's own polygons), so that its sides read as roof under the
  renderer's lights. The top wears the photo like any roof.
- A building flagged "new_since_photo" is probably not in the photo: the
  scene builder gives all its parts a flat "roof_rgb", toned by height
  where the roof is built of tiers (darker at the eaves, lighter at the
  ridge, the more so the more the roof rises: roof_tones in
  scripts/05_build_scene.py), and each tier riser_color of what its top
  wears.
  The flag is a guess (see ADD_NEW_FREE_M2); a flat roof for every building
  of source "lidar" is the choice that cannot put an empty lot on a roof.

Thresholds are constants with the measurement behind them; they were chosen
on Media Borough's data (2,910 footprints, 0.5 m cells, about 20 returns per
m2, leaf-off). Scratch code and pictures of that work are in
output/media_borough/audit/phaseB/roofs/.
"""

from __future__ import annotations

import numpy as np

from . import lidar

# ---------------------------------------------------------------- step 1: roof mask and roof surface
#
# The registration audit's rule (output/media_borough/audit/scripts/a02_roofmask.py), on 0.5 m cells.
MIN_ROOF_HEIGHT_M = 2.0     # above the filled ground: over cars, hedges, fences
MAX_PLANE_RESID_M = 0.15    # RMS residual of the plane through a cell's 3 x 3 neighbourhood
MIN_ROOF_PIECE_M2 = 6.0     # smaller connected pieces of the mask are dropped


def _dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Binary dilation by a (2r + 1) square."""
    out = mask
    for _ in range(r):
        p = np.pad(out, 1)
        acc = np.zeros_like(out)
        for i in range(3):
            for j in range(3):
                acc |= p[i:i + out.shape[0], j:j + out.shape[1]]
        out = acc
    return out


def _erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return ~_dilate(~mask, r)


def _closed_cells(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """A cell mask with its slots and holes of up to 2 r cells' width filled: closed by a
    (2r + 1) square. On the grid's own cells this moves no straight edge, whatever its
    direction, and leaves every corner as it is."""
    pad = 2 * r + 1
    m = np.pad(np.asarray(mask, dtype=bool), pad)
    return _erode(_dilate(m, r), r)[pad:-pad, pad:-pad]


def plane_fit(z: np.ndarray):
    """The least-squares plane through each cell's 3 x 3 neighbourhood.

    Returns (d_col, d_row, resid), float32 arrays of z's shape: the plane's
    rise per cell toward higher columns (east) and toward higher rows
    (south), and the RMS residual of the nine cells about it. All three are
    NaN where any of the nine cells is NaN or off the grid. A flat or evenly
    sloping roof leaves a few centimetres of residual; a bare tree crown
    decimetres to metres."""
    z = np.asarray(z, dtype=np.float32)
    H, W = z.shape
    p = np.pad(z, 1, constant_values=np.nan)
    n = [[p[i:i + H, j:j + W] for j in range(3)] for i in range(3)]
    mean = np.zeros((H, W), np.float32)
    for i in range(3):
        for j in range(3):
            mean += n[i][j]
    mean /= 9.0
    d_col = (n[0][2] + n[1][2] + n[2][2] - n[0][0] - n[1][0] - n[2][0]) / 6.0
    d_row = (n[2][0] + n[2][1] + n[2][2] - n[0][0] - n[0][1] - n[0][2]) / 6.0
    ss = np.zeros((H, W), np.float32)
    for i in range(3):
        for j in range(3):
            r = n[i][j] - mean
            if j != 1:
                r = r - d_col * (j - 1)
            if i != 1:
                r = r - d_row * (i - 1)
            ss += r * r
    return d_col, d_row, np.sqrt(ss / 9.0)


# Where a cell is on the roof mask but its own 3 x 3 neighbourhood is not a plane (a ridge, a roof
# edge, a step between two roofs, the rim of a tree crown), the return that continues a smooth
# neighbour within this many metres is the roof's. One cell of a 56-degree roof rises 0.75 m.
NEIGHBOUR_TOL_M = 0.75

# A cell whose highest return is this far above its lowest class-1 return holds two things
THICK_M = 2.0

# What the roof surface of a cell was taken from (roof_layers "source")
SRC_NONE, SRC_TOP, SRC_LOW, SRC_TOP_EDGE, SRC_LOW_EDGE, SRC_ROUGH = 0, 1, 2, 3, 4, 5


def roof_layers(dsm: np.ndarray, low: np.ndarray, ground: np.ndarray, res: float = lidar.RES_M, *,
                filled: np.ndarray | None = None, min_height_m: float = MIN_ROOF_HEIGHT_M,
                max_resid_m: float = MAX_PLANE_RESID_M, min_piece_m2: float = MIN_ROOF_PIECE_M2) -> dict:
    """The roof mask and the roof surface of a LiDAR grid, from the heights alone (no footprints).

    dsm, low, ground: float32 [row, col] grids of one lattice (lidar.load_layers: the highest
    return, the lowest class-1 return and the lowest ground return, NaN where a cell has none).
    filled: lidar.filled_ground(ground), computed here when not given.

    A cell is *elevated* on a surface when it has no ground return and the surface is at least
    `min_height_m` above the filled ground; it is *smooth* when the plane through its 3 x 3
    neighbourhood leaves an RMS residual under `max_resid_m` (plane_fit). The mask is the audit's
    (a02_roofmask.py): elevated cells that are smooth or adjoin a smooth elevated cell, on the
    highest return or on the lowest class-1 return (a roof under bare branches), without
    connected pieces under `min_piece_m2`.

    The roof surface is decided cell by cell ("source"):
      SRC_TOP       smooth on the highest return: the highest return
      SRC_LOW       smooth on the lowest return, and the highest return is either not smooth
                    (bare branches hang over the cell or a neighbour) or smooth but more than
                    THICK_M above it (the flat top of a dense crown): the lowest return
      SRC_TOP_EDGE  on the mask, smooth on neither (a ridge, a roof edge, a step): the highest
                    return, because it continues a smooth neighbour within NEIGHBOUR_TOL_M
      SRC_LOW_EDGE  the same, where only the lowest return continues a smooth neighbour (the rim
                    of a crown, a wire, the edge of a chimney)
      SRC_ROUGH     solid but not smooth: no ground return and the lowest return at least
                    `min_height_m` up, on the mask or off it (rough roofs, roof equipment, decks
                    with cars, steeples; also a crown so dense that no pulse reached the roof).
                    The lowest return: on a solid object it is the object, under branches it is
                    the roof or the lowest branch
      SRC_NONE      anything else: no roof surface (NaN)
    The lowest return is not a drop-in replacement for the highest: at the edge of a tower, a
    parapet or a dormer it is the roof beside it. That is why it is used only where it is smooth
    or where the highest return has nothing to do with the roof around it.

    Returns {"roof": bool mask, "surface": float32 NAVD88 m (NaN off the surface), "source":
    uint8 codes, "smooth_top": bool, "smooth_low": bool, "empty": bool, cells without any return
    (dark roofs and solar panels swallow the pulse; so does water), "thick": bool, cells whose
    highest return is more than THICK_M above their lowest (two things in one cell: branches over
    a roof, the edge of a wall), "top": the highest return (the `dsm` given, not a copy),
    "filled": the filled ground, "res"}."""
    from rasterio.features import sieve

    dsm = np.asarray(dsm, dtype=np.float32)
    low = np.asarray(low, dtype=np.float32)
    ground = np.asarray(ground, dtype=np.float32)
    if not (dsm.shape == low.shape == ground.shape and dsm.ndim == 2):
        raise ValueError(f"dsm, low and ground must be 2-D grids of one shape, got {dsm.shape}, {low.shape}, "
                         f"{ground.shape}")
    G = lidar.filled_ground(ground, res) if filled is None else np.asarray(filled, dtype=np.float32)
    if G.shape != dsm.shape:
        raise ValueError(f"filled ground has shape {G.shape}, the grids {dsm.shape}")
    nog = np.isnan(ground)
    with np.errstate(invalid="ignore"):
        elev_top = nog & (dsm - G >= min_height_m)
        elev_low = nog & (low - G >= min_height_m)
        smooth_top = elev_top & (plane_fit(dsm)[2] < max_resid_m)
        smooth_low = elev_low & (plane_fit(low)[2] < max_resid_m)
    member = (elev_top & _dilate(smooth_top)) | (elev_low & _dilate(smooth_low))
    min_cells = max(int(round(min_piece_m2 / (res * res))), 1)
    roof = sieve(member.astype(np.uint8), size=min_cells, connectivity=8).astype(bool) & member
    del member

    with np.errstate(invalid="ignore"):
        thick = dsm - low > THICK_M
    surface = np.full(dsm.shape, np.nan, dtype=np.float32)
    source = np.zeros(dsm.shape, dtype=np.uint8)
    surface[smooth_top] = dsm[smooth_top]
    source[smooth_top] = SRC_TOP
    # Smooth on the lowest return: the roof, where the highest return is not smooth (branches) or
    # is smooth too but far above it (the flat top of a dense crown, an awning over a lower roof)
    sel = smooth_low & (~smooth_top | thick)
    surface[sel] = low[sel]
    source[sel] = SRC_LOW
    # Cells on the mask that are smooth on neither surface: which return continues a smooth neighbour?
    rr, cc = np.nonzero(roof & ~smooth_top & ~smooth_low)
    if rr.size:
        padded = np.pad(surface, 1, constant_values=np.nan)
        d, lo = dsm[rr, cc], low[rr, cc]
        best_top = np.full(rr.size, np.inf, dtype=np.float32)
        best_low = np.full(rr.size, np.inf, dtype=np.float32)
        for i in range(3):
            for j in range(3):
                if i == 1 and j == 1:
                    continue
                nb = padded[rr + i, cc + j]
                with np.errstate(invalid="ignore"):
                    best_top = np.fmin(best_top, np.abs(nb - d))
                    best_low = np.fmin(best_low, np.abs(nb - lo))
        top_ok = best_top <= NEIGHBOUR_TOL_M
        low_ok = ~top_ok & (best_low <= NEIGHBOUR_TOL_M)
        surface[rr[top_ok], cc[top_ok]] = d[top_ok]
        source[rr[top_ok], cc[top_ok]] = SRC_TOP_EDGE
        surface[rr[low_ok], cc[low_ok]] = lo[low_ok]
        source[rr[low_ok], cc[low_ok]] = SRC_LOW_EDGE
    rough = (source == SRC_NONE) & elev_low
    surface[rough] = low[rough]
    source[rough] = SRC_ROUGH
    return {"roof": roof, "surface": surface, "source": source, "smooth_top": smooth_top, "smooth_low": smooth_low,
            "empty": np.isnan(dsm), "thick": thick, "top": dsm, "filled": G, "res": float(res)}


# ---------------------------------------------------------------- small raster and geometry tools


def _transform(origin, res):
    from rasterio.transform import Affine

    return Affine(res, 0, origin[0], 0, -res, origin[1])


def _cells(bounds, origin, res, shape, pad: int = 0):
    """(r0, r1, c0, c1): the cells of a grid that a local bounding box (minx, miny, maxx, maxy)
    touches, grown by `pad` cells and clipped to the grid. A box that lies off the grid gives an
    empty window (r1 == r0 or c1 == c0), never one that ends before it starts."""
    minx, miny, maxx, maxy = bounds
    c0 = min(max(int(np.floor((minx - origin[0]) / res)) - pad, 0), shape[1])
    c1 = max(min(int(np.ceil((maxx - origin[0]) / res)) + pad, shape[1]), c0)
    r0 = min(max(int(np.floor((origin[1] - maxy) / res)) - pad, 0), shape[0])
    r1 = max(min(int(np.ceil((origin[1] - miny) / res)) + pad, shape[0]), r0)
    return r0, r1, c0, c1


def _inside(geom, win_origin, res, shape, all_touched: bool = False) -> np.ndarray:
    """Cells of a window whose centre lies inside a geometry (bool)."""
    from rasterio.features import rasterize

    if geom is None or geom.is_empty or shape[0] <= 0 or shape[1] <= 0:
        return np.zeros(shape, dtype=bool)
    return rasterize([(geom, 1)], out_shape=shape, transform=_transform(win_origin, res), fill=0, dtype="uint8",
                     all_touched=all_touched).astype(bool)


def _label(mask: np.ndarray, connectivity: int = 8):
    """Connected regions of a boolean array: (labels int32 with 0 outside, count). Labels run
    1..count in the order rasterio finds the regions: the same for the same array every time,
    but not the order of the regions' first cells."""
    from rasterio.features import rasterize, shapes

    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32), 0
    geoms = [g for g, _ in shapes(mask.astype(np.uint8), mask=mask, connectivity=connectivity)]
    labels = rasterize([(g, i + 1) for i, g in enumerate(geoms)], out_shape=mask.shape, fill=0, dtype="int32")
    return np.where(mask, labels, 0).astype(np.int32), len(geoms)


def _mask_polygons(mask: np.ndarray, win_origin, res, connectivity: int = 8) -> list:
    """The connected regions of a boolean window as shapely polygons in local metres (cell
    outlines, holes kept), in rasterio's order."""
    from rasterio.features import shapes
    from shapely.geometry import shape as to_shape

    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    return [to_shape(g) for g, _ in shapes(mask.astype(np.uint8), mask=mask, transform=_transform(win_origin, res),
                                           connectivity=connectivity)]


# ---------------------------------------------------------------- step 3: snap footprints onto their roofs
#
# The audit's matched filter (a03_footprints.py, per_structure): +1 for roof inside the outline,
# -1 for roof in a band around it, so that an outline smaller or larger than its roof is centred
# on it and does not slide along a neighbour.
SNAP_RING_M = 2.5           # width of the band around the outline that counts against a shift
SNAP_TOUCH_M = 0.3          # outlines this close belong to one structure
# How far a structure may move, by the source of its outline. Microsoft's outlines sit within
# 1 m of their roofs for 89 % of Media's structures; of the shifts over 1 m the filter finds
# for them, most trade a porch on one side for a wing on the other (the outline is shorter than
# the roof, and neither place is better). DVRPC's are roof outlines drawn on leaning imagery:
# half are more than 1 m off, 2 % more than 3 m.
SNAP_LIMITS_M = {"microsoft": 1.0, "dvrpc": 3.0}
SNAP_DEFAULT_LIMIT_M = 1.0  # sources not named in the limits
SNAP_MIN_AREA_M2 = 20.0     # smaller structures have too few cells to place on their own
SNAP_MIN_COVER = 0.5        # share of the outline that must be roof at the new place
SNAP_MIN_MOVE_M = 0.2       # a shift of its own must be at least this long (under a screen pixel otherwise)
SNAP_MIN_GAIN = 0.02        # ... raise the score by this share of the outline's area
SNAP_MIN_COVER_GAIN = 0.01  # ... and bring this much more of the outline onto roof
# Shifts that score within this share of the best count as equally good, and the one nearest
# the regional shift is taken. An outline shorter than its roof (a house drawn without its
# porch) scores the same anywhere between the house and the porch.
SNAP_PLATEAU = 0.02
# The regional shift of a structure is the median of the shifts measured on the nearest
# structures of the same source: what the source's outlines need there as a whole (Microsoft's
# step along local n = -285 m, DVRPC's east-west trend). A median over neighbours keeps a step
# sharp where a mean would blur it.
SNAP_NEIGHBOURS = 25
SNAP_MIN_NEIGHBOURS = 8     # fewer measured structures of a source: no regional shift for it


def structure_groups(geoms, keys=None, touch_m: float = SNAP_TOUCH_M) -> list[list[int]]:
    """Group footprints into structures: lists of indexes into `geoms`, each sorted, in order of
    their first member. Two footprints belong to one structure when they come within `touch_m`
    of each other or share a key (`keys`: one hashable per footprint, None for no key; the units
    one source polygon was cut into carry the same (source, src_id))."""
    import shapely

    n = len(geoms)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    if n:
        arr = np.asarray(list(geoms), dtype=object)
        a, b = shapely.STRtree(arr).query(arr, predicate="dwithin", distance=touch_m)
        for i, j in zip(a.tolist(), b.tolist()):
            if i < j:
                join(i, j)
    if keys is not None:
        first = {}
        for i, k in enumerate(keys):
            if k is None:
                continue
            if k in first:
                join(first[k], i)
            else:
                first[k] = i
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [groups[k] for k in sorted(groups)]


def _correlate(a: np.ndarray, b: np.ndarray, m: int) -> np.ndarray:
    """S[dy + m, dx + m] = sum of a[y, x] * b[y + dy, x + dx] for |dy|, |dx| <= m (zeros outside):
    the overlap of `a` moved by dx columns east and dy rows south with `b`. By FFT, float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    H, W = a.shape
    fh, fw = H + m + 1, W + m + 1
    fh, fw = fh + fh % 2, fw + fw % 2
    c = np.fft.irfft2(np.conj(np.fft.rfft2(a, s=(fh, fw))) * np.fft.rfft2(b, s=(fh, fw)), s=(fh, fw))
    idx_y = np.arange(-m, m + 1) % fh
    idx_x = np.arange(-m, m + 1) % fw
    return c[idx_y][:, idx_x]


def _peak(S: np.ndarray, step: float, tol: float = 0.0, prefer=(0.0, 0.0), fit_radius: int = 2):
    """Where a score surface S[dy + m, dx + m] is best: (east_m, north_m, on_edge).

    Of all shifts that score within `tol` of the maximum, the one nearest `prefer` (east, north
    in metres) is taken; ties go to the first in row-major order. If it is a local maximum it
    is refined to a fraction of a step by a quadratic fitted to the (2 * fit_radius + 1)^2
    steps around it. on_edge: it lies on the rim of the surface, where the true optimum may be
    outside the search."""
    m = S.shape[0] // 2
    jj, ii = np.nonzero(S >= S.max() - max(tol, 1e-12))
    pj, pi = m - prefer[1] / step, m + prefer[0] / step
    k = int(np.argmin((jj - pj) ** 2 + (ii - pi) ** 2))
    j, i = int(jj[k]), int(ii[k])
    r = fit_radius
    if j < r or i < r or j > 2 * m - r or i > 2 * m - r:
        return (i - m) * step, -(j - m) * step, True
    if S[j, i] < S[j - 1:j + 2, i - 1:i + 2].max():
        return (i - m) * step, -(j - m) * step, False  # on the slope of a plateau: nothing to refine
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    x, y = xx.ravel().astype(float), yy.ravel().astype(float)
    A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    c, *_ = np.linalg.lstsq(A, S[j - r:j + r + 1, i - r:i + r + 1].ravel(), rcond=None)
    hess = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
    try:
        d = -np.linalg.solve(hess, c[1:3])
        ok = bool(np.all(np.linalg.eigvalsh(hess) < 0) and np.all(np.abs(d) <= 1.0))
    except np.linalg.LinAlgError:
        ok = False
    if not ok:
        d = np.zeros(2)
    return (i - m + d[0]) * step, -(j - m + d[1]) * step, False


def _at(S: np.ndarray, step: float, east: float, north: float) -> float:
    """A score surface at the step nearest a shift (clipped to the surface)."""
    m = S.shape[0] // 2
    j = int(np.clip(round(m - north / step), 0, 2 * m))
    i = int(np.clip(round(m + east / step), 0, 2 * m))
    return float(S[j, i])


def snap_offsets(geoms, roof: np.ndarray, origin, res: float = lidar.RES_M, *, sources=None, keys=None,
                 limits=None, ring_m: float = SNAP_RING_M, min_cover: float = SNAP_MIN_COVER,
                 min_move_m: float = SNAP_MIN_MOVE_M, min_gain: float = SNAP_MIN_GAIN,
                 min_cover_gain: float = SNAP_MIN_COVER_GAIN, min_area_m2: float = SNAP_MIN_AREA_M2,
                 touch_m: float = SNAP_TOUCH_M, plateau: float = SNAP_PLATEAU,
                 neighbours: int = SNAP_NEIGHBOURS) -> list[dict]:
    """The shift that puts each structure on its roof: one entry per structure
    (structure_groups(geoms, keys)), in that order.

    geoms: shapely polygons in local metres; roof: the roof mask (roof_layers) with its origin
    and cell size; sources: one name per footprint ("microsoft", "dvrpc"), looked up in `limits`
    ({source: metres}, default SNAP_LIMITS_M; other names get SNAP_DEFAULT_LIMIT_M). A structure
    of several sources takes the source that holds most of its area.

    Measurement. The outline of the whole structure is slid over the roof mask in steps of half
    a cell, scoring +1 for roof inside it and -1 for roof within `ring_m` outside it ("score");
    "cover" is the share of the outline that is roof. Its *measured* shift is the best-scoring
    one, located to a fraction of a step by a quadratic fit (the audit's estimator).

    A shift has two parts:
    - the *regional* shift: the median of the measured shifts of the `neighbours` nearest
      structures of the same source (itself included). It is applied to every structure of a
      source with at least SNAP_MIN_NEIGHBOURS measured structures; neighbours=0 turns it off.
    - the structure's *own* shift, in its place, when the evidence is clear: of the shifts
      within `plateau` of the best score the one nearest the regional shift, if it is at least
      `min_move_m` from it, inside the source's limit, leaves at least `min_cover` of the
      outline on roof, raises the score by `min_gain` and the cover by `min_cover_gain` over
      the regional shift.

    Each entry: {"members": [indexes], "east_m", "north_m": the shift to apply, "moved": it is
    not zero, "own": the structure was placed on its own evidence, "regional_east_m",
    "regional_north_m", "measured_east_m", "measured_north_m" (None when there was nothing to
    measure or the best shift lay on the rim of the search), "why": why it has no shift of its
    own ("" when it has), "source", "limit_m", "cover": before, "cover_after", "gain": score
    after minus before, "area_m2", "e", "n": a point inside the structure}."""
    import shapely

    limits = SNAP_LIMITS_M if limits is None else limits
    step = res / 2.0
    fine = np.repeat(np.repeat(np.asarray(roof, dtype=bool), 2, axis=0), 2, axis=1)
    H2, W2 = fine.shape
    reach = max([SNAP_DEFAULT_LIMIT_M, *[float(v) for v in limits.values()]])
    m = int(np.ceil(reach / step)) + 2  # two steps past the largest limit: room for the quadratic fit
    pad = m * step + ring_m + 2 * step
    out, surfaces = [], []
    for members in structure_groups(geoms, keys, touch_m):
        union = shapely.union_all([geoms[i] for i in members]) if len(members) > 1 else geoms[members[0]]
        point = None if union.is_empty else union.representative_point()
        area = float(union.area)
        source = None
        if sources is not None:
            by_source: dict[str, float] = {}
            for i in members:
                by_source[sources[i]] = by_source.get(sources[i], 0.0) + float(geoms[i].area)
            source = max(sorted(by_source), key=lambda name: by_source[name])
        limit = float(limits.get(source, SNAP_DEFAULT_LIMIT_M))
        entry = {"members": list(members), "east_m": 0.0, "north_m": 0.0, "moved": False, "own": False,
                 "regional_east_m": 0.0, "regional_north_m": 0.0, "measured_east_m": None, "measured_north_m": None,
                 "why": "", "source": source, "limit_m": limit, "cover": None, "cover_after": None, "gain": None,
                 "area_m2": round(area, 1), "e": None if point is None else round(point.x, 2),
                 "n": None if point is None else round(point.y, 2)}
        out.append(entry)
        surfaces.append(None)
        if union.is_empty or area < min_area_m2:
            entry["why"] = "too small"
            continue
        minx, miny, maxx, maxy = union.bounds
        c0 = int(np.floor((minx - pad - origin[0]) / step))
        c1 = int(np.ceil((maxx + pad - origin[0]) / step))
        r0 = int(np.floor((origin[1] - (maxy + pad)) / step))
        r1 = int(np.ceil((origin[1] - (miny - pad)) / step))
        if c0 < 0 or r0 < 0 or c1 > W2 or r1 > H2:
            entry["why"] = "at the edge of the grid"
            continue
        win_origin = (origin[0] + c0 * step, origin[1] - r0 * step)
        shape = (r1 - r0, c1 - c0)
        inside = _inside(union, win_origin, step, shape)
        n_in = int(inside.sum())
        if n_in == 0:
            entry["why"] = "too small"
            continue
        band = _inside(union.buffer(ring_m), win_origin, step, shape) & ~inside
        window = fine[r0:r1, c0:c1]
        cover = _correlate(inside, window, m) / n_in
        score = cover - _correlate(band, window, m) / n_in
        surfaces[-1] = (score, cover)
        entry["cover"] = round(float(cover[m, m]), 3)
        east, north, on_edge = _peak(score, step)
        if not on_edge and _at(cover, step, east, north) >= min_cover:
            entry["measured_east_m"], entry["measured_north_m"] = round(float(east), 3), round(float(north), 3)

    # The regional shift: the median over the nearest measured structures of the same source
    if neighbours > 0:
        for name in sorted({e["source"] for e in out}, key=str):
            same = [k for k, e in enumerate(out) if e["source"] == name and e["e"] is not None]
            measured = [k for k in same if out[k]["measured_east_m"] is not None]
            if len(measured) < SNAP_MIN_NEIGHBOURS:
                continue
            pts = np.array([[out[k]["e"], out[k]["n"]] for k in measured])
            vals = np.array([[out[k]["measured_east_m"], out[k]["measured_north_m"]] for k in measured])
            kk = min(neighbours, len(measured))
            for k in same:
                d2 = (pts[:, 0] - out[k]["e"]) ** 2 + (pts[:, 1] - out[k]["n"]) ** 2
                near = np.argpartition(d2, kk - 1)[:kk]
                med = np.median(vals[near], axis=0)
                if float(np.hypot(*med)) <= out[k]["limit_m"]:
                    out[k]["regional_east_m"], out[k]["regional_north_m"] = round(float(med[0]), 3), round(float(med[1]), 3)

    for entry, surf in zip(out, surfaces):
        re, rn = entry["regional_east_m"], entry["regional_north_m"]
        east, north = re, rn
        if surf is not None:
            score, cover = surf
            base_score, base_cover = _at(score, step, re, rn), _at(cover, step, re, rn)
            oe, on, on_edge = _peak(score, step, plateau, prefer=(re, rn))
            new_score, new_cover = _at(score, step, oe, on), _at(cover, step, oe, on)
            if on_edge or float(np.hypot(oe, on)) > entry["limit_m"]:
                entry["why"] = "best shift is beyond the limit"
            elif float(np.hypot(oe - re, on - rn)) < min_move_m:
                entry["why"] = "in place"
            elif new_cover < min_cover:
                entry["why"] = "too little roof under it"
            elif new_score - base_score < min_gain or new_cover - base_cover < min_cover_gain:
                entry["why"] = "gain not clear"
            else:
                east, north, entry["own"] = float(oe), float(on), True
            entry["cover_after"] = round(_at(cover, step, east, north), 3)
            entry["gain"] = round(_at(score, step, east, north) - float(score[m, m]), 4)
        entry["east_m"], entry["north_m"] = round(float(east), 3), round(float(north), 3)
        entry["moved"] = bool(east or north)
    return out


def snapped(geoms, offsets) -> list:
    """The footprints moved by their structure's shift (snap_offsets): new geometries, in the
    order of `geoms`. Footprints of structures that stay are returned as they are."""
    from shapely.affinity import translate

    out = list(geoms)
    for entry in offsets:
        if entry["moved"]:
            for i in entry["members"]:
                out[i] = translate(geoms[i], entry["east_m"], entry["north_m"])
    return out


# ---------------------------------------------------------------- step 5: the shape of one building
#
# A building becomes a few prisms {"polys", "h", "z0", "kind"}:
#   body   the walls of one roof segment, from the ground to its eaves (or to the roof, if flat)
#   block  the same for a segment that stands at least SHAPE_BLOCK_M above a segment it touches
#          (a tower, a taller wing, a penthouse, a steeple)
#   roof   one tier of a pitched roof, from the tier below (or the eaves) up to its own height,
#          nested inside the tier below
# Bodies and blocks start at the ground (z0 = 0) and carry the facade; roof tiers carry none and
# take the roof's colour.
SHAPE_JUMP_M = 1.0          # neighbouring cells further apart in height are divided by a wall (a 63-degree slope)
SHAPE_MIN_SEGMENT_M2 = 3.0  # smaller roof segments (chimneys, dormer cheeks, rim cells) join their neighbour
SHAPE_FLAT_SLOPE = 0.2      # rise per metre below which a roof plane is flat (11 degrees)
SHAPE_MIN_FLAT_M2 = 4.0     # a flat plane this large is levelled to one height
SHAPE_EAVE_PCT = 10         # the eaves of a pitched segment: this percentile of its cells' heights. The
                            # rim of a roof is its lowest tenth or more (12 % of an 8 x 10 m gable's cells
                            # are its two eave rows), and the 5th percentile sits in the rim's ragged cells
SHAPE_MIN_PITCHED = 0.3     # share of sloping planes that makes a segment a pitched roof
SHAPE_MIN_RISE_M = 0.8      # ... if it also rises this much from eaves to top
SHAPE_MIN_GROUP_M2 = 20.0   # ("pitched_groups") a sloping plane of a flat segment that measures this much ...
SHAPE_GROUP_TIERS = 3       # ... and rises this many tiers (1.5 m) is a roof plane, and with the planes that hang
                            # together with it a pitched roof of its own: a pavilion's pyramid on a flat roof, a
                            # gabled wing that meets the flat roof without a step (review finding G-03, which
                            # counts from this area). The planes of the roofs it names measure 54 to 370 m2 and
                            # rise 2.4 to 4.3 m. What else slopes on a flat roof is smaller or lower: cars
                            # parked on a deck hang together too, in planes of 11 m2 at most; the rows of a
                            # solar array reach 88 m2 and rise 0.4 to 1.1 m. Under three tiers a slope would
                            # be drawn as a step or two
SHAPE_GROUP_TWO = 0.4       # ... unless this share of the group's cells hold two things (roof_layers "thick":
                            # the highest return over THICK_M above the lowest of the cell): then what slopes
                            # is the underside of a crown over a flat roof, or the strip between a parapet or
                            # a rooftop unit and the roof beside it, not a roof (needs `thick`). Of the 36
                            # groups the option finds in Media, each looked at (review finding R-roofs-05),
                            # this takes two: branches over a flat roof (0.47 of the group's cells: a lump
                            # of 95 m2 drawn 3.8 m over its roof) and a parapet strip with a rooftop unit
                            # (0.44). THE MARGIN IS THIN: of the 31 that are roofs, the sloping rim of a
                            # mansard measures 0.36, the next 0.30, 0.30, 0.28, 0.27, 0.26 (a steep rim
                            # holds its own edge and the wall under it in one cell); at 0.35 that mansard
                            # would be lost, at 0.45 the parapet strip kept. The two cases differ in kind
                            # (under the branches the roof surface is the LOWER return on 0.41 of the
                            # cells, 0.05 at most on a roof; on the parapet strip it is the upper one, as on
                            # a mansard's rim), but one number is what the review measured. Two more groups
                            # that are no roofs measure 0.09 and 0.01 (a roof's edge with the wall line
                            # between two flat levels; a strip along an edge): nothing lies over or under
                            # them, and no measure of this rule tells them from the roofs
SHAPE_LEVEL_M = 0.6         # flat planes of one segment closer in height than this are one level
SHAPE_TIER_M = 0.5          # target height of a roof tier (1.2 screen pixels: a slope, not a staircase)
SHAPE_MIN_PART_M2 = 1.0     # smaller pieces of a body or block are slivers of its outline
SHAPE_MIN_TIER_M2 = 2.0     # smaller pieces of a tier are left out (before its gable slabs are cut off it: a
                            # "roof" part can be smaller, down to SHAPE_MIN_GABLE_M2)
SHAPE_WALL_TIER = 0.95      # a tier this large a share of the one below it stands on a wall, not a slope
SHAPE_MIN_HEIGHT_M = 1.5    # lower segments are not built on (decks, patios, loading docks)
SHAPE_NEEDLE_M2 = 12.0      # a level smaller than this ...
SHAPE_NEEDLE_RISE_M = 9.0   # ... and this far above the top of everything it touches is removed. The spire
                            # of Nativity BVM stands 7.8 m above its tower on 8 m2; the lumps removed were
                            # 5 to 11 m2 and 10 to 17 m above their roofs (crown remnants, a lattice mast)
# A small level far above everything it touches that is a tree: what is left of a crown over a roof
# after roofed_part took most of it, or a planter tree on a roof terrace. The LiDAR alone cannot tell
# it from a lift head (the review scanned all 30 such levels of Media, G-05 and V-verify-shapes-02);
# two things can. The winter photo: the four that are green in it (median NDVI 0.56 to 0.60) are
# trees, the 26 others measure 0.17 at most. The land cover: where it calls the level canopy and no
# structure (TREE_SURE), it is a crown too (two of the 30, one of them bare in the photo).
# The NDVI is read at the cells of the plan, and the photo is no true ortho: what stands high lies
# beside its plan in it by its height. For 35 of Media's 44 small tall parts the top's picture lies
# over half the part's width away (for 16 over its whole width, 8.5 m at the most), so the rule
# reads the wall or the ground beside such a part, not its top (review finding R-roofs-10). It
# holds only while no real part reads green at its plan: the greenest real one on Media measures
# 0.28 there, against SHAPE_CROWN_NDVI. On Media no verdict on a real part changes when the NDVI
# is read at the top's picture instead; one tree is missed for the lean (a planter tree of 4.5 m2:
# 0.09 at its plan, 0.48 at its picture). The same holds for the evergreens (ADD_CROWN_NDVI: none
# of 29 verdicts changes) and for the flag (ADD_NEW_NDVI: 4 of the 104 pieces it asks about).
SHAPE_CROWN_M2 = 20.0       # a level smaller than this ...
SHAPE_CROWN_RISE_M = 2.5    # ... and this far above every cell it touches is absorbed if it is a tree
SHAPE_CROWN_NDVI = 0.4      # ... by the photo: its median NDVI in winter is this or more
# Cells of the plan without a roof surface are filled from the roof around them: right for a roof
# that returned no pulse, wrong where the outline reaches over open ground or a lean-to and the cells
# beside it are a neighbour's roof edge or a branch. A level whose cells mostly have their highest
# return far under it is such a fill: nothing measured reaches up there (6 parts of 4,714 in Media,
# 3 to 9 m2 each, V-verify-shapes-02).
SHAPE_UNSUPPORTED_M = 2.5       # the highest return of a cell lies this far under its level ...
SHAPE_UNSUPPORTED_SHARE = 0.5   # ... on this share of the level's cells: those cells come down to their returns
SHAPE_BLOCK_M = 1.0         # a segment this much above a neighbour is a "block"
SHAPE_SIMPLIFY_M = 0.35     # Douglas-Peucker tolerance for outlines traced from 0.5 m cells
SHAPE_LAP_M = 0.5           # how far a lower segment's prism reaches under its taller neighbours (no cracks)
SHAPE_CONTACT_M = 0.05      # a piece of plan under no prism lies against a prism when they share this much edge
SHAPE_GABLE_M = 0.3         # thickness of the wall slab at a gable end (one screen pixel)
SHAPE_MIN_GABLE_M2 = 0.45   # shorter stretches of gable wall (1.5 m) are left to the roof tier; a sliver of
                            # tier that small beside a slab goes to the slab
SHAPE_TIER_SIMPLIFY_M = 0.25  # Douglas-Peucker tolerance for tier outlines (under a screen pixel)
_FINE = 4                   # roof tiers are traced on cells a quarter the size


def _shifted(a: np.ndarray, fill):
    """The eight neighbours of every cell as views of a padded copy: [(di, dj, view)]."""
    p = np.pad(a, 1, constant_values=fill)
    H, W = a.shape
    return [(i - 1, j - 1, p[i:i + H, j:j + W]) for i in range(3) for j in range(3) if not (i == 1 and j == 1)]


def _median3(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """3 x 3 median over the cells of `mask` that hold a value (NaN elsewhere): a cell keeps
    company only with neighbours inside the mask. Removes one-cell lines (parapets) and specks of
    up to four cells; planes and steps stay."""
    v = np.where(mask, a, np.nan).astype(np.float32)
    p = np.pad(v, 1, constant_values=np.nan)
    H, W = v.shape
    stack = np.sort(np.stack([p[i:i + H, j:j + W] for i in range(3) for j in range(3)]), axis=0)  # NaN last
    n = np.isfinite(stack).sum(axis=0)
    lo = np.take_along_axis(stack, np.maximum((n - 1) // 2, 0)[None], axis=0)[0]
    hi = np.take_along_axis(stack, np.maximum(n // 2, 0)[None], axis=0)[0]
    return np.where(mask & np.isfinite(v), (lo + hi) / 2, np.nan).astype(np.float32)


def _fill(a: np.ndarray, mask: np.ndarray, labels: np.ndarray | None = None, rounds: int = 400) -> np.ndarray:
    """`a` with the NaN cells of `mask` filled from their neighbours: round after round, every
    empty cell that has valued neighbours inside the mask (and, with `labels`, of its own label)
    takes their mean. Cells no value can reach stay NaN."""
    out = np.where(mask, a, np.nan).astype(np.float32)
    own = None if labels is None else _shifted(labels, 0)
    for _ in range(rounds):
        gap = mask & np.isnan(out)
        if not gap.any():
            break
        total = np.zeros(out.shape, np.float32)
        count = np.zeros(out.shape, np.float32)
        for k, (_, _, nb) in enumerate(_shifted(out, np.nan)):
            ok = np.isfinite(nb)
            if own is not None:
                ok &= own[k][2] == labels
            total += np.where(ok, nb, 0.0)
            count += ok
        take = gap & (count > 0)
        if not take.any():
            break
        out[take] = total[take] / count[take]
    return out


def _run_minimum(labels: np.ndarray, mask: np.ndarray, link: np.ndarray) -> np.ndarray:
    """Every cell takes the smallest label of its run along the row: a run is a stretch of mask
    cells joined by link[i, j] (cell (i, j) with (i, j + 1))."""
    start = mask.copy()
    start[:, 1:] &= ~link
    flat = np.flatnonzero(mask.ravel())
    first = start.ravel()[flat]
    lowest = np.minimum.reduceat(labels.ravel()[flat], np.flatnonzero(first))
    out = labels.ravel().copy()
    out[flat] = lowest[np.cumsum(first) - 1]
    return out.reshape(labels.shape)


def _linked_labels(mask: np.ndarray, down: np.ndarray, right: np.ndarray):
    """Connected regions of `mask` where only some links between 4-neighbours hold: down[i, j]
    links (i, j) with (i + 1, j), right[i, j] links (i, j) with (i, j + 1). Returns (labels,
    count): int32 labels 1..count in the order of each region's first cell (row-major), 0
    outside the mask."""
    H, W = mask.shape
    if not mask.any():
        return np.zeros((H, W), np.int32), 0
    link_r = right[:, :-1] & mask[:, :-1] & mask[:, 1:]
    link_d = (down[:-1] & mask[:-1] & mask[1:]).T.copy()
    mask_t = mask.T.copy()
    labels = np.where(mask, np.arange(1, H * W + 1, dtype=np.int64).reshape(H, W), 0)
    while True:
        new = _run_minimum(labels, mask, link_r)
        new = _run_minimum(new.T.copy(), mask_t, link_d).T
        if np.array_equal(new, labels):
            break
        labels = new.copy()
    values, inverse = np.unique(labels[mask], return_inverse=True)
    out = np.zeros((H, W), np.int32)
    out[mask] = inverse + 1
    return out, int(values.size)


def _spread_labels(labels: np.ndarray, into: np.ndarray, rounds: int = 400) -> np.ndarray:
    """Give the unlabelled cells of `into` the label of a labelled neighbour, round after round
    (4-neighbours first, in a fixed order, so the result is deterministic)."""
    out = labels.copy()
    order = [(-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    H, W = out.shape
    for _ in range(rounds):
        gap = into & (out == 0)
        if not gap.any():
            break
        p = np.pad(out, 1)
        new = out.copy()
        for di, dj in order:
            nb = p[1 + di:1 + di + H, 1 + dj:1 + dj + W]
            take = gap & (new == 0) & (nb > 0)
            new[take] = nb[take]
        if np.array_equal(new, out):
            break
        out = new
    return out


def _nearest_labels(labels: np.ndarray, reach: int) -> np.ndarray:
    """Give every unlabelled cell within `reach` cells of a labelled one the label of the nearest
    labelled cell, by the straight-line distance between cell centres (of several equally near,
    the first in a fixed order). Past a straight edge of the labelled cells every label so runs
    on at right angles to the edge; _spread_labels runs on along the grid."""
    out = labels.copy()
    H, W = out.shape
    p = np.pad(labels, reach)
    offsets = sorted(((di * di + dj * dj, di, dj) for di in range(-reach, reach + 1) for dj in range(-reach, reach + 1)
                      if 0 < di * di + dj * dj <= reach * reach))
    for _, di, dj in offsets:
        nb = p[reach + di:reach + di + H, reach + dj:reach + dj + W]
        take = (out == 0) & (nb > 0)
        out[take] = nb[take]
    return out


def _smooth(a: np.ndarray) -> np.ndarray:
    """A light blur (weights 1 2 1 along rows, then columns) that leaves NaN cells out and
    keeps them NaN: takes the grid's cell-to-cell noise out of a roof before it is contoured."""
    ok = np.isfinite(a)
    v = np.where(ok, a, 0.0).astype(np.float32)
    w = ok.astype(np.float32)
    for axis in (0, 1):
        pv = np.pad(v, [(1, 1) if ax == axis else (0, 0) for ax in (0, 1)])
        pw = np.pad(w, [(1, 1) if ax == axis else (0, 0) for ax in (0, 1)])
        if axis == 0:
            v = pv[:-2] + 2 * pv[1:-1] + pv[2:]
            w = pw[:-2] + 2 * pw[1:-1] + pw[2:]
        else:
            v = pv[:, :-2] + 2 * pv[:, 1:-1] + pv[:, 2:]
            w = pw[:, :-2] + 2 * pw[:, 1:-1] + pw[:, 2:]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, v / w, np.nan).astype(np.float32)


def _upsample(a: np.ndarray, k: int) -> np.ndarray:
    """`a` on cells k times smaller, by bilinear interpolation between cell centres (edge cells
    are repeated outward)."""
    def axis(n):
        pos = (np.arange(n * k) + 0.5) / k - 0.5
        i0 = np.clip(np.floor(pos).astype(np.intp), 0, n - 1)
        i1 = np.clip(i0 + 1, 0, n - 1)
        return i0, i1, np.clip(pos - i0, 0.0, 1.0).astype(np.float32)

    y0, y1, fy = axis(a.shape[0])
    x0, x1, fx = axis(a.shape[1])
    rows = a[y0] + (a[y1] - a[y0]) * fy[:, None]
    return rows[:, x0] + (rows[:, x1] - rows[:, x0]) * fx[None, :]


def _polys(geom) -> list:
    """The polygons of any geometry, valid, without slivers."""
    import shapely

    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return [g for g in shapely.get_parts(geom).tolist() if g.geom_type == "Polygon" and g.area > 1e-6]


def _largest_piece(geom):
    """The largest polygon of a geometry (valid), or None when it holds none. Of a footprint in
    several pieces (a multipolygon, or an outline that touches itself and comes apart when
    repaired) this is the one its id stands for."""
    pieces = _polys(geom)
    return max(pieces, key=lambda g: g.area) if pieces else None


def rings(geom, decimals: int = 2) -> list:
    """A shapely (multi)polygon as scene "polys": [[exterior, hole, ...], ...], unclosed rings of
    [east, north] on the centimetre grid (`decimals` places).

    Every polygon returned is valid. The geometry is moved onto the grid as a whole
    (shapely.set_precision), not coordinate by coordinate: rounded one by one, the coordinates of
    a whisker a few millimetres wide (what cutting a gable slab off a roof tier leaves along the
    cut) fold onto each other, and the ring then crosses itself. On the grid a whisker is gone,
    a polygon comes apart at a neck narrower than a centimetre (so one polygon can give several),
    and a polygon thinner than that gives none."""
    import shapely

    out = []
    for g in _polys(geom):
        for piece in _polys(shapely.set_precision(g, 1.0 / 10 ** decimals)):
            out.append([np.round(np.asarray(r.coords)[:-1, :2], decimals).tolist()
                        for r in (piece.exterior, *piece.interiors)])
    return out


def _parts_of(geom, h: float, z0: float, kind: str, segment: int, min_m2: float = 0.0) -> list[dict]:
    """One part per polygon of `geom`, largest first: {"polys": [[exterior, hole, ...]], "h", "z0",
    "kind", "segment"}. A part never holds more than one polygon (lidar.building_parts' rule;
    the QA scans look at a part's first polygon only). Polygons under `min_m2` on the centimetre
    grid are left out."""
    polys = sorted(rings(geom), key=lambda rs: (-_ring_area(rs[0]), rs[0][0]))
    if min_m2 > 0:
        polys = [rs for rs in polys if _ring_area(rs[0]) - sum(_ring_area(r) for r in rs[1:]) >= min_m2]
    return [{"polys": [rs], "h": round(float(h), 2), "z0": round(float(z0), 2), "kind": kind, "segment": segment}
            for rs in polys]


def _ring_area(ring) -> float:
    xy = np.asarray(ring, dtype=np.float64)
    return float(abs(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])) / 2)


def _value_polygons(values: np.ndarray, win_origin, res: float) -> dict:
    """{value: shapely geometry} for the regions of equal value (> 0) of an integer window."""
    import shapely
    from rasterio.features import shapes
    from shapely.geometry import shape as to_shape

    found: dict[int, list] = {}
    values = np.ascontiguousarray(values, dtype=np.int32)
    for geom, value in shapes(values, mask=values > 0, transform=_transform(win_origin, res), connectivity=4):
        found.setdefault(int(value), []).append(to_shape(geom))
    return {k: shapely.union_all(v) for k, v in found.items()}


def _absorb(labels: np.ndarray, h: np.ndarray, inside: np.ndarray, gone: np.ndarray):
    """Give the cells of `gone` to a neighbouring label and refill their heights from it. Cells
    no label can reach keep their own label and height."""
    spread = _spread_labels(np.where(gone, 0, labels), inside)
    lost = gone & (spread == 0)
    spread = np.where(lost, labels, spread)
    filled = _fill(np.where(gone & ~lost, np.nan, h), inside, spread)
    return spread, np.where(inside & np.isnan(filled), h, filled)


def _two_things(cells: np.ndarray, thick: np.ndarray) -> float:
    """The share of `cells` that hold two things (`thick`: roof_layers "thick")."""
    return float((cells & np.asarray(thick, dtype=bool)).sum()) / max(int(cells.sum()), 1)


def _without_whiskers(geom):
    """What a difference of two outlines leaves, without its whiskers. Where the edges of the two
    agree but for their last digits (both were cut to one plan), the difference keeps a strip
    without width along that edge, tied to whatever real piece it ends at: opened by a
    micrometre, the strip is gone and the piece is as it was."""
    return geom.buffer(-1e-6, join_style="mitre").buffer(1e-6, join_style="mitre")


def _without_cracks(plan, bodies: dict, unbuilt, rank) -> dict:
    """The ground-standing prisms of a building with the cracks between them closed.

    bodies: {segment: shapely geometry}; unbuilt: the parts of the plan left open on purpose
    (segments too low to build on); rank(segment): a sort key, lowest prism first.

    Each segment's outline is simplified on its own, so two neighbours stop sharing an edge, and
    pieces of an outline under SHAPE_MIN_PART_M2 are left out: slits of the plan under no prism,
    through which the ground would show. Every piece of the plan outside all bodies and outside
    `unbuilt` goes to the lowest body it lies against, along SHAPE_CONTACT_M of edge or more (a
    corner that touches is not enough: the piece would stay a sliver of its own). A piece lying
    against no body stays open. Returns the bodies, some of them grown."""
    import shapely

    if not bodies:
        return bodies
    # (without whiskers: tied to a crack, one along the plan's edge would carry the prism that takes the
    # crack along that edge, half a metre under every other prism there)
    left = _without_whiskers(plan.difference(shapely.union_all([*bodies.values(), *unbuilt])))
    skin: dict = {}     # each body grown by a micrometre: the edge a piece shares with it lies inside

    def contact(k, piece):
        if bodies[k].distance(piece) > 1e-6:
            return 0.0
        if k not in skin:
            skin[k] = bodies[k].buffer(1e-6, join_style="mitre")
        return piece.boundary.intersection(skin[k]).length

    gained: dict = {}
    for piece in _polys(left):
        beside = [k for k in bodies if contact(k, piece) >= SHAPE_CONTACT_M]
        if beside:
            gained.setdefault(min(beside, key=rank), []).append(piece)
    out = dict(bodies)
    for k, pieces in gained.items():
        # (each piece a micrometre larger: an edge shared but for its last digits would not join)
        grown = shapely.union_all([bodies[k], *[g.buffer(1e-6, join_style="mitre") for g in pieces]])
        out[k] = shapely.union_all([g for g in _polys(grown) if g.area >= SHAPE_MIN_PART_M2])
    return out


def shape_building(plan, height: np.ndarray, win_origin, res: float = lidar.RES_M, *,
                   tier_m: float = SHAPE_TIER_M, jump_m: float = SHAPE_JUMP_M,
                   min_segment_m2: float = SHAPE_MIN_SEGMENT_M2, flat_slope: float = SHAPE_FLAT_SLOPE,
                   min_rise_m: float = SHAPE_MIN_RISE_M, min_height_m: float = SHAPE_MIN_HEIGHT_M,
                   gable_m: float = SHAPE_GABLE_M, straight_levels: bool = False,
                   top: np.ndarray | None = None, ndvi: np.ndarray | None = None,
                   landcover: np.ndarray | None = None, pitched_groups: bool = False,
                   thick: np.ndarray | None = None) -> dict:
    """The prisms of one building.

    plan: the building's outline (shapely polygon or multipolygon, local metres).
    height: float32 window of the grid, the roof surface in metres above the building's base,
    NaN where there is none; win_origin = (west, north) of the window, `res` its cell size. The
    window must cover the plan.
    top, ndvi, landcover, thick: windows on the same cells, each optional: the highest return in
    metres above the base (NaN where a cell has no return), the winter photo's NDVI (NaN where
    unknown), the land cover's classes, and the cells that hold two things (roof_layers
    "thick"). They tell what the roof surface cannot (step 4): a level that is a tree, a level
    that nothing measured stands under, and a slope that is no roof.

    How:
    1. The cells whose centre is inside the plan are taken; cells without a height are filled
       from their neighbours, and a 3 x 3 median removes parapets and specks.
    2. Cells are joined into roof *segments* wherever neighbours differ by at most `jump_m`: a
       higher step is a wall. Segments under `min_segment_m2`, or nowhere three cells wide, join
       a neighbour and take its surface.
    3. Inside a segment, planes flatter than `flat_slope` are levelled.
    4. A segment is a *pitched roof* when at least SHAPE_MIN_PITCHED of its cells lie on sloping
       planes and it rises `min_rise_m` or more from its eaves (the 10th percentile of its cells)
       to its top: it becomes a prism up to the eaves and, above it, tiers about `tier_m` high.
       A tier is the part of the segment whose surface reaches the tier's mid height, traced on
       cells a quarter the size so that its outline follows the slope and not the grid. Where
       a tier meets the segment's own edge (a gable end, or the wall above a lower roof) its
       side is wall, not roof: a slab `gable_m` thick is split off there as a part of its own
       (kind "gable"; gable_m=0 leaves the tiers whole). Tiers that hardly shrink from one to
       the next (SHAPE_WALL_TIER) are not a slope but a wall, the upper storey of a house whose
       wing has lower eaves, and are drawn as one "block" standing on the tier below.
       Any other segment is *flat*: its level planes (those within SHAPE_LEVEL_M of each other
       count as one) become prisms, and everything else on it (roof equipment, skylights,
       ramps) takes the level of the nearest plane. With `pitched_groups`, a sloping plane
       of SHAPE_MIN_GROUP_M2 in a flat segment that rises SHAPE_GROUP_TIERS tiers, the sloping
       planes that hang together with it and the ridges and hips between them are first taken
       out of it as a pitched roof of their own: where a pitched roof meets a flat one without
       a step of `jump_m`, the two are one segment, and the pitched part is the smaller share.
       Its slots of a cell or two are part of it, and so are the pieces under SHAPE_MIN_GROUP_M2
       that it cuts off from every level plane of the segment (its gutter, the ragged cells
       between it and the plan's edge). With `thick`, a group SHAPE_GROUP_TWO of whose cells
       hold two things is no roof and stays part of the flat segment (branches over a flat
       roof, the strip beside a parapet).
       A level under SHAPE_NEEDLE_M2 that stands
       more than SHAPE_NEEDLE_RISE_M above the top of everything it touches is removed.
       A level under SHAPE_CROWN_M2 that stands SHAPE_CROWN_RISE_M above every cell around it
       is a tree, and is absorbed into what it touches, when the winter photo shows it green
       (`ndvi`: median of SHAPE_CROWN_NDVI or more) or the land cover calls it canopy and no
       structure (`landcover`). And where the highest return (`top`) lies
       SHAPE_UNSUPPORTED_M or more under a level on SHAPE_UNSUPPORTED_SHARE of its cells, the
       level is a fill over open ground or over something low: those cells come down to what
       their returns show (their median: a lean-to at its own height, open ground not built on).
    5. Outlines are the plan's own along its edge; between segments they follow the cells,
       simplified, each on its own. With `straight_levels` the outline of every segment of a
       building that has several gets straight walls on the plan's own axes instead
       (straight_walls on axis_angle(plan)): the line between two levels of a roof, or between
       a house and its lower wing, is then a wall and not the steps of the grid, a roof unit
       whose cells follow the axes is a rectangle (any other keeps straight sides between its
       bends), and a segment nowhere STRAIGHT_CELLS cells wide is no prism of its own. Where
       two straightened outlines overlap, the ground is the taller prism's.
       What the outlines leave of the plan between them goes to the lowest prism beside it
       (_without_cracks), and a lower prism reaches a little under its taller neighbours, so
       that no crack opens between two prisms.

    Returns {"parts": [{"polys": [[exterior, hole, ...]] (always one polygon), "h", "z0", "kind":
    "body" | "block" | "roof" | "gable", "segment"}],
    "segments": [{"segment", "wall_m", "top_m", "area_m2", "form": "flat" | "pitched", "tiers"}],
    "eave_m": the wall height at the middle cell of the plan when its cells are ranked by wall
    height (the height to count storeys with), "top_m", "form": "flat" | "pitched" | "mixed",
    "roof_m2": the plan's area, "measured": share of the plan's cells that had a height,
    "needles": small levels removed for standing far above everything around them, "crowns":
    small levels absorbed as trees, "lowered": levels brought down to the returns under them}.
    Heights are metres above the base; parts are ordered bodies and blocks first (lowest first),
    then each pitched segment's tiers from the eaves up. A plan with no height at all returns
    no parts."""
    import shapely

    empty = {"parts": [], "segments": [], "eave_m": None, "top_m": None, "form": None,
             "roof_m2": round(float(plan.area), 1) if plan is not None and not plan.is_empty else 0.0, "measured": 0.0,
             "needles": 0, "crowns": 0, "lowered": 0}
    if plan is None or plan.is_empty:
        return empty
    height = np.asarray(height, dtype=np.float32)
    highest = None if top is None else np.asarray(top, dtype=np.float32)
    for name, window in (("top", highest), ("ndvi", ndvi), ("landcover", landcover), ("thick", thick)):
        if window is not None and np.shape(window) != height.shape:
            raise ValueError(f"{name} has shape {np.shape(window)}, the height window {height.shape}")
    inside = _inside(plan, win_origin, res, height.shape)
    if not inside.any():
        inside = _inside(plan, win_origin, res, height.shape, all_touched=True)
    known = inside & np.isfinite(height)
    if not known.any():
        return empty
    measured = float(known.sum() / inside.sum())
    cell = res * res
    h = _fill(height, inside)
    h = np.where(inside & np.isnan(h), np.float32(np.nanmedian(h[inside])), h)  # islands no value reached
    h = _median3(h, inside)

    def segments_of(h):
        with np.errstate(invalid="ignore"):
            down = np.zeros(h.shape, bool)
            down[:-1] = np.abs(h[1:] - h[:-1]) <= jump_m
            right = np.zeros(h.shape, bool)
            right[:, :-1] = np.abs(h[:, 1:] - h[:, :-1]) <= jump_m
        return _linked_labels(inside, down, right)

    # (2) segments; specks and strips join a neighbour
    labels, count = segments_of(h)
    for _ in range(3):
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        wide = np.zeros(count + 1, dtype=bool)
        core = inside.copy()
        for _, _, nb in _shifted(labels, 0):
            core &= nb == labels
        wide[np.unique(labels[core])] = True
        weak = (sizes * cell < min_segment_m2) | ~wide
        weak[0] = False
        if not weak.any():
            break
        if weak[1:].all():
            keep = int(np.argmax(sizes[1:])) + 1  # nothing but specks and strips: the largest carries the rest
            weak[keep] = False
        labels, h = _absorb(labels, h, inside, weak[labels])
        values, inverse = np.unique(labels[inside], return_inverse=True)
        labels = np.zeros(h.shape, np.int32)
        labels[inside] = inverse + 1
        count = int(values.size)

    # (3) planes: sloping, flat, or neither (ridges, edges, clutter)
    same = inside.copy()
    for _, _, nb in _shifted(labels, 0):
        same &= nb == labels
    d_col, d_row, resid = plane_fit(np.where(inside, h, np.nan))
    slope = np.hypot(d_col, d_row) / res
    with np.errstate(invalid="ignore"):
        planar = same & (resid < MAX_PLANE_RESID_M)
        sloping = planar & (slope >= flat_slope)
        flat = planar & (slope < flat_slope)
    flat = _dilate(_erode(flat)) & flat
    planes = np.zeros(h.shape, np.int32)
    plane_level: dict[int, float] = {}
    if flat.any():
        ok_down = np.zeros(h.shape, bool)
        ok_down[:-1] = labels[1:] == labels[:-1]
        ok_right = np.zeros(h.shape, bool)
        ok_right[:, :-1] = labels[:, 1:] == labels[:, :-1]
        planes, n_planes = _linked_labels(flat, ok_down, ok_right)
        plane_sizes = np.bincount(planes.ravel(), minlength=n_planes + 1)
        for k in range(1, n_planes + 1):
            if plane_sizes[k] * cell >= SHAPE_MIN_FLAT_M2:
                sel = planes == k
                plane_level[k] = float(np.median(h[sel]))
                h[sel] = np.float32(plane_level[k])
        planes = np.where(np.isin(planes, list(plane_level)), planes, 0)

    # (4) pitched roofs keep their surface; flat segments are split into their levels
    n_cells = np.bincount(labels.ravel(), minlength=count + 1)
    n_sloping = np.bincount(labels[sloping], minlength=count + 1)
    segs: dict[int, dict] = {}
    final = np.zeros(h.shape, np.int32)
    next_id = 1
    for k in range(1, count + 1):
        own = labels == k
        v = h[own]
        wall, top = float(np.percentile(v, SHAPE_EAVE_PCT)), float(np.percentile(v, 99))
        share = n_sloping[k] / n_cells[k]
        if share < SHAPE_MIN_PITCHED and n_cells[k] * cell < 30.0 and top - wall >= min_rise_m:
            # a narrow roof (a porch, a shed dormer) has few cells whose 3 x 3 neighbourhood lies on it:
            # judge it by the one plane through all its cells
            rr, cc = np.nonzero(own)
            A = np.column_stack([np.ones(rr.size), cc * res, rr * res])
            coef, *_ = np.linalg.lstsq(A, v.astype(np.float64), rcond=None)
            if (float(np.hypot(coef[1], coef[2])) >= flat_slope
                    and float(np.sqrt(np.mean((A @ coef - v) ** 2))) < 2 * MAX_PLANE_RESID_M):
                share = 1.0
        if share >= SHAPE_MIN_PITCHED and top - wall >= min_rise_m:
            final[own] = next_id
            segs[next_id] = {"wall": wall, "top": top, "pitched": True}
            next_id += 1
            continue
        if pitched_groups:
            # a pitched roof inside the flat segment: its sloping planes, and the cells within one cell of
            # them that lie on no level plane (the ridges and hips between two planes are no plane themselves)
            groups, n_groups = _label(own & (planes == 0) & _dilate(sloping & own), connectivity=8)
            taken = np.zeros(h.shape, bool)
            for g in range(1, n_groups + 1):
                cells = groups == g
                if cells.sum() * cell < SHAPE_MIN_GROUP_M2:
                    continue
                faces, n_faces = _label(cells & sloping, connectivity=8)
                sizes = np.bincount(faces.ravel())[1:] if n_faces else np.zeros(1)
                if sizes.max() * cell < SHAPE_MIN_GROUP_M2:
                    continue                    # no plane of a roof's size among them: roof clutter, parked cars
                face = h[faces == int(np.argmax(sizes)) + 1]
                if float(np.percentile(face, 99) - np.percentile(face, SHAPE_EAVE_PCT)) < SHAPE_GROUP_TIERS * tier_m:
                    continue                    # ... or the plane is low: a row of solar panels, a skylight
                low, high = float(np.percentile(h[cells], SHAPE_EAVE_PCT)), float(np.percentile(h[cells], 99))
                if high - low < min_rise_m:
                    continue
                # (its slots of a cell or two filled: the rim of the planes comes and goes with the plane test)
                cells = _closed_cells(cells) & own & (planes == 0)
                if thick is not None and _two_things(cells, thick) >= SHAPE_GROUP_TWO:
                    continue                    # ... or under branches, or beside a parapet: no roof slopes there
                final[cells] = next_id
                segs[next_id] = {"wall": low, "top": high, "pitched": True}
                next_id += 1
                taken |= cells
                own = own & ~cells
            if taken.any():
                # What these roofs cut off from every level plane of the segment lies at their rim (a gutter,
                # the ragged cells along the plan's edge) and is roof of theirs: levelled with the rest of
                # the segment it would stand beside the roof at the height of a plane it does not touch.
                # Only pieces smaller than a roof: a larger one is a part of the building of its own
                cut, n_cut = _label(own & (_spread_labels(np.where(own, planes, 0), own) == 0), connectivity=8)
                if n_cut:
                    small = (np.bincount(cut.ravel(), minlength=n_cut + 1) * cell < SHAPE_MIN_GROUP_M2)[cut] & (cut > 0)
                    spread = _spread_labels(np.where(taken, final, 0), taken | small)
                    joined = small & (spread > 0)
                    final[joined] = spread[joined]
                    own = own & ~joined
            if not own.any():
                continue
            v = h[own]
        mine = np.unique(planes[own & (planes > 0)])
        if mine.size == 0:
            final[own] = next_id
            segs[next_id] = {"wall": float(np.median(v)), "top": float(np.median(v)), "pitched": False}
            next_id += 1
            continue
        # group the planes into levels, lowest first: a level takes planes up to SHAPE_LEVEL_M above its lowest
        ranked = sorted(mine.tolist(), key=lambda p: (plane_level[p], p))
        start, group, groups = None, [], []
        for p in ranked:
            if start is None or plane_level[p] - start > SHAPE_LEVEL_M:
                start, group = plane_level[p], []
                groups.append(group)
            group.append(p)
        nearest = _spread_labels(np.where(own, planes, 0), own)
        for group in groups:
            cells = own & np.isin(nearest, group)
            if not cells.any():
                continue
            sizes = np.array([(planes == p).sum() for p in group], dtype=float)
            levels = np.array([plane_level[p] for p in group])
            order_ = np.argsort(levels, kind="stable")
            cum = np.cumsum(sizes[order_])
            level = float(levels[order_][int(np.searchsorted(cum, cum[-1] / 2))])  # area-weighted median
            final[cells] = next_id
            h[cells] = np.float32(level)
            segs[next_id] = {"wall": level, "top": level, "pitched": False}
            next_id += 1
        rest = own & (final == 0)
        if rest.any():  # cells no plane reached
            final[rest] = next_id
            level = float(np.median(v))
            h[rest] = np.float32(level)
            segs[next_id] = {"wall": level, "top": level, "pitched": False}
            next_id += 1
    def without_small_patches(final):
        """Level patches too small to draw join a neighbour."""
        sizes = np.bincount(final.ravel(), minlength=next_id)
        weak = sizes * cell < min_segment_m2
        weak[0] = False
        if weak.any() and not weak[1:].all():
            gone = weak[final]
            spread = _spread_labels(np.where(gone, 0, final), inside)
            final = np.where(spread == 0, final, spread)  # an island nothing reached keeps its own label
            for k in np.unique(final[gone]):
                if not segs[int(k)]["pitched"]:
                    h[gone & (final == k)] = np.float32(segs[int(k)]["wall"])
        return final

    final = without_small_patches(final)
    # needles: a small level standing far above everything it touches is a mast, a flagpole or what
    # is left of a tree, not a part of the building (a steeple climbs in stages)
    needles = 0
    for k in sorted(segs, key=lambda k: (-segs[k]["wall"], k)):
        own = final == k
        if not own.any() or own.sum() * cell >= SHAPE_NEEDLE_M2:
            continue
        beside = np.unique(final[_dilate(own) & ~own & (final > 0)])
        if beside.size and segs[k]["wall"] - max(segs[int(j)]["top"] for j in beside) > SHAPE_NEEDLE_RISE_M:
            final, h = _absorb(final, h, inside, own)
            needles += 1
    # crowns: a small level well above everything it touches that the photo or the land cover knows
    # for a tree. What it touches: the cells around it, at their own heights (beside the eaves of a
    # pitched roof that is the eaves, not the ridge at the other end of the house)
    crowns = 0
    if ndvi is not None or landcover is not None:
        for k in sorted(segs, key=lambda k: (-segs[k]["wall"], k)):
            own = final == k
            if not own.any() or own.sum() * cell >= SHAPE_CROWN_M2:
                continue
            around = _dilate(own) & ~own & inside
            if not around.any() or segs[k]["wall"] - float(h[around].max()) < SHAPE_CROWN_RISE_M:
                continue
            green = False
            if ndvi is not None:
                values = np.asarray(ndvi[own], dtype=np.float64)
                values = values[np.isfinite(values)]
                green = bool(values.size and float(np.median(values)) >= SHAPE_CROWN_NDVI)
            if not green and landcover is not None:
                classes = landcover[own]
                green = bool(np.isin(classes, CANOPY_CLASSES).mean() >= TREE_SURE
                             and np.isin(classes, STRUCTURE_CLASSES).mean() < 1.0 - TREE_SURE)
            if green:
                final, h = _absorb(final, h, inside, own)
                crowns += 1
    # levels nothing stands under: filled over open ground or over something low
    lowered = 0
    if highest is not None:
        for k in sorted(segs, key=lambda k: (-segs[k]["wall"], k)):
            own = final == k
            if not own.any():
                continue
            with np.errstate(invalid="ignore"):
                under = own & (highest < h - SHAPE_UNSUPPORTED_M)    # (a cell without a return says nothing)
            if under.sum() < SHAPE_UNSUPPORTED_SHARE * own.sum():
                continue
            level = float(np.median(highest[under]))
            final[under] = next_id
            h[under] = np.float32(level)
            segs[next_id] = {"wall": level, "top": level, "pitched": False}
            next_id += 1
            lowered += 1
        if lowered:
            final = without_small_patches(final)
    seg_ids = [int(k) for k in np.unique(final) if k > 0]
    for k in seg_ids:
        segs[k]["cells"] = int((final == k).sum())

    # (5) outlines: each region grown past the plan's edge, traced, simplified, cut to the plan
    straight = straight_levels and len(seg_ids) > 1
    if straight:
        # straightening moves a region's rim by up to STRAIGHT_CELLS cells and more: the regions are
        # grown that much further past the plan's edge (on a grid of their own, whatever the window).
        # Each cell out there takes the nearest region, so the line between two levels runs on straight
        # past the edge it crosses: spread along the grid it would veer off there by the building's
        # angle, and the wall fitted to it with it
        reach = 3 + 2 * STRAIGHT_CELLS
        grown = _nearest_labels(np.pad(final, reach), reach)
        grown_origin = (win_origin[0] - reach * res, win_origin[1] + reach * res)
    else:
        grown, grown_origin = _spread_labels(final, np.ones(h.shape, bool), rounds=3), win_origin
    traced = _value_polygons(grown, grown_origin, res)
    outline = {}
    for k in seg_ids:
        region = traced[k].simplify(SHAPE_SIMPLIFY_M * res / 0.5)
        outline[k] = shapely.union_all(_polys(region.intersection(plan)))
    seg_ids = [k for k in seg_ids if not outline[k].is_empty]
    touching = {k: [j for j in seg_ids if j != k and outline[k].distance(outline[j]) < res] for k in seg_ids}
    if straight:
        # straight walls between the segments: each outline redrawn on the plan's axes. They no longer
        # meet edge to edge; what opens between them is closed below, and which segments touch was
        # settled on the traced outlines
        axis = axis_angle(plan)
        for k in seg_ids:
            # (each region's cells with their slots of a cell or two filled: straightened, a slot would be a wedge)
            cells = shapely.union_all(_mask_polygons(_closed_cells(grown == k), grown_origin, res, connectivity=4))
            outline[k] = shapely.union_all(_polys(straight_walls(cells, axis, STRAIGHT_CELLS * res).intersection(plan)))
        seg_ids = [k for k in seg_ids if not outline[k].is_empty]
        touching = {k: [j for j in touching[k] if j in seg_ids] for k in seg_ids}
    order = sorted(seg_ids, key=lambda k: (segs[k]["wall"], k))
    bodies = {}
    for k in order:
        if segs[k]["top"] < min_height_m:
            continue
        whole = [g for g in _polys(outline[k]) if g.area >= SHAPE_MIN_PART_M2]
        if whole:
            bodies[k] = shapely.union_all(whole)
    if straight:
        # Straightened one by one, two outlines overlap by up to the tolerance. The ground under both is
        # the taller prism's, whose wall is the one that shows: the lower prism gives way and reaches
        # under its neighbour by the lap alone (at the plan's edge its wall would else stand in the plane
        # of the taller one's for as far as the two overlap)
        for k in order:
            taller = [bodies[j] for j in touching[k] if j in bodies and segs[j]["wall"] > segs[k]["wall"]]
            if k in bodies and taller:
                rest = [g for g in _polys(_without_whiskers(bodies[k].difference(shapely.union_all(taller))))
                        if g.area >= SHAPE_MIN_PART_M2]
                if rest:
                    bodies[k] = shapely.union_all(rest)
                else:
                    del bodies[k]
    bodies = _without_cracks(plan, bodies, [outline[k] for k in seg_ids if segs[k]["top"] < min_height_m],
                             lambda k: (segs[k]["wall"], k))
    for k in order:             # each prism reaches a little under its taller neighbours
        taller = [bodies[j] for j in touching[k] if j in bodies and segs[j]["wall"] > segs[k]["wall"]]
        if k in bodies and taller:
            lap = bodies[k].buffer(SHAPE_LAP_M).intersection(shapely.union_all(taller))
            # (a micrometre larger: where the two outlines agree but for their last digits it would not join)
            bodies[k] = shapely.union_all([bodies[k], lap.buffer(1e-6, join_style="mitre")])
    parts, report = [], []
    for k in order:
        if k not in bodies:
            continue
        seg = segs[k]
        wall = max(seg["wall"], min_height_m)
        lower = [segs[j]["wall"] for j in touching[k] if segs[j]["top"] >= min_height_m]
        kind = "block" if lower and wall - min(lower) >= SHAPE_BLOCK_M else "body"
        made = _parts_of(bodies[k], wall, 0.0, kind, k)
        if not made:
            continue
        parts += made
        report.append({"segment": k, "wall_m": round(wall, 2), "top_m": round(seg["top"], 2),
                       "area_m2": round(float(outline[k].area), 1), "form": "pitched" if seg["pitched"] else "flat",
                       "tiers": 0})
    tiers = []
    walls = np.zeros(h.shape, np.float32)
    for k in seg_ids:
        walls[final == k] = segs[k]["wall"]
    for k in order:
        seg = segs[k]
        if not seg["pitched"] or seg["top"] < min_height_m:
            continue
        wall = max(seg["wall"], min_height_m)
        rise = seg["top"] - wall
        if rise < min_rise_m:
            continue
        n = max(1, int(round(rise / tier_m)))
        step = rise / n
        own = final == k
        field = _smooth(_fill(np.where(own, h, np.nan), _dilate(own, 3)))
        field = np.where(np.isnan(field), np.float32(wall - 10.0), field)
        fine = _upsample(field, _FINE)
        bands = np.clip(np.floor((fine - wall) / step + 0.5), 0, n).astype(np.int32)
        traced = _value_polygons(bands, win_origin, res / _FINE)
        shapes_, below = [], outline[k]
        for t in range(1, n + 1):
            reach = [traced[v] for v in range(t, n + 1) if v in traced]
            if not reach:
                break
            tier = shapely.union_all(reach).simplify(SHAPE_TIER_SIMPLIFY_M * res / 0.5).intersection(below)
            tier = shapely.union_all([g for g in _polys(tier) if g.area >= SHAPE_MIN_TIER_M2])
            if tier.is_empty:
                break
            shapes_.append(tier)
            below = tier
        m = len(shapes_)
        areas = [g.area for g in shapes_]
        # a tier hardly smaller than the one above it has a wall for a side, not a slope
        upright = [t + 1 < m and areas[t + 1] >= SHAPE_WALL_TIER * areas[t] for t in range(m)]
        rim = None
        if gable_m > 0:
            rim = outline[k].difference(outline[k].buffer(-gable_m))
            hidden = [outline[j] for j in touching[k] if segs[j]["wall"] >= seg["top"]]
            if hidden:  # against a taller neighbour the tier's side is out of sight
                rim = rim.difference(shapely.union_all(hidden).buffer(gable_m + SHAPE_LAP_M))
        coarse = np.clip(np.floor((field - wall) / step + 0.5), 0, n)
        t = 0
        while t < m:
            z0 = wall + t * step
            if upright[t]:
                first = t
                while t < m and upright[t]:
                    t += 1
                top = wall + t * step
                tiers += _parts_of(shapes_[first], top, z0, "block", k)
                walls[own & (coarse >= first + 1)] = np.float32(top)
                continue
            tier, top = shapes_[t], wall + (t + 1) * step
            cover = tier
            if rim is not None and not rim.is_empty:
                face = shapely.union_all([g for g in _polys(tier.intersection(rim)) if g.area >= SHAPE_MIN_GABLE_M2])
                if not face.is_empty:
                    # what the slab leaves of the tier in slivers stays with the slab
                    left = _polys(tier.difference(face))
                    slivers = [g for g in left if g.area < SHAPE_MIN_GABLE_M2]
                    if slivers and len(slivers) < len(left):
                        face = shapely.union_all([face, *slivers])
                        left = [g for g in left if g.area >= SHAPE_MIN_GABLE_M2]
                    cover = shapely.union_all(left)
                    tiers += _parts_of(face, top, z0, "gable", k)
            tiers += _parts_of(cover, top, z0, "roof", k, SHAPE_MIN_GABLE_M2)
            t += 1
        for r in report:
            if r["segment"] == k:
                r["tiers"] = m
    parts += tiers
    if not parts:
        return {**empty, "measured": round(measured, 3), "needles": needles, "crowns": crowns, "lowered": lowered}
    built = inside & (walls >= min_height_m)
    eave = float(np.median(walls[built])) if built.any() else float(min(p["h"] for p in parts))
    pitched_cells = sum(segs[r["segment"]]["cells"] for r in report if r["tiers"])
    all_cells = sum(segs[r["segment"]]["cells"] for r in report)
    share = pitched_cells / max(all_cells, 1)
    form = "pitched" if share >= 0.7 else "flat" if share <= 0.1 else "mixed"
    return {"parts": parts, "segments": report, "eave_m": round(eave, 2), "top_m": round(max(p["h"] for p in parts), 2),
            "form": form, "roof_m2": round(float(plan.area), 1), "measured": round(measured, 3), "needles": needles,
            "crowns": crowns, "lowered": lowered}


# ---------------------------------------------------------------- step 2: keep or drop; the roofed part of a footprint
#
# The audit's measure of roof evidence: the share of a footprint's cells with no ground return and
# a lowest class-1 return 2 m or more above the ground ("solid": every cell that has a roof
# surface here). Under 10 % drops 82 of Media's 2,910 footprints after snapping.
KEEP_MIN_SOLID = 0.10
# Cells with no return at all say nothing: a dark roof swallows the pulse. The share is taken
# over the cells that have a return, and a footprint with returns on under this share of its
# cells is kept unseen.
KEEP_MIN_MEASURED = 0.2
# The building is the roofed part of its footprint. Ground further than OPEN_REACH_M from any
# roof cell is not built on (a courtyard, parking beside a deck, the half of an outline whose
# building is gone) and is cut out with everything between it and the roof, if at least
# OPEN_MIN_M2 goes. A narrower strip without roof along an edge is the outline not fitting its
# roof, and stays.
OPEN_REACH_M = 1.5
OPEN_MIN_M2 = 15.0
PLAN_MIN_M2 = 6.0           # a roofed part smaller than this is no building
# A patch of rough cells (SRC_ROUGH), or of cells with another return far below their surface,
# that stands this far above the smooth roof of its footprint is a tree when
# - its cells mostly hold two things (branches over a roof) and it either reaches out over
#   ground no footprint covers or is canopy in the land cover, or
# - it is rough throughout and canopy in the land cover (a dense evergreen), or
# - every cell holds two things and nothing beside it stands as high (a crown, or a mast, alone
#   above the roof), or
# - it lies at the outline's edge and the highest return stays as high on the ground beside it
#   (the crown goes on past the outline; beside a tower there is a wall and then the ground).
# A steeple is rough too, but it stays inside its outline, the land cover calls it a structure,
# and its cells hold one surface.
TREE_ABOVE_M = 1.5
TREE_MIN_THICK = 0.4
TREE_MIN_OUTSIDE = 0.3
TREE_MIN_CANOPY = 0.5
TREE_SURE = 0.8             # a share of the patch that settles it without a second sign
TREE_BEYOND_CELLS = 4       # how far (2 m) the highest return is looked at around a patch, past the outline
TREE_BEYOND_MIN_CELLS = 4   # fewer cells there: the patch is not at the outline's edge, nothing is concluded
TREE_MAX_BESIDE = 0.1       # share of the cells beside a patch that may stand as high as it does
TREE_REMNANT_M2 = 4.0       # smaller leftovers against a removed crown are removed with it ...
TREE_REMNANT_MAX_M2 = 12.0  # ... and larger ones up to this size when under TREE_REMNANT_CORE of their cells
TREE_REMNANT_CORE = 0.3     # are smooth themselves: a crown's top is smooth in spots, a tower's all over
CANOPY_CLASSES = (3, 10, 11, 12)    # EnviroAtlas land cover: tree canopy, alone or over something
STRUCTURE_CLASSES = (7, 10)         # structures, and canopy over structures
# A crown, and no roof. A dense crown is solid too (no ground return under it, the lowest return
# metres up), so an outline with nothing on it but a tree passes KEEP_MIN_SOLID, and the tree test
# of roofed_part has no smooth roof under that outline to compare the crown with. What tells it
# from a building: a roof is smooth, and a roof under bare branches shows through them as a smooth
# lowest return; a crown is rough but for spots. Of the 113 footprints of Media whose solid cells
# the land cover calls canopy (TREE_SURE of them) and no structure, four are crowns over a garden
# or a patio (review findings RG-01, G-04): 0 to 0.21 of their solid cells are smooth. The 109
# others are sheds, garages and roof edges under crowns: 0.62 to 1.0. The limit lies between the
# two. Cells without any return count as smooth here: they may be a dark roof.
CROWN_MAX_SMOOTH = 0.4


def roof_evidence(geoms, layers: dict, origin, res: float = lidar.RES_M, *,
                  landcover: np.ndarray | None = None) -> list[dict]:
    """What the LiDAR holds under each footprint: one dict per geometry, in order.

    {"cells": cells whose centre is inside, "solid": share of the cells that have a return whose
    roof surface is defined (no ground return, lowest return 2 m up or more), "roof": share of
    all cells on the smooth roof mask, "roof_m2", "empty": share without any return, "measured":
    share with a return, "keep": bool, "smooth": share of the solid cells whose surface is smooth
    or continues a smooth one (not SRC_ROUGH; None without a solid cell), "canopy", "structure":
    shares of the solid cells that the land cover calls tree canopy and a structure (None without
    `landcover`: EnviroAtlas classes on the grid's lattice), "crown": bool}.

    keep is False when under KEEP_MIN_SOLID of the measured cells are solid, unless under
    KEEP_MIN_MEASURED of the cells were measured at all (nothing can be said; kept). A footprint
    too small to hold a cell centre is kept.

    crown is True when what is solid under the footprint is a tree and not a roof: under
    CROWN_MAX_SMOOTH of its solid and unmeasured cells are smooth or unmeasured, and the land
    cover calls the solid cells canopy (TREE_SURE of them) and not a structure (under
    1 - TREE_SURE). Never without land cover. roofed_part cannot see such a crown: it knows a tree
    by standing above the smooth roof of its footprint, and here there is none."""
    surface, roof, empty, source = layers["surface"], layers["roof"], layers["empty"], layers["source"]
    out = []
    for geom in geoms:
        r0, r1, c0, c1 = _cells(geom.bounds, origin, res, surface.shape)
        win_origin = (origin[0] + c0 * res, origin[1] - r0 * res)
        inside = _inside(geom, win_origin, res, (r1 - r0, c1 - c0))
        n = int(inside.sum())
        if n == 0:
            out.append({"cells": 0, "solid": None, "roof": None, "roof_m2": 0.0, "empty": None, "measured": None,
                        "keep": True, "smooth": None, "canopy": None, "structure": None, "crown": False})
            continue
        solid_cells = inside & np.isfinite(surface[r0:r1, c0:c1])
        n_empty = int((inside & empty[r0:r1, c0:c1]).sum())
        n_solid = int(solid_cells.sum())
        n_roof = int((inside & roof[r0:r1, c0:c1]).sum())
        n_smooth = int((solid_cells & (source[r0:r1, c0:c1] != SRC_ROUGH)).sum())
        measured = (n - n_empty) / n
        solid = n_solid / max(n - n_empty, 1)
        canopy = structure = None
        if landcover is not None and n_solid:
            classes = landcover[r0:r1, c0:c1][solid_cells]
            canopy = float(np.isin(classes, CANOPY_CLASSES).mean())
            structure = float(np.isin(classes, STRUCTURE_CLASSES).mean())
        crown = bool(canopy is not None and canopy >= TREE_SURE and structure < 1.0 - TREE_SURE
                     and n_smooth + n_empty < CROWN_MAX_SMOOTH * (n_solid + n_empty))
        out.append({"cells": n, "solid": round(solid, 3), "roof": round(n_roof / n, 3),
                    "roof_m2": round(n_roof * res * res, 1), "empty": round(n_empty / n, 3),
                    "measured": round(measured, 3), "keep": bool(measured < KEEP_MIN_MEASURED or solid >= KEEP_MIN_SOLID),
                    "smooth": round(n_smooth / n_solid, 3) if n_solid else None,
                    "canopy": None if canopy is None else round(canopy, 3),
                    "structure": None if structure is None else round(structure, 3), "crown": crown})
    return out


def roofed_part(footprint, surface: np.ndarray, source: np.ndarray, empty: np.ndarray, win_origin,
                res: float = lidar.RES_M, *, thick: np.ndarray | None = None, covered: np.ndarray | None = None,
                landcover: np.ndarray | None = None, top: np.ndarray | None = None, reach_m: float = OPEN_REACH_M,
                min_open_m2: float = OPEN_MIN_M2):
    """The part of a footprint that is built on, and its roof surface without the trees.

    footprint: shapely polygon in local metres. surface, source, empty (and thick): windows of
    the roof_layers grids that cover the footprint with some metres to spare (a tree is known
    by reaching past the outline); win_origin = (west, north) of the window. covered: bool
    window, cells inside any footprint of the area (a rough patch that continues onto a
    neighbour's footprint is a shared roof, not a tree); None takes this footprint alone.
    landcover: uint8 window of EnviroAtlas classes on the same cells, or None. top: window of the
    highest return (roof_layers "top"), or None: with it a patch at the outline's edge is known
    for a crown when the highest return stays as high on the ground beside it.

    Returns (plan, surface, info): plan is the footprint without its open ground (a shapely
    polygon or multipolygon, empty when nothing is roofed), surface a copy of the window with
    tree cells set to NaN, info {"open_m2": area cut out, "tree_m2": area of tree cells inside
    the footprint, "partial": something was cut}."""
    import shapely

    surface = np.array(surface, dtype=np.float32, copy=True)
    inside = _inside(footprint, win_origin, res, surface.shape)
    if not inside.any():
        inside = _inside(footprint, win_origin, res, surface.shape, all_touched=True)
    cell = res * res
    info = {"open_m2": 0.0, "tree_m2": 0.0, "partial": False}
    tree = np.zeros(surface.shape, dtype=bool)
    rough = (source == SRC_ROUGH) & np.isfinite(surface)
    smooth_roof = inside & np.isfinite(surface) & ~rough
    if thick is not None and smooth_roof.any():
        level = float(np.median(surface[smooth_roof]))
        with np.errstate(invalid="ignore"):
            above = np.isfinite(surface) & (surface - level >= TREE_ABOVE_M)
        # Suspects: rough cells, and cells whose surface is the highest return with another return far
        # below it (a crown whose top happens to be smooth), where they stand above the roof
        suspect = above & (rough | (thick & ((source == SRC_TOP) | (source == SRC_TOP_EDGE))))
        labels, count = _label(suspect, connectivity=8) if (suspect & inside).any() else (None, 0)
        elsewhere = ~(_dilate(inside) if covered is None else (covered | _dilate(inside)))
        for k in (np.unique(labels[inside & suspect]) if count else ()):
            patch = labels == k
            n = float(patch.sum())
            thickness = float(thick[patch].mean())
            outside = float((patch & elsewhere).sum()) / n
            canopy = 0.0 if landcover is None else float(np.isin(landcover[patch], CANOPY_CLASSES).mean())
            is_tree = thickness >= TREE_MIN_THICK and (outside >= TREE_MIN_OUTSIDE or canopy >= TREE_MIN_CANOPY)
            if not is_tree and float(rough[patch].mean()) >= TREE_SURE and canopy >= TREE_SURE:
                is_tree = True  # a crown too dense for a pulse to pass, where the land cover maps canopy
            if not is_tree and top is not None:
                # Beside a tower the highest return falls to the ground; a crown goes on past the outline
                # (over open ground the roof surface ends there, because the ground shows through it)
                beyond = _dilate(patch, TREE_BEYOND_CELLS) & elsewhere
                if beyond.sum() >= TREE_BEYOND_MIN_CELLS:
                    with np.errstate(invalid="ignore"):
                        is_tree = bool((top[beyond] - level >= TREE_ABOVE_M).mean() >= TREE_MIN_CANOPY)
            if not is_tree and thickness >= TREE_SURE:
                # Every cell holds something far below its top. If nothing beside the patch stands as
                # high, it is a crown (or a mast) alone above the roof; the rim of a tower has the tower
                rim = _dilate(patch) & ~patch & np.isfinite(surface)
                beside = surface[rim]
                is_tree = bool(beside.size == 0 or float(
                    (beside >= float(np.median(surface[patch])) - TREE_ABOVE_M).mean()) < TREE_MAX_BESIDE)
            if is_tree:
                tree |= patch
        if tree.any():
            # What is left standing against a removed crown and is too small to be a part of the
            # building goes with it, or it would seed the fill of the cells around it
            left, count = _label(above & ~tree, connectivity=8)
            if count:
                sizes = np.bincount(left.ravel(), minlength=count + 1)
                core = np.bincount(left[(source == SRC_TOP) | (source == SRC_LOW)], minlength=count + 1)
                touching = np.unique(left[_dilate(tree) & (left > 0)])
                for k in touching:
                    if sizes[k] * cell < TREE_REMNANT_M2 or (sizes[k] * cell < TREE_REMNANT_MAX_M2
                                                             and core[k] < TREE_REMNANT_CORE * sizes[k]):
                        tree |= left == k
        surface[tree] = np.nan
        info["tree_m2"] = round(float((tree & inside).sum()) * cell, 1)
    evidence = inside & (np.isfinite(surface) | empty | tree)
    if not evidence.any():
        return shapely.Polygon(), surface, {**info, "open_m2": round(float(footprint.area), 1), "partial": True}
    k = max(int(np.ceil(reach_m / res)), 1)
    far = inside & ~_dilate(evidence, k)
    cut = _dilate(far, k) & inside & ~evidence
    if cut.any():
        labels, count = _label(cut, connectivity=4)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        keep = np.zeros(count + 1, dtype=bool)
        keep[1:] = sizes[1:] * cell >= min_open_m2
        cut = keep[labels]
    plan = footprint
    if cut.any():
        gone = shapely.union_all(_mask_polygons(_dilate(cut, 2) & ~evidence | cut, win_origin, res, connectivity=8))
        gone = squared(gone, res, angle=axis_angle(footprint), box=False, largest=False)
        plan = shapely.union_all([g for g in _polys(footprint.difference(gone)) if g.area >= PLAN_MIN_M2])
        info["open_m2"] = round(float(footprint.area - plan.area), 1)
        info["partial"] = True
    return plan, surface, info


# ---------------------------------------------------------------- step 4: roofs the footprint file missed
ADD_MIN_M2 = 25.0           # smaller pieces of roof are sheds the map can do without, or noise
ADD_GAP_M = 1.5             # roof this close to a footprint is that building's own edge
# What tells a roof from the other smooth things that stand 2 m up with no ground return under
# them (judged on the 356 pieces of 25 m2 or more in Media's frames, each looked at):
ADD_MIN_CORE = 0.5          # share of the piece's cells that are smooth themselves, not just next to a
                            # smooth cell. Roofs: 0.53 to 0.9; hedges, tree rows, crown tops: 0.2 to 0.5
ADD_MIN_FILL = 0.87         # cells of the piece over cells of its outline closed by 1 m: every lacy
                            # piece below this was a crown but one shed
ADD_MIN_WIDTH_M = 4.0       # narrower pieces are hedges, walls, a bus or a trailer (2.6 m wide) ...
ADD_VEHICLE_MAX_H_M = 4.5   # ... unless they stand higher than a vehicle
ADD_MAX_ASPECT = 2.5        # a piece taller than this many times the side of a square of its area is the
                            # flat top of a conifer, not a building
ADD_SMALL_M2 = 45.0         # a piece under this area and under ADD_LOW_M is as likely a box truck or a
ADD_LOW_M = 3.5             # trailer as a garage: it is added only if the land cover shows a structure
ADD_MAX_BARRIER = 0.5       # share lying on a road or a railway: a bridge deck, a train, a bus
# Clipped hedges and rows of evergreens are smooth, solid and often flat-topped: to the LiDAR they
# are long sheds. Of the nine found among the 139 added pieces of 50 m2 or more, seven stood free,
# under ADD_HEDGE_WIDTH_M wide (4.1 to 6.6 m), at least ADD_HEDGE_ASPECT times as long (2.3 to 6
# times), under ADD_HEDGE_MAX_H_M high (2.5 to 6.1 m) and unknown to the land cover. The real
# pieces of that shape (roof edges, porches, covered walks) stand against a footprint, and the
# free-standing garages and trailers measured were at most 2.1 times as long as wide.
ADD_HEDGE_WIDTH_M = 7.0
ADD_HEDGE_ASPECT = 2.2
ADD_HEDGE_MAX_H_M = 7.0
# The crown of a dense evergreen is a smooth dome. A free-standing piece under ADD_PLANAR_MAX_M2
# is a simple roof of one to four planes, and its two best planes hold at least this share of
# its cells (roofs: 0.53 and up; the dome and the hedges measured 0.44 to 0.48)
ADD_PLANAR_MAX_M2 = 100.0
ADD_MIN_PLANE_SHARE = 0.5
ADD_PLANE_TOL_M = 0.2
# The crown of a single dense conifer or evergreen shrub passes both tests: on 0.5 m cells its faces
# are smooth and two planes hold half of it (Media's four: 28 to 38 m2, ADD_MIN_CORE 0.53 to 0.64,
# ADD_MIN_PLANE_SHARE 0.54 to 0.72). The photo tells it from a shed: taken in January, it is green
# only where something is green in winter. A free-standing piece under ADD_CROWN_MAX_M2 whose median
# NDVI in the photo is ADD_CROWN_NDVI or more is such a crown (review finding G-04; needs the
# photo's near-infrared band: `ndvi`). Media's four measure 0.57 to 0.64; the crowns the other
# tests reject 0.5 to 0.74; roofs 0.04, lawns 0.30. The size: a larger piece that is green in the
# photo is a house built since on a wooded lot (Media has one of 93 m2 at 0.50 and one of 176 m2
# at 0.54), and a crown that large is lumpy and fails the tests above.
ADD_CROWN_NDVI = 0.5
ADD_CROWN_MAX_M2 = 45.0
ADD_BOX_FILL = 0.85         # a piece filling this much of its rotated rectangle becomes that rectangle
# Straight walls for outlines traced from cells (straight_walls; the options "straight_added" and
# "straight_levels"). The roof mask ends in cells that come and go with the plane test of
# roof_layers, one cell either side of a wall, so a jog of up to STRAIGHT_CELLS cells (1 m) is
# the mask's and not the building's. (Tried on Media's 183 added pieces: 1.5 cells left a median
# of 8 corners before the cut against the footprints, 2 cells leave 6.) An added piece takes its
# wall directions from the nearest footprint within ADD_AXIS_REACH_M (the buildings of a lot
# stand square to each other: an extension to its house, a garage to the street), unless its
# own outline runs straighter along the axes of its own rectangle or of its own edges.
STRAIGHT_CELLS = 2
ADD_AXIS_REACH_M = 15.0
# "new_since_photo": the land cover (summer 2022) shows no structure there. It also misses the
# houses built between the photo (January 2021) and then: 8 of the 29 added pieces whose place is
# an empty lot in the photo. Seven of the eight stand free and measure 100 m2 or more, and of the
# 13 free-standing pieces that large only one is in the photo: those are flagged too.
ADD_NEW_FREE_M2 = 100.0
# The land cover is mapped from leaf-on imagery: under a crown it sees the crown (classes 3, 11
# and 12: canopy with no structure known under it), and a garage under a tree reads as no
# structure. 24 of the 34 free-standing pieces flagged new under canopy in Media's frames are old
# garages plainly in the photo (review finding V-verify-shapes-01). And "no structure" is not "no
# building": the decks, terraces, courtyards and porches that stand against a building are what
# the land cover leaves out of its structures, and it calls them pavement (West End Flats' pool
# terrace: 63 % pavement, 9 % structure; findings L-06, G-09). With the photo's own NDVI (`ndvi`)
# the flag is settled where the land cover's structures cannot:
# - shares are taken over the cells the land cover could see;
# - where canopy hid ADD_NEW_HIDDEN of the piece, the winter photo decides alone: under
#   ADD_NEW_NDVI something built or bare showed through the branches (roofs and pavement measure
#   0.04, the ground under bare crowns 0.32): the piece is in the photo. Of the 24 garages 22
#   measure under it (0.05 to 0.29);
# - a piece that stands against a footprint building is new where the land cover saw open ground
#   in its place (GROUND_CLASSES on half of what it saw: lawn, scrub or the bare soil of a
#   building site), or the photo shows vegetation there (ADD_NEW_NDVI). The photo alone does not
#   do here: a lawn in January measures 0.30 at the median, and of 12 such pieces looked at in
#   the photo the 10 that are new measure 0.21 to 0.30.
# The photo's band cannot tell a roof from what else is grey in January: pavement, and the bare
# floor of a wood. So one sign is asked before it: a piece of ADD_NEW_FREE_M2 or more on which the
# land cover shows a structure on under ADD_NEW_NO_STRUCTURE of its cells stays new, attached or
# not. A building of that size that stood in 2022 is known to the land cover at least at its rim
# (West End Flats' terrace: 0.12); of the 24 pieces over 60 m2 that the signs above cleared in
# Media, each looked at in the photo (review finding R-roofs-01), the five this holds back are
# two car parks, two wooded lots and a yard (0.0 and 0.01), and none of the 15 that are in the
# photo (0.08 at the least among those of 100 m2). At 0.1 it would hold back a house that is in
# the photo; from 60 m2 three more that are.
# No sign knows a smaller house built since on pavement, one on the place of a demolished
# building (an old roof in the photo), or one of which the land cover knows a part: those are for
# the reviewed list of photo overrides. ADD_NEW_NDVI lies where the values crowd: of the 104
# pieces of Media the photo is asked about, 10 measure within 0.02 of it (at 0.28: five flags
# more, at 0.25: fifteen more, at 0.35: seven fewer).
HIDING_CLASSES = (3, 11, 12)
GROUND_CLASSES = (4, 5, 6)
ADD_NEW_HIDDEN = 0.5
ADD_NEW_NDVI = 0.3
ADD_NEW_NO_STRUCTURE = 0.05
ROAD_CLASSES = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
                "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
                "pedestrian", "busway", "bus_guideway", "road")
ROAD_HALF_WIDTH_M = 5.0     # a street's carriageway either side of its centre line
RAIL_HALF_WIDTH_M = 4.0     # a track, with the width of a car body


def axis_angle(geom) -> float:
    """The direction of a building outline's walls, in degrees counter-clockwise from east,
    within [0, 90): the length-weighted mean direction of its edges, taken modulo a right angle
    (so the two wall directions of a rectangular plan count as one)."""
    import shapely

    coords = shapely.get_coordinates(shapely.boundary(geom))
    if len(coords) < 2:
        return 0.0
    parts = [np.asarray(r.coords) for g in _polys(geom) for r in (g.exterior, *g.interiors)]
    de = np.concatenate([np.diff(c[:, 0]) for c in parts])
    dn = np.concatenate([np.diff(c[:, 1]) for c in parts])
    w = np.hypot(de, dn)
    th = np.arctan2(dn, de)
    angle = float(np.degrees(np.arctan2((w * np.sin(4 * th)).sum(), (w * np.cos(4 * th)).sum()) / 4) % 90.0)
    return 0.0 if angle > 90.0 - 1e-6 else angle


def _long_side(rect) -> float:
    """The direction of the longest side of a rectangle (shapely polygon), degrees
    counter-clockwise from east."""
    xy = np.asarray(rect.exterior.coords)[:4]
    edges = np.diff(np.vstack([xy, xy[:1]]), axis=0)
    longest = edges[int(np.argmax(np.hypot(edges[:, 0], edges[:, 1])))]
    return float(np.degrees(np.arctan2(longest[1], longest[0])))


def squared(geom, res: float = lidar.RES_M, notch_m: float = 1.0, *, angle: float | None = None,
            box: bool = True, largest: bool = True):
    """A blob traced from grid cells as an outline with square corners.

    The axes are those of the blob's minimum rotated rectangle, or `angle` (degrees
    counter-clockwise from east) when given. With `box`, a blob that fills ADD_BOX_FILL of its
    rectangle becomes that rectangle (shrunk about its centre to the blob's own area). Any
    other is redrawn on a grid turned to the axes, with notches and spurs narrower than
    `notch_m` removed, so every corner is a right angle. Returns a shapely polygon: the largest
    piece, should the blob fall apart, or with largest=False all pieces (possibly a
    multipolygon, possibly empty). An input too small to redraw is returned as it is."""
    import shapely
    from rasterio.features import rasterize, shapes
    from rasterio.transform import Affine
    from shapely import affinity
    from shapely.geometry import shape as to_shape

    if geom is None or geom.is_empty:
        return geom
    centre = geom.centroid
    if angle is None:
        rect = geom.minimum_rotated_rectangle
        if rect.geom_type != "Polygon" or rect.area <= 0:
            return geom
        angle = _long_side(rect)
        if box and geom.area / rect.area >= ADD_BOX_FILL:
            k = float(np.sqrt(geom.area / rect.area))
            return affinity.scale(rect, k, k, origin=rect.centroid)
    turned = affinity.rotate(geom, -angle, origin=centre)
    step = res / 2.0
    minx, miny, maxx, maxy = turned.bounds
    pad = 4
    W = int(np.ceil((maxx - minx) / step)) + 2 * pad
    H = int(np.ceil((maxy - miny) / step)) + 2 * pad
    tf = Affine(step, 0, minx - pad * step, 0, -step, maxy + pad * step)
    mask = rasterize([(turned, 1)], out_shape=(H, W), transform=tf, fill=0, dtype="uint8").astype(bool)
    r = max(int(round(notch_m / step / 2)), 1)
    mask = _erode(_dilate(mask, r), r)   # close notches
    mask = _dilate(_erode(mask, r), r)   # remove spurs
    if not mask.any():
        return geom if largest else shapely.Polygon()
    pieces = [to_shape(g) for g, _ in shapes(mask.astype(np.uint8), mask=mask, transform=tf, connectivity=4)]
    out = max(pieces, key=lambda g: g.area) if largest else shapely.union_all(pieces)
    return affinity.rotate(out, angle, origin=centre)


def _straight_ring(xy: np.ndarray, tol: float):
    """One ring of an outline, in axes turned so that the walls run along x and y, with straight
    walls: (ring as an unclosed list of points or None, the length of it that runs along an axis).

    The ring is cut where it bends (Douglas-Peucker at `tol`, starting at its corner furthest
    from the middle). A stretch between two bends whose steps, taken together, depart from an
    axis by `tol` or less over its length becomes a wall on that axis, placed at the mean of
    the steps; neighbouring walls of one axis within `tol` of each other become one. Any other
    stretch stays the straight line between its ends. None: fewer than three points are left."""
    from shapely.geometry import LineString

    pts = np.asarray(xy, dtype=np.float64)[:-1, :2]
    n = len(pts)
    if n < 4:
        return None, 0.0
    start = int(np.argmax(np.hypot(*(pts - pts.mean(axis=0)).T)))
    closed = np.vstack([np.roll(pts, -start, axis=0), pts[start:start + 1]])
    simple = np.asarray(LineString(closed).simplify(tol, preserve_topology=False).coords)
    keep, i = [], 0
    for point in simple[:-1]:                       # the bends, as indexes into the ring
        while closed[i, 0] != point[0] or closed[i, 1] != point[1]:
            i += 1
        keep.append(i)
        i += 1
    keep.append(n)
    if len(keep) < 4:
        return None, 0.0
    lines = []                                       # [axis "x" | "y" | None, place, weight, first, last index]
    for a, b in zip(keep[:-1], keep[1:]):
        steps = closed[a:b + 1]
        span = np.abs(steps[-1] - steps[0])
        k = 0 if span[0] >= span[1] else 1           # the axis the stretch runs along: 0 is x
        # The wall is the middle of its stretch: the ends are bends, often a cell out of line, and belong
        # to the corners (the roof mask rounds them)
        middle = (steps[:-1] + steps[1:]) / 2        # the middles of the cells' steps
        run = np.abs(np.diff(steps[:, k]))           # ... and how far each runs along the axis
        if span[k] > 3 * tol:
            low, high = sorted((steps[0, k], steps[-1, k]))
            inner = (middle[:, k] >= low + tol) & (middle[:, k] <= high - tol)
            if run[inner].sum() > 0:
                middle, run = middle[inner], run[inner]
        line = [None, 0.0, 0.0, a, b]
        if run.sum() > 0:
            # Where the wall lies: the mean of the steps. How far it departs from the axis over its length:
            # by the median slope between steps a third of the stretch apart or more. On the steps of a
            # straight edge of the grid that is the edge's own slope, wherever the stretch begins and ends
            # (a line fitted through them tilts with every step cut off at an end).
            place = float((middle[:, 1 - k] * run).sum() / run.sum())
            apart = middle[None, :, k] - middle[:, None, k]
            pairs = np.abs(apart) >= max((middle[:, k].max() - middle[:, k].min()) / 3, 1e-9)
            if pairs.any():
                slope = float(np.median((middle[None, :, 1 - k] - middle[:, None, 1 - k])[pairs] / apart[pairs]))
            else:
                slope = span[1 - k] / span[k]
            if abs(slope) * span[k] <= tol or span[1 - k] <= tol:
                line = ["x" if k == 0 else "y", place, float(run.sum()), a, b]
        lines.append(line)
    merged = True
    while merged and len(lines) > 2:
        merged = False
        for i in range(len(lines)):
            j = (i + 1) % len(lines)
            first, second = lines[i], lines[j]
            if first[0] is not None and first[0] == second[0] and abs(first[1] - second[1]) <= tol:
                weight = first[2] + second[2]
                one = [first[0], (first[1] * first[2] + second[1] * second[2]) / weight, weight, first[3], second[4]]
                lines = lines[:i] + [one] + lines[j + 1:] if j > i else [one] + lines[1:-1]
                merged = True
                break
    ring = []
    for i, first in enumerate(lines):
        second = lines[(i + 1) % len(lines)]
        corner = closed[first[4] % n]
        if first[0] is None and second[0] is None:
            ring.append((corner[0], corner[1]))
        elif first[0] is not None and second[0] is not None:
            if first[0] != second[0]:
                ring.append((second[1], first[1]) if first[0] == "x" else (first[1], second[1]))
            elif first[0] == "x":                    # two walls of one axis, further apart than `tol`: a jog between them
                ring += [(corner[0], first[1]), (corner[0], second[1])]
            else:
                ring += [(first[1], corner[1]), (second[1], corner[1])]
        else:
            # a wall on an axis meets a slanted one: at the point of the slanted line that lies on the
            # wall's line, if that is on the slanted wall's nearer half; else with a jog at the bend
            wall, slanted_first = (second, True) if first[0] is None else (first, False)
            far = closed[first[3]] if slanted_first else closed[second[4] % n]
            k = 1 if wall[0] == "x" else 0
            span = far[k] - corner[k]
            t = (wall[1] - corner[k]) / span if abs(span) > 1e-9 else np.inf
            if abs(t) <= 0.5:
                meet = corner + t * (far - corner)
                ring.append((meet[0], meet[1]))
            else:
                on_wall = (corner[0], wall[1]) if wall[0] == "x" else (wall[1], corner[1])
                ring += [(corner[0], corner[1]), on_wall] if slanted_first else [on_wall, (corner[0], corner[1])]
    out = []
    for point in ring:
        if not out or abs(point[0] - out[-1][0]) > 1e-9 or abs(point[1] - out[-1][1]) > 1e-9:
            out.append(point)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= 1e-9 and abs(out[0][1] - out[-1][1]) <= 1e-9:
        out.pop()
    # a point left on a straight line (where a wall between two others came to nothing) is no corner
    corners = [b for a, b, c in zip(out[-1:] + out[:-1], out, out[1:] + out[:1])
               if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) > 1e-9]
    if len(corners) < 3:
        return None, 0.0
    steps = np.abs(np.diff(np.asarray(corners + corners[:1]), axis=0))
    return corners, float(steps.sum(axis=1)[steps.min(axis=1) <= 1e-9].sum())


def _straight(geom, angle: float, tol_m: float):
    """One pass of straight_walls: (the outline with every ring redrawn by _straight_ring, the
    share of its length that runs along the two axes)."""
    import shapely
    from shapely import affinity
    from shapely.geometry import Polygon

    if geom is None or geom.is_empty:
        return geom, 0.0
    centre = geom.centroid
    made, along, around = [], 0.0, 0.0
    for g in _polys(affinity.rotate(geom, -angle, origin=centre)):
        shell, on_axes = _straight_ring(np.asarray(g.exterior.coords), tol_m)
        poly = None
        if shell is not None:
            holes = [_straight_ring(np.asarray(r.coords), tol_m)[0] for r in g.interiors]
            poly = Polygon(shell, [h for h in holes if h is not None])
            if not poly.is_valid:
                poly = Polygon(shell)
            if not poly.is_valid or poly.area <= 0:
                poly = None                         # the walls cross each other: the bends alone are kept
        if poly is None:
            poly, on_axes = g.simplify(tol_m), 0.0
        made.append(poly)
        along += on_axes
        around += float(poly.exterior.length)
    if not made:
        return geom, 0.0
    out = made[0] if len(made) == 1 else shapely.union_all(made)
    return affinity.rotate(out, angle, origin=centre), (along / around if around > 0 else 0.0)


def _walls(geom, angle: float, tol_m: float):
    """(straight_walls(geom, angle, tol_m), the share of its outline that runs along the axes)."""
    shape, share = _straight(geom, angle, tol_m)
    if shape is None or shape.is_empty:
        return shape, 0.0
    half = tol_m / 2
    tidy = shape.buffer(half, join_style="mitre").buffer(-2 * half, join_style="mitre").buffer(half, join_style="mitre")
    if tidy.is_empty:
        return tidy, 0.0
    return _straight(tidy, angle, tol_m)


def straight_walls(geom, angle: float, tol_m: float = STRAIGHT_CELLS * lidar.RES_M):
    """An outline traced from grid cells, redrawn with straight walls along two axes.

    geom: shapely polygon or multipolygon (the outline of a set of cells); angle: the direction
    of one of the two wall axes, degrees counter-clockwise from east; tol_m: STRAIGHT_CELLS cells.

    Each ring is cut where it bends, and every stretch between two bends that departs from an
    axis by no more than `tol_m` becomes a wall on that axis, placed where the steps of the cells
    lie on average; walls of one axis within `tol_m` of each other become one. So a jog under
    `tol_m` is gone, and where two such walls meet the corner is a right angle. A stretch that
    departs further is a wall that does not follow the axes (a canted bay, a wing turned against
    the rest) and is drawn as the straight line between its ends: a wrong `angle` costs right
    angles, not straight walls. Notches and spurs narrower than `tol_m` are then closed and cut
    off. A ring whose walls would cross keeps its bends and is not straightened; a hole that
    collapses is closed. Returns a polygon or multipolygon, empty when the outline is nowhere
    `tol_m` wide."""
    return _walls(geom, angle, tol_m)[0]


def _closed(geom, reach: float):
    """A geometry with every gap narrower than 2 * reach closed (grown and shrunk again, corners
    kept square)."""
    return geom.buffer(reach, join_style="mitre").buffer(-reach, join_style="mitre")


def _added_walls(blob, res: float, axes):
    """The cell outline of a piece of roof as a plan with straight walls (straight_walls), on the
    one of the `axes` (degrees) along which most of its outline then runs, counted in tenths of
    its length; of several that do equally well the first (so the order of `axes` is an order
    of trust). Its largest piece, without holes (open ground inside a building is cut out later,
    by roofed_part). None when nothing is left."""
    from shapely.geometry import Polygon

    best = None
    for angle in axes:
        shape, share = _walls(Polygon(blob.exterior), angle, STRAIGHT_CELLS * res)
        parts = _polys(shape)
        if parts and (best is None or round(share, 1) > best[0]):
            best = (round(share, 1), Polygon(max(parts, key=lambda g: g.area).exterior))
    return None if best is None else best[1]


def lidar_id(east: float, north: float, taken=()) -> int:
    """A stable nine-digit id for a building found in the LiDAR, from its position rounded to
    whole metres (the footprint file's ids are hashes of the same kind, footprints.object_ids).
    `taken`: ids already in use; a clash is resolved by rehashing."""
    import hashlib

    key = f"lidar:{int(round(east))}:{int(round(north))}"
    attempt = 0
    taken = set(taken)
    while True:
        text = key if attempt == 0 else f"{key}|{attempt}"
        value = 100_000_000 + int(hashlib.sha1(text.encode()).hexdigest()[:15], 16) % 900_000_000
        if value not in taken:
            return value
        attempt += 1


def plane_share(surface: np.ndarray, mask: np.ndarray, tol_m: float = ADD_PLANE_TOL_M, tries: int = 60) -> float:
    """How much of a patch of surface its two best planes explain: the share of the cells of
    `mask` (that have a surface) lying within `tol_m` of one of them. A gable gives 0.8 and
    more, a house with many dormers about 0.5, a dome or a cone under that.

    The planes tried are the local planes (plane_fit) at up to `tries` smooth cells spread evenly
    over the patch, so the result is deterministic. The second plane is the best on the cells the
    first leaves."""
    rr, cc = np.nonzero(mask & np.isfinite(surface))
    if rr.size < 12:
        return 0.0
    v = surface[rr, cc].astype(np.float64)
    d_col, d_row, resid = plane_fit(np.where(mask, surface, np.nan))
    with np.errstate(invalid="ignore"):
        ok = np.flatnonzero(resid[rr, cc] < MAX_PLANE_RESID_M)
    if ok.size == 0:
        return 0.0
    picks = ok[np.unique(np.linspace(0, ok.size - 1, min(tries, ok.size)).astype(np.intp))]
    left = np.ones(v.size, dtype=bool)
    total = 0
    for _ in range(2):
        best = None
        for k in picks:
            if not left[k]:
                continue
            plane = v[k] + d_col[rr[k], cc[k]] * (cc - cc[k]) + d_row[rr[k], cc[k]] * (rr - rr[k])
            inliers = left & (np.abs(plane - v) < tol_m)
            if best is None or inliers.sum() > best.sum():
                best = inliers
        if best is None:
            break
        total += int(best.sum())
        left &= ~best
    return total / v.size


def new_since_photo(structure, attached: bool, area_m2: float, hidden=None, ground=None, ndvi=None) -> bool:
    """Whether a roof without a footprint is probably newer than the photo (see ADD_NEW_FREE_M2 and
    HIDING_CLASSES for the measurements behind the rule).

    structure, hidden, ground: the shares of the piece the land cover calls a structure, canopy
    with no structure known under it, and open ground (None without land cover); attached: it
    stands against a footprint building; ndvi: its median NDVI in the winter photo, None or NaN
    where the photo's near-infrared band is not at hand or has no data.

    Without `ndvi` (or without land cover): new when the land cover shows a structure on under
    half of it, or when it stands free and measures ADD_NEW_FREE_M2 or more. With both, a piece
    that is new by that rule is cleared (never the other way round), unless it measures
    ADD_NEW_FREE_M2 or more and the land cover shows a structure on under ADD_NEW_NO_STRUCTURE
    of it (a car park and the floor of a bare wood are as grey in the photo as a roof):
    - where canopy hid ADD_NEW_HIDDEN of it from the land cover, by the photo alone: under
      ADD_NEW_NDVI something built or bare showed through the branches;
    - else, standing free: when the land cover shows a structure on half of what it could see
      of it (and it is not large);
    - else, against a footprint building: unless the land cover saw open ground on half of what
      it could see of it, or the photo shows vegetation there (ADD_NEW_NDVI)."""
    large = not attached and area_m2 >= ADD_NEW_FREE_M2
    new = bool((structure is not None and structure < 0.5) or large)
    if not new or structure is None or hidden is None or ground is None or ndvi is None or not np.isfinite(ndvi):
        return new
    if area_m2 >= ADD_NEW_FREE_M2 and structure < ADD_NEW_NO_STRUCTURE:
        return True
    if hidden >= ADD_NEW_HIDDEN:
        return bool(ndvi >= ADD_NEW_NDVI)
    seen = 1.0 - hidden
    if attached:
        return bool(ground / seen >= 0.5 or ndvi >= ADD_NEW_NDVI)
    return bool(structure / seen < 0.5 or large)


def missed_roofs(layers: dict, origin, geoms, res: float = lidar.RES_M, *, landcover: np.ndarray | None = None,
                 exclude=(), region=None, min_m2: float = ADD_MIN_M2, gap_m: float = ADD_GAP_M,
                 straight: bool = False, ndvi: np.ndarray | None = None):
    """Roofs the LiDAR shows and no footprint covers.

    layers: roof_layers(...); geoms: the footprints that are kept (shapely, local metres);
    landcover: EnviroAtlas classes on the LiDAR lattice, or None; exclude: shapely polygons no
    building stands on (roads and railways at their width: see barriers); region: a shapely
    polygon outside which pieces are ignored (they are neither added nor listed as rejected);
    ndvi: the winter photo's NDVI on the LiDAR lattice (float, NaN where unknown), or None.

    A piece is a connected part of the roof mask more than `gap_m` outside every footprint, of
    `min_m2` or more. It is grown back over the roof cells between it and the footprints, so an
    extension stands against its building; pieces are taken largest first, and a cell that two
    of them reach belongs to the larger. Rejected ("why"):
      "on a road or railway"   a bridge deck, a train, a bus (ADD_MAX_BARRIER of it on `exclude`)
      "not smooth"             under ADD_MIN_CORE of its cells are smooth themselves: a hedge, a
                               row of trees, the top of a crown
      "ragged"                 lacy (ADD_MIN_FILL): smooth patches of a crown
      "narrow"                 under ADD_MIN_WIDTH_M wide and no higher than a vehicle
      "tall for its size"      the flat top of a conifer (ADD_MAX_ASPECT)
      "small and low"          under ADD_SMALL_M2 and ADD_LOW_M, and the land cover shows no
                               structure there: a box truck, a trailer (only with land cover)
      "hedge"                  free-standing, long, narrow and low (ADD_HEDGE_*), and the land
                               cover shows no structure there
      "not planar"             free-standing, under ADD_PLANAR_MAX_M2, and its two best planes
                               hold under ADD_MIN_PLANE_SHARE of it: the crown of an evergreen
      "evergreen"              free-standing, under ADD_CROWN_MAX_M2, and green in the winter
                               photo (median NDVI of ADD_CROWN_NDVI or more): a single conifer or
                               shrub, smooth and planar enough for a shed (only with `ndvi`)

    The outline of an added piece: its cells squared on the axes of their own rectangle
    (squared; every step of the grid along a wall that does not follow those axes stays a
    corner), or with `straight` its cells with straight walls (straight_walls) on the wall
    directions of the nearest footprint within ADD_AXIS_REACH_M, of its own rectangle or of its
    own edges, whichever leaves most of the outline along its axes; where straightening opens a
    slot under STRAIGHT_CELLS cells wide between a piece and a footprint, the slot is closed.
    Either way the outline is cut to what no footprint and no piece added before it covers.

    Returns (added, rejected): lists of {"geom": outline with square corners (shapely), "area_m2",
    "height_m": median roof height above the filled ground, "e", "n", "lc_structure": share of
    the piece the land cover calls a structure, "lc_canopy": share it calls canopy with no
    structure known under it, "lc_ground": share it calls open ground (all three None without
    land cover), "new_since_photo": a guess, right more often than not (new_since_photo(): the
    land cover shows no structure, or the piece stands free and measures ADD_NEW_FREE_M2 or
    more; with `ndvi` the winter photo is asked where a crown hid the piece in summer, and a
    piece against a footprint building is new only where open ground or vegetation was),
    "attached": it stands against a footprint, "width_m", "length_m"
    (the sides of its rotated rectangle), "core", "fill", "solidity", "thick", "plane_share"
    (None where it was not needed), "on_barrier", "ndvi": the median NDVI of its cells in the
    winter photo (None without `ndvi` or where the photo has no data), and for rejected ones
    "why"}, largest first."""
    import shapely
    from rasterio.features import rasterize

    roof, surface, filled, thick = layers["roof"], layers["surface"], layers["filled"], layers["thick"]
    smooth = (layers["source"] == SRC_TOP) | (layers["source"] == SRC_LOW)
    H, W = roof.shape
    tf = _transform(origin, res)
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if geoms:
        near = rasterize([(g.buffer(gap_m), 1) for g in geoms], out_shape=(H, W), transform=tf, fill=0,
                         dtype="uint8").astype(bool)
        covered = rasterize([(g, 1) for g in geoms], out_shape=(H, W), transform=tf, fill=0, dtype="uint8").astype(bool)
    else:
        near = np.zeros((H, W), bool)
        covered = near
    candidate = roof & ~near
    tree = shapely.STRtree(geoms) if geoms else None
    barrier = shapely.union_all(list(exclude)) if len(exclude) else None
    grow = int(np.ceil(gap_m / res)) + 1
    cell = res * res
    added, rejected = [], []
    pieces = [g for g in _mask_polygons(candidate, origin, res, connectivity=8)
              if g.area >= min_m2 and (region is None or region.intersects(g))]
    pieces.sort(key=lambda g: (-g.area, g.bounds))
    claimed = np.zeros((H, W), dtype=bool)          # the cells of the pieces added so far
    for piece in pieces:
        r0, r1, c0, c1 = _cells(piece.bounds, origin, res, (H, W), pad=grow + 2)
        win_origin = (origin[0] + c0 * res, origin[1] - r0 * res)
        own = _inside(piece, win_origin, res, (r1 - r0, c1 - c0)) & candidate[r0:r1, c0:c1]
        free = roof[r0:r1, c0:c1] & ~covered[r0:r1, c0:c1] & ~claimed[r0:r1, c0:c1]
        grown = own
        for _ in range(grow):
            grown = _dilate(grown) & free | grown
        attached = bool((_dilate(grown) & covered[r0:r1, c0:c1]).any())
        outline = shapely.union_all(_mask_polygons(grown, win_origin, res, connectivity=8))
        hull_area = float(outline.convex_hull.area)
        height = surface[r0:r1, c0:c1][grown] - filled[r0:r1, c0:c1][grown]
        height = height[np.isfinite(height)]
        box = outline.minimum_rotated_rectangle
        if box.geom_type == "Polygon":
            xy = np.asarray(box.exterior.coords)
            sides = (float(np.hypot(*(xy[1] - xy[0]))), float(np.hypot(*(xy[2] - xy[1]))))
            width, length = min(sides), max(sides)
        else:
            width = length = 0.0
        point = outline.representative_point()
        if region is not None and not region.contains(point):
            continue
        lc = None if landcover is None else landcover[r0:r1, c0:c1][grown]
        green = None
        if ndvi is not None:
            values = np.asarray(ndvi[r0:r1, c0:c1][grown], dtype=np.float64)
            values = values[np.isfinite(values)]
            green = round(float(np.median(values)), 3) if values.size else None
        entry = {"geom": outline, "area_m2": round(float(grown.sum()) * cell, 1),
                 "height_m": round(float(np.median(height)), 2) if height.size else None,
                 "e": round(point.x, 2), "n": round(point.y, 2),
                 "lc_structure": None if lc is None else round(float(np.isin(lc, STRUCTURE_CLASSES).mean()), 2),
                 "lc_canopy": None if lc is None else round(float(np.isin(lc, HIDING_CLASSES).mean()), 2),
                 "lc_ground": None if lc is None else round(float(np.isin(lc, GROUND_CLASSES).mean()), 2),
                 "attached": attached, "width_m": round(width, 1), "length_m": round(length, 1), "plane_share": None,
                 "solidity": round(float(outline.area) / hull_area, 2) if hull_area > 0 else 0.0,
                 "core": round(float((grown & smooth[r0:r1, c0:c1]).sum()) / float(grown.sum()), 2),
                 "fill": round(float(grown.sum()) / float(_erode(_dilate(np.pad(grown, 2), 2), 2).sum()), 2),
                 "thick": round(float(thick[r0:r1, c0:c1][grown].mean()), 2),
                 "on_barrier": 0.0 if barrier is None else round(float(outline.intersection(barrier).area / outline.area), 2)}
        entry["ndvi"] = green
        entry["new_since_photo"] = new_since_photo(entry["lc_structure"], attached, entry["area_m2"],
                                                   entry["lc_canopy"], entry["lc_ground"], green)
        tall = entry["height_m"] or 0.0
        why = None
        if entry["on_barrier"] >= ADD_MAX_BARRIER:
            why = "on a road or railway"
        elif entry["core"] < ADD_MIN_CORE:
            why = "not smooth"
        elif entry["fill"] < ADD_MIN_FILL:
            why = "ragged"
        elif width < ADD_MIN_WIDTH_M and tall < ADD_VEHICLE_MAX_H_M:
            why = "narrow"
        elif tall > ADD_MAX_ASPECT * float(np.sqrt(entry["area_m2"])):
            why = "tall for its size"
        elif (entry["area_m2"] < ADD_SMALL_M2 and tall < ADD_LOW_M and entry["lc_structure"] is not None
              and entry["lc_structure"] < 0.5):
            why = "small and low"
        elif not attached:
            unconfirmed = entry["lc_structure"] is None or entry["lc_structure"] < 0.5
            if (width < ADD_HEDGE_WIDTH_M and length >= ADD_HEDGE_ASPECT * width and tall < ADD_HEDGE_MAX_H_M
                    and unconfirmed):
                why = "hedge"
            elif entry["area_m2"] < ADD_PLANAR_MAX_M2:
                entry["plane_share"] = round(plane_share(surface[r0:r1, c0:c1], grown), 2)
                if entry["plane_share"] < ADD_MIN_PLANE_SHARE:
                    why = "not planar"
            if why is None and green is not None and green >= ADD_CROWN_NDVI and entry["area_m2"] < ADD_CROWN_MAX_M2:
                why = "evergreen"
        if why:
            rejected.append({**entry, "why": why})
            continue
        shape = None
        if straight:
            # (the cells with their slots of a cell or two filled: straightened, a slot would be a wedge)
            blob = max(_mask_polygons(_closed_cells(grown), win_origin, res, connectivity=4), key=lambda g: g.area)
            axes = []
            if tree is not None:
                near = tree.query(blob, predicate="dwithin", distance=ADD_AXIS_REACH_M).tolist()
                if near:    # the nearest footprint; of several against the piece, the one most of it lies along
                    around = blob.buffer(1.0)
                    lead = min(near, key=lambda i: (round(float(geoms[i].distance(blob)), 2),
                                                    -float(geoms[i].intersection(around).area), geoms[i].bounds))
                    axes.append(axis_angle(geoms[lead]))
            axes += [_long_side(blob.minimum_rotated_rectangle), axis_angle(blob.simplify(STRAIGHT_CELLS * res))]
            shape = _added_walls(blob, res, axes)
        if shape is None:
            shape = squared(outline.buffer(res / 4, join_style="mitre"), res)
        # what the outline is cut to: no footprint, and no piece added before this one, lies under it
        solid = []
        if tree is not None:
            reach = STRAIGHT_CELLS * res / 2 if straight else 0.0
            solid = [geoms[i] for i in tree.query(shape, predicate="dwithin", distance=2 * reach)] if straight \
                else [geoms[i] for i in tree.query(shape, predicate="intersects")]
            if solid and straight:
                # the straightened wall may stand off the footprint it was grown back to: what a closing
                # by half the tolerance fills between the two is the piece's
                near = shapely.union_all(solid)
                shape = _closed(shapely.union_all([shape, near]), reach).difference(_closed(near, reach))
        solid += [a["geom"] for a in added if a["geom"].intersects(shape)]
        shape = _largest_piece(shape.difference(shapely.union_all(solid))) if solid else shape
        if straight and shape is not None:
            # cuts along a wall leave whiskers and points a hair off the line: both go, to a centimetre,
            # and what that centimetre takes back from a neighbour is cut once more
            shape = _largest_piece(shape.buffer(-0.005, join_style="mitre").buffer(0.005, join_style="mitre")
                                   .simplify(0.01))
            if solid and shape is not None:
                shape = _largest_piece(shape.difference(shapely.union_all(solid)))
        if shape is None or shape.area < min_m2 * 0.5:
            continue
        claimed[r0:r1, c0:c1] |= grown
        entry["geom"] = shape
        added.append(entry)
    added.sort(key=lambda a: (-a["area_m2"], a["e"], a["n"]))
    rejected.sort(key=lambda a: (-a["area_m2"], a["e"], a["n"]))
    return added, rejected


def barriers(streets=(), rails=(), road_half_width_m: float = ROAD_HALF_WIDTH_M,
             rail_half_width_m: float = RAIL_HALF_WIDTH_M) -> list:
    """Polygons no building stands on, for missed_roofs: street and railway centre lines
    (shapely lines in local metres) buffered to their width."""
    out = [g.buffer(road_half_width_m, cap_style="flat") for g in streets if g is not None and not g.is_empty]
    out += [g.buffer(rail_half_width_m, cap_style="flat") for g in rails if g is not None and not g.is_empty]
    return out


# ---------------------------------------------------------------- the base a building stands on
#
# The scene's ground is flat, and every building stands on it at its base: a prism's height is its
# roof's elevation minus the base. lidar.footprint_base gives the low side of the site (the 10th
# percentile of the ground 3 to 10 m around the outline), so on a slope the walls carry the whole
# fall of the site: 326 of Media's 2,966 buildings showed the camera walls more than 2 m too tall
# (review finding G-01). Base "visible_walls" raises the base toward the ground at the walls the
# camera sees; the walls it does not see come out short instead, out of sight.
BASE_WALL_NEAR_M = 1.0      # the ground is read in a band from here ...
BASE_WALL_FAR_M = 4.0       # ... to here outside a wall: past the eaves and what grows at the wall's foot,
                            # near enough to be the wall's ground (the band of the review's measure)
BASE_WALL_FACING = 0.2      # a wall is seen when its outward normal points this much against the view
                            # direction (the cosine): nearer to edge-on, under a fifth of its length shows
# The ground at the visible walls is taken along the walls, not over the band's cells: once for every
# BASE_WALL_STEP_M of wall, the ground return nearest the wall in the band, and of those values the
# median along the walls. Taken over the cells of the band (the rule of the fix round), a stretch of
# wall on open ground outweighed a stretch beside parked cars or under shrubs, and a terrace the
# street: Media's 682191328 stood on the level of an inner terrace, 56 of its 106 m of visible wall cut
# by about 2 m (review finding R-roofs-06). And nearest the wall, because the band reaches onto a
# bank or a terrace 1 to 4 m out, which is not the wall's foot. Tried on the plans of Media against
# the review's own measure of the foot (the nearest return 0.5 to 2 m out): walls over 1 m too tall
# on 227 buildings with the cells' median, on 253 with the median of each stretch's returns, on 118
# with the nearest return (over 2 m: 9, 11 and 7; bases over 0.5 m above the foot: 4, 2 and 2).
# That measure and this rule still differ on a wall that runs down a slope in two levels (the median
# is one of the two) and where the survey reached the ground at a wall's foot along a small part of
# its length only.
BASE_WALL_STEP_M = 0.5      # the ground is read once for every stretch of visible wall this long
BASE_WALL_MIN_CELLS = 6     # fewer cells with a ground return in the band (1.5 m2) say nothing
BASE_WALL_DROP_M = 0.8      # the base lies this far under the ground at the visible walls: where the base of
                            # Media's median building lay before (0.79 m), which the storey rule was fitted on
# Adjoining buildings whose roofs are one roof stand on one base ("shared_base"): each on its own
# base, the flat ground turns two halves of one deck into a step (22 pairs in Media, G-02).
# The group's base is the base rule applied to its plans taken together. That buys level roofs
# (level pairs on bases over 1 m apart: 27 of 230 in Media, 28 with the visible walls alone, 0 with
# this) and pays in walls: of 344 buildings on a shared base, 24 show visible walls over 1 m off
# the foot the review measured (10 too tall, 14 under the ground; 11 of 1,298 on a base of their
# own walls), the worst drawn 2.2 m at the eaves where its visible wall stands 3.9 m (review
# finding R-roofs-09). No other base for a group does better by that measure: the lowest of the
# members' own bases leaves 31 too tall, their median 13 and 13, their mean by area 6 and 12.
BASE_TOUCH_M = 0.35         # two plans share a wall where the outline of one runs this close to the other
                            # (outlines of one wall drawn by two sources need not touch) ...
BASE_SHARED_WALL_M = 2.0    # ... for this length (facade_attrs joins footprints into one structure from the same)
BASE_ZONE_M = 1.5           # the two roofs are compared within this distance of the shared wall
BASE_ZONE_MIN_CELLS = 4     # ... where each side has this many cells with a height
# An added piece on its building's base shows the step between the two roofs as it is. It pays for
# that with its own walls where the two sites differ: it keeps its own base when the building's
# would leave it under BASE_ATTACH_MIN or over BASE_ATTACH_MAX times its own wall height (its median
# roof over its own base). Of Media's 51 attached pieces none has its roof level with its building
# (steps of 0.7 to 6.5 m: only a step is at stake), and three keep their own base: a piece on a
# railway bank 7.4 m below its building's base that would keep 0.8 of its 8.2 m of wall, one that
# would keep 1.5 of 3.5 m and one that would stand 6.4 m for 3.5 m (review finding R-roofs-07). A
# limit in metres would not do: West End Flats' terrace and second court lie 2.0 and 2.1 m under
# their own bases on their building's, 0.83 and 0.81 of their walls, and are right there.
BASE_ATTACH_MIN = 0.5
BASE_ATTACH_MAX = 1.5


def _base(geom, ground, filled, origin, res):
    """(base elevation, how): lidar.footprint_base ("ring"), else the filled ground under the
    footprint ("filled"), else (None, "none")."""
    base = lidar.footprint_base(geom, ground, origin, res)
    if base is not None:
        return float(base), "ring"
    under = _ground_under(geom, filled, origin, res)
    return (under, "filled") if under is not None else (None, "none")


def _ground_under(geom, filled, origin, res):
    """The low side of the filled ground under a geometry (its 10th percentile), or None when the
    geometry lies off the grid or the grid holds no ground."""
    r0, r1, c0, c1 = _cells(geom.bounds, origin, res, filled.shape)
    inside = _inside(geom, (origin[0] + c0 * res, origin[1] - r0 * res), res, (r1 - r0, c1 - c0), all_touched=True)
    if not inside.any():
        return None
    under = float(np.percentile(filled[r0:r1, c0:c1][inside], 10))
    return under if np.isfinite(under) else None       # a grid without a single ground return has no ground


def wall_ground(plan, ground: np.ndarray, taken: np.ndarray | None, origin, res: float, view_bearing_deg: float, *,
                near_m: float = BASE_WALL_NEAR_M, far_m: float = BASE_WALL_FAR_M,
                min_cells: int = BASE_WALL_MIN_CELLS):
    """The ground at the walls of a plan that the camera sees, or None when fewer than `min_cells`
    cells of the band from `near_m` to `far_m` outside those walls hold a ground return.

    plan: shapely polygon or multipolygon in local metres; its walls are its exterior rings (the
    walls of a courtyard are not read). ground: the ground grid, NaN where a cell has no ground
    return. taken: bool grid of the cells under any building's plan, which are not read (the band
    of one wall of an L-shaped plan crosses its other wing; beside a neighbour it lies under the
    neighbour), or None. view_bearing_deg: the direction the camera looks along, in degrees
    clockwise from north (54 for Media: it looks north-east and sees south and west walls). A wall
    is seen when its outward normal points against that direction by BASE_WALL_FACING or more.

    The ground is read once for every BASE_WALL_STEP_M of visible wall: going out from the wall
    at right angles, a cell at a time from `near_m` to `far_m`, the first ground return met (the
    one nearest the wall: its foot there, not the bank or the terrace further out). The result
    is the median of those values along the walls, each counting for the length of wall it
    stands for: the level at which half the visible wall stands on higher ground and half on
    lower, however many returns the survey found at either."""
    from shapely.geometry.polygon import orient

    bearing = np.radians(float(view_bearing_deg))
    view_e, view_n = float(np.sin(bearing)), float(np.cos(bearing))
    at_e, at_n, out_e, out_n, metres = [], [], [], [], []
    for poly in _polys(plan):
        xy = np.asarray(orient(poly, 1.0).exterior.coords)[:, :2]   # counter-clockwise: outward is to the right
        for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
            length = float(np.hypot(x1 - x0, y1 - y0))
            if length < 1e-9:
                continue
            e, n = (y1 - y0) / length, -(x1 - x0) / length
            if e * view_e + n * view_n > -BASE_WALL_FACING:
                continue
            count = max(int(round(length / BASE_WALL_STEP_M)), 1)   # the wall in stretches of one length
            along = (np.arange(count) + 0.5) / count
            at_e.append(x0 + (x1 - x0) * along)
            at_n.append(y0 + (y1 - y0) * along)
            out_e.append(np.full(count, e))
            out_n.append(np.full(count, n))
            metres.append(np.full(count, length / count))
    if not metres:
        return None
    at_e, at_n, out_e, out_n, metres = (np.concatenate(v) for v in (at_e, at_n, out_e, out_n, metres))
    rows, cols = ground.shape
    foot = np.full(at_e.size, np.nan, dtype=np.float64)
    read = []                                                       # the cells of the band that hold a ground return
    for k in range(max(int(round((far_m - near_m) / res)), 1)):     # cell by cell outward: the middle of each step
        off = near_m + (k + 0.5) * res
        r = np.floor((origin[1] - (at_n + out_n * off)) / res).astype(np.intp)
        c = np.floor((at_e + out_e * off - origin[0]) / res).astype(np.intp)
        ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        value = np.full(at_e.size, np.nan, dtype=np.float64)
        value[ok] = ground[r[ok], c[ok]]
        if taken is not None:
            value[ok] = np.where(taken[r[ok], c[ok]], np.nan, value[ok])
        read.append((r * cols + c)[np.isfinite(value)])
        foot = np.where(np.isnan(foot), value, foot)
    found = np.isfinite(foot)
    if np.unique(np.concatenate(read)).size < min_cells:
        return None
    # the median along the walls, by length: where the two halves meet exactly, the middle of the two values
    order = np.argsort(foot[found], kind="stable")
    values, run = foot[found][order], np.cumsum(metres[found][order])
    half = run[-1] / 2.0
    k = int(np.searchsorted(run, half - 1e-9))
    if abs(run[k] - half) <= 1e-9 and k + 1 < values.size:
        return float((values[k] + values[k + 1]) / 2.0)
    return float(values[k])


def adjoining(plans, top: np.ndarray | None, surface: np.ndarray, origin, res: float = lidar.RES_M) -> list[dict]:
    """The pairs of plans that share a wall, and the step between their roofs along it.

    plans: shapely geometries in local metres (None and empty ones are skipped); top, surface:
    the highest return (or None) and the roof surface of the grid (roof_layers "top", "surface").

    Two plans share a wall when BASE_SHARED_WALL_M of the outline of one lies within BASE_TOUCH_M
    of the other; it is measured from both sides and the longer stretch is the wall. The step is
    the difference between the two roofs over the cells of each plan within BASE_ZONE_M of that
    wall (medians; each side needs BASE_ZONE_MIN_CELLS cells), on the roof surface and on the
    highest return, and the smaller of the two counts: along a party wall an outline often holds
    a strip of the neighbour's roof, which the highest return shows and the roof surface, taking
    the lower return of a cell that holds two, does not.

    Returns [{"a": i, "b": j, "shared_m", "step_m": roof of a minus roof of b in metres, or None
    where neither surface could be compared}], i < j indexes into `plans`, in order."""
    import shapely

    index = [i for i, g in enumerate(plans) if g is not None and not g.is_empty]
    if len(index) < 2:
        return []
    geoms = np.asarray([plans[i] for i in index], dtype=object)
    a, b = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=BASE_TOUCH_M)
    out = []
    for i, j in sorted(zip(a.tolist(), b.tolist())):
        if i >= j:
            continue
        g, h = geoms[i], geoms[j]
        wall = max(g.boundary.intersection(h.buffer(BASE_TOUCH_M)), h.boundary.intersection(g.buffer(BASE_TOUCH_M)),
                   key=lambda line: line.length)
        shared = wall.length - 2 * BASE_TOUCH_M     # the reach takes in a stretch of the walls round each corner
        if shared < BASE_SHARED_WALL_M:
            continue
        zone = wall.buffer(BASE_ZONE_M)
        r0, r1, c0, c1 = _cells(zone.bounds, origin, res, surface.shape, pad=1)
        win_origin, shape = (origin[0] + c0 * res, origin[1] - r0 * res), (r1 - r0, c1 - c0)
        side_a = _inside(g.intersection(zone), win_origin, res, shape)
        side_b = _inside(h.intersection(zone), win_origin, res, shape)
        step = None
        for grid in (surface, top):
            if grid is None:
                continue
            values = grid[r0:r1, c0:c1]
            za, zb = values[side_a], values[side_b]
            za, zb = za[np.isfinite(za)], zb[np.isfinite(zb)]
            if za.size >= BASE_ZONE_MIN_CELLS and zb.size >= BASE_ZONE_MIN_CELLS:
                d = float(np.median(za) - np.median(zb))
                if step is None or abs(d) < abs(step):
                    step = d
        out.append({"a": index[i], "b": index[j], "shared_m": round(float(shared), 2),
                    "step_m": None if step is None else round(step, 3)})
    return out


def level_groups(count: int, pairs, rank=None, tolerance: float = SHAPE_LEVEL_M) -> list[list[int]]:
    """Groups of adjoining buildings under one level roof: lists of indexes below `count`, each
    sorted and of two or more, in the order of their first members.

    pairs: adjoining()'s. Pairs are joined from the most level on, and a pair joins two groups
    only while every roof of the joined group stays within `tolerance` of every other
    (SHAPE_LEVEL_M: what shape_building takes for one level), the steps added up along the
    walls: two roofs 1 m apart are not one, and neither is a row whose roofs step 0.4 m from
    house to house down a street. rank: one sortable value per building (its id) that settles
    the order of equally level pairs, so the groups do not depend on the buildings' order;
    default the indexes."""
    rank = list(range(count)) if rank is None else rank
    group = list(range(count))
    members = {i: [i] for i in range(count)}
    level = [0.0] * count                   # each roof on the scale of its group
    links = [p for p in pairs if p["step_m"] is not None]
    for p in sorted(links, key=lambda p: (abs(p["step_m"]), *sorted((rank[p["a"]], rank[p["b"]])))):
        ga, gb = group[p["a"]], group[p["b"]]
        if ga == gb:
            continue
        shift = level[p["a"]] - p["step_m"] - level[p["b"]]
        joined = [level[i] for i in members[ga]] + [level[i] + shift for i in members[gb]]
        if max(joined) - min(joined) > tolerance:
            continue
        for i in members[gb]:
            level[i] += shift
            group[i] = ga
        members[ga] += members.pop(gb)
    return sorted((sorted(m) for m in members.values() if len(m) > 1), key=lambda m: m[0])


# ---------------------------------------------------------------- reviewed shapes
#
# Shapes no rule finds, each from a reviewed list (config/roof_shapes.json through
# pixelmedia.reviewed.roof_shape_options; build()'s option "shapes"):
#   {"kind": "round", "e", "n", "diameter_m"}        a round building at that place: a water tank, a
#                                                    digester dome. Its footprint is a square, or two
#                                                    pieces of two sources
#   {"kind": "spire", "e", "n", "radius_m", "levels"}  within radius_m of that place the roof rises to
#                                                    a point: a steeple. The 3 x 3 median and the
#                                                    levelling of shape_building take its tip. The
#                                                    radius is measured from the peak found there:
#                                                    wide enough to hold the tower where it leaves
#                                                    the roof (4.5 m does for Media's four)
# e, n in local metres, set by eye: a spire's point may lie anywhere within its radius of the peak, and a
# round plan that is not on its building stops the build (ROUND_MIN_STANDING). Other keys of an entry are
# kept and reported ("name" is quoted in an error).
ROUND_SIDES = 24            # a round plan is drawn with this many sides (20 m across: 2.6 m a side, 9 screen px)
ROUND_MIN_STANDING = 0.9    # of the cells of a round plan that hold a return, this share must stand as high as
                            # half the plan's top, or the circle is not where the round building is: build()
                            # stops. Media's four measure 0.98 to 0.99 (review finding R-roofs-04). A tank of
                            # 20 m moved by 1 m measures 0.94, by 2 m 0.88, by 3 m 0.82 (it would stand 32.6 m
                            # tall over open ground along one side), a tenth too wide 0.83; the dome of 10 m
                            # moved by 1 m 0.89: a circle must lie within a twentieth of its diameter. Made
                            # for walls under a low dome: a dome that springs from the ground stands half as
                            # high as its top on three quarters of its circle only
SPIRE_STEP_M = 0.5          # the foot of a spire is sought in steps of this height
SPIRE_MIN_M = 1.0           # a spire that would rise less than this over its foot is not drawn
SPIRE_TOWER_SHARE = 0.85    # a prism this large a share of the one under it continues a tower; a smaller one
                            # is where the spire begins. Media's four steeples, each with a radius of 4.5 m and
                            # five prisms (review finding R-roofs-03): Media Presbyterian 40.8, 40.8, 25.5, 7.5
                            # and 0.3 m2 (a tower of 41 m2 to 20.4 m; its upper stage of 26 m2, 0.63 of the
                            # lower, is the spire's first prism), Nativity BVM 25.0, 25.0, 13.7, 6.8, 1.0 (a
                            # tower to 22.2 m); Christ Church 11.5, 8.2, ... and First United Methodist 14.5,
                            # 10.7, ... taper from their foot (0.71, 0.74) and have no tower of their own
SHAPE_KINDS = {"round": ("e", "n", "diameter_m"), "spire": ("e", "n", "radius_m", "levels")}


def _checked_shapes(shapes) -> list[dict]:
    """The reviewed shapes of option "shapes" as a list, or ValueError naming what one lacks."""
    out = []
    for shape in shapes or ():
        kind = shape.get("kind") if isinstance(shape, dict) else None
        if kind not in SHAPE_KINDS:
            raise ValueError(f'a reviewed shape needs "kind", one of {sorted(SHAPE_KINDS)}: {shape!r}')
        for key in SHAPE_KINDS[kind]:
            value = shape.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f'a reviewed shape of kind "{kind}" needs a number for "{key}": {shape!r}')
        if kind == "round" and not shape["diameter_m"] > 0:
            raise ValueError(f'"diameter_m" must be positive: {shape!r}')
        if kind == "spire" and not (shape["radius_m"] > 0 and shape["levels"] >= 1
                                    and int(shape["levels"]) == shape["levels"]):
            raise ValueError(f'a spire needs a positive "radius_m" and a whole number of "levels", 1 or more: '
                             f'{shape!r}')
        out.append(shape)
    return out


def round_plan(e: float, n: float, diameter_m: float):
    """A round plan as a polygon of ROUND_SIDES sides of the circle's own area (so that the plan
    is neither inside nor outside the round wall, but across it)."""
    from shapely.geometry import Point

    sides = ROUND_SIDES
    # a regular polygon inscribed in radius r has the area sides / 2 * r^2 * sin(2 pi / sides)
    grow = np.sqrt(np.pi / (sides / 2.0 * np.sin(2.0 * np.pi / sides)))
    return Point(float(e), float(n)).buffer(float(diameter_m) / 2.0 * grow, quad_segs=sides // 4)


def standing_share(plan, height: np.ndarray, win_origin, res: float = lidar.RES_M):
    """How much of a plan stands: of its cells that hold a height, the share that reach half the
    plan's top (the 99th percentile of those heights: a mast is not the top). 0.0 when the top
    is under MIN_ROOF_HEIGHT_M (nothing stands there), None when under KEEP_MIN_MEASURED of the
    plan's cells hold a height (nothing can be said: a dark roof, water, off the grid).

    height: window of the highest return in metres above the ground (NaN where a cell has no
    return), win_origin = (west, north) of the window. A round tank or a dome under its reviewed
    circle measures 0.98 and more; a circle beside its tank, one that is too wide, or one over
    open ground lies over cells that stand at nothing (see ROUND_MIN_STANDING)."""
    inside = _inside(plan, win_origin, res, np.shape(height))
    known = np.asarray(height, dtype=np.float64)[inside]
    known = known[np.isfinite(known)]
    if not known.size or known.size < KEEP_MIN_MEASURED * int(inside.sum()):
        return None
    top = float(np.percentile(known, 99))
    if top < MIN_ROOF_HEIGHT_M:
        return 0.0
    return float((known >= top / 2.0).mean())


def _spire(plan, top: np.ndarray, win_origin, res: float, e: float, n: float, radius_m: float, levels: int):
    """spire_prisms with the place of the peak: (foot, peak, prisms, (east, north)) or None."""
    import shapely
    from shapely import affinity
    from shapely.geometry import box

    top = np.asarray(top, dtype=np.float32)
    inside = _inside(plan, win_origin, res, top.shape, all_touched=True) & np.isfinite(top)
    rows, cols = np.mgrid[0:top.shape[0], 0:top.shape[1]]
    east = win_origin[0] + (cols + 0.5) * res
    north = win_origin[1] - (rows + 0.5) * res
    disc = inside & (np.hypot(east - float(e), north - float(n)) <= radius_m)
    if not disc.any():
        return None
    pr, pc = np.unravel_index(int(np.argmax(np.where(disc, top, -np.inf))), top.shape)
    peak = float(top[pr, pc])
    summit, _ = _label(disc & (top == top[pr, pc]), connectivity=8)     # (one cell, but for a flat top)
    summit = summit == summit[pr, pc]
    place = (float(east[summit].mean()), float(north[summit].mean()))
    dist = np.hypot(east - place[0], north - place[1])  # from the peak, not from the point given
    near = inside & (dist <= radius_m + 2 * res)        # (what reaches past the radius is seen two cells out)

    def around_peak(z):
        labels, _ = _label(near & (top >= z), connectivity=8)
        return labels == labels[pr, pc]

    foot, z = None, peak
    while z - SPIRE_STEP_M > 0:
        z -= SPIRE_STEP_M
        if float(dist[around_peak(z)].max()) > radius_m:
            break
        foot = z
    if foot is None or peak - foot < SPIRE_MIN_M:
        return None
    angle = np.radians(axis_angle(plan))
    ax, ay = float(np.cos(angle)), float(np.sin(angle))
    step = (peak - foot) / int(levels)
    prisms, below = [], None                            # below: (u, v, half side) of the prism under this one
    for k in range(int(levels)):
        cells = around_peak(foot + (k + 0.5) * step)
        half = max(float(np.sqrt(cells.sum() * res * res)), res) / 2.0
        ce, cn = float(east[cells].mean()), float(north[cells].mean())
        u, v = ce * ax + cn * ay, -ce * ay + cn * ax    # in the plan's axes
        if below is not None:
            half = min(half, below[2])
            u = min(max(u, below[0] - below[2] + half), below[0] + below[2] - half)
            v = min(max(v, below[1] - below[2] + half), below[1] + below[2] - half)
        below = (u, v, half)
        square = affinity.rotate(box(u - half, v - half, u + half, v + half), np.degrees(angle), origin=(0, 0))
        upper = peak if k == int(levels) - 1 else foot + (k + 1) * step
        prisms.append((foot + k * step, upper, shapely.normalize(square)))
    return foot, peak, prisms, place


def spire_prisms(plan, top: np.ndarray, win_origin, res: float, e: float, n: float, radius_m: float, levels: int):
    """The prisms of a spire, from its foot to the highest return: (foot, peak, [(z0, z1, polygon)])
    or None when nothing within `radius_m` of (e, n) rises SPIRE_MIN_M over its foot.

    plan: the building's plan; top: window of the highest return in metres above the building's
    base (NaN where a cell has no return), win_origin and res as for shape_building.

    The peak is the highest return within `radius_m` of the point, and everything else is
    measured from the peak: a point anywhere within the radius of the peak gives the same spire
    (the points of a reviewed list are set by eye). The foot is the lowest height (in steps of
    SPIRE_STEP_M) at which what stands around the peak still lies within `radius_m` of it: below
    the foot the steeple has joined the roof, or the tower is wider than the radius. A radius
    that takes in the whole tower gives its foot where it leaves the roof; a smaller one cuts
    the tower's wider stages off. Between foot and peak, `levels` prisms of one height each: a
    prism is as large as the part of the raw surface that reaches its mid height (the cells
    joined to the peak), drawn as a square on the plan's own axis about the middle of those
    cells, never larger than the prism below it and never reaching outside it."""
    found = _spire(plan, top, win_origin, res, e, n, radius_m, levels)
    return None if found is None else found[:3]


def with_spire(shaped: dict, plan, top: np.ndarray, win_origin, res: float, spire: dict) -> dict | None:
    """A building's shape (shape_building's result) with a reviewed spire on it, or None when the
    spire does not rise over what stands there (spire_prisms).

    What shape_building drew in the spire's place above the spire's foot gives way. The place is
    the square of the spire's lowest prism: a part stands in it when half of the part lies in
    the square, or the part covers half of the square (a roof or a gable beside the steeple is
    left alone, however near). Roof tiers above the foot go, walls that stand from below it are
    cut down to it, and a wall narrower than the square goes altogether (the stem of a steeple
    that was drawn thinner than its tower).

    A steeple is a tower as far up as it keeps its width, and a spire where it tapers. From the
    lowest prism up, the prisms that measure SPIRE_TOWER_SHARE or more of the one under them are
    the tower: parts of kind "block" that stand from the ground like any tower (walls for the
    facade), one inside the other where the tower steps in a little. A lowest prism whose next
    one already tapers is tower too where it took the place of a wall that stood from the ground
    (it stands where that wall stood). Every prism above the tower is a part of kind "spire" (a
    plain wall: no windows, no cornice), each on the one below; without a tower the lowest of
    them reaches down to the highest level at which what is left standing carries half its
    outline or more, so that it neither floats nor leaves the ground open under it. Every part
    of the steeple is cut to the plan.
    "top_m" becomes the peak, the top of everything on the building; "eave_m" stays; "spire":
    {"foot_m", "peak_m", "tower_m": the tower's top (None without one), "peak_off_m": how far the
    peak lies from the point given} is added."""
    import shapely
    from shapely.geometry import Polygon

    found = _spire(plan, top, win_origin, res, spire["e"], spire["n"], spire["radius_m"], spire["levels"])
    if found is None:
        return None
    foot, peak, prisms, place = found
    lowest_square = prisms[0][2]
    parts, stem_gone = [], False
    for part in shaped["parts"]:
        rings = part["polys"][0]
        outline = Polygon(rings[0], rings[1:])
        inside = outline.intersection(lowest_square).area if part["h"] > foot else 0.0
        if part["h"] <= foot or inside < 0.5 * min(outline.area, lowest_square.area):
            parts.append(part)                                  # under the spire's foot, or beside its place
        elif part["z0"] < foot - 0.005 and inside < 0.9 * outline.area:
            parts.append({**part, "h": round(foot, 2)})        # stands from lower down, and wider: cut to the foot
        else:               # it stands on what the spire replaces, or inside the spire's lowest prism
            stem_gone = stem_gone or part["z0"] == 0
    # The tower: the prisms that keep the width of the one under them, from the lowest up; one prism alone
    # is a tower only in the place of a wall that stood from the ground
    areas = [square.area for _, _, square in prisms]
    tower = 1
    while tower < len(prisms) and areas[tower] >= SPIRE_TOWER_SHARE * areas[tower - 1]:
        tower += 1
    if tower == 1 and not stem_gone:
        tower = 0
    # What the lowest prism of a spire without a tower stands on: the highest level at which what is left
    # standing carries at least half of its outline (half, because the raw surface and the parts drawn from
    # the roof surface differ by a cell or two); the ground where nothing does
    lowest = 0.0
    if not tower:
        shapes = [(p["h"], Polygon(p["polys"][0][0])) for p in parts]
        shapes = [(h, g) for h, g in shapes if g.intersects(lowest_square)]
        for level in sorted({min(h, foot) for h, _ in shapes}, reverse=True):
            support = shapely.union_all([g for h, g in shapes if h >= level - 0.005])
            if support.intersection(lowest_square).area >= 0.5 * lowest_square.area:
                lowest = level
                break
    spire_parts = []
    for k, (z0, z1, square) in enumerate(prisms):
        if k < tower and k + 1 < tower and prisms[k + 1][2].equals(square):
            continue                                    # the next stands on the same square: one block to its top
        # (cut to the plan, like every part: at a corner of the plan the square of the cells reaches past it)
        inside = square if plan.covers(square) else shapely.union_all(_polys(square.intersection(plan)))
        if k < tower:
            spire_parts += _parts_of(inside, z1, 0.0, "block", 0)
            continue
        z0 = lowest if k == 0 else z0
        if round(z1, 2) > round(z0, 2):
            spire_parts += _parts_of(inside, z1, z0, "spire", 0)
    if not spire_parts:
        return None
    highest = max(peak, max((p["h"] for p in parts), default=peak))
    off = float(np.hypot(place[0] - float(spire["e"]), place[1] - float(spire["n"])))
    return {**shaped, "parts": parts + spire_parts, "top_m": round(highest, 2),
            "spire": {"foot_m": round(foot, 2), "peak_m": round(peak, 2),
                      "tower_m": round(prisms[tower - 1][1], 2) if tower else None, "peak_off_m": round(off, 2)}}


# ---------------------------------------------------------------- the whole area

OPTIONS = {
    "snap": True,               # step 3: move structures onto their roofs
    "snap_limits_m": SNAP_LIMITS_M,
    "drop": True,               # step 2: leave out footprints without roof evidence
    "add": True,                # step 4: add roofs no footprint covers
    "add_min_m2": ADD_MIN_M2,
    "shape": True,              # step 5: bodies, blocks and roof tiers (False: one prism per building)
    "tier_m": SHAPE_TIER_M,
    "gable_m": SHAPE_GABLE_M,   # wall slabs at gable ends (0: roof tiers keep their whole outline)
    "trim": True,               # cut open ground out of footprints (the building is the roofed part)
    "default_height_m": 7.0,    # for a building whose roof the LiDAR does not show (a dark roof)
    "base": "ring",             # what a building stands on: "ring" (lidar.footprint_base: the low side of its
                                # site) or "visible_walls" (raised toward the ground at the walls the camera sees)
    "view_bearing_deg": None,   # the camera's bearing, for base "visible_walls" (for_area takes the config's)
    "shared_base": False,       # adjoining buildings under one level roof stand on one base, and an added piece
                                # on the base of the footprint building it stands against
    "straight_added": False,    # added buildings get straight walls (straight_walls), not the cells' steps
    "straight_levels": False,   # ... and so do the roof segments of a building that has several (the levels of
                                # a flat roof, a house and its lower wing)
    "pitched_groups": False,    # a pitched roof inside a flat segment is a pitched roof of its own (shape_building)
    "shapes": (),               # reviewed shapes: round plans and spires (see "reviewed shapes" above)
}
BASES = ("ring", "visible_walls")
_WINDOW_PAD = 12                # cells around a footprint: room to see a tree crown reach past it


def build(footprints, layers: dict, ground: np.ndarray, origin, res: float = lidar.RES_M, *,
          landcover: np.ndarray | None = None, exclude=(), region=None, options: dict | None = None,
          ndvi: np.ndarray | None = None) -> dict:
    """Footprints plus the LiDAR grid -> the buildings of the scene.

    footprints: [{"id": int, "geom": shapely polygon in local metres, "source": "microsoft" |
    "dvrpc" | ..., "group": hashable or None}], in file order. "group" ties the units one source
    polygon was cut into (give (source, src_id)); they move as one.
    layers: roof_layers(dsm, low, ground); ground: the ground grid itself (for
    lidar.footprint_base); landcover: EnviroAtlas classes on the LiDAR lattice
    (landcover.class_grid_local(cfg, res, bounds)) or None; exclude: polygons no building stands
    on (barriers(...)); region: a shapely polygon in local metres outside which no roof is added
    (the ground the frames show: the grid's corners hold houses that have no footprint and are
    never seen); options: any keys of OPTIONS; ndvi: the NDVI of the area's winter photo on the
    LiDAR lattice (pixelmedia.ndvi: float, NaN where unknown) or None. With it, what was green in
    the photo is told from what was built: an evergreen that passes for a shed is not added
    (missed_roofs), what is left of a crown on a roof is no part of the building
    (shape_building), and a roof without a footprint that shows in the photo is not flagged
    new (new_since_photo). Without it, and wherever it is NaN, the LiDAR and the land cover
    decide alone.

    Steps, each of which can be switched off: snap (structures onto their roofs), drop
    (footprints without roof evidence, and with land cover those whose only evidence is a tree:
    roof_evidence), add (roofs no footprint covers, source "lidar"), trim (open ground cut out
    of a footprint) and shape (bodies, blocks, roof tiers).

    Reviewed shapes ("shapes", see "reviewed shapes" above): the plans that lie mostly inside a
    reviewed round plan become one building with that plan (the footprint building among them
    keeps its id; with none, the largest added piece does), other plans give way to it; a
    reviewed spire is put on the building whose plan holds its place (with_spire: the tower
    under it as blocks from the ground, what tapers above as parts of kind "spire"). "shapes"
    in the result says what became of each: the entry with "applied", "building" and, for a
    round plan, "plans_joined" and "standing" (standing_share of its circle), for a spire
    "foot_m", "peak_m", "tower_m" (metres above the building's base; tower_m None without a
    tower) and "peak_off_m" (how far the peak lies from the entry's point).
    A round plan that is not where a round building stands stops the build with a ValueError
    naming it: when under ROUND_MIN_STANDING of its circle stands as high as half its top, or
    when no plan lies half inside it.

    The base (heights are metres above it; the scene's ground is flat):
    - "base": "ring" (default): lidar.footprint_base, the low side of the site; where the ring
      around a footprint holds no ground, the ring around its whole structure, else the filled
      ground under it.
    - "base": "visible_walls" with "view_bearing_deg" (the camera's bearing, a finite number of
      degrees clockwise from north; anything else is a ValueError): that base, raised to
      BASE_WALL_DROP_M under the ground at the walls the camera sees (wall_ground) where that
      is higher. Walls the camera looks at then stand at their own height, not at the fall of
      the site. Where there are too few ground returns at those walls the base stays.
    - "shared_base": True: buildings that share a wall and whose roofs meet level there
      (adjoining, level_groups) are one building to the base rule: all stand on the base of
      their plans taken together. An added building (source "lidar"), or a group of nothing but
      added buildings, takes the base of the footprint building it shares its longest wall with,
      unless that base would leave it under BASE_ATTACH_MIN or over BASE_ATTACH_MAX times the
      wall height it has on its own base: then it keeps its own.
    On a base raised above a building's own, what stood SHAPE_MIN_HEIGHT_M over its own base is
    still built, down to SHAPE_TIER_M. A base over which nothing of a measured roof stands is
    given up for the next lower one: the building's own, at last the filled ground under it.

    Returns {"buildings": [...], "dropped": [...], "added": the measures of the pieces of roof
    that were added (missed_roofs's entries with their building "id"), "snap": snap_offsets(...)
    or [], "rejected": pieces of roof not added, "options", "shapes"}. A building is
      {"id", "source", "geom": its plan (shapely), "base_m": NAVD88 m, "base_from": "ring" |
       "structure" | "filled" | "walls" (raised to the visible walls) | "shared" (one level roof
       with a neighbour) | "attached" (an added piece on its building's base), "eave_m": the
       height to count storeys with, "top_m", "form": "flat" | "pitched" | "mixed", "roof_m2",
       "parts": [{"polys", "h", "z0", "kind"}] (kind "spire" only from a reviewed spire),
       "segments": [...], "flags": {"snapped_m": [east, north] or None, "partial": open ground
       was cut out, "new_since_photo": bool, "default_height": the LiDAR shows no roof (no cell
       of the plan has a height) and the height is the default, "tree_m2", "open_m2",
       "measured", "needles", "crowns", "lowered" (shape_building's counts of levels removed,
       absorbed as trees and brought down), and only where a reviewed shape was applied "shape":
       "round" | "spire"}}
    with heights in metres above base_m; a dropped footprint is {"id", "source", "geom",
    "area_m2", "why", "solid", "roof", "measured"}, why being "no roof evidence", "a tree, no
    roof", "nothing roofed after trimming", "no ground level", "off the LiDAR grid", "too low to
    build on" or "inside a reviewed round plan" (that one also for an added piece). Buildings
    keep the order of `footprints`, with the added ones (largest first) at the end."""
    import rasterio

    opt = {**OPTIONS, **(options or {})}
    unknown = sorted(set(opt) - set(OPTIONS))
    if unknown:
        raise ValueError(f"unknown roofs options: {unknown} (known: {sorted(OPTIONS)})")
    if opt["base"] not in BASES:
        raise ValueError(f'roofs option "base" must be one of {BASES}, not {opt["base"]!r}')
    if opt["base"] == "visible_walls" and opt["view_bearing_deg"] is None:
        raise ValueError('roofs option "base": "visible_walls" needs "view_bearing_deg", the bearing the camera '
                         'looks along')
    if opt["view_bearing_deg"] is not None:
        try:
            bearing = float(opt["view_bearing_deg"])
        except (TypeError, ValueError):
            bearing = float("nan")
        if not np.isfinite(bearing):        # (with NaN no wall faces away from the camera: every wall would be seen)
            raise ValueError(f'roofs option "view_bearing_deg" must be a bearing in degrees, not '
                             f'{opt["view_bearing_deg"]!r}')
    opt["shapes"] = tuple(_checked_shapes(opt["shapes"]))
    if ndvi is not None and tuple(np.shape(ndvi)) != tuple(layers["surface"].shape):
        raise ValueError(f"ndvi has shape {tuple(np.shape(ndvi))}, the LiDAR grid {tuple(layers['surface'].shape)}: "
                         "it must be on the grid's own lattice")
    # One GDAL environment for the whole run: rasterio otherwise sets one up for each of the tens of
    # thousands of small rasterize and shapes calls
    with rasterio.Env():
        return _build(footprints, layers, ground, origin, res, landcover, exclude, region, opt, ndvi)


def _build(footprints, layers, ground, origin, res, landcover, exclude, region, opt, ndvi=None) -> dict:
    import shapely
    from rasterio.features import rasterize

    surface, source, empty, thick, filled = (layers[k] for k in ("surface", "source", "empty", "thick", "filled"))
    H, W = surface.shape
    tf = _transform(origin, res)
    geoms = [f["geom"] for f in footprints]
    sources = [f.get("source") for f in footprints]
    groups = [f.get("group") for f in footprints]
    members = structure_groups(geoms, groups)
    structure_of = {}
    for k, group in enumerate(members):
        for i in group:
            structure_of[i] = k
    snap, shift = [], {}
    if opt["snap"] and geoms:
        snap = snap_offsets(geoms, layers["roof"], origin, res, sources=sources, keys=groups,
                            limits=opt["snap_limits_m"])
        for entry in snap:
            if entry["moved"]:
                for i in entry["members"]:
                    shift[i] = [entry["east_m"], entry["north_m"]]
        geoms = snapped(geoms, snap)
    evidence = roof_evidence(geoms, layers, origin, res, landcover=landcover)

    def off_the_grid(g):
        r0, r1, c0, c1 = _cells(g.bounds, origin, res, (H, W))
        return r1 <= r0 or c1 <= c0

    # A footprint with no cell on the grid cannot be judged: the LiDAR was not fetched that far
    off_grid = [off_the_grid(g) for g in geoms]
    keep = [not opt["drop"] or (evidence[i]["keep"] and not evidence[i]["crown"] and not off_grid[i])
            for i in range(len(geoms))]
    dropped = [{"id": f["id"], "source": f.get("source"), "geom": geoms[i], "area_m2": round(float(geoms[i].area), 1),
                "why": ("off the LiDAR grid" if off_grid[i] else "no roof evidence" if not evidence[i]["keep"]
                        else "a tree, no roof"),
                "solid": evidence[i]["solid"], "roof": evidence[i]["roof"], "measured": evidence[i]["measured"]}
               for i, f in enumerate(footprints) if not keep[i]]

    items = [{"id": f["id"], "source": f.get("source"), "geom": geoms[i], "index": i, "added": None}
             for i, f in enumerate(footprints) if keep[i]]
    rejected = []
    taken_ids = {f["id"] for f in footprints}
    if opt["add"]:
        added, rejected = missed_roofs(layers, origin, [it["geom"] for it in items], res, landcover=landcover,
                                       exclude=exclude, region=region, min_m2=opt["add_min_m2"],
                                       straight=bool(opt["straight_added"]), ndvi=ndvi)
        for a in added:
            new_id = lidar_id(a["e"], a["n"], taken_ids)
            taken_ids.add(new_id)
            items.append({"id": new_id, "source": "lidar", "geom": a["geom"], "index": None, "added": a})
    covered = (rasterize([(it["geom"], 1) for it in items], out_shape=(H, W), transform=tf, fill=0,
                         dtype="uint8").astype(bool) if items else np.zeros((H, W), bool))

    def gone(it, why):
        i = it["index"]
        dropped.append({"id": it["id"], "source": it["source"], "geom": it["geom"],
                        "area_m2": round(float(it["geom"].area), 1), "why": why,
                        "solid": None if i is None else evidence[i]["solid"],
                        "roof": None if i is None else evidence[i]["roof"],
                        "measured": None if i is None else evidence[i]["measured"]})

    # (1) every item's plan (its roofed part), its roof surface without the trees, its own base
    structure_base: dict[int, float | None] = {}

    def prepared(it) -> bool:
        """The plan, the surface and the own base of one item; False when it is dropped instead."""
        geom, i = it["geom"], it["index"]
        base, base_from = _base(geom, ground, filled, origin, res)
        if base_from != "ring" and i is not None and len(members[structure_of[i]]) > 1:
            k = structure_of[i]
            if k not in structure_base:
                union = shapely.union_all([geoms[j] for j in members[k]])
                structure_base[k] = lidar.footprint_base(union, ground, origin, res)
            if structure_base[k] is not None:
                base, base_from = float(structure_base[k]), "structure"
        flags = {"snapped_m": shift.get(i) if i is not None else None, "partial": False,
                 "new_since_photo": bool(it["added"] and it["added"]["new_since_photo"]), "default_height": False,
                 "tree_m2": 0.0, "open_m2": 0.0, "measured": None}
        r0, r1, c0, c1 = _cells(geom.bounds, origin, res, (H, W), pad=_WINDOW_PAD)
        win = (slice(r0, r1), slice(c0, c1))
        it["win"] = win
        it["win_origin"] = (origin[0] + c0 * res, origin[1] - r0 * res)
        plan, surf = geom, np.array(surface[win], dtype=np.float32)
        if base is not None:
            plan, surf, info = roofed_part(geom, surface[win], source[win], empty[win], it["win_origin"], res,
                                           thick=thick[win], covered=covered[win],
                                           landcover=None if landcover is None else landcover[win],
                                           top=None if "top" not in layers else layers["top"][win],
                                           min_open_m2=OPEN_MIN_M2 if opt["trim"] else float("inf"))
            flags.update(partial=info["partial"], tree_m2=info["tree_m2"], open_m2=info["open_m2"])
        if plan.is_empty or plan.area < PLAN_MIN_M2 or base is None:
            if opt["drop"]:
                gone(it, "no ground level" if base is None else "nothing roofed after trimming")
                return False
            plan = geom
        # "bases": what the building may stand on, the first that leaves something standing wins
        it.update(plan=plan, surf=surf, flags=flags, bases=[] if base is None else [(base, base_from)])
        return True

    held = [it for it in items if prepared(it)]

    # (1b) reviewed round plans: the plans that lie mostly inside the circle become one plan, the circle
    shape_report: dict[int, dict] = {}                     # by the shape's place in the option
    for k, shape in enumerate(opt["shapes"]):
        if shape["kind"] != "round":
            continue
        circle = round_plan(shape["e"], shape["n"], shape["diameter_m"])
        # A circle set by eye that is off, or too wide, would stand at its building's height over open ground,
        # cut real plans and say nothing: where it does not lie on something that stands, the build stops
        r0, r1, c0, c1 = _cells(circle.bounds, origin, res, (H, W))
        heights = (layers["top"] if "top" in layers else surface)[r0:r1, c0:c1] - filled[r0:r1, c0:c1]
        standing = standing_share(circle, heights, (origin[0] + c0 * res, origin[1] - r0 * res), res)
        where = (f'the reviewed round plan{" " + repr(shape["name"]) if shape.get("name") else ""} at '
                 f'({shape["e"]:.1f}, {shape["n"]:.1f}), {shape["diameter_m"]:g} m across')
        if standing is not None and standing < ROUND_MIN_STANDING:
            raise ValueError(f"{where}: {standing:.2f} of the circle stands as high as half its top, "
                             f"{ROUND_MIN_STANDING:g} is needed: its place or its diameter is off")
        within = [it for it in held if it["plan"].intersection(circle).area >= 0.5 * it["plan"].area]
        if not within:
            raise ValueError(f"{where}: no plan lies half inside the circle (what stands there has no footprint and "
                             "was not found as a roof without one, or is a part of a larger plan)")
        # it stands for the footprint building in it (the largest of several), else for the largest piece of
        # roof added there
        lead = min(within, key=lambda it: (it["added"] is not None, -it["plan"].area, str(it["id"])))
        for it in within:
            if it is not lead:
                held.remove(it)
                gone(it, "inside a reviewed round plan")
        for it in list(held):                              # every other plan gives way to the circle
            if it is not lead and it["plan"].intersects(circle):
                rest = [g for g in _polys(_without_whiskers(it["plan"].difference(circle))) if g.area >= PLAN_MIN_M2]
                if rest:
                    it["plan"] = shapely.union_all(rest)
                else:
                    held.remove(it)
                    gone(it, "inside a reviewed round plan")
        whole = {**lead, "geom": circle, "added": None}
        ok = prepared(whole)
        if ok:
            whole["plan"] = circle                         # the reviewed outline is the plan: nothing is trimmed off it
            whole["flags"].update(partial=False, open_m2=0.0, new_since_photo=False, shape="round")
        at = held.index(lead)
        held[at:at + 1] = [whole] if ok else []
        joined = sorted(within, key=lambda it: (it["added"] is not None, str(it["id"])))     # (in no file's order)
        shape_report[k] = {**shape, "applied": bool(ok), "building": whole["id"] if ok else None,
                           "plans_joined": [it["id"] for it in joined],
                           "standing": None if standing is None else round(standing, 3)}

    # (2) the base rules beyond a building's own ring
    view = opt["view_bearing_deg"] if opt["base"] == "visible_walls" else None
    taken = None
    if held and (view is not None or opt["shared_base"]):
        taken = rasterize([(it["plan"], 1) for it in held], out_shape=(H, W), transform=tf, fill=0,
                          dtype="uint8").astype(bool)

    def raised(base, plan):
        """`base`, or BASE_WALL_DROP_M under the ground at the plan's visible walls where that is higher."""
        seen = None if view is None else wall_ground(plan, ground, taken, origin, res, view)
        return base if seen is None or seen - BASE_WALL_DROP_M <= base else seen - BASE_WALL_DROP_M

    if view is not None:
        for it in held:
            if it["bases"]:
                base = raised(it["bases"][0][0], it["plan"])
                if base > it["bases"][0][0]:
                    it["bases"].insert(0, (base, "walls"))
    if opt["shared_base"]:
        based = [it for it in held if it["bases"]]
        pairs = adjoining([it["plan"] for it in based], layers.get("top"), surface, origin, res)
        # added pieces that stand as one: each alone, or a level group that holds no footprint building
        unit = {k: [k] for k, it in enumerate(based) if it["added"] is not None}
        for group in level_groups(len(based), pairs, rank=[(it["source"] == "lidar", str(it["id"])) for it in based]):
            together = shapely.union_all([based[k]["plan"] for k in group])
            base, _ = _base(together, ground, filled, origin, res)
            if base is None:
                continue
            base = raised(base, together)
            pieces_only = all(based[k]["added"] is not None for k in group)
            for k in group:
                if base != based[k]["bases"][0][0]:
                    based[k]["bases"].insert(0, (base, "shared"))
                if pieces_only:
                    unit[k] = group
                else:
                    unit.pop(k, None)
        walls: dict[int, list] = {}         # by the first piece of a unit: its walls against footprint buildings
        for p in pairs:
            for piece, other in ((p["a"], p["b"]), (p["b"], p["a"])):
                if piece in unit and based[other]["added"] is None:
                    walls.setdefault(unit[piece][0], []).append((-p["shared_m"], str(based[other]["id"]), other))
        for first, against in walls.items():
            base = based[min(against)[2]]["bases"][0][0]
            # ... unless that base takes most of the unit's own walls away, or draws them half as tall again
            own = based[first]["bases"][0][0]
            roof = [it["surf"][_inside(it["plan"], it["win_origin"], res, it["surf"].shape)]
                    for it in (based[k] for k in unit[first])]
            roof = np.concatenate(roof)
            roof = roof[np.isfinite(roof)]
            if roof.size and float(np.median(roof)) > own:
                walls_m = float(np.median(roof)) - own
                if not BASE_ATTACH_MIN * walls_m <= float(np.median(roof)) - base <= BASE_ATTACH_MAX * walls_m:
                    continue
            for k in unit[first]:
                if base != based[k]["bases"][0][0]:
                    based[k]["bases"].insert(0, (base, "attached"))

    # (3) shapes
    buildings = []
    for it in held:
        plan = it["plan"]

        lowest = min((b for b, _ in it["bases"]), default=None)

        def shaped_on(base):
            height = it["surf"] - np.float32(0.0 if base is None else base)
            if base is None:
                height[:] = np.nan
            # What stands SHAPE_MIN_HEIGHT_M over the building's own base is a roof, and still one where
            # a higher base leaves less of it: it is drawn down to the height of one tier
            raise_m = 0.0 if base is None else max(base - lowest, 0.0)
            least = max(SHAPE_MIN_HEIGHT_M - raise_m, SHAPE_TIER_M)
            if opt["shape"]:
                win = it["win"]
                highest = None if base is None or "top" not in layers else layers["top"][win] - np.float32(base)
                return shape_building(plan, height, it["win_origin"], res, tier_m=opt["tier_m"], gable_m=opt["gable_m"],
                                      min_height_m=least, straight_levels=bool(opt["straight_levels"]),
                                      pitched_groups=bool(opt["pitched_groups"]), top=highest,
                                      ndvi=None if ndvi is None else ndvi[win],
                                      landcover=None if landcover is None else landcover[win], thick=thick[win])
            return _one_prism(plan, height, it["win_origin"], res, min_height_m=least)

        candidates = list(it["bases"])
        base, base_from = candidates.pop(0) if candidates else (None, "none")
        shaped = shaped_on(base)
        while not shaped["parts"] and shaped["measured"]:
            # A roof was measured and nothing of it stands over this base: the next lower base, at last
            # the ground under the building itself
            if not candidates and base_from != "filled":
                under = _ground_under(plan, filled, origin, res)
                if under is not None and under < base:
                    candidates.append((under, "filled"))
            if not candidates:
                break
            base, base_from = candidates.pop(0)
            shaped = shaped_on(base)
        flags = it["flags"]
        if not shaped["parts"]:
            if shaped["measured"] and opt["drop"]:
                gone(it, "too low to build on")
                continue
            flags["default_height"] = True
            h = float(opt["default_height_m"])
            shaped = {"parts": _parts_of(plan, h, 0.0, "body", 1),
                      "segments": [], "eave_m": h, "top_m": h, "form": "flat",
                      "roof_m2": round(float(plan.area), 1), "measured": shaped["measured"]}
        flags["measured"] = shaped["measured"]
        for name in ("needles", "crowns", "lowered"):
            flags[name] = shaped.get(name, 0)
        for k, shape in enumerate(opt["shapes"]):
            if shape["kind"] != "spire" or k in shape_report or base is None or "top" not in layers:
                continue
            if not plan.covers(shapely.Point(float(shape["e"]), float(shape["n"]))):
                continue
            spired = with_spire(shaped, plan, layers["top"][it["win"]] - np.float32(base), it["win_origin"], res, shape)
            report = {**shape, "applied": spired is not None, "building": it["id"]}
            shape_report[k] = report                       # (one building carries it: plans do not overlap)
            if spired is not None:
                report.update(spired.pop("spire"))
                shaped = spired
                flags["shape"] = "spire"
        buildings.append({"id": it["id"], "source": it["source"], "geom": plan,
                          "base_m": None if base is None else round(base, 2), "base_from": base_from,
                          "eave_m": shaped["eave_m"], "top_m": shaped["top_m"], "form": shaped["form"],
                          "roof_m2": shaped["roof_m2"], "parts": shaped["parts"], "segments": shaped["segments"],
                          "flags": flags})
    kept_ids = {b["id"] for b in buildings}
    added_report = [{"id": it["id"], **it["added"]} for it in items if it["added"] is not None and it["id"] in kept_ids]
    for k, shape in enumerate(opt["shapes"]):              # a spire no building's plan holds does nothing: say so
        if shape["kind"] == "spire" and k not in shape_report:
            shape_report[k] = {**shape, "applied": False, "building": None}
    return {"buildings": buildings, "dropped": dropped, "added": added_report, "snap": snap, "rejected": rejected,
            "options": opt, "shapes": [shape_report[k] for k in sorted(shape_report)]}


def _one_prism(plan, height: np.ndarray, win_origin, res: float, min_height_m: float = SHAPE_MIN_HEIGHT_M) -> dict:
    """shape_building's result for a building drawn as a single prism at its median roof height
    (no prism when that is under `min_height_m`)."""
    inside = _inside(plan, win_origin, res, height.shape)
    if not inside.any():
        inside = _inside(plan, win_origin, res, height.shape, all_touched=True)
    values = height[inside]
    values = values[np.isfinite(values)]
    area = round(float(plan.area), 1)
    if not values.size or float(np.median(values)) < min_height_m:
        return {"parts": [], "segments": [], "eave_m": None, "top_m": None, "form": None, "roof_m2": area,
                "measured": round(float(values.size / max(inside.sum(), 1)), 3)}
    h = round(float(np.median(values)), 2)
    return {"parts": _parts_of(plan, h, 0.0, "body", 1), "segments": [],
            "eave_m": h, "top_m": h, "form": "flat", "roof_m2": area,
            "measured": round(float(values.size / max(inside.sum(), 1)), 3)}


# ---------------------------------------------------------------- colour of roof tiers
#
# The renderer lights the sides of a prism and not its top, so a tier's side given the roof's own
# colour comes out darker than the roof photo on its top. Measured through render/render.js with
# Media's camera, a wall colour keeps 0.63 of its linear value on walls facing south (the sun's
# side) and 0.32 on walls facing west: the two kinds a frame shows. Dividing by a value between
# the two makes the sides of the sunny slope 1.4 times the roof's mean and those of the other
# slope 0.7 times, which is about what the photo's own sunlit and shaded slopes are.
RISER_GAIN = 0.46


def riser_color(roof_rgb, gain: float = RISER_GAIN) -> list[int]:
    """The "color" of a roof tier (kind "roof") whose roof has the mean photo colour `roof_rgb`
    (0..255 sRGB): that colour divided by `gain` in linear light, clipped to white."""
    c = np.clip(np.asarray(roof_rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) / gain
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return [int(v) for v in np.round(srgb * 255.0)]


# ---------------------------------------------------------------- one call for an area


def area_inputs(cfg: dict) -> dict:
    """Everything build() takes for an area, read from disk: {"footprints", "layers", "ground",
    "origin", "res", "landcover", "exclude", "region", "ndvi"}.

    footprints: the area's footprint file (footprints.buildings_path(cfg)) in local metres, each
    {"id": objectid, "geom", "source", "group": (source, src_id)} (of a footprint in several
    pieces the largest; the others are left out); layers: roof_layers of the
    cached LiDAR grid (lidar.load_layers); landcover: the EnviroAtlas classes on the LiDAR lattice
    when data/raw/<area>_landcover.tif exists, else None; exclude: barriers() of the area's
    streets file (road classes only) and rail file, where they exist (OpenStreetMap's lines,
    moved by the config's "wgs84_to_nad83_m" into the working frame); region: the ground the
    frames show (projection.render_ground_polygon) in local metres; ndvi: the NDVI of the
    area's photo on the LiDAR lattice (pixelmedia.ndvi.for_area: float32, NaN where the photo
    has no data), or None for an area whose photo has no near-infrared band."""
    import json

    import shapely
    from shapely.geometry import shape

    from . import datum
    from . import footprints as footprint_file
    from . import landcover as land
    from . import ndvi as photo_bands
    from . import sources
    from .projection import local_frame, render_ground_polygon

    frame = local_frame(cfg)

    def to_local(geom):
        return shapely.transform(geom, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))

    def lines(suffix, classes=None):
        """The lines of an OpenStreetMap layer of the area in local metres. They are in true WGS84: moved
        into the working frame the footprints and the grid are in (the config's "wgs84_to_nad83_m")."""
        path = sources.RAW / f"{cfg['name']}_{suffix}.geojson"
        if not path.exists():
            return []
        out = []
        for feature in json.loads(path.read_text())["features"]:
            if not feature.get("geometry"):
                continue
            if classes is not None and (feature.get("properties") or {}).get("highway") not in classes:
                continue
            geom = shape(feature["geometry"])
            if cfg.get("wgs84_to_nad83_m"):
                geom = datum.shift_geometry(geom, cfg["wgs84_to_nad83_m"])
            out.append(to_local(geom))
        return out

    grids = lidar.load_layers(cfg, ("dsm", "ground", "low"))
    origin, res = grids["origin"], grids["res"]
    layers = roof_layers(grids["dsm"], grids["low"], grids["ground"], res)
    ground = grids["ground"]
    rows, cols = ground.shape
    del grids
    items = []
    for feature in json.loads(footprint_file.buildings_path(cfg).read_text())["features"]:
        if not feature.get("geometry"):
            continue
        part = _largest_piece(to_local(shape(feature["geometry"])))
        if part is None:
            continue
        props = feature.get("properties") or {}
        source = props.get("source")
        group = (source, props["src_id"]) if props.get("src_id") is not None else None
        items.append({"id": props.get("objectid"), "geom": part, "source": source, "group": group})
    classes = None
    if land.path(cfg).exists():
        classes = np.asarray(land.class_grid_local(cfg, res, (origin[0], origin[1] - rows * res,
                                                                 origin[0] + cols * res, origin[1])))
    bands = photo_bands.for_area(cfg)
    green = None
    if bands is not None:
        if tuple(bands.shape) != (rows, cols) or max(abs(a - b) for a, b in zip(bands.origin, origin)) > 1e-6:
            raise ValueError(f"the photo's bands are on another lattice than the LiDAR grid: shape "
                             f"{tuple(bands.shape)} at {bands.origin}, the grid {(rows, cols)} at {tuple(origin)}")
        green = np.asarray(bands.ndvi, dtype=np.float32)
    return {"footprints": items, "layers": layers, "ground": ground, "origin": origin, "res": res,
            "landcover": classes, "exclude": barriers(lines("streets", ROAD_CLASSES), lines("rail")),
            "region": to_local(render_ground_polygon(cfg)), "ndvi": green}


def for_area(cfg: dict, options: dict | None = None, *, shapes=None) -> dict:
    """build() for an area from the files on disk (area_inputs): the buildings of the scene, what
    was dropped and added, and the shifts. Options come from `options`, else from the config's
    "roofs" key when that is a dict of OPTIONS keys; any other value of the key (true, false,
    absent) means the defaults: whether roofs are built at all is the caller's "building_shapes",
    not this key. Two options are filled from the config unless given: "default_height_m" from
    default_building_height_m, and, with "base": "visible_walls", "view_bearing_deg" from the
    camera's view_bearing_deg. `shapes`, when given, is the option "shapes": the area's reviewed
    roof shapes in local metres (pixelmedia.reviewed.roof_shape_options), which live in a list
    of their own and not in the area's config. The photo's NDVI (area_inputs) is handed to
    build() whenever the area has one."""
    given = options if options is not None else cfg.get("roofs")
    opt = dict(given) if isinstance(given, dict) else {}
    if "default_height_m" not in opt and cfg.get("default_building_height_m") is not None:
        opt["default_height_m"] = float(cfg["default_building_height_m"])
    if opt.get("base") == "visible_walls" and opt.get("view_bearing_deg") is None:
        bearing = (cfg.get("camera") or {}).get("view_bearing_deg")
        if bearing is not None:
            opt["view_bearing_deg"] = float(bearing)
    if shapes is not None:
        opt["shapes"] = list(shapes)
    inputs = area_inputs(cfg)
    return build(inputs["footprints"], inputs["layers"], inputs["ground"], inputs["origin"], inputs["res"],
                 landcover=inputs["landcover"], exclude=inputs["exclude"], region=inputs["region"], options=opt,
                 ndvi=inputs.get("ndvi"))
