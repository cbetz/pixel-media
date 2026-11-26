"""Every tree from the LiDAR canopy.

The renderer draws a tree as a ball [east, north, radius_m] (render/render.js:
center 1.5 + 1.1 r above the ground, r wide, 0.9 r high). Philadelphia's
balls come from the street-tree inventory, plus a regular grid of balls in
woods (pixelmedia.lawns.canopy_trees). Media has no inventory, so every ball
is placed here, from the height grids of pixelmedia.lidar and the land
cover of pixelmedia.landcover:

    trees, qa = trees.area_trees(cfg, buildings=scene_buildings)

What the data is like. The LiDAR was flown leaf-off: a crown is a cloud of
branch returns with the ground showing through it, so the highest-return
surface over a tree is a speckle of tall cells and holes. The land cover
was mapped leaf-on at 1 m: its canopy classes are solid and wider, but they
miss many small trees, they sit half a meter south-east of the LiDAR
crowns, and they say nothing about height. Neither is trusted alone.

How a ball comes about (place):
1. Height above ground = highest return - filled ground. A cell is "tall"
   from min_height_m up. Cells on a building, on a roof (roof_mask, or the
   mask the caller passes) or within a margin of either are not canopy: a
   branch over a roof belongs to a trunk beside the house. Nor is a bridge
   deck over a road or a railway (decks).
2. The tall cells are closed (the holes of a bare crown are filled) and
   blurred into a smooth crown surface; its local maxima are candidate
   treetops.
3. A candidate is a tree when the land cover shows canopy around it and
   the LiDAR has enough tall cells there for its height, or when the LiDAR
   alone shows it clearly: a dense clump of cells with returns at more
   than one height. Poles, wires, signals, vehicles and roof edges fail.
4. Tops are thinned from the tallest down: a tree owns a disc that grows
   with its height, and nothing lower inside it is another tree.
5. No top stays on a roadway, on water, on rail or on anything else the
   caller forbids: it moves to the nearest allowed ground under its own
   crown (a crown over a road belongs to a trunk beside it) or is dropped.
6. Each top gets the canopy that is nearer to it than to any other top;
   the ball's radius is that of a disc of the same area, kept within what
   the renderer draws well. Canopy the balls leave uncovered (a second
   crown on the shoulder of a taller one, a crown wider than the largest
   ball, the inside of woods) gets more balls, and the areas are shared
   out again. That is what fills woods: no grid, the crowns' own spacing.
7. No ball swallows a house: the center keeps a clearance from buildings
   (the outlines given, and every roof of the roof mask) that grows with
   the radius; the ball shrinks to fit and is dropped when it would get
   smaller than the smallest ball.
8. On request, no ball hides ground that must stay in sight from the
   camera (a railway's track bed: "rail_visible_m"; a trolley's track
   where it runs on ground of its own: "tram_visible_m"). A ball floats
   above its trunk, so it hides the ground beyond the trunk as the camera
   sees it; it shrinks until that ground is clear (_view_fit), or is
   dropped when too little of it would be left ("view_min_share").

Everything is deterministic, and the result is in a stable order (north to
south, then west to east), because the renderer tints a ball by its index.

Grid convention (pixelmedia.lidar): arrays are [row, col], row 0 at the
north edge, `res` meter cells, origin = (west edge, north edge) in local
meters; cell (r, c) has its center at (origin[0] + (c + 0.5) * res,
origin[1] - (r + 0.5) * res).
"""

from __future__ import annotations

import json
import math

import numpy as np

from . import landcover, lidar

# Every threshold of the method, with the reason. A config overrides any of
# them under "trees_lidar" (parameters). The numbers quoted are Media's
# (0.5 m cells; the ground polygon of 4.02 km2), measured in November 2026;
# counts "of 29" and "of 81" are cells of the discs of 1.5 m and 2.5 m.
DEFAULTS = {
    # A cell is canopy from this height above ground: over cars (1.5 m),
    # vans and hedges (2 to 2.5 m)
    "min_height_m": 3.0,
    # Tall cells this close to a building or a roof are not canopy: roof
    # edges that stick out of a misplaced footprint, and branches over the
    # eaves
    "building_margin_m": 1.5,
    # Closing radius and blur of the crown surface. A bare crown has holes
    # up to 2 to 3 m across; a pole or a wire is a cell or two wide and
    # all but vanishes in the blur (a 10 m wire comes out at 2 m)
    "close_m": 1.5,
    "sigma_m": 1.0,
    # A top must reach this height on the smoothed surface (a 4 m tree 3 m
    # across does; a 3 m shrub or a single wire does not)
    "min_score_m": 2.5,
    # ...and the highest return within reach_m of it must be a tree's, not a
    # shrub's
    "min_top_m": 4.0,
    "reach_m": 2.0,
    # The disc a tree of height h owns: own0 + own_k * h, within
    # own_min..own_max (2.8 m for a 10 m tree, 5.4 m for a 30 m one)
    "own0_m": 1.5,
    "own_k": 0.13,
    "own_min_m": 2.0,
    "own_max_m": 6.0,
    # Land cover: the canopy classes are moved by this (east, north) to sit
    # on the LiDAR crowns (the registration audit measured them 0.5 m east
    # and 0.5 m south), and a top is "in canopy" when this share of the
    # cells within confirm_radius_m is canopy. A quarter of a 2 m disc is
    # the audit's "one cell of tolerance" at a crown's edge
    "landcover_shift_m": (-0.5, 0.5),
    "confirm_radius_m": 2.0,
    "confirm_share": 0.25,
    # A utility pole with its wires is "in canopy" too where a crown hangs
    # over it: 10 to 13 m tall with 5 to 26 tall cells within 2.5 m, where
    # a tree of that height has 40 to 81 (10,381 of the 10,890 tops in
    # canopy have 40 or more). So a top in canopy needs this many tall cells
    # within 2.5 m per meter of its height, at most clear_large: a small
    # tree may be thin, a tall one may not. It drops 169 tops; of 24 looked
    # at 15 were poles and wires, 6 lay in a crown that other balls cover,
    # 3 could not be told, none was a lone tree
    "confirmed_per_m": 2.5,
    # A top outside the land cover's canopy stays when the LiDAR shows a
    # clump: this many tall cells within 1.5 m (of 29) and within 2.5 m (of
    # 81). A pole with its wires has 2 to 18 and 9 to 26; the street trees
    # the land cover missed have 20 to 29 and 27 to 75
    "clear_small": 20,
    "clear_large": 27,
    # ...and the clump returns the laser from several heights, as a bare
    # crown does; a truck, a tent or a roof the roof test missed returns it
    # from one. A tall cell is layered when its highest and lowest
    # non-ground returns are layer_gap_m apart (more than a steep roof
    # spans within a cell); layered_clear is the share of layered cells
    # among the tall cells within 1.5 m. 97 % of the tops in canopy have
    # it, 92 % of roof interiors do not. Tops in canopy are not asked: a
    # dense evergreen is one surface to the laser, and the land cover saw
    # its leaves
    "layer_gap_m": 1.0,
    "layered_clear": 0.3,
    # The land cover's roads run from wall to wall downtown, sidewalks
    # included: road within this distance of a building is sidewalk, where
    # the street trees stand
    "sidewalk_m": 4.0,
    # How far a top may move off a road, water or rail: the disc it owns
    # plus move_extra_m, at most move_max_m; it keeps move_margin_m from the
    # forbidden ground
    "move_extra_m": 1.0,
    "move_max_m": 7.0,
    "move_margin_m": 0.5,
    # Radius: that of the disc as large as the top's share of the canopy,
    # times radius_scale (the closed leaf-off canopy is smaller than the
    # leafy crown: with 1.1 the balls' discs cover 80 % of the LiDAR canopy,
    # and their union is 79 % as large as the land cover's canopy), within
    # radius_min..radius_max, the sizes the renderer draws well. Canopy
    # further than share_reach_m from every top is nobody's
    "radius_scale": 1.1,
    "radius_min_m": 1.5,
    "radius_max_m": 6.5,
    "share_reach_m": 7.0,
    # A top whose share is under this area is not a crown
    "min_crown_m2": 3.0,
    # Left-over canopy: a ball is added where a disc of fill_radius_m fits
    # into canopy no ball covers, at least fill_spacing_m from another fill.
    # Without this step 11,945 balls cover 62 % of the LiDAR canopy; with it
    # 18,885 cover 80 %. It is the main lever on the count: 2.0 m gives a
    # fifth more balls (22,581, median radius 4.6 m instead of 5.0), 3.0 m a
    # tenth fewer (16,846, 5.3 m). A second round adds half a percent
    "fill_radius_m": 2.5,
    "fill_spacing_m": 4.0,
    "fill_rounds": 1,
    # Clearance of a ball's center from the nearest wall or roof: clear0 +
    # clear_k * radius, so a ball reaches at most a quarter of its radius
    # less half a meter past a wall (1.1 m for the largest). Of 18,885 balls
    # 2,070 shrink for it and 3 are dropped; 6 footprints then have over a
    # tenth of their area under balls and none over a quarter. With 1.0 +
    # 0.5 r it is 56 and 2 (balls reach up to 2.25 m into a roof); with 0 +
    # 1.0 r no ball touches a wall and 3,594 shrink
    "clear0_m": 0.5,
    "clear_k": 0.75,
    # area_forbidden: half widths of the strips kept free along road
    # centerlines and tram tracks (a 5 m lane lies inside nearly every
    # street, so this only adds the lanes the land cover does not see under
    # a closed canopy) and along railway tracks (the bed with its masts and
    # signals, and both tracks of a viaduct: see decks)
    "road_half_width_m": 2.5,
    "rail_half_width_m": 5.0,
    # area_visible: half width of the strip along each railway track (not a
    # tram's) that no ball may hide from the area's camera. None: off, as it
    # was before review D-08, when balls standing clear of the track still
    # hid it: of the 7 px band along the railway in Media's frames 18 % lay
    # behind balls, 54 % in the frame east of the station, where the cutting
    # read as a green strip between two rows of balls. 2.0 is the bed of one
    # track: sleepers 2.6 m long and the ballast shoulders. With it 62 of
    # Media's 18,928 balls shrink (to 3.6 m at the median) and 30 are
    # dropped (12 with no room for the smallest ball, 18 as stubs: see
    # view_min_share), all on the camera's side of the line, and none of
    # the band is hidden. A number of meters, one LiDAR cell or more
    # (area_visible refuses anything else: a thinner strip guards part of
    # the track only)
    "rail_visible_m": None,
    # area_visible: the same for a tram's track (STREET_RAIL) where it runs on ground of its own: half width
    # of the strip along it that no ball may hide. Not in a roadway and not under a road's bridge, by the
    # rail paint's rule of what a roadway is for a track (pixelmedia.railpaint.own_ground): in a street the
    # trolley runs between the street trees, and nothing changes there. None: off, as it was until the
    # tracks were painted into the ground (round R1, Nov. 26, 2026), when balls stood on the bed of Media's
    # trolley east of Providence Road and hid its double track: of the 7 px band along that track in
    # Media's frames 11.6 % lay behind balls (980 of 8,444 px, in two frames), as 10.4 % of the band along
    # its track in State Street does and goes on doing. The trolley's ladder is 2.4 m wide (1.2 m to each
    # side of the line) and its two tracks lie 3.2 to 3.3 m apart. With 2.5 twelve of Media's 18,900 balls
    # change, all of them balls that hid the strip: 9 are dropped (4 with no room for the smallest ball,
    # 5 as stubs) and 3 shrink (to 3.2, 3.4 and 4.0 m), none of the band is hidden, and no ball of
    # another place changes. With 2.0 the same twelve change, but 6 of them stay as smaller balls, two of
    # them in the frames at the ladder's edge (1.5 m and 3.2 m: a bush and a tree growing out of the bed).
    # A number of meters, one LiDAR cell or more, like rail_visible_m
    "tram_visible_m": None,
    # ...and the least a ball may keep of its own radius when it shrinks for that: one that would keep
    # less is left out, not drawn as a stub. Without this, of the 80 balls that 2.0 m shrank in Media 22
    # ended under 2.5 m (the smallest 1.59 m, 0.28 of its radius) and stood as a row of small balls along
    # the camera's side of the cutting (review R-facades-trees-08); with 0.5, 18 of them are left out and
    # the smallest left is 2.01 m. 0: whatever is left of a ball stays, from radius_min_m up, as it was.
    # Read only when ground is kept in sight
    "view_min_share": 0.5,
}

# The built-in roof test (roof_mask)
ROOF_MIN_HEIGHT_M = 2.0
ROOF_MAX_RESIDUAL_M = 0.15
ROOF_MIN_PIECE_M2 = 6.0
ROOF_PLANE_M = 2.5  # the neighbourhood that must be a plane (5 x 5 cells of 0.5 m)
ROOF_PLANE_REACH_M = 2.0  # from a plane cell across a ridge, a hip or a valley
ROOF_PLANE_M2 = 4.0  # plane cells a piece of roof needs

# How render/render.js draws a ball [east, north, r]: its center floats
# BALL_BASE_M + BALL_LIFT * r above the ground; it is r wide and
# BALL_HEIGHT * r high (the mesh is a polyhedron inside that ellipsoid)
BALL_BASE_M, BALL_LIFT, BALL_HEIGHT = 1.5, 1.1, 0.9


def parameters(cfg: dict | None = None, **overrides) -> dict:
    """DEFAULTS, with the config's "trees_lidar" entries and then
    `overrides` on top. An unknown key raises KeyError."""
    out = dict(DEFAULTS)
    for extra in ((cfg or {}).get("trees_lidar") or {}, overrides):
        for key, value in extra.items():
            if key not in DEFAULTS:
                raise KeyError(f"unknown tree parameter {key!r}; known: {', '.join(sorted(DEFAULTS))}")
            out[key] = value
    return out


# ---------------------------------------------------------------- raster tools (numpy only)


def _shift(a: np.ndarray, dr: int, dc: int, fill) -> np.ndarray:
    """`a` moved by dr rows (down) and dc columns (right): out[r, c] =
    a[r - dr, c - dc], `fill` where that falls outside."""
    out = np.full_like(a, fill)
    rows, cols = a.shape
    if abs(dr) >= rows or abs(dc) >= cols:
        return out
    src_r, dst_r = (slice(0, rows - dr), slice(dr, rows)) if dr >= 0 else (slice(-dr, rows), slice(0, rows + dr))
    src_c, dst_c = (slice(0, cols - dc), slice(dc, cols)) if dc >= 0 else (slice(-dc, cols), slice(0, cols + dc))
    out[dst_r, dst_c] = a[src_r, src_c]
    return out


def _disc_rows(radius: float) -> list[tuple[int, int]]:
    """A disc of `radius` cells as [(dr, half_width)]: row dr holds the
    cells dc = -half_width .. half_width (those whose center is within
    `radius` of the middle cell's)."""
    r = int(np.floor(radius + 1e-9))
    return [(dr, int(np.floor(np.sqrt(radius * radius - dr * dr) + 1e-9))) for dr in range(-r, r + 1)]


def _disc_offsets(radius: float) -> np.ndarray:
    """The (dr, dc) of every cell of the disc, nearest first (ties: by row,
    then column), int64 (n, 2)."""
    cells = [(dr * dr + dc * dc, dr, dc) for dr, half in _disc_rows(radius) for dc in range(-half, half + 1)]
    cells.sort()
    return np.array([(dr, dc) for _, dr, dc in cells], dtype=np.int64).reshape(-1, 2)


def _run_filter(a: np.ndarray, half: int, op, fill) -> np.ndarray:
    """op (np.maximum, np.minimum, np.logical_or, np.logical_and) over the
    2 * half + 1 cells of each row centered on the cell; cells outside
    count as `fill`."""
    if half <= 0:
        return a.copy()
    rows, cols = a.shape
    out = np.full((rows, cols + 2 * half), fill, dtype=a.dtype)
    out[:, half:half + cols] = a
    width, done = 2 * half + 1, 1  # out[c] covers the `done` padded cells c .. c + done - 1
    while done * 2 <= width:
        out = op(out, _shift(out, 0, -done, fill))
        done *= 2
    if done < width:
        out = op(out, _shift(out, 0, -(width - done), fill))
    return np.ascontiguousarray(out[:, :cols])  # padded cells c .. c + 2 * half are the cells c - half .. c + half


def _disc_filter(a: np.ndarray, radius: float, op, fill) -> np.ndarray:
    """op over the disc of `radius` cells around each cell (_disc_rows);
    cells outside the array count as `fill`."""
    out = None
    runs: dict[int, np.ndarray] = {}
    for dr, half in _disc_rows(radius):
        if half not in runs:
            runs[half] = _run_filter(a, half, op, fill)
        row = _shift(runs[half], -dr, 0, fill)
        out = row if out is None else op(out, row)
    return out


def _dilate(mask: np.ndarray, radius: float) -> np.ndarray:
    return _disc_filter(mask, radius, np.logical_or, False) if radius >= 1 else mask.copy()


def _erode(mask: np.ndarray, radius: float) -> np.ndarray:
    return _disc_filter(mask, radius, np.logical_and, True) if radius >= 1 else mask.copy()


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of `sigma` cells (separable, zeros outside), float32."""
    a = np.asarray(a, dtype=np.float32)
    if sigma <= 0:
        return a.copy()
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for axis in (1, 0):
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            d = i - r
            out += w * (_shift(a, 0, d, 0.0) if axis == 1 else _shift(a, d, 0, 0.0))
        a = out
    return a


def _plane_residual(z: np.ndarray) -> np.ndarray:
    """RMS residual (m) of the least-squares plane through each cell's 3 x 3
    neighbourhood; NaN where any of the nine cells is NaN."""
    z = z.astype(np.float32)
    rows, cols = z.shape
    p = np.pad(z, 1, constant_values=np.nan)
    n = [[p[i:i + rows, j:j + cols] for j in range(3)] for i in range(3)]
    mean = sum(n[i][j] for i in range(3) for j in range(3)) / 9.0
    bx = (sum(n[i][2] for i in range(3)) - sum(n[i][0] for i in range(3))) / 6.0
    by = (sum(n[2][j] for j in range(3)) - sum(n[0][j] for j in range(3))) / 6.0
    ss = np.zeros_like(z)
    for i in range(3):
        for j in range(3):
            d = n[i][j] - (mean + bx * (j - 1) + by * (i - 1))
            ss += d * d
    return np.sqrt(ss / 9.0)


class _DiscCount:
    """How many True cells of a mask lie in a disc around any cell, from a
    summed-area table (the disc is a stack of rectangles)."""

    def __init__(self, mask: np.ndarray):
        self.shape = mask.shape
        table = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int32)
        np.cumsum(mask, axis=0, out=table[1:, 1:], dtype=np.int32)
        np.cumsum(table[1:, 1:], axis=1, out=table[1:, 1:])
        self.table = table

    def at(self, rows: np.ndarray, cols: np.ndarray, radius: float) -> np.ndarray:
        """Count within the disc of `radius` cells around each (row, col);
        cells outside the array count as False."""
        total = np.zeros(len(rows), dtype=np.int64)
        h, w = self.shape
        strips: list[list[int]] = []  # [dr0, dr1, half]: consecutive rows of one width are one rectangle
        for dr, half in _disc_rows(radius):
            if strips and strips[-1][2] == half and strips[-1][1] == dr - 1:
                strips[-1][1] = dr
            else:
                strips.append([dr, dr, half])
        t = self.table
        for dr0, dr1, half in strips:
            r0, r1 = np.clip(rows + dr0, 0, h), np.clip(rows + dr1 + 1, 0, h)
            c0, c1 = np.clip(cols - half, 0, w), np.clip(cols + half + 1, 0, w)
            total += t[r1, c1] - t[r0, c1] - t[r1, c0] + t[r0, c0]
        return total


def disc_cells(radius: float) -> int:
    """Number of cells in a disc of `radius` cells (29 for 3, 81 for 5)."""
    return int(sum(2 * half + 1 for _, half in _disc_rows(radius)))


# ---------------------------------------------------------------- masks


def roof_mask(dsm: np.ndarray, low: np.ndarray | None, ground: np.ndarray, filled: np.ndarray | None = None,
              res: float = lidar.RES_M) -> np.ndarray:
    """A simple roof test from the height grids alone: True on roofs.

    It starts from the registration audit's rule (a02_roofmask.py): a cell
    is roof when it has no ground return, stands ROOF_MIN_HEIGHT_M or more
    above the filled ground, and the plane through its 3 x 3 neighbourhood
    fits within ROOF_MAX_RESIDUAL_M, or it adjoins such a cell; applied to
    the highest return and, with `low` (the lowest class-1 return), to
    that too, which finds a roof under bare branches. Pieces under
    ROOF_MIN_PIECE_M2 are dropped.

    Dense evergreens, hedges and the thick middle of a crown pass that
    rule: the laser does not get into them, and 1.5 m of their surface is
    as flat as a roof. What they lack is a plane of any size. So a roof
    cell must also lie within ROOF_PLANE_REACH_M of a cell whose 2.5 m
    neighbourhood (ROOF_PLANE_M) is a plane to the same tolerance, on
    either surface, and a connected piece of such cells must hold
    ROOF_PLANE_M2 of plane cells.

    Measured on Media's ground polygon: the audit's rule gives 53.5 ha,
    this one 48.4 ha. Inside footprints (1 m in from the outline) 3.1 % of
    the audit's roof cells are lost: dormers, turrets, roofs under thick
    branches. More than 2 m from any footprint 2.0 ha remain of 4.4 ha; of
    24 pieces looked at that it removes there (10 m2 or more, 4 m or
    higher) 21 were conifers, crowns or hedges and 3 could not be told, and
    of 24 it keeps under the land cover's canopy 18 were roofs under
    branches, 3 vegetation (a trimmed hedge, two dense shrubs) and 3
    could not be told. Box trucks and buses pass as roofs, which suits a
    tree mask.

    place() uses this mask for what no building outline covers: sheds,
    roofs newer than the outlines, vehicles."""
    from rasterio.features import sieve

    if filled is None:
        filled = lidar.filled_ground(ground, res)
    no_ground = np.isnan(ground)
    roof = np.zeros(dsm.shape, dtype=bool)
    surfaces = [s for s in (dsm, low) if s is not None]
    for surface in surfaces:
        with np.errstate(invalid="ignore"):
            elevated = np.isfinite(surface) & no_ground & (surface - filled >= ROOF_MIN_HEIGHT_M)
            core = elevated & (_plane_residual(surface) < ROOF_MAX_RESIDUAL_M)
        roof |= elevated & _dilate(core, 1.5)  # the eight neighbours
    if not roof.any():
        return roof
    size = max(1, int(round(ROOF_MIN_PIECE_M2 / (res * res))))
    roof &= sieve(roof.astype(np.uint8), size=size, connectivity=8).astype(bool)

    # cells on a plane of ROOF_PLANE_M, and the roof cells in reach of one
    plane = np.zeros(dsm.shape, dtype=bool)
    for surface in surfaces:
        plane |= _plane_cells(surface, roof, res)
    roof &= _dilate(plane, ROOF_PLANE_REACH_M / res)
    return _pieces_holding(roof, plane, ROOF_PLANE_M2 / (res * res))


def _pieces_holding(mask: np.ndarray, marks: np.ndarray, minimum: float) -> np.ndarray:
    """`mask` without its connected pieces (cells that touch, corners
    included) that hold fewer than `minimum` cells of `marks`."""
    from rasterio.features import rasterize as _rasterize
    from rasterio.features import shapes
    from rasterio.transform import Affine

    if not mask.any():
        return mask.copy()
    identity = Affine(1, 0, 0, 0, 1, 0)
    pieces = [g for g, _ in shapes(mask.astype(np.uint8), mask=mask, connectivity=8, transform=identity)]
    ids = _rasterize([(g, i + 1) for i, g in enumerate(pieces)], out_shape=mask.shape, transform=identity, fill=0,
                     dtype="int32")
    keep = np.bincount(ids[marks & mask], minlength=len(pieces) + 1) >= minimum
    keep[0] = False
    return mask & keep[ids]


def _plane_cells(surface: np.ndarray, where: np.ndarray, res: float) -> np.ndarray:
    """The cells of `where` whose ROOF_PLANE_M neighbourhood of `surface`
    is a plane within ROOF_MAX_RESIDUAL_M."""
    out = np.zeros(surface.shape, dtype=bool)
    rows, cols = np.nonzero(where)
    if len(rows):
        half = max(1, int(round(ROOF_PLANE_M / res / 2 - 0.5)))
        flat = _plane_fit_at(surface, rows, cols, half) < ROOF_MAX_RESIDUAL_M
        out[rows[flat], cols[flat]] = True
    return out


def decks(dsm: np.ndarray, where: np.ndarray, res: float = lidar.RES_M) -> np.ndarray:
    """True on bridge decks among the cells of `where` (tall cells over a
    road or a railway): cells of the highest return that lie on a plane of
    ROOF_PLANE_M, in pieces that hold ROOF_PLANE_M2 of them, and the cells
    of `where` within ROOF_PLANE_REACH_M of those.

    The roof test wants a cell without a ground return, and a bridge can
    have one: the laser sees the ground under it from the side, or through
    an open deck. Of Media's railway trestle (180 m long, 11 to 31 m above
    the valley floor at the west edge of the area) two cells in three have
    a ground return, and the roof test takes a quarter of the deck. A crown
    over a road is never a plane."""
    plane = _plane_cells(dsm, where, res)
    if not plane.any():
        return plane
    near = where & _dilate(plane, ROOF_PLANE_REACH_M / res)
    return _pieces_holding(near, plane, ROOF_PLANE_M2 / (res * res))


def _plane_fit_at(z: np.ndarray, rows: np.ndarray, cols: np.ndarray, half: int, chunk: int = 200_000) -> np.ndarray:
    """RMS residual (m) of the least-squares plane through the (2 * half +
    1)^2 neighbourhood of each given cell; inf where the neighbourhood
    leaves the grid or holds a NaN."""
    d = np.arange(-half, half + 1)
    dy, dx = (a.ravel() for a in np.meshgrid(d, d, indexing="ij"))
    n = len(dy)
    sxx = float((dx * dx).sum())
    h, w = z.shape
    out = np.full(len(rows), np.inf)
    for i in range(0, len(rows), chunk):
        r, c = rows[i:i + chunk], cols[i:i + chunk]
        inside = (r >= half) & (r < h - half) & (c >= half) & (c < w - half)
        v = z[r[inside][:, None] + dy[None, :], c[inside][:, None] + dx[None, :]].astype(np.float64)
        v -= v[:, [n // 2]]  # heights relative to the middle cell: small numbers
        ss = (v * v).sum(1) - v.sum(1) ** 2 / n - (v * dx).sum(1) ** 2 / sxx - (v * dy).sum(1) ** 2 / sxx
        res = np.sqrt(np.maximum(ss, 0.0) / n)
        res[~np.isfinite(res)] = np.inf
        out[i:i + chunk][inside] = res
    return out


def _geometries(items) -> list:
    """Shapely geometries from shapely geometries or scene building dicts
    ({"polys": [[exterior, hole, ...], ...]}), empty and invalid ones left
    out."""
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    out = []
    for item in items or ():
        if isinstance(item, dict):
            geoms = [Polygon(rings[0], rings[1:]) for rings in item.get("polys", ()) if rings and len(rings[0]) >= 3]
        else:
            geoms = [item]
        for g in geoms:
            if g is None or g.is_empty:
                continue
            if not g.is_valid:
                g = make_valid(g)
            if not g.is_empty:
                out.append(g)
    return out


def rasterize(geoms, shape, origin, res: float = lidar.RES_M, all_touched: bool = False) -> np.ndarray:
    """True where a cell's center lies inside one of the geometries
    (shapely, local meters), or, with all_touched, where the cell touches
    one."""
    from rasterio.features import rasterize as _rasterize

    shapes = [(g, 1) for g in geoms if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros(shape, dtype=bool)
    return _rasterize(shapes, out_shape=shape, transform=lidar._transform(origin, res), fill=0, dtype="uint8",
                      all_touched=all_touched).astype(bool)


def road_surface(classes: np.ndarray, built: np.ndarray | None, res: float, sidewalk_m: float) -> np.ndarray:
    """True on the roadway: the land cover's road classes (roads, and
    canopy over roads) without the strip of `sidewalk_m` along buildings.

    Downtown the land cover's roads run from building line to building
    line, sidewalks included, and that is where the street trees stand; in
    the residential streets a lawn lies between road and house and the
    class ends at the curb. Buildings are the given mask plus the land
    cover's own structures."""
    road = np.isin(classes, (landcover.ROADS, landcover.CANOPY_OVER_ROADS))
    walls = np.isin(classes, (landcover.STRUCTURES, landcover.CANOPY_OVER_STRUCTURES))
    if built is not None:
        walls = walls | built
    return road & ~_dilate(walls, sidewalk_m / res)


# ---------------------------------------------------------------- crowns


def crown_surface(tall_height: np.ndarray, res: float, close_m: float, sigma_m: float):
    """(surface, canopy): the smoothed crown surface (m) and the closed
    canopy mask, from the height of the tall canopy cells (0 elsewhere).

    Closing (a maximum then a minimum over a disc of close_m) fills the
    holes of a bare crown without widening it, and leaves a pole or a wire
    as thin as it was; the blur then takes those down to a fraction of
    their height while a crown keeps most of its own."""
    radius = close_m / res
    h = np.asarray(tall_height, dtype=np.float32)
    if radius >= 1:
        h = _disc_filter(_disc_filter(h, radius, np.maximum, -np.inf), radius, np.minimum, np.inf)
    return _blur(h, sigma_m / res), h > 0


def _thin(rows, cols, score, radius_cells) -> np.ndarray:
    """Greedy thinning, best score first (ties: north to south, west to
    east): a candidate stays unless a kept one lies within that kept one's
    radius. Returns the indices kept, in the order kept."""
    order = np.lexsort((cols, rows, -np.asarray(score, dtype=np.float64)))
    cell = float(max(np.max(radius_cells, initial=1.0), 1.0))
    buckets: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    kept = []
    rl, cl, wl = rows.tolist(), cols.tolist(), np.asarray(radius_cells, float).tolist()
    for i in order.tolist():
        y, x = float(rl[i]), float(cl[i])
        gy, gx = int(y // cell), int(x // cell)
        taken = False
        for ay in (gy - 1, gy, gy + 1):
            for ax in (gx - 1, gx, gx + 1):
                for yy, xx, rr in buckets.get((ay, ax), ()):
                    if (yy - y) ** 2 + (xx - x) ** 2 < rr * rr:
                        taken = True
                        break
                if taken:
                    break
            if taken:
                break
        if not taken:
            buckets.setdefault((gy, gx), []).append((y, x, wl[i]))
            kept.append(i)
    return np.array(kept, dtype=np.int64)


def _shares(rows, cols, canopy, reach_cells: float):
    """(area, label): for each top the number of canopy cells nearer to it
    than to any other top and within reach, and the label grid (-1 where
    no top is within reach). A cell as near to two tops goes to the one it
    lies north of, or else west of: _disc_offsets takes offsets of one
    length by row and then by column, so the top that reaches the cell
    with the smallest row offset (the cell is north of that top, rows
    counting southward) writes first. The tops must be distinct cells."""
    label = np.full(canopy.shape, -1, dtype=np.int32)
    h, w = canopy.shape
    index = np.arange(len(rows), dtype=np.int32)
    for dr, dc in _disc_offsets(reach_cells):
        r, c = rows + dr, cols + dc
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        r, c, i = r[ok], c[ok], index[ok]
        free = label[r, c] < 0
        # two tops never reach one cell by the same offset, so the write is unambiguous
        label[r[free], c[free]] = i[free]
    owned = canopy & (label >= 0)
    return np.bincount(label[owned], minlength=len(rows)), label


def _stamp(shape, rows, cols, radius_cells) -> np.ndarray:
    """True within radius_cells[i] of (rows[i], cols[i])."""
    out = np.zeros(shape, dtype=bool)
    if not len(rows):
        return out
    h, w = shape
    r2 = np.asarray(radius_cells, dtype=np.float64) ** 2
    for dr, dc in _disc_offsets(float(np.max(radius_cells))):
        ok = (dr * dr + dc * dc) <= r2
        r, c = rows[ok] + dr, cols[ok] + dc
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        out[r[inside], c[inside]] = True
    return out


def _distance_to(mask: np.ndarray, rows, cols, reach_cells: float) -> np.ndarray:
    """Distance in cells from each (row, col) to the nearest True cell of
    `mask` (center to center), inf when there is none within reach_cells."""
    out = np.full(len(rows), np.inf)
    h, w = mask.shape
    for dr, dc in _disc_offsets(reach_cells):
        todo = np.isinf(out)
        if not todo.any():
            break
        r, c = rows[todo] + dr, cols[todo] + dc
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        hit = np.zeros(len(r), dtype=bool)
        hit[inside] = mask[r[inside], c[inside]]
        out[np.nonzero(todo)[0][hit]] = np.hypot(dr, dc)
    return out


def _nearest_allowed(rows, cols, allowed, prefer, reach_cells):
    """For each (row, col) the nearest cell where `allowed` is True within
    reach_cells[i], taking a cell of `prefer` when there is one in reach.
    Returns (rows, cols, found)."""
    out_r, out_c = rows.copy(), cols.copy()
    found = np.zeros(len(rows), dtype=bool)
    if not len(rows):
        return out_r, out_c, found
    h, w = allowed.shape
    reach2 = np.asarray(reach_cells, dtype=np.float64) ** 2
    for mask in (allowed & prefer, allowed):
        for dr, dc in _disc_offsets(float(np.max(reach_cells))):
            todo = ~found & ((dr * dr + dc * dc) <= reach2)
            if not todo.any():
                continue
            r, c = rows[todo] + dr, cols[todo] + dc
            inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            hit = np.zeros(len(r), dtype=bool)
            hit[inside] = mask[r[inside], c[inside]]
            idx = np.nonzero(todo)[0][hit]
            out_r[idx], out_c[idx] = r[hit], c[hit]
            found[idx] = True
    return out_r, out_c, found


def _view_terms(view):
    """What a ball hides, for a camera given as (bearing_deg, elevation_deg):
    the bearing it looks along and the angle it looks down at (the area
    config's "camera": "view_bearing_deg", "elevation_deg").

    The view is orthographic. A point at height h is drawn where the ground
    point h / tan(elevation) further along the view is drawn. So a ball of
    radius r on a trunk at the origin hides, on the ground, the ellipse
    centered `base + lift * r` along the view, r wide across it and
    `along * r` long each way: a cell at (across, ahead) is hidden when
    (across / r)^2 + ((ahead - base - lift * r) / (along * r))^2 <= 1.

    Returns (east, north) of the view direction, base, lift, along. Raises
    ValueError when lift >= along (an elevation of about 32 degrees or
    less with the renderer's ball): the hidden ellipses of a small and a
    large ball are then no longer one inside the other, a small ball can
    hide what a larger, higher one clears, and "shrink until it fits" has
    no single answer."""
    try:
        bearing, elevation = (math.radians(float(v)) for v in view)
    except (TypeError, ValueError):
        raise ValueError(f"view must be (bearing_deg, elevation_deg) of the camera, not {view!r}") from None
    if not 0 < elevation <= math.pi / 2:
        raise ValueError(f"the view's elevation must be above 0 and at most 90 degrees, not {view[1]!r}")
    base = BALL_BASE_M / math.tan(elevation)
    lift = BALL_LIFT / math.tan(elevation)
    along = math.hypot(math.sin(elevation), BALL_HEIGHT * math.cos(elevation)) / math.sin(elevation)
    if lift >= along:
        raise ValueError(f"a view elevation of {view[1]!r} degrees is too flat for the in-sight rule: a small ball "
                         "would hide ground that a larger one clears")
    return (math.sin(bearing), math.cos(bearing)), base, lift, along


def _view_fit(seen: np.ndarray, origin, res: float, e, n, radius, view) -> np.ndarray:
    """For each ball [e, n, radius] the largest radius, at most its own,
    with which it hides none of the True cells of `seen` (cell centers)
    from the camera `view` (_view_terms). Floored to a centimeter, so that
    rounding the result cannot bring a cell back behind the ball. A ball
    that hides nothing keeps its radius exactly. The answer holds for the
    positions given: place() passes them as the list will hold them,
    rounded to a centimeter.

    The hidden ellipses of one trunk grow one inside the other, so each
    cell has one radius from which it is hidden: the positive root of
    (1 - c^2) r^2 + 2 B c r - (A + B^2) = 0 with A = across^2,
    B = (ahead - base) / along, c = lift / along. The ball may be as large
    as the smallest of these."""
    (ue, un), base, lift, along = _view_terms(view)
    radius = np.asarray(radius, dtype=np.float64)
    out = radius.copy()
    if not len(out) or not seen.any():
        return out
    c = lift / along
    h, w = seen.shape
    rows = np.floor((origin[1] - np.asarray(n, dtype=np.float64)) / res).astype(np.int64)
    cols = np.floor((np.asarray(e, dtype=np.float64) - origin[0]) / res).astype(np.int64)
    # the furthest cell a ball can hide lies base + (lift + along) * r ahead of its trunk
    reach = np.ceil((base + (lift + along) * radius) / res + 1.0).astype(np.int64)
    in_rows, in_cols = np.nonzero(seen.any(axis=1))[0], np.nonzero(seen.any(axis=0))[0]
    near = (rows + reach >= in_rows[0]) & (rows - reach <= in_rows[-1]) \
        & (cols + reach >= in_cols[0]) & (cols - reach <= in_cols[-1])
    for i in np.nonzero(near)[0]:
        k = int(reach[i])
        r0, r1, c0, c1 = max(rows[i] - k, 0), min(rows[i] + k + 1, h), max(cols[i] - k, 0), min(cols[i] + k + 1, w)
        if r1 <= r0 or c1 <= c0 or not seen[r0:r1, c0:c1].any():
            continue
        rr, cc = np.nonzero(seen[r0:r1, c0:c1])
        de = origin[0] + (cc + c0 + 0.5) * res - e[i]
        dn = origin[1] - (rr + r0 + 0.5) * res - n[i]
        across, ahead = de * un - dn * ue, de * ue + dn * un
        b = (ahead - base) / along
        hidden_from = (-b * c + np.sqrt(b * b + (1.0 - c * c) * across * across)) / (1.0 - c * c)
        fits = float(hidden_from.min())
        if fits <= out[i]:
            out[i] = max(np.floor(fits * 100.0 - 1e-9) / 100.0, 0.0)
    return out


# ---------------------------------------------------------------- the trees

# How a tree got in (the "why" of place()'s detail): the land cover
# confirmed its top, the LiDAR alone showed it clearly, or it fills canopy
# the other balls left over
LANDCOVER, CLEAR, FILL = "landcover", "clear", "fill"


class _Tops:
    """Arrays about a set of tops that stay in step ("rows", "cols" and
    whatever else is put in)."""

    def __init__(self, **arrays):
        self.arrays = dict(arrays)

    def __len__(self):
        return len(self.arrays["rows"])

    def __getitem__(self, key):
        return self.arrays[key]

    def __setitem__(self, key, value):
        self.arrays[key] = value

    def take(self, index) -> "_Tops":
        return _Tops(**{k: v[index] for k, v in self.arrays.items()})

    def plus(self, other: "_Tops") -> "_Tops":
        return _Tops(**{k: np.concatenate([v, other[k]]) for k, v in self.arrays.items()})


def place(dsm: np.ndarray, ground: np.ndarray, origin, res: float = lidar.RES_M, *, low: np.ndarray | None = None,
          filled: np.ndarray | None = None, classes: np.ndarray | None = None, buildings=(),
          roof: np.ndarray | None = None, forbidden=None, region=None, params: dict | None = None,
          detail: bool = False, keep_visible=None, view=None):
    """The trees of a height grid: [[east, north, radius_m], ...] in local
    meters, rounded to a centimeter, ordered north to south and then west
    to east.

    dsm, ground  highest return and lowest ground return (lidar.load_layers),
                 float32 [row, col], NaN where empty
    origin, res  the grid's (west edge, north edge) in local meters and
                 its cell size
    low          lowest class-1 return (lidar.load_layers "low"). It lets
                 the built-in roof test find a roof under bare branches
                 and tells a crown (returns at several heights) from a
                 solid object. Without it neither is done
    filled       lidar.filled_ground(ground) of the WHOLE grid, cut to this
                 window; computed from `ground` when absent (which is only
                 right for a whole grid)
    classes      land cover class codes on the same lattice
                 (landcover.class_grid_local(cfg, res, bounds)), uint8.
                 Without it nothing is confirmed by the land cover: only
                 the clumps the LiDAR shows clearly become trees, and roads
                 and water are unknown
    buildings    shapely geometries or scene building dicts in local
                 meters. Their ground is no canopy, and balls keep clear of
                 them
    roof         bool grid, True on roofs and on nothing else. When None,
                 roof_mask() is used. Roofs are no canopy either, and balls
                 keep clear of them as of buildings. A mask by the audit's
                 rule alone (pixelmedia.roofs.roof_layers()["roof"]) takes
                 dense evergreens for roofs: with it Media loses 539 balls
                 and 1,600 more shrink. Give the scene's buildings as
                 `buildings` and leave this None instead
    forbidden    more ground no ball may center on: a bool grid, or shapely
                 geometries in local meters (area_forbidden)
    keep_visible ground no ball may hide from the camera: a bool grid, or
                 shapely geometries in local meters (area_visible: a
                 railway's track bed). A ball that would hide any of it
                 shrinks until it does not, and is dropped when it would
                 get smaller than the smallest ball or keep less than
                 view_min_share of its radius (a stub). None or nothing:
                 no such rule, as before. Needs `view`. Or {name: a grid
                 or geometries}: all of it is kept in sight as one ground,
                 and the counts say what each name's ground did
    view         (bearing_deg, elevation_deg) of the camera the scene is
                 rendered with (the config's "camera": "view_bearing_deg",
                 "elevation_deg"); see _view_terms for what a ball hides
    region       shapely polygon in local meters: only balls centered in
                 it are returned (the render ground polygon)
    params       parameters(); DEFAULTS when None
    detail       also return a dict: per-tree arrays in the order of the
                 list ("e", "n", "r", "height" of the top above ground,
                 "why": LANDCOVER, CLEAR or FILL, "rows", "cols", and the
                 evidence at the top: "n_small", "n_large", "layered",
                 "canopy_share"), "counts" of what was dropped and why,
                 "rejected" candidates (rows, cols, e, n, height and the
                 reason: "thin", "sparse" or "solid") and the grids
                 "canopy", "blocked", "road", "nogo" and "surface". With
                 keep_visible the counts also hold "shrunk_for_view",
                 "dropped_for_view" and, of those, "dropped_as_stub"; with
                 named ground also "kept_in_sight": {name: {"cells": the
                 grid cells of that ground, "shrunk", "dropped": the balls
                 that hid some of it and shrank or were dropped (a ball
                 that hid ground of two names counts under both),
                 "shrunk_in_region", "dropped_in_region": those of them
                 centered in `region`, which are the ones the list would
                 hold; the counts before are of the whole grid, like every
                 count but "trees"}}."""
    p = dict(DEFAULTS) if params is None else params
    dsm = np.asarray(dsm)
    shape = dsm.shape
    cells = lambda meters: meters / res  # noqa: E731
    if filled is None:
        filled = lidar.filled_ground(ground, res)
    geoms = _geometries(buildings)

    # 1. tall cells that are not building
    built = rasterize(geoms, shape, origin, res)
    roof = roof_mask(dsm, low, ground, filled, res) if roof is None else np.asarray(roof, dtype=bool)
    with np.errstate(invalid="ignore"):
        height = np.where(np.isfinite(dsm), dsm - filled, 0.0).astype(np.float32)
    blocked = _dilate(built | roof, cells(p["building_margin_m"]))
    # ground no ball centers on: the roadway, water, and what the caller forbids
    road = road_surface(classes, built, res, p["sidewalk_m"]) if classes is not None else np.zeros(shape, dtype=bool)
    nogo = road.copy()
    if classes is not None:
        nogo |= classes == landcover.WATER
    if forbidden is not None:
        nogo |= np.asarray(forbidden, dtype=bool) if isinstance(forbidden, np.ndarray) \
            else rasterize(_geometries(forbidden), shape, origin, res, all_touched=True)
    # a bridge that carries a road or a railway is no canopy, and the roof test can miss it
    deck = decks(dsm, (height >= p["min_height_m"]) & nogo & ~blocked, res)
    blocked |= _dilate(deck, cells(p["building_margin_m"]))
    tall = (height >= p["min_height_m"]) & ~blocked
    tall_height = np.where(tall, height, np.float32(0.0))

    # 2. crown surface and candidate tops
    surface, canopy = crown_surface(tall_height, res, p["close_m"], p["sigma_m"])
    canopy &= ~blocked
    local_top = _disc_filter(tall_height, cells(p["reach_m"]), np.maximum, -np.inf)
    peak = (surface >= p["min_score_m"]) & (surface >= _disc_filter(surface, 1.5, np.maximum, -np.inf)) \
        & (local_top >= p["min_top_m"])
    rows, cols = np.nonzero(peak)
    counts = {"candidates": int(len(rows)), "deck_m2": round(float(deck.sum() * res * res), 1)}

    # 3. the land cover, or a clear clump with returns at more than one height
    tall_count = _DiscCount(tall)
    canopy_count = _DiscCount(np.isin(classes, landcover.CANOPY)) if classes is not None else None
    layered_count = None
    if low is not None:
        with np.errstate(invalid="ignore"):
            layered_count = _DiscCount(tall & (dsm - np.asarray(low) >= p["layer_gap_m"]))
    small, large, confirm = cells(1.5), cells(2.5), cells(p["confirm_radius_m"])
    shift_c, shift_r = int(round(p["landcover_shift_m"][0] / res)), int(round(-p["landcover_shift_m"][1] / res))

    def tops_at(rows, cols, fill: bool = False) -> _Tops:
        """The cells as tops, with the evidence at each, "keep" and the
        "reason" of those not kept."""
        height = local_top[rows, cols]
        n_small, n_large = tall_count.at(rows, cols, small), tall_count.at(rows, cols, large)
        clump = (n_small >= p["clear_small"] * disc_cells(small) / 29.0) \
            & (n_large >= p["clear_large"] * disc_cells(large) / 81.0)
        layered = layered_count.at(rows, cols, small) / np.maximum(n_small, 1) if layered_count is not None \
            else np.ones(len(rows))
        # the canopy classes moved onto the LiDAR crowns: shifted[r, c] = canopy[r - shift_r, c - shift_c]
        share = canopy_count.at(rows - shift_r, cols - shift_c, confirm) / float(disc_cells(confirm)) \
            if canopy_count is not None else np.zeros(len(rows))
        in_canopy = share >= p["confirm_share"]
        # a fill stands inside canopy that has room for it, which no pole or wire makes
        thick = np.ones(len(rows), dtype=bool) if fill else \
            n_large >= np.minimum(p["clear_large"], p["confirmed_per_m"] * height) * disc_cells(large) / 81.0
        clear = clump & (layered >= p["layered_clear"])
        keep = (in_canopy & thick) | clear
        reason = np.where(keep, "", np.where(in_canopy, "thin", np.where(clump, "solid", "sparse"))).astype(object)
        why = np.full(len(rows), FILL, dtype=object) if fill else \
            np.where(in_canopy & thick, LANDCOVER, CLEAR).astype(object)
        return _Tops(rows=rows, cols=cols, height=height, score=surface[rows, cols], why=why, n_small=n_small,
                     n_large=n_large, layered=layered, canopy_share=share, keep=keep, reason=reason)

    tops = tops_at(rows, cols)
    keep = tops["keep"]
    rejected = {k: tops[k][~keep] for k in ("rows", "cols", "reason", "height", "n_small", "n_large", "canopy_share")}
    counts.update(confirmed=int((keep & (tops["why"] == LANDCOVER)).sum()),
                  clear=int((keep & (tops["why"] == CLEAR)).sum()),
                  **{f"dropped_{name}": int((tops["reason"] == name).sum()) for name in ("thin", "sparse", "solid")})
    tops = tops.take(keep)

    # 4. one top per tree: the taller tree owns its disc
    def owned(tops):
        return cells(np.clip(p["own0_m"] + p["own_k"] * tops["height"], p["own_min_m"], p["own_max_m"]))

    before = len(tops)
    tops = tops.take(_thin(tops["rows"], tops["cols"], tops["score"], owned(tops)))
    counts["dropped_in_taller_crown"] = before - len(tops)

    # 5. off roads, water and rail: a crown over a road belongs to a trunk beside it
    allowed = ~_dilate(nogo, cells(p["move_margin_m"])) & ~blocked
    on = nogo[tops["rows"], tops["cols"]]
    counts.update(on_forbidden_ground=int(on.sum()), moved=0, dropped_no_ground=0, merged_after_move=0)
    if on.any():
        reach = np.minimum(owned(tops.take(on)) + cells(p["move_extra_m"]), cells(p["move_max_m"]))
        moved_r, moved_c, found = _nearest_allowed(tops["rows"][on], tops["cols"][on], allowed, canopy, reach)
        index = np.nonzero(on)[0]
        tops["rows"][index[found]], tops["cols"][index[found]] = moved_r[found], moved_c[found]
        stay = np.ones(len(tops), dtype=bool)
        stay[index[~found]] = False
        counts.update(moved=int(found.sum()), dropped_no_ground=int((~found).sum()))
        tops = tops.take(stay)
        before = len(tops)
        tops = tops.take(_thin(tops["rows"], tops["cols"], tops["score"], owned(tops)))  # moved into another's disc
        counts["merged_after_move"] = before - len(tops)

    # 6. radius from each top's share of the canopy; more balls where canopy is left over
    def natural_radius(tops):
        area, _ = _shares(tops["rows"], tops["cols"], canopy, cells(p["share_reach_m"]))
        return np.sqrt(area * res * res / np.pi)

    counts["filled"] = 0
    for _ in range(int(p["fill_rounds"])):
        drawn = np.clip(natural_radius(tops) * p["radius_scale"], 0.0, p["radius_max_m"])
        covered = _stamp(shape, tops["rows"], tops["cols"], cells(drawn))
        room = _erode(canopy & ~covered, cells(p["fill_radius_m"])) & allowed
        fill_r, fill_c = np.nonzero(room)
        if not len(fill_r):
            break
        fills = tops_at(fill_r, fill_c, fill=True)
        inward = _depth(room)[fill_r, fill_c]
        good = fills["keep"] & (fills["height"] >= p["min_top_m"])
        fills, inward = fills.take(good), inward[good]
        if not len(fills):
            break
        # the middle of a left-over piece first, then the higher part of the crown surface
        fills = fills.take(_thin(fills["rows"], fills["cols"], inward.astype(np.float32) + fills["score"] / 1000.0,
                                 np.full(len(fills), cells(p["fill_spacing_m"]))))
        tops = tops.plus(fills)
        counts["filled"] += len(fills)
    natural = natural_radius(tops)
    crown = natural * natural * np.pi >= p["min_crown_m2"]
    counts["dropped_no_crown"] = int((~crown).sum())
    tops["radius"] = np.clip(natural * p["radius_scale"], p["radius_min_m"], p["radius_max_m"])
    tops = tops.take(crown)
    tops["e"] = origin[0] + (tops["cols"] + 0.5) * res
    tops["n"] = origin[1] - (tops["rows"] + 0.5) * res

    # 7. clear of buildings and of roofs: shrink to fit, drop what would get too small
    counts.update(shrunk=0, dropped_at_building=0)
    if len(tops):
        # a roof no outline covers is a house all the same (and will be one in the scene)
        furthest = p["clear0_m"] + p["clear_k"] * p["radius_max_m"]
        distance = _distance_to(roof, tops["rows"], tops["cols"], cells(furthest) + 1.0) * res - res / 2
        if geoms:
            import shapely

            pair, gap = shapely.STRtree(geoms).query_nearest(shapely.points(tops["e"], tops["n"]),
                                                              return_distance=True, all_matches=False)
            to_wall = np.full(len(tops), np.inf)
            to_wall[pair[0]] = gap
            distance = np.minimum(distance, to_wall)
        fits = (distance - p["clear0_m"]) / p["clear_k"] if p["clear_k"] > 0 \
            else np.where(distance >= p["clear0_m"], np.inf, 0.0)
        counts["shrunk"] = int(((fits < tops["radius"]) & (fits >= p["radius_min_m"])).sum())
        tops["radius"] = np.minimum(tops["radius"], fits)
        stay = tops["radius"] >= p["radius_min_m"]
        counts["dropped_at_building"] = int((~stay).sum())
        tops = tops.take(stay)

    # 8. in sight: no ball hides, from the camera, ground that must stay visible
    seen, named = None, {}
    for name, kept in (keep_visible.items() if isinstance(keep_visible, dict) else
                       [] if keep_visible is None else [(None, keep_visible)]):
        cells_kept = np.asarray(kept, dtype=bool) if isinstance(kept, np.ndarray) \
            else rasterize(_geometries(kept), shape, origin, res)
        if cells_kept.shape != shape:
            raise ValueError(f"the keep_visible grid is {cells_kept.shape}, the height grid {shape}")
        seen = cells_kept if seen is None else seen | cells_kept
        if name is not None:
            named[name] = cells_kept
    if seen is not None and seen.any():
        if view is None:
            raise ValueError("keep_visible needs the camera: view=(bearing_deg, elevation_deg)")
        counts.update(shrunk_for_view=0, dropped_for_view=0, dropped_as_stub=0)
        if named:
            counts["kept_in_sight"] = {name: {"cells": int(ground.sum()), "shrunk": 0, "dropped": 0,
                                              "shrunk_in_region": 0, "dropped_in_region": 0}
                                       for name, ground in named.items()}
        if len(tops):
            # Fitted on the balls as they will be listed, position and radius rounded to a centimeter. A
            # grid's corner is no multiple of one (Media's lies at -1256.1362, 1276.9599), so a trunk is
            # listed up to 5 mm from its cell's center: fitted there, the listed ball could be a centimeter
            # too large (review R-facades-trees-06). A ball that hides nothing keeps its own radius
            as_listed = [np.array([round(float(v), 2) for v in tops[key]]) for key in ("e", "n", "radius")]
            fits = _view_fit(seen, origin, res, *as_listed, view)
            hides = fits < as_listed[2]
            fitting = fits >= p["radius_min_m"]
            stub = hides & fitting & (fits < p["view_min_share"] * as_listed[2])  # a ball left a stub of itself
            stay = fitting & ~stub
            counts.update(shrunk_for_view=int((hides & stay).sum()), dropped_for_view=int((~stay).sum()),
                          dropped_as_stub=int(stub.sum()))
            if named:
                import shapely

                listed = np.ones(len(tops), dtype=bool) if region is None \
                    else shapely.contains_xy(region, tops["e"], tops["n"])
            for name, ground in named.items():  # which ground a ball hid: that name's alone would have shrunk it
                alone = _view_fit(ground, origin, res, *as_listed, view) < as_listed[2]
                counts["kept_in_sight"][name].update(
                    shrunk=int((alone & stay).sum()), dropped=int((alone & ~stay).sum()),
                    shrunk_in_region=int((alone & stay & listed).sum()),
                    dropped_in_region=int((alone & ~stay & listed).sum()))
            tops["radius"] = np.where(hides, fits, tops["radius"])
            tops = tops.take(stay)

    # 9. region, order
    if region is not None and len(tops):
        import shapely

        inside = shapely.contains_xy(region, tops["e"], tops["n"])
        counts["outside_region"] = int((~inside).sum())
        tops = tops.take(inside)
    tops = tops.take(np.lexsort((tops["radius"], tops["cols"], tops["rows"])))
    trees = [[round(float(e), 2), round(float(n), 2), round(float(r), 2)]
             for e, n, r in zip(tops["e"], tops["n"], tops["radius"])]
    counts["trees"] = len(trees)
    if not detail:
        return trees
    rejected.update(e=origin[0] + (rejected["cols"] + 0.5) * res, n=origin[1] - (rejected["rows"] + 0.5) * res)
    out = {k: tops[k] for k in ("e", "n", "height", "why", "rows", "cols", "n_small", "n_large", "layered",
                                "canopy_share")}
    out.update(r=tops["radius"], counts=counts, rejected=rejected, canopy=canopy, blocked=blocked, road=road, nogo=nogo,
               surface=surface)
    return trees, out


def _depth(mask: np.ndarray, limit: int = 16) -> np.ndarray:
    """How many erosions by one cell (alternating the cross and the square,
    which approximates a disc) a cell of the mask survives, at most
    `limit`; 0 outside the mask."""
    out = np.zeros(mask.shape, dtype=np.uint8)
    m = mask.copy()
    step = 0
    while m.any() and step < limit:
        out[m] += 1
        m = _erode(m, 1.0 if step % 2 == 0 else 1.5)
        step += 1
    return out


# ---------------------------------------------------------------- an area's trees

# OpenStreetMap highway values that are a roadway (ROADS in
# scripts/04h_fetch_streets.py, without "pedestrian": trees stand in a
# pedestrian street). Driveways, parking aisles and footpaths are not here:
# the file has over a thousand of them and trees do overhang them
ROAD_CLASSES = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
                "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
                "busway", "bus_guideway", "road")


# railway values of rail that runs in or beside a street (Media's Route 101 trolley on State Street)
STREET_RAIL = ("tram", "light_rail")


def _local_geometries(path, frame, shift_m=None, keep=None) -> list:
    """The geometries of a GeoJSON file in local meters; [] when the file
    is absent. shift_m: the (east, north) offset that takes a true-WGS84
    layer into the working frame (config "wgs84_to_nad83_m",
    pixelmedia.datum). keep: a test on a feature's properties."""
    import shapely
    from shapely.geometry import shape

    from . import datum

    if not path.exists():
        return []
    out = []
    for feature in json.loads(path.read_text()).get("features", ()):
        if not feature.get("geometry") or (keep is not None and not keep(feature.get("properties") or {})):
            continue
        geom = shape(feature["geometry"])
        if geom.is_empty:
            continue
        if shift_m:
            geom = datum.shift_geometry(geom, shift_m)
        out.append(shapely.transform(geom, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1]))))
    return out


def area_forbidden(cfg: dict, params: dict | None = None) -> list:
    """Ground no ball may center on, from the area's files in data/raw, as
    shapely polygons in local meters:
    - road centerlines of ROAD_CLASSES (<area>_streets.geojson) and tram
      tracks (STREET_RAIL in <area>_rail.geojson) widened by
      road_half_width_m to each side. The land cover's road class is the
      road surface proper (place() uses it); the centerlines add the lanes
      it does not see under a closed canopy;
    - railway tracks (the rest of <area>_rail.geojson) widened by
      rail_half_width_m;
    - water polygons (<area>_water.geojson).
    Streets and rail are OpenStreetMap's, in true WGS84: they are moved by
    the config's "wgs84_to_nad83_m" into the working frame. A file that
    does not exist adds nothing."""
    from . import sources
    from .projection import local_frame

    p = parameters(cfg) if params is None else params
    frame = local_frame(cfg)
    shift = cfg.get("wgs84_to_nad83_m")
    raw = sources.RAW
    roads = _local_geometries(raw / f"{cfg['name']}_streets.geojson", frame, shift,
                              keep=lambda props: props.get("highway") in ROAD_CLASSES)
    # a tram runs in the street and is kept free like a road; a railway has its own, wider bed
    roads += _local_geometries(raw / f"{cfg['name']}_rail.geojson", frame, shift,
                               keep=lambda props: props.get("railway") in STREET_RAIL)
    rails = _local_geometries(raw / f"{cfg['name']}_rail.geojson", frame, shift,
                              keep=lambda props: props.get("railway") not in STREET_RAIL)
    out = [g.buffer(p["road_half_width_m"]) for g in roads if p["road_half_width_m"] > 0]
    out += [g.buffer(p["rail_half_width_m"]) for g in rails if p["rail_half_width_m"] > 0]
    out += [g for g in _local_geometries(raw / f"{cfg['name']}_water.geojson", frame)
            if g.geom_type in ("Polygon", "MultiPolygon")]
    return out


# The two options that keep ground in sight (area_visible), and what each keeps, for a message
IN_SIGHT = {"rail_visible_m": "the railway's track bed", "tram_visible_m": "a tram track's own ground"}


def _strip_half_width(name: str, value) -> float:
    """The half width an in-sight option gives, checked: a number of meters
    of one LiDAR cell (lidar.RES_M) or more. ValueError naming the option
    for anything else."""
    import numbers

    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not lidar.RES_M <= value < float("inf"):
        raise ValueError(f'"{name}" must be a number of meters, {lidar.RES_M:g} (one LiDAR cell) or more, '
                         f"or null for no such rule; not {value!r}")
    return float(value)


def kept_in_sight(cfg: dict, params: dict | None = None) -> dict:
    """{option: [shapely polygons in local meters]}: the ground no ball
    may hide from the area's camera, for each of the two options that is
    set (IN_SIGHT), in that order; {} when neither is (the default: no
    such rule, no file asked for, and pixelmedia.railpaint not imported).

    "rail_visible_m"  every railway track of <area>_rail.geojson (not a
                      tram's: STREET_RAIL) widened by it to each side:
                      the track bed
    "tram_visible_m"  every tram track (STREET_RAIL) where it runs on
                      ground of its own, widened by it to each side. Where
                      that is, is the rail paint's to say, which paints a
                      bed there and the two rails alone in a street
                      (railpaint.own_ground: not in a roadway, not under a
                      road's bridge, read from the rail file, the streets
                      file and the Overpass replies beside them, as
                      railpaint.area_lines reads them). In a roadway the
                      trolley runs between the street trees, and they stay.
                      (Ways of the two kinds of STREET_RAIL that meet end
                      to end are one route for the strip; what that means
                      where a tram way meets a light_rail way at a corner
                      is said at railpaint.own_ground. No area has one.)

    The lines are moved into the working frame like area_forbidden's.

    Set, an option is never silently off (review R-facades-trees-07). Its
    value must be a number of meters of one LiDAR cell (lidar.RES_M) or
    more: ValueError for a boolean (true read as 1.0 m), a text, zero, a
    negative and a thinner strip, which the cell centers of place() turn
    into a broken line that guards part of the track only (at 0.1 m half
    of a diagonal track's points lie in no kept cell, at 0.25 m a tenth).
    And there must be such a track to keep in sight: FileNotFoundError
    when the area has no rail file; ValueError when the file holds no
    railway track ("rail_visible_m"), no tram track, or no tram track
    that leaves the roadway ("tram_visible_m"), and when one of the files
    the tram's option reads through the rail paint cannot be read
    (railpaint.area_lines says which). Each of these messages names the
    option. One stop does not: a rail file that is no JSON, with
    "rail_visible_m" set, alone or beside the tram's. The railway's lines
    are read first, by this module, and the JSON reader's own error stops
    the build (json.JSONDecodeError, which names neither the option nor
    the file), as it did before there was a second option."""
    from . import sources
    from .projection import local_frame

    p = parameters(cfg) if params is None else params
    halves = {name: _strip_half_width(name, p[name]) for name in IN_SIGHT if p.get(name) is not None}
    if not halves:
        return {}
    path = sources.RAW / f"{cfg['name']}_rail.geojson"
    if not path.exists():
        raise FileNotFoundError(f'"{next(iter(halves))}" is set, but the area has no rail file to keep in sight: {path} '
                                "(fetch it, or take the option out)")
    out = {}
    if "rail_visible_m" in halves:
        rails = _local_geometries(path, local_frame(cfg), cfg.get("wgs84_to_nad83_m"),
                                  keep=lambda props: props.get("railway") not in STREET_RAIL)
        if not rails:
            raise ValueError(f'"rail_visible_m" is set, but {path.name} holds no railway track to keep in sight '
                             f"(tracks of {', '.join(STREET_RAIL)} run in a street and are not kept by it: "
                             '"tram_visible_m" keeps those, where they leave the street)')
        out["rail_visible_m"] = [g.buffer(halves["rail_visible_m"]) for g in rails]
    if "tram_visible_m" in halves:
        from . import railpaint  # here only: without the option the trees need nothing of the rail paint

        try:
            lines = railpaint.area_lines(cfg)
        except ValueError as error:
            raise ValueError(f'"tram_visible_m": {error}') from error
        trams = [t for t in lines["tracks"] if t["railway"] in STREET_RAIL]
        if not trams:
            raise ValueError(f'"tram_visible_m" is set, but {path.name} holds no tram track to keep in sight '
                             f"(railway: {', '.join(STREET_RAIL)}, out of a tunnel)")
        ground = railpaint.own_ground(lines["tracks"], lines["roads"], half_m=halves["tram_visible_m"],
                                      kinds=STREET_RAIL)
        strips = [g for g in getattr(ground, "geoms", [ground]) if g.geom_type == "Polygon" and not g.is_empty]
        if not strips:
            raise ValueError(f'"tram_visible_m" is set, but no tram track of {path.name} runs on ground of its own: '
                             f"all {sum(t['line'].length for t in trams):,.0f} m of it lie in a roadway or under a "
                             "road's bridge, where the street trees stay (take the option out)")
        out["tram_visible_m"] = strips
    return out


def area_visible(cfg: dict, params: dict | None = None) -> list:
    """Ground no ball may hide from the area's camera, as shapely polygons
    in local meters: what kept_in_sight() holds for the options that are
    set, in one list. With "rail_visible_m" every railway track of
    <area>_rail.geojson widened by it to each side (the track bed); with
    "tram_visible_m" every tram track (STREET_RAIL) where it runs on
    ground of its own, widened by that. A tram track in a roadway is in
    neither: a trolley in a street runs between the street trees. [] when
    both are None (the default: no such rule). The errors of an option
    that is set and cannot act are kept_in_sight()'s."""
    return [g for strips in kept_in_sight(cfg, params).values() for g in strips]


def area_trees(cfg: dict, buildings=None, roof: np.ndarray | None = None, *, forbidden=(), params: dict | None = None,
               region="render", detail: bool = False):
    """(trees, qa) for a whole area, from the files on disk: the LiDAR
    grids (lidar.load_layers), the land cover (landcover.class_grid_local,
    if the area has one) and area_forbidden().

    buildings  what stands in the scene, after footprints were moved,
               dropped and added: shapely geometries (one plan per
               building is enough) or scene building dicts in local
               meters. None reads the footprint file
               (footprints.buildings_path)
    roof       a roof mask to use instead of roof_mask(): a bool array on
               the LiDAR lattice of lidar.load_layers, True on roofs and
               on nothing else (see place)
    forbidden  more shapely geometries (local meters) no ball may center on
    params     parameters(cfg) when None
    region     "render": the render ground polygon
               (projection.render_ground_polygon); a shapely polygon in
               local meters; or None for the whole LiDAR grid
    detail     also return place()'s detail dict as a third value

    trees is [[east, north, radius_m], ...] as the scene wants it. qa holds
    the counts of place() and summary(trees), ready for the scene QA.

    With "rail_visible_m" among the parameters (config "trees_lidar") no
    ball hides the railway's track bed, with "tram_visible_m" none hides
    a tram's track where it runs on ground of its own (kept_in_sight),
    from the config's "camera" ("view_bearing_deg", "elevation_deg"):
    place()'s keep_visible and view. The trees then belong to that camera:
    another bearing needs them placed again. Set, an option cannot be
    silently off: an error when its value is no width of a cell or more,
    when the area has no such track on file (kept_in_sight) and when no
    cell of the grid lies on its ground (before the search, not after
    it); the QA then always holds "shrunk_for_view" and
    "dropped_for_view", and with "tram_visible_m" also "kept_in_sight":
    what each option's ground did (place)."""
    import shapely

    from .preview import load_footprints
    from .projection import local_frame, render_ground_polygon

    p = parameters(cfg) if params is None else params
    frame = local_frame(cfg)
    in_sight, view = kept_in_sight(cfg, p), None  # first: a bad option stops before the grids are read
    if in_sight:
        camera = cfg.get("camera") or {}
        if "view_bearing_deg" not in camera or "elevation_deg" not in camera:
            raise ValueError(f'"{next(iter(in_sight))}" needs the config\'s "camera" (view_bearing_deg, elevation_deg): '
                             "what a ball hides depends on where it is seen from")
        view = (camera["view_bearing_deg"], camera["elevation_deg"])
    try:
        layers = lidar.load_layers(cfg, ("dsm", "ground", "low"))
    except ValueError:  # a cache made before the lowest returns were kept
        layers = {**lidar.load_layers(cfg, ("dsm", "ground")), "low": None}
    dsm, origin, res = layers["dsm"], layers["origin"], layers["res"]
    bounds = (origin[0], origin[1] - dsm.shape[0] * res, origin[0] + dsm.shape[1] * res, origin[1])
    # each option's ground on the grid, as place() would lay it (by cell centers). place() takes kept ground
    # that covers no cell for "no such rule": here the config asked for one
    seen = {name: rasterize(_geometries(strips), dsm.shape, origin, res) for name, strips in in_sight.items()}
    for name, cells_kept in seen.items():
        if not cells_kept.any():
            raise ValueError(f'"{name}" is set, but no cell of the LiDAR grid lies on {IN_SIGHT[name]}: '
                             "the rule would do nothing (is the track inside the area?)")
    classes = landcover.class_grid_local(cfg, res, bounds) if landcover.path(cfg).exists() else None
    if buildings is None:
        buildings = [geom for _, geom in load_footprints(cfg)]
    if roof is not None and np.shape(roof) != dsm.shape:
        raise ValueError(f"the roof mask is {np.shape(roof)}, the LiDAR grid {dsm.shape}")
    if isinstance(region, str):
        if region != "render":
            raise ValueError(f"region must be 'render', a polygon or None, not {region!r}")
        region = shapely.transform(render_ground_polygon(cfg),
                                   lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))
    # The railway's ground alone goes as it always went, one grid without a name, and the QA is the one it
    # was; with the tram's option each option's ground goes under its name, and the QA says what each did
    keep_visible = seen if "tram_visible_m" in seen else seen.get("rail_visible_m")
    trees, info = place(dsm, layers["ground"], origin, res, low=layers["low"], classes=classes,
                        buildings=buildings, roof=roof, forbidden=list(forbidden) + area_forbidden(cfg, p),
                        region=region, params=p, detail=True, keep_visible=keep_visible, view=view)
    qa = dict(info["counts"])
    if "kept_in_sight" in qa:
        qa["kept_in_sight"] = {name: {"half_width_m": float(p[name]), **did} for name, did in qa["kept_in_sight"].items()}
    qa.update(summary(trees))
    return (trees, qa, info) if detail else (trees, qa)


def summary(trees) -> dict:
    """Count and radius distribution of a tree list, for the scene QA:
    {"trees", "radius_m": {min, median, mean, p90, max}, "radius_hist":
    {"1.5-2": n, ...}, "crown_area_m2": the sum of the balls' discs}."""
    r = np.array([t[2] for t in trees], dtype=float)
    if not len(r):
        return {"trees": 0}
    edges = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 6.5]
    hist = {f"{a:g}-{b:g}": int(((r >= a) & (r < b)).sum()) for a, b in zip(edges[:-1], edges[1:])}
    hist[f">={edges[-1]:g}"] = int((r >= edges[-1]).sum())
    if (r < edges[0]).any():
        hist = {f"<{edges[0]:g}": int((r < edges[0]).sum()), **hist}
    stats = {"min": r.min(), "median": np.median(r), "mean": r.mean(), "p90": np.percentile(r, 90), "max": r.max()}
    return {"trees": int(len(r)), "radius_m": {k: round(float(v), 2) for k, v in stats.items()}, "radius_hist": hist,
            "crown_area_m2": round(float((np.pi * r * r).sum()), 0)}
