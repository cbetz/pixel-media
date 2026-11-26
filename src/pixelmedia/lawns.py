"""Dormant lawns in the leaf-off aerial, shifted toward green.

The City's 2024 aerial was flown in March: lawns under bare trees are
brown-tan, and the drawing model draws them as dirt (Independence Square,
Washington Square). Inside park polygons only (City PPR_Properties; the
National Park Service's Independence NHP boundary, which the City layer
lacks), pixels classified as dormant grass get their hue moved toward lawn
green. Brightness is kept, so mowing stripes, shade and tree shadows stay.
Paint only, opt-in per config ("lawn_correct": true), applied to the ground
texture before rendering; roofs are excluded (building footprints).

Classification, from measured cluster colors in the 2024 aerial
(atlas_indhall_fac ground): dormant grass H 43-54, S 0.25-0.40, V 0.33-0.65
(Washington Square, Independence Square, the Mall); paths and paving S
0.06-0.20, V 0.65-0.93; shadow V < 0.25; ball-field clay is redder (H ~20-30).
DORMANT_BAND sits between them, with soft edges (EDGE) so lawn meets path
without a seam. Bare dirt in a park is the main risk: brown dirt with grass-
like hue and saturation would turn green too.

A second mode, "lawn_correct": "landcover" (Media Borough), is the last
section of this module (lawn_photo and what it calls): lawns everywhere, on
the land cover's Low Vegetation class instead of park polygons, with colors
measured on the photo handed in and one green for grass in sun and shade.
Nothing above that section changes for it. Given more to go on, that mode
asks it (its sections "near-infrared", "bare crowns" and "evergreens"): the
photo's near-infrared band where the land cover calls pavement a lawn, the
LiDAR where a lawn lies under bare crowns or an evergreen's dark picture
lies on the ground, the true-ortho step's mask where the ground is made up.
Without them it paints as it did.
"""

from __future__ import annotations

import numpy as np

from .invented_water import _hsv

DORMANT_BAND = {"h": (35.0, 65.0), "s": (0.22, 0.60), "v": (0.30, 0.72)}
EDGE = {"h": 6.0, "s": 0.04, "v": 0.06}  # soft ramp width just inside each band edge
TARGET_HUE = 88.0  # lawn green
MIN_SAT = 0.30
STRENGTH = 0.9


def _ramp(x, lo, hi, w):
    """1 well inside [lo, hi], falling linearly to 0 over w at each edge."""
    return np.clip(np.minimum(x - lo, hi - x) / w, 0.0, 1.0)


def dormant_weight(rgb) -> np.ndarray:
    h, s, v = _hsv(rgb)
    b = DORMANT_BAND
    return (_ramp(h, *b["h"], EDGE["h"]) * _ramp(s, *b["s"], EDGE["s"]) * _ramp(v, *b["v"], EDGE["v"]))


def _hsv_to_rgb(h, s, v):
    h = (h % 360.0) / 60.0
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def correct(rgb: np.ndarray, region: np.ndarray) -> np.ndarray:
    """rgb (H, W, 3) uint8; region (H, W) bool (park polygons minus building
    footprints) or float 0-1 (the same, faded out in woods). Returns a
    corrected copy; pixels outside the region or not dormant grass are
    unchanged."""
    out = rgb.copy()
    w = dormant_weight(rgb) * region
    sel = w > 0
    if not sel.any():
        return out
    h, s, v = _hsv(rgb[sel])
    k = w[sel] * STRENGTH
    h2 = h + (TARGET_HUE - h) * k
    s2 = s + (np.maximum(s, MIN_SAT) - s) * k
    out[sel] = np.clip(np.round(_hsv_to_rgb(h2, s2, v) * 255), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- woods
# The forest floor in leaf-off woods (leaf litter) falls in DORMANT_BAND too:
# in atlas_wissahickon_fac the correction turned 42% of park pixels green
# (13.4 of 31.6 million). Woods are told apart from lawns under trees with
# the LiDAR grid (data/processed/<area>_lidar_grid.npz): even leaf-off,
# branches return points well above the ground, so woods are where nearly
# every cell around a point is canopy. Measured over whole park polygons
# (cells over CANOPY_H_M, buildings excluded, share within WOODS_RADIUS_M):
#   Wissahickon Valley Park: share > 0.7 for 80% of its cells
#   Washington Square 2.3%, Independence NHP 4.4%, Clark Park 11%,
#   Malcolm X Park 1.1%, West Fairmount Park lawns 0% (all lawns with big
#   trees); Cobbs Creek Park 36% (wooded creek valley plus lawns)
# Per cell alone, canopy doesn't separate them (Washington Square 59% of
# cells over 2.5 m, Wissahickon 78%): the 30 m neighborhood does. The ramp
# WOODS_COVER fades the correction out between 0.65 and 0.75 so there's no
# hard line where woods meet lawn.
CANOPY_H_M = 2.5  # above shrubs and parked cars; leaf-off branches clear it
WOODS_RADIUS_M = 30.0
WOODS_COVER = (0.65, 0.75)
WOODS_FEATHER_M = 8.0  # edge feather half-width (m): woods fade in over ~16 m
WOODS_BLOCK_M = 2.0  # computed on 2 m blocks: the South Philly grid is 14k x 21k cells


def _box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window (edges padded by repetition)."""
    k = 2 * r + 1
    p = np.pad(a.astype(np.float64), ((r + 1, r), (r + 1, r)), mode="edge")
    c = p.cumsum(0).cumsum(1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def woods_grid(h: np.ndarray, res: float, feather_m: float = 0.0):
    """(weight, block_m): how much each WOODS_BLOCK_M block is woods, 0-1.
    h: height above ground per cell (dsm - ground, m), NaN where there is
    no ground return or a building; such cells count as neither canopy nor
    open ground. Block (0, 0) starts at the grid's north-west corner."""
    k = max(1, int(round(WOODS_BLOCK_M / res)))
    rows, cols = h.shape[0] // k * k, h.shape[1] // k * k
    if rows == 0 or cols == 0:
        return np.zeros((0, 0), np.float32), k * res
    hb = h[:rows, :cols].reshape(rows // k, k, cols // k, k)
    valid = np.isfinite(hb)
    with np.errstate(invalid="ignore"):
        canopy = (np.where(valid, hb, 0.0) > CANOPY_H_M).sum(axis=(1, 3)).astype(np.float64)
    n_valid = valid.sum(axis=(1, 3)).astype(np.float64)
    r = int(round(WOODS_RADIUS_M / (k * res)))
    num, den = _box_mean(canopy, r), _box_mean(n_valid, r)
    cover = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)
    lo, hi = WOODS_COVER
    w = np.clip((cover - lo) / (hi - lo), 0.0, 1.0)
    # Forest mode only (feather_m=WOODS_FEATHER_M): the ramp alone turns
    # woods on within ~6 m, which drew a hard forest-green edge with a brown
    # fringe (north|west_north, Nov. 3). Two box passes (a triangle filter)
    # spread it over ~feather_m * 2. Off by default, so lawn_skip_woods scenes
    # stay as drawn in v9
    rf = int(round(feather_m / 2 / (k * res)))
    for _ in range(2 if rf > 0 else 0):
        w = _box_mean(w, rf)
    return w.astype(np.float32), k * res


def sample_grid(grid: np.ndarray, origin, cell_m: float, e, n) -> np.ndarray:
    """Nearest-cell values of `grid` (row 0 at the north edge; origin = (west
    edge, north edge) in local m) at local points; 0 outside the grid."""
    e, n = np.asarray(e, float), np.asarray(n, float)
    c = np.floor((e - origin[0]) / cell_m).astype(np.int64)
    r = np.floor((origin[1] - n) / cell_m).astype(np.int64)
    inside = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
    out = np.zeros(e.shape, np.float32)
    out[inside] = grid[r[inside], c[inside]]
    return out


# ---------------------------------------------------------------- forest
# "lawn_woods_mode": "forest" (with lawn_skip_woods): woods are shifted
# toward forest green instead of left as the leaf-off aerial, which the model
# drew dark brown to black (the north|west_north join, Nov. 2). The target
# is the renderer's own tree-canopy color (render/render.js tints canopies
# HSL h 0.27-0.33, s 0.35-0.50, l 0.30-0.38; the midpoint in HSV is about
# h 108, s 0.59, v 0.48), so woods read as trees, 20 degrees bluer and
# darker than mowed lawn (TARGET_HUE 88). Brightness is remapped linearly
# into FOREST["v"], keeping its order (texture) but with a floor, so tree
# shadows can't become black patches. Paving (paths, park roads) is left
# alone; mapped water is excluded by the caller (05_build_scene.py).
FOREST = {"h": 108.0, "s": 0.55, "v": (0.26, 0.56)}
FOREST_HUE_BAND = (95.0, 121.0)
FOREST_V_IN = 0.80  # aerial value mapped to the top of FOREST["v"]
PAVING = {"s_max": 0.12, "v_min": 0.22}  # neutral, not shadow-dark: paths and roads


def paving(rgb) -> np.ndarray:
    _, s, v = _hsv(rgb)
    return (s < PAVING["s_max"]) & (v >= PAVING["v_min"])


def forest(rgb: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """rgb (H, W, 3) uint8; weight (H, W) 0-1 (park x woods x not water).
    Returns a copy with woods pixels moved toward forest green by `weight`."""
    out = rgb.copy()
    w = weight * ~paving(rgb)
    sel = w > 0
    if not sel.any():
        return out
    h, s, v = _hsv(rgb[sel])
    k = w[sel]
    lo, hi = FOREST["v"]
    v_target = lo + (hi - lo) * np.clip(v / FOREST_V_IN, 0.0, 1.0)
    h2 = h + (FOREST["h"] - h) * k
    s2 = s + (FOREST["s"] - s) * k
    v2 = v + (v_target - v) * k
    out[sel] = np.clip(np.round(_hsv_to_rgb(h2, s2, v2) * 255), 0, 255).astype(np.uint8)
    return out


# ------------------------------------------------------------ woods trees
# Experiment (Nov. 3; "woods_trees": "lidar", opt-in): forest mode's smooth
# green ground was drawn as lakes. Instead, woods get the same stylized
# canopy balls the renderer draws for the street-tree inventory, one per
# TREE_SPACING_M block at the block's highest LiDAR cell, so the model sees
# trees and draws trees. Crowns are sized to close the canopy between them.
TREE_SPACING_M = 7.0
TREE_MIN_H_M = 5.0  # a treetop, not a shrub
TREE_RADIUS_M = (3.0, 5.0)  # render radius (05_build_scene.tree_radius_m clamps street trees to 1.5-7 m)
# Edge thinning: the share of woods blocks within TREE_EDGE_M sets the
# density, 0 at the mask edge (share 0.5) up to full where the share
# reaches 1, so a forest doesn't end in a wall of canopies (test spot, Nov. 3)
TREE_EDGE_M = 15.0


def canopy_trees(h: np.ndarray, res: float, origin, woods: np.ndarray, woods_block_m: float) -> list:
    """[(e, n, radius_m)] treetops in woods. h: height above ground (m, NaN
    = no data or building) on the grid at `origin` (west, north edge, local
    m) and `res`; woods: woods_grid weights on `woods_block_m` blocks over
    the same grid."""
    k = max(1, int(round(TREE_SPACING_M / res)))
    rows, cols = h.shape[0] // k, h.shape[1] // k
    out = []
    if rows == 0 or cols == 0:
        return out
    hb = np.where(np.isfinite(h[:rows * k, :cols * k]), h[:rows * k, :cols * k], -1.0)
    hb = hb.reshape(rows, k, cols, k).transpose(0, 2, 1, 3).reshape(rows, cols, k * k)
    arg = hb.argmax(axis=2)
    top = np.take_along_axis(hb, arg[..., None], axis=2)[..., 0]
    inside = (woods > 0.5).astype(np.float64)
    share = _box_mean(inside, max(1, int(round(TREE_EDGE_M / woods_block_m))))
    density = np.clip((share - 0.5) / 0.5, 0.0, 1.0)
    for br, bc in zip(*np.nonzero(top > TREE_MIN_H_M)):
        r = br * k + arg[br, bc] // k
        c = bc * k + arg[br, bc] % k
        e = origin[0] + (c + 0.5) * res
        n = origin[1] - (r + 0.5) * res
        wr, wc = int((r * res) / woods_block_m), int((c * res) / woods_block_m)
        if wr >= woods.shape[0] or wc >= woods.shape[1] or woods[wr, wc] <= 0.5:
            continue
        # Deterministic thinning near the edge: a hash of the block position
        if ((int(br) * 73856093) ^ (int(bc) * 19349663)) % 1000 / 1000.0 >= density[wr, wc]:
            continue
        rad = float(np.clip(0.6 * TREE_SPACING_M * (0.8 + 0.2 * min(top[br, bc], 25.0) / 25.0),
                            *TREE_RADIUS_M))
        out.append((round(float(e), 2), round(float(n), 2), round(rad, 2)))
    return out


# ------------------------------------------------------------------- golf
# Course turf (golf.courses): dormant fairways run past DORMANT_BAND, both
# saturated (Byrne: S ~0.61) and bleached (Saint Martin's: V ~0.86, S
# ~0.21, drawn like sand). GOLF_BAND covers both; brightness is kept, so
# mow lines and shade stay (no texture is added: smooth uniform green was
# drawn as lakes, Nov. 3). Fairways, greens and tees (where OSM maps them)
# get a lighter, yellower green than the rough.
GOLF_BAND = {"h": (30.0, 75.0), "s": (0.15, 0.70), "v": (0.30, 0.92)}
GOLF_FAIRWAY_HUE = 82.0
GOLF_FAIRWAY_LIFT = 1.04  # slightly lighter
GOLF_ROUGH_HUE = TARGET_HUE
GOLF_MIN_SAT = 0.32


def correct_golf(rgb: np.ndarray, weight: np.ndarray, fairway: np.ndarray) -> np.ndarray:
    """rgb (H, W, 3) uint8; weight (H, W) 0-1 (course turf: course outline
    minus bunkers, water hazards, buildings and woods); fairway (H, W) bool
    (OSM fairways, greens, tees). Returns a corrected copy."""
    out = rgb.copy()
    h, s, v = _hsv(rgb)
    b = GOLF_BAND
    w = weight * _ramp(h, *b["h"], EDGE["h"]) * _ramp(s, *b["s"], EDGE["s"]) * _ramp(v, *b["v"], EDGE["v"])
    sel = w > 0
    if not sel.any():
        return out
    k = w[sel] * STRENGTH
    target = np.where(fairway[sel], GOLF_FAIRWAY_HUE, GOLF_ROUGH_HUE)
    h2 = h[sel] + (target - h[sel]) * k
    s2 = s[sel] + (np.maximum(s[sel], GOLF_MIN_SAT) - s[sel]) * k
    lift = np.where(fairway[sel], GOLF_FAIRWAY_LIFT, 1.0)
    v2 = np.clip(v[sel] * (1 + (lift - 1) * k), 0, 1)
    out[sel] = np.clip(np.round(_hsv_to_rgb(h2, s2, v2) * 255), 0, 255).astype(np.uint8)
    return out


def merge_canopy_trees(own, own_box, neighbors, extent) -> list:
    """Own treetops plus neighbors' (other regions' LiDAR grids, same local
    frame) that lie outside own_box (the area's LiDAR box) and inside extent
    (the ground its frames show), so frames reaching past the area's own
    LiDAR still get canopies (germantown at the Wissahickon, Nov. 4)."""
    from shapely.geometry import Point
    from shapely.prepared import prep

    pe, po = prep(extent), prep(own_box)
    out = list(own)
    for trees in neighbors:
        out.extend(t for t in trees if pe.contains(Point(t[0], t[1])) and not po.contains(Point(t[0], t[1])))
    return out


# ------------------------------------------------------------- land cover
# "lawn_correct": "landcover" (Media): lawns are everywhere, not only in
# parks, so the lawn mask is the land cover's Low Vegetation class
# (pixelmedia.landcover, 1 m, leaf-on 2022) minus buildings and water, and
# the colors are measured on the photo handed in, through that same land
# cover. The photo is from January: grass is tan to olive in the sun, and
# darker and bluer in the shade, which at a 30 degree sun holds three in
# ten of the lawn pixels. Both must come out as one green.
#
# What the land cover decides: what is lawn. Dormant grass, leaf litter and
# bare soil cannot be told apart by color on this photo (5 px block means
# after the tone step: lawn hue 40 to 70, median 51; forest floor 36 to 53,
# median 41; ball-field infield 33 to 38; the worn outfield of Barrall
# Park 31 to 44). Woods are Tree Canopy and infields are Barren in the
# land cover, so they are simply not in the mask.
#
# Yard trees are Tree Canopy too: in a leafy block half the yards lie
# under the crowns of summer 2022, and painting Low Vegetation alone leaves
# green islands in brown ground. With "under_trees" the mask also takes
# Tree Canopy cells that are not woods (landcover_woods: a canopy mass at
# least `woods_width_m` wide is woods to its edge; the land cover's own
# canopy decides, no LiDAR needed).
#
# What the color decides, inside the mask: what is not vegetation. Paths,
# patios, parked cars and roof edges are grey (saturation under the
# measured floor), brick and red mulch are redder than hue 20, tarps are
# blue, sand and concrete are brighter than any lawn. The gate reads the
# mean color of the 5 x 5 px around a pixel: a single pixel's hue is noise
# where it is dark. In full shade grass and pavement are the same grey:
# there the land cover decides alone (LANDCOVER "deep_shade_trust"), and
# near pavement the street map knows and the land cover missed nothing in
# full shade is painted at all.
#
# What is painted: the target green at one brightness. The pixel's own
# brightness is split into shading (an edge-preserving average over about
# 7 m, which follows a shadow's edge without a halo) and texture; shading
# is flattened to `shade` of its contrast and texture kept at `texture`,
# so a lawn half in a building's shadow is one green, and it is still not
# a flat fill (a smooth uniform green was drawn as a lake, Nov. 3).
LANDCOVER = {
    # Lawn green where lawn_model finds sunlit road pavement at
    # `pavement_reference` (133: where phototone's defaults leave it): hue
    # 89, saturation 0.34, value 0.50. TARGET_HUE and the saturation
    # upstream's correction gave a sunlit lawn (128, 148, 98), a little
    # darker: Media's toned photo is darker than Philadelphia's was
    "green": (106.0, 127.0, 84.0),
    "pavement_reference": 133.0,
    # Hue gate in degrees: no weight outside (a, d), full weight in [b, c].
    # Yellow-brown through green. Below 20: brick, red mulch. Above 160:
    # tarps, pools, pavement in blue shade
    "hue": (20.0, 26.0, 150.0, 160.0),
    # The saturation floor is this percentile of the saturation of
    # pavement blocks (as bright as lawns are) on the photo itself: a
    # block greyer than three in four pavement blocks is pavement. The
    # gate rises from floor - sat_edge to floor + sat_edge
    "sat_percentile": 75.0,
    "sat_edge": 0.03,
    # In full shade there is no color left to judge by: tan grass under blue
    # skylight is grey (the worn outfield of Barrall Park in the shadow of
    # its evergreens: saturation 0.01 to 0.08, brightness 46 to 58 where
    # sunlit lawn is 107 and sunlit asphalt 133), and so is asphalt. "Full
    # shade" is a block darker than deep_shade[0] times the sunlit lawn
    # level, fading in from deep_shade[1].
    "deep_shade": (0.56, 0.68),
    # There the land cover decides alone: inside its lawn mask (not in the
    # mask's feathered rim) a block in full shade is painted without the
    # color of vegetation. False: only what has that color is painted, and
    # every house keeps a dark patch on the lawn north of it
    "deep_shade_trust": True,
    # ...unless the block has a color that is not a plant's: a saturation
    # of foreign_sat or more (+- sat_edge) at a hue outside the gate. Open
    # water mirrors the sky: a garden pond the land cover takes for lawn is
    # (38, 36, 48) on the toned photo, saturation 0.25, and so are tarps and
    # cars. Of Media's lawn blocks in full building shadow 2.5 % are that
    # blue or that red
    "foreign_sat": 0.15,
    # ...but not where the land cover is known to be wrong: within
    # unseen_reach_m of pavement it missed (a mapped street, drive or car
    # park aisle that runs over its vegetation; unseen_pavement), nothing
    # in full shade is painted, colored or not. The color gate is all that
    # keeps such a car park grey in the sun; in the shade its asphalt is
    # as colorless as a lawn, or tinted green under conifers
    "unseen_reach_m": 9.0,
    # Optional second guard for the trust: the block must also be vouched
    # for by the lawn mask around it, the colored share of the mask within
    # deep_vote_px rising from deep_vote[0] to deep_vote[1], for example
    # (0.35, 0.55). Off (None): it leaves the middle of every large shadow
    # on a real lawn dark and blotched
    "deep_vote": None,
    "deep_vote_px": 32,
    # Lawn brightness above this percentile of the mask's own is not grass
    # (sand, concrete): the gate falls from 0.92 to 1.08 times that level
    "ceiling_percentile": 97.0,
    # How much of the shading (sun against shade) and of the texture stays
    "shade": 0.10,
    "texture": 1.0,
    # ...and the bounds of the two factors a pixel's green is multiplied by:
    # with more shade and more texture (D-02) a tighter floor keeps a
    # branch's shadow from coming back as a dark patch (the darkest a
    # painted pixel gets is the product of the two lower bounds)
    "shade_range": (0.7, 1.3),
    "texture_range": (0.55, 1.6),
    # Shading scale: box radius of the edge-preserving average, in pixels
    # (16 px: a 7.5 m window at zoom 19, so that what the scene build's
    # 5 px median filter leaves of a lawn's own pattern counts as texture),
    # and the squared log-brightness step above which it follows the image
    # (a shadow's edge is about 1.0; what a 5 px median leaves of a lawn's
    # texture about 0.001). On a synthetic lawn half in shade: no dark rim,
    # a 3 % bright one 2 px wide, 91 % of the texture kept
    "radius_px": 16,
    "edge_eps": 0.003,
    # The gate's block: pool_px x pool_px mean color
    "pool_px": 5,
    # Mask edge feather in pixels (the land cover's cells are 4.4 px wide)
    "feather_px": 3,
    # Lawn under yard trees: Tree Canopy cells count as lawn unless they
    # are woods, a canopy mass at least woods_width_m wide; the limit is
    # softened over +-woods_soften_m
    "under_trees": True,
    "woods_width_m": 15.0,
    "woods_soften_m": 3.0,
    # Near hinted water (lawn_photo's `hints`): pixels are left alone where
    # the ground within strict_radius_px (12 px: a 5.7 m square) is on
    # average darker than this share of the sunlit lawn level. Open water
    # and its tree-shaded banks are; a sunlit lawn or a drained lake's
    # meadow is not
    "strict_dark": 0.75,
    "strict_radius_px": 12,
    # --- With the photo's near-infrared band (lawn_photo's `ndvi`, from
    # pixelmedia.ndvi, on the LiDAR lattice). The settings from here to the
    # end of the dict do nothing without the inputs they name; see
    # "near-infrared" below for where each number comes from.
    # Under ndvi_paint[0] nothing grows and nothing is painted, whatever the
    # color; the weight rises to full at ndvi_paint[1]. Read on the cell
    # itself, so a path a meter wide through a lawn keeps its picture
    "ndvi_paint": (0.10, 0.14),
    # The land cover's word alone paints full shade ("deep_shade_trust")
    # only where the band backs it: not under ndvi_trust[0], fully from
    # ndvi_trust[1], read on the 3 x 3 cells around (in full shade the band
    # holds 30 to 40 counts and a single cell is noisy)
    "ndvi_trust": (0.15, 0.19),
    # A connected patch of the lawn mask's cells that the band does not back
    # (under ndvi_trust[0]) is pavement whatever the light when its median
    # is under ndvi_patch and it is at least ndvi_patch_m2 large (a parking
    # stall): its cells between ndvi_paint[0] and ndvi_trust[0] are not
    # painted either. None switches the patch rule off
    "ndvi_patch": 0.08,
    "ndvi_patch_m2": 12.5,
    # Where the band is known it settles what the street map made doubtful:
    # the zones near pavement the land cover missed ("unseen_reach_m"), in
    # which nothing in full shade is painted, hold only where the band is
    # unknown. Elsewhere full shade is painted where the band backs the land
    # cover (ndvi_trust), way or no way. False keeps the zones as they are
    "ndvi_settles_ways": True,
    # --- With the band and the LiDAR's open ground (lawn_photo's
    # `open_ground`): lawn under bare crowns. The land cover's Tree Canopy in
    # a mass that "woods_width_m" calls woods is lawn all the same where the
    # band shows vegetation (NDVI of the 3 x 3 cells over crown_ndvi) and the
    # LiDAR shows the ground through the crowns: the share of open cells
    # among the canopy cells within crown_open_m rises over crown_open. In
    # real woods, canopy masses at least crown_woods_m wide, only a clearing
    # is lawn: an open share over crown_clearing within crown_clearing_m,
    # where the photo is not darker than a lawn (the mean brightness of
    # those canopy cells against the sunlit lawn level rises over
    # crown_clearing_light; None: the LiDAR's word alone).
    # False switches the rule off; see "bare crowns" below
    "bare_crowns": True,
    "crown_ndvi": (0.22, 0.28),
    "crown_open": (0.12, 0.22),
    "crown_open_m": 3.0,
    "crown_clearing": (0.55, 0.65),
    "crown_clearing_m": 8.0,
    "crown_clearing_light": (0.62, 0.72),
    "crown_woods_m": 33.0,
    # --- With the band and the LiDAR's heights (lawn_photo's `canopy_h`):
    # an evergreen's picture. Dark ground (the "deep_shade" levels) that the
    # lawn rules leave, with the band's signal of foliage (NDVI of the 3 x 3
    # cells over hedge_ndvi) and LiDAR canopy of hedge_canopy_m or more
    # within hedge_reach_m, is painted hedge_green (the color where sunlit
    # road pavement is at pavement_reference, like "green") with its own
    # texture, instead of staying near black under its tree ball. False
    # switches the rule off; see "evergreens" below
    "hedges": True,
    "hedge_ndvi": (0.40, 0.50),
    "hedge_canopy_m": 3.0,
    "hedge_reach_m": 2.0,
    "hedge_green": (62.0, 84.0, 52.0),
    # Painted true-ortho fill (lawn_photo's `filled`) takes the texture of
    # the painted lawn beside it; False paints it with its own, as before
    "fill_texture": True,
}
MEASURED = ("sat_floor", "lawn_level", "luma_ceiling", "pavement_level")  # what a config may fix instead
# The settings that came with lawn_photo's optional inputs, and the inputs
# each one needs to do anything. lawn_photo writes a setting into its QA
# record only when those inputs are given: an area that asks for nothing
# new writes the record it always wrote.
SETTING_INPUTS = {
    **dict.fromkeys(("ndvi_paint", "ndvi_trust", "ndvi_patch", "ndvi_patch_m2", "ndvi_settles_ways"), ("ndvi",)),
    **dict.fromkeys(("bare_crowns", "crown_ndvi", "crown_open", "crown_open_m", "crown_clearing", "crown_clearing_m",
                     "crown_clearing_light", "crown_woods_m"), ("ndvi", "open_ground")),
    **dict.fromkeys(("hedges", "hedge_ndvi", "hedge_canopy_m", "hedge_reach_m", "hedge_green"), ("ndvi", "canopy_h")),
    "fill_texture": ("filled",),
}
# ...and the two that need none, the bounds of the paint: recorded when they
# are not the bounds the step always had (LANDCOVER's)
PAINT_BOUNDS = ("shade_range", "texture_range")
# The (lo, hi) settings among them: a ramp from lo to hi or the bounds of a
# factor. Turned around a ramp inverts its gate without a word, and with
# equal ends it divides by nothing: both are refused (_check_pairs). The
# pairs the step had before ("deep_shade", "deep_vote") are left as they
# were: unchecked
PAIR_SETTINGS = ("ndvi_paint", "ndvi_trust", "crown_ndvi", "crown_open", "crown_clearing", "crown_clearing_light",
                 "hedge_ndvi", "shade_range", "texture_range")
PAIRS_OFF = ("crown_clearing_light",)  # the pairs for which None is a value: the rule switched off


def _check_pairs(settings: dict) -> None:
    """ValueError for a PAIR_SETTINGS entry of `settings` that is not two
    finite numbers with the first under the second (None passes where it
    switches the rule off, PAIRS_OFF). Settings that are absent pass."""
    for key in PAIR_SETTINGS:
        if key not in settings:
            continue
        value = settings[key]
        if value is None and key in PAIRS_OFF:
            continue
        try:
            if isinstance(value, (str, bytes)):
                raise TypeError(value)
            lo, hi = value
            rising = bool(np.isfinite(float(lo)) and np.isfinite(float(hi)) and float(lo) < float(hi))
        except (TypeError, ValueError):
            rising = False
        if not rising:
            raise ValueError(f'the lawn setting "{key}" must be two numbers, the first under the second, got {value!r}')


# Pixels a window must have around it for correct_landcover to give the
# whole image's values: the shading filter's two passes (2 x 16 px) after
# the shade vote (32 px), the guide's median, the gate's block
LANDCOVER_MARGIN_PX = 80
# Only to keep grey blocks out of the lawn-level estimate, and the floor
# when a photo has too few single-class blocks to measure one
SAT_FLOOR_DEFAULT = 0.08
# The measured floor is never under this: on a photo whose pavement is
# perfectly grey the percentile would fall to nothing, and with it the
# gate's soft step would reach down to concrete
SAT_FLOOR_MIN = 0.06
_LUMA = (0.299, 0.587, 0.114)


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Sum over a (2r+1)^2 window, zeros outside the array; float64."""
    if r <= 0:
        return a.astype(np.float64)
    k = 2 * r + 1
    p = np.pad(a.astype(np.float64), ((r + 1, r), (r + 1, r)))
    c = p.cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def _step(x, lo, hi):
    """0 at lo, 1 at hi, linear between (lo < hi)."""
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _gate_parts(mean_rgb: np.ndarray, model: dict):
    """(colored, dark, not_bright, foreign), each 0..1 float32, for (block
    mean, neutral-scale) colors: how much the color is vegetation; how far
    the block is in full shade, where color says nothing; the brightness
    ceiling; and how much the block has a color that is not a plant's."""
    settings = model["settings"]
    h, s, _ = _hsv(mean_rgb)
    y = mean_rgb @ np.asarray(_LUMA, dtype=mean_rgb.dtype)
    a, b, c, d = settings["hue"]
    edge, top, floor = settings["sat_edge"], model["luma_ceiling"], model["sat_floor"]
    plant_hue = _step(h, a, b) * _step(-h, -d, -c)
    colored = plant_hue * _step(s, floor - edge, floor + edge)
    lo, hi = settings["deep_shade"]
    dark = _step(-y, -hi * model["lawn_level"], -lo * model["lawn_level"])
    foreign = (1.0 - plant_hue) * _step(s, settings["foreign_sat"] - edge, settings["foreign_sat"] + edge)
    return (colored.astype(np.float32), dark.astype(np.float32),
            _step(-y, -1.08 * top, -0.92 * top).astype(np.float32), foreign.astype(np.float32))


def _neutral_float(rgb: np.ndarray, model: dict) -> np.ndarray:
    """The photo with the model's neutral curves applied, float32."""
    curves = np.asarray(model["neutral"], dtype=np.float32)
    out = np.empty(rgb.shape, np.float32)
    for ch in range(3):
        out[..., ch] = curves[ch][rgb[..., ch]]
    return out


def lawn_model(rgb: np.ndarray, classes: np.ndarray, valid: np.ndarray | None = None, *, step: int = 4,
               **overrides) -> dict:
    """What the lawn step needs to know about a photo, measured through the
    land cover on the image handed in (as fetched, toned, shadow-lifted):

      "neutral"         3 x 256: each channel's value on the photo's own
                        neutral scale (phototone.neutral_curves: pavement
                        and roofs grey at every brightness). The gate and
                        the brightness are read on that scale, so the blue
                        of an untoned photo's shadows does not hide a lawn
      "pavement_level"  sunlit road pavement, the photo's exposure
      "lawn_level"      brightness of sunlit lawn: the upper mode of the
                        Low Vegetation blocks' brightness
      "sat_floor"       saturation under which a block is pavement, not
                        grass: the LANDCOVER["sat_percentile"]-th
                        percentile of the saturation of pavement blocks
                        between 0.6 and 1.4 times the lawn level
      "luma_ceiling"    brightness above which the mask holds sand or
                        concrete, not grass
      "green"           the color painted, LANDCOVER["green"] scaled to
                        the photo's exposure

    Blocks are pool_px x pool_px means of pixels of one land-cover class.

    rgb (H, W, 3) uint8 with classes (H, W) land-cover codes on the same
    grid (phototone.landcover_on_grid); valid (H, W) bool where the photo
    holds a picture; the neutral scale and the pavement level are measured
    on every step-th pixel (phototone.measure), the blocks on all of them.
    `overrides` replace LANDCOVER settings ("green", "shade", ...) or fix
    measured values (MEASURED). JSON-ready."""
    from . import landcover, phototone

    unknown = sorted(set(overrides) - set(LANDCOVER) - set(MEASURED))
    if unknown:
        raise ValueError(f"unknown lawn settings: {', '.join(unknown)}")
    _check_pairs(overrides)
    settings = {**LANDCOVER, **{k: v for k, v in overrides.items() if k in LANDCOVER}}
    fixed = {k: float(v) for k, v in overrides.items() if k in MEASURED}
    measured = phototone.measure(rgb, classes, valid, step=step)
    pavement = fixed.get("pavement_level", phototone.upper_mode(measured["anchor_luma"]))
    if not np.isfinite(pavement):
        raise ValueError("the photo has no road pixels: the lawn step cannot measure its exposure")
    curves, _ = phototone.neutral_curves(measured, top=pavement)
    model = {"neutral": np.round(curves, 2).tolist(), "pavement_level": round(float(pavement), 2)}

    k = int(settings["pool_px"])
    rows, cols = rgb.shape[0] // k * k, rgb.shape[1] // k * k
    lawn_hist = np.zeros((256, 200), np.int64)  # [luma, saturation / 0.005] of lawn blocks whose hue is in the gate
    lawn_luma = np.zeros(256, np.int64)  # every lawn block
    pave_hist = np.zeros((256, 200), np.int64)
    pave = (landcover.OTHER_IMPERVIOUS, landcover.ROADS)
    a, _, _, d = settings["hue"]
    weights = np.asarray(_LUMA, np.float32)
    band = max(k, 1024 // k * k)
    for r0 in range(0, rows, band):
        r1 = min(r0 + band, rows)
        shape = ((r1 - r0) // k, k, cols // k, k)
        cl = classes[r0:r1, :cols].reshape(shape)
        first = cl[:, 0, :, 0]
        pure = (cl == first[:, None, :, None]).all(axis=(1, 3))
        if valid is not None:
            pure &= valid[r0:r1, :cols].reshape(shape).all(axis=(1, 3))
        is_lawn, is_pave = pure & (first == landcover.LOW_VEGETATION), pure & np.isin(first, pave)
        if not (is_lawn.any() or is_pave.any()):
            continue
        mean = _neutral_float(rgb[r0:r1, :cols], model).reshape(shape + (3,)).mean(axis=(1, 3))
        h, s, _ = _hsv(mean)
        y = np.clip(np.rint(mean @ weights), 0, 255).astype(np.int64)
        sb = np.clip((s / 0.005).astype(np.int64), 0, 199)
        lawn_luma += np.bincount(y[is_lawn], minlength=256)
        m = is_lawn & (h > a) & (h < d)
        lawn_hist += np.bincount(y[m] * 200 + sb[m], minlength=51200).reshape(256, 200)
        pave_hist += np.bincount(y[is_pave] * 200 + sb[is_pave], minlength=51200).reshape(256, 200)
    model["lawn_blocks"], model["pavement_blocks"] = int(lawn_luma.sum()), int(pave_hist.sum())

    level = fixed.get("lawn_level")
    if level is None:
        level = phototone.upper_mode(lawn_hist[:, int(round(SAT_FLOOR_DEFAULT / 0.005)):].sum(axis=1))
        if not np.isfinite(level):
            level = 0.75 * float(pavement)
    floor = fixed.get("sat_floor")
    model["sat_floor_from"] = "config" if floor is not None else "measured"
    if floor is None:
        lo, hi = int(max(0.6 * level, 0)), int(min(1.4 * level, 255))
        ps = pave_hist[lo:hi + 1].sum(axis=0)
        if ps.sum() < 500:
            floor = SAT_FLOOR_DEFAULT
            model["sat_floor_from"] = "default (too few pavement blocks)"
        else:
            reached = np.cumsum(ps) / ps.sum() >= settings["sat_percentile"] / 100.0
            floor = float(np.clip((int(np.argmax(reached)) + 1) * 0.005, SAT_FLOOR_MIN, 0.20))
            ls = lawn_hist[lo:hi + 1].sum(axis=0)
            if ls.sum():  # for the record: the lawn blocks that fall under the floor
                model["lawn_blocks_under_floor"] = round(float(ls[:int(round(floor / 0.005))].sum() / ls.sum()), 3)
    model["sat_floor"] = round(float(floor), 3)
    model["lawn_level"] = round(float(level), 2)
    ceiling = fixed.get("luma_ceiling")
    if ceiling is None:
        ceiling = phototone._percentile(lawn_luma, settings["ceiling_percentile"]) if lawn_luma.sum() else 255.0
        ceiling = max(ceiling, 1.15 * level)
    model["luma_ceiling"] = round(float(ceiling), 2)
    scale = float(pavement) / settings["pavement_reference"]
    model["green"] = [round(float(v) * scale, 2) for v in settings["green"]]
    model["settings"] = {key: (list(v) if isinstance(v, tuple) else v) for key, v in settings.items()}
    return model


def building_geometries(buildings) -> list:
    """Shapely polygons (local meters) for scene buildings ({"polys":
    [[exterior, hole, ...], ...]}, rings as [east, north] lists) or for
    shapely geometries passed through."""
    from shapely.geometry import Polygon

    out = []
    for b in buildings:
        if hasattr(b, "geom_type"):
            out.append(b)
            continue
        for rings in b["polys"]:
            if len(rings[0]) < 3:
                continue
            p = Polygon(rings[0], [h for h in rings[1:] if len(h) >= 3])
            out.append(p if p.is_valid else p.buffer(0))
    return out


def geometry_mask(geoms, grid, grow_m: float = 0.0) -> np.ndarray:
    """(grid.height, grid.width) bool: the pixels of a photogrid.MosaicGrid
    whose center lies inside any of the shapely geometries (local meters),
    each grown by `grow_m`. Every vertex is converted exactly
    (grid.local_to_px); only geometries that can reach the grid are drawn."""
    import shapely
    from rasterio.features import rasterize

    out = np.zeros(grid.shape, bool)
    e0, n0, e1, n1 = grid.bounds_local()
    keep = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if grow_m:
            g = g.buffer(grow_m)
        x0, y0, x1, y1 = g.bounds
        if x1 >= e0 and x0 <= e1 and y1 >= n0 and y0 <= n1:
            keep.append(g)
    if not keep:
        return out
    px = shapely.transform(np.array(keep, dtype=object), lambda c: np.column_stack(grid.local_to_px(c[:, 0], c[:, 1])))
    shapes = [(g, 1) for g in px if not g.is_empty]
    if not shapes:
        return out
    return rasterize(shapes, out_shape=grid.shape, fill=0, dtype="uint8").astype(bool)


def landcover_woods(cells: np.ndarray, width_cells: int, soften_cells: int = 0) -> np.ndarray:
    """Where a land-cover grid's tree canopy is woods, 0..1 (float32): the
    canopy cells (landcover.CANOPY: crowns over ground, roofs and pavement
    alike) that lie in a square of `width_cells` x `width_cells` cells of
    nothing but canopy (a morphological opening), then averaged over
    +-`soften_cells` so that woods meet yards without a hard line.

    A canopy mass wider than the square is woods to its very edge; a
    single crown, a row of street trees or a hedge is not. (A share of
    canopy within a radius, as lawns.woods_grid uses on LiDAR heights,
    paints a 15 m rim of forest floor green wherever woods meet a road or
    a car park: the share drops there although the woods do not.)"""
    from . import landcover

    canopy = np.isin(np.asarray(cells), landcover.CANOPY)
    r = max(int(width_cells) // 2, 0)
    k = 2 * r + 1
    solid = np.rint(_box_sum(canopy, r)) >= k * k  # the square around the cell is all canopy
    woods = (np.rint(_box_sum(solid, r)) > 0) & canopy  # every cell of such a square
    if soften_cells > 0:
        ones = _box_sum(np.ones(woods.shape, np.float32), soften_cells)
        return (_box_sum(woods, soften_cells) / ones).astype(np.float32)
    return woods.astype(np.float32)


def landcover_region(classes: np.ndarray, exclude: np.ndarray | None = None, *, woods: np.ndarray | None = None,
                     feather_px: int = LANDCOVER["feather_px"], water_px: int = 0,
                     crowns: np.ndarray | None = None) -> np.ndarray:
    """Lawn weight 0..1 per pixel from land-cover codes on the photo's
    grid: 1 inside the Low Vegetation class, falling to 0 over `feather_px`
    on both sides of its edge (the cells are 1 m, 4.4 px, and their edge is
    not the lawn's edge to the pixel; the color gate decides there), and 0
    wherever `exclude` (buildings grown by 1 m, mapped water) is set and
    within `water_px` pixels of the land cover's own Water class (a creek
    is a few cells wide, and its banks have the color of dormant grass).

    woods (H, W) float 0..1: how much each pixel is woods
    (landcover_woods, resampled onto the photo's grid). With it, Tree
    Canopy pixels are lawn too, by 1 - woods: the ground under yard trees,
    not the forest floor. Without it only Low Vegetation is lawn.

    crowns (H, W) float 0..1, with woods: how much a Tree Canopy pixel is
    lawn under bare crowns whatever the woods say (crown_gates, resampled
    onto the photo); the pixel's weight is the larger of the two."""
    from . import landcover

    lawn = (classes == landcover.LOW_VEGETATION).astype(np.float32)
    if woods is not None:
        under = (1.0 - np.clip(woods, 0.0, 1.0)).astype(np.float32)
        if crowns is not None:
            under = np.maximum(under, np.asarray(crowns, np.float32))
        lawn += (classes == landcover.TREE_CANOPY) * under
    if feather_px > 0:
        ones = _box_sum(np.ones(lawn.shape, np.float32), feather_px)
        weight = (_box_sum(lawn, feather_px) / ones).astype(np.float32)
    else:
        weight = lawn
    if exclude is not None:
        weight[exclude] = 0.0
    water = classes == landcover.WATER
    if water.any():
        weight[_box_sum(water, int(water_px)) > 0.5] = 0.0
    return weight


# The guide of the shading filter is log brightness on 8 bits between these
# levels (steps of 1.6 %), median-filtered over GUIDE_MEDIAN_PX
_LOG_LO, _LOG_HI = float(np.log(4.0)), float(np.log(255.0))
GUIDE_MEDIAN_PX = 5


def _shading(log_y: np.ndarray, support: np.ndarray, radius: int, eps: float):
    """(base, defined): the edge-preserving average of log brightness over
    the support, a guided filter on the masked pixels only, guided by a
    5 px median of the image; and where it means something (a support
    pixel lies within 2 x radius).

    The median drops the lawn's fine texture but keeps a shadow's edge where
    it is, so the average can follow steps (squared height well over `eps`)
    closely without taking the texture with it. Guided by the image itself,
    the filter either left a 6 % bright and dark rim along every shadow edge
    (eps 0.03) or flattened half the texture (eps 0.003)."""
    from PIL import Image, ImageFilter

    scale = (_LOG_HI - _LOG_LO) / 255.0
    coarse = np.clip(np.rint((log_y - _LOG_LO) / scale), 0, 255).astype(np.uint8)
    guide = np.asarray(Image.fromarray(coarse).filter(ImageFilter.MedianFilter(GUIDE_MEDIAN_PX)), np.float32) * scale + _LOG_LO
    m = support.astype(np.float32)
    count = _box_sum(m, radius)
    has = count > 0
    count = np.maximum(count, 1.0)
    mean_g, mean_y = _box_sum(guide * m, radius) / count, _box_sum(log_y * m, radius) / count
    var = np.maximum(_box_sum(guide * guide * m, radius) / count - mean_g * mean_g, 0.0)
    cov = _box_sum(guide * log_y * m, radius) / count - mean_g * mean_y
    a = cov / (var + eps)
    b = mean_y - a * mean_g
    windows = _box_sum(has, radius)
    defined = windows > 0.5
    windows = np.maximum(windows, 1.0)
    base = (_box_sum(a * has, radius) / windows) * guide + _box_sum(b * has, radius) / windows
    return base.astype(np.float32), defined


def lawn_weight(rgb: np.ndarray, region: np.ndarray, model: dict, strict: np.ndarray | None = None,
                unsure: np.ndarray | None = None, neutral: np.ndarray | None = None, *,
                nir_paint: np.ndarray | None = None, nir_trust: np.ndarray | None = None) -> np.ndarray:
    """How much of each pixel correct_landcover paints as lawn, 0..1
    float32: the lawn weight of the land cover (`region`) times what the
    photo says.

    nir_paint, nir_trust (H, W float 0..1, both optional): what the photo's
    near-infrared band says, per pixel (nir_gates, resampled onto the
    photo; 1 where the band is unknown). nir_trust scales the trust in the
    land cover in full shade; nir_paint scales the whole weight, so that
    nothing is painted where nothing grows, whatever its color.

    The photo's say, per pixel, on the mean color of the pool_px x pool_px
    around it, read on the photo's neutral scale:
    - colored: hue and saturation of vegetation (the gate described at
      LANDCOVER), not brighter than any lawn;
    - or in full shade, where ground has no color (LANDCOVER "deep_shade"):
      there the land cover is trusted alone ("deep_shade_trust"), inside
      its mask but not in the mask's feathered rim, unless the block has a
      color that is not a plant's ("foreign_sat": open water, tarps, cars)
      and, with the "deep_vote" setting, only where the lawn mask around
      the pixel vouches for it (the colored share of the region within
      deep_vote_px).
    unsure (H, W bool): where set, the land cover is known to be wrong
    nearby (unseen_pavement) and nothing in full shade is painted, colored
    or not.
    strict (H, W bool): near hinted water, dark ground is left out (see
    correct_landcover)."""
    return _lawn_gates(rgb, region, model, strict, unsure, neutral, nir_paint, nir_trust)[0]


def _lawn_gates(rgb, region, model, strict=None, unsure=None, neutral=None, nir_paint=None, nir_trust=None):
    """(weight, dark): lawn_weight's result, and how far each pixel's block
    is in full shade (0..1 float32, _gate_parts)."""
    settings = model["settings"]
    if neutral is None:
        neutral = _neutral_float(rgb, model)
    r = int(settings["pool_px"]) // 2
    ones = _box_sum(np.ones(region.shape, np.float32), r)
    mean = np.stack([(_box_sum(neutral[..., ch], r) / ones) for ch in range(3)], axis=-1).astype(np.float32)
    colored, dark, not_bright, foreign = _gate_parts(mean, model)
    gate = colored
    if settings["deep_shade_trust"] and dark.any():
        trust = dark * (1.0 - foreign) * _step(region, 0.5, 1.0).astype(np.float32)
        if nir_trust is not None:
            trust = trust * nir_trust
        if settings.get("deep_vote"):
            reach = int(settings["deep_vote_px"])
            lo, hi = settings["deep_vote"]
            seen = _box_sum(region, reach)
            vouched = np.where(seen > 0, _box_sum(colored * not_bright * region, reach) / np.maximum(seen, 1e-6), 0.0)
            trust = trust * _step(vouched, lo, hi).astype(np.float32)
        gate = np.maximum(colored, trust)
    if unsure is not None:
        gate = np.where(unsure, colored * (1.0 - dark), gate)
    gate = gate * not_bright
    if nir_paint is not None:
        gate = gate * nir_paint
    if strict is not None and strict.any():
        wide = int(settings["strict_radius_px"])
        around = _box_sum(mean @ np.asarray(_LUMA, np.float32), wide) / _box_sum(np.ones(region.shape, np.float32), wide)
        gate[strict & (around < settings["strict_dark"] * model["lawn_level"])] = 0.0
    return (region * gate).astype(np.float32), dark


# The texture a hedge keeps: its own brightness against the average around
# it, within these factors. Hedge green has a brightness of 74 where the
# lawn's is 116 (LANDCOVER "hedge_green" and "green"); the floor keeps every
# painted pixel over 59, above the 55 under which the review counted dark
# blobs
HEDGE_TEXTURE = (0.8, 1.25)
HEDGE_MEAN_PX = 8  # box radius of that average: 4 m, a small crown
# Where painted fill looks for lawn to take its texture from: this far, in
# each of eight directions, the nearer first. The true-ortho step's fill
# beside a house is 1 to 5 m wide; 11 m (and 22 m) away is past it, on the
# same lawn
FILL_DONOR_PX = (48, 96)


def _fill_texture(residual: np.ndarray, need: np.ndarray, donor: np.ndarray):
    """(residual, served): `residual` (a lawn's texture: log brightness
    against its shading) with the pixels of `need` (painted fill, which has
    none of its own) taking the residual of real lawn a fixed step away:
    for each pixel the first of 16 steps (FILL_DONOR_PX in eight directions)
    that lands on a pixel of `donor` (painted lawn that is no fill). A whole
    patch of fill takes one patch of lawn, shifted, so the texture stays a
    lawn's (copying the nearest pixel would smear its rim). Pixels no step
    serves keep their own; `served` marks the pixels that were served."""
    out = residual.copy()
    todo = need.copy()
    h, w = need.shape
    for d in FILL_DONOR_PX:
        for dy, dx in ((0, -d), (0, d), (-d, 0), (d, 0), (-d, -d), (-d, d), (d, -d), (d, d)):
            if not todo.any():
                break
            # the pixel at (r + dy, c + dx) serves (r, c): rows and columns that have such a pixel
            r0, r1, c0, c1 = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
            if r1 <= r0 or c1 <= c0:  # the photo is smaller than the step
                continue
            here = (slice(r0, r1), slice(c0, c1))
            there = (slice(r0 + dy, r1 + dy), slice(c0 + dx, c1 + dx))
            take = todo[here] & donor[there]
            out[here][take] = residual[there][take]
            todo[here][take] = False
    return out, need & ~todo


def correct_landcover(rgb: np.ndarray, region: np.ndarray, model: dict, strict: np.ndarray | None = None,
                      unsure: np.ndarray | None = None, *, nir_paint: np.ndarray | None = None,
                      nir_trust: np.ndarray | None = None, hedge: np.ndarray | None = None,
                      filled: np.ndarray | None = None) -> np.ndarray:
    """rgb (H, W, 3) uint8 with its lawn weight `region` (H, W) 0..1
    (landcover_region) and the photo's lawn_model. Returns a copy in which
    vegetation inside the region is the model's green at one brightness,
    with the photo's texture; everything else is unchanged.

    strict (H, W) bool: where set (near hinted water), dark ground is not
    painted (LANDCOVER["strict_dark"]): a pond in the shade of its trees
    looks like a lawn in the shade.
    unsure (H, W) bool: where set (the land cover missed a mapped way
    nearby), nothing in full shade is painted; sunlit ground with the
    color of vegetation still is.
    nir_paint, nir_trust (H, W) float 0..1: what the near-infrared band
    says (lawn_weight); None, the default, is the step without the band.
    hedge (H, W) float 0..1: how much a pixel is an evergreen's picture by
    the band and the LiDAR (hedge_gates, resampled onto the photo, 0 on
    ground that may not be painted). Where it is dark and the lawn rule
    does not paint it, it is painted the model's hedge green with its own
    texture.
    filled (H, W) bool: ground the true-ortho step made up. Painted as
    lawn, it takes the texture of painted lawn nearby (_fill_texture)
    unless the "fill_texture" setting is off.

    A pixel's result depends on the LANDCOVER_MARGIN_PX pixels around it
    (and painted fill on lawn up to FILL_DONOR_PX away): cut windows with
    that margin (lawn_photo does)."""
    return _correct(rgb, region, model, strict, unsure, nir_paint, nir_trust, hedge, filled)[0]


def _correct(rgb, region, model, strict, unsure, nir_paint, nir_trust, hedge, filled):
    """(picture, hedges, textured): correct_landcover's result, where more
    than half of a pixel was painted as a hedge, and where painted fill
    took a lawn's texture (bool masks, or None when no pixel did)."""
    out = rgb.copy()
    hedged = hedge is not None and bool((hedge > 0).any())
    if not (region > 0).any() and not hedged:
        return out, None, None
    settings = model["settings"]
    neutral = _neutral_float(rgb, model)
    weight, dark = _lawn_gates(rgb, region, model, strict, unsure, neutral, nir_paint, nir_trust)
    support = weight > 0.25
    if not support.any() and not hedged:
        return out, None, None
    log_y = np.log(np.maximum(neutral @ np.asarray(_LUMA, np.float32), 2.0))
    radius, eps = int(settings["radius_px"]), float(settings["edge_eps"])
    hedges = textured = None
    if support.any():
        base, defined = _shading(log_y, support, radius, eps)
        weight[~defined] = 0.0  # a faint weight with nothing painted around it: no shading to paint it with
        shade = np.clip(np.exp(settings["shade"] * (base - np.log(model["lawn_level"]))), *_pair(settings, "shade_range"))
        residual = log_y - base
        if filled is not None and settings.get("fill_texture", LANDCOVER["fill_texture"]):
            made_up = np.asarray(filled, bool)
            need = made_up & (weight > 0)
            if need.any():
                residual, textured = _fill_texture(residual, need, support & defined & ~made_up & (weight > 0.5))
        texture = np.clip(np.exp(settings["texture"] * residual), *_pair(settings, "texture_range"))
        green = np.asarray(model["green"], np.float32)
        paint = (shade * texture)[..., None] * green
    else:
        weight[:] = 0.0  # nothing reaches the weight that carries a shading: nothing is painted as lawn
        paint = np.zeros(rgb.shape, np.float32)
    w = weight[..., None]
    mixed = rgb.astype(np.float32) * (1.0 - w) + paint * w
    changed = weight > 0
    if hedged:
        # what the lawn rule leaves of an evergreen's dark picture
        hw = (np.asarray(hedge, np.float32) * dark * (1.0 - weight)).astype(np.float32)
        dense = hw > 0.25
        if dense.any():
            count = _box_sum(dense, HEDGE_MEAN_PX)  # the hedge's own brightness: a plain mean over itself
            base = (_box_sum(log_y * dense, HEDGE_MEAN_PX) / np.maximum(count, 1.0)).astype(np.float32)
            hw[count < 0.5] = 0.0
            scale = float(model["pavement_level"]) / float(settings["pavement_reference"])
            color = np.asarray(settings.get("hedge_green", LANDCOVER["hedge_green"]), np.float32) * scale
            own = np.clip(np.exp(log_y - base), *HEDGE_TEXTURE)
            mixed += (own[..., None] * color - rgb.astype(np.float32)) * hw[..., None]
            changed |= hw > 0
            hedges = hw > 0.5
    out[changed] = np.clip(np.rint(mixed[changed]), 0, 255).astype(np.uint8)
    return out, hedges, textured


# ----------------------------------------------------------- near-infrared
# The land cover says what is lawn, and it is wrong in both directions:
# Media's calls whole car parks, a gravel yard and a deck Low Vegetation,
# and in full shade, where asphalt and grass have one color, the step
# painted them on its word (29 patches of 100 m2 or more, cars and all).
# The photo's own near-infrared band settles it: chlorophyll reflects
# near-infrared and absorbs red in the sun and in the shade alike, so
# NDVI = (nir - red) / (nir + red) (pixelmedia.ndvi, on the LiDAR lattice)
# is 0.03 on Media's roads and pavement and 0.31 on its lawns, in January.
#
# Where the numbers come from (pixelmedia.ndvi on Media, cells in the
# frames 3 m off the buildings; the 294 points a reviewer judged on the
# photo, output/media_borough/audit/phaseB2/critic-surfaces/
# lawn_sample_judged.json; the tables are in output/media_borough/audit/
# phaseB2b/fix-lawns/data/ndvi_by_class_and_light.json):
#
#   ndvi_paint (0.10, 0.14)  Roads and other pavement: median 0.03, four in
#       five cells under 0.10. Low Vegetation: median 0.31, one cell in ten
#       under 0.10 (the car parks), 85 % at 0.14 or more. The judged points:
#       painted pavement reads 0.05, 0.05 and 0.14, the weakest of 112 lawns
#       0.20. Between the two lies worn turf, mulch and bare soil (0.09 to
#       0.2): partly painted.
#   ndvi_trust (0.15, 0.19)  In full shade the judged pavement point reads
#       0.14 on its 3 x 3 cells and the three weakest judged lawns 0.21,
#       0.23 and 0.25; of the Low Vegetation cells in full shade 83 % read
#       0.19 or more, of the pavement cells there half to three quarters
#       under 0.15 (what is over it is mostly ground under overhanging
#       crowns, which the land cover does not call lawn anyway).
#   ndvi_patch 0.08          "No vegetation signal" as the review counted
#       it: three in four pavement cells are under it and one lawn cell in
#       eleven. A patch is judged by the median of its cells, so a third of
#       them may read more (noise in the shade, a car's paint).
#   ndvi_patch_m2 12.5       A parking stall, 2.5 m x 5 m: what is smaller
#       is a stepping stone or noise, and is left to the cell rule.
#
# What the band is not: true-ortho corrected. A roof's picture lies beside
# its roof in it, on the ground the true-ortho step had to make up
# (lawn_photo's `filled`): there, and wherever `ndvi_ok` is False or the
# value is NaN, the band is unknown and the rules above stand aside.


def _sum3(a: np.ndarray) -> np.ndarray:
    """Sum over the 3 x 3 cells around each cell (zeros outside), float32."""
    p = np.pad(np.asarray(a, np.float32), 1)
    out = np.zeros(a.shape, np.float32)
    for i in range(3):
        for j in range(3):
            out += p[i:i + a.shape[0], j:j + a.shape[1]]
    return out


def _pair(settings: dict, key: str):
    """A (lo, hi) setting, from the model's settings or today's default."""
    lo, hi = settings.get(key, LANDCOVER[key])
    return float(lo), float(hi)


def _mask(raster, name: str) -> np.ndarray:
    """A raster that is meant as a mask, as it is: bool, or ValueError.
    Nothing is cast: NaN cast to bool is True, so a height raster with NaN
    off its roofs, taken for a mask, is a mask of everything."""
    raster = np.asarray(raster)
    if raster.dtype != np.bool_:
        raise ValueError(f"{name} is a mask and must be bool, got {raster.dtype}: say which cells are set (for "
                         "heights, np.isfinite(h) & (h > 0))")
    return raster


def _signal(ndvi, ok=None):
    """(signal, known): NDVI over the 3 x 3 cells around each cell, the mean
    of the known ones (float32, NaN where the cell itself is unknown), and
    where the band is known (bool): a finite value, and `ok` (bool) if
    given."""
    nd = np.asarray(ndvi, np.float32)
    known = np.isfinite(nd)
    if ok is not None:
        known &= _mask(ok, "ok")
    with np.errstate(invalid="ignore", divide="ignore"):
        signal = np.where(known, _sum3(np.where(known, nd, 0.0)) / np.maximum(_sum3(known), 1.0), np.nan)
    return signal.astype(np.float32), known


def _patches(mask: np.ndarray, min_cells: int):
    """(labels, count): the connected pieces (8 neighbours) of a boolean
    raster that have at least `min_cells` cells, numbered from 1 (int32, 0
    elsewhere)."""
    from rasterio.features import rasterize, shapes, sieve

    mask = np.asarray(mask, bool)
    if min_cells > mask.size:  # a raster of fewer cells than a piece holds none (and the sieve refuses such a size)
        return np.zeros(mask.shape, np.int32), 0
    if min_cells > 1 and mask.any():
        mask = sieve(mask.astype(np.uint8), size=int(min_cells), connectivity=8).astype(bool) & mask
    if not mask.any():
        return np.zeros(mask.shape, np.int32), 0
    pieces = [(geom, i + 1) for i, (geom, _) in enumerate(shapes(mask.astype(np.uint8), mask=mask, connectivity=8))]
    labels = rasterize(pieces, out_shape=mask.shape, fill=0, dtype="int32")
    labels[~mask] = 0
    return labels, len(pieces)


def _label_medians(labels: np.ndarray, values: np.ndarray, count: int) -> np.ndarray:
    """The median of `values` over each label 1..count (index 0 is NaN; the
    lower of the two middle values for an even number of cells)."""
    out = np.full(count + 1, np.nan, np.float32)
    idx = np.flatnonzero(labels)
    if not idx.size:
        return out
    lab, val = labels.ravel()[idx], values.ravel()[idx]
    order = np.lexsort((val, lab))
    lab, val = lab[order], val[order]
    starts = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]])
    sizes = np.diff(np.r_[starts, lab.size])
    out[lab[starts]] = val[starts + (sizes - 1) // 2]
    return out


def nir_gates(ndvi: np.ndarray, lawn: np.ndarray, settings: dict | None = None, *, res: float = 0.5,
              ok: np.ndarray | None = None) -> dict:
    """What the near-infrared band allows the lawn step, on the lattice the
    band comes on (pixelmedia.ndvi: the LiDAR's, `res` m cells):

      "paint"   float32 0..1: 0 where nothing grows (NDVI of the cell under
                ndvi_paint[0], or in a bare patch), 1 from ndvi_paint[1]
      "trust"   float32 0..1: how far the band backs the land cover's word
                in full shade (NDVI of the 3 x 3 cells around, ndvi_trust)
      "bare"    bool: the patches without a signal (ndvi_patch): connected
                cells of `lawn` whose 3 x 3 NDVI is under ndvi_trust[0],
                at least ndvi_patch_m2 large, with a median under ndvi_patch
      "signal"  float32: NDVI over the 3 x 3 cells around (the known ones),
                NaN where the band is unknown
      "qa"      {"cells" known, "bare_patches", "bare_m2", "no_signal_m2":
                lawn cells that may not be painted}

    ndvi: float (rows, cols), NaN where unknown; lawn: bool, the cells the
    lawn step may paint (the land cover's Low Vegetation and Tree Canopy);
    ok: bool, False where the band does not show the ground (the true-ortho
    step's fill). Where the band is unknown both weights are 1: the step's
    rules without the band. settings: a lawn_model's settings (default
    LANDCOVER). The masks must be bool (ValueError: a cast would take NaN
    for True)."""
    settings = settings or LANDCOVER
    nd = np.asarray(ndvi, np.float32)
    lawn = _mask(lawn, "lawn")
    signal, known = _signal(nd, ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        (a0, a1), (b0, b1) = _pair(settings, "ndvi_paint"), _pair(settings, "ndvi_trust")
        paint = np.where(known, _step(nd, a0, a1), 1.0).astype(np.float32)
        trust = np.where(known, _step(signal, b0, b1), 1.0).astype(np.float32)
        level = settings.get("ndvi_patch", LANDCOVER["ndvi_patch"])
        bare, pieces = np.zeros(nd.shape, bool), 0
        if level is not None:
            min_cells = max(1, int(round(float(settings.get("ndvi_patch_m2", LANDCOVER["ndvi_patch_m2"])) / (res * res))))
            labels, n = _patches(lawn & known & (signal < b0), min_cells)
            if n:
                table = _label_medians(labels, nd, n) < float(level)
                bare, pieces = table[labels], int(table.sum())
                paint[bare] = 0.0
            del labels
    qa = {"cells": int(known.sum()), "bare_patches": pieces, "bare_m2": round(float(bare.sum()) * res * res, 1),
          "no_signal_m2": round(float((lawn & known & (paint <= 0.0)).sum()) * res * res, 1)}
    return {"paint": paint, "trust": trust, "bare": bare, "signal": signal, "qa": qa}


# -------------------------------------------------------------- bare crowns
# The land cover was mapped in summer: the ground under a crown is Tree
# Canopy in it. landcover_woods keeps a canopy mass 15 m wide out as woods,
# and a single mature crown is that wide, so every yard with a big tree kept
# a brown island in its green lawn (nine of 146 points a reviewer judged
# just outside the paint; S-03). In January the crowns are bare and the
# photo shows the ground through them. Two more sources say where that
# ground is lawn:
#
#   the band   NDVI of the 3 x 3 cells over crown_ndvi (0.22 to 0.28, "about
#              0.25"). It keeps the rule off bare soil and pavement under
#              crowns, no more: leaf litter reads like a lawn (the nine lawn
#              points 0.29 to 0.51, 28 judged woods-floor points 0.16 to
#              0.41 with a median of 0.29).
#   the LiDAR  the share of open ground (lidar_cover: a ground return and
#              nothing 2 m or more above it) among the land cover's canopy
#              cells within crown_open_m (3 m: the crown the pixel lies
#              under, not the lawn beside it). Leaf-off, the laser passes a
#              bare crown: the nine lawn points have 0.17 to 1.0 open
#              (median 0.33), eight judged evergreen crowns 0.01 to 0.19
#              (median 0.08), the woods-floor points a median of 0.18.
#              crown_open (0.12, 0.22) lies between crowns that are closed
#              and crowns that are bare.
#
# Neither tells a yard from woods: together the two let through 57 % of the
# canopy of Media's real woods. What does is the land cover's own canopy
# mass: one at least crown_woods_m wide (landcover_woods at that width, to
# its very edge: no softening, so that woods stay as they are) is real woods.
# Eight of the nine lawn points lie in masses 15 to 27 m wide and the ninth
# in a clearing of a mass 41 m wide; of the woods-floor points 12 of 28 lie
# in masses of 33 m or more, the other 16 under the groves of yards, where
# the two signals cannot tell litter from lawn. 33 m is two mature crowns
# side by side. In real woods only a clearing counts: a hole in the canopy
# the size of a crown, that is an open share over crown_clearing (0.55 to
# 0.65) among the canopy cells within crown_clearing_m (8 m). The ninth
# lawn point has 0.65 there, the woods-floor points in wide masses at most
# 0.54, and 3 % of Media's real woods pass (a gap between two bare crowns,
# 3 m wide, is open in a tenth of them).
# Numbers: output/media_borough/audit/phaseB2b/fix-lawns/data/
# rule_numbers.json and crown_points_features.json.
#
# The clearing is asked of the photo as well (crown_clearing_light). The
# LiDAR is from 2024 and the photo from January 2021: where trees stood in
# the photo and none stand in the LiDAR, the open share says clearing and
# the photo shows the woods' floor in the trees' shade, which the rule
# painted a mottled lawn (a strip of 1,400 m2; R-lawns-10). The photo's
# brightness there, the mean over the canopy cells within crown_clearing_m
# of the lawn step's input on its neutral scale, as a share of the sunlit
# lawn level (lawn_model's "lawn_level"): 0.51 to 0.60 on that strip, 0.77
# at the ninth lawn point, 0.82 to 1.17 in seven clearings a reviewer judged
# to be lawn, 0.55 to 0.96 in ten he could not tell, and 1.08 in one he
# judged leaf litter in the sun, which no brightness tells from a lawn. The
# ramp (0.62, 0.72) lies between the strip and the lawn point: two single
# places, like crown_clearing's own. Half a lawn in a tree's shadow (0.4 of
# the light) averages 0.7. Numbers: output/media_borough/audit/phaseB2d/
# repair-lawns/data/clearing_explore.json.
# On that strip the LiDAR of December 2024 holds open ground (a return in
# every cell, none 2 m high, a quarter meter at the 99th percentile): the
# wood was felled. An area whose trees are drawn from that LiDAR may switch
# the gate off (None), so that its ground follows the LiDAR too; Media does.

# A cell is open ground when it has a ground return and no return this far
# above the ground (the true-ortho step's measure: over cars, hedges, fences)
OPEN_GROUND_MAX_H_M = 2.0


def lidar_cover(dsm: np.ndarray, ground: np.ndarray):
    """(open_ground, canopy_h) for lawn_photo, from the LiDAR grid's "dsm"
    (highest return of any class) and "ground" (lowest ground return)
    layers, both float [row, col] in meters with NaN where a cell has no
    such return (lidar.load_layers):

      open_ground  bool: the cell has a ground return and nothing
                   OPEN_GROUND_MAX_H_M or more above the ground
      canopy_h     float32: the highest return's height above the ground
                   (lidar.filled_ground under roofs and crowns), NaN where
                   nothing came back (water, some dark roofs)"""
    from . import lidar

    dsm, ground = np.asarray(dsm, np.float32), np.asarray(ground, np.float32)
    with np.errstate(invalid="ignore"):
        canopy_h = np.maximum(dsm - lidar.filled_ground(ground), 0.0).astype(np.float32)  # NaN stays NaN
        open_ground = np.isfinite(ground) & ~(canopy_h >= OPEN_GROUND_MAX_H_M)
    return open_ground, canopy_h


def lidar_inputs(cfg: dict) -> dict:
    """lawn_photo's LiDAR arguments for an area, from its cached height
    grid: {"open_ground", "canopy_h", "lattice_origin", "lattice_res"}
    (lidar_cover of lidar.load_layers), to pass as **lidar_inputs(cfg)."""
    from . import lidar

    layers = lidar.load_layers(cfg, ("dsm", "ground"))
    open_ground, canopy_h = lidar_cover(layers["dsm"], layers["ground"])
    return {"open_ground": open_ground, "canopy_h": canopy_h, "lattice_origin": layers["origin"],
            "lattice_res": layers["res"]}


def _box_share(mask: np.ndarray, r: int) -> np.ndarray:
    """The share of set cells in the (2r+1)^2 window around each cell
    (cells outside the raster count as not set), float32. Whole numbers in
    the running sums, so the result does not depend on where a window
    lies."""
    mask = np.asarray(mask, bool)
    if r <= 0:
        return mask.astype(np.float32)
    k = 2 * r + 1
    c = np.zeros((mask.shape[0] + k, mask.shape[1] + k), np.int32)
    c[r + 1:r + 1 + mask.shape[0], r + 1:r + 1 + mask.shape[1]] = mask
    np.cumsum(c, axis=0, out=c)
    np.cumsum(c, axis=1, out=c)
    out = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]).astype(np.float32)
    out /= float(k * k)
    return out


def _box_total(values: np.ndarray, r: int) -> np.ndarray:
    """The sum of a bool or uint8 raster over the (2r+1)^2 window around
    each cell (cells outside the raster count 0), int32. One running sum
    along each axis in turn, in whole numbers that stay far inside int32
    (255 x the raster's longer side x the window), so the result is exact
    and does not depend on where a window lies."""
    values = np.asarray(values)
    if r <= 0:
        return values.astype(np.int32)
    k = 2 * r + 1
    rows, cols = values.shape
    c = np.zeros((rows + k, cols), np.int32)
    c[r + 1:r + 1 + rows] = values
    np.cumsum(c, axis=0, out=c)
    along = c[k:] - c[:-k]
    del c  # one raster of sums at a time beside the one being made
    c = np.zeros((rows, cols + k), np.int32)
    c[:, r + 1:r + 1 + cols] = along
    del along
    np.cumsum(c, axis=1, out=c)
    return c[:, k:] - c[:, :-k]


def crown_gates(signal: np.ndarray, open_ground: np.ndarray, canopy: np.ndarray, real_woods: np.ndarray | float = 0.0,
                settings: dict | None = None, *, res: float = 0.5, light: np.ndarray | None = None) -> np.ndarray:
    """How much a Tree Canopy cell is lawn under bare crowns, 0..1 float32,
    on the lattice of the band and the LiDAR (`res` m cells): the band
    shows vegetation (signal: nir_gates' "signal", NaN where unknown, which
    gives 0) and the LiDAR shows the ground through the crowns (open_ground:
    lidar_cover; its share among the cells of `canopy`, the land cover's
    Tree Canopy, around), or, inside real woods (real_woods 0..1 on the
    same lattice: landcover_woods at "crown_woods_m"), a clearing. 0 off the
    canopy. The "crown_*" settings; see "bare crowns" above.

    light (float, same lattice, NaN where unknown): the photo's brightness
    under each cell as a share of a sunlit lawn's (lawn_photo reads it off
    the photo handed in). With it a clearing counts only where the photo is
    not darker than a lawn: the mean of `light` over the canopy cells within
    "crown_clearing_m" rises over "crown_clearing_light" (0 where none of
    them is known). None, or the setting None: the LiDAR's word alone. The
    rule outside real woods is not asked."""
    settings = settings or LANDCOVER
    signal, canopy = np.asarray(signal, np.float32), _mask(canopy, "canopy")
    open_canopy = _mask(open_ground, "open_ground") & canopy

    def reach(key):
        return max(1, int(round(float(settings.get(key, LANDCOVER[key])) / res)))

    def share(key):  # of open cells among the canopy cells within the setting's meters
        out = _box_share(open_canopy, reach(key))
        out /= np.maximum(_box_share(canopy, reach(key)), np.float32(1e-6))
        return out

    (o0, o1), (g0, g1) = _pair(settings, "crown_open"), _pair(settings, "crown_clearing")
    clearing = _step(share("crown_clearing_m"), g0, g1)
    levels = settings.get("crown_clearing_light", LANDCOVER["crown_clearing_light"])
    if light is not None and levels is not None:
        light = np.asarray(light, np.float32)
        if light.shape != canopy.shape:
            raise ValueError(f"light must be on the lattice of the canopy, got {light.shape} and {canopy.shape}")
        seen = np.isfinite(light) & canopy
        percent = np.zeros(light.shape, np.uint8)  # in whole percent of the lawn level, so that the sums are exact
        for r0 in range(0, light.shape[0], 512):  # a band of rows at a time: no second raster of floats
            rows = slice(r0, r0 + 512)
            percent[rows][seen[rows]] = np.clip(np.rint(light[rows][seen[rows]] * np.float32(100.0)), 0.0, 255.0)
        mean = _box_total(percent, reach("crown_clearing_m")).astype(np.float32)
        del percent
        count = _box_total(seen, reach("crown_clearing_m"))
        del seen
        for r0 in range(0, light.shape[0], 512):
            rows = slice(r0, r0 + 512)
            mean[rows] /= np.maximum(count[rows], 1) * np.float32(100.0)
        del count
        clearing *= _step(mean, float(levels[0]), float(levels[1]))
        del mean
    opened = _step(share("crown_open_m"), o0, o1) * (1.0 - np.clip(np.asarray(real_woods, np.float32), 0.0, 1.0))
    opened = np.maximum(opened, clearing)
    del clearing
    opened[~canopy] = 0.0
    c0, c1 = _pair(settings, "crown_ndvi")
    with np.errstate(invalid="ignore"):
        return (np.where(np.isfinite(signal), _step(signal, c0, c1), 0.0) * opened).astype(np.float32)


# --------------------------------------------------------------- evergreens
# An evergreen's crown is dark in the January photo (about 35/37/29), the
# true-ortho step leaves crowns where they lie, the shadow step leaves dense
# canopy unrelit and the lawn mask keeps woods out: the picture stays near
# black on the ground, under and beside the tree ball the scene draws for
# the crown (which floats, so the near half of the ground under it shows).
# The review counted 113 such blobs of 18 m2 or more in the frames (S-04:
# visible ground darker than 55, a median NDVI of 0.5 or more, LiDAR canopy
# of 3 m or more over half of it; 144 at 0.45).
#
#   hedge_ndvi (0.40, 0.50)  "about 0.45": foliage. Eight judged evergreen
#       crowns read 0.44 to 0.60 on their 3 x 3 cells; ground seen through
#       bare crowns 0.16 to 0.41 (28 woods-floor points), and one of nine
#       lawns under bare crowns 0.51. A lawn in full shade reads 0.45 or
#       more three times in ten, and a quarter of such lawn lies under tall
#       LiDAR canopy, which is why the lawn rules come first: the hedge rule
#       paints only what they leave.
#   hedge_canopy_m 3.0, hedge_reach_m 2.0  The review's test of a crown, and
#       how far a crown's picture lies off its LiDAR crown: of 144 blobs 134
#       have their center within 2 m of their tree ball's disc.
#   hedge_green (62, 84, 52)  Hue 101, between the lawn's 89 and the tree
#       balls' 97 to 119 (render.js), at 0.6 of the lawn's brightness: a
#       shrub's green that reads as the foot of the ball above it.


def hedge_gates(signal: np.ndarray, canopy_h: np.ndarray, settings: dict | None = None, *, res: float = 0.5) -> np.ndarray:
    """How much a cell shows an evergreen's crown, 0..1 float32, on the
    lattice of the band and the LiDAR: the signal of foliage (signal:
    nir_gates' "signal"; NaN, unknown, gives 0) and LiDAR canopy of
    "hedge_canopy_m" or more within "hedge_reach_m" (canopy_h: lidar_cover's
    heights above the ground; NaN counts as none). Whether the picture is
    dark, and whether it is a lawn after all, the photo decides
    (correct_landcover)."""
    settings = settings or LANDCOVER
    signal = np.asarray(signal, np.float32)
    with np.errstate(invalid="ignore"):
        tall = np.asarray(canopy_h, np.float32) >= float(settings.get("hedge_canopy_m", LANDCOVER["hedge_canopy_m"]))
        reach = max(0, int(round(float(settings.get("hedge_reach_m", LANDCOVER["hedge_reach_m"])) / res)))
        near = _box_share(tall, reach) > 0.0
        h0, h1 = _pair(settings, "hedge_ndvi")
        return (np.where(np.isfinite(signal), _step(signal, h0, h1), 0.0) * near).astype(np.float32)


# -------------------------------------------------------------- kept ground
# Ground that no rule may paint (lawn_photo's `keep`), made from what the
# scene build has at hand. Two things on Media:
#
# Roofs beyond the plans. The true-ortho step puts every roof's picture on
# its roof, porches and additions beyond the building's plan included, and
# the band, which is not corrected, shows there the lawn that leaned over
# them: without a keep such roofs are painted (969 m2 in a 900 m window at
# a building margin of 0.25 m). The step's own roof surface says where they
# are, but kept whole it also keeps what it takes for a roof beside the
# houses: shrubs, hedges, low crowns. Of what it took from the paint in that
# window 59 % was foliage by the band, and kept foliage is painted by no
# rule and left unlit by the shadow step: 853 m2 darker than 60. The band
# tells the two apart on the surface as it does on the ground: of 24 kept
# cells a reviewer looked at, the 12 reading up to 0.38 were all roof and
# the 12 from 0.45 were none (phaseB2c/review-lawns, R-lawns-01).
ROOF_FOLIAGE_NDVI = 0.40  # the lower end of the hedge rule's "hedge_ndvi": from here on a surface cell is foliage


def roof_keep(surface: np.ndarray, ndvi: np.ndarray, *, ndvi_ok: np.ndarray | None = None,
              foliage_ndvi: float = ROOF_FOLIAGE_NDVI) -> np.ndarray:
    """The keep raster for roofs (lawn_photo's `keep`), bool on the lattice:
    the cells of the true-ortho step's roof surface that the band does not
    show as foliage, that is whose NDVI over the 3 x 3 cells around is under
    `foliage_ndvi` or unknown. Foliage in the surface (a shrub, a hedge, a
    crown beside a house) is left to the lawn and hedge rules.

    surface  the roof surface on the lattice, as the true-ortho step uses
             it: its cleaned heights above the ground (float, a roof where
             finite and over 0: trueortho.clean_surface's result), or a bool
             raster of the roof cells
    ndvi     the band on the same lattice, float with NaN where unknown
             (pixelmedia.ndvi)
    ndvi_ok  bool, False where the band is not to be believed; there a roof
             cell stays kept

    The true-ortho step's made-up ground needs no saying here: it lies
    beside the roofs, not on them."""
    surface = np.asarray(surface)
    if surface.dtype != np.bool_:
        with np.errstate(invalid="ignore"):
            surface = np.isfinite(surface) & (surface > 0)
    if np.shape(ndvi) != surface.shape:
        raise ValueError(f"the surface and the band must be of one shape, got {surface.shape} and {np.shape(ndvi)}")
    signal, _ = _signal(ndvi, None if ndvi_ok is None else _mask(ndvi_ok, "ndvi_ok"))
    with np.errstate(invalid="ignore"):
        return surface & ~(signal >= float(foliage_ndvi))  # NaN, the unknown, is no foliage


# A dried pond. A wetland inventory still draws Media's Broomall's Lake,
# drained in 2017: its bed is dead reeds in January, with a lawn's color and
# Low Vegetation in the land cover, and was painted as one smooth lawn
# (D-07). The inventory's outline is not the bed's (pond_hints: mapped from
# 1981 photography): kept as drawn, 1,346 m2 of lawn inside it lost their
# paint and 2,916 m2 of reeds within 15 m outside it kept theirs, two
# straight edges in a frame (R-lawns-03). The band draws the bed itself:
# its 3 x 3 signal inside the outline is 0.13 to 0.32 (median 0.20, 6,190 of
# 8,828 m2 under 0.25), the lawns north and east of it read 0.30 and more.
POND_BED_NDVI = 0.25  # under it ground has the bed's weak signal
POND_LAWN_NDVI = 0.30  # from it on ground is a lawn, also inside the mapped outline
POND_BED_REACH_M = 15.0  # how far beyond its outline a bed is followed


def pond_bed(shapes, ndvi: np.ndarray, lattice_origin, lattice_res: float = 0.5, *, ndvi_ok: np.ndarray | None = None,
             bed_ndvi: float = POND_BED_NDVI, lawn_ndvi: float = POND_LAWN_NDVI,
             reach_m: float = POND_BED_REACH_M) -> np.ndarray:
    """The bed of a dried pond as a keep raster (lawn_photo's `keep`), bool
    on the lattice, from the pond's mapped outline and the band:

    - inside the outline, every cell that is not clearly a lawn: NDVI over
      the 3 x 3 cells around under `lawn_ndvi`, or unknown (there the map's
      word stands). A lawn inside the outline is left to the lawn rules;
    - outside it, within `reach_m` of the outline, the cells with the bed's
      weak signal (under `bed_ndvi`) that are joined to the bed inside,
      through such cells (8 neighbours).

    shapes          a shapely polygon in local meters, or several: the
                    outlines of ponds known to be dry (pond_hints(cfg,
                    at=...)). Each is followed on its own; one that misses
                    the lattice adds nothing
    ndvi            the band on the lattice, float with NaN where unknown
                    (pixelmedia.ndvi); lattice_origin = (west edge, north
                    edge) in local meters and lattice_res as for lawn_photo
    ndvi_ok         bool, False where the band is not to be believed (the
                    true-ortho step's made-up ground on the lattice)

    What it cannot do: where a bed runs on beyond `reach_m` the kept ground
    ends on a line parallel to the outline, and weak ground further off is
    painted on its color as everywhere else (Media's bed reaches 20 to 45 m
    west of its outline). A wider reach follows it further and takes more
    pavement and worn turf with it wherever they touch the bed; pavement is
    never painted anyway."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    nd = np.asarray(ndvi)
    if nd.ndim != 2:
        raise ValueError(f"ndvi must be [row, col] on the lattice, got shape {nd.shape}")
    if not float(bed_ndvi) <= float(lawn_ndvi):
        raise ValueError(f"bed_ndvi ({bed_ndvi}) must not be over lawn_ndvi ({lawn_ndvi}): the bed reads less than a lawn")
    ok = None
    if ndvi_ok is not None:
        ok = _mask(ndvi_ok, "ndvi_ok")
        if ok.shape != nd.shape:
            raise ValueError(f"ndvi_ok must have the band's shape, got {ok.shape} and {nd.shape}")
    out = np.zeros(nd.shape, bool)
    res, e0, n1 = float(lattice_res), float(lattice_origin[0]), float(lattice_origin[1])
    pad = int(np.ceil(max(float(reach_m), 0.0) / res)) + 2  # the reach, and the cells the 3 x 3 signal reads beyond it
    for shape in ([shapes] if hasattr(shapes, "geom_type") else list(shapes)):
        if shape is None or shape.is_empty:
            continue
        x0, y0, x1, y1 = shape.bounds
        c0, c1 = max(int(np.floor((x0 - e0) / res)) - pad, 0), min(int(np.ceil((x1 - e0) / res)) + pad, nd.shape[1])
        r0, r1 = max(int(np.floor((n1 - y1) / res)) - pad, 0), min(int(np.ceil((n1 - y0) / res)) + pad, nd.shape[0])
        if r1 <= r0 or c1 <= c0:
            continue
        here = (slice(r0, r1), slice(c0, c1))
        transform = Affine(res, 0, e0 + c0 * res, 0, -res, n1 - r0 * res)

        def cells(geom):  # the cells whose center lies in the geometry
            return rasterize([(geom, 1)], out_shape=(r1 - r0, c1 - c0), transform=transform, fill=0,
                             dtype="uint8").astype(bool)

        inside = cells(shape)
        near = cells(shape.buffer(float(reach_m))) if reach_m > 0 else inside
        signal, known = _signal(nd[here], None if ok is None else ok[here])
        with np.errstate(invalid="ignore"):
            bed = inside & ~(signal >= float(lawn_ndvi))  # weak, in between or unknown: not clearly a lawn
            beside = near & ~inside & known & (signal < float(bed_ndvi))
        labels, _ = _patches(bed | beside, 1)
        joined = np.unique(labels[bed])
        out[here] |= np.isin(labels, joined[joined > 0])
    return out


# One lattice is located on the other exactly every this many steps (pixels
# of the photo, cells of the lattice) and in between by linear
# interpolation: the two are turned against each other by 0.01 degree at
# most and a pixel's size changes by 0.03 % across Media, so over 128 steps
# the map is a straight line to 0.0001 cell
_MESH = 128


def _mesh(n: int):
    """Centers 0.5, _MESH + 0.5, ... of n steps, the last one included."""
    centers = np.arange(n) + 0.5
    return np.unique(np.concatenate([centers[::_MESH], centers[-1:]]))


def _between(mesh: np.ndarray, xs: np.ndarray, ys: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Values given on the mesh points (ys x xs), at every (py x px) by
    linear interpolation along both axes."""
    along = np.stack([np.interp(px, xs, row) for row in mesh])
    j = np.clip(np.searchsorted(ys, py, side="right") - 1, 0, len(ys) - 2)
    t = ((py - ys[j]) / (ys[j + 1] - ys[j]))[:, None]
    return along[j] * (1.0 - t) + along[j + 1] * t


def _on_lattice(grid, origin, shape, res: float, *images) -> list:
    """Arrays on a photogrid.MosaicGrid's pixels, each on the lattice with
    north-west corner `origin` (local meters), `shape` and `res`: the value
    of the pixel under every cell's center, 0 for a cell off the photo.
    photogrid.mosaic_to_lidar's "nearest" for several arrays at one pass,
    the cells located on a mesh (_MESH)."""
    rows, cols = int(shape[0]), int(shape[1])
    outs = [np.zeros((rows, cols), np.asarray(image).dtype) for image in images]
    if rows < 3 or cols < 3:
        mc, mr = np.arange(cols) + 0.5, np.arange(rows) + 0.5
    else:
        mc, mr = _mesh(cols), _mesh(rows)
    mx, my = grid.local_to_px(*np.meshgrid(float(origin[0]) + mc * res, float(origin[1]) - mr * res))
    centers = np.arange(cols) + 0.5
    step = max(1, 1_000_000 // max(cols, 1))
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        if rows < 3 or cols < 3:
            x, y = mx[r0:r1], my[r0:r1]
        else:
            here = np.arange(r0, r1) + 0.5
            x, y = _between(mx, mc, mr, centers, here), _between(my, mc, mr, centers, here)
        c, r = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
        inside = (c >= 0) & (c < grid.width) & (r >= 0) & (r < grid.height)
        for image, out in zip(images, outs):
            out[r0:r1][inside] = np.asarray(image)[r[inside], c[inside]]
    return outs


def _light_on_lattice(rgb, grid, valid, model, origin, shape, res: float) -> np.ndarray:
    """The photo's brightness under the center of every lattice cell as a
    share of a sunlit lawn's: the lawn model's neutral scale and
    "lawn_level" (float32, NaN for a cell off the photo or where it holds
    no picture). What crown_gates asks of a clearing."""
    red, green, blue, seen = _on_lattice(grid, origin, shape, res, rgb[..., 0], rgb[..., 1], rgb[..., 2], valid)
    curves = np.asarray(model["neutral"], np.float32) * np.asarray(_LUMA, np.float32)[:, None]
    curves /= np.float32(model["lawn_level"])
    light = np.empty(red.shape, np.float32)
    for r0 in range(0, light.shape[0], 512):  # a band of rows at a time: no second raster of floats
        rows = slice(r0, r0 + 512)
        light[rows] = curves[0][red[rows]] + curves[1][green[rows]] + curves[2][blue[rows]]
    light[seen == 0] = np.nan
    return light


def _local_coords(window):
    """(east, north) local meters of every pixel center of a window grid,
    exact on a mesh (_MESH), linear between: a tenth of the time of
    MosaicGrid.centers_local. The mesh is the mosaic's own (every _MESH-th
    global pixel column and row), so a pixel gets the same position in
    whichever window it is asked for."""
    if window.width < 3 or window.height < 3:
        return window.centers_local()

    def nodes(start, n):  # centers of the mesh pixels that enclose the window, in the window's pixels
        return np.arange((start // _MESH) * _MESH, start + n + _MESH, _MESH) - start + 0.5

    xs, ys = nodes(window.x0, window.width), nodes(window.y0, window.height)
    e, n = window.px_to_local(*np.meshgrid(xs, ys))
    px, py = np.arange(window.width) + 0.5, np.arange(window.height) + 0.5
    return _between(e, xs, ys, px, py), _between(n, xs, ys, px, py)


def woods_on_cells(cfg: dict, grid, settings: dict | None = None):
    """(woods, origin): landcover_woods on the area's land cover at 1 m
    over a photogrid.MosaicGrid's ground (plus the reach of the opening),
    [row, col] with row 0 at the north edge, and origin = (west edge,
    north edge) in local meters: resample it onto the photo's grid, or a
    window of it, with photogrid.lidar_to_mosaic(woods, origin, window,
    method="bilinear", fill=1.0, res=1.0)."""
    from . import landcover

    settings = settings or LANDCOVER
    width, soften = int(round(settings["woods_width_m"])), int(round(settings["woods_soften_m"]))
    e0, n0, e1, n1 = grid.bounds_local()
    reach = float(width + soften + 1)
    bounds = (np.floor(e0 - reach), np.floor(n0 - reach), np.ceil(e1 + reach), np.ceil(n1 + reach))
    return landcover_woods(landcover.class_grid_local(cfg, 1.0, bounds), width, soften), (bounds[0], bounds[3])


# Ways a car drives on (the `highway` values of data/raw/<area>_streets.geojson
# that are paved roadway, not footways, paths, steps or tracks)
VEHICLE_WAYS = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
                "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service")


def vehicle_ways(cfg: dict, frame=None, classes=VEHICLE_WAYS) -> list:
    """Shapely LineStrings in local meters: the mapped ways of
    data/raw/<area>_streets.geojson (OpenStreetMap, scripts/04h) whose
    `highway` is one of `classes`: streets, drives and car park aisles. An
    empty list when the file is absent."""
    import json

    import shapely
    from shapely.geometry import shape

    from . import sources
    from .projection import local_frame

    path = sources.RAW / f"{cfg['name']}_streets.geojson"
    if not path.exists():
        return []
    frame = frame or local_frame(cfg)
    out = []
    for feature in json.loads(path.read_text())["features"]:
        geom = feature.get("geometry")
        if geom and geom["type"] in ("LineString", "MultiLineString") and \
                (feature.get("properties") or {}).get("highway") in classes:
            out.append(shapely.transform(shape(geom), lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1]))))
    return out


def unseen_pavement(ways, cells: np.ndarray, origin, *, cell_m: float = 1.0, step_m: float = 2.0,
                    min_run_m: float = 6.0, reach_m: float = 9.0) -> list:
    """Where the land cover failed to see pavement that the street map
    knows: shapely polygons in local meters around every stretch of a way
    (`ways`: LineStrings in local meters, vehicle_ways) that runs over
    vegetation in the land cover for `min_run_m` or more, grown by
    `reach_m` (an aisle with car stalls on both sides is 16 to 18 m wide).

    cells is a land-cover grid in local meters ([row, col], row 0 north,
    `cell_m` cells, `origin` = (west edge, north edge): the grid of
    woods_on_cells); a way point counts as "over vegetation" when its cell
    is Low Vegetation or Tree Canopy (a crown over ground the land cover
    takes for unpaved; crowns over known pavement are classes of their
    own). The way is walked in steps of `step_m`.

    Inside these polygons the land cover is not believed where the photo
    cannot check it, in full shade (lawn_photo, correct_landcover
    `unsure`): Media's land cover takes a 1,000 m2 car park between
    apartment blocks for a lawn; in the shadow of the buildings and their
    conifers it is as grey as a lawn, or greenish, and it was painted
    green with its cars on it."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    from . import landcover

    cells = np.asarray(cells)
    green = (landcover.LOW_VEGETATION, landcover.TREE_CANOPY)
    need = max(2, int(np.ceil(min_run_m / step_m)) + 1)  # points of a run that long
    found = []
    for way in ways:
        for line in getattr(way, "geoms", [way]):
            if line.length < min_run_m:
                continue
            n = max(2, int(np.ceil(line.length / step_m)) + 1)
            pts = np.array([line.interpolate(d).coords[0] for d in np.linspace(0.0, line.length, n)])
            over = sample_grid(np.isin(cells, green).astype(np.float32), origin, cell_m, pts[:, 0], pts[:, 1]) > 0
            start = None
            for i in range(n + 1):
                if i < n and over[i]:
                    start = i if start is None else start
                    continue
                if start is not None and i - start >= need:
                    found.append(LineString(pts[start:i]).buffer(reach_m))
                start = None
    if not found:
        return []
    merged = unary_union(found)
    return list(getattr(merged, "geoms", [merged]))


POND_TYPES = ("Freshwater Pond", "Lake")


def pond_hints(cfg: dict, frame=None, types=POND_TYPES, at=None) -> list:
    """Shapely polygons in local meters where a wetland inventory draws a
    pond or a lake: data/raw/<area>_wetlands.geojson (scripts/04k), the
    features whose WETLAND_TYPE is one of `types`. An empty list when the
    file is absent. `at`: (lon, lat) points; with it only the polygons that
    hold one of the points (the ponds a config names as dry, for pond_bed).

    Hints, not water: the inventory was mapped from 1981 photography. Of
    Media's five ponds one is still a pond (Glen Providence Park, and its
    outline lies 15 to 20 m off the water in the photo), one is a lake
    drained in 2017, one is under water tanks, one under a treatment plant
    and one cannot be seen. But the one that is real is Low Vegetation in
    the 2022 land cover (duckweed in summer), dark and nearly colorless in
    the January photo, and would be painted as a lawn in the shade.
    lawn_photo(hints=...) therefore only refuses to paint dark pixels near
    a hint."""
    import json

    import shapely
    from shapely.geometry import shape

    from . import sources
    from .projection import local_frame

    path = sources.RAW / f"{cfg['name']}_wetlands.geojson"
    if not path.exists():
        return []
    frame = frame or local_frame(cfg)
    out = []
    for feature in json.loads(path.read_text())["features"]:
        if feature.get("geometry") and (feature.get("properties") or {}).get("WETLAND_TYPE") in types:
            geom = shape(feature["geometry"])
            if at is not None and not any(geom.covers(shapely.Point(float(lon), float(lat))) for lon, lat in at):
                continue
            out.append(shapely.transform(geom, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1]))))
    return out


def _recorded_settings(settings: dict, given: dict) -> dict:
    """A lawn model's settings as lawn_photo's QA records them: all of them
    but the settings of optional inputs that are not given (SETTING_INPUTS;
    `given`: {input name: bool}) and the bounds of the paint where they are
    the step's own (PAINT_BOUNDS). A setting of a given input that the model
    does not hold (a model measured before the setting existed) is recorded
    at the default the rule ran with. The model's order is kept."""
    out = {}
    for key, value in settings.items():
        if key in PAINT_BOUNDS and tuple(float(v) for v in value) == tuple(float(v) for v in LANDCOVER[key]):
            continue
        if all(given.get(name, False) for name in SETTING_INPUTS.get(key, ())):
            out[key] = value
    for key, needs in SETTING_INPUTS.items():
        if key not in settings and all(given.get(name, False) for name in needs):
            out[key] = list(LANDCOVER[key]) if isinstance(LANDCOVER[key], tuple) else LANDCOVER[key]
    return out


def landcover_lawn_config(cfg: dict) -> dict | None:
    """The lawn_photo overrides of an area config: None unless
    "lawn_correct" is "landcover"; then the dict under "lawn_landcover"
    (LANDCOVER settings and MEASURED values), {} when there is none.
    ValueError for a key that is neither, and for a (lo, hi) setting of
    PAIR_SETTINGS whose first value is not under its second."""
    if cfg.get("lawn_correct") != "landcover":
        return None
    overrides = dict(cfg.get("lawn_landcover") or {})
    unknown = sorted(set(overrides) - set(LANDCOVER) - set(MEASURED))
    if unknown:
        raise ValueError(f"unknown lawn_landcover keys: {', '.join(unknown)}")
    _check_pairs(overrides)
    return overrides


def lawn_photo(cfg: dict, rgb: np.ndarray, grid, classes: np.ndarray | None = None, *, buildings=(),
               building_margin_m: float = 1.0, water=(), water_margin_m: float = 2.0, hints=None,
               hint_margin_m: float = 30.0, ways=None, woods=None, model: dict | None = None,
               valid: np.ndarray | None = None, in_place: bool = False, block_px: int = 2048,
               ndvi: np.ndarray | None = None, ndvi_ok: np.ndarray | None = None,
               open_ground: np.ndarray | None = None, canopy_h: np.ndarray | None = None, keep=None,
               filled: np.ndarray | None = None, lattice_origin=None, lattice_res: float = 0.5,
               **overrides) -> tuple[np.ndarray, dict]:
    """(photo with green lawns, QA) for the scene build ("lawn_correct":
    "landcover"): the whole-area driver of lawn_model, landcover_region and
    correct_landcover.

    rgb        (grid.height, grid.width, 3) uint8 on `grid`, a
               photogrid.MosaicGrid: the photo after whatever steps ran
               before (the model is measured on it)
    classes    phototone.landcover_on_grid(cfg, grid), if at hand
    buildings  scene buildings (dicts with "polys") or shapely polygons in
               local meters: kept out, grown by building_margin_m (1 m;
               more if roofs still lean in the photo: their pictures lie
               up to 3 m beside them)
    water      shapely polygons in local meters that are open water today:
               kept out, grown by water_margin_m. The land cover's own
               Water class is kept out with the same margin whether or not
               polygons are given
    hints      shapely polygons where water may be: within hint_margin_m
               of them, dark ground is not painted. None (default) takes
               pond_hints(cfg); () switches the rule off
    ways       LineStrings in local meters of the mapped streets, drives
               and car park aisles: where one runs over what the land
               cover calls vegetation, nothing in full shade is painted
               nearby (unseen_pavement). None (default) takes
               vehicle_ways(cfg); () switches the rule off
    woods      (cells, origin) from woods_on_cells, if at hand; None
               computes it from the area's land cover when the
               "under_trees" setting is on
    model      a lawn_model measured before, to paint a window of the
               photo (a render tile's mosaic) exactly as the whole area
               is painted; None measures `rgb` itself. A model measured
               on a window differs from the whole area's, and two
               windows painted with their own models do not match
    valid      where the photo holds a picture; default
               phototone.tile_mask(grid)
    in_place   write into `rgb` (the whole-area mosaic) instead of a copy
    overrides  LANDCOVER settings or measured values (lawn_model;
               landcover_lawn_config reads them from the area config)

    What other sources know, all optional and all off by default (None:
    the step as it was without them). The rasters are [row, col] on one
    lattice in local meters, the LiDAR's (row 0 at the north edge, cells of
    `lattice_res` m, `lattice_origin` = (west edge, north edge): what
    lidar.load_layers and pixelmedia.ndvi hand out), whole-area or any
    window of it with the window's own origin:

    ndvi         float, NaN where unknown: the photo's (nir - red) / (nir
                 + red) (pixelmedia.ndvi.for_area(cfg).ndvi). Nothing is
                 painted where nothing grows, the land cover's word alone
                 paints full shade only where the band backs it, and a
                 patch without a signal is pavement whatever the light
                 (nir_gates; the "ndvi_*" settings)
    ndvi_ok      bool, False where the band does not show the ground
                 (None: it does everywhere but on `filled` ground). There
                 the step's rules without the band stand
    open_ground  bool: cells where the LiDAR shows open ground (lidar_cover)
                 (a mask on the lattice, ndvi_ok, open_ground or a keep
                 raster, must be bool: ValueError otherwise, because a
                 height raster cast to a mask sets every NaN cell)
    canopy_h     float, meters: height of the LiDAR's highest return above
                 the ground, NaN or 0 where there is none (lidar_cover)
    keep         ground that is never painted: a bool raster on the
                 lattice, or shapely geometries in local meters, or a list
                 of both. roof_keep makes the raster for the roof cells
                 the true-ortho step put a roof's picture on, which the
                 band does not know, and pond_bed the one for a dried
                 pond's bed; a shape is kept as it is drawn, to its line
    filled       bool on the photo's own pixels, (grid.height, grid.width)
                 (not on the lattice): the ground the true-ortho step made
                 up (trueortho.correct_photo's mask). The near-infrared
                 band shows the roof that hid it, so the band is unknown
                 there. False says outright that the photo has no made-up
                 ground. With `ndvi` one of the two must be said: the step
                 cannot know whether a true-ortho mask exists, and without
                 it the band is believed on the fill beside every building
                 (ValueError for None together with `ndvi`)

    Where the band is unknown (NaN, ndvi_ok False, made-up ground, off the
    lattice) the rules without it stand. The picture there is the one
    without the band, to the bit off the land cover's Tree Canopy and to
    within one level at a rare pixel under it (5 of 2.25 million on a window
    of Media): with a lattice raster given, a pixel's position comes from a
    mesh (_local_coords, good to half a millimeter), without one from the
    exact formula, and the woods weight read at the two can round apart.

    Works in blocks of block_px with LANDCOVER_MARGIN_PX around each (and,
    with `filled`, the reach of the fill's texture, FILL_DONOR_PX), from
    the photo as it was handed in, so the result does not depend on the
    block size (but for a rounding that falls the other way at a rare
    pixel: 1 in 8 million, by one level, on Media's photo; the box filters
    are running sums). The QA holds "lawn_corrected_px" (pixels changed),
    "lawn_mask_px" (pixels the land cover and the exclusions leave as
    lawn), "lawn_hint_px" (pixels of the photo near hinted water),
    "lawn_unsure_px" (near pavement the land cover missed) and
    "lawn_model"; with the optional inputs also "lawn_ndvi" (nir_gates'
    QA), "lawn_crown_px" (canopy pixels that are lawn under bare crowns),
    "lawn_hedge_px" (painted hedge green), "lawn_keep_px" (kept ground) and
    "lawn_fill_px" (painted fill that took a lawn's texture). The model's
    settings in the record are those that could act: a setting of an
    optional input is written when that input is given (SETTING_INPUTS),
    the bounds of the paint when they are not the step's own (PAINT_BOUNDS).
    Without any optional input the record is the one the step wrote before
    it had them."""
    from . import landcover, phototone
    from .photogrid import lidar_to_mosaic, sample

    if rgb.shape != (grid.height, grid.width, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be ({grid.height}, {grid.width}, 3) uint8 on the grid, got {rgb.dtype} {rgb.shape}")
    if classes is None:
        classes = phototone.landcover_on_grid(cfg, grid)
    if valid is None:
        valid = phototone.tile_mask(grid)
    if model is None:
        model = lawn_model(rgb, classes, valid, **overrides)
    elif overrides:
        raise ValueError("pass overrides to lawn_model, not together with a measured model")
    settings = model["settings"]
    _check_pairs(settings)
    rasters = {name: np.asarray(a) for name, a in (("ndvi", ndvi), ("ndvi_ok", ndvi_ok), ("open_ground", open_ground),
                                                   ("canopy_h", canopy_h)) if a is not None}
    for name in ("ndvi_ok", "open_ground"):
        if name in rasters:
            _mask(rasters[name], name)
    keep_geoms = []
    for item in ([keep] if isinstance(keep, np.ndarray) else list(keep) if keep is not None else []):
        if not isinstance(item, np.ndarray):
            keep_geoms.append(item)
            continue
        _mask(item, "a keep raster")
        if "keep" in rasters and rasters["keep"].shape == item.shape:
            rasters["keep"] = rasters["keep"] | item
        else:
            rasters.setdefault("keep", item)
            if rasters["keep"] is not item:
                raise ValueError(f"the keep rasters must be of one shape, got {rasters['keep'].shape} and {item.shape}")
    if rasters:
        if lattice_origin is None:
            raise ValueError(f"{', '.join(rasters)}: rasters on the LiDAR lattice need lattice_origin=(west edge, north "
                             "edge) in local meters")
        if len({a.shape for a in rasters.values()}) > 1 or any(a.ndim != 2 for a in rasters.values()):
            raise ValueError("the lattice rasters must be [row, col] of one shape, got "
                             + ", ".join(f"{name} {a.shape}" for name, a in rasters.items()))
    made_up = None  # the true-ortho step's made-up ground on the photo's pixels, where the photo has any
    if isinstance(filled, (bool, np.bool_)):
        if filled:
            raise ValueError("filled must be the true-ortho step's mask on the photo's pixels, or False for a photo "
                             "without made-up ground: got True")
    elif filled is not None:
        made_up = np.asarray(filled)
        if made_up.dtype != np.bool_ or made_up.shape != grid.shape:
            raise ValueError(f"filled must be a bool mask on the photo's pixels, ({grid.height}, {grid.width}), not on "
                             f"the lattice: got {made_up.dtype} {made_up.shape}")
    elif ndvi is not None:
        raise ValueError("with ndvi the step must be told about made-up ground: filled=<the true-ortho step's mask on "
                         "the photo's pixels>, or filled=False for a photo that has none. Left out, the band would be "
                         "believed where it shows the roof that hid the ground")
    exclude = geometry_mask(building_geometries(buildings), grid, building_margin_m)
    water = list(water)
    if water:
        exclude |= geometry_mask(water, grid, water_margin_m)
    kept_px = 0
    if keep_geoms:
        kept = geometry_mask(keep_geoms, grid)
        kept_px = int((kept & valid).sum())
        exclude |= kept
        del kept
    exclude |= ~valid
    hints = pond_hints(cfg) if hints is None else list(hints)
    strict = geometry_mask(hints, grid, hint_margin_m) if hints else None
    woods_cells = woods_origin = None
    if settings["under_trees"]:
        woods_cells, woods_origin = woods if woods is not None else woods_on_cells(cfg, grid, settings)
    ways = vehicle_ways(cfg) if ways is None else list(ways)
    unsure = None
    if ways:
        e0, n0, e1, n1 = grid.bounds_local()
        bounds = (np.floor(e0) - 1.0, np.floor(n0) - 1.0, np.ceil(e1) + 1.0, np.ceil(n1) + 1.0)
        zones = unseen_pavement(ways, landcover.class_grid_local(cfg, 1.0, bounds), (bounds[0], bounds[3]),
                                reach_m=float(settings["unseen_reach_m"]))
        unsure = geometry_mask(zones, grid) if zones else None
    # What the lattice rasters say, as weights 0..255 on the lattice: one resampling a block
    stack, known_cells, nir_qa, crown_band, hedge_band = None, None, None, None, None
    if "ndvi" in rasters:
        lattice = rasters["ndvi"].shape
        ok = rasters.get("ndvi_ok")
        if made_up is None:
            cells, = _on_lattice(grid, lattice_origin, lattice, lattice_res, classes)
        else:
            cells, made_up_cells = _on_lattice(grid, lattice_origin, lattice, lattice_res, classes, made_up)
            ok = ~made_up_cells if ok is None else ok & ~made_up_cells
            del made_up_cells
        gates = nir_gates(rasters["ndvi"], np.isin(cells, (landcover.LOW_VEGETATION, landcover.TREE_CANOPY)), settings,
                          res=lattice_res, ok=ok)
        canopy = cells == landcover.TREE_CANOPY
        del cells, ok
        bands = [np.rint(gates[name] * 255.0).astype(np.uint8) for name in ("paint", "trust")]
        known_cells, nir_qa = np.isfinite(gates["signal"]), gates["qa"]
        if "open_ground" in rasters and woods_cells is not None and settings.get("bare_crowns", LANDCOVER["bare_crowns"]):
            # real woods: the land cover's canopy masses of crown_woods_m and more, on the lattice (woods beyond it)
            width = float(settings.get("crown_woods_m", LANDCOVER["crown_woods_m"]))
            real, real_origin = woods_on_cells(cfg, grid, {**settings, "woods_width_m": width, "woods_soften_m": 0})
            col = np.floor(lattice_origin[0] + (np.arange(lattice[1]) + 0.5) * lattice_res - real_origin[0]).astype(np.intp)
            row = np.floor(real_origin[1] - (lattice_origin[1] - (np.arange(lattice[0]) + 0.5) * lattice_res)).astype(np.intp)
            inside = np.ix_((row >= 0) & (row < real.shape[0]), (col >= 0) & (col < real.shape[1]))
            real_woods = np.ones(lattice, np.float32)
            real_woods[inside] = real[np.ix_(row[inside[0][:, 0]], col[inside[1][0]])]
            del real
            light = None  # a clearing in real woods is asked of the photo as handed in
            if settings.get("crown_clearing_light", LANDCOVER["crown_clearing_light"]) is not None:
                light = _light_on_lattice(rgb, grid, valid, model, lattice_origin, lattice, lattice_res)
            crown = crown_gates(gates["signal"], rasters["open_ground"], canopy, real_woods, settings, res=lattice_res,
                                light=light)
            del real_woods, light
            bands.append(np.rint(crown * 255.0).astype(np.uint8))
            crown_band = len(bands) - 1
            del crown
        if "canopy_h" in rasters and settings.get("hedges", LANDCOVER["hedges"]):
            bands.append(np.rint(hedge_gates(gates["signal"], rasters["canopy_h"], settings, res=lattice_res)
                                 * 255.0).astype(np.uint8))
            hedge_band = len(bands) - 1
        stack = np.stack(bands, axis=-1)
        del gates, bands, canopy
    out = rgb if in_place else rgb.copy()
    m = LANDCOVER_MARGIN_PX
    if made_up is not None and settings.get("fill_texture", LANDCOVER["fill_texture"]):
        m += max(FILL_DONOR_PX)  # painted fill takes its texture from lawn that far away, which needs its own margin
    water_px = int(round(water_margin_m / grid.pixel_m))
    changed = region_px = crown_px = hedge_px = fill_px = 0
    keep_cells = rasters.get("keep")
    tail = None
    for r0 in range(0, grid.height, block_px):
        r1 = min(r0 + block_px, grid.height)
        top, bottom = max(r0 - m, 0), min(r1 + m, grid.height)
        band = rgb[top:bottom].copy()  # the photo as handed in: rows above r0 were already painted when in place
        if tail is not None:
            band[:r0 - top] = tail
        tail = band[max(r1 - m, top) - top:r1 - top].copy()
        for c0 in range(0, grid.width, block_px):
            c1 = min(c0 + block_px, grid.width)
            left, right = max(c0 - m, 0), min(c1 + m, grid.width)
            here = (slice(top, bottom), slice(left, right))
            cls = classes[here]
            window = grid.window(left, top, right - left, bottom - top)
            woods_px = None
            located = stack is not None or keep_cells is not None
            if located:  # every raster in local meters is read at these points
                east, north = _local_coords(window)
                x, y = (east - float(lattice_origin[0])) / lattice_res, (float(lattice_origin[1]) - north) / lattice_res
            if woods_cells is not None and (cls == landcover.TREE_CANOPY).any():
                if located:
                    woods_px = sample(woods_cells, east - float(woods_origin[0]), float(woods_origin[1]) - north, "bilinear",
                                      fill=1.0)
                else:
                    woods_px = lidar_to_mosaic(woods_cells, woods_origin, window, method="bilinear", fill=1.0, res=1.0)
            nir_paint = nir_trust = crowns_px = hedge_here = None
            off = exclude[here]
            if keep_cells is not None:
                kept = sample(keep_cells, x, y, "nearest", fill=False)
                kept_px += int((kept & ~off)[r0 - top:r1 - top, c0 - left:c1 - left].sum())
                off = off | kept
                del kept
            unsure_here = None if unsure is None else unsure[here]
            if stack is not None:
                w = sample(stack, x, y, "bilinear")
                # whole levels, so that 255 is exactly 1 (off the lattice the sample is NaN)
                w = np.where(np.isnan(w), np.float32(0.0), np.rint(w)) / np.float32(255.0)
                # nothing at all in a cell that may not be painted: between two cells the weights are blended,
                # which would leave the rim of every car park a third painted
                w[..., 0][sample(stack[..., 0], x, y, "nearest", fill=255) == 0] = 0.0
                # where the band is unknown (off the lattice, a cell without a value, made-up ground) the
                # weights are those of the step without it: paint and trust 1, the rest 0
                unknown = ~sample(known_cells, x, y, "nearest", fill=False)
                if made_up is not None:
                    unknown |= made_up[here]
                w[unknown] = 0.0
                w[..., :2][unknown] = 1.0
                nir_paint, nir_trust = w[..., 0], w[..., 1]
                if unsure_here is not None and settings.get("ndvi_settles_ways", LANDCOVER["ndvi_settles_ways"]):
                    unsure_here = unsure_here & unknown
                if crown_band is not None and woods_px is not None:
                    crowns_px = w[..., crown_band]
                if hedge_band is not None:
                    hedge_here = w[..., hedge_band] * ~off
            region = landcover_region(cls, off, woods=woods_px, feather_px=int(settings["feather_px"]),
                                      water_px=water_px, crowns=crowns_px)
            core = (slice(r0 - top, r1 - top), slice(c0 - left, c1 - left))
            if not (region[core] > 0).any() and not (hedge_here is not None and (hedge_here[core] > 0).any()):
                continue
            if crowns_px is not None:
                crown_px += int(((cls == landcover.TREE_CANOPY) & (crowns_px > 0.5) & (woods_px >= 0.5) & ~off)[core].sum())
            src = band[:, left:right]
            painted, hedges, textured = _correct(src, region, model, None if strict is None else strict[here],
                                                 unsure_here, nir_paint, nir_trust, hedge_here,
                                                 None if made_up is None else made_up[here])
            if hedges is not None:
                hedge_px += int(hedges[core].sum())
            if textured is not None:
                fill_px += int(textured[core].sum())
            changed += int((painted[core] != src[core]).any(axis=2).sum())
            region_px += int((region[core] > 0.5).sum())
            out[r0:r1, c0:c1] = painted[core]
    given = {"ndvi": "ndvi" in rasters, "open_ground": "open_ground" in rasters, "canopy_h": "canopy_h" in rasters,
             "filled": made_up is not None}
    qa = {"lawn_corrected_px": changed, "lawn_mask_px": region_px,
          "lawn_hint_px": int((strict & valid).sum()) if strict is not None else 0,
          "lawn_unsure_px": int((unsure & valid).sum()) if unsure is not None else 0,
          "lawn_model": {k: (_recorded_settings(v, given) if k == "settings" else v) for k, v in model.items()
                         if k != "neutral"}}
    if nir_qa is not None:
        qa["lawn_ndvi"] = nir_qa
    if crown_band is not None:
        qa["lawn_crown_px"] = crown_px
    if hedge_band is not None:
        qa["lawn_hedge_px"] = hedge_px
    if keep is not None:
        qa["lawn_keep_px"] = kept_px
    if made_up is not None:
        qa["lawn_fill_px"] = fill_px
    return out, qa
