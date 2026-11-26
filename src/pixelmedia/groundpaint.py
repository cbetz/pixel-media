"""Paint on the ground photo: open water.

Media's photo is from January with the sun 30 degrees up, and its water is
near black: Glen Providence Park's pond is 24 / 32 / 45 as fetched, the swim
club's pool a dark green with algae, the sewage plant's clarifier tanks
black discs. The shadow and lawn steps leave such places alone (scripts/
05_build_scene.py takes every patch the LiDAR got no return from for open
water), so in the render they are black holes, and the tone step's neutral
balance takes even the blue out of them. Two things are wrong with that:
nothing says "water" to whoever looks at the map or draws from it, and not
every no-return patch is water (fresh asphalt, a dark car park and ground
under bare trees swallow the pulse too, and stay as dark patches on lawns
and streets).

This module settles both with the photo's near-infrared band
(pixelmedia.ndvi), in these functions:

confirm_water   which candidate patches (the LiDAR's no-return patches, the
                land cover's water) are water, and how far each body
                reaches. Water swallows near-infrared: Media's pond, pool,
                tanks and creek are 28 to 57 counts where pavement, lawn
                and woods floor in the sun are 90 to 190.
cast_shade      where the ground lies in cast shade, for confirm_water.
water_bodies    the confirmed bodies as a GeoJSON FeatureCollection of
                lon/lat polygons, the file the water repaint reads
                (waterpaint.water_bodies_path).
paint_water     the bodies in the repaint's own water colour
                (waterpaint.WATER_STYLE), with a little of the photo's
                variation and a soft edge that stays inside the water.

What the band cannot tell: water from dark ground in full shade. Pavement
in a building's shadow is 30 to 45 counts, as dark as a pond. Two more
witnesses settle most of that. On what the land cover calls pavement the
cast shadow decides (confirm_water's `shade`): a dark patch that lies in
cast shade is shade; without that raster it has to stand out sharply from
the ground around it, as a pool does from its deck. And the LiDAR
surface's height (`height`) tells the scanner's blind strip, the ground it
could not see behind something tall, which lies in that thing's shade as
often as not: such a patch is narrow against the height beside it and no
water goes on next to it. What is left: a wide no-return patch on
vegetation in deep shade passes as water.
Of the 28 no-return patches that touch Media's frames, 16 come out as water
with both handed over (the pond, the pool, two clarifier tanks on four
patches, two garden pools, two of the plant's basins, six stretches of
Ridley Creek) and 12 do not, among them the 20 m2 behind trees 27 m tall at
frame_07_04 (189, 919) that the band alone passes for a pond. Without the
band nothing is judged: the no-return patches are water, as before.
"""

from __future__ import annotations

import math

import numpy as np

from . import landcover
from .lidar import RES_M

# A patch is water when the median near-infrared level in it is under this
# many counts (8-bit, as the photo was published). Media's 28 no-return
# patches that touch the frames: the waters (pond, pool, clarifiers, garden
# pools, the plant's basins, the creek) are 28 to 57, the others (asphalt,
# a car park, the plant's machinery, ground under bare trees) 66 to 153
WATER_MAX_NIR = 60.0
# Smaller patches than this are not bodies of water (the build's own limit
# for a no-return patch, "lidar_water_min_m2", is 20 as well)
WATER_MIN_M2 = 20.0
# The land cover's classes for sealed ground and buildings, bare or under
# canopy: a patch that is mostly these is judged by the shadow it lies in
PAVED = (landcover.STRUCTURES, landcover.OTHER_IMPERVIOUS, landcover.ROADS, landcover.CANOPY_OVER_STRUCTURES,
         landcover.CANOPY_OVER_OTHER_IMPERVIOUS, landcover.CANOPY_OVER_ROADS)
# A dark patch on pavement is shade more often than water: pavement in a
# building's shadow is 30 to 45 counts, as dark as a pond. The cast shadow
# itself tells them apart (confirm_water's `shade`, cast_shade): a paved
# patch with more than this share of its cells in cast shade is shade. Of
# Media's 11 dark paved patches the 10 that are not water (asphalt and cars
# under houses' and trees' shadows, a roof without a plan) have 0.70 to 1.0
# of their cells in the shade of both strips' suns, a pair of basins west
# of the creek 0.26, and the swim club's pool, a third of it on what the
# land cover calls pavement, 0.02
WATER_PAVED_SHADE = 0.5
# cast_shade: ground counts as shaded when it lies more than this far under
# the shadow's surface (the first meter is the shadow's edge, where a crown's
# outline and the surface's noise decide)
WATER_SHADE_DEPTH_M = 1.0
# Without that raster the ring decides: the patch's near-infrared median
# must be under this share of the ring's around it (WATER_RING_M: 1 to 3 m
# out). A stopgap, and a strict one. A shadow no bigger than its patch has
# sunlit pavement all round it and stands out as a pool does: outside
# Media's frames five such shadows are at 0.36 to 0.55 of their ring (the
# review of Nov. 24, R-bands-tone-01; an earlier 0.6 took them for water).
# The swim club's pool is at 0.19 of its deck and the two paved patches in
# the frames that are not water at 0.79 and 0.84 (a street under
# evergreens, frame_07_02 (495, 25), and a row of dark cars beside a
# building, frame_05_05 (759, 839)); the pair of basins, at 0.37, is
# refused with the shadows
WATER_PAVED_CONTRAST = 0.3
WATER_RING_M = (1.0, 3.0)
# How far a body reaches beyond its patch. The LiDAR's no-return patch is
# often only part of the water (one side of a clarifier's bridge, a pool
# seen 2 m off): the body is the patch and the dark cells joined to it,
# dark meaning within WATER_REACH_NIR counts of the patch's own median (and
# never over WATER_REACH_MAX_NIR, where shade begins), joined across gaps of
# up to WATER_REACH_GAP_M (a bridge, a rope of floats). It must end by
# itself within WATER_REACH_M (Media's clarifiers are 19 m across: from the
# patch on one side of the bridge the far rim is 12 m off) and stay under
# WATER_REACH_AREA times the patch (a no-return patch covers 41 to 47 % of
# a clarifier; the largest reach on Media is 2.9 times its patch): dark
# ground that goes on is a shadow or a creek's bank, and then the patch
# stays as it is
WATER_REACH_M = 15.0
WATER_REACH_NIR = 6.0
WATER_REACH_MAX_NIR = 45.0
WATER_REACH_GAP_M = 1.0
WATER_REACH_AREA = 4.0
# The scanner's blind strip. A column of the LiDAR grid has no return where
# the pulse was swallowed (water) and also where no pulse could arrive: the
# ground behind something tall as the scanner saw it. Behind a crown or a
# wall h meters tall that strip is up to h * tan(scan angle) wide, and it
# lies in the same thing's shade more often than not, as dark in the band as
# a pond. A no-return patch is taken for one when its inner width (the side
# of the largest square that fits into it) is under WATER_BLIND_RATIO times
# the height of what stands around it: the WATER_BLIND_PERCENTILE-th
# percentile of the LiDAR surface's height in the ring WATER_BLIND_RING_M
# around the patch (the tall thing stands on one side only, so the median
# would miss it). 0.3 is the tangent of 17 degrees; from 0.14 to 0.36 (8 to
# 20 degrees) the verdicts in Media's frames are the same: of the 17 dark
# patches there only the 20 m2 at frame_07_04 (189, 919) is one (3.5 m wide
# beside trees of 27 m, which hide 8 m), and the narrowest real water
# against its surroundings is a stretch of Ridley Creek, 10.5 m wide between
# trees of 28 m.
WATER_BLIND_RATIO = 0.3
WATER_BLIND_RING_M = (0.5, 2.5)
WATER_BLIND_PERCENTILE = 75.0
# ... unless water goes on beside it: confirmed water within this distance
# (another no-return patch that is water, or mapped water the band
# confirms). A creek under bare trees comes as a chain of patches, the
# branches' returns between them, and its narrow links are no wider than a
# blind strip: outside Media's frames five stretches of Ridley Creek (39 to
# 190 m2, 3.5 to 6.5 m wide between trees of 20 to 25 m) lie 1.5 to 6 m
# from the next patch, while nothing lies within 30 m of the patch at
# frame_07_04. Fitted on that one creek
WATER_BLIND_NEAR_M = 10.0
# paint_water: how much of the photo's own variation the paint keeps (a
# pixel may be this much lighter or darker than the colour, following the
# photo's brightness against the water around it), the side of the square
# "around it" in photo pixels (7 m at Media's 0.229 m), and the width of the
# soft edge inside the water
WATER_TEXTURE = 0.25
WATER_TEXTURE_BOX_PX = 31
WATER_EDGE_M = 1.0
LUMA = (0.299, 0.587, 0.114)


# ---------------------------------------------------------------- helpers


def _box_count(mask: np.ndarray, r: int) -> np.ndarray:
    """How many True cells lie in the (2r + 1) square around every cell
    (beyond the rim: none). int32."""
    if r <= 0:
        return np.asarray(mask, np.int32)
    k = 2 * r + 1
    c = np.cumsum(np.pad(np.asarray(mask, np.int32), ((r + 1, r), (0, 0))), axis=0)
    a = c[k:] - c[:-k]
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r))), axis=1)
    return c[:, k:] - c[:, :-k]


def _grow(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """A boolean raster grown by r cells in every direction (a square)."""
    return _box_count(mask, r) > 0 if r > 0 else np.asarray(mask, bool)


def _pieces(mask: np.ndarray):
    """(labels, boxes): the 8-connected pieces of a boolean raster, numbered
    from 1 in an int32 raster (0 elsewhere), and each piece's bounding box
    (row0, row1, col0, col1), in reading order of their first cell."""
    from rasterio.features import rasterize, shapes

    mask = np.asarray(mask, bool)
    labels = np.zeros(mask.shape, np.int32)
    boxes = []
    if not mask.any():
        return labels, boxes
    found = [g for g, v in shapes(mask.astype(np.uint8), mask=mask, connectivity=8) if v == 1]
    labels = rasterize([(g, i + 1) for i, g in enumerate(found)], out_shape=mask.shape, fill=0, dtype="int32")
    labels[~mask] = 0
    for g in found:
        xs = [x for ring in g["coordinates"] for x, _ in ring]
        ys = [y for ring in g["coordinates"] for _, y in ring]
        boxes.append((int(min(ys)), int(max(ys)), int(min(xs)), int(max(xs))))
    return labels, boxes


# ---------------------------------------------------------------- which patches are water


def _reach(seed: np.ndarray, dark: np.ndarray, steps: int, gap: int):
    """(body, ended): the seed and the dark cells joined to it, growing one
    cell a step for at most `steps` steps; cells up to 2 * gap apart count
    as joined. ended: the body stopped growing by itself."""
    near = _grow(dark | seed, gap)
    body = seed.copy()
    for _ in range(max(int(steps), 0)):
        grown = _grow(body, 1) & near
        if grown.sum() == body.sum():
            return (body & dark) | seed, True
        body = grown
    return (body & dark) | seed, int((_grow(body, 1) & near).sum()) == int(body.sum())


def cast_shade(height: np.ndarray, ground: np.ndarray, suns, *, res: float = RES_M,
               min_depth_m: float = WATER_SHADE_DEPTH_M) -> np.ndarray:
    """Where the ground lies in cast shade, for confirm_water's `shade`:
    boolean on the lattice, True where the ground is more than min_depth_m
    under the shadow of the LiDAR surface (roofs, crowns, bare branches:
    everything that gave a return), or under that surface itself.

    height  the LiDAR surface's height above the ground, in meters, 0 or
            NaN where a cell has no return (what confirm_water takes as
            `height`: shadows.surfaces(...).height)
    ground  the terrain in meters, without gaps (lidar.filled_ground)
    suns    [(azimuth, elevation), ...] in degrees: the sun of each flight
            strip of the photo, as pairs, as the shadow step's own records
            (shadows.Sun, which begin with the two) or as its report's
            dicts ("azimuth", "elevation"). With several, a
            cell counts when it lies in the shade of every one of them, so
            the strips need not be told apart and the order of the suns
            does not matter. Media's two suns are 7 degrees apart: by one
            of them alone a paved patch's share of shade is up to 0.28
            more (a pair of basins: 0.44 and 0.28 by each sun, 0.26 by
            both; the ten patches of shaded pavement 0.70 to 1.0 by both)

    One shadows.cast per sun: 6 s each on Media's lattice. A thing taller
    than 60 m shades as one of 60 m does (shadows.cast's own limit)."""
    from . import shadows

    ground = np.asarray(ground, np.float32)
    if np.shape(height) != ground.shape or ground.ndim != 2:
        raise ValueError(f"height is {np.shape(height)}, the ground {ground.shape}: both lie on the lattice")
    if not np.isfinite(ground).all():
        raise ValueError("ground must be the terrain without gaps (lidar.filled_ground)")
    suns = [(float(sun["azimuth"]), float(sun["elevation"])) if isinstance(sun, dict) else (float(sun[0]), float(sun[1]))
            for sun in suns]
    if not suns:
        raise ValueError("cast_shade needs the sun of at least one strip: (azimuth, elevation) in degrees")
    above = np.nan_to_num(np.asarray(height, np.float32), nan=0.0)
    surface = ground + above
    shade = None
    for azimuth, elevation in suns:
        under = shadows.cast(surface, azimuth, elevation, res) - ground > min_depth_m
        shade = under if shade is None else shade & under
    return shade | (above > min_depth_m)  # what stands over a cell shades it whatever the sun


def _inner_width(mask: np.ndarray) -> int:
    """The side, in cells, of the largest square that fits into the True
    cells of a boolean raster (an odd number: a cell and as many rings of
    cells around it as fit); 0 for an empty raster."""
    inner = np.asarray(mask, bool)
    if not inner.any():
        return 0
    rings = 0
    while True:
        shrunk = _box_count(inner, 1) == 9
        if not shrunk.any():
            return 2 * rings + 1
        inner, rings = shrunk, rings + 1


def confirm_water(candidates, nir: np.ndarray | None, *, valid: np.ndarray | None = None,
                  classes: np.ndarray | None = None, exclude: np.ndarray | None = None,
                  height: np.ndarray | None = None, shade: np.ndarray | None = None, res: float = RES_M,
                  max_nir: float = WATER_MAX_NIR, min_m2: float = WATER_MIN_M2, reach_m: float = WATER_REACH_M):
    """(water, patches): which candidate patches are open water by the
    photo's near-infrared band, and the water they belong to.

    candidates  where water may be, on the LiDAR lattice: a boolean raster
                (the LiDAR's no-return patches) or {"lidar_void": raster,
                "landcover": raster}. A no-return patch is judged whole, by
                its median. Of the land cover's water only the dark cells
                count (its polygons take banks and overhanging trees with
                them), and only outside the no-return patches, which have
                been judged already; in pieces of min_m2 or more
    nir         the near-infrared band on that lattice (ndvi.for_area(cfg)
                .nir), or None: then every no-return patch is water, the
                rule before the band was read, and nothing else is a
                candidate, whatever is handed over (the land cover's water
                would come with its banks and overhanging trees, 2,070 m2
                of them on Media; `height` and `shade` judge nothing
                either). An area without a four-band photo gets the water
                it had
    valid       where the band has data (default everywhere); a patch
                without data is water as before
    classes     the land cover's class of every cell
                (landcover.class_grid_local on the lattice), for the test
                of patches on pavement (`shade`); without it the level
                alone decides
    exclude     cells that are never water and that no body reaches into
                (the buildings' plans)
    height      the LiDAR surface's height above the ground on the lattice,
                in meters (the highest return less the terrain; 0 or NaN
                where a cell has no return: shadows.surfaces(...).height),
                or None. With it a dark no-return patch that is the
                scanner's blind strip beside something tall is not water
                (WATER_BLIND_*: narrower than 0.3 times the height of what
                stands around it), unless confirmed water lies within
                WATER_BLIND_NEAR_M of it (a creek's narrow stretch). The
                land cover's water is not judged this way: the map is its
                witness, not the missing return
    shade       where the ground lies in cast shade: a boolean raster on
                the lattice (cast_shade), or None. With it a dark patch on
                pavement (more than half of it in the land cover's paved
                classes) is shade when more than WATER_PAVED_SHADE of it
                lies in cast shade, and water otherwise. Without it such a
                patch must be under WATER_PAVED_CONTRAST of the ring 1 to
                3 m around it, a stricter stopgap that also refuses a pool
                on a dark court. Off the pavement the shadow decides
                nothing: most of a creek lies in its banks' shade
    max_nir     the level under which a patch is water (WATER_MAX_NIR)
    reach_m     how far a body may reach beyond its patch (0: the patches
                alone)

    water is boolean on the lattice: the confirmed patches and the dark
    water joined to them (WATER_REACH_*). patches lists every candidate
    piece, JSON-ready: "source", "water", "reason", "cells", "area_m2",
    "nir_median", "ring_nir_median", "paved_share", "shade_share" (None
    without `shade`), "width_m" (a no-return patch's inner width) and
    "height_around_m" (both None without `height`), "water_m2" (with what
    it reaches), "reach", "row", "col" (its middle cell), "rows", "cols"
    (its bounding box, end exclusive).

    The band is as fetched, not true-ortho corrected: a roof's picture lies
    beside its roof in it. Patches are kept off the plans by the caller
    (lidar_voids grows them by a meter), which is enough for medians."""
    sources = dict(candidates) if isinstance(candidates, dict) else {"lidar_void": candidates}
    sources = {name: np.asarray(mask, bool) for name, mask in sources.items()}
    shape = next(iter(sources.values())).shape
    known = None
    if nir is not None:
        nir = np.asarray(nir)
        known = np.ones(shape, bool) if valid is None else np.asarray(valid, bool)
    for name, mask in sources.items():
        if mask.shape != shape or (nir is not None and nir.shape != shape):
            raise ValueError(f"the candidates and the band must lie on one lattice: {name} is {mask.shape}, "
                             f"the band {None if nir is None else nir.shape}")
    if height is not None and np.shape(height) != shape:
        raise ValueError(f"height is {np.shape(height)}, the candidates' lattice {shape}")
    if shade is not None:
        shade = np.asarray(shade)
        if shade.dtype != bool or shade.shape != shape:
            raise ValueError(f"shade must be a boolean raster on the candidates' lattice {shape} (True: the ground "
                             f"lies in cast shade), got {shade.dtype} {shade.shape}")
    banned = np.zeros(shape, bool) if exclude is None else np.asarray(exclude, bool)
    # Each source is cut into its own pieces. A no-return patch is judged whole; a later source (mapped water)
    # brings only what the earlier ones do not hold, and of that only the cells the band confirms
    union = np.zeros(shape, bool)
    todo = []
    for name, mask in sources.items():
        if name != "lidar_void":
            if nir is None:
                continue  # nothing confirms mapped water without the band: the no-return patches alone, as before
            mask = mask & known & (nir < max_nir)
        mask = mask & ~banned & ~union
        todo.append((name, mask))
        union |= mask
    r_in, r_out = (int(round(v / res)) for v in WATER_RING_M)
    b_in, b_out = (int(round(v / res)) for v in WATER_BLIND_RING_M)
    steps, gap = int(round(reach_m / res)), int(math.ceil(WATER_REACH_GAP_M / res / 2.0))
    near = int(round(WATER_BLIND_NEAR_M / res))
    pad = max(steps + gap, r_out, b_out, near) + 2
    water = np.zeros(shape, bool)
    patches = []
    held = []  # dark patches as narrow as a blind strip: settled when all other water is known

    def take(patch, win, seed, level, reason):
        """The patch is water: with the dark water joined to it when the band judged it (level)."""
        cells, body = patch["cells"], seed
        patch.update(water=True, reason=reason)
        if level is not None and steps > 0:
            dark = known[win] & ~banned[win] & (nir[win] <= min(level + WATER_REACH_NIR, WATER_REACH_MAX_NIR))
            grown, ended = _reach(seed, dark, steps, gap)
            if not ended:
                patch["reach"] = f"none: the dark ground around it does not end within {reach_m:g} m"
            elif grown.sum() > WATER_REACH_AREA * cells:
                patch["reach"] = f"none: the dark ground around it is over {WATER_REACH_AREA:g} times the patch"
            else:
                body = grown
                patch["reach"] = f"{(int(grown.sum()) - cells) * res * res:g} m2 of dark water joined to it"
        patch["water_m2"] = round(int(body.sum()) * res * res, 2)
        water[win] |= body

    for name, mask in todo:
        labels, boxes = _pieces(mask)
        for k, (b0, b1, a0, a1) in enumerate(boxes, start=1):
            r0, r1 = max(b0 - pad, 0), min(b1 + pad, shape[0])
            c0, c1 = max(a0 - pad, 0), min(a1 + pad, shape[1])
            win = (slice(r0, r1), slice(c0, c1))
            seed = labels[win] == k
            cells = int(seed.sum())
            ys, xs = np.nonzero(seed)
            patch = {"source": name, "water": False, "reason": None, "cells": cells, "area_m2": round(cells * res * res, 2),
                     "nir_median": None, "ring_nir_median": None, "paved_share": None, "shade_share": None,
                     "width_m": None, "height_around_m": None, "water_m2": 0.0, "reach": None,
                     "row": int(r0 + np.median(ys)), "col": int(c0 + np.median(xs)), "rows": [b0, b1], "cols": [a0, a1]}
            patches.append(patch)
            if classes is not None:
                patch["paved_share"] = round(float(np.isin(np.asarray(classes)[win][seed], PAVED).mean()), 3)
            if shade is not None:
                patch["shade_share"] = round(float(shade[win][seed].mean()), 3)
            if patch["area_m2"] < min_m2:
                patch["reason"] = f"{patch['area_m2']:g} m2 is under the {min_m2:g} m2 of a body of water"
                continue
            if nir is None or (seed & known[win]).sum() * 2 < cells:
                take(patch, win, seed, None, "no near-infrared band here: water on the candidate's word")
                continue
            level = float(np.median(nir[win][seed & known[win]]))
            patch["nir_median"] = round(level, 1)
            ring = _grow(seed, r_out) & ~_grow(seed, r_in) & known[win] & ~union[win] & ~banned[win]
            around = float(np.median(nir[win][ring])) if ring.sum() >= 8 else None
            patch["ring_nir_median"] = None if around is None else round(around, 1)
            blind = None
            if height is not None and name == "lidar_void":
                # what stands around the patch: the ring's cells that are no patch of this source themselves
                beside = _grow(seed, b_out) & ~_grow(seed, b_in) & ~mask[win]
                tall = np.nan_to_num(np.asarray(height)[win][beside].astype(np.float32), nan=0.0)
                stands = float(np.percentile(tall, WATER_BLIND_PERCENTILE)) if tall.size else 0.0
                width = _inner_width(seed) * res
                patch.update(width_m=round(width, 2), height_around_m=round(stands, 1))
                if width < WATER_BLIND_RATIO * stands:
                    blind = (width, stands)
            if level >= max_nir:
                patch["reason"] = f"near-infrared {level:.0f} is not dark (water is under {max_nir:g})"
                continue
            paved = (patch["paved_share"] or 0.0) > 0.5
            if paved and shade is not None:
                if patch["shade_share"] > WATER_PAVED_SHADE:
                    patch["reason"] = f"on pavement and {patch['shade_share']:.0%} of it in cast shade: shade, not water"
                    continue
            elif paved and not (around is not None and level < WATER_PAVED_CONTRAST * around):
                patch["reason"] = ("on pavement and not dark enough against the ground around it (near-infrared "
                                   f"{level:.0f} against {'?' if around is None else format(around, '.0f')}; water is "
                                   f"under {WATER_PAVED_CONTRAST:g} of it): shade, not water")
                continue
            if blind is not None:
                patch["reason"] = (f"{blind[0]:g} m wide beside something {blind[1]:.0f} m tall, which hides "
                                   f"{WATER_BLIND_RATIO * blind[1]:.1f} m from the scanner: its blind strip, not water")
                held.append((patch, win, seed, level, blind))
                continue
            take(patch, win, seed, level, f"near-infrared {level:.0f} is dark")
    # A narrow patch beside water that is confirmed is a stretch of that water. A chain holds through its links,
    # so the held patches are gone through until none of them finds water beside it
    found = True
    while held and found:
        found = False
        for item in list(held):
            patch, win, seed, level, blind = item
            if (_grow(seed, near) & water[win]).any():
                take(patch, win, seed, level,
                     f"near-infrared {level:.0f} is dark; as narrow as a blind strip ({blind[0]:g} m beside "
                     f"{blind[1]:.0f} m), but water goes on within {WATER_BLIND_NEAR_M:g} m")
                held.remove(item)
                found = True
    return water, patches


def water_polygons(water: np.ndarray, origin, *, res: float = RES_M) -> list:
    """The water raster's 8-connected pieces as shapely polygons in local
    meters (holes kept), outlines along the lattice's cells: what the lawn
    step takes as `water`, and what scripts/05_build_scene.py lidar_voids
    returns beside its raster. origin is (west edge, north edge)."""
    from rasterio.features import shapes
    from rasterio.transform import Affine
    from shapely.geometry import shape

    water = np.asarray(water, bool)
    if not water.any():
        return []
    transform = Affine(res, 0.0, float(origin[0]), 0.0, -res, float(origin[1]))
    return [shape(g) for g, v in shapes(water.astype(np.uint8), mask=water, transform=transform, connectivity=8) if v == 1]


# ---------------------------------------------------------------- the file of water bodies


def water_bodies(water: np.ndarray, origin, frame, *, res: float = RES_M, nir: np.ndarray | None = None,
                 candidates=None) -> dict:
    """The confirmed water (confirm_water's raster) as a GeoJSON
    FeatureCollection of polygons in longitude/latitude (the pipeline's
    working frame, through `frame`, the area's projection.LocalFrame): what
    scripts/05_build_scene.py writes to data/processed/<area>_water_bodies
    .geojson and the water repaint reads (waterpaint.water_bodies_geometry).

    One feature per body; parts less than WATER_REACH_GAP_M apart (the two
    sides of a clarifier's bridge) are one body, a MultiPolygon. Properties:
    "source" ("lidar_void" when a no-return patch is part of the body, else
    "landcover"; `candidates` as handed to confirm_water says which),
    "area_m2", "nir_median" (None without `nir`). origin is (west edge,
    north edge) of the lattice in local meters. The outlines follow the
    lattice's cells.

    Every polygon written is a valid one: a body's cells that touch at a
    corner only are polygons of their own in its MultiPolygon (traced as
    one, the ring would cross itself at the corner: 12 of Media's 34 bodies
    were such, and a reader without a repair of its own would have dropped
    them)."""
    from rasterio.features import shapes
    from shapely.geometry import shape

    water = np.asarray(water, bool)
    features = []
    void = None
    if isinstance(candidates, dict):
        void = np.asarray(candidates["lidar_void"], bool) if "lidar_void" in candidates else np.zeros(water.shape, bool)
    gap = int(math.ceil(WATER_REACH_GAP_M / res / 2.0))
    labels, boxes = _pieces(_grow(water, gap))
    for k, (r0, r1, c0, c1) in enumerate(boxes, start=1):
        win = (slice(r0, r1), slice(c0, c1))
        body = water[win] & (labels[win] == k)
        cells = int(body.sum())
        if not cells:
            continue
        # cells that share an edge make one polygon (connectivity 4): each outline is then a simple ring
        parts = [shape(g) for g, v in shapes(body.astype(np.uint8), mask=body, connectivity=4) if v == 1]

        def lonlat(ring):
            e = origin[0] + (np.asarray(ring)[:, 0] + c0) * res
            n = origin[1] - (np.asarray(ring)[:, 1] + r0) * res
            lon, lat = frame.to_wgs84(e, n)
            return [[round(float(x), 7), round(float(y), 7)] for x, y in zip(lon, lat)]

        polygons = [[lonlat(p.exterior.coords), *[lonlat(h.coords) for h in p.interiors]] for p in parts]
        geometry = ({"type": "Polygon", "coordinates": polygons[0]} if len(polygons) == 1
                    else {"type": "MultiPolygon", "coordinates": polygons})
        if not shape(geometry).is_valid:  # not seen; a file with a polygon no reader can take is worse than none
            raise ValueError(f"the water body at rows {r0} to {r1}, columns {c0} to {c1} gives no valid polygon")
        source = "lidar_void" if void is None or (void[win] & body).any() else "landcover"
        level = None if nir is None else round(float(np.median(np.asarray(nir)[win][body])), 1)
        features.append({"type": "Feature", "geometry": geometry,
                         "properties": {"source": source, "area_m2": round(cells * res * res, 1), "nir_median": level}})
    return {"type": "FeatureCollection", "features": features}


# ---------------------------------------------------------------- the paint


def _box_max(a: np.ndarray, r: int) -> np.ndarray:
    """The largest value in the (2r + 1) square around every cell of a
    raster without negative values (beyond the rim: nothing)."""
    out = np.array(a)
    for axis in (0, 1):
        src = out.copy()
        for d in range(1, max(int(r), 0) + 1):
            ahead, behind = [slice(None)] * 2, [slice(None)] * 2
            ahead[axis], behind[axis] = slice(d, None), slice(None, -d)
            np.maximum(out[tuple(behind)], src[tuple(ahead)], out=out[tuple(behind)])
            np.maximum(out[tuple(ahead)], src[tuple(behind)], out=out[tuple(ahead)])
    return out


def _edge_weight(mask: np.ndarray, r: int) -> np.ndarray:
    """float32: 0 outside the mask and on its outline, rising to 1 r cells
    inside, and to 1 along the centre line of water narrower than that.

    A water cell's fullness is the number of water cells in the (2r + 1)
    square around it; its weight is twice its fullness over that of the
    fullest water cell within r cells of it, less one. In water wider than
    the square the fullest cell has the whole square, which gives the edge
    its width: 0 on a straight outline, 1 from r cells in. In a stream
    narrower than that the fullest cell is the one on the centre line, so
    the stream takes the full colour there: across its whole width when
    every cell sees both banks (up to r + 1 cells wide: 1.5 m), with banks
    that fade from there up. (Against the whole square always, a stream of
    1.5 m took no paint and one of 2 m three fifths of it at its centre:
    the review of Nov. 24, R-bands-tone-04.) Along a smooth outline wide
    water gets the weights it had; its spurs and bays narrower than the
    edge take more paint than they did (on Media 2 to 11 % of a wide
    body's pixels change, its median colour does not)."""
    mask = np.asarray(mask, bool)
    if r <= 0:
        return mask.astype(np.float32)
    fullness = _box_count(mask, r) * mask
    fullest = np.maximum(_box_max(fullness, r), 1)
    return np.clip(2.0 * fullness / fullest - 1.0, 0.0, 1.0).astype(np.float32)


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """The sum over the (2r + 1) square around every cell (beyond the rim:
    nothing), float64."""
    k = 2 * r + 1
    c = np.cumsum(np.pad(np.asarray(a, np.float64), ((r + 1, r), (0, 0))), axis=0)
    a = c[k:] - c[:-k]
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r))), axis=1)
    return c[:, k:] - c[:, :-k]


def paint_water(rgb: np.ndarray, grid, water: np.ndarray, origin, *, res: float = RES_M, color=None,
                texture: float = WATER_TEXTURE, edge_m: float = WATER_EDGE_M, valid: np.ndarray | None = None,
                in_place: bool = False, block_px: int = 2048):
    """(photo, report): the photo with its open water in a water colour.

    rgb       (grid.height, grid.width, 3) uint8 on `grid`, a
              photogrid.MosaicGrid: the photo after its other steps (the
              colour is a final one; the tone step would take its blue out)
    water     boolean on the LiDAR lattice (confirm_water); origin: (west
              edge, north edge) of that lattice in local meters; res: its
              cell size
    color     the water's colour; default the repaint's
              (waterpaint.WATER_STYLE["base"], a muted blue-grey), so the
              render already shows what the repaint will paint
    texture   how much of the photo's own variation stays: a pixel is up
              to this much lighter or darker than the colour, as the photo
              is lighter or darker there than the water around it (ripples,
              a float line, algae: a hint of them, in the water's colour).
              0 paints flat
    edge_m    the paint fades in over this far inside the water's outline,
              so the bank keeps its own pixels and no hard line is drawn;
              water narrower than twice that is in the full colour along
              its centre line and fades toward its banks (_edge_weight)
    valid     where the photo holds a picture; other pixels stay
    in_place  write into `rgb` instead of a copy

    No pixel outside `water` changes. With nothing to paint `rgb` itself
    comes back. The report: "pixels" (changed), "color", "texture",
    "edge_m". A pixel's value depends on its place and on the photo within
    WATER_TEXTURE_BOX_PX of it, so blocks give the whole photo's values; a
    window of the photo does too, except where water lies within that
    distance of the window's own edge."""
    from . import waterpaint
    from .photogrid import sample

    rgb, water = np.asarray(rgb), np.asarray(water, bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or rgb.shape[:2] != grid.shape:
        raise ValueError(f"rgb must be (grid.height, grid.width, 3) uint8, got {rgb.dtype} {rgb.shape} for {grid!r}")
    if valid is not None and np.asarray(valid).shape != grid.shape:
        raise ValueError(f"valid is {np.asarray(valid).shape}, the photo is {grid.shape}")
    color = np.asarray(waterpaint.WATER_STYLE["base"] if color is None else color, np.float32)
    report = {"pixels": 0, "color": [float(v) if float(v) != int(v) else int(v) for v in color],
              "texture": float(texture), "edge_m": float(edge_m)}
    if not water.any():
        return rgb, report
    r = int(round(float(edge_m) / res))
    half = WATER_TEXTURE_BOX_PX // 2
    weights = np.asarray(LUMA, np.float32)
    painted = []  # (where, pixels) of every block that changes: written at the end, so every block reads the photo as it was
    rows, cols = water.shape
    for window, core in grid.blocks(int(block_px), margin=half):
        # the lattice cells this window's pixels can read, with room for the edge: a cell's weight reads the
        # fullness of the cells within r of it, and their fullness the water within r of them
        e0, n0, e1, n1 = window.bounds_local()
        c0 = max(int(math.floor((e0 - origin[0]) / res)) - 2 * r - 2, 0)
        c1 = min(int(math.ceil((e1 - origin[0]) / res)) + 2 * r + 2, cols)
        r0 = max(int(math.floor((origin[1] - n1) / res)) - 2 * r - 2, 0)
        r1 = min(int(math.ceil((origin[1] - n0) / res)) + 2 * r + 2, rows)
        if c0 >= c1 or r0 >= r1 or not water[r0:r1, c0:c1].any():
            continue
        part = water[r0:r1, c0:c1]
        e, n = window.centers_local()
        x, y = (e - (origin[0] + c0 * res)) / res, ((origin[1] - r0 * res) - n) / res
        inside = sample(part, x, y, "nearest", fill=False)
        wsl = window.slices_in(grid)
        if valid is not None:
            inside &= np.asarray(valid)[wsl]
        if not inside.any():
            continue
        weight = sample(_edge_weight(part, r), x, y, "bilinear", fill=0.0) * inside
        src = rgb[wsl]
        paint = np.broadcast_to(color, src.shape).astype(np.float32)
        if texture > 0:
            lum = src @ weights
            count = _box_sum(inside, half)
            with np.errstate(invalid="ignore", divide="ignore"):
                around = np.where(count > 0, _box_sum(lum * inside, half) / count, 1.0)
                ratio = np.where(around > 0, lum / around, 1.0)
            paint = paint * np.clip(ratio, 1.0 - texture, 1.0 + texture).astype(np.float32)[..., None]
        block = np.clip(np.rint(src + weight[..., None] * (paint - src)), 0, 255).astype(np.uint8)
        keep = core.slices_in(window)
        block, src = block[keep], src[keep]
        changed = int((block != src).any(axis=2).sum())
        if changed:
            painted.append((core.slices_in(grid), block))
            report["pixels"] += changed
    if not painted:
        return rgb, report
    out = rgb if in_place else rgb.copy()
    for where, block in painted:
        out[where] = block
    return out, report
