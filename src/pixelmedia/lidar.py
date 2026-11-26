"""Building shapes from airborne LiDAR.

The footprint layer gives each building one outline and one height, so towers,
spires, domes and stadium bowls render as flat boxes. LiDAR measures the real
surface. This module turns it into "stepped parts": each footprint is split
into height tiers, and each tier is extruded as its own box. The renderer and
alignment check need no changes (parts use the same {"h", "polys"} format as
whole buildings), and stepped forms suit pixel art: towers become tiers,
domes terraces, stadiums tiered stands around an open field.

Sources (pixelmedia.lidar_tiles lists the collections):
- Media: USGS 3DEP project PA_17County_D24, flown Dec. 13, 2024 (leaf-off),
  the PASDA copy in LAZ. Coordinates are NAD83(2011) / Pennsylvania South in
  US survey feet (EPSG:6565), heights NAVD88 (Geoid18) in US survey feet;
  every file says so in a CRS record, and the CRS and units are read from
  it (las_georef). About 20 returns per m² over Media's 16 tiles, up to
  7 per pulse.
- Philadelphia: PASDA dataset 7154, 2022 classified LAS (flown March 29,
  2022, leaf-off). Same CRS and units, but the files carry no CRS record, so
  LAS_CRS and US_FT_TO_M are assigned to any file without one.
Neither has a "building" class: buildings and trees are both class 1, so
footprints are what separate them.

Coordinates enter the pipeline's frame by projection only (pixelmedia.datum):
a file's x/y go to longitude/latitude of its own geographic CRS, NAD83 for
both collections, and from there to local meters.

Grid convention: ndsm[row, col], 0.5 m cells, row 0 at the north edge.
origin = (west edge, north edge) in local meters.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

# What a file without a CRS record is taken to be (the Philadelphia 2022
# tiles): PA State Plane South in US survey feet, heights in US survey feet
LAS_CRS = "EPSG:6565"
US_FT_TO_M = 1200 / 3937  # US survey foot
KEEP_CLASSES = (1, 2, 9, 17)  # unclassified (buildings, trees), ground, water, bridge deck
GROUND_CLASS = 2
# Left out on purpose: the vendor's low and high noise. Any other class that
# turns up in a run is reported, since leaving out a vegetation or building
# class (3-6) would take trees or roofs off the surface
NOISE_CLASSES = (7, 18)
CLASS_NAMES = {0: "never classified", 1: "unclassified", 2: "ground", 3: "low vegetation", 4: "medium vegetation",
               5: "high vegetation", 6: "building", 7: "low noise", 8: "model key point", 9: "water", 10: "rail",
               11: "road surface", 12: "overlap", 13: "wire guard", 14: "wire conductor", 15: "transmission tower",
               16: "wire connector", 17: "bridge deck", 18: "high noise", 19: "overhead structure",
               20: "ignored ground", 21: "snow", 22: "temporal exclusion"}
# Points per read: 5 M points are ~0.5 GB of working arrays
CHUNK_POINTS = 5_000_000
# The grids grid_las can build (see its docstring)
GRID_MEMBERS = ("dsm", "ground", "struct", "low")
MIN_PART_M2 = 6.0  # smaller tier regions merge into their neighbors
MIN_PART_HEIGHT_M = 1.0  # lower parts become open ground (courtyards, stadium fields)
# Part cap: past it, tiers coarsen (x1.5) until the building fits. It stops a
# small building fragmenting into noise, but a fixed 60 flattened stadium
# seating: Franklin Field's upper-deck rows sit ~1-3 m apart, and coarsening
# merged them into a flat roof. Big buildings get one part per PART_AREA_M2
# of built area (cells at least MIN_PART_HEIGHT_M up; 10 x 10 m, ~16
# minimum-size parts' worth, still far from noise), so anything under
# 6,000 m² built keeps 60. Built area, not footprint area: a mostly open
# footprint (Penn's Landing's 4.1 ha plaza site, 87% ground) shouldn't buy
# room for hundreds of specks
MAX_PARTS = 60
PART_AREA_M2 = 100.0
INSET_M = 0.5  # keeps wall-edge returns and overhanging trees out of the footprint
# A footprint with this much ground of its own (Franklin Field: 886 m² under
# its open stands) bases on it (see footprint_base). Large enough that stray
# class-2 returns through skylights or under canopies don't count (most
# buildings have none; ~40 of the ~1,450 atlas LiDAR footprints reach it)
INTERIOR_GROUND_M2 = 500.0
# Stadium seating rows come out as stepped parts, and the faces between them
# are seat risers, not façades (the brick wall tint drew Franklin Field's
# upper deck as brick with windows). A part is a terrace when it is a strip
# narrower than TERRACE_MAX_WIDTH_M (seating rows are ~2-4 m deep; a main
# roof or a tower setback is wider) and it touches a part of the same
# building TERRACE_STEP_MIN_M-TERRACE_STEP_MAX_M taller and one that much
# lower: mid-cascade. Rows climb ~2 m (Franklin Field's upper deck: 14.7,
# 16.6, 18.6, 20.7, 23.5, 25.3 m); 1 m is below the 2 m tier step, and
# office-tower setbacks are bigger (9 m in the test). Open ground below
# doesn't count, so a single step (a parapet, a penthouse ring) never
# qualifies, and the front row and the rim keep their walls
TERRACE_MAX_WIDTH_M = 8.0
TERRACE_STEP_MIN_M = 1.0
TERRACE_STEP_MAX_M = 4.0
# LiDAR structures: ships, cranes and container stacks have no L&I footprint,
# so they drew as flat aerial texture (containers' photographed sides became
# little brick buildings). The class-1 grid sees them. A structure is a
# connected region of class-1 cells outside every footprint, 2.5-90 m above
# its local base, at least STRUCT_MIN_M2, and flat. Median 3x3 roughness
# (std of 0.5 m max-Z cells) separates them from trees: containers 0.02, a
# ship 0.03, rooftops 0.06, tree canopy 1.4-1.9 (Washington Sq.,
# Rittenhouse). Bridges and elevated roads are flat too, but they're class
# 17, which the structure grid leaves out
STRUCT_FOOTPRINT_GAP_M = 1.5  # a building's own edge returns belong to its footprint parts
STRUCT_MIN_HEIGHT_M = 2.5  # above parked cars and fences; a container stack is ~2.6 m per box
STRUCT_MAX_HEIGHT_M = 90.0  # tallest ship superstructures and cranes are well under this; higher is noise
STRUCT_MIN_M2 = 60.0  # one 40 ft container is ~30 m², a bus ~30 m²: single vehicles stay out
STRUCT_MAX_ROUGH = 0.3  # flat objects 0.02-0.06 vs. canopy 1.4-1.9
STRUCT_RING_M = (3.0, 15.0)  # ground ring that sets a region's base
# Tree clusters can pass the roughness test: only flat cells (and one cell
# around them) become candidates, so a canopy leaves a lacy region of locally
# flat patches whose median roughness is low (north_lidar: 0.05-0.23). What
# gives them away is shape. Solidity (area / convex hull area) measured on
# north_lidar regions: trees 0.32 (ring around a dirt field), 0.37 (cemetery
# near Laurel Hill), 0.52 (along an elevated roadway); real objects 0.70 (a
# 2022 construction site), 0.71 (a school with solar panels), 0.83-0.92
# (buildings and a warehouse with no footprint), 0.99 (East Park Reservoir's
# covered tanks). Roughness p75 separates them only thinly (trees 0.19-0.28,
# real up to 0.17)
STRUCT_MIN_SOLIDITY = 0.6
# Coarse ground for picking candidate cells before regions exist: the lowest
# ground return per STRUCT_BLOCK_M block, spread into empty blocks (under a
# big container yard or ship) up to STRUCT_FILL_BLOCKS blocks away. It only
# gates candidates; each region's base is measured again from its own ring
STRUCT_BLOCK_M = 16.0
STRUCT_FILL_BLOCKS = 10
STRUCT_CHUNK_ROWS = 2048  # row strips bound memory on the ~14k x 21k south grid
# The LiDAR was flown in March 2022 and the aerial in 2024; ships leave and
# container stacks move. A structure is kept only if the photo shows
# something there: if PHOTO_SAME_FRAC or more of its pixels are within
# PHOTO_COLOR_TOL (max RGB channel difference) of the median color of the
# ground ring around it, the photo shows only that ground. Calibrated on the
# 2024 aerial: kept regions measured 0.03 (the Navy Yard carrier) and
# 0.18-0.29 (Packer container stacks); regions with nothing there measured
# 0.63 (Packer pavement with a shadow strip), 0.97 (a basin berth whose
# ship had left) and 0.98-1.00 (empty terminal pavement)
PHOTO_COLOR_TOL = 25
PHOTO_SAME_FRAC = 0.5
# Over water, a region that is one color is open water even if a pier or
# deck in the ring shifts the ring's median (the vanished ship's berth read
# 0.95 one color vs. 0.71 for the carrier). On land a single color isn't
# enough, since a plain roof is one color too. Also the rule with no ring
PHOTO_UNIFORM_FRAC = 0.9

# Only stadiums get terraces: a pitched roof drawn in 2 m tiers looks just
# like a seating cascade (163 ordinary buildings matched), but stands wrap a
# field. A footprint is a stadium when the open area inside its convex hull
# (holes included) has one piece of at least FIELD_MIN_M2: a football field
# alone is ~5,350 m², while rowhouse and campus courtyards are far smaller.
# FIELD_CLEAN_M erodes and regrows that area so slivers between wings and
# along a jagged outline don't join up into one big piece
FIELD_MIN_M2 = 5000.0
FIELD_CLEAN_M = 2.0
# Wrapping open ground isn't enough on its own: Penn's Quadrangle wraps
# lawns over 5,000 m² and two of its pitched-roof strips read as rows. A
# seating bowl has dozens of rows (Franklin Field 30-32, the Linc 42, CBP
# 34); the Quad has 2, and the Rivers Casino garage (1001-99 N Delaware Ave)
# and the Art Museum's stepped wings 12 each
MIN_STAND_ROWS = 20
TERRACE_TOUCH_M = 0.6  # about one grid cell: adjacent parts' simplified edges don't meet exactly
# Buildings within the area's bbox plus this margin get LiDAR shapes; farther
# out they keep their single footprint height (keeps downloads to the tiles
# around each spot; the shape test is about what's at the center). Configs
# with {"lidar": {"region": "render"}} cover everything their frames show
# instead (lidar_region_local)
LIDAR_MARGIN_M = 100.0
RES_M = 0.5
# Cells more than this above the footprint's L&I height are treated as noise.
# The files hold clusters of class-1 returns floating far above roofs (e.g.
# ~1,200 points 80-110 m above the Ritz-Carlton residences, all from one
# flight line), which the vendor's noise classes (7, 18) missed
CEILING_TOL_M = 3.0
# Small clusters of stray returns also sit under the ceiling: when one
# element sets it (City Hall's record is 170 m, and ~20 m² clusters at 150 m
# on its ~50 m wings rendered as needle spires), when there is no record
# (545892 by the Cathedral Basilica: 7 m² clusters at 160-180 m on a 74 m
# roof), and when the noise set the record itself (L&I's max_hgt is the
# highest LiDAR return: 226-30 N 2nd St, a 62 m record on an 18 m roof with
# no tower or shadow in the 2024 aerial). So max_hgt never exempts a
# spike. A region smaller than SPIKE_MAX_M2 is flattened into its
# surroundings when it rises more than max(SPIKE_MIN_JUMP_M, SPIKE_RATIO x
# the tallest neighboring region) above them, i.e. it more than doubles
# everything next to it, unless its height is within CONFIRM_TOL_M of the
# City's typical height (approx_hgt). max_hgt is the highest return, so noise
# sets it; approx_hgt is the typical height, which noise doesn't move. Every
# confirmed noise case sits far above it (N 2nd St 18 m vs 62; City Hall's
# wings 52 vs 145; 1412 Chestnut 25 vs 95), and the real cases match it
# (the Linc's canopy 55 vs 53-55.5; 1224 Chestnut 41 vs 41.5, a 25 m²
# section over 17 m roofs). Real steeples taper (Independence Hall climbs
# continuously from its tower body to ~42 m), so each step up is small and
# none trips this; William Penn rises ~17 m over the tower top, under the
# 20 m floor. The size cap leaves real towers alone (an 8 x 8 m tower is
# 64 m²) and keeps big footprints fast; the 20 m floor leaves rooftop
# penthouses alone; comparing with the tallest neighboring region, not a
# typical one, keeps a tower's own tier pieces beside the tower body (City
# Hall's 103 m piece next to its 120 m body)
SPIKE_MAX_M2 = 40.0
SPIKE_MIN_JUMP_M = 20.0
SPIKE_RATIO = 1.0
SPIKE_RING_M = 1.0  # width of the ring that samples the surroundings
# Cells within CONFIRM_TOL_M of the City height record are "confirmed": the
# record says something that tall is there (William Penn's statue, ~2 x 2 m
# at 167 m, under City Hall's 170 m record). Confirmed clusters the median
# filter and speck merge would erase are kept down to MIN_CONFIRMED_M2
# (cells flattened as spikes are never confirmed)
CONFIRM_TOL_M = 5.0
MIN_CONFIRMED_M2 = 2.0
CONFIRM_LOST_M = 2.0  # how far below its measured height a confirmed cell may render (the minimum tier step)
_CONFIRMED_LABEL = 1 << 20  # tier label for a rescued element: one region, never a normal tier


def lidar_region_local(cfg):
    """(LocalFrame, shapely box in local meters) where buildings get LiDAR
    shapes: the extent of the area's height grid, and of its tile download.

    Default ({"lidar": {"region": "bbox"}} or no key): the area's bbox plus
    LIDAR_MARGIN_M. Buildings the frames show beyond it keep the footprint
    layer's single height.

    {"lidar": {"region": "render"}}: the bounds of the ground the kept frames
    show (projection.render_ground_polygon, which includes a 50 m margin), so
    every building in view gets a shape. Media needs this: its footprints
    carry no measured height to fall back on. The box is the polygon's
    bounding box, so its corners hold ground no frame shows."""
    from shapely.geometry import box

    from .projection import local_frame

    fr = local_frame(cfg)
    mode = (cfg.get("lidar") or {}).get("region") or "bbox"
    if mode == "render":
        import shapely

        from .projection import render_ground_polygon

        ground = shapely.transform(render_ground_polygon(cfg),
                                   lambda c: np.column_stack(fr.to_local(c[:, 0], c[:, 1])))
        return fr, box(*ground.bounds)
    if mode != "bbox":
        raise ValueError(f"{cfg.get('name')}: lidar.region must be 'bbox' or 'render', not {mode!r}")
    w, s, e, n = cfg["bbox_wgs84"]
    ee, nn = fr.to_local([w, e], [s, n])
    m = LIDAR_MARGIN_M
    return fr, box(ee[0] - m, nn[0] - m, ee[1] + m, nn[1] + m)


def tier_step(max_height_m: float) -> float:
    """Tier spacing: 2 m for ordinary buildings, 6% of height for tall ones,
    so a 150 m tower gets ~17 tiers rather than 75."""
    return max(2.0, 0.06 * max_height_m)


def _transform(origin, res):
    from rasterio.transform import Affine

    return Affine(res, 0, origin[0], 0, -res, origin[1])


def _median3(a: np.ndarray) -> np.ndarray:
    """3x3 nan-median (scipy isn't a dependency)."""
    p = np.pad(a, 1, constant_values=np.nan)
    stack = np.stack([p[i : i + a.shape[0], j : j + a.shape[1]] for i in range(3) for j in range(3)])
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(stack, axis=0)


def _flatten_spikes(h, tiers, mask, win_origin, res, typical=None):
    """Flatten small regions far above everything around them (see SPIKE_*).
    Edits h in place; returns [(region height, surroundings height, area m²,
    (x, y))] for each flattened region. A region within CONFIRM_TOL_M of
    `typical` (the City's approx_hgt, m above base) is the building itself
    and stays. max_hgt plays no part: it is the highest LiDAR return, so it
    can be set by the very noise being removed."""
    from rasterio.features import rasterize, shapes
    from shapely.geometry import shape as to_shape

    tf = _transform(win_origin, res)
    regions = [to_shape(g) for g, _ in shapes(tiers, mask=mask & (tiers > 0), transform=tf, connectivity=8)]
    small = [i for i, p in enumerate(regions) if p.area < SPIKE_MAX_M2]
    if not small:
        return []
    # "Surroundings" = the tallest neighboring region, by each region's
    # median. Not the tallest ring cell: stray returns come in clouds, and
    # the speck merge folds the cloud's outliers into the roof region
    # without lowering their heights, so a cell max would read ~150 m on
    # City Hall's 45 m wing
    labels = rasterize([(p, i + 1) for i, p in enumerate(regions)], out_shape=h.shape, transform=tf, fill=0,
                       dtype="int32")
    labels = np.where(mask, labels, 0)
    medians = _region_medians(labels, h)
    flattened = []
    pad = int(np.ceil(SPIKE_RING_M / res)) + 1
    for i in small:
        poly = regions[i]
        # Small window around the region, so cost scales with the region,
        # not the footprint
        minx, miny, maxx, maxy = poly.bounds
        c0 = max(int(round((minx - win_origin[0]) / res)) - pad, 0)
        c1 = min(int(round((maxx - win_origin[0]) / res)) + pad, h.shape[1])
        r0 = max(int(round((win_origin[1] - maxy) / res)) - pad, 0)
        r1 = min(int(round((win_origin[1] - miny) / res)) + pad, h.shape[0])
        sub_lab = labels[r0:r1, c0:c1]
        sub_h = h[r0:r1, c0:c1]  # view: edits land in h
        inside = sub_lab == i + 1
        sub_tf = _transform((win_origin[0] + c0 * res, win_origin[1] - r0 * res), res)
        ring = rasterize([(poly.buffer(SPIKE_RING_M), 1)], out_shape=sub_lab.shape, transform=sub_tf, fill=0,
                         dtype="uint8").astype(bool)
        ring &= mask[r0:r1, c0:c1] & ~inside
        if i + 1 not in medians or not ring.any():
            continue
        around = [medians[k] for k in np.unique(sub_lab[ring]) if k > 0 and k in medians]
        low = ring & (sub_lab == 0)  # open ground or below the first tier
        if low.any():
            around.append(float(np.median(sub_h[low])))
        region_h, ring_max = medians[i + 1], max(around)
        if typical is not None and abs(region_h - typical) <= CONFIRM_TOL_M:
            continue
        if region_h - ring_max > max(SPIKE_MIN_JUMP_M, SPIKE_RATIO * ring_max):
            sub_h[inside] = np.float32(np.median(sub_h[ring]))
            c = poly.centroid
            flattened.append((region_h, ring_max, poly.area, (c.x, c.y)))
    return flattened


def _region_medians(labels, h):
    """{label: median of h over its cells} for labels > 0, in one sort
    (a loop of label == k masks is slow on stadium-sized windows)."""
    sel = labels > 0
    lab, vals = labels[sel], h[sel]
    order = np.lexsort((vals, lab))
    lab, vals = lab[order], vals[order]
    keys, starts = np.unique(lab, return_index=True)
    ends = np.append(starts[1:], len(lab))
    out = {}
    for k, a, b in zip(keys, starts, ends):
        n = b - a
        out[int(k)] = float(vals[a + n // 2]) if n % 2 else float((vals[a + n // 2 - 1] + vals[a + n // 2]) / 2)
    return out


def building_parts(footprint, ndsm: np.ndarray, origin, res: float, max_parts: int = MAX_PARTS,
                   base: float = 0.0, ceiling: float | None = None, typical: float | None = None):
    """Split one footprint (shapely, local meters) into stepped parts.
    `max_parts` is raised to one part per PART_AREA_M2 of built area.

    ndsm: surface heights on the grid described by origin/res; `base` is
    subtracted, so pass a DSM with the building's base elevation, or heights
    already above the base with base=0. `ceiling` (m above base, usually the
    footprint's L&I max_hgt) drops cells more than CEILING_TOL_M above it as
    noise and refills them from their neighbors, and keeps a small element
    that reaches it (CONFIRM_TOL_M). Small spikes far above their roof are
    flattened with or without a record (SPIKE_*), except a region within
    CONFIRM_TOL_M of `typical` (m above base, the footprint's L&I
    approx_hgt). Set PM_LIDAR_LOG=1 to print flattened spikes to stderr. Returns [{"h": float, "polys": [[exterior, *holes], ...]}],
    or None when the grid has no data inside the footprint (the caller then
    falls back to the footprint's single height).
    """
    from rasterio.features import rasterize, shapes, sieve
    from shapely.geometry import shape as to_shape

    inner = footprint.buffer(-INSET_M)
    if inner.is_empty:
        inner = footprint
    # Grid window around the footprint, one cell of padding
    minx, miny, maxx, maxy = footprint.bounds
    c0 = max(int((minx - origin[0]) / res) - 1, 0)
    c1 = min(int((maxx - origin[0]) / res) + 2, ndsm.shape[1])
    r0 = max(int((origin[1] - maxy) / res) - 1, 0)
    r1 = min(int((origin[1] - miny) / res) + 2, ndsm.shape[0])
    if c1 <= c0 or r1 <= r0:
        return None
    win_origin = (origin[0] + c0 * res, origin[1] - r0 * res)
    tf = _transform(win_origin, res)
    h = ndsm[r0:r1, c0:c1].astype(np.float32) - np.float32(base)
    mask = rasterize([(inner, 1)], out_shape=h.shape, transform=tf, fill=0, dtype="uint8").astype(bool)
    if not mask.any() or np.isnan(h[mask]).all():
        return None
    if ceiling is not None:
        noise = mask & (h > ceiling + CEILING_TOL_M)
        h[noise] = np.nan
        # Grow the surrounding roof inward until the noise cells are filled
        # (a cluster can be dozens of cells across, more than one 3x3 pass)
        for _ in range(200):
            gap = noise & np.isnan(h)
            if not gap.any():
                break
            h[gap] = _median3(np.where(mask, h, np.nan))[gap]
        confirmed = mask & ~np.isnan(h) & (h >= ceiling - CONFIRM_TOL_M)
    else:
        confirmed = np.zeros_like(mask)
    h_raw = np.nan_to_num(h)  # pre-median heights, for confirmed cells

    h = _median3(np.where(mask, h, np.nan))
    h = np.where(mask & np.isnan(h), 0.0, h)
    min_cells = int(np.ceil(MIN_PART_M2 / (res * res)))
    flat = np.zeros_like(mask)  # cells flattened as spikes, never "confirmed"

    def tiered(step):
        t = np.where(mask, np.round(np.nan_to_num(h) / step), 0).astype(np.int32)
        # Merge small regions (specks, antennas, stray returns) into neighbors
        return np.where(mask, sieve(t, size=min_cells, connectivity=8, mask=mask), 0).astype(np.int32)

    def drop_spikes(tiers, step=None):
        """Flatten spikes among the regions these tiers form; if any went,
        re-tier at `step` (when given). The rule must see the regions that
        become parts: a cloud whose heights straddle tier boundaries splits
        into pieces under
        MIN_PART_M2, the merge folds each into the roof (labels only, the
        heights stay), and at a coarser step after MAX_PARTS the same cells
        land in one tier and come back as one part. That's how City Hall's
        west-wing cluster survived on the downtown grid's cell alignment."""
        before = h.copy()
        flattened = _flatten_spikes(h, tiers, mask, win_origin, res, typical)
        if not flattened:
            return tiers
        flat[:] |= h != before
        if os.environ.get("PM_LIDAR_LOG") == "1":
            c = footprint.centroid
            for region_h, ring_max, area, (x, y) in flattened:
                print(f"lidar spike flattened: footprint ({c.x:.1f}, {c.y:.1f}) region {region_h:.1f} m "
                      f"surroundings {ring_max:.1f} m area {area:.1f} m² at ({x:.1f}, {y:.1f})", file=sys.stderr)
        return tiered(step) if step else tiers

    # A first pass before hmax and the tier step are set, so a spike can't
    # inflate either; the tier loop below repeats it at each step
    drop_spikes(tiered(tier_step(float(np.nanpercentile(h[mask], 99.5)))))
    hmax = float(np.nanpercentile(h[mask], 99.5))  # robust to stray spikes
    step = tier_step(hmax)
    min_confirmed_cells = int(np.ceil(MIN_CONFIRMED_M2 / (res * res)))

    def regions_of(tiers, hfill):
        """[(polygon, label)] and {index + 1: median height of its own cells}.
        Each region gets the median measured height of its own cells, not
        its tier's: two blocks at 140 and 148 m in one 12 m tier stay 140
        and 148, and a 15 m base under a 150 m tower stays 15 m."""
        regions = [(to_shape(g), int(v)) for g, v in shapes(tiers, mask=mask & (tiers > 0), transform=tf,
                                                              connectivity=8)]
        if not regions:
            return regions, np.zeros(h.shape, np.int32), {}
        labels = rasterize([(g, i + 1) for i, (g, _) in enumerate(regions)], out_shape=h.shape, transform=tf,
                           fill=0, dtype="int32")
        labels = np.where(mask, labels, 0)
        return regions, labels, _region_medians(labels, hfill)

    # A flattened spike's cells may sit within CONFIRM_TOL_M of the record
    # (when the spike itself set it); they must not come back as an element
    confirmed &= ~flat
    # Built area only: open ground (fields, plazas) never becomes parts
    built_m2 = float((mask & (np.nan_to_num(h) >= MIN_PART_HEIGHT_M)).sum()) * res * res
    max_parts = max(max_parts, int(built_m2 / PART_AREA_M2))
    while True:
        tiers = drop_spikes(tiered(step), step)
        confirmed &= ~flat
        hfill = np.nan_to_num(h)
        regions, labels, medians = regions_of(tiers, hfill)
        kept = None
        if confirmed.any():
            # The record is one number: it confirms the building's tallest
            # element (City Hall's statue of William Penn, 167 m cells
            # diluted into a 163 m region, or erased outright by the median
            # and speck merge). If the cluster holding the highest confirmed
            # cell would render more than CONFIRM_LOST_M below its measured
            # height, it becomes its own part. Only that one cluster: rooftop
            # mechanicals near the record are what it measured on ordinary
            # buildings, and rescuing them all brings back the clutter the
            # merge removes. Lone lost cells (a tower's corners, rounded off
            # by the median) are too small to count, so a record doesn't
            # change shapes that already survive
            lookup = np.zeros(len(regions) + 1, np.float32)
            for k, v in medians.items():
                lookup[k] = v
            lost = (confirmed & (h_raw - lookup[labels] > CONFIRM_LOST_M)).astype(np.uint8)
            clusters = [to_shape(g) for g, _ in shapes(lost, mask=lost.astype(bool), transform=tf, connectivity=8)]
            clusters = [g for g in clusters if g.area >= min_confirmed_cells * res * res]
            rendered = lookup[labels]
            best, best_h = None, -np.inf
            for g in clusters:
                cells = rasterize([(g, 1)], out_shape=h.shape, transform=tf, fill=0,
                                  dtype="uint8").astype(bool) & lost.astype(bool)
                ring = rasterize([(g.buffer(SPIKE_RING_M), 1)], out_shape=h.shape, transform=tf, fill=0,
                                 dtype="uint8").astype(bool) & mask & ~cells
                if not cells.any() or not ring.any():
                    continue
                # A real element stands on something tall (the statue on the
                # tower top); a cluster that more than doubles everything
                # around it is spike-shaped, e.g. a stray-return cloud at
                # 165-173 m over City Hall's 45 m south wing, just under its
                # record, and is not rescued
                top, around = float(h_raw[cells].max()), float(rendered[ring].max())
                if float(np.median(h_raw[cells])) - around > max(SPIKE_MIN_JUMP_M, SPIKE_RATIO * around):
                    continue
                if top > best_h:
                    best, best_h = cells, top
            if best is not None:
                # Re-merge what's left of the region the cluster came out of,
                # so a remnant under MIN_PART_M2 joins its neighbor instead of
                # being dropped (which would leave a hole in the roof)
                rest = mask & ~best
                tiers = np.where(rest, sieve(np.where(rest, tiers, 0).astype(np.int32), size=min_cells,
                                             connectivity=8, mask=rest), 0)
                tiers = np.where(best, _CONFIRMED_LABEL, tiers).astype(np.int32)
                hfill = np.where(best, h_raw, hfill)
                regions, labels, medians = regions_of(tiers, hfill)
                kept = (float(np.median(h_raw[best])), float(best.sum() * res * res))
        parts = []
        for i, (geom, val) in sorted(enumerate(regions), key=lambda t: t[1][1]):
            if i + 1 not in medians:
                continue
            height = medians[i + 1]
            if height < MIN_PART_HEIGHT_M:
                continue
            min_area = MIN_CONFIRMED_M2 if val >= _CONFIRMED_LABEL else MIN_PART_M2
            merged = geom.simplify(0.3 * res / 0.5).buffer(0)
            polys = [merged] if merged.geom_type == "Polygon" else list(getattr(merged, "geoms", []))
            for p in polys:
                if p.geom_type != "Polygon" or p.area < min_area:
                    continue
                rings = [np.round(np.asarray(p.exterior.coords)[:-1], 2).tolist()]
                rings += [np.round(np.asarray(r.coords)[:-1], 2).tolist() for r in p.interiors]
                # A rescued element is backed by the City record, so the
                # percentile cap (meant for stray returns) doesn't apply
                cap = np.inf if val >= _CONFIRMED_LABEL else hmax
                parts.append({"h": round(float(min(height, cap)), 2), "polys": [rings]})
        if len(parts) <= max_parts:
            if kept and os.environ.get("PM_LIDAR_LOG") == "1":
                c = footprint.centroid
                print(f"lidar confirmed element kept: footprint ({c.x:.1f}, {c.y:.1f}) {kept[0]:.1f} m, "
                      f"{kept[1]:.1f} m²", file=sys.stderr)
            return parts
        step *= 1.5  # too many parts: coarser tiers



def _strip_width(g) -> float:
    """Short side of the rectangle with the same area and perimeter. Exact
    for rectangles, and it follows a curved strip: a horseshoe of seats at
    Franklin Field is ~3 m deep but its minimum rotated rectangle is 122 m
    across. Compact shapes (no such rectangle) count as wide."""
    half, area = g.length / 2, g.area
    disc = half * half - 4 * area
    return (half - np.sqrt(disc)) / 2 if disc > 0 else float(np.sqrt(area))


def encloses_field(footprint) -> bool:
    """Whether a footprint (shapely, local meters) wraps a playing field:
    one open piece of at least FIELD_MIN_M2 inside its convex hull. The hull
    closes a horseshoe open at one end (Franklin Field); a fully enclosed
    field is a hole, which the hull difference includes too."""
    open_area = footprint.convex_hull.difference(footprint)
    open_area = open_area.buffer(-FIELD_CLEAN_M).buffer(FIELD_CLEAN_M)
    pieces = getattr(open_area, "geoms", [open_area])
    return any(g.area >= FIELD_MIN_M2 for g in pieces)

def stand_terraces(footprint, parts) -> set[int]:
    """terrace_parts for a stadium's stands: only when the footprint wraps a
    field (encloses_field) and has at least MIN_STAND_ROWS terraces; else
    no terraces, so stepped roofs elsewhere keep their wall color."""
    if not encloses_field(footprint):
        return set()
    terraces = terrace_parts(parts)
    return terraces if len(terraces) >= MIN_STAND_ROWS else set()

def terrace_parts(parts) -> set[int]:
    """Indexes of the parts of ONE building (as building_parts returns them)
    that are mid-cascade seating rows (see TERRACE_*)."""
    from shapely import STRtree
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    geoms = [unary_union([Polygon(p[0], p[1:]) for p in part["polys"]]) for part in parts]
    heights = [part["h"] for part in parts]
    tree = STRtree(geoms)
    out = set()
    for i, g in enumerate(geoms):
        if g.is_empty or _strip_width(g) >= TERRACE_MAX_WIDTH_M:
            continue
        up = down = False
        for j in tree.query(g, predicate="dwithin", distance=TERRACE_TOUCH_M):
            dh = heights[j] - heights[i]
            if TERRACE_STEP_MIN_M <= dh <= TERRACE_STEP_MAX_M:
                up = True
            elif TERRACE_STEP_MIN_M <= -dh <= TERRACE_STEP_MAX_M:
                down = True
        if up and down:
            out.add(i)
    return out


def _roughness(a: np.ndarray) -> np.ndarray:
    """3x3 nan-std per cell (float16), in row strips. Deviations are taken
    from the center cell before squaring, so float32 keeps cm precision at
    100 m heights."""
    H, W = a.shape
    out = np.full((H, W), np.nan, dtype=np.float16)
    for r0 in range(0, H, STRUCT_CHUNK_ROWS):
        r1 = min(r0 + STRUCT_CHUNK_ROWS, H)
        p = np.pad(a[max(r0 - 1, 0):min(r1 + 1, H)].astype(np.float32),
                   ((1 if r0 == 0 else 0, 1 if r1 == H else 0), (1, 1)), constant_values=np.nan)
        c = p[1:-1, 1:-1]
        s1 = np.zeros_like(c)
        s2 = np.zeros_like(c)
        n = np.zeros_like(c)
        for i in range(3):
            for j in range(3):
                d = p[i:i + c.shape[0], j:j + c.shape[1]] - c
                ok = np.isfinite(d)
                d = np.where(ok, d, 0)
                s1 += d
                s2 += d * d
                n += ok
        with np.errstate(invalid="ignore", divide="ignore"):
            var = s2 / n - (s1 / n) ** 2
        out[r0:r1] = np.where(np.isfinite(c), np.sqrt(np.clip(var, 0, None)), np.nan)
    return out


def _dilate(m: np.ndarray) -> np.ndarray:
    """3x3 binary dilation (scipy isn't a dependency)."""
    p = np.pad(m, 1)
    out = np.zeros_like(m)
    for i in range(3):
        for j in range(3):
            out |= p[i:i + m.shape[0], j:j + m.shape[1]]
    return out


def _coarse_ground(ground: np.ndarray, res: float, water_level):
    """(block grid, block size in cells): lowest ground per block, spread
    into empty blocks, then the water level (or NaN) where none is near."""
    import warnings

    B = max(int(round(STRUCT_BLOCK_M / res)), 1)
    H, W = ground.shape
    hb, wb = -(-H // B), -(-W // B)
    g = np.full((hb * B, wb * B), np.nan, dtype=np.float32)
    g[:H, :W] = ground
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        blocks = np.nanmin(g.reshape(hb, B, wb, B), axis=(1, 3))
        for _ in range(STRUCT_FILL_BLOCKS):
            gap = np.isnan(blocks)
            if not gap.any():
                break
            blocks[gap] = _median3(blocks)[gap]
    if water_level is not None:
        blocks = np.where(np.isnan(blocks), np.float32(water_level), blocks)
    return blocks, B


def structures(struct: np.ndarray, ground: np.ndarray, origin, res: float, footprints, water_level=None,
               exclude=None):
    """Extruded objects with no footprint (ships, cranes, container stacks;
    see STRUCT_*), each region shaped with building_parts so a ship's
    superstructure steps up from its hull.

    struct: class-1-only max-Z grid; ground: class-2 min-Z grid (NaN where
    none), both NAVD88 m on the DSM's grid convention. footprints: shapely
    polygons in local m. water_level: base over water, where there's no
    ground (None skips regions with no ground nearby). exclude: shapely
    polygons in local m whose cells can't be structures (buffered highway
    centerlines: I-95's decks are mostly class 1, not bridge class 17).
    Returns parts [{"h", "polys", "region", "over_water"}], "region"
    numbering the structures and "over_water" true where the base is the
    water level."""
    from rasterio.features import rasterize, shapes
    from shapely.geometry import shape as to_shape

    H, W = struct.shape
    tf = _transform(origin, res)
    blocks, B = _coarse_ground(ground, res, water_level)
    cand = np.zeros((H, W), dtype=bool)
    for r0 in range(0, H, STRUCT_CHUNK_ROWS):
        r1 = min(r0 + STRUCT_CHUNK_ROWS, H)
        base = blocks[np.arange(r0, r1)[:, None] // B, np.arange(W)[None, :] // B]
        with np.errstate(invalid="ignore"):
            above = struct[r0:r1] - base
            cand[r0:r1] = (above >= STRUCT_MIN_HEIGHT_M) & (above <= STRUCT_MAX_HEIGHT_M)
    shapes_out = [(f.buffer(STRUCT_FOOTPRINT_GAP_M), 1) for f in footprints or [] if not f.is_empty]
    shapes_out += [(g, 1) for g in exclude or [] if not g.is_empty]
    if shapes_out:
        near = rasterize(shapes_out, out_shape=(H, W), transform=tf, fill=0, dtype="uint8").astype(bool)
        cand &= ~near
        del near
    rough = _roughness(np.where(cand, struct, np.nan))
    # Flat cells plus one cell around them: a ship's hull-to-deckhouse step
    # is rough right at the step, and dropping it would split the ship
    cand &= _dilate(rough < STRUCT_MAX_ROUGH)
    if not cand.any():
        return []

    out = []
    pad = int(np.ceil(STRUCT_RING_M[1] / res)) + 1
    lo, hi = STRUCT_RING_M
    k = 0
    for geom, _ in shapes(cand.astype(np.uint8), mask=cand, transform=tf, connectivity=8):
        poly = to_shape(geom)
        if poly.area < STRUCT_MIN_M2:
            continue
        solidity = poly.area / poly.convex_hull.area
        if solidity < STRUCT_MIN_SOLIDITY:
            if os.environ.get("PM_LIDAR_LOG") == "1":
                c = poly.centroid
                print(f"lidar structure rejected (solidity {solidity:.2f}): {poly.area:.0f} m² at "
                      f"({c.x:.1f}, {c.y:.1f})", file=sys.stderr)
            continue
        minx, miny, maxx, maxy = poly.bounds
        c0 = max(int((minx - origin[0]) / res) - pad, 0)
        c1 = min(int((maxx - origin[0]) / res) + pad + 1, W)
        r0 = max(int((origin[1] - maxy) / res) - pad, 0)
        r1 = min(int((origin[1] - miny) / res) + pad + 1, H)
        sub_tf = _transform((origin[0] + c0 * res, origin[1] - r0 * res), res)
        shape_ = (r1 - r0, c1 - c0)
        inside = rasterize([(poly, 1)], out_shape=shape_, transform=sub_tf, fill=0, dtype="uint8").astype(bool)
        r = rough[r0:r1, c0:c1][inside].astype(np.float32)
        r = r[np.isfinite(r)]
        if not r.size or float(np.median(r)) >= STRUCT_MAX_ROUGH:
            continue
        ring = rasterize([(poly.buffer(hi).difference(poly.buffer(lo)), 1)], out_shape=shape_, transform=sub_tf,
                         fill=0, dtype="uint8").astype(bool)
        g = ground[r0:r1, c0:c1][ring]
        g = g[np.isfinite(g)]
        over_water = not g.size
        if g.size:
            base = float(np.percentile(g, 10))
        elif water_level is not None:
            base = float(water_level)  # over water: no ground returns
        else:
            continue
        # The ring base can sit above the coarse one that picked the cells
        # (a trailer row beside a raised lot); keep only what clears the floor
        parts = [p for p in building_parts(poly, struct, origin, res, base=base) or []
                 if p["h"] >= STRUCT_MIN_HEIGHT_M]
        if not parts:
            continue
        for part in parts:
            out.append({**part, "region": k, "over_water": over_water})
        k += 1
    return out


def photo_agrees(rgb: np.ndarray, over_water: bool, ring_rgb: np.ndarray | None = None) -> bool:
    """Whether the 2024 aerial shows something where a 2022 LiDAR structure
    stands (see PHOTO_*). rgb: (N, 3) pixels inside the structure; ring_rgb:
    pixels of the ground ring around it. Without a ring, a region that is
    one color is taken as empty water or pavement."""
    rgb = np.asarray(rgb, dtype=np.int16).reshape(-1, 3)
    if not len(rgb):
        return True  # nothing to judge by: keep the LiDAR's word
    own = (np.abs(rgb - np.median(rgb, axis=0)).max(axis=1) < PHOTO_COLOR_TOL).mean()
    ring_rgb = None if ring_rgb is None else np.asarray(ring_rgb, dtype=np.int16).reshape(-1, 3)
    if ring_rgb is None or not len(ring_rgb):
        return own < PHOTO_UNIFORM_FRAC
    same = (np.abs(rgb - np.median(ring_rgb, axis=0)).max(axis=1) < PHOTO_COLOR_TOL).mean()
    if same >= PHOTO_SAME_FRAC:
        return False
    return not (over_water and own >= PHOTO_UNIFORM_FRAC)


def open_las(path):
    """A laspy reader for a LAS or LAZ tile (use it in a `with` block).

    LAZ goes through laspy's laszip backend: PASDA's 2024 tiles are written
    by LASzip 3.4 with "POINT14 version 4" items, which laspy's other
    backend (lazrs) refuses. Only the fields gridding reads are decompressed
    (x/y, z, classification and the flag bits): LAS 1.4 point formats store
    each field as its own layer, and leaving the others packed takes about
    40% off the decoding time. Uncompressed LAS is read as it is."""
    import laspy

    backend = laspy.LazBackend.Laszip
    if backend.is_available():
        wanted = laspy.DecompressionSelection.base().decompress_z().decompress_classification().decompress_flags()
        return laspy.open(path, laz_backend=backend, decompression_selection=wanted)
    reader = laspy.open(path)
    if reader.header.are_points_compressed:
        reader.close()
        raise RuntimeError(f"{path}: reading LAZ needs laspy's laszip backend (the laspy[laszip] dependency)")
    return reader


def _crs_records(header) -> int:
    """How many CRS records ("LASF_Projection") a LAS header holds."""
    n = len(header.vlrs.get_by_id("LASF_Projection"))
    if header.evlrs is not None:
        n += len(header.evlrs.get_by_id("LASF_Projection"))
    return n


def _is_nad83(geographic) -> bool:
    names = f"{geographic.name} {geographic.datum.name}".upper().replace("_", "").replace(" ", "")
    return any(tag in names for tag in ("NAD83", "NAD1983", "NORTHAMERICANDATUM1983"))


def las_georef(header) -> dict:
    """Where a LAS/LAZ file says its points are, from its own CRS record.

    Returns {"crs": what datum.to_lonlat takes for x/y, "z_to_m": meters per
    z unit, "source": "file" or "assumed", "name", "epsg": [horizontal,
    vertical] codes or None, "xy_unit", "z_unit", "z_unit_source", "nad83",
    "label": one line for logs and the manifest}.

    The horizontal CRS and the x/y unit come from the record's projected (or
    geographic) part and the z unit from its vertical part: PASDA's 2024
    tiles say "NAD83(2011) / Pennsylvania South (ftUS) + NAVD88 height
    (ftUS)", US survey feet in x, y and z. A record without a vertical part
    leaves z in the horizontal unit (meters under a geographic CRS), which is
    how such files are written. A file with no CRS record at all (the
    Philadelphia 2022 tiles) is taken as LAS_CRS with z in US survey feet.
    A record that is there but can't be understood raises: guessing would
    put the points in the wrong place or at the wrong height."""
    from pyproj import CRS

    from . import datum

    unreadable = "the file has a CRS record that could not be understood; not guessing its CRS and units"
    try:
        crs = header.parse_crs()
    except Exception as exc:  # pyproj's CRSError for bad WKT; laspy's own errors for a malformed record
        raise ValueError(f"{unreadable} ({exc})") from None
    if crs is None:
        if _crs_records(header):
            raise ValueError(unreadable)
        assumed = CRS.from_user_input(LAS_CRS)
        unit = assumed.axis_info[0].unit_name
        return {"crs": LAS_CRS, "z_to_m": US_FT_TO_M, "source": "assumed", "name": assumed.name,
                "epsg": [assumed.to_epsg(), None], "xy_unit": unit, "z_unit": unit,
                "z_unit_source": "assumed", "nad83": _is_nad83(datum.geographic_crs(LAS_CRS)),
                "label": f"{LAS_CRS} ({assumed.name}), assumed: the file has no CRS record; "
                         f"x/y in {unit}, z in {unit}"}
    whole = crs
    while whole.is_bound:
        whole = whole.source_crs
    parts = whole.sub_crs_list if whole.is_compound else [whole]
    horizontal = next((p for p in parts if not p.is_vertical), None)
    vertical = next((p for p in parts if p.is_vertical), None)
    if horizontal is None:
        raise ValueError(f"the file's CRS record has no horizontal part: {crs.name}")
    while horizontal.is_bound:
        horizontal = horizontal.source_crs
    xy_axis = horizontal.axis_info[0]
    if vertical is not None:
        z_axis, z_source = vertical.axis_info[0], "file"
    elif len(horizontal.axis_info) >= 3:
        z_axis, z_source = horizontal.axis_info[2], "file"
    else:
        z_axis, z_source = None, "assumed: the CRS record has no vertical part"
    if z_axis is not None:
        z_unit, z_to_m = z_axis.unit_name, float(z_axis.unit_conversion_factor)
    elif horizontal.is_projected:
        z_unit, z_to_m = xy_axis.unit_name, float(xy_axis.unit_conversion_factor)
    else:
        z_unit, z_to_m = "metre", 1.0
    epsg = [horizontal.to_epsg(), vertical.to_epsg() if vertical is not None else None]
    codes = " + ".join(f"EPSG:{e}" for e in epsg if e)
    label = (f"{crs.name}{f' ({codes})' if codes else ''}, from the file's CRS record; "
             f"x/y in {xy_axis.unit_name}, z in {z_unit}{'' if z_source == 'file' else f' ({z_source})'}")
    return {"crs": crs, "z_to_m": z_to_m, "source": "file", "name": crs.name, "epsg": epsg,
            "xy_unit": xy_axis.unit_name, "z_unit": z_unit, "z_unit_source": z_source,
            "nad83": _is_nad83(datum.geographic_crs(crs)), "label": label}


def _reduce_sorted(target, idx, z, op):
    """Fold z into target[idx] with op (np.maximum or np.minimum), idx
    sorted. A tile is bigger than the area, so many chunks have no points
    inside it (reduceat fails on an empty array)."""
    if idx.size == 0:
        return
    starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
    vals = op.reduceat(z, starts)
    cells = idx[starts]
    target[cells] = op(target[cells], vals)


def grid_las(paths, frame, bounds_local, res: float = 0.5, members=("dsm", "ground"), log=print):
    """Grid LAS/LAZ tiles over a local bounding box. Points are read in
    chunks and gridded with a sort-and-reduce, so a ~1 GB tile needs a few GB
    of RAM at most.

    members picks the grids (float32, meters, NaN where a cell has no such
    point), all on one lattice of `res`-meter cells, row 0 at the north edge:
      "dsm"     highest return of the kept classes (KEEP_CLASSES)
      "ground"  lowest ground return (class 2)
      "struct"  highest class-1 return (buildings, trees, ships, cranes,
                containers), for structures(); bridges (17), water (9) and
                ground (2) are left out
      "low"     lowest class-1 return. Where bare branches hang over a roof
                the highest return is a twig and the lowest is the roof; no
                step uses it yet

    Each file is placed by its own CRS record (las_georef): x/y go to
    longitude/latitude by projection only (datum.to_lonlat), then to local
    meters with `frame`; z is converted to meters by the file's vertical
    unit. Heights stay in the file's vertical datum (NAVD88 for both
    collections).

    Returns (grids, origin, stats): {member: array}, origin = (west, north)
    in local m, and what was read: per-tile and total point counts, the
    class histogram, the CRS of each tile, seconds. A summary is printed
    through `log` (None for silence), with a warning for any class that is
    neither kept nor noise."""
    import time

    from . import datum

    members = tuple(members)
    unknown = [m for m in members if m not in GRID_MEMBERS]
    if unknown:
        raise ValueError(f"unknown grid member(s) {unknown}; known: {', '.join(GRID_MEMBERS)}")
    say = log or (lambda *_: None)
    e0, n0, e1, n1 = bounds_local
    W = int(np.ceil((e1 - e0) / res))
    H = int(np.ceil((n1 - n0) / res))
    origin = (e0, n1)
    reducer = {"dsm": np.maximum, "ground": np.minimum, "struct": np.maximum, "low": np.minimum}
    flat = {m: np.full(H * W, -np.inf if reducer[m] is np.maximum else np.inf, dtype=np.float32) for m in members}
    paths = [Path(p) for p in paths]
    say(f"  lidar grid: {len(paths)} tile{'' if len(paths) == 1 else 's'} onto {W:,} x {H:,} cells of {res:g} m")

    t_start = time.monotonic()
    hist = np.zeros(256, dtype=np.int64)
    tiles = []
    withheld_kept = 0
    for path in paths:
        t0 = time.monotonic()
        read = kept = inside_n = 0
        with open_las(path) as f:
            try:
                geo = las_georef(f.header)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from None
            if not geo["nad83"]:
                say(f"  WARNING: {path.name} is not in a NAD83 CRS ({geo['name']}); its longitude/latitude are "
                    "used as they are, which can be a meter off (see pixelmedia.datum)")
            for pts in f.chunk_iterator(CHUNK_POINTS):
                cls = np.asarray(pts.classification)
                read += len(cls)
                hist += np.bincount(cls, minlength=256)
                keep = np.isin(cls, KEEP_CLASSES)
                if not keep.any():
                    continue
                kept += int(keep.sum())
                withheld_kept += int(np.count_nonzero(np.asarray(pts.withheld)[keep]))
                x = np.asarray(pts.x)[keep]
                y = np.asarray(pts.y)[keep]
                z = (np.asarray(pts.z)[keep] * geo["z_to_m"]).astype(np.float32)
                cls = cls[keep]
                lon, lat = datum.to_lonlat(x, y, geo["crs"])
                e, n = frame.to_local(lon, lat)
                col = ((np.asarray(e) - e0) / res).astype(np.int64)
                row = ((n1 - np.asarray(n)) / res).astype(np.int64)
                inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
                inside_n += int(inside.sum())
                idx = row[inside] * W + col[inside]
                # One sort serves every grid: a subset of a sorted run is sorted
                order = np.argsort(idx, kind="stable")
                idx, z, cls = idx[order], z[inside][order], cls[inside][order]
                if "dsm" in flat:
                    _reduce_sorted(flat["dsm"], idx, z, np.maximum)
                if "ground" in flat:
                    g = cls == GROUND_CLASS
                    _reduce_sorted(flat["ground"], idx[g], z[g], np.minimum)
                if "struct" in flat or "low" in flat:
                    c1 = cls == 1
                    if "struct" in flat:
                        _reduce_sorted(flat["struct"], idx[c1], z[c1], np.maximum)
                    if "low" in flat:
                        _reduce_sorted(flat["low"], idx[c1], z[c1], np.minimum)
        tiles.append({"file": path.name, "points": read, "kept": kept, "in_region": inside_n, "crs": geo["label"],
                      "crs_source": geo["source"], "epsg": geo["epsg"], "z_to_m": geo["z_to_m"],
                      "seconds": round(time.monotonic() - t0, 1)})
        say(f"  {path.name}: {read:,} points, {kept:,} kept, {inside_n:,} in the grid, "
            f"{time.monotonic() - t0:.0f} s")
        if not inside_n:
            say(f"  WARNING: {path.name} put no point in the grid: wrong tile, or wrong CRS?")

    grids = {}
    for m in members:
        a = flat.pop(m).reshape(H, W)
        a[~np.isfinite(a)] = np.nan
        grids[m] = a

    classes = {int(c): int(k) for c, k in enumerate(hist) if k}
    total = int(hist.sum())
    stats = {"tiles": tiles, "points_read": total, "points_kept": sum(t["kept"] for t in tiles),
             "points_in_region": sum(t["in_region"] for t in tiles), "classes": classes,
             "keep_classes": list(KEEP_CLASSES), "withheld_kept": withheld_kept,
             "unexpected_classes": sorted(c for c in classes if c not in KEEP_CLASSES and c not in NOISE_CLASSES),
             "res_m": res, "bounds_local_m": [float(v) for v in bounds_local], "shape": [H, W],
             "members": list(members), "seconds": round(time.monotonic() - t_start, 1)}
    labels = [t["crs"] for t in tiles]
    for label in dict.fromkeys(labels):
        say(f"  CRS of {labels.count(label)} tile{'' if labels.count(label) == 1 else 's'}: {label}")
    say(f"  points: {total:,} read, {stats['points_kept']:,} kept (classes "
        f"{', '.join(map(str, KEEP_CLASSES))}), {stats['points_in_region']:,} in the grid; "
        f"{stats['seconds']:.0f} s")
    for c, k in classes.items():
        fate = "kept" if c in KEEP_CLASSES else "dropped (noise)" if c in NOISE_CLASSES else "DROPPED"
        say(f"    class {c:3d} {CLASS_NAMES.get(c, 'unnamed'):18s} {k:14,d} {100 * k / max(total, 1):7.3f}%  {fate}")
    if withheld_kept:
        say(f"  note: {withheld_kept:,} kept points carry the 'withheld' flag (the vendor's 'do not use'); "
            "they are gridded like the rest")
    if stats["unexpected_classes"]:
        say("  WARNING: classes that are neither kept nor noise were left out of every grid: "
            + ", ".join(f"{c} {CLASS_NAMES.get(c, 'unnamed')} ({classes[c]:,} points)"
                        for c in stats["unexpected_classes"])
            + ". If they hold roofs or trees, add them to KEEP_CLASSES")
    return grids, origin, stats


def dsm_from_las(paths, frame, bounds_local, res: float = 0.5, with_struct: bool = False):
    """Max-Z surface and min-Z ground grids (meters, NAVD88) over a local
    bounding box from LAS or LAZ tiles (grid_las, which reads each file's
    CRS and units from its own record and prints the class histogram and
    point counts).

    Returns (dsm, ground, origin) where origin = (west, north) in local m.
    With with_struct=True, returns (dsm, ground, origin, struct): struct is
    the max Z of class 1 only (buildings, trees, ships, cranes, containers),
    for structures(); bridges (17), water (9) and ground (2) are left out.
    """
    members = ("dsm", "ground", "struct") if with_struct else ("dsm", "ground")
    grids, origin, _ = grid_las(paths, frame, bounds_local, res, members)
    if with_struct:
        return grids["dsm"], grids["ground"], origin, grids["struct"]
    return grids["dsm"], grids["ground"], origin


def grid_cache_path(cfg, processed=None):
    """data/processed/<area>_lidar_grid.npz, the area's cached height grid."""
    from .projection import REPO_ROOT

    return Path(processed or REPO_ROOT / "data" / "processed") / f"{cfg['name']}_lidar_grid.npz"


def load_grid(cfg, frame=None, *, raw=None, processed=None):
    """(dsm, ground, origin, struct) for the area: the cached grid
    (data/processed/<area>_lidar_grid.npz), or gridded from the tiles in
    data/raw/lidar/<area>_tiles.txt over lidar_region_local(cfg) and cached.
    scripts/05_build_scene.py gets its grid here.

    The cache holds "dsm", "ground", "struct" and "origin" (what every
    reader uses, and what lidar_tiles.grid_valid asks for) plus two extras:
    "low" (grid_las: the lowest class-1 return per cell) and "meta", a JSON
    string of what was read (tiles, point counts, class histogram, CRS). A
    cache without "struct" predates structures and is rebuilt.

    The cache is never invalidated here: it is used as it is even if the
    config's LiDAR region has changed since (a warning says so). Delete the
    file to regrid. A grid written here records what it was made from in
    its meta ("key", "key_parts", "tile_bytes"; see grid_key_parts), and
    grid_status tells whether it is still the grid of today's config, tiles
    and gridding code: the scene build asks it and refuses a grid that is
    not. `raw` and `processed` default to data/raw and data/processed."""
    from datetime import datetime, timezone

    from .lidar_tiles import collection
    from .projection import REPO_ROOT

    raw = Path(raw or REPO_ROOT / "data" / "raw")
    name = cfg["name"]
    fr, region = lidar_region_local(cfg)
    if frame is None:
        frame = fr
    cache = grid_cache_path(cfg, processed)
    if cache.exists():
        with np.load(cache) as z:
            if "struct" in z:
                dsm, ground, origin, struct = z["dsm"], z["ground"], tuple(z["origin"]), z["struct"]
                e0, n0, e1, n1 = region.bounds
                want = (int(np.ceil((n1 - n0) / RES_M)), int(np.ceil((e1 - e0) / RES_M)))
                if (abs(origin[0] - e0) > RES_M or abs(origin[1] - n1) > RES_M
                        or abs(dsm.shape[0] - want[0]) > 1 or abs(dsm.shape[1] - want[1]) > 1):
                    print(f"  WARNING: {cache.name} was gridded for another region (origin {origin[0]:.1f}, "
                          f"{origin[1]:.1f}, {dsm.shape[1]} x {dsm.shape[0]} cells; the config now asks for "
                          f"{e0:.1f}, {n1:.1f}, {want[1]} x {want[0]}). It is used as it is; delete it to regrid",
                          flush=True)
                return dsm, ground, origin, struct
        # Grids cached before structures existed lack the class-1 grid
        print(f"  {cache.name} has no class-1 structure grid: regridding from the LiDAR tiles", flush=True)
    tile_list = raw / "lidar" / f"{name}_tiles.txt"
    if not tile_list.exists():
        raise FileNotFoundError(f"{tile_list} is missing: run scripts/04c_fetch_lidar.py for {name} "
                                "(it downloads the LiDAR tiles and writes this list)")
    tiles = tile_list.read_text().split()
    missing = [t for t in tiles if not (raw / "lidar" / t).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(tiles)} LiDAR tiles in {tile_list.name} are not in "
                                f"{raw / 'lidar'} ({', '.join(missing[:5])}{'...' if len(missing) > 5 else ''}): "
                                "run scripts/04c_fetch_lidar.py")
    grids, origin, stats = grid_las([raw / "lidar" / t for t in tiles], frame, region.bounds, RES_M, GRID_MEMBERS)
    parts = grid_key_parts(cfg, raw=raw, frame=frame, region=region)
    meta = {"area": name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "region": (cfg.get("lidar") or {}).get("region") or "bbox", "collection": collection(cfg).key, **stats,
            # What this grid was made from, for grid_status
            "key": grid_key(parts), "key_parts": parts,
            "tile_bytes": {t: (raw / "lidar" / t).stat().st_size for t in tiles},
            "libraries": _library_versions(("numpy", "laspy", "pyproj"))}
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Written under another name and renamed: a half-written cache would be
    # unreadable, and nothing downstream expects that
    tmp = cache.with_name(cache.stem + ".part.npz")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, dsm=grids["dsm"], ground=grids["ground"], origin=np.array(origin),
                            struct=grids["struct"], low=grids["low"], meta=np.array(json.dumps(meta)))
    os.replace(tmp, cache)
    return grids["dsm"], grids["ground"], origin, grids["struct"]


def grid_meta(path) -> dict | None:
    """What load_grid recorded about how a cached grid was made (tiles, point
    counts, class histogram, CRS, seconds), or None for a grid without it
    (one made before the record existed)."""
    with np.load(path) as z:
        return json.loads(str(z["meta"])) if "meta" in z else None


# --- Which grid is this? ---
#
# The cached grid is the root of everything the scene build computes and
# caches, and it used to carry nothing that said what it was made from: a
# grid made by an earlier version of grid_las, or from other tiles, or for
# another LiDAR block of the config, was used without a word (only another
# region drew a warning). load_grid now records the question a grid answers
# (grid_key_parts) in its meta, and grid_status compares it with today's.
# The readers (load_grid, load_layers) keep their contract and use the grid
# as it is; scripts/05_build_scene.py asks grid_status and refuses a grid
# that is no longer current (PM_KEEP_LIDAR_GRID=1 uses it all the same).


def _source_hash(source: str) -> str:
    """sha256 of a piece of source as the interpreter reads it: its syntax
    tree without docstrings, written out again as code (ast.unparse). A
    comment, a docstring or a line break does not make it other code (a
    regrid takes minutes and needs the LiDAR tiles); a changed statement
    does. Written out as code, not as the tree's dump: the dump's text
    differs from one Python version to the next (3.13 names fields 3.12
    left out), and a grid keyed under one was refused under the other; the
    code reads the same under 3.12, 3.13 and 3.14
    (tests/test_lidar_grid_key.py). Standard library only."""
    import ast
    import hashlib
    import textwrap

    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and body \
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.unparse(tree).encode()).hexdigest()


def _code_hash(obj) -> str:
    """_source_hash of a function's or class's source."""
    import inspect

    return _source_hash(inspect.getsource(obj))


def _grid_code() -> dict:
    """{name: _code_hash} of the code that turns a tile's points into the
    grid's cells: grid_las and what it calls in this module, the map
    projection it calls in datum (to_lonlat and its helpers) and the local
    frame of projection. (tests/test_lidar_grid_key.py holds this list to
    what those functions really call.) Read each time it is asked for: a
    few milliseconds, and never the code of another moment."""
    from . import datum
    from .projection import LocalFrame

    return {f"{obj.__module__.rsplit('.', 1)[-1]}.{obj.__qualname__}": _code_hash(obj)
            for obj in (grid_las, _reduce_sorted, las_georef, _crs_records, _is_nad83, open_las,
                        datum.to_lonlat, datum._resolve, datum._resolved, datum._horizontal, datum._pair,
                        datum._result, datum._transform, LocalFrame)}


def _library_versions(names) -> dict:
    from importlib import metadata

    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def grid_key_parts(cfg, *, raw=None, frame=None, region=None) -> dict:
    """The question an area's height grid answers, as plain data:
      "lidar"         the config's LiDAR block (collection, region)
      "frame"         the local frame's origin [lon, lat]
      "region"        the grid's box in local meters (lidar_region_local),
                      to a millimeter
      "res_m", "members", "keep_classes", "ground_class"
      "tiles"         the names in data/raw/lidar/<area>_tiles.txt, sorted
                      (the order of the tiles does not change a cell); None
                      when the list is not on disk
      "code"          _grid_code()
    frame and region default to the config's (lidar_region_local): load_grid
    passes the ones it grids with."""
    from .projection import REPO_ROOT

    raw = Path(raw or REPO_ROOT / "data" / "raw")
    if frame is None or region is None:
        fr, box = lidar_region_local(cfg)
        frame, region = frame or fr, region or box
    listing = raw / "lidar" / f"{cfg['name']}_tiles.txt"
    return {"lidar": cfg.get("lidar"), "frame": [float(frame.lon0), float(frame.lat0)],
            "region": [round(float(v), 3) for v in region.bounds], "res_m": RES_M, "members": list(GRID_MEMBERS),
            "keep_classes": list(KEEP_CLASSES), "ground_class": GROUND_CLASS,
            "tiles": sorted(listing.read_text().split()) if listing.exists() else None, "code": _grid_code()}


def grid_key(parts: dict) -> str:
    """sha256 of grid_key_parts' result: one name for the grid's question."""
    import hashlib

    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def grid_status(cfg, *, raw=None, processed=None) -> dict:
    """Is the area's cached grid the grid of today's question? Reads the
    grid's meta only, prints nothing.

      {"exists": False}   no grid on disk yet (load_grid will make it)
      {"exists": True, "keyed": False, "key": None, "current": None,
       "differs": []}     a grid made before the record existed: it cannot
                          be judged (it is used as it is, as always)
      {"exists": True, "keyed": True, "key": ..., "current": bool,
       "differs": [...]}  "differs" names what has changed since the grid
                          was made, one sentence each: "lidar: ...",
                          "region: ...", "tiles: ...", "code: <function>"

    The tile list is compared when it is on disk, and a tile's size when
    the tile is: tiles pruned after gridding (scripts/04m_prune_lidar.py)
    leave nothing to compare, and the grid stays current on the rest."""
    from .projection import REPO_ROOT

    raw = Path(raw or REPO_ROOT / "data" / "raw")
    cache = grid_cache_path(cfg, processed)
    if not cache.exists():
        return {"exists": False}
    with np.load(cache) as z:
        meta = json.loads(str(z["meta"])) if "meta" in z else None
    if not meta or "key_parts" not in meta:
        return {"exists": True, "keyed": False, "key": None, "current": None, "differs": []}
    was = meta["key_parts"]
    now = json.loads(json.dumps(grid_key_parts(cfg, raw=raw)))  # as the meta holds them: lists, not tuples
    differs = []
    for name in sorted(set(was) | set(now)):
        a, b = was.get(name), now.get(name)
        if name == "code":
            differs += [f"code: {fn}" for fn in sorted(set(a or {}) | set(b or {})) if (a or {}).get(fn) != (b or {}).get(fn)]
        elif name == "tiles":
            if b is not None and a != b:
                differs.append(f"tiles: the list names {len(b)} tiles now ({', '.join(sorted(set(b) ^ set(a or [])))} "
                               "differ)")
        elif a != b:
            differs.append(f"{name}: {a} when the grid was made, {b} now")
    for tile, size in (meta.get("tile_bytes") or {}).items():
        path = raw / "lidar" / tile
        if path.exists() and path.stat().st_size != size:
            differs.append(f"tiles: {tile} is {path.stat().st_size:,} bytes now, {size:,} when the grid was made")
    return {"exists": True, "keyed": True, "key": meta.get("key"), "current": not differs, "differs": differs}


def footprint_base(footprint, ground: np.ndarray, origin, res: float):
    """A building's base elevation from ground returns (class 2).

    Usually the 10th percentile of ground in a 3-10 m ring around it: a roof
    hides the ground inside, and the low end of the ring is the street at the
    walls rather than a raised lawn or plaza. But the ring can dip into a
    cut or trench beside the building: at Franklin Field it catches the rail
    cut to the east, base 7.0 m vs. the field at ~11.7 m, so the stadium
    drew 4.7 m high. Footprints with at least INTERIOR_GROUND_M2 of their own
    ground returns (open-air stands, big courtyards, ground seen under open
    structures) say where their grade is: the base moves to their median,
    clamped to the ring's 10th-50th percentile. The clamp keeps the old base
    as a floor (track bed under 119 S 31st St at 3.9 m vs. a 7.7 m street)
    and the ring's median as a ceiling (ground-classified terraces inside
    HUP at 17.4 m vs. a 13.4 m street)."""
    from rasterio.features import rasterize

    def ground_in(geom):
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(int((minx - origin[0]) / res), 0)
        c1 = min(int((maxx - origin[0]) / res) + 1, ground.shape[1])
        r0 = max(int((origin[1] - maxy) / res), 0)
        r1 = min(int((origin[1] - miny) / res) + 1, ground.shape[0])
        if c1 <= c0 or r1 <= r0:
            return np.array([], dtype=ground.dtype)
        tf = _transform((origin[0] + c0 * res, origin[1] - r0 * res), res)
        win = ground[r0:r1, c0:c1]
        m = rasterize([(geom, 1)], out_shape=win.shape, transform=tf, fill=0, dtype="uint8").astype(bool)
        vals = win[m]
        return vals[np.isfinite(vals)]

    ring = ground_in(footprint.buffer(10).difference(footprint.buffer(3)))
    if not ring.size:
        return None
    base = float(np.percentile(ring, 10))
    inner = footprint.buffer(-INSET_M)
    if not inner.is_empty:
        own = ground_in(inner)
        if own.size * res * res >= INTERIOR_GROUND_M2:
            base = float(np.clip(np.median(own), base, np.median(ring)))
    return base


# --- Whole-grid helpers for the scene modules (roofs, trees, photo) ---


def load_layers(cfg, members=GRID_MEMBERS, *, raw=None, processed=None) -> dict:
    """The area's cached height grids by name: {"dsm", "ground", "struct",
    "low", "origin", "res"}.

    load_grid returns three of the four grids as a tuple; this returns any
    of them (`members`, default all four of GRID_MEMBERS) from the same
    cache, data/processed/<area>_lidar_grid.npz. All are float32 [row, col],
    row 0 at the north edge, NaN where a cell has no such return, meters
    NAVD88: "dsm" the highest return, "ground" the lowest ground return,
    "struct" the highest class-1 return, "low" the lowest class-1 return
    (see grid_las). "origin" is (west edge, north edge) in local meters as
    two floats and "res" the cell size (RES_M).

    If the cache is absent (or predates the structure grid) it is built
    through load_grid, which needs the LiDAR tiles. A cache that lacks a
    requested member (one made before "low" was stored) raises ValueError:
    delete the file to regrid. Like load_grid, the cache is used as it is
    even if the config's LiDAR region has changed since; a warning says so.

    Each grid of Media's 5,108 x 5,063 lattice is 103 MB: ask only for the
    members you use."""
    members = tuple(members)
    unknown = [m for m in members if m not in GRID_MEMBERS]
    if unknown:
        raise ValueError(f"unknown grid member(s) {unknown}; known: {', '.join(GRID_MEMBERS)}")
    cache = grid_cache_path(cfg, processed)

    def usable():
        if not cache.exists():
            return False
        with np.load(cache) as z:
            return "struct" in z

    if not usable():
        load_grid(cfg, raw=raw, processed=processed)  # grids the tiles and writes the cache
    with np.load(cache) as z:
        absent = [m for m in members if m not in z]
        if absent:
            raise ValueError(f"{cache.name} has no {', '.join(absent)} grid (it was made before that grid was "
                             "cached): delete the file to regrid from the LiDAR tiles")
        out = {m: z[m] for m in members}
        origin = (float(z["origin"][0]), float(z["origin"][1]))
        shape = z["dsm"].shape if "dsm" in members else out[members[0]].shape if members else None
    _, region = lidar_region_local(cfg)
    e0, n0, e1, n1 = region.bounds
    want = (int(np.ceil((n1 - n0) / RES_M)), int(np.ceil((e1 - e0) / RES_M)))
    if (abs(origin[0] - e0) > RES_M or abs(origin[1] - n1) > RES_M
            or (shape is not None and (abs(shape[0] - want[0]) > 1 or abs(shape[1] - want[1]) > 1))):
        print(f"  WARNING: {cache.name} was gridded for another region (origin {origin[0]:.1f}, {origin[1]:.1f}; "
              f"the config now asks for {e0:.1f}, {n1:.1f}, {want[1]} x {want[0]} cells). It is used as it is; "
              "delete it to regrid", flush=True)
    out["origin"] = origin
    out["res"] = RES_M
    return out


def _upsample2(coarse: np.ndarray, shape) -> np.ndarray:
    """`coarse` at twice the resolution, cut to `shape`, by bilinear
    interpolation between the coarse cells' centers (the edge cells are
    repeated outward)."""
    def axis(n, nc):
        pos = (np.arange(n) + 0.5) / 2 - 0.5  # fine centers in coarse index units
        i0 = np.clip(np.floor(pos).astype(np.intp), 0, nc - 1)
        i1 = np.clip(i0 + 1, 0, nc - 1)
        return i0, i1, np.clip(pos - i0, 0, 1).astype(np.float32)

    y0, y1, fy = axis(shape[0], coarse.shape[0])
    x0, x1, fx = axis(shape[1], coarse.shape[1])
    fy = fy[:, None]
    top = coarse[y0]
    bottom = coarse[y1]
    rows = top + (bottom - top) * fy  # (H, coarse W): blended along rows first
    del top, bottom
    left = rows[:, x0]
    return left + (rows[:, x1] - left) * fx[None, :]


def filled_ground(ground: np.ndarray, res: float = RES_M) -> np.ndarray:
    """The ground grid with its empty cells filled: float32, no NaN left.

    22 % of Media's cells have no ground return (roofs, dense branches,
    cars, water). They are filled from coarser means of the ground returns
    around them, a pyramid ("pull-push") fill: the grid is halved again and
    again, each coarse cell the mean of its children that have a value,
    until no gap is left; then, from the coarsest level down, every empty
    cell takes the value interpolated (bilinear) from the level above. A
    cell that has a ground return keeps it, bit for bit. The result is
    deterministic, and every filled value lies within the range of the
    ground returns: the fill never overshoots. It is the audit's fill
    (a02_roofmask.py) to 0.03 mm, and takes half a second on Media's grid.

    `res` is the cell size in meters. The fill works in cells and does not
    depend on it; it is an argument so that the call reads like
    footprint_base's, and it must be positive.

    How good it is, measured on Media's 0.5 m grid by blanking observed
    ground under holes and filling it back (numbers are the absolute error
    of a filled cell; output/media_borough/audit/phaseB/foundation/
    filled_ground.json):
    - Houses (1,562 footprint-shaped holes on open ground): half the cells
      within 0.05 m, nine in ten within 0.23 m, 99 in 100 within 0.8 m.
      On slopes of 15 to 30 % nine in ten are within 0.5 m, on steeper
      ones within 0.75 m.
    - Large buildings: nine cells in ten are within 1.0 m under a 30 m
      gap, 1.6 m under 50 m, 2.5 m under 80 m (99 in 100: 2.6, 4.2 and
      6.4 m), and one and a half times that where the site slopes 15 to
      30 %.
      Under a big building the value is a blend of the ground on all
      sides, not the level of its slab. Take a building's base from
      footprint_base (a ring around the footprint), never from this grid.
    - Steep banks (30 % and steeper): a bank that has ground returns keeps
      them. Where a strip of it is hidden, nine cells in ten are within
      0.3 m across a 4 m gap and 0.6 m across an 8 m gap (99 in 100: 0.7
      and 1.2 m; worst cell seen 3.2 m): the fill cuts the corner.
    Good enough for "how far above the ground is this cell" masks at a 2 to
    3 m threshold away from the middle of large buildings, and for pictures.

    The pyramid is anchored at the grid's north-west corner: fill the whole
    grid once and crop the result. A crop filled on its own differs
    slightly, and near its edges it lacks the ground beyond them.

    Raises ValueError for a grid without a single ground return."""
    import warnings

    g = np.asarray(ground, dtype=np.float32)
    if g.ndim != 2:
        raise ValueError(f"expected a 2-D ground grid, got shape {g.shape}")
    if not res > 0:
        raise ValueError(f"res must be a positive cell size in meters, got {res!r}")
    if not np.isfinite(g).any():
        raise ValueError("the ground grid has no ground return at all: nothing to fill from")
    levels = [g]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # blocks with no value at all
        while np.isnan(levels[-1]).any() and max(levels[-1].shape) > 1:
            a = levels[-1]
            hb, wb = -(-a.shape[0] // 2), -(-a.shape[1] // 2)
            padded = np.full((hb * 2, wb * 2), np.nan, dtype=np.float32)
            padded[:a.shape[0], :a.shape[1]] = a
            levels.append(np.nanmean(padded.reshape(hb, 2, wb, 2), axis=(1, 3)))
            del padded
    filled = levels.pop()
    while levels:
        a = levels.pop()
        gap = np.isnan(a)
        filled = np.where(gap, _upsample2(filled, a.shape), a) if gap.any() else a
    return filled
