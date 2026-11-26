"""Turn the raw downloads into scene files the three.js renderer can load.

Small areas get one scene:
  data/processed/<name>_ground.jpg   aerial mosaic used as the ground texture
  data/processed/<name>_scene.json   buildings, trees, camera and frame lattice
Areas whose aerial would exceed the GPU texture limit set "render_tile_frames"
and get one scene per N x N-frame render tile (see main_tiled):
  data/processed/<name>/tiles/t_CC_RR.json, t_CC_RR_ground.jpg
  data/processed/<name>_tiles.json   index of tiles and the frames in each
Either way:
  data/processed/<name>_qa.json      height fallbacks, outliers, dropped records
With "water_paint":
  data/processed/<name>_water_bodies.geojson   the open water the photo steps
                                     confirmed, for the water repaint

All geometry is converted to local east/north meters (see projection.py).
The ground is treated as flat at 0 m: Old City sits between roughly 3 and 15 m
above sea level, and a slope that gentle doesn't show at this scale. (Media
stands 45 to 108 m up on rolling ground and is drawn flat all the same: each
building's height is measured from the low side of its own site.)

What a config switches on (every key defaults to what the build always did):

  "footprints": {...}           buildings come from the composite footprint
                                file (pixelmedia.footprints.buildings_path)
  "building_shapes": "lidar"    footprints shaped into stepped parts (lidar_shaped)
  "building_shapes": "roofs"    buildings from pixelmedia.roofs: footprints
                                without a roof dropped, structures moved onto
                                their roofs, missed roofs added, pitched roofs
                                as tiers (roof_buildings, roof_parts)
  "facades": "opa"              facades from property records (attach_facades)
  "facades": "attributes"       facades worked out per building from land use,
                                zoning and the like (pixelmedia.facade_attrs;
                                with "building_shapes": "roofs")
  "roof_tier_sides": "photo"    the sides of a pitched roof's tiers wear the
                                photo like their tops, instead of being lit
                                like walls (ROOF_TIER_SIDES; render.js "sides")
  "check_valid_polygons": true  with "building_shapes": "roofs": a prism whose
                                outline is not a valid polygon stops the build
                                (preview.check_items; without the key only what
                                the renderer cannot draw does)
  "trees": "lidar"              every tree from the LiDAR canopy (scene_trees)
  "true_ortho", "shadow_correct", "strip_balance", "photo_tone",
  "lawn_correct": "landcover", "water_paint", "rail_paint"
                                the photo steps, on the whole-area photo
                                before the median filter, in that order
                                (area_photo; "the photo steps" below says
                                what each does and takes)
  config/ground_fills.json      a reviewed entry for the area: a gone
                                building's roof picture is painted out of
                                the photo, after the true-ortho step
  "lidar_water_min_m2": 20      patches the LiDAR got no return from are open
                                water for the shadow, lawn and water-paint
                                steps, judged by the photo's near-infrared
                                band where the area has one (open_water)
  "dried_ponds": {"reach_m": 30}  with the land-cover lawns: the bed of a
                                mapped pond that is dry today is not painted
                                (dried_ponds; "bed_share": how much of its
                                outline the bed must cover, default a half)
  "lidar_structures": false, "water_level_m": null
                                for lidar_shaped: no search for buildings
                                without a footprint; no sea level to stand
                                them on
  "tree_tint": "position"       render.js tints each tree ball by its place,
                                not by its place in the list (TREE_TINTS)

Roofs, LiDAR trees, the photo after each slow photo step and a note of the
ground texture written are cached in data/processed/<name>_cache_<step>.npz
(see "step caches" below), so a second build of an unchanged area takes a few
seconds. PM_NO_CACHE=1 recomputes everything. A cached result is reused only
for the same settings, files, code and hand-over; the code is the code that
runs: read once when the build starts, and a file saved while it runs is
named at the end (code_snapshot, code_changes). A build of these steps stops
when the cached LiDAR grid is no longer the grid of today's config, tiles and
gridding code (lidar_grid_check; PM_KEEP_LIDAR_GRID=1 uses it all the same),
and when photo tiles the area needs are not on disk (photo_tiles).

The texture, the scene and the QA file are written beside their names and
renamed one right after the other, after the buildings were checked and the
QA file's text was made (main_single): a build that fails or is killed
leaves the files of the build before it. A scene of the cached steps names
its texture's sha256, and scripts/06_render.py refuses a scene whose texture
on disk is another (a build killed between the renames).

Usage: PM_AREA=media_borough .venv/bin/python scripts/05_build_scene.py
"""

import contextlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

# This file as it lies when it is loaded, and the moment. The cache keys hold
# the code that runs ("the code a key holds", under "step caches"), and what
# runs is the file as the interpreter read it, not the file as it lies on
# disk when a key is made minutes into a build. Read here, before the slower
# imports below, to keep the time between the interpreter's reading and this
# one short (it is the time the interpreter takes to compile this file)
_LOADED_AT = time.time_ns()
_SCRIPT_PATH = Path(__file__)
_SCRIPT_BYTES = _SCRIPT_PATH.read_bytes()

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# The full mosaic is ~160 MP, above Pillow's decompression-bomb warning
# threshold; it is our own trusted file.
Image.MAX_IMAGE_PIXELS = None
from shapely.geometry import shape
from shapely.validation import make_valid

from pixelmedia import imagery
from pixelmedia.heights import FT_TO_M, building_height
from pixelmedia.projection import REPO_ROOT, area_setup, is_clipped, load_config, outline_coords
from pixelmedia.sources import RAW

PROCESSED = REPO_ROOT / "data" / "processed"
TILE = 256
# Chromium's WebGL texture limit is 16384 px on Apple silicon and most
# desktop GPUs (render.js refuses to run if the texture is over the limit).
# At z19 the Old City mosaic is ~12,800 px, so it loads at full resolution.
MAX_TEXTURE_PX = 16384


def ground_texture(mosaic: Image.Image) -> Image.Image:
    """The mosaic is used at full resolution or not at all. A texture over the
    GPU limit used to be quietly downsampled here, which lowered ground detail
    without any warning; areas larger than the limit must be split into
    smaller render tiles instead (see the city-scale plan)."""
    if max(mosaic.size) > MAX_TEXTURE_PX:
        raise ValueError(
            f"ground texture {mosaic.size} exceeds the {MAX_TEXTURE_PX} px GPU limit; "
            "use a smaller area or per-tile scenes"
        )
    return mosaic


def merc_px(lon, lat, z):
    """WGS84 -> global Web Mercator pixel coordinates at zoom z."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    scale = TILE * 2**z
    x = (lon + 180.0) / 360.0 * scale
    r = np.radians(lat)
    y = (1.0 - np.log(np.tan(r) + 1.0 / np.cos(r)) / math.pi) / 2.0 * scale
    return x, y


def build_mosaic(cfg, tile_range=None):
    """Paste cached z19 tiles into one image. tile_range = (x0, x1, y0, y1);
    by default the area's whole range from the manifest. For clipped areas,
    tiles outside the downloaded polygon don't exist and are filled with
    neutral grey (they lie outside every kept frame's view); when the whole
    area is read, fewer tiles on disk than the manifest lists is an error
    (photo_tiles). Tiles the server
    has no imagery for (".none" markers) are grey too; the model invents
    content on that featureless grey, so 10_repaint_water.py clears those
    areas to the background color (src/pixelmedia/nodata.py)."""
    z = cfg["imagery_zoom"]
    if tile_range is None:
        manifest = json.loads((RAW / "MANIFEST.json").read_text())
        info = manifest[imagery.manifest_key(cfg)]
        (x0, x1), (y0, y1) = info["tile_x_range"], info["tile_y_range"]
        # The whole area: a tile the manifest lists must be there (photo_tiles).
        # A grey tile is right only for ground that was never fetched
        photo_tiles(cfg, info)
    else:
        x0, x1, y0, y1 = tile_range
    # The area's own imagery service (config "imagery": {"service": ...})
    tile_dir = RAW / "imagery" / imagery.service(cfg) / str(z)
    w, h = (x1 - x0 + 1) * TILE, (y1 - y0 + 1) * TILE
    mosaic = Image.new("RGB", (w, h), (128, 128, 128) if is_clipped(cfg) else (0, 0, 0))
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            path = tile_dir / f"{ty}_{tx}.jpg"
            if not path.exists() and is_clipped(cfg):
                continue
            with Image.open(path) as t:
                mosaic.paste(t.convert("RGB"), ((tx - x0) * TILE, (ty - y0) * TILE))
    return mosaic, (x0 * TILE, y0 * TILE), z


def fit_uv_poly(frame, origin_px, z, size_px, extent_m):
    """Least-squares quadratic map from local (e, n) meters to texture UV.

    Web Mercator's scale changes with latitude, so over ~3 km a plain affine
    fit drifts ~0.3 m; quadratic terms absorb that curvature. Terms are
    [e, n, 1, e^2, e*n, n^2] (render.js evaluates the same polynomial). The
    residual is measured and returned so the build fails loudly if the fit
    is off.
    """
    (e0, n0, e1, n1) = extent_m
    ee, nn = np.meshgrid(np.linspace(e0, e1, 25), np.linspace(n0, n1, 25))
    ee, nn = ee.ravel(), nn.ravel()
    lon, lat = frame.to_wgs84(ee, nn)
    px, py = merc_px(lon, lat, z)
    u = (px - origin_px[0]) / size_px[0]
    v = 1.0 - (py - origin_px[1]) / size_px[1]  # three.js flips textures vertically
    A = np.column_stack([ee, nn, np.ones_like(ee), ee * ee, ee * nn, nn * nn])
    cu, *_ = np.linalg.lstsq(A, u, rcond=None)
    cv, *_ = np.linalg.lstsq(A, v, rcond=None)
    # Residual in meters: UV error * texture size * ground meters per mosaic px
    ground_m_per_px = (e1 - e0) / (np.ptp(px))
    res_px = np.hypot((A @ cu - u) * size_px[0], (A @ cv - v) * size_px[1])
    return cu.tolist(), cv.tolist(), float(res_px.max() * ground_m_per_px)


def rings_local(geom, frame):
    """Shapely (Multi)Polygon -> list of polygons, each [exterior, *holes] in local meters."""
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    out = []
    for p in polys:
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        rings = []
        for ring in [p.exterior, *p.interiors]:
            lon, lat = np.asarray(ring.coords).T[:2]
            e, n = frame.to_local(lon, lat)
            rings.append(np.round(np.column_stack([e, n])[:-1], 2).tolist())
        out.append(rings)
    return out


def mean_color(mosaic_arr, polys, to_px):
    """Average aerial color inside a footprint, used to tint its walls."""
    xs, ys = [], []
    for rings in polys:
        for x, y in rings[0]:
            px, py = to_px(x, y)
            xs.append(px)
            ys.append(py)
    bx0, by0 = max(int(min(xs)), 0), max(int(min(ys)), 0)
    bx1, by1 = min(int(max(xs)) + 1, mosaic_arr.shape[1]), min(int(max(ys)) + 1, mosaic_arr.shape[0])
    if bx1 <= bx0 or by1 <= by0:
        return None
    mask = Image.new("L", (bx1 - bx0, by1 - by0))
    d = ImageDraw.Draw(mask)
    for rings in polys:
        d.polygon([(px - bx0, py - by0) for px, py in (to_px(x, y) for x, y in rings[0])], fill=255)
        for hole in rings[1:]:
            d.polygon([(px - bx0, py - by0) for px, py in (to_px(x, y) for x, y in hole)], fill=0)
    m = np.asarray(mask) > 0
    if not m.any():
        return None
    return np.round(mosaic_arr[by0:by1, bx0:bx1][m].mean(axis=0)).astype(int).tolist()


def wall_color(roof_rgb, height_m, tint, terrace=False, structure=False):
    """Wall color for one building.

    The aerial shows roofs, not façades, and Philadelphia's flat roofs are
    mostly grey and white, so walls tinted from the roof alone render the
    whole city beige. The city publishes no façade-material data. As a
    stylistic stand-in, low buildings (Old City's brick rowhouses and
    warehouses) are blended toward a brick color and taller ones keep their
    roof color. This is an assumption about appearance, not data: some low
    buildings are stone, stucco or glass. Set "wall_tint" to null in the
    config to turn it off.

    Terrace parts (stadium seating rows, pixelmedia.lidar.terrace_parts)
    keep their roof color: their step faces are seat risers, not façades,
    and the tint drew Franklin Field's upper deck as brick with windows.

    Structures (ships, cranes, containers; pixelmedia.lidar.structures)
    aren't brick buildings either: their walls take their own aerial color,
    darkened 15% so the sides read as shaded.
    """
    if structure:
        return [round(c * 0.85) for c in roof_rgb]
    if terrace or not tint or height_m > tint["max_height_m"]:
        return roof_rgb
    k = tint["mix"]
    return [round(r * (1 - k) + b * k) for r, b in zip(roof_rgb, tint["color"])]


def tree_radius_m(dbh_in):
    """Stylized canopy radius from trunk diameter at breast height (inches).

    A rough urban rule of thumb (crown spread grows ~0.3 m per inch of DBH,
    i.e. radius ~0.15 m per inch), clamped to keep young and missing-DBH trees
    visible and giant ones from swallowing a block. This is for looks only,
    not a measurement.
    """
    if not dbh_in or dbh_in <= 0:
        return 2.5
    return float(min(max(1.0 + 0.15 * dbh_in, 1.5), 7.0))


def mosaic_px_funcs(frame, origin_px, z):
    """(scalar, vectorized) local (e, n) meters -> mosaic pixels. The
    vectorized form maps whole rings in one call (identical values)."""

    def to_mosaic_px(e, n):
        x, y = merc_px(*frame.to_wgs84(e, n), z)
        return float(x - origin_px[0]), float(y - origin_px[1])

    def to_mosaic_px_arr(e, n):
        x, y = merc_px(*frame.to_wgs84(np.asarray(e, float), np.asarray(n, float)), z)
        return np.asarray(x, float) - origin_px[0], np.asarray(y, float) - origin_px[1]

    return to_mosaic_px, to_mosaic_px_arr


def prepare_ground(cfg, frame, tile_range=None, photo=None, filter_texture=True):
    """Mosaic, its extent in local meters, the quadratic UV fit, and the
    (optionally median-filtered) texture that goes on the ground and roofs.

    photo: (rgb, grid) from area_photo, the whole-area photo after the photo
    steps. The mosaic is then that picture (or, with a tile_range, the tiles
    cut from it) instead of the tiles as fetched; everything else is the
    same.

    filter_texture=False leaves the median filter out ("ground" is then the
    mosaic itself): for a build that reuses the texture file it wrote for
    the same photo (ground_is_current), since the filter is most of what a
    rebuild of an unchanged area costs."""
    if photo is None:
        mosaic, origin_px, z = build_mosaic(cfg, tile_range)
    else:
        mosaic, origin_px, z = photo_mosaic(photo, tile_range)
    full_size = mosaic.size
    to_mosaic_px, to_mosaic_px_arr = mosaic_px_funcs(frame, origin_px, z)

    # Extent of the mosaic in local meters (its corners)
    corner_lon = [origin_px[0], origin_px[0] + full_size[0]]
    corner_lat = [origin_px[1], origin_px[1] + full_size[1]]
    scale = TILE * 2**z
    lons = [x / scale * 360.0 - 180.0 for x in corner_lon]
    lats = [math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / scale)))) for y in corner_lat]
    ce, cn = frame.to_local([lons[0], lons[1], lons[1], lons[0]], [lats[0], lats[0], lats[1], lats[1]])
    extent_m = (float(min(ce)), float(min(cn)), float(max(ce)), float(max(cn)))

    cu, cv, residual_m = fit_uv_poly(frame, origin_px, z, full_size, extent_m)
    if residual_m > 0.05:
        raise RuntimeError(f"ground texture UV fit is off by {residual_m:.3f} m (limit 0.05 m)")

    ground = ground_texture(mosaic)
    # Optional simplification of the aerial before it goes on the ground and
    # roofs. Gemini copies photo clutter (cars, rooftop units, gravel) instead
    # of redrawing it; a small median filter removes that clutter while
    # keeping roof outlines, streets and shadows. See CHANGELOG (v3).
    median_px = (cfg.get("ground_filter") or {}).get("median_px")
    if median_px and filter_texture:
        ground = ground.filter(ImageFilter.MedianFilter(median_px))
    return {"mosaic_arr": np.asarray(mosaic), "to_px": to_mosaic_px, "to_px_arr": to_mosaic_px_arr,
            "extent_m": extent_m,
            "uv": (cu, cv), "residual_m": residual_m, "ground": ground, "source_px": full_size,
            "median_px": median_px}


def footprints_file(cfg):
    """The footprint file of an area: the composite of several sources
    (pixelmedia.footprints.buildings_path) when the config has a
    "footprints" key, else the single downloaded layer
    data/raw/<area>_buildings.geojson, as before."""
    if cfg.get("footprints") not in (None, False):
        from pixelmedia import footprints

        return footprints.buildings_path(cfg)
    return RAW / f"{cfg['name']}_buildings.geojson"


def load_buildings(cfg, frame):
    """Footprints in local meters with heights, plus QA bookkeeping. Roof
    colors are added later, from whichever ground mosaic covers them. A
    composite footprint file (footprints_file) has no height fields: every
    footprint then starts at default_building_height_m, and the shapes come
    from the LiDAR ("building_shapes")."""
    raw = json.loads(footprints_file(cfg).read_text())
    sources, outliers, dropped, buildings = Counter(), [], [], []
    for feat in raw["features"]:
        p = feat["properties"]
        try:
            geom = shape(feat["geometry"])
            if not geom.is_valid:
                geom = make_valid(geom)
        except Exception as exc:  # malformed geometry from the service
            dropped.append({"objectid": p.get("objectid"), "reason": str(exc)})
            continue
        polys = rings_local(geom, frame)
        if not polys:
            dropped.append({"objectid": p.get("objectid"), "reason": "no polygon area"})
            continue
        h, src, is_outlier = building_height(
            p.get("approx_hgt"),
            p.get("max_hgt"),
            cfg["default_building_height_m"],
            cfg["height_outlier_ratio"],
        )
        sources[src] += 1
        if is_outlier:
            outliers.append(
                {
                    "objectid": p.get("objectid"),
                    "address": p.get("address"),
                    "approx_hgt_ft": p.get("approx_hgt"),
                    "max_hgt_ft": p.get("max_hgt"),
                }
            )
        # The highest City height on record caps LiDAR shapes (noise filter);
        # not written to the scene, which keeps only id/h/color/polys
        city = [v for v in (p.get("approx_hgt"), p.get("max_hgt")) if v and v > 0]
        ceiling = max(city) * FT_TO_M if city else None
        # approx_hgt alone is the typical height: stray returns don't move it
        # (max_hgt is the highest return), so it can vouch for a small LiDAR
        # region at that height; also not written to the scene
        approx = p.get("approx_hgt")
        typical = approx * FT_TO_M if approx and approx > 0 else None
        b = {"id": p.get("objectid"), "h": round(h, 2), "polys": polys, "ceiling_m": ceiling, "typical_m": typical}
        if cfg.get("facades") == "opa":
            # For the property-record join (attach_facades); not written to the scene
            b["parcel_id_num"], b["address"] = p.get("parcel_id_num"), p.get("address")
        buildings.append(b)
    # Reviewed corrections to City heights (config/height_overrides.json;
    # pixelmedia.reviewed). Footprints not listed are untouched
    from pixelmedia import reviewed

    overridden = reviewed.apply_height_overrides(buildings, reviewed.load(reviewed.HEIGHT_OVERRIDES),
                                                 cfg["default_building_height_m"])
    for o in overridden:
        print(f"  height override {o['id']}: {o['from_m']} m -> {o['to_m']} m ({o['mode']})", flush=True)
    return buildings, {"downloaded": len(raw["features"]), "sources": sources,
                       "outliers": outliers, "dropped": dropped, "height_overrides": overridden}


# Base for LiDAR structures over water (ships), m NAVD88. Approximate: the
# Delaware and Schuylkill are tidal, with mean water near 0-1 m NAVD88
WATER_LEVEL_M = 0.0
# Highway mask for LiDAR structures (data/raw/<area>_highways.geojson,
# scripts/04d_fetch_highways.py): City street centerlines buffered in local
# m. Class 1 (expressway mainline) centerlines run one per carriageway (NB
# and SB DELAWARE EXPY) or one for both (the Schuylkill Expy approach to
# the Walt Whitman Bridge, whose deck came through as a 718 m, ~20 m wide
# "structure"); 14 m each side covers three to four lanes plus shoulders and
# the centerline's offset from the deck. Ramps (class 9, 10) are one or two
# lanes: 7 m. SEPTA's elevated rail isn't a street; North Philly (the
# Market-Frankford El) will need a rail layer
HIGHWAY_BUFFER_M = 14.0
RAMP_BUFFER_M = 7.0


def highway_mask(cfg, frame):
    """Buffered expressway and ramp centerlines in local m, or None if the
    area has no highways file."""
    from shapely.geometry import LineString, shape

    path = RAW / f"{cfg['name']}_highways.geojson"
    if not path.exists():
        return None
    out = []
    for f in json.loads(path.read_text())["features"]:
        if not f.get("geometry"):
            continue
        geom = shape(f["geometry"])
        lines = list(getattr(geom, "geoms", [geom]))
        width = HIGHWAY_BUFFER_M if f["properties"].get("class") == 1 else RAMP_BUFFER_M
        for line in lines:
            lon, lat = np.asarray(line.coords).T
            e, n = frame.to_local(lon, lat)
            out.append(LineString(np.column_stack([e, n])).buffer(width))
    return out


# Rail mask for LiDAR structures (scripts/04e_fetch_rail.py). The El's deck
# carries two tracks on one SEPTA centerline (~10 m wide); City track lines
# are drawn per track. Masking surface track too costs nothing, since
# at-grade track never rises 2.5 m to become a structure
EL_BUFFER_M = 8.0
TRACK_BUFFER_M = 5.0


def _buffered_lines(path, frame, width):
    from shapely.geometry import LineString, shape

    out = []
    for f in json.loads(path.read_text())["features"]:
        if not f.get("geometry"):
            continue
        geom = shape(f["geometry"])
        for line in getattr(geom, "geoms", [geom]):
            lon, lat = np.asarray(line.coords).T
            e, n = frame.to_local(lon, lat)
            out.append(LineString(np.column_stack([e, n])).buffer(width))
    return out


def rail_mask(cfg, frame):
    """Buffered El and surface-track centerlines in local m, or None if the
    area has neither rail file."""
    parts = []
    found = False
    for suffix, width in (("rail_el", EL_BUFFER_M), ("rail", TRACK_BUFFER_M)):
        path = RAW / f"{cfg['name']}_{suffix}.geojson"
        if path.exists():
            found = True
            parts += _buffered_lines(path, frame, width)
    return parts if found else None


def photo_check(cfg, frame, s_parts):
    """Drop structure regions the 2024 aerial doesn't show (the LiDAR is from
    2022: ships leave, container stacks move; pixelmedia.lidar.photo_agrees).
    Each region's pixels and its 3-15 m ground ring come from the z19 tiles
    under it, so the single and tiled builds judge alike. Returns (kept
    parts, dropped region count)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from pixelmedia import lidar

    z = cfg["imagery_zoom"]
    by_region = {}
    for part in s_parts:
        by_region.setdefault(part["region"], []).append(part)
    kept, dropped = [], 0
    for k, parts in by_region.items():
        g = unary_union([Polygon(p[0], p[1:]) for part in parts for p in part["polys"]])
        ring = g.buffer(lidar.STRUCT_RING_M[1]).difference(g.buffer(lidar.STRUCT_RING_M[0]))
        lon, lat = frame.to_wgs84(*np.asarray(ring.envelope.exterior.coords).T)
        px, py = merc_px(lon, lat, z)
        tile_range = (int(px.min() // TILE), int(px.max() // TILE), int(py.min() // TILE), int(py.max() // TILE))
        try:
            mosaic, origin_px, _ = build_mosaic(cfg, tile_range)
        except FileNotFoundError:
            kept.extend(parts)  # no photo here to judge by: keep the LiDAR's word
            continue
        arr = np.asarray(mosaic)

        def to_px(e, n):
            x, y = merc_px(*frame.to_wgs84(e, n), z)
            return float(x - origin_px[0]), float(y - origin_px[1])

        def pixels(geom):
            mask = Image.new("L", mosaic.size)
            d = ImageDraw.Draw(mask)
            for pg in getattr(geom, "geoms", [geom]):
                if pg.is_empty:
                    continue
                d.polygon([to_px(x, y) for x, y in pg.exterior.coords], fill=255)
                for hole in pg.interiors:
                    d.polygon([to_px(x, y) for x, y in hole.coords], fill=0)
            return arr[np.asarray(mask) > 0]

        if lidar.photo_agrees(pixels(g), parts[0]["over_water"], pixels(ring)):
            kept.extend(parts)
        else:
            dropped += 1
            if os.environ.get("PM_LIDAR_LOG") == "1":
                print(f"  structure dropped (2024 photo shows nothing): {max(p['h'] for p in parts):.1f} m, "
                      f"{g.area:.0f} m² at ({g.centroid.x:.1f}, {g.centroid.y:.1f}), "
                      f"{'water' if parts[0]['over_water'] else 'land'}", flush=True)
    return kept, dropped


_GOLF = {}


def golf_layers(cfg, frame):
    """Local-meter rings of the area's golf layers (pixelmedia.golf),
    cached: {"courses", "construction", "fairway", "bunker", "hazard"}.
    Courses are OSM leisure=golf_course outlines (no driving ranges, no
    disused) plus PPR properties named "Golf" (Walnut Lane isn't a course in
    OSM); construction courses come from config/golf.json."""
    if cfg["name"] in _GOLF:
        return _GOLF[cfg["name"]]
    from shapely.geometry import shape

    from pixelmedia import golf

    path = RAW / f"{cfg['name']}_golf.json"
    reviewed = json.loads((REPO_ROOT / "config" / "golf.json").read_text())
    cons = {e["id"] for e in reviewed["construction"]}
    parsed = golf.parse(json.loads(path.read_text())["elements"]) if path.exists() else {"courses": [], "features": {}}
    out = {"courses": [], "construction": [], "fairway": [], "bunker": [], "hazard": []}
    for c in golf.courses(parsed, cons):
        out["courses"].extend(rings_local(c["geom"], frame))
    cons_geoms = [c["geom"] for c in golf.construction(parsed, cons)]
    for g in cons_geoms:
        out["construction"].extend(rings_local(g, frame))
    parks = RAW / f"{cfg['name']}_parks.geojson"
    if parks.exists():
        for f in json.loads(parks.read_text())["features"]:
            if f.get("geometry") and "golf" in (f["properties"].get("official_name") or "").lower():
                g = shape(f["geometry"]).buffer(0)
                # A PPR golf property mostly over a reviewed construction
                # course is construction as a whole (golf.ppr_construction)
                key = "construction" if golf.ppr_construction([g], cons_geoms) else "courses"
                out[key].extend(rings_local(g, frame))
    for kind in ("fairway", "green", "tee"):
        for g in parsed["features"].get(kind, []):
            out["fairway"].extend(rings_local(g, frame))
    for g in parsed["features"].get("bunker", []):
        out["bunker"].extend(rings_local(g, frame))
    for g in golf.water_hazards(parsed):
        out["hazard"].extend(rings_local(g, frame))
    _GOLF[cfg["name"]] = out
    return out


def lawn_correct_ground(cfg, frame, ground, buildings):
    """With "lawn_correct": true, shift dormant-grass pixels of the ground
    texture toward green inside park polygons (data/raw/<area>_parks.geojson
    and _nps_parks.geojson from 04j_fetch_parks.py), excluding building
    footprints so roofs keep the aerial (pixelmedia.lawns). With
    "lawn_skip_woods": true (LiDAR areas), not in leaf-off woods. The texture
    is replaced in place; mosaic_arr (wall colors) is left as is. Returns QA.

    "lawn_correct": "landcover" is another method (lawns on the land cover's
    word, everywhere): it is one of the photo steps (area_photo) and runs on
    the whole-area photo before the median filter, not here."""
    if not cfg.get("lawn_correct") or cfg.get("lawn_correct") == "landcover":
        return {}
    from shapely.geometry import Polygon, shape
    from shapely.ops import unary_union

    from pixelmedia import lawns

    polys = []
    for suffix in ("parks", "nps_parks"):
        path = RAW / f"{cfg['name']}_{suffix}.geojson"
        if not path.exists():
            continue
        for f in json.loads(path.read_text())["features"]:
            if f.get("geometry"):
                polys.extend(rings_local(shape(f["geometry"]), frame))
    if not polys:
        print("  lawn correction: no park polygons (scripts/04j_fetch_parks.py)", flush=True)
        return {"lawn_corrected_px": 0}
    img = ground["ground"]
    to_px_arr = ground["to_px_arr"]

    def px(coords):
        c = np.asarray(coords, float)
        x, y = to_px_arr(c[:, 0], c[:, 1])
        return list(zip(x.tolist(), y.tolist()))

    mask = Image.new("L", img.size, 0)
    d = ImageDraw.Draw(mask)
    forest_mode = bool(cfg.get("lawn_skip_woods") and cfg.get("lawn_woods_mode") == "forest")
    # Forest mode works on woods anywhere, not only in parks: building
    # footprints (+1 m) are kept out with their own mask
    bmask = Image.new("L", img.size, 0) if forest_mode else None
    bd = ImageDraw.Draw(bmask) if forest_mode else None
    for rings in polys:
        d.polygon(px(rings[0]), fill=255)
        for hole in rings[1:]:
            d.polygon(px(hole), fill=0)
    golf_on = bool(cfg.get("golf_correct"))
    gm = {}
    if golf_on:
        # Course turf gets the golf band instead (lawns.correct_golf);
        # construction courses get no correction at all
        layers = golf_layers(cfg, frame)
        for key in ("courses", "construction", "fairway", "bunker", "hazard"):
            gm[key] = Image.new("L", img.size, 0)
            gd_ = ImageDraw.Draw(gm[key])
            for rings in layers[key]:
                gd_.polygon(px(rings[0]), fill=255)
                for hole in rings[1:]:
                    gd_.polygon(px(hole), fill=0)
        gdraw = ImageDraw.Draw(gm["courses"])
    else:
        gdraw = None
    # Only footprints on this texture (a region tile's texture covers a
    # fraction of ~116k footprints; drawing all of them, point by point,
    # took hours for South Philly). The rest would fall outside the image
    e0, n0, e1, n1 = ground["extent_m"]
    for b in buildings:
        if "_bbox" not in b:
            xs = [x for rings in b["polys"] for x, _ in rings[0]]
            ys = [y for rings in b["polys"] for _, y in rings[0]]
            b["_bbox"] = (min(xs), min(ys), max(xs), max(ys))
        bx0, by0, bx1, by1 = b["_bbox"]
        if bx1 < e0 - 2 or bx0 > e1 + 2 or by1 < n0 - 2 or by0 > n1 + 2:
            continue
        for rings in b["polys"]:
            g = Polygon(rings[0], rings[1:]).buffer(1.0)
            for pg in getattr(g, "geoms", [g]):
                d.polygon(px(pg.exterior.coords), fill=0)
                if bd is not None:
                    bd.polygon(px(pg.exterior.coords), fill=255)
                if gdraw is not None:
                    gdraw.polygon(px(pg.exterior.coords), fill=0)
    region = np.asarray(mask) > 0
    if golf_on:
        course = np.asarray(gm["courses"]) > 0
        cons = np.asarray(gm["construction"]) > 0
        region &= ~course & ~cons
        golf_turf = course & ~cons & (np.asarray(gm["bunker"]) == 0) & (np.asarray(gm["hazard"]) == 0)
    arr = np.asarray(img.convert("RGB"))
    qa = {}
    if cfg.get("lawn_skip_woods"):
        # Leaf-off woods: the forest floor reads as dormant grass; fade the
        # correction out where the LiDAR says woods (pixelmedia.lawns)
        w, origin, block = woods_for(cfg, frame, buildings)
        ys, xs = np.nonzero(region)
        e, n = texture_local(ground, xs, ys)
        woods = lawns.sample_grid(w, origin, block, e, n)
        weight = region.astype(np.float32)
        weight[ys, xs] = 1.0 - woods
        qa = {"lawn_woods_px": int((woods > 0.5).sum())}
        region_arg = weight
    else:
        region_arg = region
    out = lawns.correct(arr, region_arg)
    if golf_on and golf_turf.any():
        gweight = golf_turf.astype(np.float32)
        if cfg.get("lawn_skip_woods"):
            # Wooded rough stays woods (trees or aerial), as in parks
            w_, origin_, block_ = woods_for(cfg, frame, buildings)
            gy_, gx_ = np.nonzero(golf_turf)
            ge_, gn_ = texture_local(ground, gx_, gy_)
            gweight[gy_, gx_] = 1.0 - lawns.sample_grid(w_, origin_, block_, ge_, gn_)
        out = lawns.correct_golf(out, gweight, np.asarray(gm["fairway"]) > 0)
        qa["golf_turf_px"] = int(golf_turf.sum())
    if cfg.get("lawn_skip_woods") and cfg.get("lawn_woods_mode") == "forest":
        # Woods shifted toward forest green (pixelmedia.lawns.forest) instead
        # of left as the leaf-off aerial. Mapped water stays as is: the water
        # repaint finds water by its render color
        wmask = Image.new("L", img.size, 0)
        wd = ImageDraw.Draw(wmask)
        for suffix in ("water", "water_nhd"):
            path = RAW / f"{cfg['name']}_{suffix}.geojson"
            if not path.exists():
                continue
            for f in json.loads(path.read_text())["features"]:
                if f.get("geometry"):
                    for rings in rings_local(shape(f["geometry"]), frame):
                        wd.polygon(px(rings[0]), fill=255)
                        for hole in rings[1:]:
                            wd.polygon(px(hole), fill=0)
        # Woods anywhere on the texture, not only in park polygons (a park
        # line through continuous woods made a hard edge at Cobbs Creek).
        # Sampled every 8 px (~1.8 m, finer than the 2 m woods blocks) and
        # interpolated, so a 12k x 12k tile texture stays cheap
        H, W = region.shape
        step = 8
        gy, gx = np.mgrid[0:H:step, 0:W:step]
        ge, gn = texture_local(ground, gx.ravel(), gy.ravel())
        wc = lawns.sample_grid(w, origin, block, ge, gn).reshape(gx.shape)
        fw = np.asarray(Image.fromarray(np.round(wc * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR),
                        np.float32) / 255.0
        fw *= (np.asarray(wmask) == 0) & (np.asarray(bmask) == 0)
        out = lawns.forest(out, fw)
        qa["lawn_forest_px"] = int((fw > 0.5).sum())
    changed = int((out != arr).any(axis=2).sum())
    ground["ground"] = Image.fromarray(out)
    print(f"  lawn correction: {changed:,} px in {int(region.sum()):,} px of parks"
          + (f" ({qa['lawn_woods_px']:,} px of woods " + ("forest green)" if "lawn_forest_px" in qa
                                                          else "left as aerial)") if "lawn_woods_px" in qa else "")
          + (f"; golf turf {qa['golf_turf_px']:,} px" if "golf_turf_px" in qa else ""), flush=True)
    return {"lawn_corrected_px": changed, "lawn_park_px": int(region.sum()), **qa}


# Bridge shadows on the river (Nov. 9): within this far of a motorway or
# trunk bridge's over-water span. The BFB's and WWB's towers (~100-117 m)
# throw shadows ~150-250 m long in the 2024 aerial; the decks' ~40-80 m
BRIDGE_SHADOW_REACH_M = 300.0
BRIDGE_SPAN_MIN_M = 30.0  # over-water stretch of a way, to count as a span
PROTECT_GROW_M = 1.5  # vessels and piers: their dark edges and shadows on the deck
SHADOW_KEEP_PAD_M = 2.0
SHADOW_KEEP_CLOSE_M = 10.0


def _bridge_shadow_zones(cfg, frame):
    """[(zone, protect)] local-m geometry, one per connected zone: mapped
    water within BRIDGE_SHADOW_REACH_M of a deck's over-water span, minus
    every deck corridor; protect = reviewed vessels and OSM piers there."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    from pixelmedia import bridges, vessels

    path = RAW / f"{cfg['name']}_bridges.json"
    if not path.exists():
        return []
    els = json.loads(path.read_text())["elements"]
    water = bridges.water_local(cfg, frame)
    # The deck itself stays: each carriageway at its OSM half width plus a
    # little, the gaps between carriageways closed. Not the 8 m structure
    # pad: that left a dark strip of shadow along the deck. Only dark
    # pixels are ever filled, so the deck's light outer edge is safe
    corr = unary_union(bridges.deck_corridors(els, frame.to_local, pad_m=SHADOW_KEEP_PAD_M))
    corr = corr.buffer(SHADOW_KEEP_CLOSE_M).buffer(-SHADOW_KEEP_CLOSE_M)
    spans = []
    for ln, half in bridges.osm_bridge_lines([e for e in els
                                              if e.get("tags", {}).get("highway") in bridges.DECK_HIGHWAYS]):
        lon, lat = np.asarray(ln.coords).T[:2]
        e, n = frame.to_local(lon, lat)
        over = LineString(np.column_stack([e, n])).intersection(water)
        if over.length >= BRIDGE_SPAN_MIN_M:
            spans.append(over)
    if not spans:
        return []
    zone = unary_union(spans).buffer(BRIDGE_SHADOW_REACH_M).intersection(water).difference(corr)
    prot = [v["polygon"] for v in vessels.load()]
    pp = RAW / f"{cfg['name']}_piers.json"
    if pp.exists():
        prot += vessels.pier_polygons(json.loads(pp.read_text())["elements"])
    prot_local = []
    for g in prot:
        for rings in rings_local(g, frame):
            from shapely.geometry import Polygon as _P

            prot_local.append(_P(rings[0], rings[1:]).buffer(PROTECT_GROW_M))
    protect = unary_union(prot_local) if prot_local else None
    # One zone per bridge (the BFB's and WWB's are ~5 km apart), so each
    # gets its own river median and a small raster; pieces split only by a
    # deck stay together
    merged = zone.buffer(50).buffer(-50)
    out = []
    for part in getattr(merged, "geoms", [merged]):
        z = part.intersection(zone)
        if z.area < 100:
            continue
        out.append((z, protect.intersection(part.buffer(10)) if protect is not None else None))
    return out


_SHADOW_ZONES = {}


def bridge_shadow_ground(cfg, frame, ground):
    """With "bridge_shadows": true, fill bridge shadows on the river in the
    ground texture (pixelmedia.bridges.clear_water_shadows), zone by zone,
    each on its own crop of the texture. mosaic_arr (wall colors) is left as
    is. Returns QA."""
    if not cfg.get("bridge_shadows"):
        return {}
    from pixelmedia import bridges

    if cfg["name"] not in _SHADOW_ZONES:
        _SHADOW_ZONES[cfg["name"]] = _bridge_shadow_zones(cfg, frame)
    img = ground["ground"]
    W, H = img.size
    to_px_arr = ground["to_px_arr"]
    arr = None
    total = 0
    for zone, protect in _SHADOW_ZONES[cfg["name"]]:
        x0, y0, x1, y1 = zone.bounds
        cx, cy = to_px_arr(np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]))
        c0, c1 = int(max(0, np.floor(min(cx)))), int(min(W, np.ceil(max(cx))))
        r0, r1 = int(max(0, np.floor(min(cy)))), int(min(H, np.ceil(max(cy))))
        if c1 - c0 < 8 or r1 - r0 < 8:
            continue
        if arr is None:
            arr = np.asarray(img.convert("RGB")).copy()

        def raster(geom):
            m = Image.new("L", (c1 - c0, r1 - r0), 0)
            if geom is None or geom.is_empty:
                return np.zeros((r1 - r0, c1 - c0), bool)
            d = ImageDraw.Draw(m)
            for pg in getattr(geom, "geoms", [geom]):
                if pg.geom_type != "Polygon" or pg.is_empty:
                    continue
                for k, ring in enumerate([pg.exterior, *pg.interiors]):
                    c = np.asarray(ring.coords)
                    x, y = to_px_arr(c[:, 0], c[:, 1])
                    d.polygon(list(zip((np.asarray(x) - c0).tolist(), (np.asarray(y) - r0).tolist())),
                              fill=255 if k == 0 else 0)
            return np.asarray(m) > 0

        zm = raster(zone)
        if not zm.any():
            continue
        crop = arr[r0:r1, c0:c1]
        out, mask = bridges.clear_water_shadows(crop, zm, zm, raster(protect))
        arr[r0:r1, c0:c1] = out
        total += int(mask.sum())
    if arr is not None and total:
        ground["ground"] = Image.fromarray(arr)
    print(f"  bridge shadows: {total:,} px of river filled", flush=True)
    return {"bridge_shadow_px": total}


# Ground under the modeled bridge decks (Nov. 9): the photo deck on the
# ground plane is painted out this far past the modeled deck's plan, so its
# edges and railings don't survive as a ghost road under the raised deck.
# 2 m left the Walt Whitman's lit railing outside the hole in the Nov. 9
# test render: the 2024 aerial is not a true orthophoto, so a deck 50 m up
# sits a few meters off its plan position (relief displacement), measured
# at up to ~3-4 m on the WWB main span
DECK_GROUND_MARGIN_M = 5.0
DECK_GROUND_CROP_PAD_M = 40.0  # context around each deck for the fill
_DECK_GROUND = {}


def bridge_deck_ground(cfg, frame, ground):
    """With "bridge_structures": true, paint the photo deck out of the
    ground texture under each modeled bridge deck and approach
    (pixelmedia.bridges.deck_plan, paint_out_decks): river over water, the
    surrounding ground over land. Returns QA."""
    if not cfg.get("bridge_structures"):
        return {}
    from pixelmedia import bridges

    if cfg["name"] not in _DECK_GROUND:
        st = bridges.suspension_structures_cached(cfg, frame)
        _DECK_GROUND[cfg["name"]] = (bridges.deck_plan(st["buildings"], DECK_GROUND_MARGIN_M),
                                     bridges.water_local(cfg, frame))
    plan, water = _DECK_GROUND[cfg["name"]]
    qa = paint_deck_ground(ground, plan, water)
    print(f"  bridge deck ground: {qa['bridge_deck_ground_px']:,} px painted out", flush=True)
    return qa


def paint_deck_ground(ground, plan, water):
    """Paint `plan` (local m) out of ground["ground"], one crop per plan
    piece (a bridge and its approaches), through ground["to_px_arr"]; water
    (local m) decides river or land fill. {"bridge_deck_ground_px": n}."""
    from pixelmedia import bridges

    total = 0
    if plan is None or plan.is_empty:
        return {"bridge_deck_ground_px": 0}
    img = ground["ground"]
    W, H = img.size
    to_px_arr = ground["to_px_arr"]
    arr = None
    for piece in getattr(plan, "geoms", [plan]):
        x0, y0, x1, y1 = piece.buffer(DECK_GROUND_CROP_PAD_M).bounds
        cx, cy = to_px_arr(np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]))
        c0, c1 = int(max(0, np.floor(min(cx)))), int(min(W, np.ceil(max(cx))))
        r0, r1 = int(max(0, np.floor(min(cy)))), int(min(H, np.ceil(max(cy))))
        if c1 - c0 < 8 or r1 - r0 < 8:
            continue
        hole = _raster_local(piece, to_px_arr, c0, r0, c1 - c0, r1 - r0)
        if not hole.any():
            continue
        if arr is None:
            arr = np.asarray(img.convert("RGB")).copy()
        wet = _raster_local(water, to_px_arr, c0, r0, c1 - c0, r1 - r0)
        arr[r0:r1, c0:c1] = bridges.paint_out_decks(arr[r0:r1, c0:c1], hole, wet)
        total += int(hole.sum())
    if arr is not None and total:
        ground["ground"] = Image.fromarray(arr)
    return {"bridge_deck_ground_px": total}


def _raster_local(geom, to_px_arr, c0, r0, w, h):
    """Boolean (h, w) mask of local-m polygons in the texture crop whose
    top-left pixel is (c0, r0)."""
    m = Image.new("L", (w, h), 0)
    if geom is None or geom.is_empty:
        return np.zeros((h, w), bool)
    d = ImageDraw.Draw(m)
    for pg in getattr(geom, "geoms", [geom]):
        if pg.geom_type != "Polygon" or pg.is_empty:
            continue
        for k, ring in enumerate([pg.exterior, *pg.interiors]):
            c = np.asarray(ring.coords)
            x, y = to_px_arr(c[:, 0], c[:, 1])
            d.polygon(list(zip((np.asarray(x) - c0).tolist(), (np.asarray(y) - r0).tolist())),
                      fill=255 if k == 0 else 0)
    return np.asarray(m) > 0


def attach_facades(cfg, frame, buildings):
    """With "facades": "opa" in the config, give each footprint a compact
    façade from its property record (pixelmedia.facades; data from
    scripts/04f_fetch_opa.py). Footprints with no record keep today's plain
    walls, unless "facades_unmatched": "default" gives them a typology
    default. Without the option nothing changes (scenes byte-identical).
    Returns QA counts (join method, styles, materials).

    "facades": "attributes" (a town without open property records: the
    record is worked out per building, pixelmedia.facade_attrs) is not
    attached here: it counts storeys on the eave heights the roofs module
    measures, so it belongs to "building_shapes": "roofs" (roof_buildings)."""
    if cfg.get("facades") == "attributes" and cfg.get("building_shapes") != "roofs":
        raise ValueError('"facades": "attributes" needs "building_shapes": "roofs": the facade records count '
                         "storeys on the eave heights of pixelmedia.roofs")
    if cfg.get("facades") != "opa":
        return {}
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    from pixelmedia import facades
    from pixelmedia.opa import assert_no_pii

    opa = json.loads((RAW / f"{cfg['name']}_opa.geojson").read_text())
    pwd = json.loads((RAW / f"{cfg['name']}_pwd_parcels.json").read_text())
    assert_no_pii(opa)
    assert_no_pii(pwd)
    rows = []
    for f in opa["features"]:
        if not f.get("geometry"):
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        e, n = frame.to_local([lon], [lat])
        rows.append({**f["properties"], "_pt": Point(float(e[0]), float(n[0]))})
    pwd_map = {str(r["parcelid"]): str(r["brt_id"]) for r in pwd["rows"] if r.get("brt_id")}
    fps = []
    for b in buildings:
        geom = unary_union([Polygon(p[0], p[1:]) for p in b["polys"]]).buffer(0)
        fps.append({"id": b["id"], "parcel_id_num": b.get("parcel_id_num"), "address": b.get("address"), "geom": geom})
    matches = facades.join(fps, rows, pwd_map)
    default = cfg.get("facades_unmatched") == "default"
    osm_items = load_osm(cfg, frame)
    osm = facades.osm_index(osm_items) if osm_items else None  # spatial index: regions have ~10^5 footprints
    streets = load_streets(cfg, frame)
    from shapely.strtree import STRtree

    street_tree = STRtree(streets) if streets else None
    how, styles, materials, colors = Counter(), Counter(), Counter(), Counter()
    n_osm = n_front = 0
    for b, fp in zip(buildings, fps):
        rec, method = matches[fp["id"]]
        how[method or "unmatched"] += 1
        if rec is None and not default:
            continue
        osm_tags = facades.osm_match(fp["geom"], osm) if osm else {}
        style = facades.style_of(rec, b["h"]) if rec else None
        front = []
        if street_tree is not None and style in ("row_porch", "mixed_storefront"):
            # Porch and storefront bands go on street-facing walls only
            near = [streets[i] for i in street_tree.query(fp["geom"].buffer(facades.FRONT_RAY_M + 5))]
            front = facades.front_dirs(fp["geom"], near)
        spec = facades.facade_spec(rec, b["h"], fp["geom"], b["id"], osm=osm_tags, front=front)
        b["facade"] = facades.compact(spec)
        if osm_items:
            b["_facade_args"] = (rec, fp["geom"], front, osm_tags, osm)  # LiDAR parts check OSM parts
        styles[spec["style"]] += 1
        materials[spec["material"]] += 1
        colors[spec["color_source"]] += 1
        n_osm += bool(osm_tags)
        n_front += bool(front)
    total = len(buildings)
    print(f"  facades: {total - how['unmatched']:,}/{total:,} footprints matched ({dict(how)}); "
          f"styles {dict(styles.most_common())}; colour {dict(colors)}; OSM tags on {n_osm}; "
          f"street fronts on {n_front}", flush=True)
    return {"facade_join": dict(how), "facade_match_rate": round((total - how["unmatched"]) / max(total, 1), 3),
            "facade_styles": dict(styles.most_common()), "facade_materials": dict(materials.most_common()),
            "facade_colour_source": dict(colors), "facade_osm_footprints": n_osm,
            "facade_osm_items": len(osm_items), "facade_street_fronts": n_front,
            "facade_unmatched": "typology default" if default else "plain walls (no facade)"}


def load_osm(cfg, frame):
    """OSM building and building:part shapes with colour or material tags,
    in local m (data/raw/<area>_osm.json from 04g_fetch_osm.py), or []."""
    from shapely.geometry import Polygon
    from shapely.ops import polygonize, unary_union

    path = RAW / f"{cfg['name']}_osm.json"
    if not path.exists():
        return []
    items = []
    for el in json.loads(path.read_text())["elements"]:
        tags = el.get("tags") or {}
        if not (tags.get("building:colour") or tags.get("building:material")):
            continue
        rings = []
        if el["type"] == "way" and el.get("geometry"):
            rings = [el["geometry"]]
        elif el["type"] == "relation":
            rings = [m["geometry"] for m in el.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
        polys = []
        for ring in rings:
            e, n = frame.to_local([p["lon"] for p in ring], [p["lat"] for p in ring])
            pts = list(zip(e, n))
            if len(pts) >= 4 and pts[0] == pts[-1]:
                polys.append(Polygon(pts).buffer(0))
            elif len(pts) >= 2:  # relation outer ways in pieces
                from shapely.geometry import LineString

                polys.append(LineString(pts))
        lines = [p for p in polys if p.geom_type == "LineString"]
        polys = [p for p in polys if p.geom_type != "LineString"] + list(polygonize(unary_union(lines)) if lines else [])
        geom = unary_union(polys) if polys else None
        if geom is not None and not geom.is_empty and geom.area > 1:
            items.append({"geom": geom, "tags": tags, "part": "building:part" in tags})
    return items


def load_streets(cfg, frame):
    """All street centerlines in local m (data/raw/<area>_streets.geojson from
    04h_fetch_streets.py), or [] (then porch and storefront bands go on every wall)."""
    from shapely.geometry import LineString, shape

    path = RAW / f"{cfg['name']}_streets.geojson"
    if not path.exists():
        return []
    out = []
    for f in json.loads(path.read_text())["features"]:
        if not f.get("geometry"):
            continue
        g = shape(f["geometry"])
        for line in getattr(g, "geoms", [g]):
            lon, lat = np.asarray(line.coords).T[:2]
            e, n = frame.to_local(lon, lat)
            out.append(LineString(np.column_stack([e, n])))
    return out


def part_facade(b, part):
    """A LiDAR part's façade: its building's, unless an OSM building:part (or
    the building) gives this part a different colour or material (a
    tower's dark top)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from pixelmedia import facades

    if "_facade_args" not in b:
        return b.get("facade")
    rec, geom, front, osm, items = b["_facade_args"]
    pg = unary_union([Polygon(p[0], p[1:]) for p in part["polys"]]).buffer(0)
    m = facades.osm_match(pg, items)
    if not m or m == osm:
        return b["facade"]
    return facades.compact(facades.facade_spec(rec, b["h"], geom, b["id"], osm=m, front=front))


def load_lidar_grid(cfg, frame):
    """(dsm, ground, origin, struct) for the area: the cached grid
    (data/processed/<area>_lidar_grid.npz), or gridded from the LiDAR tiles
    and cached (pixelmedia.lidar.load_grid)."""
    from pixelmedia import lidar

    return lidar.load_grid(cfg, frame, raw=RAW, processed=PROCESSED)


_WOODS = {}


def woods_for(cfg, frame, buildings):
    """(weight grid, origin, block m) of leaf-off woods for the area
    (pixelmedia.lawns.woods_grid), from the LiDAR grid with building
    footprints (+1 m) left out. Computed once per area."""
    from rasterio.features import rasterize
    from shapely.geometry import Polygon

    from pixelmedia import lawns, lidar

    if cfg["name"] in _WOODS:
        return _WOODS[cfg["name"]]
    dsm, ground, origin, _ = load_lidar_grid(cfg, frame)
    shapes = []
    for b in buildings:
        for rings in b["polys"]:
            g = Polygon(rings[0], rings[1:])
            if g.is_valid and not g.is_empty:
                shapes.append((g.buffer(1.0), 1))
    tr = lidar._transform(origin, lidar.RES_M)
    bmask = rasterize(shapes, out_shape=dsm.shape, transform=tr, fill=0, dtype="uint8").astype(bool) if shapes \
        else np.zeros(dsm.shape, bool)
    with np.errstate(invalid="ignore"):
        h = np.where(bmask, np.nan, dsm - ground).astype(np.float32)
    del bmask
    forest = cfg.get("lawn_woods_mode") == "forest"
    w, block = lawns.woods_grid(h, lidar.RES_M, feather_m=lawns.WOODS_FEATHER_M if forest else 0.0)
    _WOODS[cfg["name"]] = (w, origin, block)
    return _WOODS[cfg["name"]]


def _grid_trees(dsm, ground, origin, buildings, crop=None):
    """Treetops (lawns.canopy_trees) from a LiDAR grid, optionally cropped
    to a local-meter box (minx, miny, maxx, maxy), with building footprints
    (+1 m) left out."""
    from rasterio.features import rasterize
    from shapely.geometry import Polygon

    from pixelmedia import lawns, lidar

    res = lidar.RES_M
    if crop is not None:
        c0 = max(0, int((crop[0] - origin[0]) / res)); c1 = min(dsm.shape[1], int((crop[2] - origin[0]) / res) + 1)
        r0 = max(0, int((origin[1] - crop[3]) / res)); r1 = min(dsm.shape[0], int((origin[1] - crop[1]) / res) + 1)
        if c0 >= c1 or r0 >= r1:
            return []
        dsm, ground = dsm[r0:r1, c0:c1], ground[r0:r1, c0:c1]
        origin = (origin[0] + c0 * res, origin[1] - r0 * res)
    shapes = [(Polygon(r[0], r[1:]).buffer(1.0), 1) for b in buildings for r in b["polys"]
              if Polygon(r[0], r[1:]).is_valid]
    bmask = rasterize(shapes, out_shape=dsm.shape, transform=lidar._transform(origin, res), fill=0,
                      dtype="uint8").astype(bool) if shapes else np.zeros(dsm.shape, bool)
    with np.errstate(invalid="ignore"):
        h = np.where(bmask, np.nan, dsm - ground).astype(np.float32)
    w, block = lawns.woods_grid(h, res)
    return lawns.canopy_trees(h, res, origin, w, block)


def woods_trees(cfg, frame, buildings, trees):
    """With "woods_trees": true (Nov. 3): add a stylized canopy (the
    street-tree geometry) at LiDAR treetops in woods, pixelmedia.lawns
    .canopy_trees. Frames reach past the area's own LiDAR box, so treetops
    there come from other regions' cached grids (same projection origin,
    same local meters; lawns.merge_canopy_trees). Returns trees plus the
    added ones."""
    if cfg.get("woods_trees") not in (True, "lidar"):
        return trees
    import shapely

    from pixelmedia import lawns, lidar
    from pixelmedia.lidar_tiles import grid_valid
    from pixelmedia.projection import local_frame, render_ground_polygon
    from pixelmedia.region_runner import CITY_REGIONS

    dsm, ground, origin, _ = load_lidar_grid(cfg, frame)
    own = _grid_trees(dsm, ground, origin, buildings)
    del dsm, ground
    _, own_box = lidar.lidar_region_local(cfg)
    extent = shapely.transform(render_ground_polygon(cfg),
                               lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))
    neighbors, used = [], []
    for other in CITY_REGIONS:
        path = PROCESSED / f"{other}_lidar_grid.npz"
        if other == cfg["name"] or not (REPO_ROOT / "config" / f"{other}.json").exists() or not grid_valid(path):
            continue
        ocfg = load_config(other)
        lf = local_frame(ocfg)
        if abs(lf.lon0 - frame.lon0) > 1e-9 or abs(lf.lat0 - frame.lat0) > 1e-9:
            continue
        _, obox = lidar.lidar_region_local(ocfg)
        need = obox.intersection(extent).difference(own_box)
        if need.is_empty or need.area < 100:
            continue
        z = np.load(path)
        crop = need.buffer(60.0).bounds
        neighbors.append(_grid_trees(z["dsm"], z["ground"], tuple(z["origin"]), buildings, crop))
        used.append(other)
        del z
    merged = lawns.merge_canopy_trees(own, own_box, neighbors, extent)
    added = [[e, n, r] for e, n, r in merged]
    print(f"  woods trees: {len(added):,} canopies at LiDAR treetops ({len(own):,} own, "
          f"{len(added) - len(own):,} from {', '.join(used) or 'no neighbors'})", flush=True)
    return trees + added


def texture_local(ground, xs, ys):
    """Local (e, n) meters of ground-texture pixel centers. The texture is
    Web Mercator; over a render tile local meters are a smooth function of
    its pixels, so a quadratic fitted to to_px_arr samples inverts it."""
    e0, n0, e1, n1 = ground["extent_m"]
    ee, nn = np.meshgrid(np.linspace(e0, e1, 25), np.linspace(n0, n1, 25))
    ee, nn = ee.ravel(), nn.ravel()
    px, py = ground["to_px_arr"](ee, nn)
    px, py = np.asarray(px, float), np.asarray(py, float)
    s = max(px.max() - px.min(), py.max() - py.min(), 1.0)

    def terms(x, y):
        x, y = x / s, y / s
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)

    A = terms(px, py)
    ce, *_ = np.linalg.lstsq(A, ee, rcond=None)
    cn, *_ = np.linalg.lstsq(A, nn, rcond=None)
    err = float(np.max(np.hypot(A @ ce - ee, A @ cn - nn)))
    if err > 0.25:
        raise RuntimeError(f"texture -> local fit is off by {err:.2f} m (limit 0.25 m)")
    T = terms(np.asarray(xs, float) + 0.5, np.asarray(ys, float) + 0.5)
    return T @ ce, T @ cn


def vessel_hulls(cfg, frame, region, struct, ground, origin):
    """(parts, report) for the reviewed vessels inside this area's LiDAR
    region: parts {"id": "v<vessel id>-<k>", "h", "polys"} in local m;
    report one entry per vessel (id, kind, poly, h_top, h_source, measured,
    parts). base "ground" (a hull in a dry dock) stands on the surrounding
    ground; others on the water level."""
    import shapely

    from pixelmedia import lidar, vessels

    if not cfg.get("vessels"):
        return [], []  # opt-in per area config: Old City and other scenes stay byte-identical
    data = json.loads(vessels.VESSELS.read_text()) if vessels.VESSELS.exists() else {}
    defaults = data.get("kind_defaults_m", {})
    parts, report = [], []
    for v in vessels.hulls():
        poly = shapely.transform(v["polygon"], lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))
        if poly.is_empty or not region.contains(poly.centroid):
            continue
        base = WATER_LEVEL_M
        if v.get("base") == "ground":
            b = lidar.footprint_base(poly, ground, origin, lidar.RES_M)
            base = WATER_LEVEL_M if b is None else b
        default_h = float(defaults.get(v["kind"], v["h"]))
        vp, measured = vessels.vessel_parts(poly, struct, origin, lidar.RES_M, water_level=base, default_h=default_h)
        vid = v["id"].replace("-", "")
        for k, part in enumerate(vp):
            parts.append({"id": f"v{vid}-{k}", "h": round(float(part["h"]), 2), "polys": part["polys"]})
        report.append({"id": v["id"], "kind": v["kind"], "poly": poly, "measured": measured,
                       "h_top": round(max(float(p["h"]) for p in vp), 1),
                       "h_source": "lidar (2022)" if measured else "default (assumed by kind)", "parts": len(vp)})
    return parts, report


def lidar_shaped(cfg, frame, buildings):
    """Replace buildings inside the LiDAR region with stepped parts
    (pixelmedia.lidar). Each part keeps the building id with a suffix and is
    colored from the aerial under it, so a dark tower top and a light base
    stay distinct. Buildings outside the region, or without LiDAR coverage,
    keep their single height. The height grid is cached per area."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from pixelmedia import lidar

    name = cfg["name"]
    _, region = lidar.lidar_region_local(cfg)
    dsm, ground, origin, struct = load_lidar_grid(cfg, frame)
    import time

    out, shaped, fallback, n_parts, n_terrace, stadiums = [], 0, 0, 0, 0, []
    from pixelmedia import reviewed

    excluded, stadiums_excluded = reviewed.load(reviewed.STADIUM_EXCLUSIONS), []
    t0 = time.monotonic()
    for i, b in enumerate(buildings):
        if i and i % 5000 == 0:  # downtown has ~70,000 footprints
            print(f"  lidar shapes: {i:,}/{len(buildings):,} footprints, {time.monotonic() - t0:.0f} s", flush=True)
        fp = unary_union([Polygon(p[0], p[1:]) for p in b["polys"]]).buffer(0)
        # Reviewed height overrides keep their single height
        if fp.is_empty or not region.contains(fp.centroid) or b.get("height_override"):
            out.append(b)
            continue
        base = lidar.footprint_base(fp, ground, origin, lidar.RES_M)
        parts = None if base is None else lidar.building_parts(fp, dsm, origin, lidar.RES_M, base=base,
                                                                ceiling=b.get("ceiling_m"),
                                                                typical=b.get("typical_m"))
        if not parts:
            out.append(b)
            fallback += 1
            continue
        shaped += 1
        # Seating rows skip the brick wall tint (colored(); not written to the
        # scene). Stadium stands only: elsewhere stepped roofs look like rows
        # Reviewed non-stadiums (config/stadium_exclusions.json) keep ordinary walls
        if reviewed.stadium_excluded(b["id"], excluded):
            terraces = set()
            if lidar.stand_terraces(fp, parts):
                stadiums_excluded.append(b["id"])
        else:
            terraces = lidar.stand_terraces(fp, parts)
        for k, part in enumerate(parts):
            out.append({"id": f"{b['id']}-{k}", "h": part["h"], "polys": part["polys"], "terrace": k in terraces,
                        # LiDAR parts keep their building's façade (floors line up across
                        # parts), unless OSM tags this part differently
                        **({"facade": part_facade(b, part)} if "facade" in b else {})})
            n_parts += 1
        n_terrace += len(terraces)
        if terraces:
            stadiums.append(b["id"])
    print(f"  lidar shapes: {shaped:,} shaped into {n_parts:,} parts in {time.monotonic() - t0:.0f} s", flush=True)

    # Ships, cranes and container stacks have no footprint; the class-1 grid
    # sees them (pixelmedia.lidar.structures). Ids s<region>-<part>; the
    # flag (not written to the scene) skips the brick tint in colored()
    t0 = time.monotonic()
    fps = [unary_union([Polygon(p[0], p[1:]) for p in b["polys"]]).buffer(0) for b in buildings]
    highways = highway_mask(cfg, frame)
    rails = rail_mask(cfg, frame)
    # Elevated decks (Nov. 9, the Walt Whitman's "buildings on the roadway"):
    # OSM motorway and trunk bridge ways at full deck width, for the DRPA
    # spans that City centerlines don't cover (pixelmedia.bridges)
    from pixelmedia import bridges

    decks = bridges.deck_corridors_for(cfg, frame) if cfg.get("bridge_decks") else []
    if decks:
        out, deck_parts = bridges.drop_deck_parts(out, decks)
        for b in deck_parts:
            c = Polygon(b["polys"][0][0]).centroid
            lon, lat = frame.to_wgs84(c.x, c.y)
            print(f"  deck part dropped: {b['id']} h {b['h']:.1f} m at {float(lon):.5f},{float(lat):.5f}", flush=True)
    # Reviewed part caps (config/part_caps.json): roof parts the LiDAR
    # shaped from objects the 2024 aerial shows aren't buildings (cranes)
    from pixelmedia import reviewed as _reviewed

    caps = {k: e for k, e in _reviewed.load(_reviewed.PART_CAPS).items() if e.get("area") == name}
    capped = {}
    if caps:
        heights = {b["id"]: b["h"] for b in out}
        out, capped = _reviewed.drop_capped_parts(
            out, caps, lambda lon, lat: tuple(float(v) for v in frame.to_local(lon, lat)))
        for k, ids in capped.items():
            for i in ids:
                print(f"  part capped (reviewed {k}): {i} h {heights[i]:.1f} m", flush=True)
    # "lidar_structures": false switches the search off (an area whose
    # buildings without a footprint are found another way, or not wanted).
    # "water_level_m" is the base of a structure with no ground return near
    # it; null (None) skips such a structure instead: right for a town that
    # stands 45 to 108 m above sea level and has no ships
    structures_on = cfg.get("lidar_structures", True)
    water_level = cfg.get("water_level_m", WATER_LEVEL_M)
    if highways is None and structures_on:
        print(f"  WARNING: no data/raw/{name}_highways.geojson (scripts/04d_fetch_highways.py): "
              "structures run without the highway mask, so elevated expressway decks can come through",
              flush=True)
    s_parts = lidar.structures(struct, ground, origin, lidar.RES_M, fps, water_level=water_level,
                               exclude=(highways or []) + (rails or []) + decks) if structures_on else []
    found = len({p["region"] for p in s_parts})
    s_parts, dropped_photo = photo_check(cfg, frame, s_parts)
    # Reviewed exclusions (config/structure_exclusions.json): objects the
    # 2022 LiDAR saw that the 2024 aerial shows gone but the photo check kept
    from pixelmedia import reviewed

    s_parts, dropped_reviewed = reviewed.drop_excluded_structures(
        s_parts, reviewed.load(reviewed.STRUCTURE_EXCLUSIONS),
        lambda lon, lat: tuple(float(v) for v in frame.to_local(lon, lat)))
    for k in dropped_reviewed:
        print(f"  structure dropped (reviewed exclusion {k})", flush=True)
    # Reviewed vessels (config/vessels.json, traced from the 2024 aerial):
    # one whole hull each at the water level, LiDAR-shaped where the 2022
    # LiDAR saw the same hull, else a flat hull at its kind's default
    # height; the LiDAR fragments under a hull give way (pixelmedia.vessels)
    from pixelmedia import vessels

    v_parts, v_report = vessel_hulls(cfg, frame, region, struct, ground, origin)
    if v_parts:
        s_parts, dropped_frag = vessels.drop_fragments(s_parts, [v["poly"] for v in v_report])
        print(f"  vessels: {len(v_report)} hulls ({sum(v['measured'] for v in v_report)} LiDAR-shaped), "
              f"{dropped_frag} LiDAR structure regions replaced", flush=True)
    # Renumber the kept regions so ids stay s0, s1, ...
    renum = {k: i for i, k in enumerate(sorted({p["region"] for p in s_parts}))}
    s_parts = [{**p, "region": renum[p["region"]]} for p in s_parts]
    n_regions = len(renum)
    masked_m2 = unary_union(highways).intersection(region).area if highways else 0.0
    s_area, per_region = 0.0, Counter()
    for part in s_parts:
        k = part["region"]
        out.append({"id": f"s{k}-{per_region[k]}", "h": part["h"], "polys": part["polys"], "structure": True})
        per_region[k] += 1
        s_area += sum(Polygon(p[0], p[1:]).area for p in part["polys"])
    for part in v_parts:
        out.append({"id": part["id"], "h": part["h"], "polys": part["polys"], "structure": True})
    print(f"  lidar structures: {found:,} found, {dropped_photo:,} dropped (2024 photo shows nothing), "
          f"{n_regions:,} kept as {len(s_parts):,} parts in {time.monotonic() - t0:.0f} s", flush=True)
    return out, {"lidar_buildings_shaped": shaped, "lidar_fallback_single_height": fallback,
                 "lidar_parts": n_parts, "lidar_terrace_parts": n_terrace, "lidar_stadiums": stadiums,
                 **({"lidar_stadiums_excluded": stadiums_excluded} if stadiums_excluded else {}),
                 "lidar_structures": n_regions, "lidar_structure_parts": len(s_parts),
                 "lidar_structure_area_m2": round(s_area, 1), "lidar_structures_dropped_photo": dropped_photo,
                 **({"lidar_structures_dropped_reviewed": dropped_reviewed} if dropped_reviewed else {}),
                 **({"lidar_parts_capped_reviewed": capped} if capped else {}),
                 "lidar_highway_mask": highways is not None, "lidar_highway_masked_m2": round(masked_m2, 1),
                 "lidar_rail_mask": rails is not None,
                 **({"bridge_deck_corridors": len(decks), "bridge_deck_parts_dropped": [b["id"] for b in deck_parts]}
                    if decks else {}),
                 **({"vessels": [{k: v[k] for k in ("id", "kind", "h_top", "h_source", "parts")} for v in v_report]}
                    if v_report else {}),
                 "lidar_margin_m": lidar.LIDAR_MARGIN_M}



def add_bridge_towers(cfg, frame, buildings):
    """Append the suspension-bridge tower legs (pixelmedia.bridges.tower_legs;
    "bridge_towers": true) and return their QA. Called after lidar_shaped, so
    the deck-part drop and the reviewed part caps, which run inside it, can't
    remove a leg. Each leg carries fixed_color: colored() uses the paint color
    instead of the aerial, which sees only the tower top."""
    from pixelmedia import bridges

    legs = bridges.tower_legs_for(cfg, frame)
    for b in legs:
        print(f"  bridge tower leg: {b['id']} h {b['h']} m", flush=True)
    buildings.extend(legs)
    return {"bridge_tower_legs": len(legs)} if legs else {}


def add_bridge_structures(cfg, frame, buildings, tubes, structures=None):
    """Append the suspension-bridge structures (pixelmedia.bridges
    .suspension_structures_for; "bridge_structures": true): raised deck and
    approach segments, lane lines, piers, anchorages and crossbeams to
    `buildings`, cables, hangers, truss and bracing to `tubes`. Called after
    lidar_shaped, like add_bridge_towers, so the deck-part drop and the part
    caps can't remove them. The tower legs come from add_bridge_towers and
    are not repeated. structures: a precomputed result (tests). Returns QA."""
    from pixelmedia import bridges

    st = structures if structures is not None else bridges.suspension_structures_cached(cfg, frame)
    if not st["buildings"] and not st["tubes"]:
        return {}
    qa = {}
    for eid, info in st.get("qa", {}).items():
        nb = sum(1 for b in st["buildings"] if b["id"].startswith(f"bridge-{eid}-"))
        nt = sum(1 for t in st["tubes"] if t["id"].startswith(f"bridge-{eid}-"))
        print(f"  bridge structure: {eid} buildings {nb} tubes {nt}", flush=True)
        qa[eid] = {"buildings": nb, "tubes": nt,
                   **{k: info[k] for k in ("deck_top_m", "segments", "floating", "approach") if k in info}}
    buildings.extend(st["buildings"])
    tubes.extend(st["tubes"])
    return {"bridge_structures": qa}

def colored(buildings, ground, cfg, cache=None):
    """Attach wall colors from the ground mosaic. With a cache (tiled areas),
    each building is colored once, so it looks the same in every tile."""
    out = []
    for b in buildings:
        if cache is not None and b["id"] in cache:
            color, roof = cache[b["id"]]
        elif b.get("fixed_color"):
            # Bridge tower legs: published paint color for walls and roof
            # (fixed_color is not written to the scene)
            color = roof = list(b["fixed_color"])
            if cache is not None:
                cache[b["id"]] = (color, roof)
        else:
            roof = mean_color(ground["mosaic_arr"], b["polys"], ground["to_px"]) or [150, 140, 130]
            color = wall_color(roof, b["h"], cfg.get("wall_tint"), terrace=b.get("terrace", False),
                               structure=b.get("structure", False))
            if cache is not None:
                cache[b["id"]] = (color, roof)
        facade = b.get("facade")
        if facade and facade.get("u"):
            # Tall "MASONRY" with no OSM colour: its own aerial colour, untinted
            # (pale stone stays pale; facades.facade_spec)
            facade = {**{k: v for k, v in facade.items() if k != "u"}, "w": list(roof)}
        # z0 (raised base) and roof_rgb (flat top color) are bridge-deck
        # options read by render/render.js; written only when set, so other
        # scenes stay byte-identical
        out.append({"id": b["id"], "h": b["h"], "color": color, "polys": b["polys"],
                    **({"facade": facade} if facade else {}),
                    **({"z0": b["z0"]} if b.get("z0") else {}),
                    **({"roof_rgb": list(b["roof_rgb"])} if b.get("roof_rgb") else {}),
                    # roof-tier sides drawn as roof (roof_parts); only when set
                    **({"sides": b["sides"]} if b.get("sides") else {}),
                    # what kind of part a prism is, where a reader of the scene must know: the prisms of a
                    # reviewed spire (roof_parts; pixelmedia.qa_scan stacks a steeple by it); only when set
                    **({"kind": b["kind"]} if b.get("kind") else {})})
    return out


def tubes_in_reach(tubes, reach):
    """The tubes (cables, hangers) to write into one render tile's scene:
    those whose bounding box, in local meters, meets the tile's reach. A
    bbox test can include a tube that just misses the reach; the renderer
    clips it, and missing a cable in one tile would be worse."""
    from shapely.geometry import box

    out = []
    for t in tubes:
        e = [p[0] for p in t["pts"]]
        n = [p[1] for p in t["pts"]]
        if box(min(e) - t["r"], min(n) - t["r"], max(e) + t["r"], max(n) + t["r"]).intersects(reach):
            out.append(t)
    return out


def load_trees(cfg, frame):
    raw_trees = json.loads((RAW / f"{cfg['name']}_trees.geojson").read_text())
    tlon, tlat, tr = [], [], []
    for feat in raw_trees["features"]:
        if not feat.get("geometry"):
            continue
        lon, lat = feat["geometry"]["coordinates"][:2]
        tlon.append(lon)
        tlat.append(lat)
        tr.append(tree_radius_m(feat["properties"].get("tree_dbh")))
    te, tn = frame.to_local(tlon, tlat)
    return [[round(e, 2), round(n, 2), round(r, 2)] for e, n, r in zip(te, tn, tr)]


# ---------------------------------------------------------------- step caches
#
# Results that take minutes and change only with their inputs are kept
# beside the LiDAR grid, as data/processed/<area>_cache_<step>.npz (ignored
# by git, like the grid): the roofs (pixelmedia.roofs, one to two minutes),
# the LiDAR trees (up to a minute) and the whole-area photo after each slow
# photo step (true-ortho, shadows, lawns: five to twelve minutes together,
# 380 MB each for Media). A result is reused only for the same question. A
# step's key (step_key) is a hash of
#   - its settings;
#   - the content of every file it reads (not the files' times: a file
#     written again with the same bytes asks the same question);
#   - the code that runs it (step_code): the functions of this script named
#     for the step in STEP_FUNCTIONS with everything in this file they use,
#     and every module of the package those import, directly or through
#     other modules. Code as the interpreter reads it: a comment, a
#     docstring or a blank line more is the same code (_code_text). And the
#     code that runs: read once, when the build starts, not when a key is
#     made minutes later ("the code a key holds", below);
#   - the versions of the libraries the results are computed with
#     (KEY_LIBRARIES);
#   - the keys of the steps it builds on, and a digest of what it is handed
#     from outside the steps (digest): the buildings' plans and flags, a
#     raster, the photo that becomes the texture.
# Anything else recomputes the step and everything after it. The code part
# is read off the code: a function a step starts to call, a constant it
# starts to use, a module that starts to import another are found without
# anyone listing them. What is still written down by hand, where each key
# is made (shaped_roofs, roof_buildings, lidar_trees, area_photo,
# ground_key):
#   - which functions make a step (STEP_FUNCTIONS);
#   - each step's settings and files: a step that starts to read a new
#     config key or file must name it there;
#   - what a step is handed: it reaches the key through digest, by the one
#     way in that each of those functions names (area_photo: `handed`).
# The functions between the steps (roof_buildings, area_buildings,
# scene_trees, main_single, main_tiled) are in no key and need not be: what
# they hand to a step is in that step's key as it arrives, whatever they
# did to it; and the one result that leaves the steps as a file, the
# texture, is written by its own step (scene_ground). (The water-bodies
# file is no cached result: every build writes it anew from what the photo
# steps made, which travels with their cached photos: area_photo's `made`.)
# (STEP_VERSIONS is a number per step to raise for a reason the key cannot
# see.) PM_NO_CACHE=1 ignores the caches (and rewrites them). Deleting any
# of the files is safe: the next build redoes what it needs.

SRC = REPO_ROOT / "src" / "pixelmedia"
PACKAGE = "pixelmedia"
# Raise a step's number to throw its cached results away for a reason its key cannot see
STEP_VERSIONS = {"roofs": 1, "buildings": 1, "trees": 1, "photo": 2, "true_ortho": 1, "ground_fills": 1, "shadows": 3,
                 "strip_balance": 1, "tone": 2, "lawns": 2, "water_paint": 1, "rail_paint": 1, "landcover_px": 1,
                 "ground": 1}
# The functions of this script that make each step's result. A step's key
# holds their source and the source of everything in this file they use
# (functions and constants, found by name), but not what belongs to another
# step: where one step's function calls another's, the other's key is passed
# as "upstream" instead. area_photo runs the photo steps one after the
# other, so it is part of each of their keys: what it does between two steps
# changes what the later one is handed.
STEP_FUNCTIONS = {
    "roofs": ("shaped_roofs",),
    "buildings": ("reviewed_roofs", "building_plans"),
    "trees": ("lidar_trees",),
    "photo": ("area_photo", "photo_as_fetched"),
    "true_ortho": ("area_photo", "_true_ortho_step"),
    "ground_fills": ("area_photo", "_ground_fills_step"),
    "shadows": ("area_photo", "_shadows_step"),
    "strip_balance": ("area_photo", "_strip_balance_step"),
    "tone": ("area_photo", "_tone_step"),
    "lawns": ("area_photo", "_lawns_step"),
    "water_paint": ("area_photo", "_water_paint_step"),
    "rail_paint": ("area_photo", "_rail_paint_step", "rail_paint_options"),
    "landcover_px": ("landcover_on_pixels",),
    "ground": ("scene_ground", "save_ground_texture"),
}
# Not followed when a step's code is collected, because no result can change
# with them (a key that changes without a result costs a rebuild of minutes):
# - what makes the keys. What it does shows in the key it returns; were
#   step_key's source (and with it STEP_FUNCTIONS and STEP_VERSIONS) part of
#   the keys, raising one step's number would recompute every step. The
#   same goes for what gathers a key's settings, files and digests;
# - what stores, sweeps and logs (a changed log text in cache_read used to
#   recompute the whole build). A change of how a result is laid out in its
#   file that an old file would not survive is what STEP_VERSIONS is for;
# - what only checks and raises (the photo's tiles against the manifest).
# What shapes a stored result stays in the keys: pack_geometries,
# unpack_geometries, pack_made, unpack_made, _jsonable, _brief_lean_model.
# (bands_key gathers a setting: the key of the photo's bands, which holds
# the code that reads them; the steps that read the bands hold it, and
# pixelmedia.ndvi does not ride into the keys of the steps that do not.)
NOT_IN_KEYS = (
    "step_key", "step_code", "code_snapshot", "digest", "library_versions", "_file_key", "_file_hash", "_file_state",
    "_area_settings", "_area_files", "AREA_KEYS", "photo_manifest", "PHOTO_MANIFEST_KEYS", "photo_tiles", "_TILE_NAME",
    "JOB_NAMES", "bands_key",
    "cache_file", "cache_has", "cache_read", "cache_write", "written_beside", "written_together",
    "sweep_temporaries", "_process_runs", "_temporary", "PROCESSED", "peak_memory_mb",
)
# The libraries whose versions are part of every key (None for one that is not installed)
KEY_LIBRARIES = ("numpy", "scipy", "shapely", "rasterio", "Pillow")
# Config keys that fix where things are (lattice, ground polygon, datum)
AREA_KEYS = ("name", "bbox_wgs84", "projection_origin", "camera", "max_height_m", "clip_frames_to_area",
             "clip_to_city", "imagery_zoom", "imagery", "lidar", "wgs84_to_nad83_m", "footprints")

# What the key functions have read of the data files, per state of the file
# (path, size, times): a file is hashed once a process, however many keys ask
# for it, and again as soon as it changes. (Code is another matter: it is
# read once and kept, see "the code a key holds".)
_READ = {}


def _file_state(path):
    """A file's path, size and times: what tells that it may have changed.
    The inode change time is part of it, because a file written again with
    other bytes can be given its old size and modification time, but not
    its old change time."""
    s = os.stat(path)
    return (str(path), s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _file_hash(path):
    """sha256 of a file's content (0.1 s for Media's 183 MB LiDAR grid)."""
    import hashlib

    state = ("content", *_file_state(path))
    if state not in _READ:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        _READ[state] = h.hexdigest()
    return _READ[state]


def _file_key(path):
    """[name, size, sha256 of the content] of a file, for a cache key;
    [name, None, None] for a file that is not there. Not its modification
    time and not its folder: the same bytes under the same name are the
    same input wherever and whenever they were written."""
    p = Path(path)
    if not p.exists():
        return [p.name, None, None]
    return [p.name, p.stat().st_size, _file_hash(p)]


def _jsonable(value):
    """json.dumps default: numpy scalars and arrays as plain values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def digest(*values):
    """sha256 over things a step is handed, for its key: plain data (None,
    booleans, numbers, strings; lists, tuples and dicts of them), shapely
    geometries (their WKB, to the last bit) and numpy arrays (type, shape
    and bytes), in the order given. Anything else raises TypeError: a key
    cannot follow what it cannot read.

    A step's key holds its settings, files, code and the keys of the steps
    before it; what a function between the steps hands it besides (the
    buildings' plans and flags, a raster made on the way) used to be in no
    key, so the same key was served for other plans. The digest of what is
    handed goes into the key's `upstream` list, beside the key of the step
    that made it (area_photo, lidar_trees, ground_key)."""
    import hashlib

    from shapely.geometry.base import BaseGeometry

    h = hashlib.sha256()

    def feed(x):
        if isinstance(x, BaseGeometry):
            data = x.wkb
            h.update(b"g%d:" % len(data))
            h.update(data)
        elif isinstance(x, np.ndarray):
            if x.dtype.hasobject:
                raise TypeError("digest: an array of Python objects cannot be part of a cache key")
            h.update(f"a{x.dtype.str}{x.shape}:".encode())
            h.update(np.ascontiguousarray(x).data)
        elif isinstance(x, np.generic):
            feed(x.item())
        elif isinstance(x, dict):
            h.update(b"{")
            for key in sorted(x, key=str):
                feed(str(key))
                feed(x[key])
            h.update(b"}")
        elif isinstance(x, (list, tuple)):
            h.update(b"[")
            for item in x:
                feed(item)
            h.update(b"]")
        elif x is None or isinstance(x, (bool, int, float, str)):
            h.update(f"{type(x).__name__}:{x!r};".encode())
        else:
            raise TypeError(f"digest: a {type(x).__name__} cannot be part of a cache key (plain data, shapely "
                            "geometries and numpy arrays can)")

    for value in values:
        h.update(b"|")
        feed(value)
    return h.hexdigest()


def library_versions():
    """{library: installed version} for KEY_LIBRARIES; None for a library
    that is not installed (the project has no scipy today: a key made
    without it is not the key of a build with it)."""
    if "libraries" not in _READ:
        from importlib import metadata

        found = {}
        for name in KEY_LIBRARIES:
            try:
                found[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                found[name] = None
        _READ["libraries"] = found
    return dict(_READ["libraries"])


def _package_imports(node):
    """[(name bound, module of the package)] for one import statement of
    the syntax tree, [] when it imports nothing of the package. "from
    pixelmedia import x" may name a module or something else: the caller
    keeps the names that are module files."""
    import ast

    out = []
    if isinstance(node, ast.Import):
        for a in node.names:
            parts = a.name.split(".")
            if parts[0] == PACKAGE and len(parts) > 1:
                out.append((a.asname or PACKAGE, parts[1]))
    elif isinstance(node, ast.ImportFrom):
        parts = node.module.split(".") if node.module else []
        if node.level == 1 or (node.level == 0 and parts[:1] == [PACKAGE]):
            rest = parts if node.level == 1 else parts[1:]
            out += [(a.asname or a.name, rest[0] if rest else a.name) for a in node.names]
    return out


# ---- the code a key holds
#
# A step's result is made by the code that is loaded, and its key must hold
# that code, not whatever lies on disk when the key is made: the photo
# steps' keys are made minutes into a build and the texture's at its end,
# and a file saved in between used to lend its key to the old code's result,
# which the next build then took for the new code's. So the code is read
# once:
#   - this file: its text as it was when it was loaded (_SCRIPT_BYTES);
#   - a module of the package: when it is first asked for, after it has been
#     imported (so that what is read is what runs), and never again in this
#     process. A build of cached steps asks for every step's code at its
#     start (code_snapshot), so nothing is read later.
# What cannot be told is refused: a module that was already loaded when its
# file is read, and whose file was saved after this script was loaded, may
# run either code (_module_info). At its end the build says which files are
# no longer what it read (code_changes): its results carry the keys of the
# code that ran, and the next build starts from the files as they are then.
_CODE = {"since": _LOADED_AT, "modules": {}, "files": {}}


def _code_text(tree):
    """A syntax tree written out again by the interpreter, without its
    docstrings: the code as it runs. Comments, docstrings, blank lines and
    line breaks are not part of it, so they are not part of any key (a
    remark added to sources.py used to recompute every step: 23 minutes); a
    changed statement is. (The tree handed in loses its docstrings.)"""
    import ast

    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and body \
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def _script_index():
    """(definitions, aliases) of this file as it was loaded (_SCRIPT_BYTES).
    definitions: {name: (its code (_code_text), names it uses, modules of
    the package it imports)} for every function, class and constant defined
    at the top level; aliases: {name: module of the package} for the names
    the top-level imports bind (RAW, imagery, REPO_ROOT, ...)."""
    import ast
    import hashlib

    if "script" not in _CODE:
        definitions, aliases = {}, {}
        for node in ast.parse(_SCRIPT_BYTES).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                aliases.update(_package_imports(node))
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [n.id for t in targets for n in ast.walk(t)
                         if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
            else:
                continue
            source = _code_text(node) + "\n"
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            imported = {module for sub in ast.walk(node) if isinstance(sub, (ast.Import, ast.ImportFrom))
                        for _, module in _package_imports(sub)}
            for name in names:
                before = definitions.get(name, ("", set(), set()))  # a name defined twice: both definitions
                definitions[name] = (before[0] + source, before[1] | used, before[2] | imported)
        _CODE["script"] = (definitions, aliases)
        _CODE["files"][_SCRIPT_PATH] = hashlib.sha256(_SCRIPT_BYTES).hexdigest()
    return _CODE["script"]


def _module_files(name):
    """The files of the package's module `name` under SRC: [<name>.py], or
    every .py file of a folder of modules (SRC/<name>/ with an __init__.py;
    there is none today), or [] when the package has no such module."""
    path = SRC / f"{name}.py"
    if path.exists():
        return [path]
    return sorted((SRC / name).rglob("*.py")) if (SRC / name / "__init__.py").exists() else []


def _module_info(name):
    """(sha256 of the module's code (_code_text: its statements, not its
    comments and docstrings), the modules of the package it imports
    anywhere, also inside functions), or None when the package has no such
    module. A folder of modules counts as one module: every .py file under
    it.

    Read once in a process, and after the module has been imported: what is
    read is then the code that runs, whatever is saved later. Two cases
    cannot be told and raise RuntimeError: the file changed while it was
    being imported and read; or the module was loaded before, from this very
    file, and the file was saved after this script was loaded (_CODE
    "since"): the loaded code may be the one before. (A copy of the package
    that no loaded module comes from, as tests and tools read through SRC,
    is read as it lies.)"""
    import ast
    import hashlib
    import importlib

    known = _CODE["modules"]
    at = (str(SRC), name)
    if at in known:
        return known[at]
    files = _module_files(name)
    if not files:
        known[at] = None
        return None
    module_name = PACKAGE if name == "__init__" else f"{PACKAGE}.{name}"
    loaded_before = module_name in sys.modules
    before = [_file_state(f) for f in files]
    if not loaded_before:
        try:
            importlib.import_module(module_name)
        except Exception:  # a module that cannot be imported cannot run either: its file is read as it lies
            pass
    data = [f.read_bytes() for f in files]
    states = [_file_state(f) for f in files]
    origin = getattr(sys.modules.get(module_name), "__file__", None)
    if origin is not None and any(Path(origin).resolve() == f.resolve() for f in files):
        # these files are the loaded module's own
        saved_late = [f for f, state in zip(files, states) if max(state[2], state[3]) > _CODE["since"]]
        if (loaded_before and saved_late) or (not loaded_before and states != before):
            which = ", ".join(_code_name(f) for f in (saved_late or files))
            raise RuntimeError(
                f"{which} was saved after this build started, and the module is loaded: the build cannot tell which "
                "of the two it runs, and a result cached now could carry the key of code that did not make it. "
                "Start the build again")
    code, imports = hashlib.sha256(), set()
    path = SRC / f"{name}.py"
    for f, content in zip(files, data):
        _CODE["files"][f] = hashlib.sha256(content).hexdigest()
        tree = ast.parse(content)
        # inside a folder "from . import x" names a sibling; "from .. import x" names a module of the package
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 2 and f != path:
                imports |= {(node.module or a.name).split(".")[0] for a in node.names}
            elif isinstance(node, (ast.Import, ast.ImportFrom)) and (f == path or getattr(node, "level", 0) == 0):
                imports |= {module for _, module in _package_imports(node)}
        code.update(f"{f.relative_to(SRC).as_posix()}\n{_code_text(tree)}\n".encode())
    known[at] = (code.hexdigest(), sorted(imports - {name}))
    return known[at]


def _package_names():
    """The names the package's own __init__.py binds at its top level
    (none today): "from pixelmedia import <one of them>" imports no module
    file."""
    import ast

    at = (str(SRC), "names of __init__")
    if at not in _CODE["modules"]:
        names = set()
        for node in ast.parse((SRC / "__init__.py").read_bytes()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names |= {(a.asname or a.name).split(".")[0] for a in node.names}
            else:
                names |= {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        _CODE["modules"][at] = names
    return _CODE["modules"][at]


def _code_name(path):
    """A code file's name for a message: its path in the repository, or, for
    a file outside it (a copy read through SRC), from its package's folder
    on (the bare file name for a copy of this script)."""
    path = Path(path).resolve()
    for root in (REPO_ROOT, SRC.parent):
        try:
            return path.relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    return path.name


def step_code(step):
    """The code a step's key holds: {"script": {name: sha256 of its code},
    "modules": {module: sha256 of its code}}; code as _code_text writes it:
    the statements, without comments and docstrings.

    script: the step's functions (STEP_FUNCTIONS) and every function, class
    and constant of this file they use, directly or through one another,
    found by name in the syntax tree. The functions of other steps are not
    followed (their own keys hold them), nor is what no result can change
    with (NOT_IN_KEYS: the making of keys, the storing, the logging). A
    local variable that happens to have the name of something defined in
    this file pulls that in too: more code than needed, never less.
    modules: every module of the package that code imports, at the top of
    this file or inside a function, and every module those import in turn
    (also inside functions): the import closure, read from SRC as files.
    Both are the code as it was read once (see "the code a key holds"), not
    as it lies on disk when the key is made. FileNotFoundError when SRC
    does not hold the package, or lacks a module the closure imports: a key
    without the code that runs would be served for any code."""
    import hashlib

    definitions, aliases = _script_index()
    own = STEP_FUNCTIONS[step]
    missing = [name for name in own if name not in definitions]
    if missing:
        raise KeyError(f"STEP_FUNCTIONS[{step!r}] names {missing}, which this script does not define")
    others = ({name for other, names in STEP_FUNCTIONS.items() if other != step for name in names}
              | set(NOT_IN_KEYS)) - set(own)
    script, modules, todo = {}, set(), list(own)
    while todo:
        name = todo.pop()
        if name in script or name in others:
            continue
        source, used, imported = definitions[name]
        script[name] = hashlib.sha256(source.encode()).hexdigest()
        modules |= imported | {aliases[u] for u in used if u in aliases}
        todo.extend(u for u in used if u in definitions)
    if _module_info("__init__") is None:
        raise FileNotFoundError(
            f"{SRC / '__init__.py'} is not there: the cache keys read the package's code from that folder, and "
            "a key with no module code in it would be served for any code. SRC must be the folder the package "
            "is loaded from (a checkout installed as a link, not as a copy)")
    found, todo = {}, sorted(modules | {"__init__"})
    while todo:
        name = todo.pop()
        if name in found:
            continue
        info = _module_info(name)
        if info is None:
            if name in _package_names():  # "from pixelmedia import x" for something its __init__.py defines
                continue
            raise FileNotFoundError(
                f"the code of step {step!r} imports {PACKAGE}.{name}, and {SRC / (name + '.py')} is not there: "
                "its code would be missing from the step's cache key")
        found[name] = info[0]
        todo.extend(info[1])
    return {"script": dict(sorted(script.items())), "modules": dict(sorted(found.items()))}


def code_snapshot():
    """{step: step_code(step)} for every cached step: all the code the keys
    of a build hold, read now and once. A build of cached steps calls this
    first (main_single, main_tiled), before the minutes of work, so that
    every key it makes later holds the code as the build started with it.
    (A key asked for without it reads what it needs then, under the same
    rules: see _module_info.)"""
    return {step: step_code(step) for step in STEP_FUNCTIONS}


def code_changes():
    """The code files that are no longer what the keys of this process hold
    (changed or gone since they were read), by name (_code_name), sorted:
    what the build says at its end. Its results are cached under the keys of
    the code that ran; the next build reads the files as they are then."""
    import hashlib

    changed = []
    for path, was in _CODE["files"].items():
        try:
            now = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            now = None
        if now != was:
            changed.append(_code_name(path))
    return sorted(changed)


def forget_code():
    """Forget the modules that were read: the next key reads the files as
    they lie then, as a new process would. For tests and tools that change
    code files and ask for keys in one process; a build never calls it.
    (This script's own text stays as it was loaded: that is what runs.)"""
    _CODE["modules"].clear()
    _CODE["files"] = {path: digest for path, digest in _CODE["files"].items() if path == _SCRIPT_PATH}
    _CODE["since"] = time.time_ns()


class _StepModules:
    """STEP_MODULES: {step: the modules of the package its key holds}, read
    off the code when asked (step_code), not kept by hand."""

    def __getitem__(self, step):
        return tuple(step_code(step)["modules"])

    def get(self, step, default=None):
        return self[step] if step in STEP_FUNCTIONS else default

    def __contains__(self, step):
        return step in STEP_FUNCTIONS

    def __iter__(self):
        return iter(STEP_FUNCTIONS)

    def __len__(self):
        return len(STEP_FUNCTIONS)

    def keys(self):
        return STEP_FUNCTIONS.keys()

    def items(self):
        return [(step, self[step]) for step in STEP_FUNCTIONS]


STEP_MODULES = _StepModules()


def step_key(step, settings, files=(), upstream=()):
    """The cache key of one step: a hash of its settings (JSON-able), the
    content of the files it reads (_file_key), the code that runs it
    (step_code), the libraries' versions (library_versions) and the keys of
    the steps it builds on."""
    import hashlib

    body = {"step": step, "version": STEP_VERSIONS.get(step, 1), "settings": settings,
            "files": [_file_key(f) for f in files], "code": step_code(step), "libraries": library_versions(),
            "upstream": list(upstream)}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def cache_file(cfg, step):
    return PROCESSED / f"{cfg['name']}_cache_{step}.npz"


def cache_has(cfg, step, key):
    """Is the step's cached result the one for `key`? Reads only the key."""
    path = cache_file(cfg, step)
    if os.environ.get("PM_NO_CACHE") == "1" or not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return "key" in z.files and str(z["key"]) == key
    except Exception:  # a truncated or foreign file is no cache
        return False


def cache_read(cfg, step, key, names=None):
    """{name: array} of the step's cached result for `key` (all arrays, or
    `names`), or None when there is none. A file that holds the key but
    cannot be read through (damaged on disk: the archive's index is whole,
    an array's bytes are not) is no cache either: it is said, and the step
    is computed again and written anew."""
    if not cache_has(cfg, step, key):
        return None
    path = cache_file(cfg, step)
    try:
        with np.load(path, allow_pickle=False) as z:
            wanted = list(names) if names is not None else [n for n in z.files if n != "key"]
            if any(n not in z.files for n in wanted):
                return None  # a file laid out differently (an earlier version of this script): recompute
            return {k: z[k] for k in wanted}
    except Exception as exc:  # zipfile.BadZipFile (a bad checksum), OSError, ValueError (a broken array header)
        print(f"  cache: data/processed/{path.name} cannot be read ({type(exc).__name__}: {exc}); "
              f"the step is computed again", flush=True)
        return None


@contextlib.contextmanager
def written_beside(path):
    """A temporary path beside `path` to write to: renamed onto `path` when
    the block ends without an error, removed otherwise. A build that fails
    or is killed while it writes leaves the file of the build before it,
    whole, under the real name. The temporary name holds the writer's
    process id (.<name>.<pid>.part), so what a killed build leaves behind
    can be told from a file another build is writing (sweep_temporaries)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextlib.contextmanager
def written_together(*paths):
    """written_beside for files that belong together (a scene and its
    texture): yields {path: temporary path}; when the block ends without an
    error the temporaries are renamed onto their paths one right after the
    other, in the order given; otherwise all are removed and nothing is
    replaced."""
    paths = [Path(path) for path in paths]
    with contextlib.ExitStack() as stack:
        temporary = {}
        for path in reversed(paths):  # the stack leaves in reverse: the first path is renamed first
            temporary[path] = stack.enter_context(written_beside(path))
        yield temporary


def _process_runs(pid):
    """Does a process with this id exist? (Unix. Elsewhere: yes, so that
    nothing is ever removed on a guess.)"""
    if os.name != "posix":
        return True
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):  # no such process; no process id is that large
        return False
    except OSError:  # it exists and belongs to someone else
        return True
    return True


def _temporary(area=None):
    """The pattern of the temporary files a build that died can have left,
    with the writer's process id as its one group: .<name>.<pid>.part
    (written_beside) for the names this build itself writes, and nothing
    else. For an area, in data/processed: its step caches
    (<area>_cache_<step>.npz, also under .<area>_cache_<step>.<pid>.npz,
    the name cache files were written under before), its scene, texture,
    QA file, tile index and water-bodies file. Without an area, in a render
    tile folder (data/processed/<area>/tiles): the tiles' scenes and
    textures.

    Any other hidden file stays, whatever it ends in: another area's
    temporary in the shared folder (its own build sweeps it), another
    module's (pixelmedia.ndvi writes .<area>_bands.<pid>.npz), a copy the
    owner put aside under a name that ends in a date."""
    if area is None:
        return re.compile(r"\.t_\d+_\d+(?:\.json|_ground\.jpg)\.(\d+)\.part")
    steps = "|".join(sorted({*STEP_FUNCTIONS, *(f"photo_{s}" for s in PHOTO_STEPS)}))
    stem = f"{re.escape(area)}_cache_(?:{steps})"
    names = r"scene\.json|ground\.jpg|qa\.json|tiles\.json|water_bodies\.geojson"
    return re.compile(rf"\.(?:{stem}\.npz|{re.escape(area)}_(?:{names}))\.(\d+)\.part|\.{stem}\.(\d+)\.npz")


def sweep_temporaries(folder, area=None):
    """Remove the temporary files that builds of `area` which died while
    writing left in `folder` (for Media's photo steps 380 to 397 MB each,
    on a disk that is nearly full): the files named as this build names its
    own temporaries (_temporary) whose process is gone. Without an area:
    those of a render tile folder. A file whose process still runs is
    another build at work and stays, and so does a process id that was
    handed out again (a leak, never a loss). Only plain files and links
    are removed (a link's target stays). Returns the names removed."""
    removed = []
    folder = Path(folder)
    if not folder.is_dir():
        return removed
    pattern = _temporary(area)
    for path in sorted(folder.iterdir()):
        found = pattern.fullmatch(path.name)
        if found and (path.is_file() or path.is_symlink()) \
                and not _process_runs(int(next(g for g in found.groups() if g is not None))):
            path.unlink(missing_ok=True)
            removed.append(path.name)
    if removed:
        print(f"  cache: removed {len(removed)} temporary file{'' if len(removed) == 1 else 's'} of a build that "
              f"did not finish ({', '.join(removed[:3])}{', ...' if len(removed) > 3 else ''})", flush=True)
    return removed


def cache_write(cfg, step, key, *, compressed=False, **arrays):
    """Store a step's result under `key` (written beside, then renamed, so
    an interrupted build leaves no half file under the real name; what an
    earlier build that was killed left beside it is removed first).
    compressed: for arrays that compress well (the land cover classes)."""
    path = cache_file(cfg, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    sweep_temporaries(path.parent, cfg["name"])
    with written_beside(path) as tmp:
        with open(tmp, "wb") as f:
            (np.savez_compressed if compressed else np.savez)(f, key=np.array(key), **arrays)


def _area_settings(cfg):
    return {k: cfg.get(k) for k in AREA_KEYS}


def _area_files(cfg, *suffixes):
    """Files most steps read: the LiDAR grid, the land cover, the boundary
    the ground polygon is cut with, and data/raw/<area>_<suffix>."""
    from pixelmedia import landcover, lidar
    from pixelmedia.projection import CITY_LIMITS

    return [lidar.grid_cache_path(cfg), landcover.path(cfg), CITY_LIMITS,
            *(RAW / f"{cfg['name']}_{s}" for s in suffixes)]


def peak_memory_mb():
    """This process's peak resident memory in MB (ru_maxrss is bytes on
    macOS and kilobytes on Linux)."""
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10))


# ---------------------------------------------------------------- roofs, facades from attributes
#
# "building_shapes": "roofs" (Media, Nov. 24). pixelmedia.roofs replaces
# lidar_shaped: it decides which footprints are buildings (a footprint with
# no roof is dropped, never drawn as a default-height box), moves each
# structure onto its roof, adds the roofs no footprint covers and shapes
# every building into prisms: "body" and "block" (walls, with the facade),
# "roof" (one tier of a pitched roof: no facade, roof-colored sides),
# "gable" (the wall slab at a gable end: wall color, no window grid) and,
# only from a reviewed roof shape, "spire" (a tapering prism of a steeple:
# wall color, no window grid; the scene item says "kind": "spire").
# pixelmedia.lidar.structures is not run: the roofs module's added roofs
# cover the same ground with better tests (hedges, crowns, road decks), and
# only inside the ground the frames show.
#
# Single places no rule gets right are corrected through reviewed lists
# (pixelmedia.reviewed; an entry that cannot do what it says stops the build):
#   config/roof_shapes.json           round plans and spires, handed to the
#                                     roofs step (reviewed_roof_shapes: part
#                                     of the roofs' key by what is handed)
#   config/structure_exclusions.json  a hedge the roof tests took for a building
#   config/height_overrides.json      a cap on a footprint's parts
#   config/part_caps.json             a cap on the parts near a point
#   config/photo_overrides.json       a building wrongly taken for newer than
#                                     the photo, or wrongly not
# The last four act on the buildings as the roofs step made them
# (reviewed_roofs), before anything is placed around them; their files are
# part of the buildings' key (reviewed_roofs_files).
#
# Scene ids. Every prism is its own scene building, "<objectid>-<k>" with k
# its index among the building's parts, as lidar_shaped names its parts (so
# scripts/18_qa_scan.py finds the footprint, and reviewed.drop_capped_parts
# its <digits>-<digits> form). A building the LiDAR found and no footprint
# covers is "s<id>-<k>", the form of a LiDAR structure: the QA scan lists
# those under "structures", and nothing mistakes one for a footprint.

# Roof color when the photo cannot say (a prism off the photo)
ROOF_FALLBACK_RGB = [128, 124, 120]
# "roof_tier_sides": how the sides of a pitched roof's tiers are drawn.
#   "lit" (default)  like walls, lit by the renderer's sun, in
#                    roofs.riser_color of the tier's mean photo color. The
#                    two slopes a frame shows come out lighter and darker
#                    than the photo on the tiers' tops (the sun's side keeps
#                    0.63 of a color, the west side 0.32), so a roof is
#                    striped tier by tier.
#   "photo"          unlit, wearing what their tops wear ("sides": "roof" in
#                    the scene, render.js): the photo along their own
#                    outline, so that the stack of tiers is one surface
#                    carrying the roof's picture, its form showing in the
#                    outline and in the photo's own light; or, for a
#                    building with a flat roof color (one that is newer
#                    than the photo: roof_parts), that color. Those tiers
#                    were left "lit" at first, so that their form would
#                    show, and every pitched roof with a flat color came out
#                    striped (518 prisms on 122 buildings of Media, when
#                    every building the LiDAR found alone had one). Unlit in
#                    one even color the stripes were gone and so was the
#                    roof's form: what shows it now is the tone each tier's
#                    flat color has by its height (ROOF_TONE_SHARE).
ROOF_TIER_SIDES = ("lit", "photo")
# A building newer than the photo wears a flat roof color (roof_parts). One
# color over a roof built of tiers leaves it without ridge and shading: a
# flat slab with a gabled outline (33 of Media's 48 such buildings; the row
# at 600 North Olive Street catches the eye at once). So each tier takes a
# tone by the height its top lies at: the flat color darker at the roof's
# eaves, rising evenly to as much lighter at its ridge, on the tier's top
# and on its sides alike (roof_tones). How much darker and lighter follows
# the roof's rise from its eaves to its ridge: ROOF_TONE_SHARE of the color
# on a roof that rises ROOF_TONE_FULL_RISE_M or more, and on a lower roof
# the part of that share that its rise is of that height. A house roof
# (2.5 m and more) runs from a sixth darker to a sixth lighter; a porch
# roof that rises one meter gets 0.4 of that, a lean-to that rises half a
# meter a fifth. So two bands never lie further apart than a fifteenth of
# the color for every half meter between their tops, however few tiers a
# roof has: 7 levels of Media's grey for a tier of half a meter (the
# largest step on Media's roofs is 8 levels).
# Where the numbers come from. At first every tiered roof took a tenth,
# whatever its rise (audit/phaseB3/finish-shapes, pictures r02_*): a lean-to
# of one tier then stepped 20 levels and a house roof of nine tiers 2 a
# tier, and a larger share showed the two or three bands of the low roofs
# as a pattern at twice the map's scale. The houses were held at a tenth
# for the low roofs' sake: a spread of 16 levels of brightness over a roof,
# where the pitched roofs that wear the photo show 85. The review of Nov.
# 25, 2026 measured the swing by the rise on rendered frames
# (audit/phaseB3/review-finish, pictures b07_*, data
# b07_variant_spreads.json): with a sixth, in full from 2.5 m on, the
# houses that rise 2.3 m or more go from a spread of 17 levels to 27 and
# the six roofs that rise under 1.5 m from 12.5 to 11. The tones lie evenly
# about the flat color, so the mean over a roof's bands is that color.
# Flat roofs and every building that wears the photo are not touched.
ROOF_TONE_SHARE = 1 / 6
ROOF_TONE_FULL_RISE_M = 2.5


def pack_geometries(value):
    """JSON text of plain data that holds shapely geometries (the result of
    pixelmedia.roofs.build): each geometry as {"__wkb__": hex}, exact to the
    last bit. unpack_geometries reverses it. (Not a pickle: a cache file is
    then data whatever wrote it, and survives a change of shapely.)"""
    from shapely.geometry.base import BaseGeometry

    def encode(x):
        if isinstance(x, BaseGeometry):
            return {"__wkb__": x.wkb_hex}
        if isinstance(x, dict):
            return {str(k): encode(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [encode(v) for v in x]
        return x

    return json.dumps(encode(value), default=_jsonable)


def unpack_geometries(text):
    """The data pack_geometries wrote, its geometries shapely again (tuples
    come back as lists)."""
    from shapely import wkb

    def decode(x):
        if isinstance(x, dict):
            if len(x) == 1 and "__wkb__" in x:
                return wkb.loads(x["__wkb__"], hex=True)
            return {k: decode(v) for k, v in x.items()}
        if isinstance(x, list):
            return [decode(v) for v in x]
        return x

    return decode(json.loads(text))


def shaped_roofs(cfg, log=print, handed=None):
    """(built, key, seconds): pixelmedia.roofs.for_area(cfg), from the cache
    when nothing it depends on has changed (seconds is then None).

    What the key must be told: a config key or a file the roofs start to
    read is named in the settings and `files` below. The roofs read the
    photo's red and near-infrared bands by themselves (roofs.area_inputs
    asks pixelmedia.ndvi.for_area): the bands' own key is among the
    settings (bands_key; None for an area without a four-band photo).
    handed: {name: value}, keyword arguments for roofs.for_area that are
    made outside it (a list of reviewed shapes, a raster): plain data,
    shapely geometries and numpy arrays; their content is part of the key
    (digest). That is the one way in for such a thing: an argument passed
    beside it would be in no key."""
    import time

    from pixelmedia import roofs

    name = cfg["name"]
    handed = dict(handed or {})
    files = [footprints_file(cfg), *_area_files(cfg, "streets.geojson", "rail.geojson")]
    key = step_key("roofs", {**_area_settings(cfg), "roofs": cfg.get("roofs"),
                             "default_height_m": cfg.get("default_building_height_m"), "bands": bands_key(cfg)}, files,
                   [digest(handed)] if handed else [])
    hit = cache_read(cfg, "roofs", key, ["built"])
    if hit is not None:
        built = unpack_geometries(hit["built"].tobytes().decode("utf-8"))
        log(f"  roofs: {len(built['buildings']):,} buildings from the cache "
            f"(data/processed/{cache_file(cfg, 'roofs').name})")
        return built, key, None
    t0 = time.monotonic()
    log(f"  roofs: shaping {name} from the LiDAR grid (one to two minutes)")
    built = roofs.for_area(cfg, **handed)
    seconds = round(time.monotonic() - t0, 1)
    # as bytes: a numpy string array would take four bytes a character (83 MB instead of 21 for Media)
    cache_write(cfg, "roofs", key, built=np.frombuffer(pack_geometries(built).encode("utf-8"), dtype=np.uint8))
    log(f"  roofs: {len(built['buildings']):,} buildings in {seconds:.0f} s")
    return built, key, seconds


def reviewed_roof_shapes(cfg, frame):
    """The area's reviewed roof shapes (config/roof_shapes.json: round
    plans, spires) as pixelmedia.roofs takes them, in local meters
    (reviewed.roof_shape_options), each with "name": the id of its entry,
    which the roofs quote when a shape cannot be applied and under which the
    QA reports it. [] for an area without an entry: its roofs are asked as
    they always were.

    The list is read with the config (reviewed.roof_shapes(cfg)): an entry
    that is incomplete, names no area of this map or lies off the ground
    the frames show stops the build there. What comes back is what
    roof_buildings hands the roofs step (shaped_roofs' `handed`), so the
    roofs' key follows the shapes themselves: a changed measure, place or
    name shapes the roofs again; an entry's reason, source and date, and
    another area's entries, do not."""
    from pixelmedia import reviewed

    entries = reviewed.roof_shapes(cfg)
    if not entries:
        return []
    shapes = reviewed.roof_shape_options(entries, frame.to_local)
    return [{**shape, "name": str(entry["id"])} for entry, shape in zip(entries, shapes)]


def roof_shapes_qa(shapes, built):
    """The QA entry for the reviewed roof shapes the roofs were handed
    ({"roofs_shapes": [...]}; {} for an area without one): what
    pixelmedia.roofs says became of each (its "shapes"), under the entry's
    name: "applied", "building" (as the scene names it: "s<id>" for one the
    LiDAR found alone) and the roofs' own measures of it: for a round plan
    "plans_joined" and "standing" (the share of the circle that stands), for
    a spire "foot_m", "peak_m", "tower_m" (the top of the tower under it,
    None without one) and "peak_off_m" (how far the peak lies from the
    entry's point).

    A shape the roofs did not apply stops the build (ValueError naming the
    entry): the roofs module only reports it (a spire whose point no plan
    holds, or over whose foot nothing rises), and an entry that loads and
    does nothing is what a reviewed list must not hold. (A round plan that
    is off is refused by the roofs module itself, by the entry's name.)"""
    if not shapes:
        return {}
    from pixelmedia import reviewed

    name_of = {b["id"]: (f"s{b['id']}" if b["source"] == "lidar" else str(b["id"])) for b in built["buildings"]}
    reports = {r.get("name"): r for r in built.get("shapes") or []}
    out = []
    for shape in shapes:
        report = reports.get(shape["name"])
        if report is None or not report.get("applied"):
            raise ValueError(f"config/{Path(reviewed.ROOF_SHAPES).name}: entry {shape['name']!r} was not applied by "
                             "the roofs module (a spire: no building's plan holds its point, or nothing rises over "
                             "its foot there): the entry would do nothing. Correct its lonlat or its measures, or "
                             "take it out")
        building = report.get("building")
        out.append({"name": shape["name"], **{k: v for k, v in report.items() if k != "name"},
                    "building": name_of.get(building, building)})
    return {"roofs_shapes": out}


def reviewed_roofs(cfg, frame, buildings, log=print):
    """(buildings, QA): the reviewed lists (pixelmedia.reviewed) applied to
    the buildings of pixelmedia.roofs, before anything is placed around
    them. The lists are empty until someone has checked a case against the
    photo; with no entry the buildings come back as they are. Every list
    read here is named in reviewed_roofs_files (the buildings' cache key).

    - config/structure_exclusions.json: a reviewed point. A building of
      source "lidar" (found by the LiDAR, no footprint) whose plan lies
      within reviewed.STRUCTURE_MATCH_M of it is left out: a hedge or a row
      of trees the roof tests took for a building.
    - config/height_overrides.json: a footprint id and "mode": "meters". No
      part of that footprint's building rises above "meters": a part that
      does is cut down to it, or left out when it starts at or above it,
      and the eaves come down with it. (For load_buildings an override sets
      the footprint's one height; here the roofs module has measured every
      part, and the entry is a cap on them.) "mode": "neighbor" cannot be
      honoured and raises. An entry whose footprint is no building here
      (the roofs module dropped it, or the id is wrong) is said and listed
      in the QA ("roofs_height_overrides_unused").
    - config/part_caps.json (entries whose "area" is this config): a
      reviewed point, radius_m and max_m. A part of any building within the
      radius that rises above max_m is cut down to it, and left out when it
      starts at or above it: a tree crown's remnant standing on a roof as a
      small tower. (lidar_shaped drops such parts whole; these parts are
      stacked, and dropping one from under a roof would open a hole.)
    - config/stadium_exclusions.json has no meaning here (stand terraces
      are lidar_shaped's): an entry raises instead of being ignored.
    - config/photo_overrides.json (the area's entries, read with the
      config: reviewed.photo_overrides(cfg)): a reviewed place and
      new_since_photo true or false. The building whose plan holds the
      point, whatever its source, takes that verdict in place of the roofs
      module's flag: true, the photo was taken before it stood (its roof
      wears the typical roof color, and the true-ortho step leaves the
      ground's picture where it lies); false, the photo shows it (it wears
      the photo). Applied last, to the buildings the other lists left, so
      that everything after reads one flag (building_plans, roof_parts).
      An entry whose point no building's plan holds stops the build, and so
      do two entries that say the opposite of one building. The QA says for
      every entry which building it hit and what the flag was before
      ("roofs_photo_overrides": {entry: {"building", "was", "now"}})."""
    from shapely.geometry import Point, Polygon

    from pixelmedia import reviewed

    def to_local(lonlat):
        e, n = frame.to_local(*lonlat)
        return Point(float(e), float(n))

    qa = {}
    stadiums = reviewed.load(reviewed.STADIUM_EXCLUSIONS)
    if stadiums:
        raise ValueError(f"config/{Path(reviewed.STADIUM_EXCLUSIONS).name} has entries ({', '.join(stadiums)}), but "
                         '"building_shapes": "roofs" draws no stand terraces: the list does nothing here. Take the '
                         "entries out (config/part_caps.json cuts a part down)")
    exclusions = reviewed.load(reviewed.STRUCTURE_EXCLUSIONS)
    if exclusions:
        points = {k: to_local(e["lonlat"]) for k, e in exclusions.items()}
        kept, hit = [], {}
        for b in buildings:
            key = None
            if b["source"] == "lidar":
                key = next((k for k, pt in points.items() if b["geom"].distance(pt) <= reviewed.STRUCTURE_MATCH_M),
                           None)
            if key is None:
                kept.append(b)
            else:
                hit.setdefault(key, []).append(b["id"])
                log(f"  building left out (reviewed exclusion {key}): {b['id']}, {b['geom'].area:.0f} m2")
        if hit:
            buildings, qa["roofs_dropped_reviewed"] = kept, hit
    overrides = reviewed.load(reviewed.HEIGHT_OVERRIDES)
    if overrides:
        at = {str(b["id"]): i for i, b in enumerate(buildings) if b["source"] != "lidar"}
        out, capped, unused = list(buildings), {}, []
        for key, e in overrides.items():
            top = e.get("meters")
            if e.get("mode") != "meters" or isinstance(top, bool) or not isinstance(top, (int, float)) or not top > 0:
                raise ValueError(f"height override for {key}: with \"building_shapes\": \"roofs\" an override is a cap "
                                 f'on the building\'s parts and needs "mode": "meters" with "meters" above 0 (got mode '
                                 f"{e.get('mode')!r}, meters {top!r}); \"neighbor\" cannot be honoured, because the "
                                 "roofs module measures every building itself")
            if key not in at:
                unused.append(key)
                log(f"  height override {key}: no building of this build has that footprint (dropped by the roofs "
                    "module, or not a footprint of this map): nothing is capped")
                continue
            b, top = out[at[key]], float(top)
            parts = [part if part["h"] <= top else {**part, "h": top} for part in b["parts"]
                     if part["h"] <= top or (part.get("z0") or 0.0) < top]
            cut = sum(1 for part in b["parts"] if part["h"] > top and (part.get("z0") or 0.0) < top)
            left_out = len(b["parts"]) - len(parts)
            if not (cut or left_out):
                continue
            if not parts:
                raise ValueError(f"height override for {key}: a cap of {top} m leaves nothing of the building")
            before = b.get("top_m") if b.get("top_m") is not None else max(float(part["h"]) for part in b["parts"])
            out[at[key]] = {**b, "parts": parts, "top_m": max(float(part["h"]) for part in parts),
                            **({"eave_m": min(float(b["eave_m"]), top)} if b.get("eave_m") is not None else {})}
            capped[key] = {"from_m": before, "to_m": top, "parts_cut": cut, "parts_left_out": left_out}
            log(f"  height override {key}: no part above {top:.1f} m ({cut} cut down, {left_out} left out; "
                f"the building topped at {before:.1f} m)")
        if capped:
            buildings, qa["roofs_height_capped_reviewed"] = out, capped
        if unused:
            qa["roofs_height_overrides_unused"] = unused
    caps = {k: e for k, e in reviewed.load(reviewed.PART_CAPS).items() if e.get("area") == cfg["name"]}
    if caps:
        points = {k: (to_local(e["lonlat"]), float(e["radius_m"]), float(e["max_m"])) for k, e in caps.items()}
        out, hit = [], {}
        for b in buildings:
            near = [(k, pt, r, top) for k, (pt, r, top) in points.items() if b["geom"].distance(pt) <= r]
            if not near:
                out.append(b)
                continue
            parts, changed = [], False
            for part in b["parts"]:
                cap = None
                if any(part["h"] > top for _, _, _, top in near):
                    plan = Polygon(part["polys"][0][0], part["polys"][0][1:])
                    cap = next(((k, top) for k, pt, r, top in near if part["h"] > top and plan.distance(pt) <= r),
                               None)
                if cap is None:
                    parts.append(part)
                    continue
                changed = True
                hit[cap[0]] = hit.get(cap[0], 0) + 1
                if (part.get("z0") or 0.0) < cap[1]:
                    parts.append({**part, "h": cap[1]})
            if changed and parts:
                b = {**b, "parts": parts, "top_m": max(float(part["h"]) for part in parts)}
                log(f"  parts capped (reviewed): building {b['id']} now tops at {b['top_m']:.1f} m")
            out.append(b)
        if hit:
            buildings, qa["roofs_parts_capped_reviewed"] = out, hit
    photo = reviewed.photo_overrides(cfg)
    if photo:
        listed = f"config/{Path(reviewed.PHOTO_OVERRIDES).name}"
        out, hit, said = list(buildings), {}, {}
        for point in reviewed.photo_override_points(photo, frame.to_local):
            entry, at = str(point["id"]), Point(point["e"], point["n"])
            found = [i for i, b in enumerate(out) if b["geom"].covers(at)]
            if not found:
                raise ValueError(f"{listed}: entry {entry!r}: no building of this build stands at its lonlat (the "
                                 "roofs module shaped none there, or a reviewed exclusion took it out): the entry "
                                 "would do nothing. Correct its place or take it out")
            i = found[0]  # (plans do not overlap: one building holds the point)
            b, now = out[i], bool(point["new_since_photo"])
            name = f"s{b['id']}" if b["source"] == "lidar" else str(b["id"])
            if i in said and said[i][1] != now:
                raise ValueError(f"{listed}: entry {entry!r} and entry {said[i][0]!r} are both about the building "
                                 f"{name} and say the opposite of it")
            was = bool(buildings[i]["flags"].get("new_since_photo"))
            said.setdefault(i, (entry, now))
            out[i] = {**b, "flags": {**b["flags"], "new_since_photo": now}}
            hit[entry] = {"building": name, "was": was, "now": now}
            log(f"  photo override (reviewed) {entry}: building {name} is {'newer than' if now else 'in'} the photo"
                + ("" if was != now else " (as the roofs module says already)"))
        buildings, qa["roofs_photo_overrides"] = out, hit
    return buildings, qa


def reviewed_roofs_files():
    """The reviewed lists reviewed_roofs reads: their content is part of the
    buildings' key (roof_buildings). A list that reviewed_roofs or
    building_plans starts to read belongs here. (The reviewed roof shapes
    are no file of this key: they are handed to the roofs step, whose key
    holds what is handed, and the buildings' key follows the roofs'.)"""
    from pixelmedia import reviewed

    return [reviewed.STRUCTURE_EXCLUSIONS, reviewed.HEIGHT_OVERRIDES, reviewed.PART_CAPS, reviewed.STADIUM_EXCLUSIONS,
            reviewed.PHOTO_OVERRIDES]


def building_plans(buildings):
    """(plans, new) of the buildings of pixelmedia.roofs, in their order:
    one shapely plan each, in local meters (what the trees, the lawns and
    the true-ortho step keep clear of or confirm), and whether the building
    is probably newer than the photo (the roofs module's flag: its roof
    then wears a flat color, and the true-ortho step does not move the
    ground's picture onto it)."""
    return [b["geom"] for b in buildings], [bool(b["flags"].get("new_since_photo")) for b in buildings]


def building_heights(buildings):
    """{"eaves", "tops"} of the buildings of pixelmedia.roofs, in their
    order: each building's eave and top in meters above its own ground
    (None where it has none). What the photo chain is handed beside the
    plans (area_photo's `handed`): the true-ortho step gives every cell of a
    plan a height, with the eave where nothing was seen and the top as the
    ceiling of what it believes. The top is the top of everything that
    stands over the plan: the building's "top_m" or its highest part,
    whichever is higher (a steeple's prisms stand on their church; a top
    without them would cut the steeple's picture off at the nave)."""
    eaves, tops = [], []
    for b in buildings:
        eaves.append(None if b.get("eave_m") is None else float(b["eave_m"]))
        heights = [float(part["h"]) for part in b.get("parts") or []]
        if b.get("top_m") is not None:
            heights.append(float(b["top_m"]))
        tops.append(max(heights) if heights else None)
    return {"eaves": eaves, "tops": tops}


def roof_buildings(cfg, frame, log=print):
    """With "building_shapes": "roofs": the area's buildings from
    pixelmedia.roofs (after the reviewed lists, reviewed_roofs) and, with
    "facades": "attributes", a facade record for each
    (pixelmedia.facade_attrs). Returns what the scene build carries along:
    {"built" (roofs.build's result, its "buildings" as reviewed), "recs"
    (facade records in the buildings' order, or None), "plans" (one shapely
    plan per building, in local meters: what trees, lawns and the
    true-ortho step keep clear of or confirm), "new" (per building:
    probably newer than the photo), "key" (cache key of the buildings),
    "info" (write_qa's bookkeeping), "qa"}.

    The area's reviewed roof shapes (reviewed_roof_shapes) are handed to
    the roofs step as its option "shapes", only when the area has any;
    what became of each is in the QA ("roofs_shapes"), and one that was
    not applied stops the build (roof_shapes_qa). The facade layers are
    loaded strict: a layer file that is not on disk stops the build
    (without the streets file Media would have no porch and no shopfront,
    and nothing downstream would notice). A landmark of the reviewed
    landmark file that marks no building is said and listed in the QA
    ("facade_landmarks_missing")."""
    from collections import Counter

    shapes = reviewed_roof_shapes(cfg, frame)
    built, roofs_key, seconds = shaped_roofs(cfg, log, handed={"shapes": shapes} if shapes else None)
    shapes_qa = roof_shapes_qa(shapes, built)
    by_rule = sum(1 for b in built["buildings"] if b["flags"].get("new_since_photo"))
    buildings, reviewed_qa = reviewed_roofs(cfg, frame, built["buildings"], log)
    built = {**built, "buildings": buildings}
    plans, new = building_plans(buildings)
    # What is placed around the buildings (trees, lawns, moved roof pictures)
    # depends on the reviewed lists too: the key of the buildings as the
    # steps after them see them
    key = step_key("buildings", {"area": cfg["name"]}, reviewed_roofs_files(), [roofs_key])
    features = json.loads(footprints_file(cfg).read_text())["features"]
    recs, facade_qa = None, {}
    mode = cfg.get("facades")
    if mode == "attributes":
        from pixelmedia import facade_attrs

        props = {f["properties"].get("objectid"): f["properties"] for f in features}
        items = [{**b, "props": props.get(b["id"], {})} for b in buildings]
        layers = facade_attrs.load_layers(cfg, strict=True)
        recs = facade_attrs.records(items, layers, facade_attrs.params(cfg))
        facade_qa = facade_attrs.summary(recs)
        if layers["missing"]:
            facade_qa["facade_layers_missing"] = layers["missing"]
        # a pin of the landmark file whose building is not there (the roofs no longer give one at its place)
        landed = {r.get("landmark") for r in recs}
        lost = [m["name"] for m in layers.get("landmarks") or [] if m["name"] not in landed]
        if lost:
            facade_qa["facade_landmarks_missing"] = lost
            log(f"  facades: WARNING: {len(lost)} landmark(s) of the reviewed landmark file mark no building of this "
                f"build ({', '.join(lost)}): their facades follow the rules alone")
        log(f"  facades: {len(recs):,} records, match rate {facade_qa['facade_match_rate']}, "
            f"styles {facade_qa['facade_styles']}")
    elif mode:
        raise ValueError(f'"facades": {mode!r} cannot be used with "building_shapes": "roofs" (use "attributes")')

    kinds = Counter(p["kind"] for b in buildings for p in b["parts"])
    snap = built.get("snap") or []
    eaves = np.array([b["eave_m"] for b in buildings if b.get("eave_m") is not None], dtype=float)
    tops = np.array([b["top_m"] for b in buildings if b.get("top_m") is not None], dtype=float)

    def spread(values):
        if not len(values):
            return {}
        return {k: round(float(np.percentile(values, q)), 2) for k, q in (("median", 50), ("p90", 90), ("p99", 99),
                                                                         ("max", 100))}

    dropped = built.get("dropped") or []
    # The roofs module's added buildings that are still in the scene: a reviewed entry can take one out
    found = built.get("added") or []
    in_scene = {b["id"] for b in buildings if b["source"] == "lidar"}
    added = [a for a in found if a["id"] in in_scene]
    qa = {
        "building_shapes": "roofs",
        "roofs_footprints": len(features),
        "roofs_buildings": len(buildings),
        "roofs_by_source": dict(Counter(str(b["source"]) for b in buildings).most_common()),
        "roofs_by_form": dict(Counter(str(b["form"]) for b in buildings).most_common()),
        "roofs_parts_by_kind": dict(kinds.most_common()),
        # what each building stands on (pixelmedia.roofs: its own ring, the ground at the walls the camera
        # sees, one base for a level group, an added piece on its building's base, ...)
        "roofs_base_from": dict(Counter(str(b.get("base_from")) for b in buildings).most_common()),
        "roofs_dropped": len(dropped),
        "roofs_dropped_m2": round(sum(float(d.get("area_m2") or 0.0) for d in dropped), 1),
        "roofs_dropped_ids": [d["id"] for d in dropped],
        # why footprints were left out ("a tree, no roof", "inside a reviewed round plan", ...) and why pieces
        # of roof without a footprint were not added ("evergreen", "hedge", ...)
        "roofs_dropped_why": dict(Counter(str(d.get("why")) for d in dropped).most_common()),
        "roofs_rejected_why": dict(Counter(str(r.get("why")) for r in built.get("rejected") or []).most_common()),
        # buildings on which the roofs module absorbed a level as a tree's crown, brought one down to its
        # returns or removed one as a needle, and buildings shaped by a reviewed roof shape
        "roofs_flags": {name: sum(1 for b in buildings if b["flags"].get(name))
                        for name in ("crowns", "lowered", "needles", "shape")},
        "roofs_added": len(added),
        "roofs_added_m2": round(sum(float(a.get("area_m2") or 0.0) for a in added), 1),
        **({"roofs_added_before_review": len(found)} if len(found) != len(added) else {}),
        "roofs_new_since_photo": sum(1 for b in buildings if b["flags"].get("new_since_photo")),
        # ... and how many the roofs module's rule flagged, where reviewed photo overrides changed the count
        **({"roofs_new_since_photo_by_rule": by_rule} if "roofs_photo_overrides" in reviewed_qa else {}),
        **shapes_qa,
        "roofs_structures": len(snap),
        "roofs_structures_moved": sum(1 for s in snap if s.get("moved")),
        "roofs_trimmed": sum(1 for b in buildings if b["flags"].get("partial")),
        "roofs_eave_m": spread(eaves),
        "roofs_top_m": spread(tops),
        "roofs_options": built.get("options"),
        # The cache keys of the roofs and of the buildings after the reviewed lists: two builds whose
        # QA files hold the same key computed that step from the same inputs, settings and code
        "roofs_key": roofs_key, "buildings_key": key,
        # What scripts/18_qa_scan.py reports as LiDAR fallbacks: buildings whose roof returned no
        # pulse and stand at the default height
        "lidar_fallback_single_height": sum(1 for b in buildings if b["flags"].get("default_height")),
        **reviewed_qa,
        **facade_qa,
    }
    info = {"downloaded": len(features), "sources": Counter({"lidar roof": len(buildings)}), "outliers": [],
            "dropped": [{"objectid": d["id"], "reason": d.get("why"), "source": d.get("source"),
                         "area_m2": d.get("area_m2")} for d in dropped]}
    return {"built": built, "recs": recs, "plans": plans, "new": new, "key": key, "info": info, "qa": qa}


def polygon_means(rgb, grid, items):
    """Mean color of the photo inside each item, [r, g, b] integers per
    item (None for an item off the photo). rgb: uint8 (H, W, 3) on `grid`
    (a photogrid.MosaicGrid); items: scene polys, [[exterior, hole, ...],
    ...] in local meters. All corners go through the exact local-to-pixel
    mapping in one call (mean_color's scalar mapping takes minutes for the
    700,000 corners of Media's prisms). An item smaller than a pixel takes
    the pixel under its middle."""
    sizes = [[[len(ring) for ring in poly] for poly in polys] for polys in items]
    flat = [pt for polys in items for poly in polys for ring in poly for pt in ring]
    if not flat:
        return [None] * len(items)
    pts = np.asarray(flat, dtype=float)
    x, y = grid.local_to_px(pts[:, 0], pts[:, 1])
    x, y = np.asarray(x, float), np.asarray(y, float)
    H, W = rgb.shape[:2]
    out, at = [], 0
    for polys in sizes:
        rings, first = [], at
        for poly in polys:
            for k, n in enumerate(poly):
                rings.append((k == 0, x[at:at + n], y[at:at + n]))
                at += n
        if at == first:
            out.append(None)
            continue
        xs, ys = x[first:at], y[first:at]
        bx0, by0 = max(int(np.floor(xs.min())), 0), max(int(np.floor(ys.min())), 0)
        bx1, by1 = min(int(np.ceil(xs.max())) + 1, W), min(int(np.ceil(ys.max())) + 1, H)
        if bx1 <= bx0 or by1 <= by0:
            out.append(None)
            continue
        mask = Image.new("L", (bx1 - bx0, by1 - by0))
        d = ImageDraw.Draw(mask)
        for exterior in (True, False):  # every exterior first, then the holes
            for is_exterior, rx, ry in rings:
                if is_exterior == exterior and len(rx) >= 3:
                    d.polygon(list(zip((rx - bx0).tolist(), (ry - by0).tolist())), fill=255 if exterior else 0)
        m = np.asarray(mask) > 0
        if m.any():
            out.append(np.round(rgb[by0:by1, bx0:bx1][m].mean(axis=0)).astype(int).tolist())
        else:
            cx, cy = int(np.clip(xs.mean(), 0, W - 1)), int(np.clip(ys.mean(), 0, H - 1))
            out.append([int(v) for v in rgb[cy, cx]])
    return out


def roof_tones(parts, rgb):
    """{index of a part: [r, g, b]} for the parts of one building that is
    newer than the photo and has a roof built of tiers: what the top of each
    such part wears in place of the building's flat roof color `rgb`.

    parts: the building's parts as pixelmedia.roofs made them ("kind", "z0",
    "h", and "segment" where the roofs module says which roof segment a
    part belongs to; parts without one are one segment). A segment with
    tiers (kind "roof") is a pitched roof with its own eaves (the lowest
    tier's foot), ridge (the highest tier's top) and rise (the ridge above
    the eaves). Every tier takes `rgb` times 1 - swing at the eaves'
    height, rising evenly to 1 + swing at the ridge, read at the height of
    the tier's top: the top tier wears the ridge's tone. The swing follows
    the segment's own rise: ROOF_TONE_SHARE from a rise of
    ROOF_TONE_FULL_RISE_M on, and under it that share times the rise over
    that height (a roof that rises 1.0 m: 0.4 of the share), so that a low
    roof of two or three tiers is not banded as hard as a house roof is
    shaded. A gable slab was cut off its tier and wears that tier's tone on
    its top. The prism the tiers stand on (the body or block of the same
    segment that ends at the eaves, or under them: a lower wing) shows from
    above as the roof's lowest band, a fifth of the roof at the median: it
    wears the eaves' tone, so that the tones rise from the roof's edge on
    and no band lies lighter outside a darker one. The bands are evenly
    spaced about `rgb`: the mean over them is `rgb`, whatever the rise.

    Parts that are not listed keep `rgb`: every part of a segment without
    tiers (a flat roof, a flat wing beside a pitched roof), a block that
    rises above the eaves, a spire's prisms. A building without tiers gets
    {}."""
    spans = {}
    for part in parts:
        if part["kind"] == "roof":
            segment = part.get("segment")
            foot, top = float(part.get("z0") or 0.0), float(part["h"])
            eaves, ridge = spans.get(segment, (foot, top))
            spans[segment] = (min(eaves, foot), max(ridge, top))
    out = {}
    for k, part in enumerate(parts):
        eaves, ridge = spans.get(part.get("segment"), (0.0, 0.0))
        if ridge <= eaves:
            continue
        kind, top = part["kind"], float(part["h"])
        if kind in ("roof", "gable"):
            height = min(max((top - eaves) / (ridge - eaves), 0.0), 1.0)
        elif kind in ("body", "block") and top <= eaves:
            height = 0.0
        else:
            continue
        tone = 1.0 + ROOF_TONE_SHARE * min(1.0, (ridge - eaves) / ROOF_TONE_FULL_RISE_M) * (2.0 * height - 1.0)
        out[k] = [min(max(int(v * tone + 0.5), 0), 255) for v in rgb]
    return out


def roof_parts(cfg, state, rgb, grid):
    """(scene parts, QA) for roof_buildings' buildings: one scene building
    per prism, with its colors fixed here ("fixed_color"; colored() passes
    it through, so a part looks the same in every render tile).

    rgb, grid: the whole-area photo that goes on the ground (after the photo
    steps, before the median filter) and its photogrid.MosaicGrid. Colors:
    - walls ("body", "block", "gable", "spire"): with facade records, what
      pixelmedia.facade_attrs.building_fields makes of the building's record
      for each of its parts, asked once per building with the area's
      parameters (facade_attrs.params(cfg)): only that call knows a part's
      size and its place among the building's parts, so only through it is
      a small block plain, does a part's floor height divide its own
      height, does a low wall of a house carry its row of windows and does
      a facade carry the two floor heights render/render.js reads. A gable
      slab and a spire's prism get the wall color without windows. With no
      facade records: the building's mean roof color blended toward brick
      ("wall_tint"), as plain walls always were.
    - "roof": roofs.riser_color of the photo's mean color inside the tier's
      own outline, never tinted: its sides are roof, and the renderer
      lights them like walls. With "roof_tier_sides": "photo" every tier
      also says "sides": "roof", and render/render.js then draws its sides
      unlit like its top: with the photo, or with the flat roof color of a
      building that has one (ROOF_TIER_SIDES).
    - A building that is newer than the photo (its "new_since_photo" flag:
      the roofs module's rule for a building the LiDAR found alone, or a
      reviewed photo override, for a building of any source) gets a flat
      roof color on every part ("roof_rgb") instead of the photo, which
      shows what lay there before it was built: the area's typical roof
      color (the median of the mean colors of the footprint buildings the
      photo shows). Where its roof is built of tiers the color is toned by
      height, darker at the eaves and as much lighter at the ridge, on each
      tier's top and sides, so that the roof shows its pitch: a sixth
      either way on a roof that rises 2.5 m or more, less on a lower one,
      by its rise (roof_tones, ROOF_TONE_SHARE, ROOF_TONE_FULL_RISE_M; the
      QA says both numbers, "roofs_tone_share" and
      "roofs_tone_full_rise_m", and how many roofs wear tones,
      "roofs_toned_roofs"). A flat roof keeps the one color. A tier's
      "color" is the riser color of what its top wears. Every other
      building wears the photo, also one the LiDAR found alone: it used to
      get the photo's mean under its plan as one flat color, from a time
      when the flag could not be trusted (the roofs module now asks the
      winter photo before it clears one).
    - The prisms of a reviewed spire say "kind": "spire" (colored() writes
      it into the scene; pixelmedia.qa_scan reads it). No other part says
      its kind."""
    from pixelmedia import roofs

    buildings, recs = state["built"]["buildings"], state["recs"]
    params = None
    if recs is not None:
        from pixelmedia import facade_attrs

        params = facade_attrs.params(cfg)
    tint = cfg.get("wall_tint")
    sides = cfg.get("roof_tier_sides", "lit")
    if sides not in ROOF_TIER_SIDES:
        raise ValueError(f'"roof_tier_sides" must be one of {ROOF_TIER_SIDES}, not {sides!r}')
    photo_sides = sides == "photo"
    tier_at, tier_items = {}, []
    for i, b in enumerate(buildings):
        for k, part in enumerate(b["parts"]):
            if part["kind"] == "roof":
                tier_at[(i, k)] = len(tier_items)
                tier_items.append(part["polys"])
    tier_rgb = polygon_means(rgb, grid, tier_items)
    plan_rgb = polygon_means(rgb, grid, [roofs.rings(b["geom"]) for b in buildings])
    new = [bool(b["flags"].get("new_since_photo")) for b in buildings]
    seen = [c for b, c, is_new in zip(buildings, plan_rgb, new) if c is not None and b["source"] != "lidar"
            and not is_new]
    typical = [int(v) for v in np.round(np.median(np.asarray(seen, float), axis=0))] if seen \
        else list(ROOF_FALLBACK_RGB)
    out, flat_roofs, toned_roofs = [], 0, 0
    for i, b in enumerate(buildings):
        prefix = f"s{b['id']}" if b["source"] == "lidar" else str(b["id"])
        roof = plan_rgb[i] or typical
        flat = list(typical) if new[i] else None
        # the flat color by height on a roof built of tiers; no entry for a part that keeps it as it is
        tones = roof_tones(b["parts"], flat) if flat is not None else {}
        flat_roofs += new[i]
        toned_roofs += bool(tones)
        rec = recs[i] if recs is not None else None
        wall = None if rec is not None else wall_color(flat or roof, b.get("top_m") or 0.0, tint)
        fields = facade_attrs.building_fields(rec, b["parts"], params) if rec is not None else None
        for k, part in enumerate(b["parts"]):
            item = {"id": f"{prefix}-{k}", "h": float(part["h"]), "polys": part["polys"]}
            if part.get("z0"):
                item["z0"] = float(part["z0"])
            kind = part["kind"]
            top = tones.get(k, flat)  # what the part's top wears when it is not the photo
            if kind == "roof":
                item["fixed_color"] = roofs.riser_color(top or tier_rgb[tier_at[(i, k)]] or roof)
                if photo_sides:
                    item["sides"] = "roof"
            elif fields is not None:
                item["facade"], item["fixed_color"] = fields[k]["facade"], list(fields[k]["color"])
            else:
                item["fixed_color"] = list(wall)
            if kind == "spire":
                item["kind"] = kind
            if top is not None:
                item["roof_rgb"] = list(top)
            out.append(item)
    return out, {"roofs_typical_roof_rgb": typical, "roofs_flat_roofs": int(flat_roofs),
                 "roofs_flat_roofs_typical_color": int(flat_roofs), "roofs_toned_roofs": int(toned_roofs),
                 "roofs_tone_share": ROOF_TONE_SHARE, "roofs_tone_full_rise_m": ROOF_TONE_FULL_RISE_M}


# ---------------------------------------------------------------- trees from the LiDAR canopy


def plan_polys(geom):
    """A shapely (multi)polygon in local meters as scene polys: [[exterior,
    hole, ...], ...], unclosed rings of [east, north]."""
    out = []
    for p in [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", [])):
        if p.geom_type == "Polygon" and not p.is_empty:
            out.append([[[float(x), float(y)] for x, y in list(ring.coords)[:-1]] for ring in (p.exterior, *p.interiors)])
    return out


def scene_trees(cfg, frame, buildings, plans=None, upstream=None, log=print, handed=None):
    """(trees, QA). With "trees": "lidar" every tree is a crown found in the
    LiDAR canopy (lidar_trees), kept clear of `plans` (one shapely plan per
    building; default: the scene buildings' own polygons) and cached;
    `upstream` is the cache key of those buildings, `handed` what else the
    search is handed (lidar_trees). Without the key: the tree inventory
    plus the optional woods canopies, as before; they keep clear of
    `buildings`, or of `plans` when there are no scene buildings yet (the
    roofs path)."""
    if cfg.get("trees") != "lidar":
        if plans is not None and not buildings:
            # The roofs path hands over the buildings' plans and no scene buildings: without
            # these the woods canopies would be placed as if no building stood
            buildings = [{"polys": plan_polys(plan)} for plan in plans]
        return woods_trees(cfg, frame, buildings, load_trees(cfg, frame)), {}
    if upstream is None:
        upstream = json.dumps([_file_key(footprints_file(cfg)), cfg.get("building_shapes"), len(buildings)])
    return lidar_trees(cfg, plans if plans is not None else buildings, upstream, log, handed)


def lidar_trees(cfg, buildings, upstream, log=print, handed=None):
    """(trees, QA) of pixelmedia.trees.area_trees for the area, kept clear
    of `buildings` (shapely plans or scene building dicts), from the cache
    when nothing they depend on has changed. upstream: the cache key of the
    buildings; the key also holds a digest of the buildings as handed
    (digest).

    What the key must be told: a config key or a file the search starts to
    read is named in the settings and `files` below. handed: {name: value},
    keyword arguments for trees.area_trees that are made outside it (a
    raster, more shapes to keep clear of): their content is part of the
    key. That is the one way in for such a thing.

    With "trees_lidar": {"tram_visible_m": ...} the search asks the rail
    paint where a tram track runs on ground of its own
    (trees.kept_in_sight, railpaint.own_ground), and that reads the
    Overpass replies beside the rail and the streets file (which ways are
    bridges and tunnels): they are files of the key then, and only then.
    (The rail paint's code is in the key either way: the key holds every
    module the trees' code can import.)"""
    import time

    from pixelmedia import trees

    handed = dict(handed or {})
    files = _area_files(cfg, "streets.geojson", "rail.geojson", "water.geojson")
    if (cfg.get("trees_lidar") or {}).get("tram_visible_m") is not None:
        files += [RAW / f"{cfg['name']}_{name}" for name in ("rail_overpass.json", "streets_overpass.json")]
    # the buildings by the name they go by (upstream) and as they are handed over: the same name with another
    # list (a building dropped on the way here) is another search
    key = step_key("trees", {**_area_settings(cfg), "trees_lidar": cfg.get("trees_lidar")}, files,
                   [upstream, digest(list(buildings)), *([digest(handed)] if handed else [])])
    hit = cache_read(cfg, "trees", key, ["trees", "meta"])
    if hit is not None:
        found, qa = hit["trees"].tolist(), json.loads(str(hit["meta"]))
        log(f"  trees: {len(found):,} LiDAR crowns from the cache")
        return found, {"trees": "lidar", "trees_lidar": qa, "trees_key": key}
    t0 = time.monotonic()
    log("  trees: finding crowns in the LiDAR canopy (half a minute to a minute)")
    found, qa = trees.area_trees(cfg, buildings=buildings, **handed)
    qa = {**qa, "seconds": round(time.monotonic() - t0, 1)}
    cache_write(cfg, "trees", key, trees=np.asarray(found, dtype=float).reshape(-1, 3),
                meta=np.array(json.dumps(qa, default=_jsonable)))
    log(f"  trees: {len(found):,} LiDAR crowns in {qa['seconds']:.0f} s")
    return [list(map(float, t)) for t in found], {"trees": "lidar", "trees_lidar": qa, "trees_key": key}


# ---------------------------------------------------------------- the photo steps
#
# Up to eight steps change the whole-area photo before it becomes the ground
# texture, always in this order (each measures what it needs on the photo it
# is handed, so each also works without the others, but for the two that
# need what the true-ortho step makes):
#
#   "true_ortho": true           every roof's picture onto its roof
#                                (pixelmedia.trueortho; options under
#                                "true_ortho_options", confirming sources
#                                under "true_ortho_confirm")
#   config/ground_fills.json     the roof pictures of buildings that are
#                                gone, painted out from the ground around
#                                them (the area's reviewed entries; after
#                                the true-ortho step, whose lean model says
#                                where such a picture lies)
#   "shadow_correct": true       the ground evenly lit, and the shadows that
#                                fall on roofs lifted (pixelmedia.shadows;
#                                its own settings under "shadows")
#   "strip_balance": true        the photo's flight strips at one exposure
#                                (phototone.balance_strips; or its options
#                                {"blend_m", "reference", "white_level"};
#                                needs the true-ortho step's strip raster)
#   "photo_tone": {...}          a neutral daylight tone (pixelmedia.phototone)
#   "lawn_correct": "landcover"  dormant grass painted green on the land
#                                cover's word (pixelmedia.lawns; overrides
#                                under "lawn_landcover"; "dried_ponds")
#   "water_paint": true          open water in the water repaint's colour
#                                (groundpaint.paint_water; or its options
#                                {"color", "texture", "edge_m"}; needs
#                                "lidar_water_min_m2"). With it the build
#                                also writes the water it confirmed to
#                                data/processed/<area>_water_bodies.geojson
#                                on every build, for the repaint
#   "rail_paint": true           the railway and trolley tracks of
#                                data/raw/<area>_rail.geojson: a bed,
#                                sleepers and two rails, and in a roadway
#                                the rails alone (railpaint.paint_area; or
#                                its options {"gauge_m", "tram_gauge_m",
#                                "rail_m", "sleeper_m", "pitch_m",
#                                "bed_half_m", "edge_m", "bed", "sleeper",
#                                "rail"}; off the buildings' plans). The
#                                streets file says where a roadway is, the
#                                Overpass replies beside the two files
#                                which ways are bridges and which track of
#                                its line a way is. Off when the key is
#                                absent or false; an object of options is
#                                on, an empty one too (the defaults);
#                                anything else is refused, 0 as well
#
# With "lidar_water_min_m2" the shadow, lawn and water-paint steps are told
# where open water is that the land cover does not know: the patches the
# LiDAR got no return from (lidar_voids), judged by the photo's
# near-infrared band where the area has one (open_water).
#
# A step that is off is not imported by the chain, reads nothing and writes
# nothing; with all of them off the scene uses the photo as fetched, exactly
# as before. (A build of cached steps reads the code of every step for its
# keys first, on or off, and imports the modules for that: code_snapshot.)
# The photo after each slow step is cached (PHOTO_STEPS_CACHED; see "step
# caches"), so a second build loads one array, and switching a late step on
# or off redoes only what comes after the change. Beside its photo each
# cached step keeps what the chain has made so far for the steps after it
# (the made-up pixels, the roof surface, the strip raster, the lean model,
# the suns, the water: `made`, pack_made), so a build that starts from any
# of them hands the later steps what a build from the tiles hands them.
# Only the last cached photo is needed for a second build: the earlier ones
# (data/processed/<area>_cache_photo_true_ortho.npz, ..._shadows.npz,
# ..._lawns.npz) may be deleted to save room, at the price of redoing them
# when a step after them changes. The ground's median filter
# ("ground_filter") follows the last step: the rail paint's rails and
# sleepers are as wide as they are so that they pass it (pixelmedia.railpaint).

PHOTO_STEPS = ("true_ortho", "ground_fills", "shadows", "strip_balance", "tone", "lawns", "water_paint", "rail_paint")
# The steps whose photo is kept (380 MB each for Media). The tone step is
# three seconds of lookup tables once the land cover is on the photo's
# pixels (which is cached on its own), the ground fills a minute and the
# strip balance half a minute, each right before a step that is kept: their
# photos are not worth the room. Nor is the rail paint's: two seconds on the
# water paint's photo, which is kept, so every build paints the tracks anew
PHOTO_STEPS_CACHED = ("true_ortho", "shadows", "lawns", "water_paint")
# "lidar_water_min_m2": patches of ground the LiDAR got no return from, of
# this size or more, are open water (lidar_voids): the shadow step does not
# relight them and the lawn step does not paint them. Narrower patches than
# this are not water but the scanner's blind strip beside a wall
LIDAR_WATER_MIN_WIDTH_M = 2.0
# ...and the shadow step keeps this far off them (the bank, the pool's rim)
LIDAR_WATER_RIM_CELLS = 2
# The buildings' plans, grown by this, are never water and no water reaches
# into them (groundpaint.confirm_water's `exclude`): the near-infrared band
# is as fetched, so a dark roof's picture lies beside its plan
WATER_OFF_PLANS_M = 1.0
# A reviewed ground fill names a footprint that is gone. Its roof's picture
# lies the building's height times the photo's lean off the footprint
# (trueortho.gone_roof_mask); the height is the footprint file's own
# ("height_attr_m": to the eaves) and this much for the roof, or
# GONE_HEIGHT_M where the file has none (the five places tried on Media
# stood 4.0 to 5.8 m to their eaves; a polygon is filled as it is drawn)
GONE_ROOF_M = 1.0
GONE_HEIGHT_M = 6.0
# "dried_ponds": a pond a wetland inventory draws is a dried pond when the
# open water the build confirmed covers less than DRIED_POND_WATER_SHARE of
# its outline and its bed covers DRIED_POND_BED_SHARE of it or more
# (dried_ponds). The bed: open ground with the weak near-infrared signal of
# dead reeds (lawns.POND_BED_NDVI), no water, nothing the land cover calls
# built. Half each. The water alone does not tell: an inventory mapped from
# 1981 photography also draws ponds that left no bed, and draws the others
# out of place. Of Media's five the water covers 0.30 (Glen Providence
# Park's pond, real, its outline 20 m off the water), 0.00 (a spot in a
# wooded yard where no pond shows), 0.01 (Broomall's Lake, drained in 2017),
# 0.08 (beside a plant, outside the frames) and 0.00 (the yard of the water
# tanks) of the outline: by the water alone all five are dry, and the
# "beds" lawns.pond_bed then draws for the yard and for the tanks hold 467
# and 716 m2 of ground that is lawn by the band, in ragged shapes, one of
# them the tanks' shadow. Their beds cover 0.10, 0.09, 0.63, 0.25 and 0.14
# of the outline: the lake alone has a bed (measured Nov. 24 on the build's
# own inputs: audit/phaseB2c/integrate-ground, w02_ponds_look.py). A config
# may set the bed's share itself ("dried_ponds": {"bed_share": ...}); 0 is
# the rule by the water alone
DRIED_POND_WATER_SHARE = 0.5
DRIED_POND_BED_SHARE = 0.5
# The options a config may give the strip balance and the water paint
# (keyword arguments of phototone.balance_strips and groundpaint.paint_water;
# the strips' levels are always measured, never handed over: the shadow
# step's report lists them by sun, the strip raster by strip)
STRIP_BALANCE_OPTIONS = ("blend_m", "reference", "white_level")
WATER_PAINT_OPTIONS = ("color", "texture", "edge_m")
# ... and the rail paint (keyword arguments of railpaint.paint_area: the track's sizes in meters, a railway's
# gauge and a tram's, the bed's half width and soft edge, the three colours; railpaint.OPTIONS has their defaults)
RAIL_PAINT_OPTIONS = ("gauge_m", "tram_gauge_m", "rail_m", "sleeper_m", "pitch_m", "bed_half_m", "edge_m", "bed",
                      "sleeper", "rail")
# "reach_m": how far beyond its mapped outline a bed is followed (lawns.pond_bed); "bed_share": the share of
# its outline a pond's bed must cover for the pond to count as dried (dried_ponds; DRIED_POND_BED_SHARE)
DRIED_PONDS_OPTIONS = ("reach_m", "bed_share")


def step_options(cfg, key, allowed):
    """The options a config gives a step under `key`: {} for true, the
    object's entries for an object. ValueError for anything else under the
    key and for an entry that is not one of `allowed`: a misspelt option
    would be a setting that says nothing."""
    value = cfg.get(key)
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f'"{key}" must be true or an object of options ({", ".join(allowed)}), not {value!r}')
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ValueError(f'unknown "{key}" options: {", ".join(unknown)} (known: {", ".join(allowed)})')
    return dict(value)


def ground_fill_entries(cfg):
    """The area's reviewed ground fills (pixelmedia.reviewed.ground_fills
    with the config: config/ground_fills.json), [] when the list has none
    for it. Read once per state of the file: the list also decides whether
    the step is on (photo_steps_on), which is asked several times a build.
    A wrong entry stops the build (ValueError naming file, entry and
    reason)."""
    from pixelmedia import reviewed

    path = Path(reviewed.GROUND_FILLS)
    if not cfg.get("name") or not path.exists():
        return []
    state = ("ground fills", cfg["name"], *_file_state(path))
    if state not in _READ:
        _READ[state] = reviewed.ground_fills(cfg, path)
    return list(_READ[state])


def photo_steps_on(cfg):
    """The photo steps the config switches on, in the order they run. The
    ground fills are on when the true-ortho step is and the reviewed list
    has an entry for the area."""
    tone = cfg.get("photo_tone")
    ortho = bool(cfg.get("true_ortho"))
    on = {
        "true_ortho": ortho,
        "ground_fills": ortho and bool(ground_fill_entries(cfg)),
        "shadows": bool(cfg.get("shadow_correct")),
        "strip_balance": bool(cfg.get("strip_balance")),
        "tone": bool(tone) and not (isinstance(tone, dict) and tone.get("enabled") is False),
        "lawns": cfg.get("lawn_correct") == "landcover",
        "water_paint": bool(cfg.get("water_paint")),
        # absent or false is off; anything else is on, or refused (step_options): 0 too, which is no false here
        "rail_paint": not (cfg.get("rail_paint") is None or cfg.get("rail_paint") is False),
    }
    return [s for s in PHOTO_STEPS if on[s]]


def _grown(mask, cells):
    """A boolean raster grown by `cells` in every direction (a square)."""
    out = np.asarray(mask, bool)
    for _ in range(int(cells)):
        p = np.pad(out, 1)
        acc = np.zeros_like(out)
        for i in range(3):
            for j in range(3):
                acc |= p[i:i + out.shape[0], j:j + out.shape[1]]
        out = acc
    return out


def lidar_voids(cfg, plans, min_m2, building_margin_m=1.0, min_width_m=LIDAR_WATER_MIN_WIDTH_M):
    """(mask, polygons): ground the LiDAR got no return from, in pieces of
    at least `min_m2` and at least `min_width_m` wide. mask is boolean on
    the LiDAR lattice (lidar.load_layers), polygons the same pieces as
    shapely polygons in local meters. Open water, as far as the photo steps
    are concerned ("lidar_water_min_m2").

    Still water swallows the laser's pulse or mirrors it away, so a pond or
    an uncovered pool is a hole in the returns with ground all round it. The
    land cover does not know all of them: it calls Glen Providence Park's
    pond (1,900 m2) and the swim club's pool on North Lemon Street (850 m2)
    low vegetation. The shadow step then took the pond for shade and relit
    it to a muddy grey with stepped edges, and the lawn step, which paints
    lawns on the land cover's word, painted the pool green.

    Dark roofs and solar panels swallow the pulse too, so the buildings'
    plans, grown by `building_margin_m`, are left out. Single cells with a
    return inside a hole (a ripple, a leaf, a ladder) are closed over, and
    what is narrower than `min_width_m` is dropped: the strip beside a tall
    wall that the scanner could not see into is a meter wide. Of Media's 21
    such patches on vegetation inside the frames (25 m2 or more, before the
    width rule), 10 are plainly water on the photo (the pond, the pool, four
    clarifier tanks, two garden pools, two stretches of creek), 2 plainly
    not (a roof with no footprint, a wall's strip) and 9 are dark spots
    under evergreens that the photo cannot settle; left unpainted, those
    stay as dark as the photo has them."""
    from rasterio.features import rasterize, shapes, sieve
    from shapely.geometry import shape as geometry

    from pixelmedia import lidar

    layers = lidar.load_layers(cfg, ("dsm",))  # the highest return of any class: NaN where nothing came back
    origin, res = layers["origin"], layers["res"]
    void = np.isnan(layers["dsm"])
    del layers
    transform = lidar._transform(origin, res)
    built = [(g.buffer(building_margin_m), 1) for g in plans if not g.is_empty]
    if built:
        void &= ~rasterize(built, out_shape=void.shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    closed = ~_grown(~_grown(void, 1), 1)
    del void
    half = int(round(float(min_width_m) / 2.0 / res))
    wide = _grown(~_grown(~closed, half), half) & closed if half > 0 else closed
    del closed
    cells = max(int(round(float(min_m2) / (res * res))), 1)
    kept = sieve(wide.astype(np.uint8), size=cells, connectivity=8).astype(bool) & wide
    polygons = [geometry(g) for g, v in shapes(kept.astype(np.uint8), mask=kept, transform=transform, connectivity=8)
                if v == 1]
    return kept, polygons


def bands_key(cfg):
    """The key of the area's red and near-infrared bands
    (pixelmedia.ndvi.cache_key: the four-band source files, the lattice,
    the code that reads them), or None for an area without a four-band
    photo. Part of the key of every step that reads the bands: the roofs,
    the shadow step, the lawns, the water paint."""
    from pixelmedia import ndvi

    return ndvi.cache_key(cfg)


def photo_bands(cfg, job):
    """The photo's red and near-infrared bands on the LiDAR lattice
    (pixelmedia.ndvi.for_area: .nir, .valid, .ndvi, .origin, .res), or None
    for an area without a four-band photo: every step then does what it did
    before the band was read. Read once a build (job["bands"]) and handed
    to the steps that ask: the shadow step, the water (open_water), the
    lawns."""
    if "bands" not in job:
        from pixelmedia import ndvi

        job["bands"] = ndvi.for_area(cfg, log=job["log"])
    return job["bands"]


def lidar_lattice(cfg, job):
    """((west edge, north edge), cell size, (rows, cols)) of the area's
    LiDAR lattice (lidar.load_layers), on which the rasters of the photo
    steps lie: the plans' labels, the strips, the surface, the water, the
    bands. Read once a build (job["lattice"])."""
    if "lattice" not in job:
        from pixelmedia import lidar

        layers = lidar.load_layers(cfg, ("ground",))
        job["lattice"] = ((float(layers["origin"][0]), float(layers["origin"][1])), float(layers["res"]),
                          tuple(layers["ground"].shape))
    return job["lattice"]


def landcover_on_lattice(cfg, job):
    """The land cover's class of every cell of the LiDAR lattice
    (landcover.class_grid_local, uint8), or None for an area without a land
    cover file. What confirms a roof for the true-ortho step and tells its
    texture the kind of ground, and what the water is judged with; worked
    out once a build (job["lattice_classes"])."""
    if "lattice_classes" not in job:
        from pixelmedia import landcover

        job["lattice_classes"] = None
        if landcover.path(cfg).exists():
            origin, res, (rows, cols) = lidar_lattice(cfg, job)
            job["lattice_classes"] = landcover.class_grid_local(
                cfg, res, (origin[0], origin[1] - rows * res, origin[0] + cols * res, origin[1]))
    return job["lattice_classes"]


def pack_made(made):
    """What the photo chain has made beside the photo ({name: numpy array
    or plain data}: area_photo's `made`), as one array of bytes for a step's
    cache: a JSON index, then each raster compressed (a mask as bits; the
    rasters are mostly empty, so 400 MB of them come to a few MB).
    unpack_made reverses it, to the bit."""
    import zlib

    index, blobs = {}, []
    for name, value in made.items():
        if isinstance(value, np.ndarray):
            raw = np.packbits(value) if value.dtype == np.bool_ else np.ascontiguousarray(value)
            blobs.append(zlib.compress(raw.tobytes(), 1))
            index[name] = {"dtype": value.dtype.str, "shape": list(value.shape), "bytes": len(blobs[-1])}
        else:
            index[name] = {"value": value}
    head = json.dumps(index, default=_jsonable).encode("utf-8")
    return np.frombuffer(b"".join([len(head).to_bytes(8, "little"), head, *blobs]), dtype=np.uint8)


def unpack_made(packed):
    """The dict pack_made packed: its rasters with their type and shape
    (each an array of its own, free to be changed), its plain data as JSON
    gives it back (a tuple is a list)."""
    import zlib

    data = np.asarray(packed, np.uint8).tobytes()
    size = int.from_bytes(data[:8], "little")
    index, at, made = json.loads(data[8:8 + size].decode("utf-8")), 8 + size, {}
    for name, entry in index.items():
        if "value" in entry:
            made[name] = entry["value"]
            continue
        raw = zlib.decompress(data[at:at + entry["bytes"]])
        at += entry["bytes"]
        dtype, shape = np.dtype(entry["dtype"]), tuple(entry["shape"])
        if dtype == np.bool_:
            cells = int(np.prod(shape, dtype=np.int64))
            made[name] = np.unpackbits(np.frombuffer(raw, np.uint8))[:cells].reshape(shape).view(np.bool_)
        else:
            made[name] = np.frombuffer(raw, dtype).reshape(shape).copy()
    return made


def _true_ortho_step(cfg, rgb, grid, job):
    """(photo, QA) of pixelmedia.trueortho for the photo handed in: every
    roof's picture onto its roof. The surface is the roofs module's roof
    surface above the filled ground (the same roofs the scene's prisms are
    shaped from), made fit by trueortho.clean_surface. A piece of roof is
    moved only when another source confirms that it stood when the photo
    was taken ("true_ortho_confirm", default both): "landcover" (the 2022
    land cover's structure classes, grown 1 m) and "buildings" (the plans
    of the scene's buildings, job["plans"], without those flagged as newer
    than the photo, job["new"]).

    The lean is measured on that surface. The photo is corrected with more
    when the buildings' heights are handed over (job["eaves"], job["tops"]:
    one eave and one top per plan, above its ground; area_photo's
    `handed`): trueortho.plan_surface then gives every cell of a standing
    building's plan a height (what the LiDAR saw there, the roof beside it,
    or the building's eave; nothing seen more than a meter above the
    building's top is believed, which is a branch), so that no part of a
    plan is taken for ground and painted over with the yard's colour.
    Without them the photo is corrected with the roof surface alone, as
    before.

    The config's "true_ortho_options" are passed on to
    trueortho.correct_photo ("fit", "texture", "unseen_roof", ...). What the
    code hands over is not the config's to set: the surface, the land
    cover's classes for the texture (`kinds`) and the dict that receives
    the mask of roof nobody saw (`masks`).

    job["made"] receives what the later steps and the record need: "filled"
    (bool on the photo's pixels: ground whose colour is made up), "unseen_roof"
    (bool on the pixels: roof the photo does not show and that had nothing
    to be filled from; made-up roof is `filled` or this), "surface" (the
    raster the photo was corrected with: float32 on the LiDAR lattice,
    meters above the ground, 0 off the roofs), "strips" (the flight strip of
    every cell, trueortho.strip_raster of the model on that surface: the
    one strip map of the steps that follow; None when no lean model could
    be fitted) and "model" (the lean model as a dict, or None)."""
    from rasterio.features import rasterize

    from pixelmedia import landcover, lidar, roofs, trueortho

    log, plans, new = job["log"], job["plans"], job["new"]
    log("  photo: true-ortho (every roof's picture onto its roof)")
    eaves, tops = job.get("eaves"), job.get("tops")
    layers = lidar.load_layers(cfg, ("dsm", "ground", "low"))
    origin, res = layers["origin"], layers["res"]
    rl = roofs.roof_layers(layers["dsm"], layers["low"], layers["ground"], res)
    seen = None
    with np.errstate(invalid="ignore"):
        height = np.where(rl["roof"] & np.isfinite(rl["surface"]), rl["surface"] - rl["filled"], 0.0).astype(np.float32)
        open_ground = np.isfinite(layers["ground"]) & ~(layers["dsm"] - rl["filled"] >= roofs.MIN_ROOF_HEIGHT_M)
        if eaves is not None or tops is not None:
            # whatever solid thing the LiDAR saw in a cell, on the roof mask or off it: what a plan cell
            # that is no roof takes (taken here, before the roof layers are let go)
            seen = np.where(np.isfinite(rl["surface"]), rl["surface"] - rl["filled"], np.nan).astype(np.float32)
    rows, cols = height.shape
    del rl, layers
    job.setdefault("lattice", ((float(origin[0]), float(origin[1])), float(res), (rows, cols)))
    sources = cfg.get("true_ortho_confirm", ["landcover", "buildings"])
    unknown = sorted(set(sources) - {"landcover", "buildings"})
    if unknown:
        raise ValueError(f'unknown "true_ortho_confirm" sources: {unknown} (known: landcover, buildings)')
    confirm = np.zeros((rows, cols), bool)
    codes = landcover_on_lattice(cfg, job)
    if "landcover" in sources and codes is not None:
        confirm |= _grown(np.isin(codes, (landcover.STRUCTURES, landcover.CANOPY_OVER_STRUCTURES)),
                          int(round(1.0 / res)))
    if "buildings" in sources:
        shapes = [(g, 1) for g, is_new in zip(plans, new) if not is_new and not g.is_empty]
        if shapes:
            confirm |= rasterize(shapes, out_shape=(rows, cols), transform=lidar._transform(origin, res), fill=0,
                                 dtype="uint8").astype(bool)
    height = trueortho.clean_surface(height, confirm=confirm, open_ground=open_ground, res=res)
    roof_m2 = float((height > 0).sum() * res * res)
    del confirm, open_ground
    options = dict(cfg.get("true_ortho_options") or {})
    taken = sorted(set(options) & {"surface", "kinds", "masks"})
    if taken:
        raise ValueError(f'"true_ortho_options" cannot set {", ".join(taken)}: the build hands those over itself')
    surface, plan_cells = height, {}
    if seen is not None:
        surface = trueortho.plan_surface(height, origin, plans, res=res, seen=seen, skip=new, fallback_m=eaves,
                                         top_m=tops, info=plan_cells)
        options["surface"] = surface
        del seen
    masks = {}
    out, filled, report = trueortho.correct_photo(rgb, grid, height, origin, res=res, log=log, kinds=codes, masks=masks,
                                                  **options)
    report["surface_roof_m2"] = round(roof_m2, 1)
    report["confirm_sources"] = list(sources)
    if plan_cells:
        report["plan_surface"] = plan_cells
    strips = None
    if report.get("model") is not None:
        # the raster correct_photo itself corrected with (the model survives its dictionary to the bit): made
        # once more here, because that call does not hand it out
        strips = trueortho.strip_raster(trueortho.LeanModel.from_dict(report["model"]), surface, origin, res=res)
    filled, unseen = np.asarray(filled, bool), masks.get("unseen_roof")
    unseen = np.zeros(filled.shape, bool) if unseen is None else np.asarray(unseen, bool)
    job["made"].update(filled=filled, unseen_roof=unseen, surface=np.asarray(surface, np.float32), strips=strips,
                       model=report.get("model"))
    return out, {"true_ortho": _brief_lean_model(report)}


def _brief_lean_model(report):
    """A true-ortho report for the QA file: the lean model without its long
    lists (the anchors, the roofs with a strip of their own and the wander
    of each strip stay in the cache: `made`, "model"), each as a count."""
    out = dict(report)
    model = out.get("model")
    if isinstance(model, dict):
        strips = [{k: v for k, v in s.items() if k != "wander"} for s in model.get("strips", [])]
        out["model"] = {"strips": strips, "anchors": len(model.get("anchors") or []),
                        "neighbours": model.get("neighbours"),
                        **({"own": len(model["own"])} if model.get("own") else {})}
    return out


# A photo tile on disk: <y>_<x>.jpg, or an empty <y>_<x>.none where the source has no picture
_TILE_NAME = re.compile(r"(\d+)_(\d+)\.(?:jpg|none)")


# What the photo's manifest entry says about where the photo's pixels lie,
# when the photo was taken (the shadow step reads the sun's place off the
# flight date) and how its tiles were made: the part of it the photo's key
# holds. Not the time of the fetch, the versions of the software that cut
# the tiles (cut again, the tiles have other sizes: photo_tiles), the
# licence, the credit or the description: a fetch that changes no tile
# writes a new time, and no photo step should run again for it
PHOTO_MANIFEST_KEYS = ("zoom", "tile_x_range", "tile_y_range", "tile_count", "tiles_without_coverage", "bbox_wgs84",
                       "tile_url_template", "source_tiles", "flight_date", "resampling", "coordinates", "cut")


def photo_manifest(cfg):
    """The area's imagery entry in data/raw/MANIFEST.json
    (imagery.manifest_key), or None when the manifest has none."""
    path = RAW / "MANIFEST.json"
    return json.loads(path.read_text()).get(imagery.manifest_key(cfg)) if path.exists() else None


def photo_tiles(cfg, entry=None):
    """(tiles found, sha256 over their names and sizes) for the photo tiles
    on disk inside the range of the area's manifest entry (`entry`, default
    photo_manifest(cfg)); (None, None) for an area without an entry.

    FileNotFoundError when tiles the area needs are not there. For a
    clipped area a tile that is not on disk is taken to lie outside the
    fetched ground and becomes grey (build_mosaic, MosaicGrid.read): right
    for a tile that was never fetched, and silently wrong for one that was
    fetched and is gone, whose grey would be relit, toned and written into
    the ground texture. Two tests:
    - the count. The entry's "tile_count" is the number of tiles the fetch
      made for the area (scripts/03_fetch_imagery.py: one <y>_<x>.jpg per
      tile of imagery.area_tiles, or an empty <y>_<x>.none where the source
      has no picture), so fewer than that inside the range means that tiles
      are missing. An entry without a count (written before the count
      existed) cannot be checked;
    - the names. The folder is shared by every area of a service, and a
      tile of another area inside this one's range would stand in for a
      missing one in the count. So when today's config asks for the tiles
      the entry counts (the same range, as many tiles: the config has not
      changed since the fetch), each tile of imagery.area_tiles(cfg) must be
      there by name. For a config that has changed since the fetch the
      names cannot be told, and the count alone is judged.

    The fingerprint is part of the photo's cache key: tiles that were cut
    again (other sizes) are another photo."""
    import hashlib

    if entry is None:
        entry = photo_manifest(cfg)
    if not entry:
        return None, None
    (x0, x1), (y0, y1) = entry["tile_x_range"], entry["tile_y_range"]
    folder = RAW / "imagery" / imagery.service(cfg) / str(cfg["imagery_zoom"])
    found = []
    if folder.is_dir():
        with os.scandir(folder) as listing:
            for item in listing:
                tile = _TILE_NAME.fullmatch(item.name)
                if tile and y0 <= int(tile.group(1)) <= y1 and x0 <= int(tile.group(2)) <= x1:
                    found.append((item.name, item.stat().st_size))
    want = entry.get("tile_count")
    if want is not None:
        have = {name.split(".")[0] for name, _ in found}
        try:  # the tiles the config asks for today
            needed = imagery.area_tiles(cfg)
            same_area = tuple(imagery.tile_range(cfg)) == (x0, x1, y0, y1) and len(needed) == want
        except Exception:  # a config that cannot say (no camera, no boundary file): the count alone, as before
            needed, same_area = None, False
        absent = [f"{y}_{x}.jpg" for x, y in needed if f"{y}_{x}" not in have] if needed is not None else []
        missing = f" (missing: {', '.join(absent[:5])}{', ...' if len(absent) > 5 else ''})" if absent else ""
        if len(found) < want:
            raise FileNotFoundError(
                f"{want - len(found)} of the {want} photo tiles that data/raw/MANIFEST.json lists for {cfg['name']} "
                f"are not in {folder}{missing}: run scripts/03_fetch_imagery.py")
        if same_area and absent:
            raise FileNotFoundError(
                f"{len(absent)} of the {want} photo tiles that {cfg['name']} needs are not in {folder}{missing}, "
                f"although the folder holds {len(found)} tiles inside the area's range: the others are tiles of "
                "another area. Run scripts/03_fetch_imagery.py")
    return len(found), hashlib.sha256(json.dumps(sorted(found)).encode()).hexdigest()


def photo_as_fetched(cfg, grid):
    """The whole-area photo as fetched: uint8 (grid.height, grid.width, 3)
    from the tiles on disk, after photo_tiles has found none missing."""
    photo_tiles(cfg)
    return grid.read()


def landcover_on_pixels(cfg, grid, job):
    """(land-cover class of every pixel, where the photo has a tile): what
    the tone and lawn steps both need. Putting the land cover on the
    photo's pixels takes 40 s for Media, so the classes are cached on their
    own (step "landcover_px", under job["landcover_key"]); within one build
    they are worked out once (job["classes"])."""
    if "classes" not in job:
        from pixelmedia import phototone

        hit = cache_read(cfg, "landcover_px", job["landcover_key"], ["classes"])
        if hit is None:
            classes = phototone.landcover_on_grid(cfg, grid)
            cache_write(cfg, "landcover_px", job["landcover_key"], compressed=True, classes=classes)
        else:
            classes = hit["classes"]
        job["classes"] = (classes, phototone.tile_mask(grid))
    return job["classes"]


def open_water(cfg, job):
    """(raster on the LiDAR lattice, polygons in local meters, QA) of the
    area's open water, or (None, [], {}) without "lidar_water_min_m2".

    The candidates are the patches the LiDAR got no return from
    (lidar_voids) and the land cover's water; pixelmedia.groundpaint
    .confirm_water judges them by the photo's near-infrared band (water
    swallows it; fresh asphalt, a dark car park and ground under bare trees
    swallow the laser's pulse too, and are no water), with the land cover's
    classes, the buildings' plans grown by WATER_OFF_PLANS_M to keep off,
    the LiDAR surface's height above the ground (the scanner's blind strip
    behind something tall is no water) and, when the strips' suns are known
    (job["made"]["suns"]: the shadow step finds them before it asks for the
    water), the ground in cast shade (a dark patch on pavement that lies in
    it is shade). A patch that is no water is relit and painted like the
    ground around it. An area without a four-band photo has no band to
    judge with: every no-return patch is water, as before the band was
    read (confirm_water without a band; nothing but the patches is handed
    over, so the raster is the patches').

    Found once a build (job["water"]) and kept with the photo of every
    cached step after that (job["made"]: "water", the raster; "water_bodies",
    the confirmed bodies as the GeoJSON the build writes for the repaint,
    groundpaint.water_bodies): a build that starts from a later cache is
    handed the same water, and a build that computes nothing can still
    write the file. The QA ("lidar_water") goes into the record of the step
    that found it."""
    if "water" not in job:
        made, min_void = job["made"], job["min_void"]
        if not min_void:
            job["water"] = (None, [], {})
        elif made.get("water") is not None:
            from pixelmedia import groundpaint

            origin, res, _ = lidar_lattice(cfg, job)
            job["water"] = (made["water"], groundpaint.water_polygons(made["water"], origin, res=res), {})
        else:
            from rasterio.features import rasterize

            from pixelmedia import groundpaint, landcover, lidar
            from pixelmedia.projection import local_frame

            log, plans = job["log"], job["plans"]
            mask, patches = lidar_voids(cfg, plans, float(min_void))
            origin, res, lattice = lidar_lattice(cfg, job)
            bands = photo_bands(cfg, job)
            candidates, judged = {"lidar_void": mask}, {}
            if bands is not None:
                codes = landcover_on_lattice(cfg, job)
                if codes is not None:
                    candidates["landcover"] = codes == landcover.WATER
                layers = lidar.load_layers(cfg, ("dsm", "ground"))
                ground = lidar.filled_ground(layers["ground"])
                with np.errstate(invalid="ignore"):
                    height = np.where(np.isfinite(layers["dsm"]), np.maximum(layers["dsm"] - ground, 0.0),
                                      0.0).astype(np.float32)
                del layers
                built = [(g, 1) for g in plans if not g.is_empty]
                exclude = np.zeros(lattice, bool)
                if built:
                    exclude = _grown(rasterize(built, out_shape=lattice, transform=lidar._transform(origin, res),
                                               fill=0, dtype="uint8").astype(bool), int(round(WATER_OFF_PLANS_M / res)))
                suns = made.get("suns")
                judged = {"valid": bands.valid, "classes": codes, "exclude": exclude, "height": height,
                          "shade": groundpaint.cast_shade(height, ground, suns, res=res) if suns else None}
                del ground, height, exclude
            nir = None if bands is None else bands.nir
            water, verdicts = groundpaint.confirm_water(candidates, nir, res=res, min_m2=float(min_void), **judged)
            del judged
            # without a band the water is the patches themselves, and so are its outlines
            found = patches if bands is None else groundpaint.water_polygons(water, origin, res=res)
            bodies = groundpaint.water_bodies(water, origin, local_frame(cfg), res=res, nir=nir, candidates=candidates)
            made["water"], made["water_bodies"] = water, bodies
            qa = {"min_m2": float(min_void), "min_width_m": LIDAR_WATER_MIN_WIDTH_M, "pieces": len(patches),
                  "m2": round(sum(g.area for g in patches), 1)}
            if bands is None:
                log(f"  photo: {len(patches)} patches without a LiDAR return "
                    f"({sum(g.area for g in patches):,.0f} m2) are taken for open water")
            else:
                # with a band to judge by: what was asked, what is water, and the verdict on every candidate
                confirmed = sum(1 for v in verdicts if v["water"])
                qa.update(candidates=len(verdicts), confirmed=confirmed, bodies=len(bodies["features"]),
                          water_m2=round(float(water.sum()) * res * res, 1), shade_known=bool(made.get("suns")),
                          patches=verdicts)
                log(f"  photo: {len(patches)} patches without a LiDAR return ({sum(g.area for g in patches):,.0f} m2) "
                    f"and the land cover's water: {confirmed} of {len(verdicts)} candidates are open water by the "
                    f"near-infrared band ({water.sum() * res * res:,.0f} m2 in {len(bodies['features'])} bodies)")
            job["water"] = (water, found, {"lidar_water": qa})
    return job["water"]


def _ground_fills_step(cfg, rgb, grid, job):
    """(photo, QA): the roof pictures of buildings that are gone since the
    photo, painted out from the ground around them
    (trueortho.fill_ground), for the area's entries of
    config/ground_fills.json (ground_fill_entries). After the true-ortho
    step and before the shadows: the lean model says where a gone roof's
    picture lies, and the relit photo should not hold it.

    An entry names a footprint of the footprint file or draws a polygon,
    and a buffer. A footprint is swept to where its roof's picture lies
    (trueortho.gone_roof_mask: the building's height times the lean of the
    strip that photographed the place, read off the strip raster) and grown
    by the entry's buffer; its height is the file's "height_attr_m" and
    GONE_ROOF_M for the roof, GONE_HEIGHT_M where the file has none. A
    polygon is what a reviewer drew on the photo: grown by its buffer, not
    swept. All places go into one mask; what stands there now (the surface
    the photo was corrected with) is neither painted nor painted from. The
    painted pixels join job["made"]["filled"], the made-up ground the later
    steps are told about. A place too deep to be painted from its rim
    (fill_ground's "deep_px") is an error of the entry and stops the
    build."""
    import shapely
    from shapely.geometry import shape as geometry

    from pixelmedia import reviewed, trueortho

    log, made = job["log"], job["made"]
    entries = ground_fill_entries(cfg)
    log(f"  photo: ground fills ({len(entries)} reviewed place{'' if len(entries) == 1 else 's'} painted out)")
    if made.get("model") is None or made.get("surface") is None:
        raise ValueError(f"config/{Path(reviewed.GROUND_FILLS).name} has entries for {cfg['name']} ("
                         f"{', '.join(str(e['id']) for e in entries)}), but the true-ortho step fitted no lean model "
                         "for this photo: where a gone roof's picture lies cannot be told")
    origin, res, lattice = lidar_lattice(cfg, job)
    surface, strips = made["surface"], made.get("strips")
    wanted = {str(e["footprint"]) for e in entries if "footprint" in e}
    footprints, eaves = {}, {}
    if wanted:
        frame = grid.frame
        for feature in json.loads(footprints_file(cfg).read_text())["features"]:
            key = str((feature.get("properties") or {}).get("objectid"))
            if key in wanted and feature.get("geometry"):
                footprints[key] = shapely.transform(geometry(feature["geometry"]),
                                                    lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))
                eaves[key] = feature["properties"].get("height_attr_m")
    # the outlines as they are (ground_fill_shapes also checks each: a footprint the file lacks, a shape far
    # from its entry's place); the buffer is laid round the swept outline below
    outlines = reviewed.ground_fill_shapes([{**e, "buffer_m": 0} for e in entries], grid.frame.to_local, footprints)
    model = trueortho.LeanModel.from_dict(made["model"])
    with np.errstate(invalid="ignore"):
        standing = np.asarray(surface) > 0
    mask, record = np.zeros(lattice, bool), []
    for entry, outline in zip(entries, outlines):
        height = None
        if "footprint" in entry:
            eave = eaves.get(str(entry["footprint"]))
            height = float(eave) + GONE_ROOF_M if eave else GONE_HEIGHT_M
        place = trueortho.gone_roof_mask([outline], [height], model, origin, lattice, res=res, strips=strips,
                                         buffer_m=float(entry["buffer_m"]))
        mask |= place
        # "standing_m2": what of the place stands today (a new building on the old one's site) and is left alone
        record.append({"id": entry["id"], **({"footprint": entry["footprint"]} if "footprint" in entry else {}),
                       "height_m": height, "buffer_m": float(entry["buffer_m"]),
                       "mask_m2": round(float(place.sum()) * res * res, 1),
                       "standing_m2": round(float((place & standing).sum()) * res * res, 1)})
    info = {}
    rgb, painted = trueortho.fill_ground(rgb, grid, mask, blocked=standing, origin=origin, res=res, info=info)
    if info.get("deep_px"):
        raise ValueError(f"config/{Path(reviewed.GROUND_FILLS).name}: {info['deep_px']:,} pixels of the places to "
                         f"fill for {cfg['name']} lie too deep to be painted from the ground around them: an entry's "
                         "shape is far larger than a building (look at its footprint or polygon and its buffer_m)")
    made["filled"] = painted if made.get("filled") is None else np.asarray(made["filled"], bool) | painted
    return rgb, {"ground_fills": {"entries": record, **info}}


def strip_suns(cfg, rgb, grid, job, roofs=None):
    """The sun of each flight strip of the photo handed in, found on it
    before anything is relit: a list of (azimuth, elevation) in degrees, or
    of pixelmedia.shadows.Sun records (which begin with the two), one per
    strip.

    The water needs them before the shadow step can be told what to leave
    (open_water: the cast shade tells a dark patch on pavement from a
    pool), and the shadow step finds them only inside its own call. So the
    search is made here, as shadows.correct makes it (the LiDAR surfaces
    with the plans' labels as the drawn roofs, the photo on the lattice,
    the open ground the photo shows, the flight date), and its suns are
    handed to that call, which then skips its own search: the cast shade
    and the relighting read one pair of suns. A config that pins the suns
    ("shadows": {"sun": [[azimuth, elevation], ...]}) is taken at its word.
    roofs: the plans' labels the shadow step is handed (shadows.plan_labels),
    or None."""
    from pixelmedia import lidar, photogrid, shadows

    options = cfg.get("shadows") if isinstance(cfg.get("shadows"), dict) else {}
    if options.get("sun") is not None:
        return [(float(sun[0]), float(sun[1])) for sun in options["sun"]]
    log = job["log"]
    layers = lidar.load_layers(cfg, ("dsm", "ground", "low"))
    origin, res = layers["origin"], layers["res"]
    surf = shadows.surfaces(layers["dsm"], layers["ground"], layers["low"], res, drawn=roofs)
    del layers
    cells = photogrid.mosaic_to_lidar(rgb, grid, origin, surf.ground.shape, method="bilinear", res=res)
    photo_ok = shadows._photo_ok(cells, grid.fill)
    np.nan_to_num(cells, copy=False, nan=0.0)
    day = shadows.flight_date(cfg)
    log("  shadows: finding the sun" + (f" of {day}" if day else "") + " (before the water is judged)")
    suns, _ = shadows.find_suns(shadows.luminance(cells), shadows.open_ground(surf, photo_ok), surf, res, day=day,
                                lonlat=(grid.frame.lon0, grid.frame.lat0), log=log)
    return list(suns)


def _shadows_step(cfg, rgb, grid, job):
    """(photo, QA) of pixelmedia.shadows for the photo handed in: the
    ground evenly lit, and the shadows cast on roofs lifted.

    What the step is handed beside the photo:
    - roofs: the plans of the scene's buildings as labels on the LiDAR
      lattice (shadows.plan_labels). The module must never run without
      them where there are plans: what the LiDAR's own roof rule misses of
      a plan would be shaded ground to it;
    - suns: where the water is judged by the photo's band, the sun of each
      flight strip, found once on this photo before anything is relit
      (strip_suns): the cast shade tells a dark patch on pavement from a
      pool (open_water), and the module is handed the same suns. Else the
      module finds its own, as before. Either way they are kept
      (job["made"]["suns"]: [[azimuth, elevation], ...]);
    - leave: the open water (open_water), grown by LIDAR_WATER_RIM_CELLS, is
      not relit; a patch the band says is no water is relit like the
      ground around it;
    - strips: the lean model's strip raster (job["made"]["strips"]), the one
      strip map of the photo steps, when the true-ortho step made one;
    - relight_roofs: after the true-ortho step (lean 0) a roof's picture
      lies on its roof, and the shadows cast on the plans' roofs are lifted
      too;
    - ndvi: the photo's NDVI where the area has the band (photo_bands), by
      which low LiDAR roofs the scene does not draw are told from hedges.
    The QA also holds the photo's white level from before relighting, as
    the module measured it, for the tone step."""
    from pixelmedia import shadows

    log, lean, made, plans = job["log"], job["lean"], job["made"], job["plans"]
    log(f"  photo: shadows (the ground evenly lit; lean {lean})")
    bands = photo_bands(cfg, job)
    origin, res, lattice = lidar_lattice(cfg, job)
    roofs = shadows.plan_labels(plans, origin, lattice, res) if plans else None
    suns = None
    if bands is not None and job["min_void"]:
        suns = strip_suns(cfg, rgb, grid, job, roofs)
        made["suns"] = [[float(sun[0]), float(sun[1])] for sun in suns]
    water_mask, _, water_qa = open_water(cfg, job)
    result = shadows.correct(rgb, grid, cfg, lean=float(lean), log=log, suns=suns,
                             leave=None if water_mask is None else _grown(water_mask, LIDAR_WATER_RIM_CELLS),
                             roofs=roofs, strips=made.get("strips"),
                             relight_roofs=roofs is not None and float(lean) == 0.0,
                             ndvi=None if bands is None else bands.ndvi)
    del water_mask
    report = result.report
    if suns is None:  # the module's own search: its suns, for the record and for whoever asks later
        made["suns"] = [[float(sun["azimuth"]), float(sun["elevation"])] for sun in report.get("suns") or []]
    # A strip whose shadows were too few to tell which sun lit it took a sun all the same (match_strips): said
    # aloud here and flagged in the QA, with what the step did on the roofs beside it
    unsure = list((report.get("strips_given") or {}).get("strips_without_enough_shadows") or [])
    if unsure:
        log(f"  shadows: WARNING: strip {', '.join(str(s) for s in unsure)} of the strip raster shows too few shadows "
            'to tell its sun (QA: "shadows", strips_given.evidence): look at the relit photo there')
    for name in ("roofs_relit", "roofs_not_drawn"):
        if report.get(name):
            log(f"  shadows: {name.replace('_', ' ')}: {json.dumps(report[name], default=_jsonable)}")
    # The photo's white point before relighting, for the tone step (see there): the module's own measure
    return result.rgb, {"shadows": report, "shadows_white_level_before": report.get("white_level"),
                        **({"shadows_strips_without_enough_shadows": unsure} if unsure else {}), **water_qa}


def _strip_balance_step(cfg, rgb, grid, job):
    """(photo, QA) of phototone.balance_strips for the photo handed in
    (changed in place): the photo's flight strips at one exposure, one gain
    per strip and channel from each strip's sunlit pavement level. After the
    shadow step (the levels are then the same in sun and relit shade) and
    before the tone curves are measured, on the lean model's strip raster
    (job["made"]["strips"]), the same strips the true-ortho and shadow steps
    used. The strips' levels are measured here: the shadow report lists its
    levels by sun, not by strip. Options under "strip_balance"
    (STRIP_BALANCE_OPTIONS). Its report, the curves it applied included, is
    the QA; a photo without a strip raster (no lean model) or with one strip
    is left as it is, and the report says so."""
    from pixelmedia import phototone

    log, strips = job["log"], job["made"].get("strips")
    options = step_options(cfg, "strip_balance", STRIP_BALANCE_OPTIONS)
    log("  photo: strip balance (the flight strips at one exposure)")
    if strips is None:
        return rgb, {"strip_balance": {"changed": False, "note": "no strip raster (the true-ortho step fitted no lean "
                                                                  "model): nothing to balance"}}
    classes, valid = landcover_on_pixels(cfg, grid, job)
    origin, res, _ = lidar_lattice(cfg, job)
    rgb, report = phototone.balance_strips(rgb, grid, strips, origin, classes=classes, valid=valid, res=res,
                                           in_place=True, **options)
    return rgb, {"strip_balance": report}


def _tone_step(cfg, rgb, grid, job, qa):
    """(photo, QA) of pixelmedia.phototone for the photo handed in (changed
    in place). qa: the record of the steps before it; when the shadow step
    ran, the white point is the one it measured before relighting."""
    from pixelmedia import phototone

    job["log"]("  photo: tone")
    classes, valid = landcover_on_pixels(cfg, grid, job)
    tone_cfg, tone = cfg, cfg.get("photo_tone")
    white_before = qa.get("shadows_white_level_before")
    if white_before is not None and not (isinstance(tone, dict) and "white_level" in tone):
        # Relighting pushes a few bright things that stood in shade to 255 (0.02 % of
        # Media's pixels), which moves the brightest 0.01 % from 233 to 255: measured on
        # the relit photo, the tone curve would squeeze every bright roof to make room for
        # them. The white point is the photo's own, from before the shadow step
        tone_cfg = {**cfg, "photo_tone": {**(tone if isinstance(tone, dict) else {}),
                                          "white_level": white_before}}
    rgb, step_qa = phototone.tone_photo(tone_cfg, rgb, grid, classes, valid=valid, in_place=True)
    if tone_cfg is not cfg:
        step_qa["photo_tone_white_level_from"] = "the photo before the shadow step"
    return rgb, step_qa


def dried_ponds(cfg, job, water, bed_share=DRIED_POND_BED_SHARE):
    """(polygons, QA) of the ponds a wetland inventory draws that are dry
    today and left a bed, for the lawn step: every polygon of
    lawns.pond_hints(cfg) in which
    - the open water the build confirmed (`water`, open_water's raster on
      the LiDAR lattice, or None) covers under DRIED_POND_WATER_SHARE of the
      outline, and
    - the bed covers `bed_share` of it or more (DRIED_POND_BED_SHARE unless
      the config's "dried_ponds" names its own "bed_share"; at 0 the water
      alone decides): cells that are no
      confirmed water, that the land cover does not call built
      (groundpaint.PAVED: structures and pavement, bare or under canopy) and
      whose NDVI is under lawns.POND_BED_NDVI, the weak signal of a bed.
    A rule, not a list of names or a drawn outline: Media's Broomall's Lake,
    drained in 2017, is dead reeds, which the lawn step painted as one
    smooth lawn; a pond that is built over, or whose ground reads like the
    lawn and the woods around it, has no bed to keep, and a kept "bed"
    there is lawn left unpainted (see DRIED_POND_BED_SHARE). Only with the
    config's "dried_ponds", and only where the area has the band
    (photo_bands). The QA lists every hinted pond with its place, its
    shares of water and of bed, and its verdict."""
    from rasterio.features import rasterize

    from pixelmedia import groundpaint, lawns, lidar
    from pixelmedia.projection import local_frame

    origin, res, lattice = lidar_lattice(cfg, job)
    bands, codes = photo_bands(cfg, job), landcover_on_lattice(cfg, job)
    with np.errstate(invalid="ignore"):
        weak = bands.ndvi < lawns.POND_BED_NDVI  # an unknown cell (NaN) is no bed
    if codes is not None:
        weak &= ~np.isin(codes, groundpaint.PAVED)
    if water is not None:
        weak &= ~water
    frame = local_frame(cfg)
    dry, record = [], []
    for pond in lawns.pond_hints(cfg):
        cells = rasterize([(pond, 1)], out_shape=lattice, transform=lidar._transform(origin, res), fill=0,
                          dtype="uint8").astype(bool)
        inside = int(cells.sum())
        wet = int((cells & water).sum()) / inside if water is not None and inside else 0.0
        bed = int((cells & weak).sum()) / inside if inside else 0.0
        at = pond.representative_point()
        lon, lat = frame.to_wgs84(at.x, at.y)
        record.append({"lonlat": [round(float(lon), 6), round(float(lat), 6)], "m2": round(float(pond.area), 1),
                       "water_share": round(wet, 3), "bed_share": round(bed, 3),
                       "dry": bool(inside) and wet < DRIED_POND_WATER_SHARE and bed >= bed_share})
        if record[-1]["dry"]:
            dry.append(pond)
    return dry, record


def _lawns_step(cfg, rgb, grid, job):
    """(photo, QA) of pixelmedia.lawns.lawn_photo for the photo handed in
    (changed in place): dormant grass painted green on the land cover's
    word, off the buildings' plans (job["plans"]; "lawn_building_margin_m")
    and off the open water (open_water).

    Where the area has the photo's near-infrared band (photo_bands) the
    step is also handed:
    - ndvi: nothing is painted where nothing grows, and lawn under bare
      crowns is; with the LiDAR's open ground and canopy height
      (lawns.lidar_inputs);
    - filled: the ground whose colour is made up (job["made"]["filled"]: the
      true-ortho step's mask on the photo's pixels joined with the ground
      fills), where the band shows the roof that hid the ground and is not
      believed. A bool mask in every build, also one that starts from a
      later cache (it travels with the cached photos); False said outright
      for an area whose true-ortho step is off;
    - keep: ground that is never painted. The roof surface the photo was
      corrected with, without the foliage the band shows in it
      (lawns.roof_keep: the pictures of porches and eaves beyond the plans),
      and, with the config's "dried_ponds" ({"reach_m": ...}, and
      "bed_share" for another share than DRIED_POND_BED_SHARE), the bed of
      every pond that is dry today (dried_ponds, lawns.pond_bed).
    Without the band the call is the one of before, and "dried_ponds", which
    cannot act without it, is refused."""
    from pixelmedia import lawns

    log, made = job["log"], job["made"]
    log("  photo: lawns (two to five minutes)")
    classes, valid = landcover_on_pixels(cfg, grid, job)
    margin = cfg.get("lawn_building_margin_m")
    water_mask, water, water_qa = open_water(cfg, job)
    bands = photo_bands(cfg, job)
    ponds = cfg.get("dried_ponds")
    more, ponds_qa = {}, {}
    if bands is not None:
        filled = made.get("filled")
        more.update(ndvi=bands.ndvi, **lawns.lidar_inputs(cfg), filled=False if filled is None else filled)
        keep = []
        if made.get("surface") is not None:
            keep.append(lawns.roof_keep(made["surface"], bands.ndvi))
        if ponds:
            options = step_options(cfg, "dried_ponds", DRIED_PONDS_OPTIONS)
            bed_share = float(options.pop("bed_share", DRIED_POND_BED_SHARE))
            dry, hinted = dried_ponds(cfg, job, water_mask, bed_share)
            if dry:
                keep.append(lawns.pond_bed(dry, bands.ndvi, bands.origin, bands.res, **options))
            ponds_qa = {"dried_ponds": {**options, "bed_share": bed_share, "ponds": hinted, "dry": len(dry)}}
        if keep:
            more["keep"] = keep
    rgb, step_qa = lawns.lawn_photo(cfg, rgb, grid, classes, buildings=job["plans"], water=water,
                                    valid=valid, in_place=True,
                                    **({"building_margin_m": float(margin)} if margin is not None else {}),
                                    **more, **lawns.landcover_lawn_config(cfg))
    step_qa.update(water_qa)
    step_qa.update(ponds_qa)
    return rgb, step_qa


def _water_paint_step(cfg, rgb, grid, job):
    """(photo, QA) of pixelmedia.groundpaint.paint_water for the photo
    handed in (changed in place): the open water (open_water) in the water
    repaint's colour, with a little of the photo's own variation and a soft
    edge inside the water. The last step: the colour is a final one (the
    tone step would take the blue out of it, the lawn step paint its
    banks). Options under "water_paint" (WATER_PAINT_OPTIONS); the repaint
    and the QA scan read the colour and the texture from the same key
    (waterpaint.painted_test)."""
    from pixelmedia import groundpaint, phototone

    log = job["log"]
    options = step_options(cfg, "water_paint", WATER_PAINT_OPTIONS)
    log("  photo: water paint (open water in the repaint's colour)")
    water, _, water_qa = open_water(cfg, job)
    origin, res, _ = lidar_lattice(cfg, job)
    rgb, report = groundpaint.paint_water(rgb, grid, water, origin, res=res, valid=phototone.tile_mask(grid),
                                          in_place=True, **options)
    return rgb, {"water_paint": report, **water_qa}


def rail_file(cfg):
    """The file the rail paint reads an area's tracks from:
    data/raw/<area>_rail.geojson (scripts/04e_fetch_rail.py)."""
    return RAW / f"{cfg['name']}_rail.geojson"


def rail_paint_options(cfg, grid):
    """The options a config gives the rail paint ("rail_paint": true, or an
    object of RAIL_PAINT_OPTIONS), checked. The chain asks before its
    minutes of work, and the step again: the options' names (step_options)
    and values, the sizes against the ground's median filter on this
    photo's pixels (railpaint.checked: a rail the filter takes out would
    be a paint that reports its pixels and shows no track), and the area's
    files, which must be there and readable (railpaint.area_lines).
    ValueError or FileNotFoundError naming the option or the file."""
    from pixelmedia import railpaint

    options = step_options(cfg, "rail_paint", RAIL_PAINT_OPTIONS)
    if not rail_file(cfg).exists():
        raise FileNotFoundError(f'"rail_paint" needs the area\'s tracks, and {rail_file(cfg)} is not there '
                                "(scripts/04e_fetch_rail.py fetches it; or take the option out)")
    railpaint.checked(options, pixel_m=grid.pixel_m, median_px=(cfg.get("ground_filter") or {}).get("median_px"))
    railpaint.area_lines(cfg, RAW)
    return options


def _rail_paint_step(cfg, rgb, grid, job):
    """(photo, QA) of pixelmedia.railpaint.paint_area for the photo handed
    in (changed in place): the area's railway and trolley tracks (rail_file)
    as a bed, sleepers and two rails; in a roadway the rails alone, under a
    road's bridge nothing; nothing on the buildings' plans (job["plans"])
    nor where the photo holds no picture. The last step: its colours are
    final ones, and it paints over whatever the photo shows of the track
    (the lawn step would paint a bed's edge, the tone step shift its
    grey). Options under "rail_paint" (rail_paint_options)."""
    from pixelmedia import phototone, railpaint

    log = job["log"]
    options = rail_paint_options(cfg, grid)
    log("  photo: rail paint (the tracks: a bed, sleepers and two rails)")
    rgb, report = railpaint.paint_area(cfg, rgb, grid, plans=job["plans"], valid=phototone.tile_mask(grid), raw=RAW,
                                       in_place=True, **options)
    return rgb, {"rail_paint": report}


# The names area_photo's `job` uses itself: nothing handed in may take one
JOB_NAMES = ("plans", "new", "lean", "min_void", "landcover_key", "log", "classes", "water", "made", "bands", "lattice",
             "lattice_classes")


def area_photo(cfg, plans, new=None, upstream=None, log=print, handed=None, made=None):
    """(rgb, grid, QA): the whole-area photo after the photo steps the
    config switches on, or None when none is on (nothing is read then).

    plans: one shapely plan per scene building, local meters (lawns stay off
    them; the true-ortho step is confirmed by them; the shadow step's
    roofs); new: per plan, whether the building is probably newer than the
    photo; upstream: the cache key of those buildings. rgb is uint8
    (grid.height, grid.width, 3) on grid =
    photogrid.MosaicGrid.for_area(cfg): the pixels of build_mosaic(cfg)
    after the steps, before the median filter.

    The order of the chain: the photo as fetched, true-ortho, ground fills,
    shadows, strip balance, tone, lawns, water paint, rail paint
    (PHOTO_STEPS). Each step is a function of its own (_true_ortho_step,
    _ground_fills_step, _shadows_step, _strip_balance_step, _tone_step,
    _lawns_step, _water_paint_step, _rail_paint_step; the photo as fetched:
    photo_as_fetched) and its cache key holds that function's code and this
    one's (STEP_FUNCTIONS).
    `job` carries what the steps share: the plans, the flags, the lean, the
    log, what is worked out once for several steps (the land cover on the
    photo's pixels and on the LiDAR lattice, the photo's bands, the open
    water), and job["made"]: what the steps have made beside the photo for
    the steps after them. The true-ortho step puts in the made-up pixels
    ("filled", "unseen_roof"), the surface it corrected with, the strip
    raster and the lean model; the ground fills add their pixels to
    "filled"; the shadow step the suns; whichever step first asks for the
    water, the water (open_water). It is stored with the photo of every
    cached step (pack_made), so a build that starts from a later cache
    hands the steps that still run what a build from the tiles hands them:
    the lawn step its filled mask and roof surface, the strip balance its
    strips, the water paint its water. `made`, a dict, receives it all at
    the end (an output, not an input: what main_single needs of it is the
    water-bodies file's content).

    What a step's key must be told. The keys find code by themselves, not
    data:
    - a config key or a file a step starts to read is named in `settings`
      or `files` below (a file a step both makes and reads: when its key is
      made the file must be the one the step will read). The photo's bands
      are named by their own key (bands_key) in the steps that read them;
    - what a step takes from job["made"] was made by a step before it, from
      that step's photo and inputs: its key is upstream, so the later key
      follows by itself;
    - anything made outside the chain and handed to it (a raster, a list of
      shapes, flags) comes in through `handed`, a dict {name: value} of
      plain data, shapely geometries and numpy arrays: every entry reaches
      the step functions as job[name], and a digest of it all (digest) is
      part of every photo step's key. That is the one way in: an argument
      added to this function beside it would be in no key. The plans and
      the flags are handed the same way: their digest is in every photo
      step's key, beside `upstream`, so the same buildings' key with other
      plans or flags is another question (a step that reads no buildings
      runs again with them all the same: the price of a rule without
      exceptions; where the true-ortho step is on it costs nothing, since
      every step follows that one). The roofs path hands the buildings'
      eaves and tops ("eaves", "tops": area_buildings) for the true-ortho
      step's plan surface."""
    steps = photo_steps_on(cfg)
    if not steps:
        return None
    import time

    from pixelmedia.photogrid import MosaicGrid

    plans = list(plans)
    new = [False] * len(plans) if new is None else list(new)
    handed = dict(handed or {})
    taken = sorted(set(handed) & set(JOB_NAMES))
    if taken:
        raise ValueError(f"handed: {taken} are names the photo chain uses itself ({', '.join(JOB_NAMES)})")
    ortho = "true_ortho" in steps
    min_void = cfg.get("lidar_water_min_m2")
    # the photo's red and near-infrared bands by their own key (None without a four-band photo): in the key of
    # the steps that read them, or read the water that is judged by them
    bands = bands_key(cfg) if {"shadows", "lawns", "water_paint"} & set(steps) else None
    # A setting that cannot act stops the build here, before the minutes of work, not at its step
    if "strip_balance" in steps:
        step_options(cfg, "strip_balance", STRIP_BALANCE_OPTIONS)
        if not ortho:
            raise ValueError('"strip_balance" needs "true_ortho": the strips are the lean model\'s, which that step '
                             "fits")
    if "water_paint" in steps:
        step_options(cfg, "water_paint", WATER_PAINT_OPTIONS)
        if not min_void:
            raise ValueError('"water_paint" needs "lidar_water_min_m2": the water to paint is found only with it')
    if cfg.get("dried_ponds") and "lawns" in steps:
        step_options(cfg, "dried_ponds", DRIED_PONDS_OPTIONS)
        if bands is None:
            raise ValueError('"dried_ponds" needs the photo\'s near-infrared band (a dried pond\'s bed is told from '
                             f"the lawn around it by it), and {cfg['name']} has no four-band photo")
    grid = MosaicGrid.for_area(cfg)
    if "rail_paint" in steps:  # its options by name and by value, its files, its sizes on this photo's pixels
        rail_paint_options(cfg, grid)
    manifest = photo_manifest(cfg)
    shadow_options = cfg.get("shadows") if isinstance(cfg.get("shadows"), dict) else {}
    # A roof's picture lies up to 0.45 m beside its roof per meter of height
    # in the photo as fetched, and on its roof after the true-ortho step
    lean = shadow_options.get("lean", 0.0 if ortho else 0.45)
    settings = {
        "true_ortho": {"options": cfg.get("true_ortho_options"), "confirm": cfg.get("true_ortho_confirm")},
        "ground_fills": {"area": cfg["name"]},
        "shadows": {"shadows": shadow_options, "lean": lean, "lidar_water_min_m2": min_void, "bands": bands},
        "strip_balance": {"strip_balance": cfg.get("strip_balance")},
        "tone": {"photo_tone": cfg.get("photo_tone")},
        "lawns": {"lawn_landcover": cfg.get("lawn_landcover"), "margin_m": cfg.get("lawn_building_margin_m"),
                  "lidar_water_min_m2": min_void, "bands": bands, "dried_ponds": cfg.get("dried_ponds")},
        "water_paint": {"water_paint": cfg.get("water_paint"), "lidar_water_min_m2": min_void, "bands": bands},
        "rail_paint": {"rail_paint": cfg.get("rail_paint")},
    }
    fills_files = []
    if "ground_fills" in steps:  # the reviewed list itself, and the footprint file its entries name footprints of
        from pixelmedia import reviewed

        fills_files = [*_area_files(cfg), reviewed.GROUND_FILLS, footprints_file(cfg)]
    files = {
        "true_ortho": _area_files(cfg),
        "ground_fills": fills_files,
        "shadows": _area_files(cfg),
        "strip_balance": _area_files(cfg),
        "tone": _area_files(cfg),
        "lawns": _area_files(cfg, "wetlands.geojson", "streets.geojson"),
        "water_paint": _area_files(cfg),
        # the tracks, the streets (where a roadway is) and the Overpass replies beside them (which ways are
        # bridges, which track a way is): all the paint reads, and nothing of the LiDAR or the land cover
        "rail_paint": [rail_file(cfg), *(RAW / f"{cfg['name']}_{name}" for name in (
            "streets.geojson", "rail_overpass.json", "streets_overpass.json"))],
    }
    where = {**_area_settings(cfg), "manifest": {k: manifest[k] for k in PHOTO_MANIFEST_KEYS if k in manifest}
             if manifest else manifest}
    landcover_key = step_key("landcover_px", where, _area_files(cfg))
    photo_key = step_key("photo", {**where, "tiles": photo_tiles(cfg, manifest)[1]})
    # What the steps are handed from outside the chain (all of it travels in `job`, to every step), as every
    # step's key holds it: the buildings by the key of the step that made them (upstream) and by what they are
    # (the plans, the flags); the rest by what it is. Every step's key, not only those that read the buildings
    # today: a step that started to read job["plans"] would otherwise do so behind its key's back
    handed_key = [upstream, digest(plans, new), *([digest(handed)] if handed else [])]
    keys, prev = {}, photo_key
    for s in steps:
        # the land cover on the photo's pixels is upstream of the steps that read it
        keys[s] = step_key(s, settings[s], files[s], [prev, *handed_key, *([landcover_key] if s in (
            "strip_balance", "tone", "lawns") else [])])
        prev = keys[s]
    # Start after the last step whose cached photo is the one for its key
    # (and can be read: a damaged file is no cache). Each cached step also
    # holds the QA of every step up to it and what the chain had made by
    # then, so the caches of the steps before it are not needed (and may be
    # deleted)
    start, rgb, qa, seconds, carried = 0, None, {}, {}, {}
    t0 = time.monotonic()
    for i in reversed(range(len(steps))):
        if steps[i] not in PHOTO_STEPS_CACHED:
            continue
        hit = cache_read(cfg, f"photo_{steps[i]}", keys[steps[i]], ["rgb", "meta", "made"])
        if hit is not None:
            start, rgb, qa = i + 1, hit["rgb"], json.loads(str(hit["meta"]))
            carried = unpack_made(hit["made"]) if "made" in hit else {}
            del hit
            break
    if start:
        log(f"  photo: after {', '.join(steps[:start])} from the cache ({time.monotonic() - t0:.1f} s)")
    else:
        rgb = photo_as_fetched(cfg, grid)
        log(f"  photo: {grid.width:,} x {grid.height:,} px as fetched ({time.monotonic() - t0:.1f} s)")
    job = {**handed, "plans": plans, "new": new, "lean": lean, "min_void": min_void,
           "landcover_key": landcover_key, "log": log, "made": carried}
    for s in steps[start:]:
        t0 = time.monotonic()
        if s == "true_ortho":
            rgb, step_qa = _true_ortho_step(cfg, rgb, grid, job)
        elif s == "ground_fills":
            rgb, step_qa = _ground_fills_step(cfg, rgb, grid, job)
        elif s == "shadows":
            rgb, step_qa = _shadows_step(cfg, rgb, grid, job)
        elif s == "strip_balance":
            rgb, step_qa = _strip_balance_step(cfg, rgb, grid, job)
        elif s == "tone":
            rgb, step_qa = _tone_step(cfg, rgb, grid, job, qa)
        elif s == "lawns":
            rgb, step_qa = _lawns_step(cfg, rgb, grid, job)
        elif s == "water_paint":
            rgb, step_qa = _water_paint_step(cfg, rgb, grid, job)
        else:
            rgb, step_qa = _rail_paint_step(cfg, rgb, grid, job)
        seconds[s] = round(time.monotonic() - t0, 1)
        qa.update(json.loads(json.dumps(step_qa, default=_jsonable)))
        if s in PHOTO_STEPS_CACHED:
            cache_write(cfg, f"photo_{s}", keys[s], rgb=rgb, meta=np.array(json.dumps(qa)), made=pack_made(carried))
        log(f"  photo: {s} done in {seconds[s]:.0f} s (peak memory so far {peak_memory_mb():,} MB)")
    if made is not None:
        made.update(carried)
    qa["photo_steps"] = {"on": steps, "from_cache": steps[:start], "seconds": seconds}
    qa["photo_key"] = prev
    # every step's key, for the record: which step's question changed between two builds
    qa["photo_keys"] = {"photo": photo_key, "landcover_px": landcover_key, **keys}
    return rgb, grid, qa


# JPEG quality of the ground texture
GROUND_JPEG_QUALITY = 92


def ground_key(cfg, photo_key, photo=None):
    """The key of the single scene's ground texture file for a photo (the
    key area_photo reports for it): the photo, the median filter, the JPEG
    quality, and the code and libraries that make the file from the photo
    (step "ground": scene_ground with all it calls, save_ground_texture,
    Pillow). photo: (rgb, grid), the photo as it is handed to scene_ground;
    its pixels are part of the key (digest), so a photo changed on the way
    from the photo steps (in a function between the steps) is another
    photo. None when something in the ground step repaints the texture from
    more than the photo (park-polygon lawns, bridge shadows, bridge decks):
    the file is then always written anew."""
    if photo_key is None or cfg.get("lawn_correct") not in (None, False, "landcover") \
            or cfg.get("bridge_shadows") or cfg.get("bridge_structures"):
        return None
    return step_key("ground", {"ground_filter": cfg.get("ground_filter"), "jpeg_quality": GROUND_JPEG_QUALITY},
                    upstream=[photo_key, *([digest(photo[0])] if photo is not None else [])])


def ground_is_current(cfg, key, path):
    """Is the ground texture at `path` the one written for `key`? The
    record (a cache entry "ground") holds the key and the file's name, size
    and content hash, so a texture replaced by hand does not count."""
    if key is None or not Path(path).exists():
        return False
    record = cache_read(cfg, "ground", key, ["texture"])
    return record is not None and json.loads(str(record["texture"])) == _file_key(path)


def save_ground_texture(image, path):
    """Write a ground texture (a PIL image) to `path` as a JPEG of
    GROUND_JPEG_QUALITY. The format is named, because the path is a
    temporary one (written_beside): a build cut off while it encodes 127
    million pixels must leave the texture of the build before it, not half
    a file, which the renderer would draw as black ground and black roofs.
    How the file is made from the picture is part of the texture's key
    (STEP_FUNCTIONS "ground")."""
    image.save(path, format="JPEG", quality=GROUND_JPEG_QUALITY)


def scene_ground(cfg, frame, photo, buildings, path=None, tile_range=None):
    """(ground, QA): a scene's ground (prepare_ground's dict: the mosaic,
    its extent, the UV fit, the texture) and its texture file.

    Everything that changes the texture's pixels on the way from the photo
    to the file happens in this function, and the file is written here: its
    code, with all it calls, is the code of the texture's key
    (STEP_FUNCTIONS "ground"), and what a caller does to ground["ground"]
    afterwards cannot reach the file. A paint that is to show in the
    texture belongs in a photo step (area_photo) or here, nowhere after.

    photo: (rgb, grid), the whole-area photo after the photo steps, or None
    for the tiles as fetched; buildings: the loaded footprints the
    park-polygon lawns keep off; tile_range: a render tile's tiles. path:
    where the texture is written (a temporary path: written_beside). None
    writes no file, for a build that keeps the texture an earlier build
    wrote for the same key (ground_is_current): the median filter, most of
    what a rebuild of an unchanged area costs, is then left out, and
    "ground" is the mosaic itself."""
    ground = prepare_ground(cfg, frame, tile_range, photo=photo, filter_texture=path is not None)
    qa = lawn_correct_ground(cfg, frame, ground, buildings)
    qa.update(bridge_shadow_ground(cfg, frame, ground))
    qa.update(bridge_deck_ground(cfg, frame, ground))
    if path is not None:
        save_ground_texture(ground["ground"], path)
    return ground, qa


def photo_mosaic(photo, tile_range=None):
    """(mosaic image, origin_px, zoom) like build_mosaic, from a whole-area
    photo (rgb, grid) that the photo steps have changed. With a tile_range =
    (x0, x1, y0, y1) the tiles are cut from it; tiles the whole-area photo
    does not reach are the grid's fill color, as tiles that were never
    fetched are in build_mosaic."""
    rgb, grid = photo
    if tile_range is None:
        return Image.fromarray(rgb), (grid.x0, grid.y0), grid.zoom
    x0, x1, y0, y1 = tile_range
    w, h = (x1 - x0 + 1) * TILE, (y1 - y0 + 1) * TILE
    out = np.empty((h, w, 3), np.uint8)
    out[:] = np.asarray(grid.fill, np.uint8)
    # the window in the whole-area photo, clipped to it
    c0, r0 = x0 * TILE - grid.x0, y0 * TILE - grid.y0
    sc0, sr0 = max(c0, 0), max(r0, 0)
    sc1, sr1 = min(c0 + w, grid.width), min(r0 + h, grid.height)
    if sc1 > sc0 and sr1 > sr0:
        out[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = rgb[sr0:sr1, sc0:sc1]
    return Image.fromarray(out), (x0 * TILE, y0 * TILE), grid.zoom


def camera_params(cfg, cam):
    """Camera placement for three.js. The camera sits `camera_distance_m`
    back along the view direction with a far plane at twice that. 3 km is
    plenty for a 1 km neighborhood, but a 7 km area needs more: at 3 km the
    far edge of downtown fell past the far plane and was cut off."""
    return cam.three_js_params(cfg.get("camera_distance_m", 3000.0))


# "tree_tint": how render/render.js tints the tree balls.
#   "order" (default)  from one seeded sequence, in the order of the scene's
#                      list, as always: a tree dropped from the list changes
#                      the tint of every ball after it (with one rule of the
#                      tree search changed, 4,031 of Media's 18,928 balls
#                      changed color without having moved), so frames of
#                      two builds cannot be compared pixel for pixel
#   "position"         each ball from its own position: the scene then says
#                      "tree_tint": "position", and dropping or adding a
#                      tree recolors no other. Paint only: no cached step
#                      and no mask changes.
TREE_TINTS = ("order", "position")


def scene_dict(cfg, frame, cam, frames, ground, ground_rel, buildings, trees, tubes=None, texture_sha256=None):
    """tubes: [{"id", "pts": [[east, north, z], ...], "r", "color"}] for
    render/render.js; the key is left out when there are none, so scenes
    without bridges are unchanged. texture_sha256: the sha256 of the texture
    file the scene is written with ("ground": {"sha256"}): the render script
    refuses a scene whose texture on disk is another
    (browser_render.texture_fault). Only for a build of cached steps
    (texture_named); any other scene is written as it always was. With
    the config's "tree_tint": "position" the scene says so (TREE_TINTS)."""
    mpp = cam.meters_per_pixel
    cu, cv = ground["uv"]
    scene = {
        "name": cfg["name"],
        "origin_wgs84": [frame.lon0, frame.lat0],
        "camera": camera_params(cfg, cam),
        "meters_per_pixel": mpp,
        "frame_px": cfg["camera"]["frame_px"],
        "frames": [{"name": f.name, "col": f.col, "row": f.row, **f.frustum(mpp)} for f in frames],
        "ground": {
            "image": ground_rel,
            "extent_m": ground["extent_m"],
            "uv_poly": {"u": cu, "v": cv},
            **({"sha256": texture_sha256} if texture_sha256 else {}),
        },
        "buildings": buildings,
        "trees": trees,
    }
    if tubes:
        scene["tubes"] = tubes
    tint = cfg.get("tree_tint", TREE_TINTS[0])
    if tint not in TREE_TINTS:
        raise ValueError(f'"tree_tint" must be one of {TREE_TINTS}, not {tint!r}')
    if tint != TREE_TINTS[0]:
        scene["tree_tint"] = tint
    return scene


# A QA entry longer than this as JSON is written to the file but not printed
QA_PRINT_CHARS = 1500


def qa_record(info, buildings_count, tallest, trees_count, extra):
    """The QA file's content, as a dict."""
    return {
        "buildings_downloaded": info["downloaded"],
        "buildings_in_scene": buildings_count,
        "buildings_dropped": info["dropped"],
        "height_source_counts": dict(info["sources"]),
        "height_outliers_max_gt_ratio_x_approx": info["outliers"],
        "tallest_buildings_m": tallest,
        "trees_in_scene": trees_count,
        **({"height_overrides": info["height_overrides"]} if info.get("height_overrides") else {}),
        **extra,
    }


def qa_text(qa):
    """The QA file's text. Made before any output of the build is replaced:
    a value JSON cannot write must stop the build while the scene, the
    texture and the QA file are still those of the build before."""
    return json.dumps(qa, indent=2, default=_jsonable) + "\n"


def say_qa(cfg, qa, info):
    """The QA on the terminal: the short entries. Long lists and the long
    reports of the photo steps (hundreds of lines each) are in the file."""
    short = {k: v for k, v in qa.items() if (not isinstance(v, list) or len(v) < 6)
             and len(json.dumps(v, default=_jsonable)) <= QA_PRINT_CHARS}
    print(json.dumps(short, indent=2, default=_jsonable))
    if len(short) < len(qa):
        print(f"({len(qa) - len(short)} longer entries are in data/processed/{cfg['name']}_qa.json: "
              f"{', '.join(k for k in qa if k not in short)})")
    print(f"height outliers: {len(info['outliers'])}; dropped: {len(info['dropped'])}")


def write_qa(cfg, info, buildings_count, tallest, trees_count, extra):
    """Write the QA file (beside its name, then renamed) and say it."""
    qa = qa_record(info, buildings_count, tallest, trees_count, extra)
    text = qa_text(qa)
    with written_beside(PROCESSED / f"{cfg['name']}_qa.json") as tmp:
        tmp.write_text(text)
    say_qa(cfg, qa, info)


def texture_named(cfg, path):
    """The sha256 of the texture file at `path` for the scene to name
    (scene_dict), or None for a build without cached steps: its scenes are
    written as they always were."""
    return _file_hash(path) if cached_steps_on(cfg) else None


def scene_counts(area, parts):
    """(buildings in the scene, QA beside it) for write_qa. `parts`: the ids
    of the scene's buildings. Where pixelmedia.roofs shapes the buildings
    every prism is a scene building of its own ("<objectid>-<k>",
    "s<id>-<k>"), and "buildings_in_scene" would count 37,106 buildings in
    a town of 3,012: there it is the number of buildings with a prism in
    the scene, and the prisms are counted as "scene_parts". Any other
    config: the number of scene buildings, as always, and nothing beside
    it."""
    parts = list(parts)
    if area["roofs"] is None:
        return len(parts), {}
    return len({str(i).rsplit("-", 1)[0] for i in parts}), {"scene_parts": len(parts)}


def footprint_plans(buildings):
    """One shapely plan per loaded footprint (load_buildings), local meters:
    what the photo steps keep lawns off when the buildings are not shaped
    by pixelmedia.roofs."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    return [unary_union([Polygon(p[0], p[1:]) for p in b["polys"]]).buffer(0) for b in buildings]


def lidar_grid_check(cfg, log=print):
    """QA about the area's cached LiDAR grid ({"lidar_grid": {...}}, or {}
    when there is none yet), for a build whose steps read it (roofs, LiDAR
    trees, the photo steps). The grid is the root of every cached step. One
    that records what it was made from (pixelmedia.lidar.grid_status) and is
    no longer the grid of today's config, tiles and gridding code stops the
    build: everything computed from it would be stale, and nothing would say
    so. PM_KEEP_LIDAR_GRID=1 uses it all the same (the LiDAR tiles may be
    gone from disk), and the QA says so. A grid made before the record
    existed cannot be judged: it is used as it is, and that is said."""
    from pixelmedia import lidar

    status = lidar.grid_status(cfg, raw=RAW)
    if not status.get("exists"):
        return {}
    name = lidar.grid_cache_path(cfg).name
    if not status["keyed"]:
        log(f"  lidar grid: data/processed/{name} was made before grids recorded what they were made from; it cannot "
            "be checked against today's tiles and gridding code (delete it to regrid)")
        return {"lidar_grid": {"keyed": False}}
    if status["current"]:
        return {"lidar_grid": {"keyed": True, "key": status["key"]}}
    what = "; ".join(status["differs"])
    if os.environ.get("PM_KEEP_LIDAR_GRID") == "1":
        log(f"  WARNING: data/processed/{name} is not the grid of today's config, tiles and gridding code ({what}); "
            "it is used all the same (PM_KEEP_LIDAR_GRID=1)")
        return {"lidar_grid": {"keyed": True, "key": status["key"], "kept_although": status["differs"]}}
    raise ValueError(f"data/processed/{name} is not the grid of today's config, tiles and gridding code: {what}. "
                     "Every step of the build reads it. Delete the file to grid the LiDAR tiles again (about four "
                     "minutes for Media; scripts/04c_fetch_lidar.py fetches tiles that were pruned), or set "
                     "PM_KEEP_LIDAR_GRID=1 to use it as it is")


def cached_steps_on(cfg):
    """Does the config switch on a step whose result is cached (roofs,
    LiDAR trees, a photo step)? Such a build reads all the code its keys
    hold at its start (code_snapshot), checks the LiDAR grid
    (lidar_grid_check) and says at its end which code files changed
    meanwhile (code_changes); any other build does none of it."""
    return cfg.get("building_shapes") == "roofs" or cfg.get("trees") == "lidar" or bool(photo_steps_on(cfg))


def code_changed_note(changed):
    """The line a build prints at its end when code files changed while it
    ran (code_changes)."""
    return (f"note: {', '.join(changed)} changed on disk while this build ran. The build ran the code as it was "
            "when it started, and its cached results carry that code's keys; the next build reads the files as "
            "they are then")


def area_buildings(cfg, frame):
    """What both scene layouts (one scene, render tiles) do before any
    ground texture exists: the buildings as loaded or as pixelmedia.roofs
    shapes them, the trees when they do not wait for the final buildings,
    and the whole-area photo when a photo step is on or roof tiers need its
    colors. Returns a dict: "roofs" (roof_buildings' result or None),
    "buildings" (loaded footprints, or the roofs' scene parts with fixed
    colors), "info", "qa", "trees" and "trees_qa" (None, {} when the trees
    are placed later), "photo" ((rgb, grid) or None), "texture" (the photo
    to cut ground textures from: None means the tiles as fetched),
    "water_bodies" (the open water the photo steps confirmed, as the
    GeoJSON of the water-bodies file, or None when they looked for none)
    and "seconds"."""
    import time

    t0 = time.monotonic()
    seconds = {}
    out = {"roofs": None, "trees": None, "trees_qa": {}, "photo": None, "texture": None, "qa": {},
           "water_bodies": None, "seconds": seconds}
    # what a build of this area that was killed left beside the caches, the texture or the scene
    sweep_temporaries(PROCESSED, cfg["name"])
    steps = photo_steps_on(cfg)
    if cached_steps_on(cfg):
        out["qa"].update(lidar_grid_check(cfg))
    if cfg.get("building_shapes") == "roofs":
        state = roof_buildings(cfg, frame)
        seconds["buildings"] = round(time.monotonic() - t0, 1)
        t0 = time.monotonic()
        # Before the photo is in memory: the tree search peaks at 2 to 3 GB
        out["trees"], out["trees_qa"] = scene_trees(cfg, frame, [], state["plans"], state["key"])
        seconds["trees"] = round(time.monotonic() - t0, 1)
        t0 = time.monotonic()
        if steps:
            made = {}
            # the buildings' eaves and tops with the plans: the true-ortho step gives every plan cell a height
            rgb, grid, photo_qa = area_photo(cfg, state["plans"], state["new"], state["key"],
                                             handed=building_heights(state["built"]["buildings"]), made=made)
            out["qa"].update(photo_qa)
            out["texture"] = (rgb, grid)
            out["water_bodies"] = made.get("water_bodies")
            del made  # the rasters of the chain (400 MB for Media) are not needed after it
        else:  # the photo as fetched: the roof tiers take their colors from it
            from pixelmedia.photogrid import MosaicGrid

            grid = MosaicGrid.for_area(cfg)
            rgb = photo_as_fetched(cfg, grid)
        out["photo"] = (rgb, grid)
        seconds["photo"] = round(time.monotonic() - t0, 1)
        t0 = time.monotonic()
        parts, parts_qa = roof_parts(cfg, state, rgb, grid)
        seconds["colors"] = round(time.monotonic() - t0, 1)
        out.update(roofs=state, buildings=parts, info=state["info"])
        out["qa"].update({**state["qa"], **parts_qa})
        return out
    buildings, info = load_buildings(cfg, frame)
    seconds["buildings"] = round(time.monotonic() - t0, 1)
    out.update(buildings=buildings, info=info)
    if steps:
        t0 = time.monotonic()
        made = {}
        rgb, grid, photo_qa = area_photo(cfg, footprint_plans(buildings), None,
                                         json.dumps(_file_key(footprints_file(cfg))), made=made)
        out["qa"].update(photo_qa)
        out["photo"] = out["texture"] = (rgb, grid)
        out["water_bodies"] = made.get("water_bodies")
        del made
        seconds["photo"] = round(time.monotonic() - t0, 1)
    return out


def water_bodies_file(cfg):
    """Where a build with "water_paint" writes the open water its photo
    steps confirmed, for the water repaint: <area>_water_bodies.geojson (the
    name pixelmedia.waterpaint.water_bodies_path reads) in this build's own
    output folder. None without the key: such a build writes no such file
    and leaves one that is there alone."""
    if not cfg.get("water_paint"):
        return None
    from pixelmedia import waterpaint

    return PROCESSED / waterpaint.water_bodies_path(cfg).name


def water_bodies_text(bodies):
    """The water-bodies file's text: the FeatureCollection of lon/lat
    polygons the photo steps made (open_water: groundpaint.water_bodies), or
    one without features when no water was confirmed. Written on every
    build, also one that computes nothing: the bodies travel with the
    cached photos."""
    return json.dumps(bodies or {"type": "FeatureCollection", "features": []}, separators=(",", ":"),
                      default=_jsonable) + "\n"


def water_bodies_qa(path, bodies):
    """The QA entry for the water-bodies file a build wrote ({} when it
    wrote none): its name and how many bodies it holds."""
    if path is None:
        return {}
    return {"water_bodies_file": {"name": path.name, "bodies": len((bodies or {}).get("features") or [])}}


def build_cost(cfg, area, seconds=None):
    """What the build took, for the QA file: {"build_seconds": per stage,
    "build_peak_memory_mb"}. Only for a build that runs one of the slow
    steps (roofs, LiDAR trees, a photo step); the QA file of any other
    config holds exactly what it always held, the same on every run."""
    if area["roofs"] is None and area["photo"] is None and cfg.get("trees") != "lidar":
        return {}
    return {**({"build_seconds": seconds} if seconds is not None else {}), "build_peak_memory_mb": peak_memory_mb()}


def main_single(cfg, frame, cam, frames):
    """One scene for the whole area (areas whose mosaic fits the GPU).

    Nothing is replaced until everything is known to be drawable and
    writable: the texture is written beside its name by the step that makes
    it (scene_ground), the buildings and trees are checked (roofs path),
    the scene and the QA file are written beside their names, and only then
    are the three renamed, one right after the other (written_together):
    scene, texture, QA file; with "water_paint" the water-bodies file
    (water_bodies_file) is written and renamed with them, before the QA
    file. A build that stops, or is killed before that, leaves the files of
    the build before it. Killed between the renames it leaves a new scene
    over an old texture: the scene names its texture's sha256
    (texture_named), and the render script refuses the pair; the next build
    puts it right."""
    import time

    name = cfg["name"]
    started = time.monotonic()
    if cached_steps_on(cfg):
        code_snapshot()  # the code every key of this build holds, read now and once
    area = area_buildings(cfg, frame)
    buildings, info, seconds = area["buildings"], area["info"], area["seconds"]
    t0 = time.monotonic()
    ground_path, scene_path = PROCESSED / f"{name}_ground.jpg", PROCESSED / f"{name}_scene.json"
    qa_path = PROCESSED / f"{name}_qa.json"
    # The texture file of an earlier build is kept when it was written for
    # this very photo: filtering 127 million pixels again takes 40 s
    texture_key = ground_key(cfg, area["qa"].get("photo_key"), area["texture"])
    reuse = ground_is_current(cfg, texture_key, ground_path)
    if reuse:
        print(f"  ground: data/processed/{ground_path.name} is the texture of this photo (kept)", flush=True)
    # Scene, texture and QA file are written beside their names and renamed
    # one right after the other when all is done: the scene first (it names
    # its texture, so a scene without its texture is refused by the render
    # script), the QA file last (it stands for a build that finished)
    water_path = water_bodies_file(cfg)
    with written_together(scene_path, *([] if reuse else [ground_path]), *([water_path] if water_path else []),
                          qa_path) as temporary:
        # the ground step makes the texture and writes its file; nothing below can change that file
        ground, lawn_qa = scene_ground(cfg, frame, area["texture"], buildings, temporary.get(ground_path))
        seconds["ground"] = round(time.monotonic() - t0, 1)
        t0 = time.monotonic()
        facade_qa, lidar_qa = {}, {}
        if area["roofs"] is None:
            facade_qa = attach_facades(cfg, frame, buildings)
            if cfg.get("building_shapes") == "lidar":
                buildings, lidar_qa = lidar_shaped(cfg, frame, buildings)
        lidar_qa.update(add_bridge_towers(cfg, frame, buildings))
        # Cables, hangers, truss and bracing of the modeled bridges
        tubes = []
        lidar_qa.update(add_bridge_structures(cfg, frame, buildings, tubes))
        buildings = colored(buildings, ground, cfg)
        trees, trees_qa = area["trees"], area["trees_qa"]
        if trees is None:
            trees, trees_qa = scene_trees(cfg, frame, buildings)
        if area["roofs"] is not None:
            # A prism the renderer cannot draw stops the build here, with its id,
            # instead of five minutes into the browser's wait, and before any file
            # of the build before this one is replaced
            from pixelmedia import preview

            preview.check_items(buildings, trees, valid=bool(cfg.get("check_valid_polygons")))
        scene = scene_dict(cfg, frame, cam, frames, ground, f"data/processed/{ground_path.name}", buildings,
                           trees, tubes, texture_named(cfg, temporary.get(ground_path, ground_path)))
        scene_text = json.dumps(scene, separators=(",", ":"), default=_jsonable)
        seconds["scene"] = round(time.monotonic() - t0, 1)
        t0 = time.monotonic()
        temporary[scene_path].write_text(scene_text)
        del scene, scene_text
        if water_path is not None:  # the open water the photo steps confirmed, for the repaint: on every build
            temporary[water_path].write_text(water_bodies_text(area["water_bodies"]))
        seconds["ground"] = round(seconds["ground"] + time.monotonic() - t0, 1)
        seconds["total"] = round(time.monotonic() - started, 1)
        tallest = sorted(({"id": b["id"], "h": b["h"]} for b in buildings), key=lambda b: -b["h"])[:10]
        count, parts_qa = scene_counts(area, (b["id"] for b in buildings))
        changed = code_changes() if cached_steps_on(cfg) else []
        qa = qa_record(info, count, tallest, len(trees), {
            **parts_qa,
            **({"ground_key": texture_key} if texture_key is not None else {}),
            "ground_texture_px": list(ground["ground"].size),
            "ground_texture_source_px": list(ground["source_px"]),
            "uv_fit_max_residual_m": ground["residual_m"],
            "ground_median_filter_px": ground["median_px"],
            "frames": len(frames),
            **lidar_qa,
            **facade_qa,
            **lawn_qa,
            **area["qa"],
            **trees_qa,
            **water_bodies_qa(water_path, area["water_bodies"]),
            **build_cost(cfg, area, seconds),
            **({"code_changed_during_build": changed} if changed else {}),
        })
        # the QA file's text before any file is replaced: what JSON cannot write stops the build here
        temporary[qa_path].write_text(qa_text(qa))
    if not reuse and texture_key is not None:
        cache_write(cfg, "ground", texture_key, texture=np.array(json.dumps(_file_key(ground_path))))
    say_qa(cfg, qa, info)
    if changed:
        print(code_changed_note(changed), flush=True)


# Buildings up to this far outside a render tile's ground can still appear
# in its frames (a 360 m tower leans ~360 m up-screen at 45 degrees), so each
# tile's scene and ground mosaic include them.
TILE_REACH_M = 360.0


def main_tiled(cfg, frame, cam, frames):
    """One scene per render tile of N x N frames, each with its own ground
    mosaic small enough for the GPU and its own UV fit. Writes
    data/processed/<area>/tiles/t_CC_RR.json + _ground.jpg and an index at
    data/processed/<area>_tiles.json."""
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    name = cfg["name"]
    n_tile = cfg["render_tile_frames"]
    z = cfg["imagery_zoom"]
    out_dir = PROCESSED / name / "tiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_temporaries(out_dir)
    if cached_steps_on(cfg):
        code_snapshot()  # the code every key of this build holds, read now and once

    # Buildings, and the whole-area photo when a photo step is on: every
    # tile's ground texture is then cut from that one picture, so the tiles
    # share its tone and its lawns (a tile measured on its own would not)
    area = area_buildings(cfg, frame)
    buildings, info = area["buildings"], area["info"]
    if area["texture"] is None:
        # Every tile's texture is cut from the tiles as fetched, each by its
        # own range: the area's tiles are counted once, here (photo_tiles)
        photo_tiles(cfg)
    facade_qa, lidar_qa = {}, {}
    if area["roofs"] is None:
        facade_qa = attach_facades(cfg, frame, buildings)
        # Shape every footprint once, before tiling: render tiles overlap (each
        # reaches 360 m past its frames), so per-tile shaping would repeat work
        # and could split one building differently in two tiles
        if cfg.get("building_shapes") == "lidar":
            buildings, lidar_qa = lidar_shaped(cfg, frame, buildings)
    lidar_qa.update(add_bridge_towers(cfg, frame, buildings))
    # Cables, hangers, truss and bracing of the modeled bridges; each tile
    # gets the ones within its reach (tubes_in_reach). Their deck and pier
    # prisms go into the footprint index below with every other building
    tubes = []
    lidar_qa.update(add_bridge_structures(cfg, frame, buildings, tubes))
    trees, trees_qa = area["trees"], area["trees_qa"]
    if trees is None:
        trees, trees_qa = scene_trees(cfg, frame, buildings)
    # Spatial indexes over footprints (by exterior bbox) and trees
    b_boxes = [box(*Polygon(b["polys"][0][0]).bounds) for b in buildings]
    b_tree = STRtree(b_boxes)
    t_pts = np.array([[t[0], t[1]] for t in trees]) if trees else np.zeros((0, 2))

    groups = {}
    for f in frames:
        groups.setdefault((f.col // n_tile, f.row // n_tile), []).append(f)

    color_cache, index, residuals, tex_sizes, in_scene = {}, [], [], [], set()
    lawn_qa = {}
    for (tc, tr), tile_frames in sorted(groups.items()):
        quads = []
        for f in tile_frames:
            e, n = cam.screen_to_ground([f.x0, f.x0 + f.size, f.x0 + f.size, f.x0],
                                        [f.y0, f.y0, f.y0 + f.size, f.y0 + f.size], 0.0)
            quads.append(Polygon(zip(e, n)))
        reach = unary_union(quads).buffer(TILE_REACH_M)
        # z19 tile range covering the reach region
        lon, lat = frame.to_wgs84(*outline_coords(reach).T)
        px, py = merc_px(lon, lat, z)
        tile_range = (int(px.min() // TILE), int(px.max() // TILE), int(py.min() // TILE), int(py.max() // TILE))
        stem = f"t_{tc:02d}_{tr:02d}"
        with written_beside(out_dir / f"{stem}_ground.jpg") as tmp:
            ground, tile_qa = scene_ground(cfg, frame, area["texture"], buildings, tmp, tile_range)
        for k, v in tile_qa.items():
            lawn_qa[k] = lawn_qa.get(k, 0) + v  # summed over tiles (tiles overlap)
        tex_sizes.append(max(ground["ground"].size))
        residuals.append(ground["residual_m"])

        idx = b_tree.query(reach)
        tile_b = colored([buildings[i] for i in sorted(idx)], ground, cfg, color_cache)
        in_scene.update(b["id"] for b in tile_b)
        xmin, ymin, xmax, ymax = reach.bounds
        sel = (t_pts[:, 0] >= xmin) & (t_pts[:, 0] <= xmax) & (t_pts[:, 1] >= ymin) & (t_pts[:, 1] <= ymax)
        tile_t = [trees[i] for i in np.nonzero(sel)[0]]

        scene = scene_dict(cfg, frame, cam, tile_frames, ground,
                           f"data/processed/{name}/tiles/{stem}_ground.jpg", tile_b, tile_t,
                           tubes_in_reach(tubes, reach), texture_named(cfg, out_dir / f"{stem}_ground.jpg"))
        with written_beside(out_dir / f"{stem}.json") as tmp:
            tmp.write_text(json.dumps(scene, separators=(",", ":"), default=_jsonable))
        index.append({"tile": stem, "scene": f"data/processed/{name}/tiles/{stem}.json",
                      "frames": [f.name for f in tile_frames], "buildings": len(tile_b), "trees": len(tile_t),
                      "texture_px": list(ground["ground"].size)})
        print(f"{stem}: {len(tile_frames)} frames, {len(tile_b)} buildings, {len(tile_t)} trees, "
              f"texture {ground['ground'].size}")

    tallest = sorted(({"id": b["id"], "h": b["h"]} for b in buildings), key=lambda b: -b["h"])[:10]
    count, parts_qa = scene_counts(area, in_scene)
    changed = code_changes() if cached_steps_on(cfg) else []
    water_path = water_bodies_file(cfg)
    qa = qa_record(info, count, tallest, len(trees), {
        **parts_qa,
        "render_tiles": len(index),
        "max_ground_texture_px": max(tex_sizes),
        "uv_fit_max_residual_m": max(residuals),
        "ground_median_filter_px": (cfg.get("ground_filter") or {}).get("median_px"),
        "frames": len(frames),
        **lidar_qa,
        **facade_qa,
        **lawn_qa,
        **area["qa"],
        **trees_qa,
        **water_bodies_qa(water_path, area["water_bodies"]),
        **build_cost(cfg, area),
        **({"code_changed_during_build": changed} if changed else {}),
    })
    # The tile index and the QA file together (and, with "water_paint", the water-bodies file), the QA file's
    # text made before any of them is replaced
    index_path, qa_path = PROCESSED / f"{name}_tiles.json", PROCESSED / f"{name}_qa.json"
    with written_together(index_path, *([water_path] if water_path else []), qa_path) as temporary:
        temporary[index_path].write_text(json.dumps(index, indent=2) + "\n")
        if water_path is not None:
            temporary[water_path].write_text(water_bodies_text(area["water_bodies"]))
        temporary[qa_path].write_text(qa_text(qa))
    say_qa(cfg, qa, info)
    if changed:
        print(code_changed_note(changed), flush=True)


def refresh_camera(cfg, cam):
    """Rewrite only the camera block of existing scene files (after a camera
    setting change), instead of rebuilding mosaics and buildings."""
    from pixelmedia.scenes import scene_paths

    for rel in scene_paths(cfg):
        path = REPO_ROOT / rel
        scene = json.loads(path.read_text())
        scene["camera"] = camera_params(cfg, cam)
        with written_beside(path) as tmp:
            tmp.write_text(json.dumps(scene, separators=(",", ":")))
        print(f"camera updated: {rel}")


def main():
    import sys

    cfg = load_config()
    frame, cam, frames = area_setup(cfg)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    if "--camera-only" in sys.argv:
        refresh_camera(cfg, cam)
        return
    if cfg.get("render_tile_frames"):
        main_tiled(cfg, frame, cam, frames)
    else:
        main_single(cfg, frame, cam, frames)


if __name__ == "__main__":
    main()
