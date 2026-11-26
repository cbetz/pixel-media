"""Repaint open water in a redraw with one consistent style.

Used on the stitched mosaic (scripts/10_repaint_water.py) and on single
training targets at any zoom (scripts/13_build_trainset.py), so the river
looks the same everywhere and the fine-tuned model learns one water style
instead of the four colors Gemini picked frame by frame.

A pixel is repainted only if all three hold:
  1. USGS NHD says it is water (both banks of the Delaware);
  2. the render shows open water there: its color is within `threshold` of
     the river's median render color. This keeps the bridge deck and its
     shadow, piers and boats, which sit inside the NHD polygon;
  3. no building covers it (building silhouette masks, slightly grown).

Views are described by their top-left corner (gx0, gy0) in MOSAIC pixel
coordinates and `scale` = mosaic pixels per image pixel (1 for lattice
frames, 0.5 for 2x zoomed quarters). The ripple pattern is laid out in
mosaic coordinates so it lines up across frames and zooms.

The colors are a style choice: a muted blue-grey, though the real Delaware
is brownish (the same choice tiny.london made for the Thames).
"""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union

from . import sources

WATER_STYLE = {
    "base": (88, 124, 140),
    "ripple": (122, 158, 170),
    "shore": (66, 98, 114),
    "shore_px": 4,
    # One ripple dash starts on roughly 1 in this many 2x2 art pixels
    "ripple_rarity": 140,
    "ripple_len_art_px": 3,
}


def nhd_geometry(cfg, frame, cam, x_origin: float, y_origin: float):
    """NHD water polygons in mosaic pixel coordinates (screen px minus the
    lattice origin)."""
    return water_geometry(cfg, frame, cam, x_origin, y_origin, "water_nhd")


def water_geometry(cfg, frame, cam, x_origin: float, y_origin: float, suffix: str):
    """Polygons of data/raw/<area>_<suffix>.geojson (NHD "water_nhd", PWD
    "water") in mosaic pixel coordinates; empty if the file is missing. The
    folder is sources.RAW as it is when this is called (see
    water.water_screen_geometry)."""
    path = sources.RAW / f"{cfg['name']}_{suffix}.geojson"
    if not path.exists():
        return Polygon()
    data = json.loads(path.read_text())
    polys = []
    for feat in data["features"]:
        g = shape(feat["geometry"])
        for p in [g] if g.geom_type == "Polygon" else list(g.geoms):
            rings = []
            for ring in [p.exterior, *p.interiors]:
                lon, lat = np.asarray(ring.coords).T[:2]
                e, n = frame.to_local(lon, lat)
                sx, sy = cam.world_to_screen(e, n, 0.0)
                rings.append(list(zip(sx - x_origin, sy - y_origin)))
            polys.append(Polygon(rings[0], rings[1:]).buffer(0))
    return unary_union(polys)


def water_bodies_path(cfg):
    """data/processed/<area>_water_bodies.geojson: the open water the scene
    build found and confirmed (a pond, a pool, clarifier tanks, an open reach
    of a creek), written by scripts/05_build_scene.py as a FeatureCollection
    of lon/lat polygons with the properties source ("lidar_void" or
    "landcover"), area_m2 and nir_median. No fetched file has this water.
    The folder is the one beside sources.RAW as it is when this is called."""
    return sources.RAW.parent / "processed" / f"{cfg['name']}_water_bodies.geojson"


def water_bodies_geometry(cfg, frame, cam, x_origin: float, y_origin: float):
    """The scene build's water bodies (water_bodies_path) in mosaic pixel
    coordinates, placed as water_geometry places a fetched water file; empty
    if the build wrote none. Features without a polygon are passed over."""
    path = water_bodies_path(cfg)
    if not path.exists():
        return Polygon()
    polys = []
    for feat in json.loads(path.read_text())["features"]:
        if not feat.get("geometry"):
            continue
        g = shape(feat["geometry"])
        for p in [g] if g.geom_type == "Polygon" else list(getattr(g, "geoms", [])):
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            rings = []
            for ring in [p.exterior, *p.interiors]:
                lon, lat = np.asarray(ring.coords).T[:2]
                e, n = frame.to_local(lon, lat)
                sx, sy = cam.world_to_screen(e, n, 0.0)
                rings.append(list(zip(sx - x_origin, sy - y_origin)))
            polys.append(Polygon(rings[0], rings[1:]).buffer(0))
    return unary_union(polys) if polys else Polygon()


def golf_hazard_geometry(cfg, frame, cam, x_origin: float, y_origin: float):
    """OSM golf water hazards (data/raw/<area>_golf.json, golf.water_hazards)
    in mosaic pixel coordinates; empty without the file or "golf_correct"."""
    from .golf import parse, water_hazards

    path = sources.RAW / f"{cfg['name']}_golf.json"
    if not cfg.get("golf_correct") or not path.exists():
        return Polygon()
    polys = []
    for g in water_hazards(parse(json.loads(path.read_text())["elements"])):
        for p in [g] if g.geom_type == "Polygon" else list(g.geoms):
            rings = []
            for ring in [p.exterior, *p.interiors]:
                lon, lat = np.asarray(ring.coords).T[:2]
                e, n = frame.to_local(lon, lat)
                sx, sy = cam.world_to_screen(e, n, 0.0)
                rings.append(list(zip(sx - x_origin, sy - y_origin)))
            polys.append(Polygon(rings[0], rings[1:]).buffer(0))
    return unary_union(polys) if polys else Polygon()


def rasterize_view(geom, gx0: float, gy0: float, scale: float, width: int, height: int) -> np.ndarray:
    """Boolean mask of `geom` (mosaic coords) for a width x height view."""
    view = box(gx0, gy0, gx0 + width * scale, gy0 + height * scale)
    clipped = geom.intersection(view)
    # mosaic -> image pixels: (x - gx0) / scale
    local = affine_transform(clipped, [1 / scale, 0, 0, 1 / scale, -gx0 / scale, -gy0 / scale])
    img = Image.new("L", (width, height))
    d = ImageDraw.Draw(img)
    for p in [local] if local.geom_type == "Polygon" else list(getattr(local, "geoms", [])):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        d.polygon(list(p.exterior.coords), fill=255)
        for hole in p.interiors:
            d.polygon(list(hole.coords), fill=0)
    return np.asarray(img) > 127


def color_model(render: np.ndarray, nhd: np.ndarray, buildings: np.ndarray):
    """Median open-water color of the render and the distance threshold,
    sampled well inside the NHD polygon (31 px erosion) and off buildings."""
    core = np.asarray(Image.fromarray(nhd.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(31))) > 127
    sample = render[core & ~buildings].astype(int)
    median = np.median(sample, axis=0)
    typical = np.median(np.abs(sample - median).max(axis=1))
    return median, max(30.0, 4.0 * float(typical))


def grow(mask: np.ndarray, px: int = 5) -> np.ndarray:
    """Grow building silhouettes slightly so a repaint never nibbles their edges."""
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(px))) > 127


def water_mask(render: np.ndarray, nhd: np.ndarray, buildings: np.ndarray, median, threshold: float) -> np.ndarray:
    dist = np.abs(render.astype(int) - np.asarray(median)).max(axis=2)
    wet = Image.fromarray(((dist < threshold) * 255).astype(np.uint8))
    # Median filter removes speckle in the color test without eating the
    # bridge or piers, which are far larger than the filter
    wet = np.asarray(wet.filter(ImageFilter.MedianFilter(9))) > 127
    return nhd & wet & ~buildings


def ripple_mask(width: int, height: int, gx0: float = 0, gy0: float = 0, scale: float = 1.0, style=WATER_STYLE):
    """Sparse horizontal dashes on a 2-mosaic-pixel art grid, placed by a
    fixed hash of mosaic position so the pattern is identical in every view."""
    ys, xs = np.mgrid[0:height, 0:width]
    ax = np.floor((gx0 + xs * scale) / 2).astype(np.int64)
    ay = np.floor((gy0 + ys * scale) / 2).astype(np.int64)
    dash = np.zeros((height, width), bool)
    for k in range(style["ripple_len_art_px"]):
        h = ((ax - k) * 73856093) ^ (ay * 19349663)
        dash |= (h % style["ripple_rarity"]) == 0
    return dash


def apply(redraw: np.ndarray, water: np.ndarray, gx0=0, gy0=0, scale=1.0, style=WATER_STYLE) -> np.ndarray:
    h, w = water.shape
    shore = water & ~(
        np.asarray(Image.fromarray(water.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(2 * style["shore_px"] + 1)))
        > 127
    )
    ripples = ripple_mask(w, h, gx0, gy0, scale, style) & water & ~shore
    out = redraw.copy()
    out[water] = style["base"]
    out[ripples] = style["ripple"]
    out[shore] = style["shore"]
    return out


# ---------------------------------------------------------- water bodies
# Mapped water the river model misses: City (PWD) water polygons outside NHD,
# such as the Manayunk Canal (olive-green water, drawn as grass; Nov. 4).
# Each gets its own color model from its eroded interior, used only when it
# reads as one surface (BODY_MIN_MATCH of its pixels within its threshold),
# so a dry basin or a polygon over lawn and paving is skipped. Pixels off
# that color (boats, bridges, overhanging trees) stay as drawn.
BODY_ERODE_PX = 5
BODY_MIN_SAMPLES = 200
BODY_MIN_MATCH = 0.6
BODY_MAX_THRESHOLD = 40.0


def body_models(polys, nhd_geom, views, painted=None) -> list:
    """[(polygon, median rgb, threshold)] for water polygons (mosaic coords)
    outside nhd_geom. views: iterable of (gx, gy, render RGB array, grown
    building mask) covering the area, e.g. one per frame; samples from each
    body's eroded interior are pooled across views.

    painted: for an area whose build paints its water (painted_test(cfg)),
    the test of those colours. A sample in them counts as matching whatever
    the body's own median is, so a painted body always reads as one surface
    (a pond half light and half dark had no colour that fit six tenths of
    it, and got no model)."""
    from PIL import ImageFilter

    bodies = []
    for poly in polys:
        g = poly.difference(nhd_geom) if not nhd_geom.is_empty else poly
        if not g.is_empty and g.area >= BODY_MIN_SAMPLES:
            bodies.append(g)
    if not bodies:
        return []
    samples = [[] for _ in bodies]
    for gx, gy, render, bld in views:
        h, w = render.shape[:2]
        view = box(gx, gy, gx + w, gy + h)
        for i, g in enumerate(bodies):
            if not g.intersects(view):
                continue
            inside = rasterize_view(g, gx, gy, 1.0, w, h)
            core = np.asarray(Image.fromarray(inside.astype(np.uint8) * 255)
                              .filter(ImageFilter.MinFilter(2 * BODY_ERODE_PX + 1))) > 127
            if bld is not None:
                core &= ~bld
            samples[i].append(render[core][::3].astype(int))
    out = []
    for g, ss in zip(bodies, samples):
        sample = np.concatenate(ss) if ss else np.zeros((0, 3), int)
        if len(sample) < BODY_MIN_SAMPLES // 3:
            continue
        median = np.median(sample, axis=0)
        typical = np.median(np.abs(sample - median).max(axis=1))
        # Capped: a water surface is uniform, so a wide spread means it isn't one
        threshold = min(BODY_MAX_THRESHOLD, max(20.0, 4.0 * float(typical)))
        match = np.abs(sample - median).max(axis=1) < threshold
        if painted is not None:
            match |= painted(sample)
        if match.mean() < BODY_MIN_MATCH:
            continue
        out.append((g, median, threshold))
    return out


def body_water(models, render: np.ndarray, buildings: np.ndarray, gx: float, gy: float, painted=None) -> np.ndarray:
    """Pixels of a view (render at mosaic gx, gy) that belong to a modeled
    water body and match its color, or, with `painted` (painted_test(cfg)),
    are in the colours the build painted its water with: inside a body
    those are water however far from the body's own median (flat water with
    streaks at the ends of the painted range kept the streaks as drawn)."""
    h, w = render.shape[:2]
    water = np.zeros((h, w), bool)
    view = box(gx, gy, gx + w, gy + h)
    in_paint = None
    for g, median, threshold in models:
        if not g.intersects(view):
            continue
        inside = rasterize_view(g, gx, gy, 1.0, w, h)
        match = np.abs(render.astype(int) - np.asarray(median)).max(axis=2) < threshold
        if painted is not None:
            in_paint = painted(render) if in_paint is None else in_paint
            match |= in_paint
        water |= inside & match & ~buildings
    return water


# ---------------------------------------------------------- water the build painted
# With "water_paint" in its config the scene build paints the water it
# confirmed (a pond, a pool, clarifier tanks) into the ground photo, in this
# module's base colour, each pixel a little lighter or darker as the photo
# is there (pixelmedia.groundpaint.paint_water): the colour times 1 -
# texture to 1 + texture, with the default texture of 0.25 66 to 110 in red,
# 93 to 155 in green and 105 to 175 in blue. That is what the area's
# renders show where there is water, and it is known to be water: the
# repaint takes every such pixel inside a water body (body_models,
# body_water) and the invented-water pass takes it for water the map has
# (scripts/10_repaint_water.py), whatever a body's own colour model or the
# scan's colour band would say of it. The band's value floor (0.44) leaves
# out the six hundredths from 0.75 to 0.80 of the base colour.
#
# A colour is painted water when it lies on the line from black through the
# paint's colour, PAINT_TOLERANCE counts off it at most on any channel (the
# ground texture is a JPEG, and the renderer resamples it), at a factor
# within the texture's range, widened by PAINT_FACTOR_SLACK for the same
# reason. Lawn, pavement in sun or shade, a grey or a blue roof and the
# photo's own black water are all far off that line.
PAINT_TOLERANCE = 8.0
PAINT_FACTOR_SLACK = 0.04
# Painted water is taken for mapped water only where it is an area, not a
# pixel or two that happen to have the colour: this wide at least
PAINT_MIN_WIDTH_PX = 5


def painted_water(rgb, color=None, texture: float | None = None) -> np.ndarray:
    """Which pixels are in the colours the scene build paints water with:
    `color` (default WATER_STYLE["base"]) times 1 - texture to 1 + texture
    (default groundpaint.WATER_TEXTURE). rgb: (..., 3); returns a boolean
    array of its shape without the last axis."""
    if texture is None:
        from .groundpaint import WATER_TEXTURE as texture
    c = np.asarray(WATER_STYLE["base"] if color is None else color, np.float32)
    a = np.asarray(rgb, np.float32)
    factor = (a @ c) / np.float32(c @ c)  # the factor that brings the paint's colour nearest to the pixel
    off = np.abs(a - factor[..., None] * c).max(axis=-1)
    return ((off <= PAINT_TOLERANCE) & (factor >= 1.0 - texture - PAINT_FACTOR_SLACK)
            & (factor <= 1.0 + texture + PAINT_FACTOR_SLACK))


def painted_test(cfg: dict):
    """painted_water with the colour and texture an area's build paints its
    water with, or None for an area that paints none: the config key
    "water_paint", true (the defaults) or an object of the build's options,
    of which "color" ([r, g, b]) and "texture" (0 to under 1) are read
    here. Without the key every area is repainted and scanned as before.
    Anything else under the key raises ValueError: a range read wrongly
    would repaint, or protect, the wrong pixels.

    The result is a functools.partial; its .keywords say what it tests."""
    from functools import partial

    setting = cfg.get("water_paint")
    if setting is None or setting is False:
        return None
    if setting is True:
        setting = {}
    if not isinstance(setting, dict):
        raise ValueError(f'"water_paint" must be true or an object of options, not {setting!r}')
    from .groundpaint import WATER_TEXTURE

    color, texture = setting.get("color"), setting.get("texture", WATER_TEXTURE)
    if color is None:
        color = WATER_STYLE["base"]
    numbers = [v for v in color if isinstance(v, (int, float)) and not isinstance(v, bool)] \
        if isinstance(color, (list, tuple)) else []
    if len(numbers) != 3 or len(color) != 3 or not all(0 <= v <= 255 for v in numbers):
        raise ValueError(f'"water_paint".color must be [red, green, blue] from 0 to 255, not {color!r}')
    if isinstance(texture, bool) or not isinstance(texture, (int, float)) or not 0 <= texture < 1:
        raise ValueError(f'"water_paint".texture must be a number from 0 to under 1, not {texture!r}')
    return partial(painted_water, color=tuple(float(v) for v in color), texture=float(texture))


def spread(mask: np.ndarray, px: int) -> np.ndarray:
    """mask grown by px in every direction (a square of 2 px + 1), by
    running sums: the same result as a maximum filter of that size, which
    takes seconds a frame at the 24 px the invented-water pass grows mapped
    water by."""
    mask = np.asarray(mask, bool)
    if px <= 0 or not mask.any():
        return mask
    k = 2 * px + 1
    c = np.cumsum(np.pad(mask.astype(np.int32), ((px + 1, px), (0, 0))), axis=0)
    rows = c[k:] - c[:-k]
    c = np.cumsum(np.pad(rows, ((0, 0), (px + 1, px))), axis=1)
    return (c[:, k:] - c[:, :-k]) > 0


def painted_areas(render: np.ndarray, painted, keep_out: np.ndarray | None = None) -> np.ndarray:
    """Where a view shows painted water as an area: the pixels `painted`
    takes, off `keep_out` (buildings), in pieces at least
    PAINT_MIN_WIDTH_PX wide (smaller ones are opened away)."""
    mask = painted(render)
    if keep_out is not None:
        mask &= ~keep_out
    if not mask.any():
        return mask
    k = PAINT_MIN_WIDTH_PX
    img = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
    return np.asarray(img) > 127


def tree_discs(trees, cam, x_origin: float, y_origin: float) -> list:
    """[(sx, sy, radius px)] in mosaic coords for scene trees [e, n, r]. The
    renderer draws each canopy as a ball of radius r centered 1.5 + 1.1 r m
    up (render/render.js), which projects to a disc of radius r / mpp."""
    if not trees:
        return []
    t = np.asarray(trees, float)
    sx, sy = cam.world_to_screen(t[:, 0], t[:, 1], 1.5 + 1.1 * t[:, 2])
    rad = t[:, 2] / cam.meters_per_pixel
    return [(float(x - x_origin), float(y - y_origin), float(r)) for x, y, r in zip(sx, sy, rad)]


def tree_mask(discs, gx: float, gy: float, width: int, height: int) -> np.ndarray:
    """Boolean mask of the rendered canopies (tree_discs) in a view."""
    img = Image.new("L", (width, height))
    d = ImageDraw.Draw(img)
    for x, y, r in discs:
        x, y = x - gx, y - gy
        if x + r < 0 or y + r < 0 or x - r > width or y - r > height:
            continue
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(img) > 127
