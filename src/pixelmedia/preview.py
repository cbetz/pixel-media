"""Look at a result before it is integrated: render any set of buildings,
trees and ground through the real renderer (render/render.js in headless
Chromium) at the area's real camera, one frame around a place.

    from pixelmedia import preview
    from pixelmedia.projection import load_config

    cfg = load_config("media_borough")
    context = preview.baseline_buildings(cfg)          # plain boxes of LiDAR height
    shots = [preview.render(cfg, "my_trees", place, buildings=context, trees=my_trees)
             for place in preview.PLACES]
    preview.sheet(shots, list(preview.PLACES), "output/media_borough/audit/phaseB/me/trees.png")

render() writes output/<area>/preview/<name>/<place>_<mode>.png and returns
that path. Give every experiment its own `name`: two calls with the same
name, place and mode write the same file. The scene JSON and the ground
image of a call are staged in a folder of their own (inside the repository,
because the renderer serves it) and removed afterwards, so any number of
callers can render at the same time.

What a preview shows is what the scene build would render for the same
buildings, trees and ground image: the same camera (bearing, elevation,
meters per pixel, so north is to the upper left for Media), frames snapped
to whole screen pixels like the real lattice, roofs wearing the ground
image, the fixed sun on walls. It does not apply the scene build's median
filter to the ground (config "ground_filter"): the ground is the image you
pass, or the photo as fetched.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import footprints, lidar
from .photogrid import MosaicGrid
from .projection import REPO_ROOT, IsoCamera, area_dir, local_frame

# The places every Phase B author renders (longitude, latitude), spec B.3
# item 6. The fourth was picked on the land cover and the photo: North
# Lemon Street at West Fourth Street in the borough's north-west, 35 houses
# within 90 m (median footprint 128 m2, none over 310 m2) with half the
# ground under tree canopy, and woods and tennis courts on its west side.
PLACES = {
    "state_street": (-75.38890, 39.91800),
    "courthouse": (-75.39170, 39.91965),
    "east_state_twins": (-75.38210, 39.91670),
    "lemon_street_nw": (-75.39355, 39.92225),
    "glen_providence_edge": (-75.39750, 39.91950),
}

# Wall color of baseline_buildings: a light warm grey that is neither brick
# nor the photo
NEUTRAL_WALL = (176, 170, 160)
# A ground image larger than this cannot be a WebGL texture (MAX_TEXTURE_PX
# in scripts/05_build_scene.py)
MAX_TEXTURE_PX = 16384
# Bare branches over a roof: the highest return is a twig, the lowest
# class-1 return the roof. Over a footprint the medians of the two differ by
# under 1 m for 91 % of Media's 2,905 measurable footprints (a roof cell's
# own relief) and by 2 m or more for 107, where the highest-return median
# draws a house as high as the tree over it (18 of 24 baseline prisms over
# 20 m were trees). From this gap on, the lowest-return median is the roof.
CROWN_GAP_M = 2.0
MODES = ("color", "mask")

_BASELINE: dict = {}


def place_lonlat(place) -> tuple[float, float]:
    """(lon, lat) of a named place of PLACES, or of a (lon, lat) pair."""
    if isinstance(place, str):
        if place not in PLACES:
            raise KeyError(f"unknown place {place!r}; known: {', '.join(PLACES)}")
        return PLACES[place]
    lon, lat = place
    return float(lon), float(lat)


def frame_at(cfg: dict, place, size_px: int = 1024) -> dict:
    """The frame of `size_px` x `size_px` screen pixels centered on a place
    (a PLACES name or (lon, lat)) at ground level, as the scene's frame
    entry: {"name", "col", "row", "left", "right", "top", "bottom"} in
    view-space meters (projection.Frame.frustum), plus "x0", "y0", the
    screen pixel of its top-left corner. The corner is snapped to whole
    screen pixels, so a preview samples the scene on the same pixel lattice
    as the real frames: a point at local (e, n, h) is at
    cam.world_to_screen(e, n, h) - (x0, y0) in the picture."""
    lon, lat = place_lonlat(place)
    cam = IsoCamera.from_config(cfg)
    e, n = local_frame(cfg).to_local(lon, lat)
    sx, sy = cam.world_to_screen(e, n, 0.0)
    x0, y0 = int(round(float(sx) - size_px / 2)), int(round(float(sy) - size_px / 2))
    mpp = cam.meters_per_pixel
    return {"name": "preview", "col": 0, "row": 0, "left": x0 * mpp, "right": (x0 + size_px) * mpp,
            "top": -y0 * mpp, "bottom": -(y0 + size_px) * mpp, "x0": x0, "y0": y0}


def view_bounds(cfg: dict, place, size_px: int = 1024, reach_m: float | None = None):
    """(e0, n0, e1, n1): the local bounding box of everything a preview
    frame around `place` can show: the ground inside the frame, grown by
    `reach_m` (default the config's max_height_m, 60 m for Media) because a
    building or tree standing in front of the frame's near edge reaches up
    into it. render() cuts the ground image and selects buildings and trees
    by this box; use it as the window of your own computation. For a 1,024
    px frame of Media's camera it is about 640 x 610 m."""
    frame = frame_at(cfg, place, size_px)
    cam = IsoCamera.from_config(cfg)
    x0, y0 = frame["x0"], frame["y0"]
    e, n = cam.screen_to_ground([x0, x0 + size_px, x0 + size_px, x0], [y0, y0, y0 + size_px, y0 + size_px], 0.0)
    reach = float(cfg.get("max_height_m", 60.0)) if reach_m is None else float(reach_m)
    return float(e.min()) - reach, float(n.min()) - reach, float(e.max()) + reach, float(n.max()) + reach


def _in_bounds(buildings, trees, bounds):
    e0, n0, e1, n1 = bounds
    kept = []
    for b in buildings:
        pts = np.array([p for poly in b["polys"] for p in poly[0]], dtype=float)
        if len(pts) and pts[:, 0].max() >= e0 and pts[:, 0].min() <= e1 and pts[:, 1].max() >= n0 \
                and pts[:, 1].min() <= n1:
            kept.append(b)
    near = [[float(e), float(n), float(r)] for e, n, r in trees
            if e0 - r <= e <= e1 + r and n0 - r <= n <= n1 + r]
    return kept, near


def _rgb(value) -> bool:
    return (isinstance(value, (list, tuple, np.ndarray)) and len(value) == 3
            and all(isinstance(v, (int, float, np.integer, np.floating)) and 0 <= v <= 255 for v in value))


def check_items(buildings, trees, *, valid: bool = False) -> None:
    """ValueError naming the first building or tree render/render.js could
    not draw. The page would throw on it, and the renderer waits five
    minutes for a scene that failed to load before it says so.

    valid=True also refuses a building whose outline is not a valid polygon
    (a ring that crosses itself, a hole outside its shell). The renderer
    draws such a prism, so by default it passes; whatever overlays scene
    polygons (a union, an intersection, the alignment check's buffer(0))
    stops on it or silently drops one lobe. A corner given twice is valid."""
    if valid:
        from shapely.geometry import Polygon
        from shapely.validation import explain_validity
    for b in buildings:
        who = f"building {b.get('id')!r}"
        h, z0 = b.get("h"), b.get("z0") or 0.0
        if not isinstance(h, (int, float, np.integer, np.floating)) or not math.isfinite(h) or not h > z0:
            raise ValueError(f"{who}: h must be a number above its base (h={h!r}, z0={z0!r})")
        polys = b.get("polys")
        if not polys or not all(poly and all(len(ring) >= 3 and all(len(pt) == 2 for pt in ring) for ring in poly)
                                for poly in polys):
            raise ValueError(f"{who}: polys must be [[exterior, hole, ...], ...] with rings of at least three "
                             "[east, north] points")
        facade = b.get("facade")
        if facade is not None:
            missing = [k for k in ("s", "w", "g", "f", "p", "b") if k not in facade]
            if missing or not _rgb(facade["w"]) or not _rgb(facade["g"]):
                raise ValueError(f"{who}: facade must be what facades.compact returns (missing or bad: "
                                 f"{missing or 'w/g colors'})")
        elif not _rgb(b.get("color")):
            raise ValueError(f"{who}: color must be [r, g, b] in 0..255 (got {b.get('color')!r})")
        if b.get("roof_rgb") is not None and not _rgb(b["roof_rgb"]):
            raise ValueError(f"{who}: roof_rgb must be [r, g, b] in 0..255 (got {b['roof_rgb']!r})")
        if valid:
            for poly in polys:
                shape = Polygon(poly[0], poly[1:])
                if not shape.is_valid:
                    raise ValueError(f"{who}: an outline is not a valid polygon ({explain_validity(shape)})")
    for t in trees:
        if len(t) != 3 or not all(math.isfinite(v) for v in t) or not t[2] > 0:
            raise ValueError(f"tree {list(t)!r}: expected [east, north, radius_m] with a positive radius")


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def build_scene(cfg: dict, place, buildings=(), trees=(), ground_image: str = "", ground_grid: MosaicGrid | None = None,
                size_px: int = 1024) -> dict:
    """The scene dict render() hands to render/render.js: one frame around
    `place`, the buildings and trees within view_bounds, and a ground entry
    for an image on `ground_grid` served at the repository-relative path
    `ground_image`. Public so that a scene can be inspected or checked (for
    example with the silhouettes of scripts/09_check_alignment.py) without
    rendering it. Raises ValueError for a building or tree in view that the
    renderer could not draw (check_items)."""
    cam = IsoCamera.from_config(cfg)
    frame = local_frame(cfg)
    fr = frame_at(cfg, place, size_px)
    kept, near = _in_bounds(buildings, trees, view_bounds(cfg, place, size_px))
    check_items(kept, near)
    scene = {"name": f"preview_{cfg['name']}", "origin_wgs84": [frame.lon0, frame.lat0],
             "camera": cam.three_js_params(cfg.get("camera_distance_m", 3000.0)),
             "meters_per_pixel": cam.meters_per_pixel, "frame_px": int(size_px), "frames": [fr],
             "buildings": kept, "trees": near}
    if ground_grid is not None:
        cu, cv, residual = ground_grid.uv_poly()
        if residual > 0.05:
            raise RuntimeError(f"ground texture UV fit is off by {residual:.3f} m (limit 0.05 m)")
        scene["ground"] = {"image": ground_image, "extent_m": list(ground_grid.bounds_local()),
                           "uv_poly": {"u": cu, "v": cv}}
    if cfg.get("tree_tint") == "position":
        # as scripts/05_build_scene.py writes it: render.js then tints each tree ball by its place, so a ball
        # has the tint it has in the area's frames (by the order of this view's own list it would not)
        scene["tree_tint"] = "position"
    return scene


def _ground_crop(cfg, ground, bounds):
    """(rgb, grid): the part of the ground image the view needs."""
    if ground is None:
        win = MosaicGrid.for_area(cfg).window_of_bounds(bounds)
        return win.read(), win
    rgb, grid = ground
    rgb = np.asarray(rgb)
    if rgb.shape != (grid.height, grid.width, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"ground must be a ({grid.height}, {grid.width}, 3) uint8 RGB array on its MosaicGrid, "
                         f"got {rgb.dtype} {rgb.shape}")
    try:
        win = grid.window_of_bounds(bounds)
    except ValueError:
        raise ValueError("the ground image does not reach the place being rendered") from None
    return np.ascontiguousarray(rgb[win.slices_in(grid)]), win


def render(cfg: dict, name: str, place=None, *, center=None, buildings=(), trees=(), ground=None,
           size_px: int = 1024, mode: str = "color", out_dir=None, label: str | None = None) -> Path:
    """Render one frame through the real renderer and return the PNG's path.

    cfg        the area config (projection.load_config)
    name       names the experiment: the default folder is
               output/<area>/preview/<name>/ (git-ignored)
    place      a key of PLACES; or pass center=(lon, lat) instead
    buildings  scene-format dicts: {"id", "h", "color": [r, g, b], "polys":
               [[exterior, hole, ...], ...]} with rings as unclosed [east,
               north] lists in local meters, and optionally "z0" (raised
               base), "roof_rgb" (flat roof color instead of the photo) and
               "facade" (facades.compact). Pass the whole area's list: only
               those within view_bounds go into the scene
    trees      [[east, north, radius_m], ...]
    ground     None for the photo as fetched, or (rgb, grid): a uint8 RGB
               array with the MosaicGrid it is on (the whole area or any
               window that reaches the place). Ground it does not cover
               shows the renderer's background
    size_px    the frame is size_px x size_px screen pixels at the config's
               meters per pixel (1,024 px = 300 m across)
    mode       "color", or "mask" (buildings white on black, as the
               alignment check uses)
    out_dir    where the PNG goes instead of the default folder
    label      the file's stem instead of the place name (center=...
               without a label gives "<lon>_<lat>")

    Writes <out_dir>/<label>_<mode>.png. The frame is centered on the place
    at ground level; see frame_at for where a local point lands in it."""
    from PIL import Image

    from .browser_render import Renderer

    if (place is None) == (center is None):
        raise ValueError("pass a place name or center=(lon, lat), one of the two")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    where = place if place is not None else center
    lon, lat = place_lonlat(where)
    if label is None:
        label = where if isinstance(where, str) else f"{lon:.5f}_{lat:.5f}"
    if not label or Path(label).name != label:
        raise ValueError(f"label must be a plain file name stem, not {label!r}")
    bounds = view_bounds(cfg, where, size_px)
    check_items(*_in_bounds(buildings, trees, bounds))  # before any file is written or the browser starts
    out_dir = Path(out_dir) if out_dir is not None else area_dir(cfg, "preview", name)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{label}_{mode}.png"

    rgb, grid = _ground_crop(cfg, ground, bounds)
    if max(grid.width, grid.height) > MAX_TEXTURE_PX:
        raise ValueError(f"the ground image for a {size_px} px frame is {grid.width} x {grid.height} px, over the "
                         f"{MAX_TEXTURE_PX} px texture limit: use a smaller size_px")
    stage_root = area_dir(cfg, "preview", "_stage")
    stage_root.mkdir(parents=True, exist_ok=True)
    # the folder's name goes into a URL: letters, digits, "_", "." and "-" only
    stage = Path(tempfile.mkdtemp(prefix=re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{name}-{label}-{mode}-"), dir=stage_root))
    try:
        Image.fromarray(rgb).save(stage / "ground.png", compress_level=1)
        del rgb
        scene = build_scene(cfg, where, buildings, trees, (stage / "ground.png").relative_to(REPO_ROOT).as_posix(),
                            grid, size_px)
        (stage / "scene.json").write_text(json.dumps(scene, separators=(",", ":"), default=_jsonable))
        with Renderer((stage / "scene.json").relative_to(REPO_ROOT).as_posix(), int(size_px)) as r:
            image = r.frame(0, mode)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.part")
        image.save(tmp, format="PNG")
        os.replace(tmp, out)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return out


# ---------------------------------------------------------------- baseline buildings


def _rings(geom) -> list:
    """A shapely (multi)polygon as scene polys: [[exterior, hole, ...], ...],
    unclosed rings rounded to a centimeter (rings_local in 05_build_scene.py)."""
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    out = []
    for p in polys:
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        out.append([np.round(np.asarray(ring.coords)[:-1, :2], 2).tolist() for ring in (p.exterior, *p.interiors)])
    return out


def roof_height(footprint, dsm: np.ndarray, ground: np.ndarray, origin, res: float,
                low: np.ndarray | None = None) -> float | None:
    """One height for a footprint (shapely, local meters), in meters above
    lidar.footprint_base (the low side of the site): the median of the
    highest LiDAR return (`dsm`) over the cells whose center lies inside
    it, shrunk by lidar.INSET_M so wall-edge returns stay out.

    With `low` (the lowest class-1 return, lidar.load_layers), a roof under
    bare branches is measured too: where the same median on `low` is
    CROWN_GAP_M or more below, it is returned instead (see CROWN_GAP_M). It
    can be under 1 m: branches over a footprint nothing stands on.

    None when the footprint has no base (no ground return in the 3 to 10 m
    ring around it: a unit walled in by others) or no surface cell (it lies
    off the grid). A flat number for the whole footprint: the median of a
    pitched roof is about halfway between eaves and ridge."""
    from rasterio.features import rasterize

    base = lidar.footprint_base(footprint, ground, origin, res)
    if base is None:
        return None
    inner = footprint.buffer(-lidar.INSET_M)
    if inner.is_empty:
        inner = footprint
    minx, miny, maxx, maxy = inner.bounds
    c0, c1 = max(int((minx - origin[0]) / res), 0), min(int((maxx - origin[0]) / res) + 1, dsm.shape[1])
    r0, r1 = max(int((origin[1] - maxy) / res), 0), min(int((origin[1] - miny) / res) + 1, dsm.shape[0])
    if c1 <= c0 or r1 <= r0:
        return None
    inside = rasterize([(inner, 1)], out_shape=(r1 - r0, c1 - c0), fill=0, dtype="uint8",
                       transform=lidar._transform((origin[0] + c0 * res, origin[1] - r0 * res), res)).astype(bool)

    def median(grid):
        values = grid[r0:r1, c0:c1][inside]
        values = values[np.isfinite(values)]
        return float(np.median(values)) - base if values.size else None

    top = median(dsm)
    under = median(low) if low is not None and top is not None else None
    return under if under is not None and top - under >= CROWN_GAP_M else top


def prisms(footprint_list, dsm: np.ndarray, ground: np.ndarray, origin, res: float, default_height_m: float,
           color=NEUTRAL_WALL, low: np.ndarray | None = None) -> list[dict]:
    """One plain prism per footprint: [{"id", "h", "color", "polys"}] in
    scene format, in the order given. footprint_list is [(id, shapely
    (multi)polygon in local meters)]. h is roof_height (with `low`, if
    given), rounded to a centimeter; a footprint without one, or with less
    than lidar.MIN_PART_HEIGHT_M (1 m: the LiDAR shows no building there),
    gets `default_height_m`, as the scene build does for a footprint it
    cannot shape."""
    out = []
    for fid, geom in footprint_list:
        polys = _rings(geom)
        if not polys:
            continue
        h = roof_height(geom, dsm, ground, origin, res, low)
        if h is None or h < lidar.MIN_PART_HEIGHT_M:
            h = float(default_height_m)
        out.append({"id": fid, "h": round(h, 2), "color": list(color), "polys": polys})
    return out


def load_footprints(cfg: dict) -> list:
    """[(objectid, shapely (multi)polygon in local meters)] for the area's
    footprint file (footprints.buildings_path(cfg)), in file order."""
    import shapely
    from shapely.geometry import shape
    from shapely.validation import make_valid

    frame = local_frame(cfg)
    out = []
    for feature in json.loads(footprints.buildings_path(cfg).read_text())["features"]:
        geom = shape(feature["geometry"])
        if not geom.is_valid:
            geom = make_valid(geom)
        geom = shapely.transform(geom, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))
        out.append((feature["properties"].get("objectid"), geom))
    return out


def baseline_buildings(cfg: dict, window=None) -> list[dict]:
    """Plain prisms for the area's footprints, as context for a preview
    before the roofs module exists: [{"id": objectid, "h", "color":
    NEUTRAL_WALL, "polys"}] in scene format, one per footprint of
    footprints.buildings_path(cfg), each as high as the median LiDAR roof
    height over it above lidar.footprint_base (roof_height: the highest
    return, or the lowest class-1 return where bare branches hang over the
    roof). Footprints with no height (none measurable, or under 1 m:
    nothing stands there in the LiDAR) get the config's
    default_building_height_m, so demolished buildings still show as
    boxes: dropping them is the roofs module's job. {b["id"]: b["h"]} is a
    usable LiDAR height per objectid until the roofs module's exists.

    window = (e0, n0, e1, n1) in local meters keeps the footprints whose
    bounding box touches it (view_bounds gives a preview's); None returns
    all of them, which is what render() wants: it selects by view itself.
    The heights of the whole area are computed once per process (2 s for
    Media's 2,910 footprints, loading three LiDAR grids for the time).
    Each call returns new dicts (add a "facade" or change "h" freely); the
    "polys" lists are shared, so do not edit rings in place."""
    path = footprints.buildings_path(cfg)
    cache = lidar.grid_cache_path(cfg)
    key = (cfg["name"], str(path), path.stat().st_mtime_ns, cache.stat().st_mtime_ns if cache.exists() else None,
           cfg.get("default_building_height_m"))
    if key not in _BASELINE:
        layers = lidar.load_layers(cfg, ("dsm", "ground", "low"))
        fps = load_footprints(cfg)
        built = prisms(fps, layers["dsm"], layers["ground"], layers["origin"], layers["res"],
                       cfg["default_building_height_m"], low=layers["low"])
        del layers
        bounds = {fid: geom.bounds for fid, geom in fps}
        _BASELINE.clear()
        _BASELINE[key] = [(bounds[b["id"]], b) for b in built]
    if window is None:
        return [dict(b) for _, b in _BASELINE[key]]
    e0, n0, e1, n1 = window
    return [dict(b) for (minx, miny, maxx, maxy), b in _BASELINE[key]
            if maxx >= e0 and minx <= e1 and maxy >= n0 and miny <= n1]


# ---------------------------------------------------------------- contact sheet


def sheet(images, labels, out, cols: int | None = None, *, cell_px: int | None = None) -> Path:
    """A labelled contact sheet: the images in reading order, `cols` to a
    row (default: all in one row up to five, then five to a row), each
    under its label. images are paths, PIL images or uint8 arrays; labels
    are strings, one per image. Images are scaled (never enlarged) to fit
    `cell_px` (default: the largest image's longer side), so pass cell_px
    to keep a sheet of many frames small. For before/after comparisons put
    one variant per row and one place per column. Returns the path
    written (PNG)."""
    from PIL import Image, ImageDraw, ImageFont

    images, labels = list(images), [str(v) for v in labels]
    if not images or len(images) != len(labels):
        raise ValueError(f"{len(images)} images but {len(labels)} labels")
    opened = []
    for im in images:
        if isinstance(im, (str, Path)):
            with Image.open(im) as f:
                im = f.convert("RGB")
        elif isinstance(im, np.ndarray):
            im = Image.fromarray(im).convert("RGB")
        else:
            im = im.convert("RGB")
        opened.append(im)
    cell = int(cell_px or max(max(im.size) for im in opened))
    cols = int(cols or min(len(opened), 5))
    rows = math.ceil(len(opened) / cols)
    pad = max(4, cell // 128)
    font_px = max(14, cell // 28)
    strip = font_px + 2 * pad

    def font_of(px):
        try:
            return ImageFont.load_default(size=px)
        except TypeError:  # Pillow before 10.1 has only the small bitmap font
            return ImageFont.load_default()

    canvas = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + strip + pad) + pad), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for i, (im, text) in enumerate(zip(opened, labels)):
        if max(im.size) > cell:
            scale = cell / max(im.size)
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        x = pad + (i % cols) * (cell + pad)
        y = pad + (i // cols) * (cell + strip + pad)
        font, room = font_of(font_px), cell - 2 * pad
        wide = draw.textlength(text, font=font)
        if wide > room:  # a long label is set smaller, and cut short only if it is still too long
            font = font_of(max(8, int(font_px * room / wide)))
            while len(text) > 2 and draw.textlength(text, font=font) > room:
                text = text[:-2] + "\u2026"
        draw.text((x + pad, y + pad // 2), text, fill=(240, 240, 240), font=font)
        canvas.paste(im, (x, y + strip))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")
    return out
