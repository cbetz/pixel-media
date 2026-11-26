"""The whole-area photo as an array with exact geometry.

The ground texture is a mosaic of 256 px Web Mercator tiles at the config's
`imagery_zoom` (19: about 0.229 m on the ground at Media's latitude).
scripts/05_build_scene.py pastes them together (build_mosaic) and maps local
meters to mosaic pixels (merc_px, mosaic_px_funcs). The photo modules
(true-ortho, shadows, tone, lawns) each take and return that picture, and
need the same geometry without the script: which pixel shows which ground,
and how a raster on the LiDAR lattice lines up with it.

A MosaicGrid is a rectangle of that pixel lattice. It knows nothing about
the pixels' values; an RGB array "on a grid" is a (grid.height, grid.width,
3) array whose pixel [row, col] is the grid's pixel (col, row).

Coordinates. Pixel coordinates are continuous, x to the right (east) and y
down (south), measured from the grid's top-left corner: pixel (col, row)
covers [col, col + 1) x [row, row + 1) and has its center at (col + 0.5,
row + 0.5). That is the convention of imagery.tile_affine and of the
`to_px` functions in 05_build_scene.py (mosaic_px_funcs), whose values
local_to_px reproduces.

The two lattices are not parallel. The mosaic is north-up in Web Mercator;
local meters come from an azimuthal equidistant projection around the
area's origin (projection.LocalFrame). At Media's latitude a mosaic pixel
is 0.2293 m east-west by 0.2284 m north-south (not square: Web Mercator
uses a sphere's formulas on the ellipsoid's latitude), and the mosaic's
axes are turned against local east/north by an angle that grows with the
distance from the origin's meridian (0.01 degree at 1.3 km), so a row of
the mosaic is bent: its middle lies 0.11 m south of its ends.
Every conversion here goes through longitude/latitude with the exact
formulas, for every point; nothing assumes parallel axes or square pixels.

Resampling between the LiDAR lattice (pixelmedia.lidar: 0.5 m cells, row 0
at the north edge, origin = (west edge, north edge) in local meters) and
the mosaic lattice is lidar_to_mosaic and mosaic_to_lidar. Both work on any
window: pass a window grid (MosaicGrid.window, .window_around,
.window_of_bounds, .blocks) or a window of the LiDAR lattice (its own
origin and shape), and get the values a whole-area call would give for
those pixels (bit for bit for a window of the mosaic; to rounding for a
window of the LiDAR lattice). Whole-area float arrays are large (the
11,264 px mosaic is 380 MB as uint8 RGB and 508 MB per float32 band): loop
over grid.blocks() and keep only what you need.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import imagery, sources
from .lidar import RES_M as LIDAR_RES_M  # the LiDAR lattice's cell size, 0.5 m
from .projection import LocalFrame, is_clipped, local_frame

TILE_PX = imagery.TILE_PX
# What the scene build paints where a clipped area has no tile, and where
# an unclipped one would (05_build_scene.build_mosaic)
FILL_CLIPPED = (128, 128, 128)
FILL_UNCLIPPED = (0, 0, 0)
# Points per pass of the resamplers: about 100 MB of working arrays
CHUNK_POINTS = 1_000_000


def merc_px(lon, lat, zoom: int):
    """Longitude/latitude (degrees) -> global Web Mercator pixel coordinates
    at `zoom` (x east, y south, both from the map's north-west corner). The
    formula of merc_px in scripts/05_build_scene.py. Accepts arrays."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    scale = TILE_PX * 2**zoom
    x = (lon + 180.0) / 360.0 * scale
    r = np.radians(lat)
    y = (1.0 - np.log(np.tan(r) + 1.0 / np.cos(r)) / math.pi) / 2.0 * scale
    return x, y


def merc_lonlat(x, y, zoom: int):
    """Global Web Mercator pixel coordinates at `zoom` -> longitude/latitude
    (degrees): the inverse of merc_px. Accepts arrays."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    scale = TILE_PX * 2**zoom
    lon = x / scale * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1.0 - 2.0 * y / scale))))
    return lon, lat


@dataclass(frozen=True, eq=False)
class MosaicGrid:
    """A rectangle of Web Mercator pixels at one zoom, with its mapping to
    the area's local meters.

    zoom            the tile zoom (19)
    x0, y0          global pixel column/row of the rectangle's top-left
                    corner (whole numbers; x0 // 256 is a tile column)
    width, height   its size in pixels
    frame           the area's projection.LocalFrame
    tiles_dir       where read() finds the <y>_<x>.jpg tiles, or None for a
                    grid that only describes an array
    fill            the RGB read() gives a pixel without a tile
    missing_ok      whether read() accepts a missing tile (a clipped area:
                    tiles outside the fetched polygon do not exist) or
                    raises FileNotFoundError

    Build one with MosaicGrid.for_area(cfg), then cut windows from it. Two
    grids are equal when they describe the same pixels of the same frame.
    """

    zoom: int
    x0: int
    y0: int
    width: int
    height: int
    frame: LocalFrame
    tiles_dir: Path | None = None
    fill: tuple = FILL_CLIPPED
    missing_ok: bool = True

    def __post_init__(self):
        for name in ("zoom", "x0", "y0", "width", "height"):
            value = getattr(self, name)
            if int(value) != value:
                raise ValueError(f"MosaicGrid.{name} must be a whole number, got {value!r}")
            object.__setattr__(self, name, int(value))
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"an empty MosaicGrid ({self.width} x {self.height} px)")

    # ------------------------------------------------------------ making one

    @classmethod
    def for_area(cls, cfg: dict, tile_range=None) -> "MosaicGrid":
        """The grid of the area's whole mosaic: the tile range recorded in
        data/raw/MANIFEST.json under imagery.manifest_key(cfg), or the given
        `tile_range` = (x0, x1, y0, y1), inclusive tile indices. This is the
        rectangle build_mosaic(cfg, tile_range) in scripts/05_build_scene.py
        pastes, and read() returns the same pixels. For Media: 44 x 44
        tiles, 11,264 x 11,264 px."""
        zoom = cfg.get("imagery_zoom", imagery.DEFAULT_ZOOM)
        if tile_range is None:
            manifest = json.loads((sources.RAW / "MANIFEST.json").read_text())
            key = imagery.manifest_key(cfg)
            if key not in manifest:
                raise KeyError(f"{key} is not in data/raw/MANIFEST.json: run scripts/03_fetch_imagery.py "
                               f"for {cfg.get('name')}")
            (tx0, tx1), (ty0, ty1) = manifest[key]["tile_x_range"], manifest[key]["tile_y_range"]
        else:
            tx0, tx1, ty0, ty1 = tile_range
        clipped = is_clipped(cfg)
        return cls(zoom, tx0 * TILE_PX, ty0 * TILE_PX, (tx1 - tx0 + 1) * TILE_PX, (ty1 - ty0 + 1) * TILE_PX,
                   local_frame(cfg), tiles_dir=imagery.tiles_dir(cfg),
                   fill=FILL_CLIPPED if clipped else FILL_UNCLIPPED, missing_ok=clipped)

    # ------------------------------------------------------------ description

    @property
    def shape(self) -> tuple[int, int]:
        """(height, width): the shape of a single-band array on this grid."""
        return self.height, self.width

    @property
    def origin_px(self) -> tuple[int, int]:
        """(x0, y0), the `origin_px` of build_mosaic in 05_build_scene.py."""
        return self.x0, self.y0

    def _key(self):
        return (self.zoom, self.x0, self.y0, self.width, self.height, self.frame.lon0, self.frame.lat0)

    def __eq__(self, other):
        return isinstance(other, MosaicGrid) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        return (f"MosaicGrid(zoom={self.zoom}, x0={self.x0}, y0={self.y0}, width={self.width}, "
                f"height={self.height})")

    # ------------------------------------------------------------ conversions

    def lonlat_to_px(self, lon, lat):
        """Longitude/latitude (degrees, the pipeline's working frame) ->
        continuous pixel coordinates (x, y) on this grid. Accepts arrays."""
        x, y = merc_px(lon, lat, self.zoom)
        return x - self.x0, y - self.y0

    def px_to_lonlat(self, x, y):
        """Continuous pixel coordinates on this grid -> (lon, lat) degrees."""
        return merc_lonlat(np.asarray(x, float) + self.x0, np.asarray(y, float) + self.y0, self.zoom)

    def local_to_px(self, e, n):
        """Local meters east/north -> continuous pixel coordinates (x, y) on
        this grid, exactly (LocalFrame.to_wgs84, then the Mercator formula):
        the values of mosaic_px_funcs in 05_build_scene.py. int(floor(x)),
        int(floor(y)) is the pixel (col, row) that shows the point. Accepts
        arrays; returns arrays shaped like them."""
        lon, lat = self.frame.to_wgs84(np.asarray(e, float), np.asarray(n, float))
        return self.lonlat_to_px(lon, lat)

    def px_to_local(self, x, y):
        """Continuous pixel coordinates on this grid -> local meters (east,
        north), exactly: the inverse of local_to_px. The center of pixel
        (col, row) is px_to_local(col + 0.5, row + 0.5)."""
        lon, lat = self.px_to_lonlat(x, y)
        e, n = self.frame.to_local(lon, lat)
        return np.asarray(e, float), np.asarray(n, float)

    def centers_local(self):
        """(east, north): local meters of every pixel center, two float64
        arrays of shape (height, width). 16 bytes per pixel: for windows,
        not for the whole area (2 GB)."""
        lon, _ = merc_lonlat(self.x0 + np.arange(self.width) + 0.5, 0.0, self.zoom)
        _, lat = merc_lonlat(0.0, self.y0 + np.arange(self.height) + 0.5, self.zoom)
        lon2, lat2 = np.meshgrid(lon, lat)
        e, n = self.frame.to_local(lon2, lat2)
        return np.asarray(e, float), np.asarray(n, float)

    @property
    def pixel_size_m(self) -> tuple[float, float]:
        """(east-west, north-south) size of one pixel on the ground in
        meters, at the grid's center: (0.2293, 0.2284) for Media at zoom
        19. It changes by 0.03 % across Media's 2.6 km."""
        cx, cy = self.width / 2.0, self.height / 2.0
        e, n = self.px_to_local([cx - 0.5, cx + 0.5, cx, cx], [cy, cy, cy - 0.5, cy + 0.5])
        return float(math.hypot(e[1] - e[0], n[1] - n[0])), float(math.hypot(e[3] - e[2], n[3] - n[2]))

    @property
    def pixel_m(self) -> float:
        """One pixel's size on the ground in meters as a single number: the
        geometric mean of pixel_size_m (0.2289 for Media at zoom 19)."""
        dx, dy = self.pixel_size_m
        return math.sqrt(dx * dy)

    @property
    def rotation_deg(self) -> float:
        """How far the mosaic's x axis is turned from local east at the
        grid's center, degrees counter-clockwise. Zero on the meridian of
        the frame's origin; about +-0.01 at Media's east and west edges."""
        cx, cy = self.width / 2.0, self.height / 2.0
        e, n = self.px_to_local([cx - 0.5, cx + 0.5], [cy, cy])
        return float(math.degrees(math.atan2(n[1] - n[0], e[1] - e[0])))

    def bounds_local(self) -> tuple[float, float, float, float]:
        """(e0, n0, e1, n1): the local bounding box of the grid's four
        corners, the `extent_m` of the scene's ground plane (prepare_ground
        in 05_build_scene.py)."""
        e, n = self.px_to_local([0, self.width, self.width, 0], [0, 0, self.height, self.height])
        return float(e.min()), float(n.min()), float(e.max()), float(n.max())

    def uv_poly(self, extent_m=None, samples: int = 25):
        """(u, v, residual_m): the least-squares quadratic from local meters
        to texture coordinates that render/render.js evaluates for the
        ground and the roofs, for an image on this grid. u and v are six
        coefficients each for the terms [e, n, 1, e*e, e*n, n*n]; v runs up
        (three.js flips textures). residual_m is the largest error of the
        fit on the sample points, in meters on the ground. The method of
        fit_uv_poly in 05_build_scene.py, over `extent_m` (default
        bounds_local())."""
        e0, n0, e1, n1 = extent_m or self.bounds_local()
        ee, nn = np.meshgrid(np.linspace(e0, e1, samples), np.linspace(n0, n1, samples))
        ee, nn = ee.ravel(), nn.ravel()
        x, y = self.local_to_px(ee, nn)
        u = x / self.width
        v = 1.0 - y / self.height
        a = np.column_stack([ee, nn, np.ones_like(ee), ee * ee, ee * nn, nn * nn])
        cu, *_ = np.linalg.lstsq(a, u, rcond=None)
        cv, *_ = np.linalg.lstsq(a, v, rcond=None)
        dx, dy = self.pixel_size_m
        residual = np.hypot((a @ cu - u) * self.width * dx, (a @ cv - v) * self.height * dy)
        return cu.tolist(), cv.tolist(), float(residual.max())

    # ------------------------------------------------------------ windows

    def window(self, col: int, row: int, width: int, height: int, *, clip: bool = True) -> "MosaicGrid":
        """The grid of the pixel rectangle starting at (col, row) of this
        grid, `width` x `height` px. With clip=True (default) the part
        outside this grid is cut off (ValueError if nothing is left);
        with clip=False the window may reach outside."""
        c0, r0, c1, r1 = int(col), int(row), int(col) + int(width), int(row) + int(height)
        if clip:
            c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, self.width), min(r1, self.height)
        if c1 <= c0 or r1 <= r0:
            raise ValueError(f"the window ({col}, {row}, {width} x {height}) lies outside {self!r}")
        return replace(self, x0=self.x0 + c0, y0=self.y0 + r0, width=c1 - c0, height=r1 - r0)

    def window_around(self, lon: float, lat: float, size_m, *, clip: bool = True) -> "MosaicGrid":
        """The smallest pixel rectangle that holds the ground within
        size_m / 2 east, west, north and south of (lon, lat). size_m is a
        number (a square) or (east-west, north-south) meters."""
        we, wn = (size_m, size_m) if np.isscalar(size_m) else size_m
        e, n = self.frame.to_local(lon, lat)
        return self.window_of_bounds((e - we / 2.0, n - wn / 2.0, e + we / 2.0, n + wn / 2.0), clip=clip)

    def window_of_bounds(self, bounds_local, *, pad_m: float = 0.0, clip: bool = True) -> "MosaicGrid":
        """The smallest pixel rectangle that holds the local bounding box
        `bounds_local` = (e0, n0, e1, n1), grown by `pad_m` on every side.
        The box's outline is followed, not just its corners, so the result
        is right although the two lattices are turned against each other."""
        e0, n0, e1, n1 = bounds_local
        e0, n0, e1, n1 = e0 - pad_m, n0 - pad_m, e1 + pad_m, n1 + pad_m
        t = np.linspace(0.0, 1.0, 9)
        e = np.concatenate([e0 + (e1 - e0) * t, np.full(9, e1), e1 + (e0 - e1) * t, np.full(9, e0)])
        n = np.concatenate([np.full(9, n0), n0 + (n1 - n0) * t, np.full(9, n1), n1 + (n0 - n1) * t])
        x, y = self.local_to_px(e, n)
        c0, r0 = math.floor(x.min()), math.floor(y.min())
        return self.window(c0, r0, math.ceil(x.max()) - c0, math.ceil(y.max()) - r0, clip=clip)

    def slices_in(self, parent: "MosaicGrid") -> tuple[slice, slice]:
        """(rows, cols) slices that cut this grid's pixels out of an array
        on `parent`: array[win.slices_in(grid)]. ValueError unless this
        grid lies inside `parent` (same zoom and frame)."""
        if (self.zoom, self.frame.lon0, self.frame.lat0) != (parent.zoom, parent.frame.lon0, parent.frame.lat0):
            raise ValueError("the grids are at different zooms or in different local frames")
        c0, r0 = self.x0 - parent.x0, self.y0 - parent.y0
        if c0 < 0 or r0 < 0 or c0 + self.width > parent.width or r0 + self.height > parent.height:
            raise ValueError(f"{self!r} does not lie inside {parent!r}")
        return slice(r0, r0 + self.height), slice(c0, c0 + self.width)

    def blocks(self, size: int = 2048, margin: int = 0):
        """Windows of at most `size` x `size` px that tile this grid, row by
        row from the north-west: for whole-area work without a whole-area
        float array. With `margin`, each window is grown by that many pixels
        on every side (cut at this grid's edge), for filters that need
        neighbours; yields (window, core) pairs then, `core` being the
        un-grown window, so `result[core.slices_in(window)]` is the part to
        keep. Without a margin it yields the windows alone."""
        for r in range(0, self.height, size):
            for c in range(0, self.width, size):
                core = self.window(c, r, size, size)
                if margin:
                    yield self.window(c - margin, r - margin, core.width + 2 * margin,
                                      core.height + 2 * margin), core
                else:
                    yield core

    # ------------------------------------------------------------ pixels

    def read(self) -> np.ndarray:
        """The photo as fetched, for this rectangle: a (height, width, 3)
        uint8 RGB array assembled from the tiles on disk (tiles_dir), pixel
        for pixel what build_mosaic in scripts/05_build_scene.py returns for
        the same rectangle. A pixel whose tile is not on disk is `fill`
        (grey for a clipped area, whose tiles outside the fetched ground do
        not exist), or FileNotFoundError when missing_ok is false. Only the
        tiles the rectangle touches are opened."""
        from PIL import Image

        if self.tiles_dir is None:
            raise ValueError("this MosaicGrid has no tiles_dir: it describes an array, not tiles on disk")
        out = np.empty((self.height, self.width, 3), np.uint8)
        out[:] = np.asarray(self.fill, np.uint8)
        x1, y1 = self.x0 + self.width, self.y0 + self.height
        for ty in range(self.y0 // TILE_PX, (y1 - 1) // TILE_PX + 1):
            for tx in range(self.x0 // TILE_PX, (x1 - 1) // TILE_PX + 1):
                path = Path(self.tiles_dir) / f"{ty}_{tx}.jpg"
                if not path.exists():
                    if self.missing_ok:
                        continue
                    raise FileNotFoundError(f"imagery tile {path} is missing")
                with Image.open(path) as tile:
                    px = np.asarray(tile.convert("RGB"))
                if px.shape != (TILE_PX, TILE_PX, 3):
                    raise ValueError(f"{path}: {px.shape[1]} x {px.shape[0]} px, not a {TILE_PX} px tile")
                # the tile's rectangle, cut to this grid, in both pixel systems
                gx0, gy0 = max(tx * TILE_PX, self.x0), max(ty * TILE_PX, self.y0)
                gx1, gy1 = min((tx + 1) * TILE_PX, x1), min((ty + 1) * TILE_PX, y1)
                out[gy0 - self.y0:gy1 - self.y0, gx0 - self.x0:gx1 - self.x0] = \
                    px[gy0 - ty * TILE_PX:gy1 - ty * TILE_PX, gx0 - tx * TILE_PX:gx1 - tx * TILE_PX]
        return out


# ---------------------------------------------------------------- resampling


def sample(src: np.ndarray, x, y, method: str = "nearest", fill=None) -> np.ndarray:
    """Values of `src` at continuous array coordinates: the kernel of the
    two resamplers, public for custom lookups (the photo at displaced
    positions, a raster along a line).

    src is [row, col] or [row, col, band]; cell [r, c] covers x in [c, c+1)
    and y in [r, r+1) with its center at (c + 0.5, r + 0.5), the convention
    of MosaicGrid pixels and of LiDAR cells counted from the grid's origin.
    x and y are arrays of one shape; the result has that shape (plus the
    band axis).

    method "nearest": the cell the point falls in, in src's dtype.
    method "bilinear": the four cells whose centers surround the point,
    weighted by distance; float32 (float64 for a float64 source). At the
    rim, where a center is missing, the edge cell is repeated. It is
    NaN-aware: a NaN cell takes no part and the other weights are scaled
    up, and the result is NaN exactly where "nearest" gives NaN (the cell
    the point falls in is NaN), so a mask keeps its outline.

    Points outside src get `fill`: by default NaN for float results, 0
    (False) for integer and bool ones. A coordinate that is NaN or
    infinite is a point outside."""
    if method not in ("nearest", "bilinear"):
        raise ValueError(f"method must be 'nearest' or 'bilinear', not {method!r}")
    src = np.asarray(src)
    if src.ndim not in (2, 3):
        raise ValueError(f"expected a [row, col] or [row, col, band] array, got shape {src.shape}")
    x, y = np.asarray(x, float), np.asarray(y, float)
    h, w = src.shape[:2]
    # NaN and infinity have no cell. Cast to an integer they are whatever the processor makes of them (0 on
    # arm64, the most negative integer on x86-64), so they are set outside before the cast
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.all():
        x, y = np.where(finite, x, -1.0), np.where(finite, y, -1.0)
    c, r = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    inside = (c >= 0) & (c < w) & (r >= 0) & (r < h)
    floating = np.issubdtype(src.dtype, np.floating)
    if method == "nearest":
        if fill is None:
            fill = np.nan if floating else 0
        out = np.full(x.shape + src.shape[2:], fill, dtype=src.dtype)
        out[inside] = src[r[inside], c[inside]]
        return out
    dtype = np.float64 if src.dtype == np.float64 else np.float32
    out = np.full(x.shape + src.shape[2:], np.nan if fill is None else fill, dtype=dtype)
    if not inside.any():
        return out
    xi, yi, ci, ri = x[inside] - 0.5, y[inside] - 0.5, c[inside], r[inside]
    c0, r0 = np.floor(xi).astype(np.intp), np.floor(yi).astype(np.intp)
    fx, fy = (xi - c0).astype(dtype), (yi - r0).astype(dtype)
    c1, r1 = np.minimum(c0 + 1, w - 1), np.minimum(r0 + 1, h - 1)
    c0, r0 = np.maximum(c0, 0), np.maximum(r0, 0)
    bands = (slice(None),) + (None,) * (src.ndim - 2)
    total = np.zeros((len(xi),) + src.shape[2:], dtype)
    weight = np.zeros_like(total) if floating else None
    for rr, cc, wt in ((r0, c0, (1 - fx) * (1 - fy)), (r0, c1, fx * (1 - fy)),
                       (r1, c0, (1 - fx) * fy), (r1, c1, fx * fy)):
        v = src[rr, cc]
        wt = wt[bands]
        if floating:
            ok = np.isfinite(v)
            total += np.where(ok, v, 0) * wt
            weight += ok * wt
        else:
            total += v.astype(dtype) * wt
    if floating:
        own = np.isfinite(src[ri, ci])
        with np.errstate(invalid="ignore", divide="ignore"):
            total = np.where(own & (weight > 0), total / weight, np.nan)
    out[inside] = total
    return out


def _row_chunks(rows: int, cols: int):
    step = max(1, CHUNK_POINTS // max(cols, 1))
    for r0 in range(0, rows, step):
        yield r0, min(r0 + step, rows)


def lidar_to_mosaic(raster: np.ndarray, origin, grid: MosaicGrid, *, method: str = "nearest", fill=None,
                    res: float = LIDAR_RES_M) -> np.ndarray:
    """A raster on the LiDAR lattice, resampled onto a mosaic grid: the
    value at the center of every pixel of `grid`, shape (grid.height,
    grid.width) (plus a band axis if the raster has one).

    raster is [row, col], row 0 at the north edge, cells of `res` meters,
    and `origin` = (west edge, north edge) in local meters: what
    lidar.load_grid and lidar.load_layers return. Any raster on such a
    lattice works (a land-cover grid from landcover.class_grid_local at its
    own `res`, a window of the LiDAR grid with the window's own origin).
    `grid` may be any window; a pixel gets the same value whichever window
    it is computed in. method and fill as in sample(): "nearest" keeps the
    dtype (masks, class codes); "bilinear" gives float32 and is NaN-aware.
    Pixels outside the raster get `fill`.

    Each pixel center is located exactly (Mercator formula, then the
    frame's projection), a million pixels at a time: 1.1 s per 2,048 px
    window, 37 s for Media's whole mosaic."""
    raster = np.asarray(raster)
    e0, n1 = float(origin[0]), float(origin[1])
    out = None
    lon, _ = merc_lonlat(grid.x0 + np.arange(grid.width) + 0.5, 0.0, grid.zoom)
    for r0, r1 in _row_chunks(grid.height, grid.width):
        _, lat = merc_lonlat(0.0, grid.y0 + np.arange(r0, r1) + 0.5, grid.zoom)
        lon2, lat2 = np.meshgrid(lon, lat)
        e, n = grid.frame.to_local(lon2, lat2)
        part = sample(raster, (np.asarray(e) - e0) / res, (n1 - np.asarray(n)) / res, method, fill)
        if out is None:
            out = np.empty((grid.height, grid.width) + part.shape[2:], part.dtype)
        out[r0:r1] = part
    return out


def mosaic_to_lidar(image: np.ndarray, grid: MosaicGrid, origin, shape, *, method: str = "nearest", fill=None,
                    res: float = LIDAR_RES_M) -> np.ndarray:
    """An array on a mosaic grid, resampled onto the LiDAR lattice: the
    value at the center of every cell of the lattice with north-west corner
    `origin` = (west edge, north edge) in local meters, `shape` = (rows,
    cols) and cells of `res` meters. For a window of the LiDAR grid pass
    the window's own origin (origin[0] + col * res, origin[1] - row * res)
    and shape.

    image is (grid.height, grid.width) or (grid.height, grid.width, bands)
    on `grid`, which may be a window of the mosaic; cells outside it get
    `fill`. method and fill as in sample(). One 0.5 m cell covers 2.2 x 2.2
    mosaic pixels, so "bilinear" (2 x 2 pixels) is close to the cell's mean
    and "nearest" picks one pixel in five.

    Each cell center is located exactly (the frame's projection, then the
    Mercator formula): 5 s for Media's whole 5,108 x 5,063 lattice."""
    image = np.asarray(image)
    if image.shape[:2] != grid.shape:
        raise ValueError(f"the image is {image.shape[1]} x {image.shape[0]} px but the grid is "
                         f"{grid.width} x {grid.height}")
    rows, cols = int(shape[0]), int(shape[1])
    e0, n1 = float(origin[0]), float(origin[1])
    east = e0 + (np.arange(cols) + 0.5) * res
    out = None
    for r0, r1 in _row_chunks(rows, cols):
        north = n1 - (np.arange(r0, r1) + 0.5) * res
        e, n = np.meshgrid(east, north)
        x, y = grid.local_to_px(e, n)
        part = sample(image, x, y, method, fill)
        if out is None:
            out = np.empty((rows, cols) + part.shape[2:], part.dtype)
        out[r0:r1] = part
    return out
