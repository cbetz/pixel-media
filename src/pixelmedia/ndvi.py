"""Red and near-infrared of the aerial photo on the LiDAR lattice.

Media's photo (PEMA orthoimagery, January 2021) is published as four-band
files: red, green, blue and near-infrared. The imagery step cuts the map
tiles from the first three and drops the fourth. The fourth is the one that
tells vegetation from everything else: chlorophyll reflects near-infrared
and absorbs red, in the sun and in the shade alike, in January too. The
normalised difference

    NDVI = (nir - red) / (nir + red)

measured on Media (the ground the frames show, 0.5 m cells, medians by
land-cover class): roads 0.03, other pavement 0.04, roofs 0.04, low
vegetation (lawns) 0.30, ground under tree canopy 0.32. A lawn in a
house's shadow and the asphalt beside it have the same colour in the photo
and an NDVI of 0.3 against 0.0. Open water is the other thing the band
shows: it swallows near-infrared, so a pond is 30 counts where pavement in
shade is 60 or more.

for_area(cfg) hands the two bands out on the lattice of the area's LiDAR
grid (data/processed/<area>_lidar_grid.npz: same shape, origin, cell size
and row order as lidar.load_layers), each cell the mean of the source
pixels whose centers fall in it (9 to 16 pixels of 0.1524 m for a 0.5 m
cell).
It returns None for an area whose imagery has no four-band source files
(Philadelphia's tiles came from a tile server). The result is cached in
data/processed/<area>_bands.npz under a key of its own: the source files
as data/raw/MANIFEST.json records them (name, size, sha256), the lattice,
and the code that makes the numbers. The cache is enough: with a current
cache the source files are not opened and need not be on disk.

Where a source pixel lands is a change of projection and nothing else
(datum.to_lonlat on the files' own CRS, then the area's LocalFrame), the
route the map tiles take (imagery.cut_tile). Measured on Media against the
tiles: the red band correlates with the photo's red at 0.997 to 0.998 at
zero shift and at 0.89 to 0.94 one cell away, and the top of the
correlation lies within 0.001 cell of zero.

What the bands are not: true-ortho corrected. A roof's picture lies beside
its roof here as in the photo as fetched (up to 0.45 m per meter of
height), so the cells within a few meters of a building belong to the
wrong thing. Medians over a plan, a lawn or a water patch are sound;
single cells beside a wall are not.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import datum, imagery, sources
from .lidar import RES_M, grid_cache_path
from .projection import REPO_ROOT, local_frame

# Raised by hand when the numbers this module makes change. The source of
# the functions that make them is part of the key as well (_code).
VERSION = 1
# The source bands read: red and near-infrared (PEMA: 1 red, 2 green, 3 blue, 4 near-infrared)
BANDS = (1, 4)
# Where a source pixel lands is computed exactly on a lattice of control
# points this many source pixels apart and interpolated linearly between
# them. The control points sit at whole multiples of this spacing in the
# source's own projected coordinates, so a pixel gets the same position
# whichever file or strip it is read in. The error against projecting every
# pixel on its own is measured on each run (Media: 5e-7 cell).
CONTROL_PX = 256
# The interpolation may be this far off, in cells, before the run is refused
MAPPING_TOLERANCE_CELLS = 0.01
# The source is read in rectangles of whole storage blocks, at most this
# many rows and columns unless one block is larger (a PEMA file is stored
# in JPEG 2000 tiles of 4,096 px: one tile at a time, because decoding a
# tile takes 300 MB or more), and binned this many rows at a time (float64
# positions: 16 bytes a pixel)
READ_ROWS = 2048
READ_COLS = 4096
CHUNK_ROWS = 256


class Bands:
    """Red and near-infrared on a LiDAR lattice.

    red, nir   uint8 [row, col], row 0 at the north edge: the mean of the
               source pixels in each cell, rounded; 0 where there are none
    valid      bool: the cell holds at least one source pixel
    count      how many (uint8 or uint16)
    ndvi       float32, (nir - red) / (nir + red) of the two arrays above;
               NaN where the cell is not valid (or both bands are 0).
               Computed when first asked for (103 MB for Media) and kept
    origin     (west edge, north edge) in local meters
    res        the cell size in meters
    meta       what was read: source files, pixels taken from each, the
               mapping's measured error, seconds
    """

    def __init__(self, red, nir, count, origin, res, meta=None):
        self.red, self.nir, self.count = red, nir, count
        self.valid = count > 0
        self.origin = (float(origin[0]), float(origin[1]))
        self.res = float(res)
        self.meta = meta or {}
        self._ndvi = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.red.shape

    @property
    def ndvi(self) -> np.ndarray:
        if self._ndvi is None:
            self._ndvi = index(self.red, self.nir, self.valid)
        return self._ndvi


def index(red, nir, valid=None) -> np.ndarray:
    """NDVI of two bands: float32 (nir - red) / (nir + red), NaN where
    `valid` is False and where both bands are zero."""
    r, n = np.asarray(red, np.float32), np.asarray(nir, np.float32)
    total = n + r
    ok = total > 0
    if valid is not None:
        ok &= np.asarray(valid, bool)
    out = np.full(total.shape, np.nan, np.float32)
    np.divide(n - r, total, out=out, where=ok)
    return out


# ---------------------------------------------------------------- where the source is


def source_files(cfg: dict, raw=None) -> list[dict] | None:
    """The four-band files the area's map tiles were cut from, as
    data/raw/MANIFEST.json records them, sorted by name:
    [{"name": tile id, "path", "bytes", "sha256", "georeference"}]. None
    when the area has none: no manifest, no imagery entry for the area, an
    entry without "source_tiles" (a tile server), or source files with
    fewer than four bands."""
    raw = Path(raw or sources.RAW)
    path = raw / "MANIFEST.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    tiles = (manifest.get(imagery.manifest_key(cfg)) or {}).get("source_tiles")
    if not tiles:
        return None
    out = []
    for key in tiles:
        entry = manifest.get(key) or {}
        geo = entry.get("georeference") or {}
        extracted = entry.get("extracted") or {}
        rasters = sorted(name for name in extracted if name.lower().endswith((".jp2", ".tif", ".tiff")))
        if int(geo.get("bands") or 0) < 4 or len(rasters) != 1 or not entry.get("extracted_to"):
            return None
        name = rasters[0]
        out.append({"name": Path(name).stem.split("_")[0], "path": raw / entry["extracted_to"] / name,
                    "bytes": extracted[name].get("bytes"), "sha256": extracted[name].get("sha256"),
                    "georeference": geo})
    return sorted(out, key=lambda f: f["name"])


def lattice(cfg: dict, processed=None) -> tuple[tuple[float, float], tuple[int, int], float]:
    """(origin, shape, res) of the area's LiDAR lattice, read from the
    header of data/processed/<area>_lidar_grid.npz (nothing is unpacked).
    Without that file the grid is built first (lidar.load_layers: it needs
    the LiDAR tiles)."""
    path = grid_cache_path(cfg, processed)
    if not path.exists():
        from .lidar import load_layers

        load_layers(cfg, ("dsm",), processed=processed)
    with zipfile.ZipFile(path) as z:
        with z.open("dsm.npy") as f:
            version = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape = read(f)[0]
        origin = np.load(io.BytesIO(z.read("origin.npy")))
    return (float(origin[0]), float(origin[1])), (int(shape[0]), int(shape[1])), RES_M


# ---------------------------------------------------------------- source pixels -> lattice cells


class _Mapping:
    """Where the pixels of one north-up source grid land on a lattice:
    continuous lattice coordinates (x right from the west edge, y down from
    the north edge, in cells) of pixel centers."""

    def __init__(self, transform, crs, frame, origin, res):
        a, b, x0, d, e, y0 = (float(v) for v in tuple(transform)[:6])
        if b or d or a <= 0 or e >= 0:
            raise ValueError("the source grid must be north-up (no rotation terms)")
        self.a, self.x0, self.e, self.y0 = a, x0, e, y0
        self.crs, self.frame = crs, frame
        self.e0, self.n1, self.res = float(origin[0]), float(origin[1]), float(res)
        self.step_x, self.step_y = CONTROL_PX * a, CONTROL_PX * -e

    def exact(self, x, y):
        """Lattice coordinates of projected source coordinates, point by
        point: the files' projection undone (no datum operation), then the
        area's local frame."""
        lon, lat = datum.to_lonlat(x, y, self.crs)
        e, n = self.frame.to_local(lon, lat)
        return (np.asarray(e, float) - self.e0) / self.res, (self.n1 - np.asarray(n, float)) / self.res

    def centers(self, cols, rows):
        """Projected coordinates of pixel centers (1-D: one per column, one per row)."""
        return self.x0 + (np.asarray(cols, float) + 0.5) * self.a, self.y0 + (np.asarray(rows, float) + 0.5) * self.e

    def cells(self, cols, rows):
        """(fx, fy), each (len(rows), len(cols)) float64: the lattice
        coordinates of the centers of the pixels in the given columns and
        rows, interpolated between exact control points."""
        x, y = self.centers(cols, rows)
        u, v = x / self.step_x, y / self.step_y
        i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        fu, fv = u - i, v - j
        i0, j0 = int(i.min()), int(j.min())
        nx, ny = np.meshgrid(np.arange(i0, int(i.max()) + 2) * self.step_x, np.arange(j0, int(j.max()) + 2) * self.step_y)
        out = []
        for nodes in self.exact(nx, ny):
            along = nodes[:, i - i0] * (1.0 - fu) + nodes[:, i - i0 + 1] * fu  # (node rows, pixel columns)
            out.append(along[j - j0] * (1.0 - fv)[:, None] + along[j - j0 + 1] * fv[:, None])
        return out[0], out[1]

    def window(self, shape, width, height):
        """(col0, row0, col1, row1): the pixels of a width x height source
        that can land on a lattice of `shape`, or None when none can. The
        lattice's outline is followed (the two grids are turned against
        each other: 1.5 degrees for Media), with two pixels to spare."""
        t = np.linspace(0.0, 1.0, 33)
        fx = np.concatenate([t * shape[1], np.full(33, shape[1]), t * shape[1], np.zeros(33)])
        fy = np.concatenate([np.zeros(33), t * shape[0], np.full(33, shape[0]), t * shape[0]])
        lon, lat = self.frame.to_wgs84(self.e0 + fx * self.res, self.n1 - fy * self.res)
        x, y = datum.from_lonlat(np.asarray(lon), np.asarray(lat), self.crs)
        px, py = (x - self.x0) / self.a, (y - self.y0) / self.e
        c0, c1 = max(int(np.floor(px.min())) - 2, 0), min(int(np.ceil(px.max())) + 2, int(width))
        r0, r1 = max(int(np.floor(py.min())) - 2, 0), min(int(np.ceil(py.max())) + 2, int(height))
        return (c0, r0, c1, r1) if c0 < c1 and r0 < r1 else None

    def error(self, window) -> float:
        """The largest difference, in cells, between cells() and exact() on
        up to 17 x 17 pixels spread over the window."""
        c0, r0, c1, r1 = window
        cols = np.unique(np.linspace(c0, c1 - 1, 17).round().astype(np.int64))
        rows = np.unique(np.linspace(r0, r1 - 1, 17).round().astype(np.int64))
        fx, fy = self.cells(cols, rows)
        ex, ey = self.exact(*np.meshgrid(*self.centers(cols, rows)))
        return float(max(np.abs(fx - ex).max(), np.abs(fy - ey).max()))


def _read_windows(window, block_shape):
    """(row0, row1, col0, col1) rectangles that tile `window` = (col0, row0,
    col1, row1) along the file's storage blocks (block_shape = (rows,
    cols)): each rectangle is a whole number of blocks, cut to the window,
    and at most READ_ROWS x READ_COLS pixels unless a single block is
    larger."""
    c0, r0, c1, r1 = window
    bh, bw = max(int(block_shape[0]), 1), max(int(block_shape[1]), 1)
    step_r, step_c = max(READ_ROWS // bh, 1) * bh, max(READ_COLS // bw, 1) * bw
    for ra in range(r0 // step_r * step_r, r1, step_r):
        for ca in range(c0 // step_c * step_c, c1, step_c):
            yield max(ra, r0), min(ra + step_r, r1), max(ca, c0), min(ca + step_c, c1)


def _mean(total: np.ndarray, count: np.ndarray) -> np.ndarray:
    """total / count rounded half up, uint8; 0 where count is 0. Whole-number
    arithmetic (the same bytes on every machine), a few hundred rows at a
    time (the whole lattice at once would be four more arrays of its size)."""
    out = np.zeros(total.shape, np.uint8)
    for r0 in range(0, total.shape[0], 512):
        n = count[r0:r0 + 512].astype(np.uint32)
        out[r0:r0 + 512] = np.where(n > 0, (2 * total[r0:r0 + 512] + n) // np.maximum(2 * n, 1), 0)
    return out


def read_bands(files, frame, origin, shape, res: float = RES_M, *, opener=None, log=None) -> Bands:
    """Red and near-infrared of source files on a lattice: every cell the
    mean of the source pixels whose centers fall in it.

    files    [{"name", "path"}] (source_files): north-up rasters with at
             least four 8-bit bands, in any projected CRS; they may lie
             side by side (a cell on a boundary takes pixels of both) and
             need not cover the lattice
    frame    the area's projection.LocalFrame
    origin   (west edge, north edge) of the lattice in local meters
    shape    (rows, cols); res: the cell size in meters
    opener   opener(path, name) -> an open rasterio dataset; default
             imagery.open_pema_jp2, which checks that a PEMA file is where
             its name says
    log      a print-like function for one line per file, or None

    A source pixel equal to the file's declared no-data value in either
    band is left out. Working memory: the two sums and the count on the
    lattice (10 bytes a cell: 260 MB for Media) and one block of the
    source being decoded; 18 s and 1 GB at the peak for the 278 million
    source pixels that land on Media's lattice."""
    opener = opener or imagery.open_pema_jp2
    rows, cols = int(shape[0]), int(shape[1])
    count = np.zeros((rows, cols), np.uint16)
    totals = [np.zeros((rows, cols), np.uint32), np.zeros((rows, cols), np.uint32)]
    meta = {"sources": {}, "mapping_error_cells": 0.0, "bands": list(BANDS)}
    t0 = time.monotonic()
    from rasterio.windows import Window

    for src in sorted(files, key=lambda f: f["name"]):
        ds = opener(src["path"], src["name"])
        try:
            if ds.count < max(BANDS) or any(ds.dtypes[b - 1] != "uint8" for b in BANDS):
                raise ValueError(f"{Path(src['path']).name}: red and near-infrared are bands {BANDS[0]} and {BANDS[1]} "
                                 f"of a four-band 8-bit file; this one has {ds.count} bands of {ds.dtypes}")
            if ds.crs is None:
                raise ValueError(f"{Path(src['path']).name}: the file states no CRS")
            mapping = _Mapping(ds.transform, ds.crs.to_wkt(), frame, origin, res)
            window = mapping.window((rows, cols), ds.width, ds.height)
            taken = 0
            if window is not None:
                c0, r0, c1, r1 = window
                error = mapping.error(window)
                if error > MAPPING_TOLERANCE_CELLS:
                    raise ValueError(f"{Path(src['path']).name}: interpolating the pixel positions between control "
                                     f"points {CONTROL_PX} px apart is {error:.3g} cells off")
                meta["mapping_error_cells"] = max(meta["mapping_error_cells"], error)
                nodata = [ds.nodatavals[b - 1] for b in BANDS]
                band_of_blocks = None
                for ra, rb, ca, cb in _read_windows(window, ds.block_shapes[BANDS[0] - 1]):
                    if band_of_blocks not in (None, ra):
                        # GDAL keeps every block it has decoded (up to 5 % of the machine's memory, all
                        # four bands): a new row of blocks starts with a fresh dataset, and the old
                        # one's blocks go with it
                        ds.close()
                        ds = opener(src["path"], src["name"])
                    band_of_blocks = ra
                    strip = ds.read(list(BANDS), window=Window(ca, ra, cb - ca, rb - ra))
                    pixel_cols = np.arange(ca, cb)
                    for sa in range(ra, rb, CHUNK_ROWS):
                        sb = min(sa + CHUNK_ROWS, rb)
                        fx, fy = mapping.cells(pixel_cols, np.arange(sa, sb))
                        inside = (fx >= 0) & (fx < cols) & (fy >= 0) & (fy < rows)
                        part = strip[:, sa - ra:sb - ra]
                        for k, value in enumerate(nodata):
                            if value is not None:
                                inside &= part[k] != value
                        if not inside.any():
                            continue
                        ci, ri = fx[inside].astype(np.intp), fy[inside].astype(np.intp)
                        top, bottom = int(ri.min()), int(ri.max()) + 1
                        idx = (ri - top) * cols + ci
                        size = (bottom - top) * cols
                        count[top:bottom] += np.bincount(idx, minlength=size).reshape(-1, cols).astype(np.uint16)
                        for k in range(2):
                            totals[k][top:bottom] += np.bincount(idx, weights=part[k][inside], minlength=size) \
                                .reshape(-1, cols).astype(np.uint32)
                        taken += int(idx.size)
            meta["sources"][src["name"]] = {"pixels": taken, "window_px": list(window) if window else None}
            if log:
                log(f"  bands: {src['name']}: {taken:,} source pixels onto the lattice ({time.monotonic() - t0:.0f} s)")
        finally:
            ds.close()
    if int(count.max()) < 256:
        count = count.astype(np.uint8)
    red, nir = _mean(totals[0], count), _mean(totals[1], count)
    del totals
    meta.update({"cells": rows * cols, "cells_valid": int((count > 0).sum()), "seconds": round(time.monotonic() - t0, 1)})
    return Bands(red, nir, count, origin, res, json.loads(json.dumps(meta)))


# ---------------------------------------------------------------- the cache


def cache_path(cfg: dict, processed=None) -> Path:
    """data/processed/<area>_bands.npz."""
    return Path(processed or REPO_ROOT / "data" / "processed") / f"{cfg['name']}_bands.npz"


@lru_cache(maxsize=1)
def _code() -> str:
    """A hash of the code of the functions that make the numbers (their
    syntax trees without docstrings: comments and wording do not count), so
    the cache follows the code that runs and not only a number raised by
    hand."""
    import ast
    import textwrap

    parts = []
    try:
        for obj in (_Mapping, _read_windows, _mean, read_bands):
            tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
            for node in ast.walk(tree):
                body = getattr(node, "body", None)
                if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and body and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
                    node.body = body[1:] or [ast.Pass()]
            parts.append(ast.dump(tree))
    except (OSError, TypeError, SyntaxError):  # no source on disk: the version alone
        return "unknown"
    return hashlib.sha256("".join(parts).encode()).hexdigest()


def _versions() -> dict:
    import rasterio

    return {"numpy": np.__version__, "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__}


def _key(files, frame, origin, shape, res) -> str:
    """The key of a result: the source files as the manifest records them,
    the lattice and its frame, the code (VERSION, the source of the
    computing functions, the libraries that decode and project) and, as a
    check on the modules this one leans on (datum, projection), where three
    corners of the first source file land on the lattice."""
    probe = None
    geo = files[0].get("georeference") or {} if files else {}
    if geo.get("transform") and geo.get("crs"):
        mapping = _Mapping(geo["transform"], geo["crs"], frame, origin, res)
        w, h = float(geo.get("width") or 0), float(geo.get("height") or 0)
        px, py = mapping.exact(mapping.x0 + np.array([0.0, w, 0.0]) * mapping.a,
                               mapping.y0 + np.array([0.0, 0.0, h]) * mapping.e)
        probe = [round(float(v), 6) for v in (*px, *py)]
    body = {"version": VERSION, "code": _code(), "libraries": _versions(), "bands": list(BANDS),
            "control_px": CONTROL_PX,
            "sources": [[f["name"], f.get("bytes"), f.get("sha256")] for f in files],
            "frame": [repr(float(frame.lon0)), repr(float(frame.lat0))],
            "origin": [repr(float(origin[0])), repr(float(origin[1]))], "shape": [int(shape[0]), int(shape[1])],
            "res": repr(float(res)), "probe": probe}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def cache_key(cfg: dict, *, raw=None, processed=None) -> str | None:
    """The key the area's bands have now (64 hex characters), or None for an
    area without a four-band source. Cheap (the manifest and two headers):
    a build step that uses the bands can put it into its own key."""
    files = source_files(cfg, raw)
    if files is None:
        return None
    origin, shape, res = lattice(cfg, processed)
    return _key(files, local_frame(cfg), origin, shape, res)


def _load(path: Path, key: str) -> Bands | None:
    """The cached bands if the file holds the result for `key`, else None
    (no file, another key, a file cut off while it was written)."""
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if "key" not in z.files or str(z["key"]) != key:
                return None
            return Bands(z["red"], z["nir"], z["count"], tuple(z["origin"]), float(z["res"]), json.loads(str(z["meta"])))
    except Exception:  # a truncated or foreign file is no cache
        return None


def _save(path: Path, key: str, bands: Bands) -> None:
    """Written beside under another name, then renamed: an interrupted run
    leaves no half file under the real name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, key=np.array(key), red=bands.red, nir=bands.nir, count=bands.count,
                                origin=np.array(bands.origin), res=np.array(bands.res),
                                meta=np.array(json.dumps(bands.meta)))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _check_files(files) -> None:
    """Every source file is on disk and is the file the manifest records
    (size and sha256), or FileNotFoundError / ValueError: bands from another
    file than the one the tiles were cut from would not match the photo."""
    for f in files:
        path = Path(f["path"])
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: the area's four-band source files are needed to read the "
                                    "near-infrared band (scripts/03_fetch_imagery.py fetches them)")
        size = path.stat().st_size
        if f.get("bytes") is not None and size != int(f["bytes"]):
            raise ValueError(f"{path.name} is {size:,} bytes; the manifest records {int(f['bytes']):,}")
        if f.get("sha256"):
            digest = hashlib.sha256()
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != f["sha256"]:
                raise ValueError(f"{path.name} is not the file the manifest records (sha256 {digest.hexdigest()[:12]}..., "
                                 f"recorded {f['sha256'][:12]}...)")


def load_cached(cfg: dict, *, raw=None, processed=None) -> Bands | None:
    """The area's bands from the cache, or None when the area has no
    four-band source or the cache is absent or not current. Reads only;
    for_area computes and writes."""
    key = cache_key(cfg, raw=raw, processed=processed)
    return None if key is None else _load(cache_path(cfg, processed), key)


def for_area(cfg: dict, *, raw=None, processed=None, log=None) -> Bands | None:
    """Red and near-infrared of the area's photo on its LiDAR lattice (a
    Bands), or None for an area without a four-band source (source_files).

    Served from data/processed/<area>_bands.npz when that file holds the
    result for the current key (cache_key); computed from the source files
    and cached otherwise (Media: 20 s, 1.4 GB at the peak, a 48 MB file).
    `raw` and `processed` default to data/raw and data/processed; `log` is
    a print-like function or None."""
    files = source_files(cfg, raw)
    if files is None:
        return None
    origin, shape, res = lattice(cfg, processed)
    frame = local_frame(cfg)
    key = _key(files, frame, origin, shape, res)
    path = cache_path(cfg, processed)
    hit = _load(path, key)
    if hit is not None:
        return hit
    _check_files(files)
    if log:
        log(f"  bands: red and near-infrared of {len(files)} source files onto {shape[1]:,} x {shape[0]:,} cells")
    bands = read_bands(files, frame, origin, shape, res, log=log)
    bands.meta["files"] = {f["name"]: {"bytes": f.get("bytes"), "sha256": f.get("sha256")} for f in files}
    _save(path, key, bands)
    return bands
