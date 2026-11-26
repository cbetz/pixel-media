"""Where an area's aerial imagery tiles live, and which tiles it needs.

The ground texture is built from 256 px Web Mercator tiles at the config's
`imagery_zoom` (19 everywhere: about 0.23 m on the ground at 40 degrees
north), cached on disk as

    data/raw/imagery/<service>/<zoom>/<y>_<x>.jpg

with one manifest entry per area, "imagery/<area>/<service>/<zoom>", holding
the area's tile range (`tile_x_range`, `tile_y_range`, `tile_count`,
`tiles_without_coverage`, `zoom`). scripts/03_fetch_imagery.py writes both;
scripts/05_build_scene.py and pixelmedia.nodata read them.

<service> names the imagery, so two sources never share a folder. It comes
from the area config: {"imagery": {"service": "PEMA_2021"}} for Media
(Pennsylvania's PEMA orthoimagery, flown January 2021, cut into tiles by
this pipeline). Configs without the key get DEFAULT_SERVICE, the City of
Philadelphia's 2024 3-inch tile service the pipeline was first built on, so
the Philadelphia configs resolve to the same paths and manifest keys as
before.

Tile coordinates follow the usual XYZ scheme: x grows east, y grows south.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import stat
import zipfile
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Callable, NamedTuple
from urllib.parse import urlsplit

import numpy as np

from . import datum, sources
from .projection import is_clipped, render_extent_wgs84, render_ground_polygon

DEFAULT_SERVICE = "CityImagery_2024_3in"
DEFAULT_ZOOM = 19


def service(cfg: dict) -> str:
    """The imagery service name: cfg["imagery"]["service"], else DEFAULT_SERVICE."""
    return (cfg.get("imagery") or {}).get("service") or DEFAULT_SERVICE


def _zoom(cfg: dict) -> int:
    return cfg.get("imagery_zoom", DEFAULT_ZOOM)


def tiles_dir(cfg: dict) -> Path:
    """data/raw/imagery/<service>/<zoom>, the folder of <y>_<x>.jpg tiles
    (shared by every area that uses the service)."""
    return sources.RAW / "imagery" / service(cfg) / str(_zoom(cfg))


def manifest_key(cfg: dict) -> str:
    """The area's imagery entry in data/raw/MANIFEST.json:
    "imagery/<area>/<service>/<zoom>"."""
    return f"imagery/{cfg['name']}/{service(cfg)}/{_zoom(cfg)}"


def lon_to_tile_x(lon: float, z: int) -> float:
    """Longitude -> fractional tile x at zoom z (int() gives the tile)."""
    return (lon + 180.0) / 360.0 * 2**z


def lat_to_tile_y(lat: float, z: int) -> float:
    """Latitude -> fractional tile y at zoom z (int() gives the tile)."""
    r = math.radians(lat)
    return (1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi) / 2.0 * 2**z


def tile_bounds(x: int, y: int, z: int) -> tuple[float, float, float, float]:
    """(west, south, east, north) of tile (x, y) at zoom z, in degrees."""
    n = 2**z
    west, east = x / n * 360.0 - 180.0, (x + 1) / n * 360.0 - 180.0
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return west, south, east, north


def tile_range(cfg: dict) -> tuple[int, int, int, int]:
    """(x0, x1, y0, y1), inclusive: the tiles covering the area's render
    extent (projection.render_extent_wgs84). This is the range recorded in
    the manifest and the size of the scene's mosaic."""
    z = _zoom(cfg)
    west, south, east, north = render_extent_wgs84(cfg)
    x0, x1 = int(lon_to_tile_x(west, z)), int(lon_to_tile_x(east, z))
    y0, y1 = int(lat_to_tile_y(north, z)), int(lat_to_tile_y(south, z))
    return x0, x1, y0, y1


def area_tiles(cfg: dict) -> list[tuple[int, int]]:
    """Every (x, y) the area needs, row by row: the whole tile range, or for
    clipped areas only the tiles that intersect the ground the kept frames
    see (projection.render_ground_polygon). Tiles outside that polygon are
    never rendered."""
    x0, x1, y0, y1 = tile_range(cfg)
    tiles = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    if is_clipped(cfg):
        from shapely.geometry import box
        from shapely.prepared import prep

        z = _zoom(cfg)
        ground = prep(render_ground_polygon(cfg))
        tiles = [(x, y) for x, y in tiles if ground.intersects(box(*tile_bounds(x, y, z)))]
    return tiles


# ======================================================================
# Cutting our own tiles from orthoimagery files
# ======================================================================
#
# Philadelphia's imagery came from a tile server. Media's is cut here from
# the files the state publishes: PEMA orthoimagery, JPEG 2000 in Pennsylvania
# State Plane. PASDA also serves a Web Mercator tile cache of it, but that is
# a re-rendering (about 32 counts brighter and compressed harder, measured on
# three tiles) made by a process nobody documents. Cut from the files, the
# pixels are the published ones and their placement is this pipeline's to
# state and to check. (Measured against the direct computation below, PASDA's
# cache tiles sit within 0.01 m at zoom 19 and 0.05 m at zoom 20 of where
# these functions put the same pixels, so the publisher's own tiles agree.)
#
# Geometry. A tile's pixels are a 256 x 256 grid in Web Mercator (EPSG:3857,
# spherical formulas on geodetic latitude, the same formulas as
# lon_to_tile_x / lat_to_tile_y above and merc_px in 05_build_scene.py). The
# source is declared as its own map projection on the working datum
# (datum.projected_crs_on_working_datum), so going from one to the other is
# a change of projection and nothing else: no datum operation exists between
# them for PROJ or GDAL to choose. Left to themselves they do choose one:
# from the files' own EPSG:3365, NAD83(HARN), GDAL moves everything 0.15 m
# west and 0.89 m north on the way to Web Mercator.
#
# Everything that decides where a pixel lands is here twice, on purpose: once
# through GDAL's warper (cut_tile) and once without it (sample_tile_direct:
# the Mercator formulas, datum.from_lonlat and a bilinear lookup).
# registration_shift measures the one against the other.

TILE_PX = 256
# Web Mercator treats the Earth as a sphere of this radius
MERCATOR_RADIUS_M = 6378137.0

# Source pixels read around a tile's footprint. The resampling kernel reaches
# ceil(3 / 0.66) = 5 source pixels for Lanczos at this job's 1.5x reduction;
# 16 leaves room for the search in registration_shift as well.
SOURCE_MARGIN_PX = 16

# Resampling from 0.152 m source pixels to 0.229 m tile pixels (a 1.5x
# reduction): GDAL's Lanczos kernel, which GDAL widens by the reduction ratio
# so it is also the anti-aliasing filter. A tile can carry detail up to 0.33
# cycles per source pixel. Measured with sine gratings at this geometry,
# Lanczos keeps 94 % of the contrast at 0.25 (cubic: 80 %, bilinear: 62 %) and
# 79 % at 0.30 (66 %, 50 %). No finite filter cuts off sharply: just above
# the tile's limit, at 0.36, it still passes 52 % (cubic 47 %, bilinear
# 35 %), falling to 6 % at the source's own limit of 0.5 (cubic and bilinear
# 12 %, averaging 25 %). The price of the sharpness is overshoot at a perfect
# step edge (9 % of the step; cubic 5 %); none is visible in these
# photographs.
RESAMPLING = "lanczos"

# Tiles are stored as 4:4:4 JPEG at this quality
JPEG_QUALITY = 95

US_SURVEY_FOOT_M = 1200.0 / 3937.0

# Rec. 601 luma weights, the "luminance" of the tone statistics and of the
# registration check
_LUMA = (0.299, 0.587, 0.114)


def tile_pixel_size(z: int) -> float:
    """Web Mercator metres per tile pixel at zoom z: 0.2986 at zoom 19. On
    the ground that is times cos(latitude), about 0.229 m at 40 degrees
    north."""
    return 2.0 * math.pi * MERCATOR_RADIUS_M / (TILE_PX * 2**z)


def tile_affine(x: int, y: int, z: int) -> tuple[float, float, float, float, float, float]:
    """The pixel grid of tile (x, y) in EPSG:3857 as (a, b, c, d, e, f):
    easting = a * col + c, northing = e * row + f (b = d = 0). Pixel
    coordinates are continuous: (0, 0) is the tile's top-left corner,
    (256, 256) its bottom-right corner, and pixel (i, j) has its centre at
    (i + 0.5, j + 0.5). The order is GDAL's and affine.Affine's."""
    size = tile_pixel_size(z)
    half = math.pi * MERCATOR_RADIUS_M
    return (size, 0.0, -half + x * TILE_PX * size, 0.0, -size, half - y * TILE_PX * size)


def tile_pixel_lonlat(x: int, y: int, z: int, cols, rows):
    """(lon, lat) in degrees of continuous pixel coordinates in tile (x, y)
    (see tile_affine), as arrays shaped like the inputs. The inverse of
    lon_to_tile_x / lat_to_tile_y, written out separately so the
    registration check does not depend on the code it checks."""
    a, _, c, _, e, f = tile_affine(x, y, z)
    easting = c + a * np.asarray(cols, dtype=float)
    northing = f + e * np.asarray(rows, dtype=float)
    lon = np.degrees(easting / MERCATOR_RADIUS_M)
    lat = np.degrees(np.arctan(np.sinh(northing / MERCATOR_RADIUS_M)))
    return lon, lat


# ---------------------------------------------------------------- PEMA tiles
#
# PEMA Orthoimagery Cycle 2 (Pennsylvania Emergency Management Agency,
# 2020-2021), South zone: JPEG 2000 files of 10,000 x 10,000 US survey feet
# at 0.5 ft per pixel in NAD83(HARN) / Pennsylvania South (ftUS). A file is
# named after its north and west edges: "23002620PAS" has its top edge at
# northing 230,000 ft ("2300" hundreds of feet) and its left edge at easting
# 2,620,000 ft ("2620" thousands of feet).

PEMA_CRS = "EPSG:3365"
PEMA_TILE_FT = 10_000
PEMA_PIXEL_FT = 0.5
PEMA_TILE_PX = 20_000
# Where PASDA keeps the Cycle 2 JPEG 2000 zips. Download addresses come from
# PASDA's tile index, which is downloaded data: one that points anywhere else
# is refused.
PEMA_DOWNLOAD_HOST = "www.pasda.psu.edu"
PEMA_DOWNLOAD_PATH = "/download/pema/pema_imagery/cycle2/JP2/"

_PEMA_ID = re.compile(r"^(\d{4})(\d{4})PAS$")


def pema_tile_bounds(tile_id: str) -> tuple[int, int, int, int]:
    """(west, south, east, north) of a PEMA South-zone tile in EPSG:3365
    feet, from its name alone."""
    m = _PEMA_ID.match(str(tile_id))
    if not m:
        raise ValueError(f"not a PEMA South-zone tile id: {tile_id!r}")
    north, west = int(m.group(1)) * 100, int(m.group(2)) * 1000
    if north % PEMA_TILE_FT or west % PEMA_TILE_FT:
        raise ValueError(f"PEMA tile id {tile_id!r} is not on the {PEMA_TILE_FT:,} ft grid")
    return west, north - PEMA_TILE_FT, west + PEMA_TILE_FT, north


def pema_tile_id(west_ft: int, north_ft: int) -> str:
    """The name of the PEMA South-zone tile with these west and north edges
    (EPSG:3365 feet, multiples of 10,000)."""
    west, north = int(west_ft), int(north_ft)
    if west != west_ft or north != north_ft or west % PEMA_TILE_FT or north % PEMA_TILE_FT:
        raise ValueError(f"PEMA tiles start at multiples of {PEMA_TILE_FT:,} ft, not ({west_ft}, {north_ft})")
    if not (0 <= west < 10_000_000 and 0 < north < 1_000_000):
        raise ValueError(f"({west_ft}, {north_ft}) is outside what a PEMA tile name can express")
    return f"{north // 100:04d}{west // 1000:04d}PAS"


def pema_stem(tile_id: str) -> str:
    """The stem "<id>_PEMA_2021": Cycle 2 names a tile's zip, its JPEG 2000
    file and that file's sidecars with it."""
    pema_tile_bounds(tile_id)  # a well-formed id, or ValueError
    return f"{tile_id}_PEMA_2021"


def _source_pixels(lon, lat, transform, source_crs):
    """Working-frame lon/lat -> continuous (col, row) on the north-up source
    grid `transform`: map projection only (datum.from_lonlat)."""
    a, b, c, d, e, f = transform[:6]
    if b or d:
        raise ValueError("the source grid must be north-up (no rotation terms)")
    easting, northing = datum.from_lonlat(lon, lat, source_crs)
    return (easting - c) / a, (northing - f) / e


def window_transform(transform, col: float, row: float) -> tuple:
    """The grid `transform` with its origin moved to pixel (col, row): the
    grid of a window read from there."""
    a, b, c, d, e, f = transform[:6]
    return (a, b, c + a * col + b * row, d, e, f + d * col + e * row)


def tile_source_window(x: int, y: int, z: int, transform, margin_px: int = SOURCE_MARGIN_PX,
                       source_crs=PEMA_CRS) -> tuple[int, int, int, int]:
    """(col, row, width, height): the window of the source grid `transform`
    that tile (x, y) is cut from, its footprint plus `margin_px` source
    pixels on every side for the resampling kernel. It depends on the tile
    and the grid only, so a tile is always cut from the same source pixels
    however the work is batched. The window may reach outside the source."""
    lon, lat = tile_pixel_lonlat(x, y, z, [0, TILE_PX, TILE_PX, 0], [0, 0, TILE_PX, TILE_PX])
    cols, rows = _source_pixels(lon, lat, transform, source_crs)
    col0, col1 = math.floor(cols.min()) - margin_px, math.ceil(cols.max()) + margin_px
    row0, row1 = math.floor(rows.min()) - margin_px, math.ceil(rows.max()) + margin_px
    return col0, row0, col1 - col0, row1 - row0


def pema_tiles_needed(tiles, z: int, margin_px: int = SOURCE_MARGIN_PX) -> list[str]:
    """Ids of the PEMA tiles that hold a source pixel some map tile in
    `tiles` ((x, y) pairs at zoom z) is cut from, by the naming rule alone.
    A map tile can need two PEMA tiles, or four where their corners meet."""
    # the PEMA pixel grid, anchored at the State Plane origin
    grid = (PEMA_PIXEL_FT, 0.0, 0.0, 0.0, -PEMA_PIXEL_FT, 0.0)
    ids = set()
    for x, y in tiles:
        col, row, width, height = tile_source_window(x, y, z, grid, margin_px)
        west, east = col * PEMA_PIXEL_FT, (col + width) * PEMA_PIXEL_FT
        north, south = -row * PEMA_PIXEL_FT, -(row + height) * PEMA_PIXEL_FT
        for i in range(math.floor(west / PEMA_TILE_FT), math.ceil(east / PEMA_TILE_FT)):
            for j in range(math.floor(south / PEMA_TILE_FT), math.ceil(north / PEMA_TILE_FT)):
                ids.add(pema_tile_id(i * PEMA_TILE_FT, (j + 1) * PEMA_TILE_FT))
    return sorted(ids)


def _property(feature: dict, name: str):
    props = feature.get("properties") or {}
    return next((v for k, v in props.items() if k.lower() == name.lower()), None)


def check_pema_url(url, tile_id: str) -> str:
    """The download address of a PEMA tile's JPEG 2000 zip, returned if it
    is what it should be: https on PASDA's download host, under the Cycle 2
    JP2 folder, and named after the tile. Anything else raises ValueError.
    The address comes out of a downloaded index, so it is checked before it
    is followed."""
    parts = urlsplit(str(url))
    name = pema_stem(tile_id) + ".zip"
    path = parts.path
    ok = (parts.scheme == "https" and parts.netloc == PEMA_DOWNLOAD_HOST and not parts.query and not parts.fragment
          and path.startswith(PEMA_DOWNLOAD_PATH) and path.endswith("/" + name)
          and ".." not in path and re.fullmatch(r"[A-Za-z0-9_./-]+", path) is not None)
    if not ok:
        raise ValueError(f"tile {tile_id}: unexpected download address {url!r}")
    return str(url)


def pema_sources(index_features, needed, tolerance_ft: float = 0.5) -> dict[str, str]:
    """{tile id: zip URL} for the `needed` tile ids, taken from PASDA's
    tile index after checking the index against the naming rule.

    `index_features` are GeoJSON features with TILEID, JP2_URL and a polygon
    in working-frame lon/lat (sources.fetch_features with out_sr=3365). Every
    indexed South-zone tile must sit where its name says, within
    `tolerance_ft` (one source pixel), and every needed tile must be indexed
    exactly once with an address check_pema_url accepts. Otherwise
    ValueError: the rule and the index disagree, and a wrong guess here
    would put imagery in the wrong place."""
    found: dict[str, str] = {}
    for feature in index_features:
        tile_id = _property(feature, "TILEID")
        if not _PEMA_ID.match(str(tile_id)):
            continue  # another zone's tile (…PAN) or a malformed row: never used
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Polygon":
            raise ValueError(f"tile index: {tile_id} has no simple polygon")
        ring = np.asarray(geometry["coordinates"][0], dtype=float)
        easting, northing = datum.from_lonlat(ring[:, 0], ring[:, 1], PEMA_CRS)
        indexed = (easting.min(), northing.min(), easting.max(), northing.max())
        named = pema_tile_bounds(tile_id)
        if max(abs(a - b) for a, b in zip(indexed, named)) > tolerance_ft:
            raise ValueError(f"tile index: {tile_id} is drawn at {[round(float(v), 2) for v in indexed]} ft, "
                             f"its name says {list(named)}")
        if tile_id in found:
            raise ValueError(f"tile index: {tile_id} is listed twice")
        found[tile_id] = _property(feature, "JP2_URL")
    missing = [t for t in needed if t not in found]
    if missing:
        raise ValueError(f"tile index: no entry for {missing}, which the naming rule says this area needs")
    return {t: check_pema_url(found[t], t) for t in needed}


def extract_members(zip_path, dest_dir, wanted: dict[str, int], required=()) -> tuple[dict, list[str]]:
    """Extract named files from a downloaded zip into `dest_dir`, a new
    directory. Returns ({name: {"bytes": n, "sha256": hex}}, [names of the
    members left in the zip]).

    `wanted` maps each file name to take to the largest size it may have;
    `required` names must be present. A member is taken if the last part of
    its name is in `wanted`; it is written under that plain name, so nothing
    is ever written outside `dest_dir`. Each member is copied in pieces and
    counted (the size in a zip's directory can lie), into a sibling staging
    folder that is renamed to `dest_dir` at the end, so `dest_dir` never
    holds half an archive.

    The archive is refused as a whole (ValueError, nothing kept) if any
    member has an absolute path or a ".." part, if a wanted member is a
    link, is larger than allowed or appears twice, or if a required one is
    absent: it is then not the archive this was written for."""
    zip_path, dest_dir = Path(zip_path), Path(dest_dir)
    if dest_dir.exists():
        raise FileExistsError(f"{dest_dir} exists; archives are extracted into a new directory")
    staging = dest_dir.with_name(dest_dir.name + ".extracting")
    if staging.exists():
        shutil.rmtree(staging)  # left by an interrupted run of this function
    staging.mkdir(parents=True)
    extracted: dict[str, dict] = {}
    others: list[str] = []
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for info in archive.infolist():
                name = info.filename
                parts = [p for p in re.split(r"[/\\]", name) if p]
                if name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name) or ".." in parts:
                    raise ValueError(f"{zip_path.name}: member {name!r} has an absolute or parent path")
                if info.is_dir():
                    continue
                base = PurePosixPath(name.replace("\\", "/")).name
                if base not in wanted:
                    others.append(name)
                    continue
                if base in extracted:
                    raise ValueError(f"{zip_path.name}: {base} appears twice")
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"{zip_path.name}: {name!r} is a link")
                limit = int(wanted[base])
                if info.file_size > limit:
                    raise ValueError(f"{zip_path.name}: {name!r} is {info.file_size:,} bytes, "
                                     f"over the {limit:,} allowed")
                digest, size = hashlib.sha256(), 0
                with archive.open(info) as src, open(staging / base, "wb") as dst:
                    while True:
                        block = src.read(1 << 20)
                        if not block:
                            break
                        size += len(block)
                        if size > limit:
                            raise ValueError(f"{zip_path.name}: {name!r} unpacks to more than the "
                                             f"{limit:,} bytes allowed")
                        digest.update(block)
                        dst.write(block)
                extracted[base] = {"bytes": size, "sha256": digest.hexdigest()}
        absent = [n for n in required if n not in extracted]
        if absent:
            raise ValueError(f"{zip_path.name}: no {absent} inside")
        os.replace(staging, dest_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return extracted, others


# ---------------------------------------------------------------- the source as one grid


class SourcePart(NamedTuple):
    """One source raster placed on a mosaic's pixel grid. read(col, row,
    width, height), in the part's own pixel coordinates, returns its first
    three bands as a (3, height, width) uint8 array."""

    name: str
    col: int
    row: int
    width: int
    height: int
    read: Callable


class SourceMosaic:
    """Several source rasters that share one pixel grid, read as one.

    PEMA's files are cut from one mosaic on one 0.5 ft grid, so pasting
    their pixels side by side restores it exactly. A map tile that straddles
    two files (or four) is resampled from pixels of all of them, the kernel
    included, and no seam can form.

    `transform` is the grid's (a, b, c, d, e, f) in the source CRS (north-up:
    b = d = 0); parts must not overlap."""

    def __init__(self, transform, parts):
        self.transform = tuple(float(v) for v in transform[:6])
        if self.transform[1] or self.transform[3]:
            raise ValueError("the source grid must be north-up (no rotation terms)")
        self.parts = [SourcePart(*p) for p in parts]
        for i, p in enumerate(self.parts):
            for q in self.parts[i + 1:]:
                if (min(p.col + p.width, q.col + q.width) > max(p.col, q.col)
                        and min(p.row + p.height, q.row + q.height) > max(p.row, q.row)):
                    raise ValueError(f"source parts {p.name} and {q.name} overlap")

    def _overlaps(self, col, row, width, height):
        for p in self.parts:
            c0, c1 = max(col, p.col), min(col + width, p.col + p.width)
            r0, r1 = max(row, p.row), min(row + height, p.row + p.height)
            if c0 < c1 and r0 < r1:
                yield p, c0, r0, c1, r1

    def touching(self, col: int, row: int, width: int, height: int) -> list[str]:
        """Names of the parts the window takes pixels from, sorted."""
        return sorted(p.name for p, *_ in self._overlaps(col, row, width, height))

    def covers(self, col: int, row: int, width: int, height: int) -> bool:
        """Is every pixel of the window inside some part?"""
        area = sum((c1 - c0) * (r1 - r0) for _, c0, r0, c1, r1 in self._overlaps(col, row, width, height))
        return area == width * height

    def read(self, col: int, row: int, width: int, height: int) -> np.ndarray:
        """The window as a (3, height, width) uint8 array; zero where no
        part has pixels (ask covers() first)."""
        out = np.zeros((3, height, width), np.uint8)
        for p, c0, r0, c1, r1 in self._overlaps(col, row, width, height):
            block = p.read(c0 - p.col, r0 - p.row, c1 - c0, r1 - r0)
            out[:, r0 - row:r1 - row, c0 - col:c1 - col] = np.asarray(block)[:3]
        return out


def open_pema_jp2(path, tile_id: str):
    """Open one PEMA JPEG 2000 file with rasterio and check that it is where
    its name says. Returns the open dataset (the caller closes it).

    The georeference is the one inside the file (its GeoJP2 box): sidecar
    files next to it are not consulted, so nothing but the file itself and
    its name decide where its pixels go. The name fixes the grid (its edges
    by pema_tile_bounds, 0.5 ft pixels, 20,000 x 20,000 of them); the file
    must state exactly that grid, in a CRS whose projection is EPSG:3365's,
    and hold at least three 8-bit bands. Otherwise ValueError."""
    import rasterio

    # PAM is the ".aux.xml" sidecar mechanism; INTERNAL = the file's own boxes
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_GEOREF_SOURCES="INTERNAL"):
        ds = rasterio.open(path)
    try:
        west, south, east, north = pema_tile_bounds(tile_id)
        expected = (PEMA_PIXEL_FT, 0.0, float(west), 0.0, -PEMA_PIXEL_FT, float(north))
        stated = tuple(ds.transform)[:6]
        if max(abs(a - b) for a, b in zip(stated, expected)) > 1e-6:
            raise ValueError(f"{Path(path).name}: the file's georeference is {stated}, its name says {expected}")
        if (ds.width, ds.height) != (PEMA_TILE_PX, PEMA_TILE_PX):
            raise ValueError(f"{Path(path).name}: {ds.width} x {ds.height} px, "
                             f"expected {PEMA_TILE_PX} x {PEMA_TILE_PX}")
        if ds.count < 3 or any(t != "uint8" for t in ds.dtypes[:3]):
            raise ValueError(f"{Path(path).name}: expected at least three 8-bit bands, found {ds.count} of {ds.dtypes}")
        if ds.crs is None:
            raise ValueError(f"{Path(path).name}: the file states no CRS")
        # Same projection as EPSG:3365? Compare where the tile's corners land
        # (the datum label does not matter: only the projection is used)
        xs, ys = [west, east, east, west], [south, south, north, north]
        lon_a, lat_a = datum.to_lonlat(xs, ys, ds.crs.to_wkt())
        lon_b, lat_b = datum.to_lonlat(xs, ys, PEMA_CRS)
        if max(np.abs(lon_a - lon_b).max(), np.abs(lat_a - lat_b).max()) > 1e-9:  # 0.1 mm
            raise ValueError(f"{Path(path).name}: the file's CRS ({ds.crs.to_string()[:80]}) "
                             f"is not {PEMA_CRS}'s projection")
    except BaseException:
        ds.close()
        raise
    return ds


def pema_mosaic(datasets: dict) -> SourceMosaic:
    """The opened PEMA files ({tile id: rasterio dataset}, from
    open_pema_jp2) as one SourceMosaic. Its grid starts at the north-west
    corner of the north-west-most file."""
    from rasterio.windows import Window

    bounds = {tile_id: pema_tile_bounds(tile_id) for tile_id in datasets}
    west0 = min(b[0] for b in bounds.values())
    north0 = max(b[3] for b in bounds.values())

    def reader(ds):
        return lambda col, row, width, height: ds.read([1, 2, 3], window=Window(col, row, width, height))

    parts = [SourcePart(tile_id, round((bounds[tile_id][0] - west0) / PEMA_PIXEL_FT),
                        round((north0 - bounds[tile_id][3]) / PEMA_PIXEL_FT), PEMA_TILE_PX, PEMA_TILE_PX, reader(ds))
             for tile_id, ds in sorted(datasets.items())]
    return SourceMosaic((PEMA_PIXEL_FT, 0.0, float(west0), 0.0, -PEMA_PIXEL_FT, float(north0)), parts)


# ---------------------------------------------------------------- cutting


@lru_cache(maxsize=8)
def _warp_crs(source_crs):
    """(source, target) as rasterio CRS objects: the source's projection on
    the working datum, and Web Mercator. Both are on WGS84, so there is no
    datum operation between them."""
    from rasterio.crs import CRS

    return CRS.from_wkt(datum.projected_crs_on_working_datum(source_crs).to_wkt()), CRS.from_epsg(3857)


def _tile_scale(x, y, z, transform, source_crs):
    """Tile pixels per source pixel along the tile's x and y axes, at its
    centre (0.665 and 0.667 for PEMA at Media's latitude). Only the grid's
    pixel size is used, not its origin, so the same tile gets the same
    numbers from any window of the same source."""
    a, b, _, d, e, _ = transform[:6]
    lon, lat = tile_pixel_lonlat(x, y, z, [128.0, 129.0, 128.0], [128.0, 128.0, 129.0])
    cols, rows = _source_pixels(lon, lat, (a, b, 0.0, d, e, 0.0), source_crs)
    return (1.0 / math.hypot(cols[1] - cols[0], rows[1] - rows[0]),
            1.0 / math.hypot(cols[2] - cols[0], rows[2] - rows[0]))


def cut_tile(rgb, transform, x: int, y: int, z: int, resampling: str = RESAMPLING, source_crs=PEMA_CRS) -> np.ndarray:
    """Tile (x, y) as a (256, 256, 3) uint8 array, resampled from source
    pixels.

    `rgb` is a (3, H, W) uint8 array on the grid `transform` (a, b, c, d, e,
    f) in `source_crs`. It must hold the tile's whole tile_source_window and
    may hold more: the window is cropped out first, so the result is the
    same, byte for byte, whatever larger array the window arrives in.
    The warp is GDAL's (rasterio.warp.reproject) with three things pinned:

    - the CRS pair of _warp_crs: a projection change, no datum operation;
    - tolerance 0: every pixel centre is transformed exactly, instead of
      GDAL's default interpolation of the transformation to 1/8 pixel;
    - the kernel's scale (XSCALE, YSCALE), computed here at the tile's
      centre. GDAL otherwise derives it from the shape of each chunk it
      happens to process, and the same tile would come out differently in a
      different batch.

    No tone or colour change: the values are the kernel's weighted means of
    the source values, rounded."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"expected a (3, H, W) uint8 array, got {rgb.dtype} {rgb.shape}")
    col, row, width, height = tile_source_window(x, y, z, transform, source_crs=source_crs)
    if col < 0 or row < 0 or col + width > rgb.shape[2] or row + height > rgb.shape[1]:
        raise ValueError(f"the source array does not cover tile {z}/{x}/{y} and its margin")
    return _warp(rgb[:, row:row + height, col:col + width], window_transform(transform, col, row), x, y, z,
                 _tile_scale(x, y, z, transform, source_crs), resampling, source_crs)


def _warp(window, grid, x, y, z, scale, resampling, source_crs) -> np.ndarray:
    """cut_tile's warp: `window` is the tile's source window, already
    cropped, on the grid `grid`; `scale` is _tile_scale's pair.

    The source goes in as an array, never as a band of an open dataset:
    rasterio ignores `src_crs` for a band and warps from the file's own CRS,
    which for these files brings back the datum shift this module exists to
    avoid (0.15 m west, 0.89 m north; measured with rasterio 1.5.2)."""
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    src_crs, dst_crs = _warp_crs(source_crs)
    out = np.zeros((3, TILE_PX, TILE_PX), np.uint8)
    reproject(source=np.ascontiguousarray(window), destination=out, src_transform=Affine(*grid[:6]),
              src_crs=src_crs, dst_transform=Affine(*tile_affine(x, y, z)), dst_crs=dst_crs,
              resampling=Resampling[resampling], tolerance=0.0, num_threads=1, XSCALE=scale[0], YSCALE=scale[1])
    return np.ascontiguousarray(out.transpose(1, 2, 0))


def save_tile(path, rgb, quality: int = JPEG_QUALITY) -> None:
    """Write a (256, 256, 3) uint8 array as an RGB JPEG without chroma
    subsampling, under a temporary name first: a tile that exists is never
    cut again, so it must never be a truncated one."""
    from PIL import Image

    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    Image.fromarray(np.ascontiguousarray(rgb)).save(tmp, format="JPEG", quality=quality, subsampling=0, optimize=True)
    os.replace(tmp, path)


def cut_tiles(mosaic: SourceMosaic, tiles, z: int, out_dir, *, resampling: str = RESAMPLING,
              quality: int = JPEG_QUALITY, block: int = 8, source_crs=PEMA_CRS, report=None) -> dict:
    """Cut every tile in `tiles` ((x, y) pairs at zoom z) that is not on disk
    yet into `out_dir` as <y>_<x>.jpg. Returns {"written": n, "existing": n,
    "without_coverage": n}.

    A tile that exists is left alone: raw files are immutable, and the tiles
    of one service are shared by every area that uses it. A tile whose
    source window is not entirely inside the source gets no image but an
    empty <y>_<x>.none marker, the original pipeline's sign for "no imagery
    here" (the scene build fills it with grey and the repaint clears it).

    The source is read in blocks of `block` x `block` tiles to keep memory
    small and decode each part of the files only a few times; a tile's
    pixels do not depend on the blocking (see cut_tile)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"written": 0, "existing": 0, "without_coverage": 0}
    blocks: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in tiles:
        if (out_dir / f"{y}_{x}.jpg").exists():
            counts["existing"] += 1
        elif (out_dir / f"{y}_{x}.none").exists():
            counts["without_coverage"] += 1
        else:
            blocks.setdefault((x // block, y // block), []).append((x, y))
    for key in sorted(blocks):
        windows = {t: tile_source_window(t[0], t[1], z, mosaic.transform, source_crs=source_crs) for t in blocks[key]}
        covered = {t: w for t, w in windows.items() if mosaic.covers(*w)}
        for x, y in sorted(set(windows) - set(covered)):
            (out_dir / f"{y}_{x}.none").touch()
            counts["without_coverage"] += 1
        if covered:
            col0 = min(w[0] for w in covered.values())
            row0 = min(w[1] for w in covered.values())
            col1 = max(w[0] + w[2] for w in covered.values())
            row1 = max(w[1] + w[3] for w in covered.values())
            pixels = mosaic.read(col0, row0, col1 - col0, row1 - row0)
            for (x, y), (col, row, width, height) in sorted(covered.items()):
                # The window and the kernel scale are worked out on the
                # mosaic's own grid, never on this block's, so the warp gets
                # the same numbers whichever block a tile falls in
                window = pixels[:, row - row0:row - row0 + height, col - col0:col - col0 + width]
                scale = _tile_scale(x, y, z, mosaic.transform, source_crs)
                grid = window_transform(mosaic.transform, col, row)
                tile = _warp(window, grid, x, y, z, scale, resampling, source_crs)
                save_tile(out_dir / f"{y}_{x}.jpg", tile, quality)
                counts["written"] += 1
        if report:
            report(counts)
    return counts


# ---------------------------------------------------------------- checking


def _bilinear(image, cols, rows):
    """Values of `image` ((H, W) or (bands, H, W)) at continuous pixel
    coordinates (pixel centres at +0.5), by bilinear interpolation between
    the four nearest centres. A point outside the centres raises."""
    u, v = np.asarray(cols, dtype=float) - 0.5, np.asarray(rows, dtype=float) - 0.5
    i, j = np.floor(u).astype(np.intp), np.floor(v).astype(np.intp)
    height, width = image.shape[-2:]
    if i.min() < 0 or j.min() < 0 or i.max() > width - 2 or j.max() > height - 2:
        raise ValueError("sample point outside the source array")
    fu, fv = u - i, v - j
    return (image[..., j, i] * ((1 - fu) * (1 - fv)) + image[..., j, i + 1] * (fu * (1 - fv))
            + image[..., j + 1, i] * ((1 - fu) * fv) + image[..., j + 1, i + 1] * (fu * fv))


def _sample_positions(x, y, z, transform, supersample, source_crs):
    """Source pixel coordinates of supersample x supersample points spread
    evenly over each of the tile's pixels: [(cols, rows), ...], each
    256 x 256."""
    rows, cols = np.meshgrid(np.arange(TILE_PX, dtype=float), np.arange(TILE_PX, dtype=float), indexing="ij")
    steps = (np.arange(supersample) + 0.5) / supersample
    positions = []
    for dv in steps:
        for du in steps:
            lon, lat = tile_pixel_lonlat(x, y, z, cols + du, rows + dv)
            positions.append(_source_pixels(lon, lat, transform, source_crs))
    return positions


def sample_tile_direct(rgb, transform, x: int, y: int, z: int, offset_px=(0.0, 0.0), supersample: int = 3,
                       source_crs=PEMA_CRS) -> np.ndarray:
    """What tile (x, y) should show, computed without GDAL: a (256, 256, 3)
    float array.

    Each tile pixel is the mean of supersample x supersample points spread
    over it. Each point is located by the Web Mercator formulas
    (tile_pixel_lonlat) and datum.from_lonlat, and read from `rgb` ((3, H,
    W) on the grid `transform`) by bilinear interpolation. With supersample
    = 1 that is the source sampled at the pixel centres; the default
    averages over the pixel, as a tile's 1.5x reduction should.

    `offset_px` = (cols, rows) moves every sampling point by that many
    source pixels; registration_shift uses it to ask "where would the
    source have to be for this to match"."""
    source = np.asarray(rgb, dtype=float)
    total = np.zeros((source.shape[0], TILE_PX, TILE_PX))
    positions = _sample_positions(x, y, z, transform, supersample, source_crs)
    for cols, rows in positions:
        total += _bilinear(source, cols + offset_px[0], rows + offset_px[1])
    return np.ascontiguousarray((total / len(positions)).transpose(1, 2, 0))


def registration_shift(tile, rgb, transform, x: int, y: int, z: int, supersample: int = 3, source_crs=PEMA_CRS) -> dict:
    """How far the content of a cut tile sits from where the direct
    computation puts it.

    `tile` is the (256, 256, 3) image under test (as decoded from disk);
    `rgb` and `transform` are the source pixels around it (its
    tile_source_window, or a wider one). The direct computation
    (sample_tile_direct) is evaluated with its sampling points moved by
    small offsets, and the offset at which it matches the tile best says
    where the tile's content actually comes from. "Best" is the least mean
    squared luminance difference, located by fitting a paraboloid to a
    3 x 3 grid of offsets that is re-centred and halved until its spacing is
    0.03 source pixels. A grid whose best point lies outside it is moved
    there without shrinking, so an error of several pixels is measured too;
    a search that walks off the pixels it was given raises ValueError.

    Returns east_m and north_m, the displacement of the tile's content along
    the source grid's axes (positive east_m: features appear east of where
    they should), shift_m (its length), offset_px (the best sampling offset
    in source columns and rows), the RMS luminance difference in 8-bit
    counts at zero offset (rms_dn) and at the best one (rms_dn_at_best), and
    correlation, between the tile and the direct computation at the best
    offset. A shift only means something if that match is good (0.99 and
    more for a tile cut from these pixels): a tile cut from somewhere else
    altogether still has a "best" offset, with a correlation near zero."""
    weights = np.asarray(_LUMA)
    target = np.asarray(tile, dtype=float) @ weights
    source = np.tensordot(weights, np.asarray(rgb, dtype=float), axes=(0, 0))
    positions = _sample_positions(x, y, z, transform, supersample, source_crs)
    inner = (slice(4, -4), slice(4, -4))

    def direct_at(offset):
        return sum(_bilinear(source, cols + offset[0], rows + offset[1]) for cols, rows in positions) / len(positions)

    def cost(offset):
        diff = (target - direct_at(offset))[inner]
        return float(np.mean(diff * diff))

    centre, step, moves = np.zeros(2), 0.5, 0
    p = np.array([(i, j) for j in (-1, 0, 1) for i in (-1, 0, 1)], dtype=float)
    design = np.column_stack([np.ones(9), p[:, 0], p[:, 1], p[:, 0] ** 2, p[:, 0] * p[:, 1], p[:, 1] ** 2])
    while step >= 0.03 and moves < 40:
        moves += 1
        values = np.array([cost(centre + step * g) for g in p])
        k = np.linalg.lstsq(design, values, rcond=None)[0]
        hessian = np.array([[2 * k[3], k[4]], [k[4], 2 * k[5]]])
        if np.all(np.linalg.eigvalsh(hessian) > 0):
            best = np.linalg.solve(hessian, -k[1:3])  # the bottom of the fitted bowl, in grid steps
        else:
            # no bowl here (flat or a saddle): head for the lowest point tried
            best = 1.01 * p[int(np.argmin(values))]
        if np.abs(best).max() > 1.0:
            # the minimum lies outside the grid: walk towards it at this spacing
            centre = centre + step * np.clip(best, -1.5, 1.5)
        else:
            centre = centre + step * best
            step /= 2
    a, _, _, _, e, _ = transform[:6]
    unit = _source_unit_m(source_crs)
    # the tile shows, at each pixel, the ground `centre` source pixels away
    # from that pixel's true position: its content is displaced the other way
    east_m = -centre[0] * a * unit
    north_m = -centre[1] * e * unit
    matched = direct_at(centre)[inner]
    spread = target[inner].std() * matched.std()
    product = (target[inner] - target[inner].mean()) * (matched - matched.mean())
    correlation = float(np.mean(product) / spread) if spread else 0.0
    return {"east_m": float(east_m), "north_m": float(north_m), "shift_m": float(math.hypot(east_m, north_m)),
            "offset_px": [float(centre[0]), float(centre[1])],
            "rms_dn": math.sqrt(cost(np.zeros(2))), "rms_dn_at_best": math.sqrt(cost(centre)),
            "correlation": correlation}


@lru_cache(maxsize=8)
def _source_unit_m(source_crs) -> float:
    """Metres per unit of the source CRS's axes (0.3048006 for US survey
    feet)."""
    from pyproj import CRS

    return float(CRS.from_user_input(source_crs).axis_info[0].unit_conversion_factor)


def scan_tiles(paths) -> tuple[dict, np.ndarray]:
    """Decode every tile once. Returns ({file name: figures}, histograms).

    The figures per tile are for the blank check and for picking tiles to
    test: luma_mean and luma_std (8-bit Rec. 601 luminance), dark_fraction
    (share of pixels with every channel <= 2), bright_fraction (every
    channel >= 253) and texture (the smaller eigenvalue of the luminance
    gradient's structure tensor per pixel: high only where the tile has
    edges in more than one direction, which is what pins down a shift).
    `histograms` is a (4, 256) int64 array of pixel counts per value: red,
    green, blue, luminance. A file that is not a 256 x 256 image raises."""
    from PIL import Image

    histograms = np.zeros((4, 256), np.int64)
    weights = np.array([299, 587, 114], np.uint32)
    figures = {}
    for path in paths:
        path = Path(path)
        with Image.open(path) as image:
            if image.size != (TILE_PX, TILE_PX):
                raise ValueError(f"{path.name}: {image.size}, not a {TILE_PX} px tile")
            px = np.asarray(image.convert("RGB"))
        luma = ((px.astype(np.uint32) @ weights + 500) // 1000).astype(np.uint8)
        for band in range(3):
            histograms[band] += np.bincount(px[..., band].ravel(), minlength=256)
        histograms[3] += np.bincount(luma.ravel(), minlength=256)
        gy, gx = np.gradient(luma.astype(float))
        tensor = np.array([[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]])
        figures[path.name] = {
            "luma_mean": float(luma.mean()),
            "luma_std": float(luma.std()),
            "dark_fraction": float(np.mean(px.max(axis=2) <= 2)),
            "bright_fraction": float(np.mean(px.min(axis=2) >= 253)),
            "texture": float(np.linalg.eigvalsh(tensor)[0]),
        }
    return figures, histograms


# A tile is called blank when it is nearly one colour, or mostly the black
# or white that fills a source file where it has no photograph
BLANK_LUMA_STD = 2.0
BLANK_FILL_FRACTION = 0.5


def is_blank(figures: dict) -> bool:
    """Is a tile (one entry of scan_tiles) without a photograph in it?"""
    return (figures["luma_std"] < BLANK_LUMA_STD or figures["dark_fraction"] > BLANK_FILL_FRACTION
            or figures["bright_fraction"] > BLANK_FILL_FRACTION)


def tone_statistics(histograms) -> dict:
    """Mean, median and percentiles of red, green, blue and luminance, and
    the histograms themselves, from scan_tiles' counts. Plain measurements
    of the stored tiles for later tone work; nothing here changes a pixel."""
    histograms = np.asarray(histograms, dtype=np.int64)
    values = np.arange(256)

    def summary(counts):
        total = int(counts.sum())
        cumulative = np.cumsum(counts)

        def percentile(q):
            return int(np.searchsorted(cumulative, total * q / 100.0, side="left"))

        return {"mean": round(float((counts * values).sum() / total), 3), "median": percentile(50),
                "percentiles": {str(q): percentile(q) for q in (1, 5, 25, 50, 75, 95, 99)}}

    bands = {name: summary(histograms[i]) for i, name in enumerate(("red", "green", "blue", "luminance"))}
    return {
        "pixel_count": int(histograms[3].sum()),
        "mean_rgb": [bands[n]["mean"] for n in ("red", "green", "blue")],
        "median_rgb": [bands[n]["median"] for n in ("red", "green", "blue")],
        "luminance_mean": bands["luminance"]["mean"],
        "luminance_median": bands["luminance"]["median"],
        "percentiles": {n: bands[n]["percentiles"] for n in bands},
        "luminance_definition": "Rec. 601 luma of the stored 8-bit values: round(0.299 R + 0.587 G + 0.114 B)",
        "luminance_histogram": [int(v) for v in histograms[3]],
        "rgb_histograms": {name: [int(v) for v in histograms[i]] for i, name in enumerate(("red", "green", "blue"))},
    }


def mosaic_thumbnail(tile_dir, tile_range, width: int = 2000, fill=(128, 128, 128)):
    """The tiles of `tile_range` = (x0, x1, y0, y1) pasted together and
    reduced to `width` pixels across, as a PIL image. Tiles that are not on
    disk are `fill` (the grey the scene build uses for them).

    Each tile is first halved a whole number of times (box filter), so tile
    edges stay on pixel edges, then the whole is resized with Lanczos."""
    from PIL import Image

    tile_dir = Path(tile_dir)
    x0, x1, y0, y1 = tile_range
    full = (x1 - x0 + 1) * TILE_PX
    reduce_by = 1
    while full / (reduce_by * 2) >= 2 * width and reduce_by < TILE_PX:
        reduce_by *= 2
    cell = TILE_PX // reduce_by
    canvas = Image.new("RGB", ((x1 - x0 + 1) * cell, (y1 - y0 + 1) * cell), fill)
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            path = tile_dir / f"{y}_{x}.jpg"
            if path.exists():
                with Image.open(path) as tile:
                    tile = tile.convert("RGB")
                    canvas.paste(tile.reduce(reduce_by) if reduce_by > 1 else tile, ((x - x0) * cell, (y - y0) * cell))
    height = max(1, round(canvas.height * width / canvas.width))
    return canvas.resize((width, height), Image.LANCZOS)
