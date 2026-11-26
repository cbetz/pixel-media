"""Building footprints: the Microsoft release files, and the composite the
scene build reads.

No single open source draws Media's buildings well, so the footprint file is
made from three (fetched by scripts/01_fetch_buildings.py, combined by
scripts/01b_merge_footprints.py with the functions here):

- Microsoft GlobalMLBuildingFootprints, release 2026-11-12: the base. Its
  outlines fit the roof edges of the 2024 LiDAR best, but attached houses and
  whole block faces are one polygon, and it misses about one building in
  twelve. CDLA-Permissive-2.0; credit "Building footprints: Microsoft
  GlobalMLBuildingFootprints".
- DVRPC 2015 Impervious Surface, class 'Building': fills in what Microsoft
  lacks (garages, parking decks, the water tanks, missed houses, and the
  parts of large buildings Microsoft drew only half of). DVRPC Data License;
  credit "Building outlines: Delaware Valley Regional Planning Commission
  (DVRPC)".
- OpenStreetMap buildings: never an outline here, only the lines along which
  a base polygon is cut into separate buildings, and the name and use tags.
  ODbL 1.0; credit "(c) OpenStreetMap contributors".

How the composite is made (compose):

1. Microsoft's polygons are moved from true WGS84 into the pipeline's
   working frame (pixelmedia.datum) and are the base. DVRPC's are already in
   that frame.
2. A DVRPC polygon with less than FILL_MAX_COVERED of its area on the base
   is a building Microsoft lacks and is added (minus any overlap). Of the
   others, Microsoft's outline wins, but a solid part that Microsoft leaves
   uncovered (FILL_PIECE_*) is added too: Microsoft draws only part of the
   Baltimore Avenue parking deck and of the Government Center.
3. Where OpenStreetMap draws two or more buildings on one base polygon, the
   polygon is cut along OSM's shared walls (split_polygon). The outer
   outline stays the base polygon's; the units tile it.
4. Polygons under MIN_AREA_M2 are dropped and nothing overlaps.
5. Every feature gets a stable `objectid` (object_ids).

Everything is computed in local metres (projection.LocalFrame) and written
as lon/lat in the working frame.

What the composite does not do: confirm that a building still stands. DVRPC
is 2015 data. Against the December 2024 LiDAR, 42 of the 271 DVRPC
footprints in Media's composite have next to no structure on them (under a
fifth of their area): a third of the fill-in area, half of that one
5,719 m2 building west of the courthouse that has been demolished. The
scene build has the LiDAR and must drop what it does not confirm.

Licence note: with step 3 on, the composite holds data derived from
OpenStreetMap (the cut lines and the osm_* tags) and is then a derivative
database under the ODbL. With "split_with_osm": false it holds none.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from . import datum, imagery, sources
from . import osm as osm_json
from .projection import REPO_ROOT

PROCESSED = REPO_ROOT / "data" / "processed"

# DVRPC's height_estimate is in feet (integer; median 23 for Media, a
# two-storey house)
FT_TO_M = 0.3048

# ---------------------------------------------------------------- parameters
#
# Chosen on Media's data (2,453 Microsoft and 2,476 DVRPC polygons, 1,095
# OSM buildings). The LiDAR figures are from one tile of the 2024 survey
# over central Media (0.6 km2, about 430 buildings), where a "roof" cell is
# one whose lowest return is more than 2 m above the ground.

# Smaller polygons are dropped (Microsoft's smallest is 10 m2, DVRPC's 18.6)
MIN_AREA_M2 = 12.0

# A DVRPC polygon is added whole when less than this share of it lies on the
# base. The shares fall in two groups with almost nothing between: of 2,476
# polygons, 229 are under 0.05 (226 of them at zero), 7 between 0.05 and
# 0.2, and from there the count climbs to its peak at 0.8-0.9. Any value
# from 0.05 to 0.2 adds the same polygons in the LiDAR tile.
FILL_MAX_COVERED = 0.20
# Of the other DVRPC polygons, a part the base does not cover is added when
# it is at least this wide and this large. Against the LiDAR tile the area
# added this way is 86% roof (the whole composite: 90%), and it raises the
# share of roof covered from 74.0% to 76.8%. Parts of 60-100 m2 are only
# half roof (outlines that disagree, not missing buildings), so they are
# left out.
FILL_PIECE_MIN_WIDTH_M = 4.0
FILL_PIECE_MIN_M2 = 100.0

# A cutter (an OSM building) counts on a base polygon when its part there is
# at least this large ...
SPLIT_MIN_PIECE_M2 = 20.0
# ... and is most of the cutter (the building stands on this polygon) or a
# good share of the polygon (a building that straddles two base polygons
# still divides each). A neighbour's outline that merely laps over the edge
# is neither, and never causes a split. In Media 87 of 2,709 base polygons
# are cut: 53 in two (twins), one State Street block face in twenty.
SPLIT_MIN_CUTTER_SHARE = 0.5
SPLIT_MIN_BASE_SHARE = 0.25
# How deep a strip of the base polygon outside a cutter may be and still
# belong to that cutter's unit. OSM's and Microsoft's outlines mostly differ
# by under 2 m, and 3 m cannot swallow a building OSM has not drawn: of its
# 1,029 buildings of 40 m2 or more here, two are narrower than that.
SPLIT_REACH_M = 3.0
# How far a cutter's wall is continued across ground no cutter covers, to
# divide it between the units on either side (Microsoft's outline reaches
# 5 to 6 m behind some of the twins OSM draws)
SPLIT_EXTEND_M = 8.0
# Units smaller or narrower than this are slivers and are divided among
# their neighbours
SPLIT_MIN_UNIT_M2 = 15.0
SPLIT_MIN_WIDTH_M = 2.0
# Ground no cutter covers is a unit of its own when it holds one piece at
# least this wide and this large: the plan of a small house. Anything less
# is a bulge of the base outline behind or beside the buildings OSM draws,
# however long it is. Media has 32 such pieces of 15 m2 or more; 12 pass
# (the courthouse's four light wells, courtyards, and parts of blocks OSM
# has not drawn) and 20 are divided among their neighbours.
SPLIT_MIN_REST_WIDTH_M = 4.0
SPLIT_MIN_REST_M2 = 75.0

DEFAULTS = {
    "min_area_m2": MIN_AREA_M2,
    "fill_max_covered": FILL_MAX_COVERED,
    "fill_piece_min_width_m": FILL_PIECE_MIN_WIDTH_M,
    "fill_piece_min_m2": FILL_PIECE_MIN_M2,
    "split_min_piece_m2": SPLIT_MIN_PIECE_M2,
    "split_min_cutter_share": SPLIT_MIN_CUTTER_SHARE,
    "split_min_base_share": SPLIT_MIN_BASE_SHARE,
    "split_reach_m": SPLIT_REACH_M,
    "split_extend_m": SPLIT_EXTEND_M,
    "split_min_unit_m2": SPLIT_MIN_UNIT_M2,
    "split_min_rest_m2": SPLIT_MIN_REST_M2,
    "split_min_rest_width_m": SPLIT_MIN_REST_WIDTH_M,
    "split_min_width_m": SPLIT_MIN_WIDTH_M,
    "match_min_share": 0.5,
}

# Decimals of a degree in the composite: 1e-10 degree is 0.01 mm. Finer than
# the raw files (8), so that rounding cannot open a gap or an overlap of any
# size between units that share a wall
COORD_DECIMALS = 10

# Areas and lengths below these are numerical noise, not geometry
_EPS_AREA = 1e-6
_EPS_LEN = 1e-9
# A leftover strip joins a cutter only if they share at least this much wall
_MIN_SHARED_M = 0.05
# A wall shorter than this has no reliable direction to continue in
_MIN_EDGE_M = 0.2
# Cuts are drawn this far past the base outline, so that they cross it
# instead of ending a rounding error short of it
_OVERSHOOT_M = 0.01
# Two cutters this close are against each other: mappers who do not share
# nodes between neighbours leave a few decimetres between their outlines
_PARTY_GAP_M = 0.5


def buildings_path(cfg: dict) -> Path:
    """The footprint file the scene build reads for an area: the composite
    data/processed/<area>_buildings.geojson when the config has a
    "footprints" key, else data/raw/<area>_buildings.geojson (a single
    downloaded layer: the original behaviour)."""
    if cfg.get("footprints") is not None and cfg.get("footprints") is not False:
        return PROCESSED / f"{cfg['name']}_buildings.geojson"
    return sources.RAW / f"{cfg['name']}_buildings.geojson"


def parameters(cfg: dict) -> dict:
    """DEFAULTS, with any of its keys overridden by cfg["footprints"]["params"]."""
    given = (cfg.get("footprints") or {}).get("params") or {}
    unknown = sorted(set(given) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown footprints params: {unknown} (known: {sorted(DEFAULTS)})")
    return {**DEFAULTS, **given}


# ---------------------------------------------------------------- Microsoft release files
#
# Microsoft publishes GlobalMLBuildingFootprints as one gzip file of GeoJSON
# lines per region and zoom-9 Bing tile ("quadkey"), listed in a release
# index (dataset-links.csv: Location, QuadKey, Url, Size, UploadDate).

MS_ZOOM = 9
# The index and the tiles are fetched only from these hosts: the index is
# downloaded content, and a URL it names is not followed anywhere else
MS_HOSTS = ("bfppub.blob.core.windows.net", "bfppub.z5.web.core.windows.net")


def quadkey(x: int, y: int, zoom: int) -> str:
    """The Bing Maps quadkey of XYZ tile (x, y) at `zoom`: one base-4 digit
    per zoom level, most significant first, each digit = x bit + 2 * y bit.
    Leading zeros matter ("032010102" is a zoom-9 key)."""
    if not (0 <= x < 2**zoom and 0 <= y < 2**zoom):
        raise ValueError(f"tile ({x}, {y}) is outside zoom {zoom}")
    digits = []
    for level in range(zoom, 0, -1):
        bit = 1 << (level - 1)
        digits.append(str((1 if x & bit else 0) + (2 if y & bit else 0)))
    return "".join(digits)


def quadkeys_for(region, zoom: int = MS_ZOOM, margin_deg: float = 0.0) -> list[str]:
    """Quadkeys of the tiles at `zoom` that intersect `region` (a shapely
    lon/lat geometry) grown by `margin_deg`, sorted.

    The margin is there because each building is filed under one tile only:
    a building that reaches into the region from the far side of a tile edge
    is in the neighbouring tile's file."""
    from shapely.geometry import box

    grown = region.buffer(margin_deg) if margin_deg else region
    west, south, east, north = grown.bounds
    n = 2**zoom
    x0, x1 = int(imagery.lon_to_tile_x(west, zoom)), int(imagery.lon_to_tile_x(east, zoom))
    y0, y1 = int(imagery.lat_to_tile_y(north, zoom)), int(imagery.lat_to_tile_y(south, zoom))
    keys = []
    for y in range(max(y0, 0), min(y1, n - 1) + 1):
        for x in range(max(x0, 0), min(x1, n - 1) + 1):
            if grown.intersects(box(*imagery.tile_bounds(x, y, zoom))):
                keys.append(quadkey(x, y, zoom))
    return sorted(keys)


def index_rows(csv_text: str, quadkeys, location: str) -> list[dict]:
    """The rows of a release index (dataset-links.csv) for `location` and the
    wanted quadkeys, sorted by quadkey: [{"quadkey", "url", "size",
    "upload_date"}].

    The same quadkey is listed under several locations where regions meet
    (4,124 of them in release 2026-11-12), so the location is part of the
    key. A quadkey without a row has no buildings for that location and is
    simply absent from the result. A URL that is not https on one of
    MS_HOSTS raises ValueError."""
    wanted = set(quadkeys)
    rows = []
    for row in csv.DictReader(io.StringIO(csv_text)):
        if row.get("Location") != location or row.get("QuadKey") not in wanted:
            continue
        url = (row.get("Url") or "").strip()
        parts = urlparse(url)
        if parts.scheme != "https" or parts.hostname not in MS_HOSTS:
            raise ValueError(f"release index names an unexpected URL for {row['QuadKey']}: {url!r}")
        rows.append({"quadkey": row["QuadKey"], "url": url, "size": row.get("Size"),
                     "upload_date": row.get("UploadDate")})
    keys = [r["quadkey"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"release index lists a quadkey twice for {location}: {sorted(keys)}")
    return sorted(rows, key=lambda r: r["quadkey"])


def lines_intersecting(lines, region, chunk: int = 50_000):
    """Filter GeoJSON lines (one Feature per line, as in the Microsoft
    files) to those whose geometry intersects `region` (shapely, lon/lat).

    Returns (kept, stats): `kept` holds the matching lines exactly as they
    were read, minus the line ending, in input order; stats = {"lines",
    "unreadable"} counts the non-blank lines and those that are not a
    readable GeoJSON geometry (they are left out). Geometries are parsed in
    chunks in C (shapely.from_geojson), so a 500,000-line file takes a few
    seconds and never sits in memory as Python objects."""
    west, south, east, north = region.bounds
    shapely.prepare(region)
    kept, stats = [], {"lines": 0, "unreadable": 0}

    def flush(batch):
        geoms = shapely.from_geojson(batch, on_invalid="ignore")
        stats["unreadable"] += int(shapely.is_missing(geoms).sum())
        b = shapely.bounds(geoms)  # NaN for a missing or empty geometry: the comparison is then False
        near = (b[:, 2] >= west) & (b[:, 0] <= east) & (b[:, 3] >= south) & (b[:, 1] <= north)
        for i in np.flatnonzero(near):
            g = geoms[i]
            if not shapely.is_valid(g):
                g = shapely.make_valid(g)
            if region.intersects(g):
                kept.append(batch[i])

    batch = []
    for line in lines:
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        stats["lines"] += 1
        batch.append(line)
        if len(batch) >= chunk:
            flush(batch)
            batch = []
    if batch:
        flush(batch)
    return kept, stats


# ---------------------------------------------------------------- footprints and cutters


@dataclass(frozen=True)
class Cutter:
    """A polygon of the layer a base polygon is cut along: an OSM building
    now; a parcel would do as well. `geom` is a valid shapely Polygon or
    MultiPolygon in local metres."""

    key: str
    geom: object
    tags: dict


@dataclass(frozen=True)
class Footprint:
    """One building outline on its way into the composite. `geom` is a valid
    shapely Polygon in local metres.

    source, src_id   where the outline is from: "microsoft" and
                     microsoft_id(geometry), or "dvrpc" and the layer's
                     objectid (as text)
    part             0 while the source polygon is in one piece; 1, 2... for
                     the pieces left after overlaps were removed, largest first
    unit             "" unless the polygon was cut: then the key of the
                     cutter this unit follows ("way/123"), or "rest1"... for
                     the ground no cutter covers
    height_m         the source's own height attribute, in metres
    cutter           the cutter matched to this footprint, if any (for tags)
    """

    geom: object
    source: str
    src_id: str
    height_m: float | None = None
    part: int = 0
    unit: str = ""
    cutter: Cutter | None = None

    @property
    def key(self) -> str:
        """What the objectid is derived from: unique within a composite."""
        return f"{self.source}:{self.src_id}:{self.part}:{self.unit}"


def _natural(text: str):
    """Sort key that puts "9" before "10" (and is a plain text sort for
    strings of one length, such as the Microsoft ids)."""
    return (len(text), text)


def _polygons(geom) -> list:
    """The polygons of any geometry (a polygon, a multipolygon, or the
    collection make_valid returns for a self-crossing outline), repaired if
    invalid; lines, points and empty parts are left out."""
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return [p for p in shapely.get_parts(geom).tolist()
            if p.geom_type == "Polygon" and not p.is_empty and p.area > 0.0]


def local_geometry(geom, frame, shift_m=None):
    """A lon/lat shapely geometry in the frame's local metres. `shift_m`
    (east, north) first moves a true-WGS84 geometry into the working frame
    (datum.shift_geometry)."""
    if shift_m is not None:
        geom = datum.shift_geometry(geom, shift_m)
    return shapely.transform(geom, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))


def lonlat_geometry(geom, frame):
    """The inverse of local_geometry (without a shift)."""
    return shapely.transform(geom, lambda c: np.column_stack(frame.to_wgs84(c[:, 0], c[:, 1])))


def microsoft_id(geometry: dict) -> str:
    """An id for a Microsoft polygon, which is published without one: the
    first 12 hex digits of the SHA-1 of its coordinates as published. The
    same polygon has the same id in any extract and any later release that
    repeats it."""
    text = json.dumps(geometry["coordinates"], separators=(",", ":"))
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _load(features, frame, shift_m, source, identify, height_m):
    out, seen = [], set()
    for feature in features:
        geometry = feature.get("geometry")
        if not geometry or geometry.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        src_id = identify(feature)
        if src_id in seen:  # the same polygon published twice
            continue
        seen.add(src_id)
        height = height_m(feature.get("properties") or {})
        for part in _polygons(local_geometry(shapely.geometry.shape(geometry), frame, shift_m)):
            out.append(Footprint(part, source, src_id, height))
    return number_parts(out)


def microsoft_footprints(collection: dict, frame, shift_m=None) -> list[Footprint]:
    """Footprints from a Microsoft extract (true WGS84), moved by `shift_m`
    into the working frame and into the frame's local metres. `height` is in
    metres; null and -1 both mean "not measured"."""

    def height(props):
        h = _number(props.get("height"))
        return round(h, 2) if h is not None and h > 0 else None

    return _load(collection["features"], frame, shift_m, "microsoft", lambda f: microsoft_id(f["geometry"]), height)


def dvrpc_footprints(collection: dict, frame) -> list[Footprint]:
    """Footprints from the DVRPC extract (already in the working frame).
    `height_estimate` is in feet."""

    def height(props):
        h = _number(props.get("height_estimate"))
        return round(h * FT_TO_M, 2) if h is not None and h > 0 else None

    def identify(feature):
        props = feature.get("properties") or {}
        oid = props.get("objectid", feature.get("id"))
        if oid is None:
            raise ValueError("a DVRPC feature has no objectid")
        return str(oid)

    return _load(collection["features"], frame, None, "dvrpc", identify, height)


def osm_cutters(body, frame, shift_m=None) -> list[Cutter]:
    """The buildings of an Overpass reply (true WGS84) as cutters, moved by
    `shift_m` into the working frame and into local metres. Keys are
    "way/<id>" and "relation/<id>"."""
    out = []
    for feature in osm_json.features(body, as_polygon=True):
        tags = dict(feature["properties"])
        if "building" not in tags or feature["geometry"]["type"] not in ("Polygon", "MultiPolygon"):
            continue
        parts = _polygons(local_geometry(shapely.geometry.shape(feature["geometry"]), frame, shift_m))
        if not parts:
            continue
        geom = parts[0] if len(parts) == 1 else shapely.union_all(parts)
        if geom.is_empty or geom.area <= 0.0:
            continue
        out.append(Cutter(feature["id"], geom, tags))
    return sorted(out, key=lambda c: _natural(c.key))


def number_parts(footprints: list[Footprint]) -> list[Footprint]:
    """Set `part` on every footprint: 0 where a source polygon has one
    footprint, else 1, 2... largest first. Called after every step that can
    break a polygon into pieces, so that (source, src_id, part) stays
    unique. The order of the list is kept."""
    groups: dict[tuple, list[int]] = {}
    for i, fp in enumerate(footprints):
        groups.setdefault((fp.source, fp.src_id), []).append(i)
    out = list(footprints)
    for members in groups.values():
        if len(members) == 1:
            i = members[0]
            if out[i].part:
                out[i] = replace(out[i], part=0)
            continue
        ranked = sorted(members, key=lambda i: (-out[i].geom.area, out[i].geom.bounds))
        for k, i in enumerate(ranked):
            if out[i].part != k + 1:
                out[i] = replace(out[i], part=k + 1)
    return out


# ---------------------------------------------------------------- overlaps and fill-in


def remove_overlaps(footprints: list[Footprint], min_area_m2: float = MIN_AREA_M2):
    """Make the footprints of one layer disjoint. Returns (kept, dropped).

    The larger polygon keeps its outline; the smaller one loses the shared
    ground. What is left of it stays if it is still at least half of what it
    was (two neighbours whose outlines lap over each other); less than that
    and it was mostly a second drawing of the larger building, and is
    dropped. Remnants under `min_area_m2` are dropped too."""
    order = sorted(range(len(footprints)),
                   key=lambda i: (-footprints[i].geom.area, footprints[i].key, footprints[i].geom.bounds))
    tree = shapely.STRtree([f.geom for f in footprints])
    final: dict[int, list] = {}
    dropped = []
    for i in order:
        fp = footprints[i]
        blockers = [g for j in tree.query(fp.geom, predicate="intersects") if j != i for g in final.get(int(j), [])]
        if blockers:
            over = shapely.union_all(blockers)
            if shapely.area(shapely.intersection(fp.geom, over)) > _EPS_AREA:
                rest = [p for p in _polygons(shapely.difference(fp.geom, over)) if p.area >= min_area_m2]
                if sum(p.area for p in rest) < 0.5 * fp.geom.area:
                    final[i] = []
                    dropped.append(fp)
                    continue
                final[i] = rest
                continue
        final[i] = [fp.geom]
    kept = []
    for i, fp in enumerate(footprints):
        kept.extend(fp if part is fp.geom else replace(fp, geom=part) for part in final[i])
    return number_parts(kept), dropped


def _solid(geom, width_m: float):
    """`geom` without the parts narrower than `width_m`: shrunk and grown
    back with square corners, so straight walls and right angles survive."""
    r = width_m / 2.0
    return geom.buffer(-r, join_style="mitre").buffer(r, join_style="mitre")


def fill_in(base: list[Footprint], candidates: list[Footprint], *, max_covered: float = FILL_MAX_COVERED,
            piece_min_m2: float | None = FILL_PIECE_MIN_M2, piece_min_width_m: float = FILL_PIECE_MIN_WIDTH_M,
            min_area_m2: float = MIN_AREA_M2):
    """The parts of a second layer that a base layer lacks. Returns (added,
    stats); nothing returned overlaps the base.

    - A candidate with less than `max_covered` of its area on the base is a
      building the base does not have: it is added, minus the overlap.
    - Otherwise the base has the building and its outline wins. If the base
      drew only part of it, the solid remainder (at least `piece_min_width_m`
      wide, `piece_min_m2` in area) is added as its own footprint, bounded
      by the base outline on one side and the candidate's on the others.
      `piece_min_m2=None` turns this off.

    Candidates are expected not to overlap each other (remove_overlaps)."""
    tree = shapely.STRtree([f.geom for f in base])
    geoms = [f.geom for f in base]
    added = []
    stats = {"whole": 0, "pieces": 0, "pieces_from": 0, "covered": 0, "whole_m2": 0.0, "pieces_m2": 0.0}
    for fp in candidates:
        near = tree.query(fp.geom, predicate="intersects")
        over = shapely.union_all([geoms[j] for j in sorted(near)]) if len(near) else None
        shared = shapely.area(shapely.intersection(fp.geom, over)) if over is not None else 0.0
        if shared <= _EPS_AREA:
            added.append(fp)
            stats["whole"] += 1
            stats["whole_m2"] += fp.geom.area
            continue
        rest = shapely.difference(fp.geom, over)
        if shared < max_covered * fp.geom.area:
            parts = [p for p in _polygons(rest) if p.area >= min_area_m2]
            if parts:
                stats["whole"] += 1
                stats["whole_m2"] += sum(p.area for p in parts)
        else:
            stats["covered"] += 1
            parts = []
            if piece_min_m2 is not None:
                for solid in _polygons(_solid(rest, piece_min_width_m)):
                    if solid.area < piece_min_m2:
                        continue
                    # Growing back cannot leave `rest`, but rounding can: clip to be sure
                    parts.extend(p for p in _polygons(shapely.intersection(solid, rest)) if p.area >= piece_min_m2)
            if parts:
                stats["pieces_from"] += 1
                stats["pieces"] += len(parts)
                stats["pieces_m2"] += sum(p.area for p in parts)
        added.extend(replace(fp, geom=part) for part in parts)
    return number_parts(added), stats


# ---------------------------------------------------------------- splitting
#
# split_polygon cuts one base polygon along the walls a cutter layer draws
# inside it. The cutters decide where the cuts are; the base polygon decides
# the outline. That takes care, because the two never agree exactly: a
# cutter's front wall runs a metre inside or outside the base outline, so
# the base polygon is the cutters plus leftover strips, pockets and, where
# the cutter layer is incomplete, whole unmapped buildings.
#
# The method is an arrangement of lines:
#
# 1. Lines: the base outline, the outlines of the cutters that count
#    (_significant), and continuations of the cutters' walls across the
#    leftover ground in front of them (_extension_cuts), so that a strip
#    running along a whole row is divided where the party walls are.
# 2. The lines are noded and polygonised. The faces inside the base polygon
#    tile it exactly and share their edges vertex for vertex, so anything
#    built by merging faces tiles it too.
# 3. A face inside a cutter belongs to that cutter. A leftover face goes to
#    the cutter it shares the most wall with, if all of it is within
#    `reach_m` of that cutter (a strip in front of the building). What is
#    still left is ground no cutter claims. A large piece of it becomes a
#    unit of its own (the unmapped rest of a block; a courtyard). A small
#    piece is a bulge of the base outline, and is shared out face by face
#    among the units next to it, which is where the continued walls matter
#    again: the ground behind a pair of twins goes half to each.


def _significant(base, cutters, min_piece_m2, min_cutter_share, min_base_share) -> list[int]:
    """Indices of the cutters that count on `base`: see SPLIT_MIN_*."""
    out = []
    for i, c in enumerate(cutters):
        if not c.intersects(base):
            continue
        piece = shapely.area(shapely.intersection(base, c))
        if piece < min_piece_m2:
            continue
        mostly_here = min_cutter_share is not None and piece >= min_cutter_share * c.area
        good_share = min_base_share is not None and piece >= min_base_share * base.area
        if mostly_here or good_share:
            out.append(i)
    return out


def _rings(geom):
    for polygon in shapely.get_parts(geom).tolist():
        yield polygon.exterior
        yield from polygon.interiors


def _ray_cut(start, direction, limit_m, targets, occupied):
    """The cut from `start` along `direction` to the first of `targets` (the
    base outline and the cutters' outlines), if that is within `limit_m` and
    the way there crosses leftover ground only; else None. The line returned
    runs _OVERSHOOT_M past the target."""
    far = start + direction * (limit_m + _OVERSHOOT_M)
    hits = shapely.get_coordinates(shapely.intersection(LineString([start, far]), targets))
    if not len(hits):
        return None
    along = (hits - start) @ direction
    along = along[along > 1e-6]
    if not len(along) or along.min() > limit_m:
        return None
    reach = float(along.min())
    path = LineString([start, start + direction * reach])
    # A continuation that runs along or inside a cutter is not a cut across
    # leftover ground: it is a wall that is already there
    if shapely.length(shapely.intersection(path, occupied)) > 1e-3:
        return None
    return LineString([start, start + direction * (reach + _OVERSHOOT_M)])


def _runs_along_another(a, b, cutter, index, tree, cutters) -> bool:
    """Is the wall from a to b of `cutter` a party wall: does a good part of
    it (a metre, and a quarter of its length) lie against another cutter?"""
    wall = LineString([a, b])
    along = 0.0
    for j in tree.query(wall, predicate="dwithin", distance=_PARTY_GAP_M).tolist():
        if j != index:
            along += shapely.length(shapely.intersection(wall, cutters[j].buffer(_PARTY_GAP_M)))
    return along >= 1.0 and along >= 0.25 * wall.length


def _extension_cuts(base, cutters, reach_m: float, extend_m: float):
    """Continuations of the cutters' walls across leftover ground. Returns
    (cuts, dividers): every cut, and those that continue a party wall.

    From every cutter vertex inside the base polygon that has leftover
    ground next to it, each wall ending there is continued in its own
    direction. The continuation is kept if, within `extend_m`, it meets the
    base outline or another cutter without touching a cutter on the way.
    That carries party walls and end walls across the strip in front of
    them and closes the mouth of a gap between two cutters, and nothing
    else: a front wall continued sideways runs along its neighbour and is
    discarded. A vertex none of whose walls can be continued gets the
    shortest line to the base outline instead, if that is within `reach_m`
    (a wall that meets the outline at a shallow angle).

    A cut that continues a party wall (a wall with another cutter against
    it) is where two units part: leftover ground is not handed across it
    while there is another way. The others only cut leftover ground into
    pieces small enough to be judged one by one. Wherever both sides of a
    cut end up in the same unit, the cut dissolves."""
    outline = base.boundary
    occupied = shapely.union_all(cutters)
    edge = occupied.boundary
    targets = shapely.union_all([outline, edge])
    tree = shapely.STRtree(cutters)
    shapely.prepare(base)
    shapely.prepare(occupied)
    cuts, dividers, seen = [], [], set()
    for index, cutter in enumerate(cutters):
        for ring in _rings(cutter):
            xy = np.asarray(ring.coords)[:-1, :2]
            n = len(xy)
            for k in range(n):
                v = xy[k]
                point = Point(v)
                # Only vertices inside the base polygon with open ground beside them
                if not base.contains(point) or edge.distance(point) > 1e-6:
                    continue
                gap = outline.distance(point)
                if gap < 1e-3:
                    continue
                found = False
                for other in (xy[k - 1], xy[(k + 1) % n]):
                    step = v - other
                    length = math.hypot(*step)
                    if length < _MIN_EDGE_M:
                        continue
                    key = (round(float(v[0]), 6), round(float(v[1]), 6),
                           round(float(step[0] / length), 6), round(float(step[1] / length), 6))
                    if key in seen:  # the same wall, seen from the cutter on its other side
                        found = True
                        continue
                    cut = _ray_cut(v, step / length, extend_m, targets, occupied)
                    if cut is not None:
                        seen.add(key)
                        cuts.append(cut)
                        if _runs_along_another(other, v, cutter, index, tree, cutters):
                            dividers.append(cut)
                        found = True
                if not found and gap <= reach_m:
                    foot = shapely.get_coordinates(shapely.shortest_line(point, outline))[1]
                    step = foot - v
                    cut = _ray_cut(v, step / math.hypot(*step), reach_m, outline, occupied)
                    if cut is not None:
                        cuts.append(cut)
    return cuts, dividers


def _faces(base, cutters, reach_m: float, extend_m: float):
    """The faces of the arrangement inside `base`; for each the index of the
    cutter it lies in (-1: none); and the cuts that continue party walls, as
    one geometry. Where cutters overlap, the smaller one wins (a building
    drawn inside a larger outline keeps its ground). Returns (None, None,
    None) if the faces do not add up to the base polygon."""
    cuts, dividers = _extension_cuts(base, cutters, reach_m, extend_m)
    noded = shapely.union_all([base.boundary, *(c.boundary for c in cutters), *cuts])
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    if not len(faces):
        return None, None, None
    points = shapely.point_on_surface(faces)
    inside = shapely.contains(base, points)
    faces, points = faces[inside], points[inside]
    # A fixed order, so every tie below breaks the same way on every run
    centre = shapely.get_coordinates(shapely.centroid(faces))
    order = np.lexsort((shapely.area(faces), np.round(centre[:, 1], 6), np.round(centre[:, 0], 6)))
    faces, points = faces[order], points[order]
    if abs(float(shapely.area(faces).sum()) - base.area) > 1e-6 * max(base.area, 1.0):
        return None, None, None
    labels = np.full(len(faces), -1)
    smallest = np.full(len(faces), np.inf)
    for j, cutter in enumerate(cutters):
        shapely.prepare(cutter)
        take = shapely.contains(cutter, points) & (cutter.area < smallest)
        labels[take] = j
        smallest[take] = cutter.area
    return faces, labels, (shapely.union_all(dividers) if dividers else None)


def _shared_lengths(faces, dividers=None):
    """For each face, {neighbouring face: length of the boundary they
    share}; faces that only touch at a point are not neighbours. Returned
    twice: the whole shared boundary, and the part of it that is not on one
    of the `dividers` (the continued party walls)."""
    edges = shapely.boundary(faces)
    a, b = shapely.STRtree(faces).query(faces, predicate="intersects")
    keep = a < b
    a, b = a[keep], b[keep]
    common = shapely.intersection(edges[a], edges[b])
    lengths = shapely.length(common)
    shared = [dict() for _ in faces]
    passable = [dict() for _ in faces]
    for i, j, line, length in zip(a.tolist(), b.tolist(), common, lengths.tolist()):
        if length <= _EPS_LEN:
            continue
        shared[i][j] = shared[j][i] = length
        if dividers is not None:
            # Each piece of a shared boundary lies on one line of the
            # arrangement, so its midpoint tells which
            pieces = [part for part in shapely.get_parts(line).tolist() if part.geom_type == "LineString"]
            length = sum(part.length for part in pieces
                         if dividers.distance(part.interpolate(0.5, normalized=True)) > 1e-6)
        if length > _EPS_LEN:
            passable[i][j] = passable[j][i] = length
    return shared, passable


def split_polygon(base, cutters, *, min_piece_m2: float = SPLIT_MIN_PIECE_M2,
                  min_cutter_share: float | None = SPLIT_MIN_CUTTER_SHARE,
                  min_base_share: float | None = SPLIT_MIN_BASE_SHARE, reach_m: float = SPLIT_REACH_M,
                  extend_m: float = SPLIT_EXTEND_M, min_unit_m2: float = SPLIT_MIN_UNIT_M2,
                  min_width_m: float = SPLIT_MIN_WIDTH_M, min_rest_m2: float = SPLIT_MIN_REST_M2,
                  min_rest_width_m: float = SPLIT_MIN_REST_WIDTH_M) -> list[tuple]:
    """Cut `base` (a shapely Polygon) along the walls the `cutters` (shapely
    polygons or multipolygons, same coordinates) draw inside it.

    Returns [(polygon, index of its cutter or None), ...]: the units,
    cutters' units first in cutter order, then the units no cutter covers,
    largest first. The units tile `base`: no overlaps, no gaps, and the
    outer outline is the base polygon's own. A base polygon that is not cut
    comes back as [(base, None)], the same object.

    It is cut only if at least two cutters count on it, each with at least
    `min_piece_m2` there that is `min_cutter_share` of the cutter or
    `min_base_share` of the base polygon (None switches a test off: for
    parcels, which are much larger than buildings, only the base share makes
    sense), and only if two of them still have a unit at the end. One
    cutter, or none, never cuts.

    Ground of the base polygon outside every cutter:
    - a strip no deeper than `reach_m` along a cutter joins that cutter's
      unit (the two outlines disagree by a metre or two);
    - what remains is a unit of its own, with no cutter, if it holds a
      piece at least `min_rest_width_m` wide of `min_rest_m2` or more: the
      rest of a block of which the cutter layer draws only one end, or a
      courtyard;
    - lesser remains are divided among the units beside them, along the
      cutters' walls continued up to `extend_m`.
    A unit under `min_unit_m2`, or nowhere `min_width_m` wide, is a sliver
    and is divided among its neighbours the same way."""
    whole = [(base, None)]
    counted = _significant(base, cutters, min_piece_m2, min_cutter_share, min_base_share)
    if len(counted) < 2:
        return whole
    cut = [cutters[i] for i in counted]
    faces, labels, dividers = _faces(base, cut, reach_m, extend_m)
    if faces is None:
        return whole
    areas = shapely.area(faces)
    shared, passable = _shared_lengths(faces, dividers)
    # A face without area that shares no wall with any other is a speck left
    # by rounding where lines of the arrangement all but meet in a point
    # (seen 1e-26 m2 in size and 1e-13 m around). It touches the rest in
    # single points, so it can join no unit and would come back as a unit
    # of its own, with no area and, if it lies in a cutter, that cutter's
    # label. It is dropped here, before units are formed. A hairline face
    # between two nearly coincident lines has no area either, but it has a
    # neighbour on each side: it stays, because it is what connects the two,
    # and it dissolves into one of them below like any sliver.
    specks = [f for f in range(len(faces)) if areas[f] <= _EPS_AREA and not shared[f]]
    if specks:
        keep = np.ones(len(faces), dtype=bool)
        keep[specks] = False
        faces, labels, areas = faces[keep], labels[keep], areas[keep]
        shared, passable = _shared_lengths(faces, dividers)
    n = len(faces)

    # Leftover faces lying along a cutter, no deeper than reach_m, join it
    owner = labels.copy()
    grown = {}
    for f in np.flatnonzero(labels < 0).tolist():
        walls: dict[int, float] = {}
        for g, length in shared[f].items():
            if labels[g] >= 0:
                walls[int(labels[g])] = walls.get(int(labels[g]), 0.0) + length
        if not walls:
            continue
        best = min(walls, key=lambda j: (-walls[j], j))
        if walls[best] < _MIN_SHARED_M:
            continue
        if best not in grown:
            grown[best] = cut[best].buffer(reach_m)
        if shapely.area(shapely.difference(faces[f], grown[best])) <= 0.01 * areas[f]:
            owner[f] = best

    # Connected faces with one owner are a unit (a cutter the base outline
    # cuts in two gives two). Units are numbered by their first face.
    group = list(range(n))

    def find(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for f in range(n):
        for g in shared[f]:
            if g > f and owner[f] == owner[g]:
                a, b = find(f), find(g)
                group[max(a, b)] = min(a, b)
    units: dict[int, list[int]] = {}
    for f in range(n):
        units.setdefault(find(f), []).append(f)
    unit_of = {f: number for number, members in units.items() for f in members}
    label = {number: int(owner[number]) for number in units}

    shapes: dict[tuple, object] = {}

    def area_of(number):
        return float(areas[units[number]].sum())

    def shape_of(number):
        members = tuple(units[number])
        if members not in shapes:
            shapes[members] = shapely.union_all(faces[list(members)])
        return shapes[members]

    def is_sliver(number):
        if area_of(number) < min_unit_m2:
            return True
        if label[number] < 0:  # ground no cutter covers: a unit only if it holds the plan of a building
            if area_of(number) < min_rest_m2:
                return True
            solid = _polygons(_solid(shape_of(number), min_rest_width_m))
            if max((part.area for part in solid), default=0.0) < min_rest_m2:
                return True
        return shape_of(number).buffer(-min_width_m / 2.0).is_empty

    def longest_wall(f, skip, table):
        """(length, unit) of the unit face f shares the most boundary with
        according to `table`, not counting the faces in `skip`; None if it
        has no such neighbour."""
        walls = {}
        for g, length in table[f].items():
            if g not in skip:
                walls[unit_of[g]] = walls.get(unit_of[g], 0.0) + length
        if not walls:
            return None
        into = min(walls, key=lambda u: (-walls[u], u))
        return walls[into], into

    def best_of(pending, table):
        best = None
        for f in sorted(pending):
            wall = longest_wall(f, pending, table)
            if wall is not None and (best is None or wall[0] > best[1][0]):
                best = (f, wall)
        return best

    # Slivers are taken apart, smallest first, face by face, so that a strip
    # lying behind three units is divided among the three where their walls,
    # continued, cross it.
    # - A face that borders other units goes to the one it shares the
    #   longest wall with. The cuts between the sliver's own faces are not
    #   walls and do not count.
    # - A face with no wall of its own (the corner behind two houses of
    #   different depth) follows a face next to it, best-connected first.
    # - A continued party wall is where two units part: nothing is handed
    #   across one unless the face has no other boundary at all.
    stuck = set()
    while len(units) > 1:
        slivers = [u for u in units if u not in stuck and is_sliver(u)]
        if not slivers:
            break
        small = min(slivers, key=lambda u: (area_of(u), u))
        pending = set(units[small])
        first = {f: longest_wall(f, pending, passable) for f in sorted(pending)}
        moves = [(f, wall[1]) for f, wall in first.items() if wall is not None]
        while True:
            for f, into in moves:
                pending.discard(f)
                unit_of[f] = into
                units[into] = sorted([*units[into], f])
            best = best_of(pending, passable) or best_of(pending, shared)
            if best is None:
                break
            moves = [(best[0], best[1][1])]
        if pending:
            # These faces touch the rest of the polygon at single points
            # only: they stay as they are
            units[small] = sorted(pending)
            stuck.add(small)
        else:
            del units[small], label[small]

    if len({label[u] for u in units if label[u] >= 0}) < 2:
        return whole
    out = []
    for number in units:
        polygon = shape_of(number)
        if polygon.geom_type != "Polygon" or not polygon.is_valid:
            return whole
        out.append((polygon, counted[label[number]] if label[number] >= 0 else None))
    if abs(sum(p.area for p, _ in out) - base.area) > 1e-6 * max(base.area, 1.0):
        return whole
    out.sort(key=lambda u: (u[1] is None, u[1] if u[1] is not None else 0, -u[0].area, u[0].bounds))
    return out


def split_footprints(footprints: list[Footprint], cutters: list[Cutter], **options):
    """split_polygon for every footprint, with the cutters that touch it.
    Returns (footprints, stats). A footprint that is cut is replaced by its
    units, each with `unit` set and, where a cutter covers it, `cutter`.
    `options` are split_polygon's keyword arguments."""
    geoms = [c.geom for c in cutters]
    tree = shapely.STRtree(geoms) if geoms else None
    out = []
    stats = {"split": 0, "units": 0, "cutter_units": 0, "rest_units": 0, "largest": 0, "by_source": {}}
    for fp in footprints:
        near = sorted(int(i) for i in tree.query(fp.geom, predicate="intersects")) if tree is not None else []
        units = split_polygon(fp.geom, [geoms[i] for i in near], **options) if len(near) >= 2 else [(fp.geom, None)]
        if len(units) == 1:
            out.append(fp)
            continue
        stats["split"] += 1
        stats["units"] += len(units)
        stats["largest"] = max(stats["largest"], len(units))
        stats["by_source"][fp.source] = stats["by_source"].get(fp.source, 0) + 1
        used: dict[str, int] = {}
        rest = 0
        for polygon, index in units:
            if index is None:
                rest += 1
                stats["rest_units"] += 1
                out.append(replace(fp, geom=polygon, unit=f"rest{rest}"))
                continue
            cutter = cutters[near[index]]
            used[cutter.key] = used.get(cutter.key, 0) + 1
            stats["cutter_units"] += 1
            unit = cutter.key if used[cutter.key] == 1 else f"{cutter.key}#{used[cutter.key]}"
            out.append(replace(fp, geom=polygon, unit=unit, cutter=cutter))
    return out, stats


def match_cutters(footprints: list[Footprint], cutters: list[Cutter], min_share: float = 0.5) -> list[Footprint]:
    """Give every footprint that has no cutter yet the one that covers most
    of it, if that is at least `min_share` of its area (so its tags can be
    carried). A cutter may be matched to several footprints: OSM draws some
    rows as one building where Microsoft has two or three."""
    geoms = [c.geom for c in cutters]
    tree = shapely.STRtree(geoms) if geoms else None
    out = []
    for fp in footprints:
        if fp.cutter is None and tree is not None:
            best, best_area = None, min_share * fp.geom.area
            for i in sorted(int(i) for i in tree.query(fp.geom, predicate="intersects")):
                area = shapely.area(shapely.intersection(fp.geom, geoms[i]))
                if area > best_area:
                    best, best_area = cutters[i], area
            if best is not None:
                fp = replace(fp, cutter=best)
        out.append(fp)
    return out


# ---------------------------------------------------------------- the composite


@dataclass(frozen=True)
class Composite:
    """What compose returns: the finished `footprints`, the `base` polygons
    they were cut from (the layers merged, before any cutting), and `stats`
    (counts per step, JSON-ready)."""

    footprints: list
    base: list
    stats: dict


def compose(layers, cutters: list[Cutter] | None = None, *, region=None, params: dict | None = None) -> Composite:
    """Build the composite from `layers` = [(name, [Footprint, ...]), ...] in
    order of preference: the first is the base, each later one fills in what
    those before it lack (each layer's name is its footprints' `source`).
    With `cutters`, polygons are then cut along them and matched to them.
    `region` (a shapely polygon in the same local metres) is the fetch
    extent: footprints that do not touch it are left out, and none is
    clipped by it.

    The footprints come back sorted by layer, source id, part and unit (an
    order that does not depend on the order of the input), disjoint, each at
    least params["min_area_m2"]."""
    p = {**DEFAULTS, **(params or {})}
    stats = {"layers": {}, "fill": {}, "split": None}
    rank = {name: k for k, (name, _) in enumerate(layers)}
    result: list[Footprint] = []
    for name, footprints in layers:
        info = {"read": len(footprints)}
        if region is not None:
            shapely.prepare(region)
            footprints = [f for f in footprints if region.intersects(f.geom)]
        info["in_region"] = len(footprints)
        kept = [f for f in footprints if f.geom.area >= p["min_area_m2"]]
        info["too_small"] = len(footprints) - len(kept)
        kept, dropped = remove_overlaps(kept, p["min_area_m2"])
        info["dropped_as_duplicates"] = len(dropped)
        if rank[name] == 0:
            result = kept
        else:
            added, fill = fill_in(result, kept, max_covered=p["fill_max_covered"],
                                  piece_min_m2=p["fill_piece_min_m2"],
                                  piece_min_width_m=p["fill_piece_min_width_m"], min_area_m2=p["min_area_m2"])
            stats["fill"][name] = fill
            result = result + added
        stats["layers"][name] = info
    result = number_parts(result)
    order = lambda f: (rank[f.source], _natural(f.src_id), f.part, f.unit != "", _natural(f.unit))  # noqa: E731
    base = sorted(result, key=order)
    if cutters:
        result, stats["split"] = split_footprints(
            result, cutters, min_piece_m2=p["split_min_piece_m2"], min_cutter_share=p["split_min_cutter_share"],
            min_base_share=p["split_min_base_share"], reach_m=p["split_reach_m"],
            extend_m=p["split_extend_m"], min_unit_m2=p["split_min_unit_m2"],
            min_width_m=p["split_min_width_m"], min_rest_m2=p["split_min_rest_m2"],
            min_rest_width_m=p["split_min_rest_width_m"])
        result = match_cutters(result, cutters, p["match_min_share"])
    result = [f for f in result if f.geom.area >= p["min_area_m2"] and (region is None or region.intersects(f.geom))]
    result.sort(key=order)
    keys = [f.key for f in result]
    if len(set(keys)) != len(keys):
        twice = sorted({k for k in keys if keys.count(k) > 1})
        raise ValueError(f"footprints share a key (a source id that is not unique?): {twice[:5]}")
    return Composite(result, base, stats)


def worst_overlap(geoms) -> float:
    """The largest area two of the polygons share (0.0 for a clean set)."""
    geoms = np.asarray(list(geoms), dtype=object)
    if len(geoms) < 2:
        return 0.0
    a, b = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    keep = a < b
    if not keep.any():
        return 0.0
    return float(shapely.area(shapely.intersection(geoms[a[keep]], geoms[b[keep]])).max())


# ---------------------------------------------------------------- ids and features


def object_ids(keys) -> list[int]:
    """One id per key: a positive nine-digit integer (100000000-999999999,
    so it fits a signed 32-bit field and never has a leading zero), unique
    within the list.

    The id is a hash of the key alone (Footprint.key: source, source id,
    part, unit), so a building keeps its id when other buildings are added,
    removed or reordered: the scene's part ids, the reviewed lists in
    config/ and the per-building colour jitter all hang on it. Two keys
    whose hashes collide (about a 1% chance somewhere among 5,000 keys) are
    told apart by rehashing the later one in sorted-key order; only that one
    key's id then depends on the other being present."""
    keys = list(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("object_ids needs unique keys")
    taken: dict[int, str] = {}
    ids = {}
    for key in sorted(keys):
        attempt = 0
        while True:
            text = key if attempt == 0 else f"{key}|{attempt}"
            value = 100_000_000 + int(hashlib.sha1(text.encode()).hexdigest()[:15], 16) % 900_000_000
            if value not in taken:
                break
            attempt += 1
        taken[value] = key
        ids[key] = value
    return [ids[k] for k in keys]


def osm_properties(tags: dict, key: str) -> dict:
    """The properties a footprint carries from its OSM building: its id,
    building value, name, amenity and number of levels, where tagged.
    Nothing else: no address, phone or opening hours."""
    out = {"osm_id": key}
    if tags.get("building"):
        out["osm_building"] = tags["building"]
    if tags.get("name"):
        out["osm_name"] = tags["name"]
    if tags.get("amenity"):
        out["osm_amenity"] = tags["amenity"]
    levels = tags.get("building:levels")
    if levels not in (None, ""):
        try:
            number = float(levels)
            out["osm_levels"] = int(number) if number.is_integer() else number
        except (TypeError, ValueError):
            out["osm_levels"] = levels
    return out


def _ring(coords, decimals) -> list:
    return [[round(float(x), decimals), round(float(y), decimals)] for x, y in coords]


def features(footprints: list[Footprint], frame, decimals: int = COORD_DECIMALS) -> list[dict]:
    """GeoJSON features (lon/lat in the working frame) for a composite, in
    the order given. Properties: objectid, source, src_id, split,
    height_attr_m, src_part where a source polygon is in several pieces, and
    osm_id, osm_building, osm_name, osm_amenity, osm_levels where the
    footprint matches an OSM building."""
    ids = object_ids(f.key for f in footprints)
    out = []
    for fp, objectid in zip(footprints, ids):
        polygon = shapely.geometry.polygon.orient(lonlat_geometry(fp.geom, frame), 1.0)
        rings = [_ring(polygon.exterior.coords, decimals), *(_ring(r.coords, decimals) for r in polygon.interiors)]
        props = {"objectid": objectid, "source": fp.source, "src_id": fp.src_id, "split": bool(fp.unit),
                 "height_attr_m": fp.height_m}
        if fp.part:
            props["src_part"] = fp.part
        if fp.cutter is not None:
            props.update(osm_properties(fp.cutter.tags, fp.cutter.key))
        out.append({"type": "Feature", "id": objectid, "geometry": {"type": "Polygon", "coordinates": rings},
                    "properties": props})
    return out
