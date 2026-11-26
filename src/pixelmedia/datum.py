"""The pipeline's coordinate frame, and the two ways a dataset gets into it.

**Working frame: NAD83(2011) longitude/latitude, written into files as if it
were WGS84 ("EPSG:4326").** Every raw and processed file holds lon/lat in
that frame, and `projection.LocalFrame` turns it into local metres. This is
what the original pipeline did in effect (its LiDAR is EPSG:6565 and PROJ
converts NAD83(2011) to WGS84 with a null shift), and it means the two
layers everything else is draped on, the LiDAR and the state aerial imagery,
need no shift at all.

NAD83 and WGS84 are not the same thing here: the same point on the ground
has coordinates about 1.1 m apart in the two (measured in Media: WGS84
numbers used unshifted draw a building 0.40 m west and 1.02 m north of where
the NAD83 LiDAR has it). One metre is three to four map pixels, enough to
put a roof outline on the neighbour's driveway. So each source enters the
frame by one of two routes, never by "ask for EPSG:4326 and hope":

1. **NAD83-family sources** (LiDAR in EPSG:6565; PEMA imagery in EPSG:3365;
   ArcGIS layers of DVRPC, PASDA and Delaware County, native in EPSG:2272,
   6565, 26918, 3365...): a **pure projection change** to the CRS's own
   geographic CRS, `to_lonlat`, and those lon/lat numbers are used as they
   are. They must not go through a "-> EPSG:4326" transformation picked by
   PROJ or by an ArcGIS server. PROJ applies a non-null Helmert for
   NAD83(HARN) -> WGS84 (EPSG:3365 lands 0.14 m west and 0.89 m north) but a
   null one for NAD83(2011); the DVRPC and county ArcGIS servers move data
   0.15 m west and 0.90 m north when asked for outSR=4326. Ask ArcGIS for a
   NAD83 projected SR (`sources.fetch_features(out_sr=6565)`) and unproject
   here. The realizations of NAD83 (1986, HARN, 2011) are treated as one
   frame: they are expected to differ by centimetres here, which this
   project has not measured.
   For rasters, `projected_crs_on_working_datum` gives the same projection
   declared on the WGS84 datum, so GDAL and PROJ warp to EPSG:4326 or
   EPSG:3857 with no datum operation. That holds for an array handed to
   `rasterio.warp.reproject` and for a `WarpedVRT` given `src_crs`; a
   `rasterio.band(...)` source ignores it without a word (see that
   function's docstring before warping any raster).

2. **True WGS84/ITRF sources** (Microsoft footprints, OpenStreetMap): a
   constant east/north offset in metres, `wgs84_to_working`, from the config
   key `wgs84_to_nad83_m` (measured against the 2024 LiDAR: Microsoft
   +0.33/-1.05, Overture +0.44/-1.03, OSM +0.47/-0.99; the config holds
   [0.40, -1.02]: move 0.40 m east and 1.02 m south). Raw files stay exactly
   as published; the shift is applied when a processed file is derived. It
   matters for building footprints only: for parks, pools, streets, rail,
   wetlands and occupancy points a metre is immaterial and they are stored
   unshifted.

Federal ArcGIS layers served in Web Mercator (NHD, NWI, PAD-US, USA
Structures) keep outSR=4326: their datum is ambiguous at the 1 m level and
none of their uses needs better.

Coordinates may be scalars (floats come back) or numpy arrays or sequences
(float64 arrays of the same shape come back). x/lon comes first everywhere.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from pyproj import CRS, Transformer
from pyproj.crs import ProjectedCRS

# Decimals of a degree kept by unproject_geometry: 1e-8 degree is about 1 mm
DECIMALS = 8

# GRS80, the ellipsoid of NAD83. WGS84's differs in the 11th digit of e^2,
# which moves nothing here by more than a micrometre.
_A = 6378137.0
_E2 = 0.00669438002290


def _horizontal(crs) -> CRS:
    """The horizontal CRS itself: without a vertical part (LAZ files declare
    State Plane + NAVD88 as one compound CRS) and without a TOWGS84 wrapper
    (old WKT; following it would be a datum operation)."""
    c = CRS.from_user_input(crs)
    for _ in range(4):
        if c.is_bound:
            c = c.source_crs
        elif c.is_compound:
            c = next(s for s in c.sub_crs_list if not s.is_vertical)
        else:
            break
    if not (c.is_projected or c.is_geographic):
        raise ValueError(f"not a projected or geographic CRS: {c.name}")
    return c


@lru_cache(maxsize=64)
def _resolved(key):
    """(horizontal CRS, its geographic CRS, inverse transformer, forward
    transformer); the transformers are None when the CRS is geographic."""
    c = _horizontal(key)
    g = c.geodetic_crs
    if not c.is_projected:
        return c, g, None, None
    # Between a projected CRS and its own base CRS there is no datum to
    # change: PROJ builds the (inverse) map projection and unit conversions
    return c, g, Transformer.from_crs(c, g, always_xy=True), Transformer.from_crs(g, c, always_xy=True)


def _resolve(crs):
    # "EPSG:6565" and 6565 are hashable as they are; CRS objects (pyproj,
    # rasterio) are keyed by their WKT
    return _resolved(crs if isinstance(crs, (str, int)) else CRS.from_user_input(crs).to_wkt())


def _pair(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scalar = a.ndim == 0 and b.ndim == 0
    a, b = np.broadcast_arrays(a, b)
    return a, b, scalar


def _result(a, b, scalar):
    if scalar:
        return float(a), float(b)
    # Copies: never hand back the caller's own array or a read-only view of it
    return np.array(a, dtype=float), np.array(b, dtype=float)


def _transform(transformer, a, b):
    a, b, scalar = _pair(a, b)
    shape = a.shape
    x, y = transformer.transform(np.ascontiguousarray(a).ravel(), np.ascontiguousarray(b).ravel())
    return _result(np.reshape(x, shape), np.reshape(y, shape), scalar)


def geographic_crs(crs) -> CRS:
    """The geographic CRS `crs` is defined on: EPSG:6565 -> NAD83(2011)
    (EPSG:6318), EPSG:3365 -> NAD83(HARN) (EPSG:4152), EPSG:2272 and
    EPSG:26918 -> NAD83 (EPSG:4269). A geographic CRS is returned as it is."""
    return _resolve(crs)[1]


def to_lonlat(x, y, crs):
    """Projected x, y in `crs` -> (lon, lat) in that CRS's own geographic
    CRS: the inverse map projection and nothing else. For a NAD83-family CRS
    the result is in the working frame. (A geographic `crs` is returned
    unchanged: its lon/lat already are the numbers wanted.)"""
    inverse = _resolve(crs)[2]
    if inverse is None:
        return _result(*_pair(x, y))
    return _transform(inverse, x, y)


def from_lonlat(lon, lat, crs):
    """(lon, lat) in `crs`'s own geographic CRS -> projected x, y in `crs`,
    in its units (US survey feet for EPSG:6565 and EPSG:3365). The inverse
    of to_lonlat."""
    forward = _resolve(crs)[3]
    if forward is None:
        return _result(*_pair(lon, lat))
    return _transform(forward, lon, lat)


@lru_cache(maxsize=64)
def _on_working_datum(key) -> CRS:
    c = _horizontal(key)
    wgs84 = CRS.from_epsg(4326)
    if not c.is_projected:
        return wgs84
    return ProjectedCRS(conversion=c.coordinate_operation, geodetic_crs=wgs84, cartesian_cs=c.coordinate_system,
                        name=f"{c.name}, projection only, on WGS 84")


def projected_crs_on_working_datum(crs) -> CRS:
    """`crs`'s map projection and units on the WGS84 datum.

    Files in the working frame are labelled EPSG:4326, and the imagery tiles
    are Web Mercator on WGS84. Declaring a NAD83 raster with this CRS instead
    of its own makes PROJ, GDAL and rasterio treat source and target as one
    datum, so warping it is a pure projection change, the raster equivalent
    of to_lonlat (they agree to about a micrometre). Pass the result to
    rasterio as `rasterio.crs.CRS.from_wkt(result.to_wkt())`.

    **It only works where rasterio takes the source CRS from you**, and
    rasterio does not say when it does not. Measured with rasterio 1.5.2 and
    GDAL 3.12.2 on a 0.5 ft EPSG:3365 raster over Media, warped to EPSG:3857
    (Nov. 24, 2026); offsets are from where to_lonlat puts the same point:

    - `rasterio.warp.reproject(source=<array>, src_transform=...,
      src_crs=<this CRS>)`: used. 0.000 m.
    - `rasterio.vrt.WarpedVRT(dataset, src_crs=<this CRS>, ...)`: used.
      0.000 m.
    - `rasterio.warp.reproject(source=rasterio.band(dataset, 1),
      src_crs=<this CRS>)`: **ignored, silently**. A band of an open dataset
      brings the dataset's own CRS and transform; `src_crs` and
      `src_transform` are dropped, and GDAL applies the datum operation of
      the file's CRS. For NAD83(HARN) the picture lands 0.145 m west and
      0.894 m north, exactly as if this function had not been used.

    So read the pixels (`dataset.read()`) and warp the array, as
    imagery.cut_tile does, or open a WarpedVRT with `src_crs`. Never hand
    `rasterio.band(...)` of a NAD83 file to reproject. (This is how the
    research came to believe PASDA's tile cache was 0.9 m off: its reference
    warp took a band.)"""
    return _on_working_datum(crs if isinstance(crs, (str, int)) else CRS.from_user_input(crs).to_wkt())


def metres_to_degrees(de_m, dn_m, lat):
    """An east/north offset in metres as (dlon, dlat) in degrees at latitude
    `lat`, on the ellipsoid (exact to well under a micrometre for the metre-
    sized offsets it is used for)."""
    de = np.asarray(de_m, dtype=float)
    dn = np.asarray(dn_m, dtype=float)
    lat = np.asarray(lat, dtype=float)
    phi = np.radians(lat)
    w = np.sqrt(1.0 - _E2 * np.sin(phi) ** 2)
    east_west_radius = _A / w
    north_south_radius = _A * (1.0 - _E2) / w**3
    dlon = np.degrees(de / (east_west_radius * np.cos(phi)))
    dlat = np.degrees(dn / north_south_radius)
    if de.ndim == 0 and dn.ndim == 0 and lat.ndim == 0:
        return float(dlon), float(dlat)
    dlon, dlat = np.broadcast_arrays(dlon, dlat)
    return np.array(dlon), np.array(dlat)


def _shift(cfg, shift_m):
    if shift_m is None:
        shift_m = (cfg or {}).get("wgs84_to_nad83_m") or (0.0, 0.0)
    de, dn = shift_m
    return float(de), float(dn)


def wgs84_to_working(lon, lat, cfg=None, shift_m=None):
    """True WGS84 lon/lat -> the working frame: every point moved by a
    constant (east, north) offset in metres. The offset is `shift_m` if
    given, else cfg["wgs84_to_nad83_m"], else (0.0, 0.0), which leaves the
    coordinates untouched (configs without the key: the original
    behaviour)."""
    de, dn = _shift(cfg, shift_m)
    lon, lat, scalar = _pair(lon, lat)
    if de == 0.0 and dn == 0.0:
        return _result(lon, lat, scalar)
    dlon, dlat = metres_to_degrees(de, dn, lat)
    return _result(lon + dlon, lat + dlat, scalar)


def working_to_wgs84(lon, lat, cfg=None, shift_m=None):
    """The inverse of wgs84_to_working, with the same offset arguments."""
    de, dn = _shift(cfg, shift_m)
    lon, lat, scalar = _pair(lon, lat)
    if de == 0.0 and dn == 0.0:
        return _result(lon, lat, scalar)
    # The forward shift is evaluated at the WGS84 latitude. Step back to it
    # first, so the pair is an exact round trip (the degrees-per-metre factor
    # changes by 1e-9 over a metre, so one step is enough)
    _, dlat = metres_to_degrees(de, dn, lat)
    dlon, dlat = metres_to_degrees(de, dn, lat - dlat)
    return _result(lon - dlon, lat - dlat, scalar)


def shift_geometry(geom, shift_m):
    """A shapely geometry in lon/lat with every vertex moved by `shift_m` =
    (east, north) metres; lon/lat out, same geometry type. With the config's
    `wgs84_to_nad83_m` this takes a WGS84 footprint into the working frame;
    the negated offset takes it back. None (a config without the key) moves
    nothing. Z values are dropped."""
    import shapely

    def move(coords):
        lon, lat = wgs84_to_working(coords[:, 0], coords[:, 1], shift_m=shift_m)
        return np.column_stack([lon, lat])

    return shapely.transform(geom, move)


def _unproject_positions(positions, crs):
    """[[x, y, ...], ...] -> [[lon, lat, ...], ...], rounded; ordinates after
    the second (z, m) pass through."""
    if not positions:
        return []
    xy = np.asarray([p[:2] for p in positions], dtype=float)
    lon, lat = to_lonlat(xy[:, 0], xy[:, 1], crs)
    lon, lat = np.round(lon, DECIMALS), np.round(lat, DECIMALS)
    return [[float(a), float(b), *p[2:]] for a, b, p in zip(lon, lat, positions)]


def _unproject_nested(coords, depth, crs):
    if depth == 1:
        return _unproject_positions(coords, crs)
    return [_unproject_nested(c, depth - 1, crs) for c in coords]


_NESTING = {"Point": 0, "MultiPoint": 1, "LineString": 1, "MultiLineString": 2, "Polygon": 2, "MultiPolygon": 3}


def unproject_geometry(geometry, crs):
    """A GeoJSON geometry dict with projected coordinates in `crs` -> the
    same geometry in lon/lat (to_lonlat), rounded to DECIMALS = 8 decimals
    (about 1 mm). Used on what an ArcGIS server returns for
    outSR=<projected SR>&f=geojson. None (a feature without geometry) stays
    None; a stale "bbox" or "crs" member is not carried over."""
    if geometry is None:
        return None
    kind = geometry["type"]
    if kind == "GeometryCollection":
        return {"type": kind, "geometries": [unproject_geometry(g, crs) for g in geometry["geometries"]]}
    if kind not in _NESTING:
        raise ValueError(f"not a GeoJSON geometry type: {kind!r}")
    depth = _NESTING[kind]
    coords = geometry["coordinates"]
    if depth == 0:
        return {"type": kind, "coordinates": _unproject_positions([coords], crs)[0] if coords else []}
    return {"type": kind, "coordinates": _unproject_nested(coords, depth, crs)}
