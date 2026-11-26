"""Download the LiDAR point-cloud tiles an area needs, and check them.

Source for Media (config "lidar": {"collection": "pa17_2024_south"}): the
U.S. Geological Survey 3D Elevation Program's "PA 17 County" lidar, project
PA_17County_D24, flown over Media on Dec. 13, 2024 (leaf-off) at USGS quality
level 1: about 20 returns per m², up to 7 per pulse. The copy used is
PASDA's (dataset 2996): LAZ 1.4 tiles of 2,500 x 2,500 ft, 60-100 MB each, in
NAD83(2011) / Pennsylvania South, US survey feet (EPSG:6565), heights NAVD88
(Geoid18) in US survey feet. Every file states that CRS in a WKT record, and
each tile's manifest entry quotes it as read from the file. There is no
building or vegetation class: roofs and trees are class 1, ground is class
2, noise is 7 and 18 (src/pixelmedia/lidar.py).

License: no restrictions. PASDA's metadata: "Access_Constraints: No
restrictions apply to these data." and "Use_Constraints: None. [...]
Acknowledgement of the organization providing these data to the public would
be appreciated for products derived from these data." The underlying USGS
data are in the U.S. public domain.
Credit: "Lidar: U.S. Geological Survey 3D Elevation Program (2024), via PASDA".

Which tiles: those whose footprint in the collection's official tile index
meets the area's LiDAR region (pixelmedia.lidar.lidar_region_local). For
Media that is the ground its frames show ("lidar": {"region": "render"}):
16 tiles, 1.3 GB. The collections are listed in src/pixelmedia/lidar_tiles.py.

Writes under data/raw/lidar/ (git-ignored), each with an entry in
data/raw/MANIFEST.json:
  index/<tile index shapefile>   four files, downloaded once
  <TILEID>.laz                   streamed to a .part file and renamed when
                                 complete; an interrupted run resumes
  <area>_tiles.txt               the tile names; 05_build_scene.py reads it

Files on disk are never downloaded again. A tile list written for another
LiDAR region (the config changed) stops the run: delete the list and the
cached grid to fetch for the new one. Each tile is checked as it arrives: it
must be a LAS/LAZ file (an error page is never kept under a tile's name),
and its own header and CRS record must put it in the region its index
footprint was chosen for.

Skips the tile download when the area's height grid is already cached
(data/processed/<area>_lidar_grid.npz with "struct"), since raw tiles may
have been pruned (scripts/04m_prune_lidar.py).

  --grid    also build and cache the height grid now, with the call
            05_build_scene.py makes (pixelmedia.lidar.load_grid), printing
            the point counts and the class histogram
  --report  --grid, then write output/<area>/audit/lidar_grid.json (how the
            grid was made, the share of cells with data inside the ground
            the frames show, ground elevations, the tallest objects) and
            lidar_ndsm.png (height above ground, shaded)
  --spot LON,LAT[,LABEL]   with --report: heights around a point (repeatable)

Usage: PM_AREA=media_borough uv run python scripts/04c_fetch_lidar.py [--grid | --report]
"""

import argparse
import json
import math
import time
import warnings

import numpy as np

from pixelmedia import datum, lidar
from pixelmedia.lidar_tiles import collection, grid_valid, tiles_in_index
from pixelmedia.projection import REPO_ROOT, area_dir, load_config
from pixelmedia.sources import MANIFEST, RAW, download, record, sha256_file

LIDAR = RAW / "lidar"
PROCESSED = REPO_ROOT / "data" / "processed"
# PASDA serves tiles and index files as plain binary; its error pages are text/html
CONTENT_TYPE = "application/octet-stream"
# Quick-look picture: grid cells per pixel (2 = 1 m per pixel), and the
# radius a --spot is measured over
QUICKLOOK_STEP = 2
SPOT_RADIUS_M = 20.0


def _recorded(key):
    """The manifest's live entry for a raw file: None if it was never
    recorded or is marked deleted (scripts/04m_prune_lidar.py)."""
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    entry = manifest.get(key)
    return entry if entry and "deleted_at" not in entry else None


def _rel(path):
    """A path as the repo's own docs write it (relative to the repo root)."""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def check_index_crs(col, idx_dir, lon, lat):
    """Stop if the index's .prj is a different projection from the one the
    collection table gives: the tile choice would then be wrong, silently.
    Both are evaluated at the area (projection only, as everywhere)."""
    from pyproj import CRS

    prj = CRS.from_wkt((idx_dir / f"{col.index_stem}.prj").read_text())
    got, want = datum.from_lonlat(lon, lat, prj), datum.from_lonlat(lon, lat, col.crs)
    if max(abs(got[0] - want[0]), abs(got[1] - want[1])) > 0.01:
        raise SystemExit(f"{col.index_stem}.prj ({prj.name}) is not {col.crs}: at {lon:.4f}, {lat:.4f} it gives "
                         f"{got[0]:.2f}, {got[1]:.2f}, not {want[0]:.2f}, {want[1]:.2f}. Fix the collection table "
                         "in src/pixelmedia/lidar_tiles.py")


def fetch_index(col, lon, lat):
    """The collection's tile index in data/raw/lidar/index (downloaded on
    first use, each file recorded in the manifest)."""
    idx_dir = LIDAR / "index"
    for name in col.index_files:
        dest = idx_dir / name
        fresh = download(col.index_url(name), dest, expect_content_type=CONTENT_TYPE)
        key = f"lidar/index/{name}"
        if fresh or not _recorded(key):
            record(key, {"description": f"Tile index, {dest.suffix} part of the ESRI shapefile, of: {col.title}",
                         "url": col.index_url(name), "bytes": dest.stat().st_size, "sha256": sha256_file(dest),
                         "collection": col.key, "license": col.license, "credit": col.credit})
    check_index_crs(col, idx_dir, lon, lat)
    return idx_dir


def tile_entry(path, url, col, frame=None, region=None):
    """A tile's manifest entry: what the file itself says (its CRS record,
    point count and bounds) and where it came from. With `frame` and
    `region` (lidar.lidar_region_local), also checks that the file's own
    bounds, placed by its own CRS, meet the region its index footprint was
    chosen for."""
    with lidar.open_las(path) as f:
        h = f.header
        geo = lidar.las_georef(h)
        mins, maxs = [float(v) for v in h.mins], [float(v) for v in h.maxs]
        facts = {"las_version": f"{h.version.major}.{h.version.minor}", "point_format": h.point_format.id,
                 "compressed": bool(h.are_points_compressed), "point_count": int(h.point_count)}
    lon, lat = datum.to_lonlat([mins[0], maxs[0], maxs[0], mins[0]], [mins[1], mins[1], maxs[1], maxs[1]], geo["crs"])
    if frame is not None and region is not None:
        from shapely.geometry import box

        e, n = frame.to_local(lon, lat)
        if not box(min(e), min(n), max(e), max(n)).intersects(region):
            print(f"  WARNING: {path.name} lies outside the LiDAR region by its own header and CRS record "
                  f"(lon {min(lon):.4f}..{max(lon):.4f}, lat {min(lat):.4f}..{max(lat):.4f}): "
                  "the tile index and the file disagree")
    return {"description": f"{col.title}: tile {path.stem}", "url": url, "bytes": path.stat().st_size,
            "sha256": sha256_file(path), "collection": col.key, "crs": geo["label"], "crs_source": geo["source"],
            **facts, "bounds_native": [mins[0], mins[1], maxs[0], maxs[1]], "z_range_native": [mins[2], maxs[2]],
            "bbox_wgs84": [round(float(v), 7) for v in (min(lon), min(lat), max(lon), max(lat))],
            "license": col.license, "credit": col.credit}


def fetch_tile(name, col, frame=None, region=None):
    """Download one tile unless it is on disk, and record it. Returns True
    if it was downloaded now."""
    from laspy.errors import LaspyException

    dest, url, key = LIDAR / name, col.tile_url(name), f"lidar/{name}"
    t0 = time.monotonic()
    fresh = download(url, dest, expect_content_type=CONTENT_TYPE)
    if fresh or not _recorded(key):
        try:
            entry = tile_entry(dest, url, col, frame, region)
        except LaspyException as exc:
            if not fresh:
                raise SystemExit(f"{dest} is not a readable LAS/LAZ file ({exc}); delete it to download it again")
            # Never leave a file that isn't a point cloud under a tile's name:
            # it would be skipped as "already downloaded" ever after
            dest.unlink()
            raise SystemExit(f"{url} did not deliver a LAS/LAZ file ({exc}); nothing was kept")
        record(key, entry)
    size = dest.stat().st_size
    if fresh:
        print(f"  downloaded {name} ({size / 1e6:.1f} MB in {time.monotonic() - t0:.0f} s)", flush=True)
    else:
        print(f"  {name} already downloaded ({size / 1e6:.1f} MB)", flush=True)
    return fresh


def write_tile_list(cfg, col, names, frame, region):
    """data/raw/lidar/<area>_tiles.txt and its manifest entry. A list on
    disk is left as it is (the caller has checked that it names the same
    tiles)."""
    path = LIDAR / f"{cfg['name']}_tiles.txt"
    key = f"lidar/{path.name}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_text("\n".join(names) + "\n")
        tmp.replace(path)
    elif _recorded(key):
        return
    e0, n0, e1, n1 = region.bounds
    lon, lat = frame.to_wgs84([e0, e1, e1, e0], [n0, n0, n1, n1])
    sizes = [(LIDAR / n).stat().st_size for n in names if (LIDAR / n).exists()]
    record(key, {"description": f"LiDAR tiles for {cfg['name']}: the tiles of the {col.key} collection whose "
                                "footprint in the tile index meets the area's LiDAR region "
                                "(pixelmedia.lidar.lidar_region_local)",
                 "collection": col.key, "index": f"lidar/index/{col.index_shp}",
                 "region": (cfg.get("lidar") or {}).get("region") or "bbox",
                 "region_local_m": [round(float(v), 3) for v in region.bounds],
                 "bbox_wgs84": [round(float(v), 7) for v in (min(lon), min(lat), max(lon), max(lat))],
                 "tiles": names, "tile_count": len(names), "tiles_on_disk": len(sizes), "tile_bytes": sum(sizes),
                 # The list is taken from the collection's tile index: the same terms and credit
                 "license": col.license, "credit": col.credit})


def fetch(cfg):
    """The index, the tiles and the tile list for one area. Returns the tile names."""
    col = collection(cfg)
    frame, region = lidar.lidar_region_local(cfg)
    names = tiles_in_index(cfg, fetch_index(col, frame.lon0, frame.lat0))
    if not names:
        raise SystemExit(f"{cfg['name']}: no tile of the {col.key} collection meets the LiDAR region. "
                         'Is "lidar": {"collection": ...} right for this area?')
    print(f"{cfg['name']}: {len(names)} LiDAR tiles ({col.key}): {', '.join(names)}")
    tile_list = LIDAR / f"{cfg['name']}_tiles.txt"
    if tile_list.exists() and sorted(tile_list.read_text().split()) != sorted(names):
        # Like every raw file: fetched for one extent, never silently reused for another
        raise SystemExit(f"{tile_list} lists {len(tile_list.read_text().split())} tiles for another LiDAR "
                         f"region; the config now needs {len(names)}. Delete it and "
                         f"data/processed/{cfg['name']}_lidar_grid.npz to fetch and grid again.")
    # Raw tiles are pruned once gridded (scripts/04m_prune_lidar.py); with a
    # valid grid cached, 05_build_scene.py never reads them, so don't fetch
    # them again. Delete the grid to force a regrid.
    if grid_valid(lidar.grid_cache_path(cfg, PROCESSED)):
        print("  height grid already cached: not downloading LiDAR tiles")
    else:
        for name in names:
            fetch_tile(name, col, frame, region)
    write_tile_list(cfg, col, names, frame, region)
    return names


# --- Checking the grid (--report) ---

def filled_ground(ground):
    """The ground grid with its gaps filled. Roofs and dense branches hide
    the ground, so about a third of the cells have no ground return; each
    takes the mean of the nearest block that has one, halving the resolution
    until every gap is closed. Good to a meter or so under a large building
    on a slope: for pictures and spot checks, not for building bases
    (lidar.footprint_base measures those from a ring around each footprint)."""
    levels = [np.asarray(ground, dtype=np.float32)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks
        while np.isnan(levels[-1]).any() and max(levels[-1].shape) > 1:
            g = levels[-1]
            hb, wb = -(-g.shape[0] // 2), -(-g.shape[1] // 2)
            padded = np.full((hb * 2, wb * 2), np.nan, dtype=np.float32)
            padded[:g.shape[0], :g.shape[1]] = g
            levels.append(np.nanmean(padded.reshape(hb, 2, wb, 2), axis=(1, 3)))
    for k in range(len(levels) - 2, -1, -1):
        g = levels[k]
        coarse = np.repeat(np.repeat(levels[k + 1], 2, axis=0), 2, axis=1)[:g.shape[0], :g.shape[1]]
        levels[k] = np.where(np.isnan(g), coarse, g)
    return levels[0]


def block_reduce(a, step, fn):
    """`a` at 1/step resolution: fn (np.nanmax, np.nanmean) over step x step blocks."""
    if step == 1:
        return a
    hb, wb = -(-a.shape[0] // step), -(-a.shape[1] // step)
    padded = np.full((hb * step, wb * step), np.nan, dtype=np.float32)
    padded[:a.shape[0], :a.shape[1]] = a
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(padded.reshape(hb, step, wb, step), axis=(1, 3))


def hillshade(z, cell_m, azimuth_deg=315.0, altitude_deg=45.0):
    """Lambert shading in [0, 1] of a surface grid (row 0 at the north
    edge), lit from `azimuth_deg` clockwise from north."""
    d_row, d_col = np.gradient(z.astype(np.float32), cell_m)
    east, north = d_col, -d_row  # rows run south
    az, alt = math.radians(azimuth_deg), math.radians(altitude_deg)
    light = (math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt))
    shade = (-east * light[0] - north * light[1] + light[2]) / np.sqrt(east * east + north * north + 1.0)
    return np.clip(shade, 0.0, 1.0)


# Height above ground (m) -> color. Ground is dark; trees and houses run
# from green to yellow, big buildings orange to red, anything past 45 m white
HEIGHT_RAMP = [(0.0, (34, 40, 52)), (0.5, (48, 62, 76)), (2.5, (52, 104, 98)), (5.0, (92, 160, 92)),
               (8.0, (196, 204, 92)), (12.0, (242, 178, 70)), (20.0, (226, 98, 62)), (30.0, (196, 64, 128)),
               (45.0, (250, 240, 252))]
NODATA_RGB = (255, 0, 255)


def height_rgb(h):
    stops = [s for s, _ in HEIGHT_RAMP]
    return np.stack([np.interp(h, stops, [c[k] for _, c in HEIGHT_RAMP]) for k in range(3)], axis=-1)


def quicklook(dsm, filled, origin, res, step=QUICKLOOK_STEP, inside=None, outlines=(), spots=(), title=""):
    """A picture of height above ground (dsm - filled ground), colored by
    height and shaded by the surface, at `step` cells per pixel. Cells with
    no return are magenta; pixels outside `inside` (a local-meter polygon:
    the ground the frames show) are dimmed. outlines: [(local polygon,
    RGB)]; spots: [(east, north, label)]."""
    from PIL import Image, ImageDraw, ImageFont
    from rasterio.features import rasterize

    cell = res * step
    h = block_reduce(dsm - filled, step, np.nanmax)
    surface = block_reduce(np.where(np.isnan(dsm), filled, dsm), step, np.nanmean)
    rgb = height_rgb(np.nan_to_num(h, nan=0.0)) * (0.35 + 0.65 * hillshade(surface, cell))[..., None]
    rgb[np.isnan(h)] = NODATA_RGB
    if inside is not None:
        mask = rasterize([(inside, 1)], out_shape=h.shape, transform=lidar._transform(origin, cell), fill=0,
                         dtype="uint8").astype(bool)
        rgb[~mask] *= 0.45
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)

    def px(e, n):
        return (e - origin[0]) / cell, (origin[1] - n) / cell

    for geom, color in outlines:
        for poly in getattr(geom, "geoms", [geom]):
            for ring in (poly.exterior, *poly.interiors):
                draw.line([px(e, n) for e, n in ring.coords], fill=color, width=3)
    for e, n, label in spots:
        x, y = px(e, n)
        r = SPOT_RADIUS_M / cell
        draw.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255), width=2)
        draw.text((x + r + 6, y - 12), label, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    # Legend: the ramp with its heights, and a 500 m scale bar
    x0, y0, sw = 24, img.height - 110, 56
    draw.rectangle([x0 - 12, y0 - 44, x0 + sw * len(HEIGHT_RAMP) + 12 + int(500 / cell) + 60, y0 + 78], fill=(0, 0, 0))
    draw.text((x0, y0 - 38), title, fill=(255, 255, 255), font=font)
    for i, (stop, color) in enumerate(HEIGHT_RAMP):
        draw.rectangle([x0 + i * sw, y0, x0 + (i + 1) * sw - 4, y0 + 30], fill=color)
        draw.text((x0 + i * sw, y0 + 36), f"{stop:g}", fill=(255, 255, 255), font=font)
    bar = x0 + sw * len(HEIGHT_RAMP) + 30
    draw.rectangle([bar, y0 + 10, bar + int(500 / cell), y0 + 20], fill=(255, 255, 255))
    draw.text((bar, y0 + 36), "500 m", fill=(255, 255, 255), font=font)
    return img


def _stats(values, qs=(0.1, 1, 50, 99, 99.9)):
    v = values[np.isfinite(values)]
    if not v.size:
        return None
    out = {"min": float(v.min()), "max": float(v.max())}
    out.update({f"p{q:g}": float(p) for q, p in zip(qs, np.percentile(v, qs))})
    return {k: round(x, 2) for k, x in out.items()}


def spot_heights(dsm, ground, filled, origin, res, e, n, radius_m=SPOT_RADIUS_M):
    """What stands around a local point: the ground elevation there (median
    of the ground returns within radius_m) and the heights above ground of
    the cells that rise at least 2 m, i.e. roofs and trees."""
    r = int(math.ceil(radius_m / res))
    c, row = int((e - origin[0]) / res), int((origin[1] - n) / res)
    r0, r1, c0, c1 = max(row - r, 0), min(row + r + 1, dsm.shape[0]), max(c - r, 0), min(c + r + 1, dsm.shape[1])
    if r1 <= r0 or c1 <= c0:
        return None
    rr, cc = np.mgrid[r0:r1, c0:c1]
    disk = (rr - row) ** 2 + (cc - c) ** 2 <= r * r
    g = ground[r0:r1, c0:c1][disk]
    h = (dsm[r0:r1, c0:c1] - filled[r0:r1, c0:c1])[disk]
    h = h[np.isfinite(h)]
    up = h[h >= 2.0]
    return {"radius_m": radius_m, "cells": int(disk.sum()), "cells_with_data": int(h.size),
            "ground_cells": int(np.isfinite(g).sum()),
            "ground_m": round(float(np.nanmedian(g)), 2) if np.isfinite(g).any() else None,
            "share_2m_or_more": round(float(up.size / max(h.size, 1)), 3),
            "height_of_cells_2m_or_more": {k: round(float(v), 2) for k, v in zip(
                ("p10", "p50", "p90", "p99", "max"), [*np.percentile(up, (10, 50, 90, 99)), up.max()])}
            if up.size else None}


def tallest(h, origin, res, frame, count=8, apart_m=40.0):
    """The highest cells of a height-above-ground grid, at least apart_m
    from each other: where to look for towers, steeples and stray returns.
    "cells_near_top" counts the cells within 10 m that come within 3 m of
    the top: one or two means a needle (a mast, a wire, noise), hundreds a roof."""
    hh = np.where(np.isfinite(h), h, -np.inf)
    k = min(hh.size, 20000)
    flat = np.argpartition(hh.ravel(), -k)[-k:]
    flat = flat[np.argsort(hh.ravel()[flat])[::-1]]
    picked = []
    for i in flat:
        row, col = divmod(int(i), h.shape[1])
        if not np.isfinite(hh[row, col]):
            break
        e, n = origin[0] + (col + 0.5) * res, origin[1] - (row + 0.5) * res
        if any(math.hypot(e - p["east"], n - p["north"]) < apart_m for p in picked):
            continue
        r = int(10 / res)
        win = hh[max(row - r, 0):row + r + 1, max(col - r, 0):col + r + 1]
        lon, lat = frame.to_wgs84(e, n)
        picked.append({"height_m": round(float(hh[row, col]), 1), "lon": round(float(lon), 6),
                       "lat": round(float(lat), 6), "east": round(e, 1), "north": round(n, 1),
                       "cells_near_top": int((win >= hh[row, col] - 3.0).sum())})
        if len(picked) == count:
            break
    return picked


def report(cfg, spots=()):
    """Build or load the grid and write output/<area>/audit/lidar_grid.json
    and lidar_ndsm.png. Returns the report dict."""
    import shapely
    from rasterio.features import rasterize
    from shapely.geometry import box

    from pixelmedia.projection import city_ground, render_ground_polygon

    res = lidar.RES_M
    dsm, ground, origin, struct = lidar.load_grid(cfg, raw=RAW, processed=PROCESSED)
    cache = lidar.grid_cache_path(cfg, PROCESSED)
    with np.load(cache) as z:
        members = sorted(z.files)
    frame, _ = lidar.lidar_region_local(cfg)

    def to_local(geom):
        return shapely.transform(geom, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))

    def mask_of(geom):
        return rasterize([(geom, 1)], out_shape=dsm.shape, transform=lidar._transform(origin, res), fill=0,
                         dtype="uint8").astype(bool)

    # The ground the frames show: the part of the grid that matters. The
    # area itself is its bbox, cut to the city limits for "clip_to_city"
    seen = to_local(render_ground_polygon(cfg))
    city = city_ground(cfg)
    area = to_local(city if city is not None else box(*cfg["bbox_wgs84"]))
    in_seen, in_area = mask_of(seen), mask_of(area)
    filled = filled_ground(ground)
    h = dsm - filled

    def coverage(mask):
        cells = int(mask.sum())
        return {"cells": cells, "area_km2": round(cells * res * res / 1e6, 3),
                "with_any_return": round(float(np.isfinite(dsm[mask]).mean()), 5),
                "with_ground_return": round(float(np.isfinite(ground[mask]).mean()), 5),
                "with_class1_return": round(float(np.isfinite(struct[mask]).mean()), 5)}

    out = {"area": cfg["name"], "grid": {"file": _rel(cache), "bytes": cache.stat().st_size,
                                         "cells": [int(dsm.shape[1]), int(dsm.shape[0])], "res_m": res,
                                         "origin_local_m": [round(float(origin[0]), 3), round(float(origin[1]), 3)],
                                         "members": members},
           "made_from": lidar.grid_meta(cache),
           "coverage": {"ground_the_frames_show": coverage(in_seen), "area": coverage(in_area),
                        "whole_grid": coverage(np.ones(dsm.shape, bool))},
           "ground_elevation_m": {"area": _stats(ground[in_area]), "ground_the_frames_show": _stats(ground[in_seen])},
           "height_above_ground_m": {"ground_the_frames_show": _stats(h[in_seen], (50, 90, 99, 99.9, 99.99))},
           "tallest": tallest(np.where(in_seen, h, np.nan), origin, res, frame),
           "notes": ["coverage counts 0.5 m cells with at least one kept return; cells with none are mostly open "
                     "water and dark or glass roofs",
                     "height_above_ground_m, tallest and spots subtract a filled ground (filled_ground in "
                     "scripts/04c_fetch_lidar.py): good to about a meter under a large building, worse on steep "
                     "banks, where the difference can turn negative. The scene build measures each building's "
                     "base from the ground around it instead (pixelmedia.lidar.footprint_base)"]}
    if cfg.get("max_height_m"):
        # The frame lattice is laid out for things up to this height; taller
        # ones may be cut off at a frame edge (or are stray returns)
        out["cells_above_max_height_m"] = {"max_height_m": cfg["max_height_m"],
                                           "cells": int((h[in_seen] > cfg["max_height_m"]).sum())}
    marks = []
    for spec in spots:
        lon, lat, *label = spec.split(",", 2)
        e, n = (float(v) for v in frame.to_local(float(lon), float(lat)))
        label = label[0] if label else f"{float(lon):.4f}, {float(lat):.4f}"
        marks.append((e, n, label))
        out.setdefault("spots", []).append({"label": label, "lon": float(lon), "lat": float(lat),
                                            **(spot_heights(dsm, ground, filled, origin, res, e, n) or {})})
    audit = area_dir(cfg, "audit")
    audit.mkdir(parents=True, exist_ok=True)
    title = f"{cfg['name']}: height above ground (m), {res * QUICKLOOK_STEP:g} m per pixel"
    quicklook(dsm, filled, origin, res, inside=seen, outlines=[(seen, (255, 255, 255)), (area, (255, 221, 0))],
              spots=marks, title=title).save(audit / "lidar_ndsm.png", optimize=True)
    (audit / "lidar_grid.json").write_text(json.dumps(out, indent=1) + "\n")
    cov = out["coverage"]["ground_the_frames_show"]
    print(f"  cells with a return inside the ground the frames show: {100 * cov['with_any_return']:.2f}% of "
          f"{cov['cells']:,} ({cov['area_km2']} km²); with a ground return {100 * cov['with_ground_return']:.2f}%")
    print(f"  ground elevation in the area: {out['ground_elevation_m']['area']}")
    print(f"  height above ground: {out['height_above_ground_m']['ground_the_frames_show']}")
    for s in out.get("spots", []):
        print(f"  spot {s['label']}: ground {s.get('ground_m')} m; cells 2 m or more above it: "
              f"{s.get('height_of_cells_2m_or_more')} ({s.get('share_2m_or_more')} of the disk)")
    print(f"-> {_rel(audit / 'lidar_grid.json')}, {_rel(audit / 'lidar_ndsm.png')}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Download an area's LiDAR tiles (see the module docstring).")
    ap.add_argument("--grid", action="store_true", help="also build and cache the height grid")
    ap.add_argument("--report", action="store_true", help="--grid, then write the audit JSON and picture")
    ap.add_argument("--spot", action="append", default=[], metavar="LON,LAT[,LABEL]",
                    help="with --report: heights around this point (repeatable)")
    args = ap.parse_args()
    if args.spot and not args.report:
        ap.error("--spot needs --report")
    cfg = load_config()
    fetch(cfg)
    if args.report:
        report(cfg, args.spot)
    elif args.grid:
        dsm, _, _, _ = lidar.load_grid(cfg, raw=RAW, processed=PROCESSED)
        print(f"  height grid: {dsm.shape[1]:,} x {dsm.shape[0]:,} cells of {lidar.RES_M:g} m, "
              f"{_rel(lidar.grid_cache_path(cfg, PROCESSED))}")


if __name__ == "__main__":
    main()
