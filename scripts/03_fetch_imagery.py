"""Download Pennsylvania's 2021 aerial imagery for the area and cut it into map tiles.

Source: PEMA Orthoimagery Cycle 2 (Pennsylvania Emergency Management Agency,
for the state's NG911 program; produced by NV5 Geospatial), hosted by
Pennsylvania Spatial Data Access (PASDA, Penn State), dataset 5178:
https://www.pasda.psu.edu/uci/DataSummary.aspx?dataset=5178

Vintage: flown over Media on 24 January 2021 (flight lines 9136 to 9138; the
Delaware County delivery as a whole spans 2021-01-24 to 2021-03-19). Leaf-off,
no snow, low winter sun. 0.5 ft (0.152 m) pixels, 8 bit, red, green, blue and
near-infrared, published as JPEG 2000 files of 10,000 x 10,000 ft in
NAD83(HARN) / Pennsylvania South (US survey feet), EPSG:3365.

Licence: no named licence. The FGDC metadata shipped with every file says
"Access_Constraints: No restrictions apply to these data." and
"Use_Constraints: None. [...] Acknowledgement of the organization providing
these data to the public would be appreciated for products derived from these
data." This script reads those two statements out of each download and stops
if they are not the ones it was written for.
Credit: "Aerial imagery: Pennsylvania Emergency Management Agency (PEMA)
orthoimagery, 2021, via PASDA".

Why the files and not PASDA's map services: its Web Mercator tile cache is a
re-rendering of the imagery (about 32 counts brighter and compressed harder),
and its image service silently shrinks any request over 4096 px. The files
are the pixels as published, fetched once, and where they land is decided
and checked here (pixelmedia.datum: a change of projection, no datum shift).
PASDA's cache tiles do land in the same place, within 0.01 to 0.05 m.

What the script does, each step once (rerunning it only checks):

1. Works out which PEMA files the area's map tiles need from the files'
   naming rule, and checks that against PASDA's tile index (layer 4 of the
   pasda/PEMAImagery2021_2023 map service), which also supplies the download
   addresses. Four files cover Media.
2. Downloads each zip (79 MB) to data/raw/imagery_src/PEMA_2021/ and extracts
   the .jp2 and its small sidecar files into a folder of their own.
3. Opens each .jp2 with the georeference stored inside the file and checks it
   against the file's name: 0.5 ft pixels, 20,000 x 20,000, EPSG:3365.
4. Cuts 256 px Web Mercator tiles at the config's imagery_zoom (19: 0.229 m
   on the ground here, from 0.152 m source pixels) for every tile that
   touches the ground the kept frames see, into
   data/raw/imagery/PEMA_2021/19/<y>_<x>.jpg, the layout
   scripts/05_build_scene.py and pixelmedia.nodata read. The files are
   treated as one mosaic, so a tile across a file boundary has no seam. The
   only coordinate operation is a change of map projection (State Plane to
   Web Mercator); the pixels are resampled with a Lanczos filter and stored
   as 4:4:4 JPEG at quality 95; no tone or colour change.
5. Checks the result: every tile present and none blank, and, for one tile
   inside each source file and one on each boundary between them, that the
   tile's content sits where an independent computation puts it
   (pixelmedia.imagery.registration_shift) to within 0.05 m. Only then is the
   area's entry written to data/raw/MANIFEST.json.
6. Writes output/<area>/audit/imagery_check.json (the figures of step 5),
   imagery_mosaic.jpg (the tiles pasted together, 2,000 px wide) and
   imagery_tone.json (mean, median and histograms of the tiles, for later
   tone work).

Usage: PM_AREA=media_borough .venv/bin/python scripts/03_fetch_imagery.py
"""

from __future__ import annotations

import json
import math
import re
import sys
import zipfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np

from pixelmedia import imagery, sources
from pixelmedia.projection import area_dir, load_config, render_extent_wgs84

SERVICE = "PEMA_2021"
# Folder under data/raw for the downloaded files, and prefix of their manifest keys
SRC = f"imagery_src/{SERVICE}"

INDEX_BASE = "https://imagery.pasda.psu.edu/arcgis/rest/services"
INDEX_SERVICE, INDEX_LAYER = "pasda/PEMAImagery2021_2023", 4
LANDING_URL = "https://www.pasda.psu.edu/uci/DataSummary.aspx?dataset=5178"
LICENSE_URL = "https://www.pasda.psu.edu/uci/FullMetadataDisplay.aspx?file=PEMA_Cycle2_2021.xml"
CREDIT = "Aerial imagery: Pennsylvania Emergency Management Agency (PEMA) orthoimagery, 2021, via PASDA"

# The terms this script was written for, as the metadata inside every zip
# states them (<accconst> and the start of <useconst>)
ACCESS_TERMS = "No restrictions apply to these data."
USE_TERMS_START = "None."
USE_TERMS = ("None. However, users should be aware that temporal changes may have occurred since this dataset was "
             "collected and that some parts of these data may no longer represent actual surface conditions. Users "
             "should not use these data for critical applications without a full awareness of their limitations. "
             "Acknowledgement of the organization providing these data to the public would be appreciated for "
             "products derived from these data.")

# The day the flight lines over Media were flown. It is not in the files
# (their metadata gives the whole delivery's range, which is checked against
# it); an area elsewhere in the county would need its own lines looked up.
FLIGHT_DATE = "2021-01-24"
FLIGHT_DATE_SOURCE = ("PASDA flight-line layer PEMA_Imagery_Collection_2018_to_2020/MapServer/6: lines 9136, 9137 and "
                      "9138 cover the area, all 'Flown - Approved' with FlightDat 2021-01-24 (checked 2026-11-24)")

GDAL_CACHE_BYTES = 1 << 30

ZIP_TYPES = ("application/x-zip-compressed", "application/zip", "application/octet-stream")
# Largest size accepted for a file taken out of a zip (the .jp2 files are 81 MB)
MAX_JP2_BYTES = 2 << 30
MAX_SIDECAR_BYTES = 16 << 20
SIDECARS = (".j2w", ".aux", ".jp2.aux.xml", ".xml")

# A cut tile must sit within this distance of the independent computation,
# and match it this well there (a tile cut from the wrong place altogether
# also has a "best" offset; what it lacks is the match)
REGISTRATION_LIMIT_M = 0.05
REGISTRATION_MIN_CORRELATION = 0.98
# Source pixels read around a tile for that check: room to measure an error
# of several metres instead of running off the edge
CHECK_MARGIN_PX = 64
# The check is itself checked: a tile cut from a source deliberately declared
# this many pixels east and north of where it is must be measured as such
CONTROL_SHIFT_PX = 0.66
CONTROL_TOLERANCE_M = 0.005


def license_text(access: str, use: str) -> str:
    return ("No named licence. FGDC metadata shipped with every tile (and published by PASDA): "
            f'"Access_Constraints: {access}" "Use_Constraints: {use}"')


def read_manifest() -> dict:
    return json.loads(sources.MANIFEST.read_text()) if sources.MANIFEST.exists() else {}


def record_if_changed(key: str, entry: dict) -> bool:
    """Write a manifest entry unless the same one is already there, so a rerun
    that changes nothing leaves the manifest (and its fetch times) alone."""
    old = read_manifest().get(key)
    if old is not None and {k: v for k, v in old.items() if k != "fetched_at"} == entry:
        return False
    sources.record(key, entry)
    return True


# ---------------------------------------------------------------- which files


def fetch_index(cfg: dict, z: int) -> tuple[str, list]:
    """PASDA's tile index around the area's map tiles: (raw file name,
    features). Requested in the imagery's own CRS (outSR=3365) and unprojected
    locally, like every NAD83 layer."""
    x0, x1, y0, y1 = imagery.tile_range(cfg)
    west, _, _, north = imagery.tile_bounds(x0, y0, z)
    _, south, east, _ = imagery.tile_bounds(x1, y1, z)
    # About 20 m wider than the map tiles. The server takes this box as WGS84
    # and converts it to the layer's NAD83(HARN) coordinates its own way,
    # which can move it by a metre; a file that only just touches the tiles
    # must not drop out of the answer for that. (Which files are needed is
    # decided by the naming rule; the index only has to list them.)
    pad = 0.0002
    bbox = [round(west - pad, 6), round(south - pad, 6), round(east + pad, 6), round(north + pad, 6)]
    name = f"{SRC}/{cfg['name']}_tile_index.geojson"
    path = sources.fetch_features(
        INDEX_SERVICE, INDEX_LAYER, bbox, name,
        "PEMA Orthoimagery Cycle 2 tile index (PASDA): ids and JPEG 2000 download addresses of the "
        "10,000 ft source tiles around the area's map tiles",
        base_url=INDEX_BASE, server_type="MapServer", order_by="OBJECTID_1", oid_field="OBJECTID_1",
        out_fields=["OBJECTID_1", "TILEID", "JP2_URL"], out_sr=3365,
        license=license_text(ACCESS_TERMS, USE_TERMS), credit=CREDIT,
    )
    return name, json.loads(path.read_text())["features"]


# ---------------------------------------------------------------- one source file


def shipped_terms(folder: Path, stem: str) -> dict:
    """The access and use statements and the acquisition dates in the FGDC
    metadata that came in the zip, read as text (None where absent)."""
    path = folder / f"{stem}.xml"
    text = path.read_text(errors="replace") if path.exists() else ""

    def tag(name):
        m = re.search(rf"<{name}>(.*?)</{name}>", text, re.S)
        return " ".join(m.group(1).split()) if m else None

    def date(name):
        m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", tag(name) or "")
        return "-".join(m.groups()) if m else None

    return {"access": tag("accconst"), "use": tag("useconst"), "begin": date("begdate"), "end": date("enddate")}


def sidecar_grids(folder: Path, stem: str) -> dict:
    """The pixel grid according to the sidecar files, as (a, b, c, d, e, f)
    like pixelmedia.imagery.tile_affine: the world file (.j2w, which gives the
    centre of the first pixel) and GDAL's .jp2.aux.xml. They are not used to
    place anything; they are compared with the file's own georeference."""
    found = {}
    world = folder / f"{stem}.j2w"
    if world.exists():
        try:
            a, d, b, e, cx, cy = (float(v) for v in world.read_text(errors="replace").split()[:6])
            found["world_file"] = [a, b, cx - a / 2 - b / 2, d, e, cy - d / 2 - e / 2]
        except ValueError:
            found["world_file"] = None
    aux = folder / f"{stem}.jp2.aux.xml"
    if aux.exists():
        m = re.search(r"<GeoTransform>([^<]+)</GeoTransform>", aux.read_text(errors="replace"))
        try:
            c, a, b, f, d, e = (float(v) for v in m.group(1).split(","))
            found["aux_xml"] = [a, b, c, d, e, f]
        except (AttributeError, ValueError):
            found["aux_xml"] = None
    return found


def fetch_source(tile_id: str, url: str, stack: ExitStack):
    """Download, extract, open and check one PEMA file, and record it.
    Returns (open rasterio dataset, manifest key, manifest entry). The
    dataset is closed when `stack` is."""
    stem = imagery.pema_stem(tile_id)
    src_dir = sources.RAW / SRC
    zip_path, folder, key = src_dir / f"{stem}.zip", src_dir / stem, f"{SRC}/{stem}.zip"
    known = read_manifest().get(key)

    if sources.download(url, zip_path, expect_content_type=ZIP_TYPES):
        print(f"{stem}.zip: downloaded {zip_path.stat().st_size:,} bytes")
    size, digest = zip_path.stat().st_size, sources.sha256_file(zip_path)
    if known and (known.get("bytes"), known.get("sha256")) != (size, digest):
        raise SystemExit(f"{zip_path} is not the file data/raw/MANIFEST.json records for it "
                         f"({size:,} bytes, sha256 {digest[:16]}...). Delete it and the folder {folder.name}/ "
                         "to download again.")

    jp2 = f"{stem}.jp2"
    wanted = {jp2: MAX_JP2_BYTES, **{stem + ext: MAX_SIDECAR_BYTES for ext in SIDECARS}}
    if folder.exists():
        extracted = {name: {"bytes": (folder / name).stat().st_size, "sha256": sources.sha256_file(folder / name)}
                     for name in wanted if (folder / name).is_file()}
        if jp2 not in extracted or (known and known.get("extracted") != extracted):
            raise SystemExit(f"{folder} does not hold what was extracted from {zip_path.name}. "
                             "Delete the folder to extract it again.")
    else:
        extracted, _ = imagery.extract_members(zip_path, folder, wanted, required=[jp2])
        print(f"{stem}.zip: extracted {', '.join(sorted(extracted))}")
    with zipfile.ZipFile(zip_path) as archive:
        left = sorted(n for n in archive.namelist() if not n.endswith("/") and PurePosixPath(n).name not in extracted)

    terms = shipped_terms(folder, stem)
    if terms["access"] is not None or terms["use"] is not None:
        if terms["access"] != ACCESS_TERMS or not (terms["use"] or "").startswith(USE_TERMS_START):
            raise SystemExit(f"{stem}.xml states terms this script was not written for: access {terms['access']!r}, "
                             f"use {terms['use']!r}. Read them before using this imagery.")

    ds = stack.enter_context(imagery.open_pema_jp2(folder / jp2, tile_id))  # checks the grid against the name
    grid = [float(v) for v in tuple(ds.transform)[:6]]
    sidecars = sidecar_grids(folder, stem)
    for name, stated in sidecars.items():
        if stated is None or max(abs(a - b) for a, b in zip(stated, grid)) > 1e-6:
            raise SystemExit(f"{folder.name}: the {name} sidecar states the grid {stated}, the .jp2 itself {grid}")
    georeference = {
        "read_from": "the GeoJP2 box inside the .jp2 (sidecar files are not consulted)",
        "crs": ds.crs.to_string(),
        "transform": grid,
        "width": ds.width, "height": ds.height, "bands": ds.count, "dtype": ds.dtypes[0],
        "bounds_ft": list(imagery.pema_tile_bounds(tile_id)),
        "agrees_with": ["the tile name"] + [n.replace("_", " ") for n in sorted(sidecars)],
    }
    entry = {
        "description": f"PEMA Orthoimagery Cycle 2 (2020-2021), Delaware County delivery, tile {tile_id}: 0.5 ft, "
                       "8-bit red/green/blue/near-infrared JPEG 2000 in NAD83(HARN) / Pennsylvania South (ftUS), "
                       "as published by PASDA",
        "url": url,
        "bytes": size,
        "sha256": digest,
        "license": license_text(terms["access"] or ACCESS_TERMS, terms["use"] or USE_TERMS),
        "license_read_from": (f"{stem}.xml inside the zip" if terms["access"]
                              else "PASDA's metadata page (no metadata file in the zip)"),
        "license_evidence_url": LICENSE_URL,
        "credit": CREDIT,
        "landing_url": LANDING_URL,
        "flight_date": FLIGHT_DATE,
        "delivery_acquisition_range": [terms["begin"], terms["end"]],
        "extracted_to": f"{SRC}/{stem}/",
        "extracted": extracted,
        "left_in_zip": left,
        "georeference": georeference,
    }
    if terms["begin"] and terms["end"] and not terms["begin"] <= FLIGHT_DATE <= terms["end"]:
        raise SystemExit(f"{stem}.xml gives acquisition dates {terms['begin']} to {terms['end']}; "
                         f"the flight date recorded for the area is {FLIGHT_DATE}")
    record_if_changed(key, entry)
    print(f"{stem}: {size:,} bytes, {georeference['crs']}, origin ({grid[2]:,.0f}, {grid[5]:,.0f}) ft, "
          f"{ds.width} x {ds.height} px of {abs(grid[0])} ft")
    return ds, key, entry


# ---------------------------------------------------------------- checks


def registration_tiles(mosaic, tiles, figures, z) -> dict:
    """The tiles to test registration on: for every set of source files a
    tile is cut from (one file alone, two across a boundary, four at a
    corner), the tile of that kind with the most two-directional texture.
    {(file ids...): (x, y)}"""
    best: dict[tuple, tuple] = {}
    for x, y in tiles:
        figure = figures.get(f"{y}_{x}.jpg")
        if figure is None:
            continue
        key = tuple(mosaic.touching(*imagery.tile_source_window(x, y, z, mosaic.transform)))
        if key not in best or figure["texture"] > best[key][1]:
            best[key] = ((x, y), figure["texture"])
    return {key: tile for key, (tile, _) in sorted(best.items(), key=lambda kv: (len(kv[0]), kv[0]))}


def check_inputs(mosaic, out_dir, x, y, z):
    """(the stored tile, the source pixels around it, their grid)."""
    from PIL import Image

    with Image.open(out_dir / f"{y}_{x}.jpg") as image:
        tile = np.asarray(image.convert("RGB"))
    window = imagery.tile_source_window(x, y, z, mosaic.transform, margin_px=CHECK_MARGIN_PX)
    if not mosaic.covers(*window):  # at the very edge of the source: the cutting window itself
        window = imagery.tile_source_window(x, y, z, mosaic.transform)
    col, row, width, height = window
    return tile, mosaic.read(col, row, width, height), imagery.window_transform(mosaic.transform, col, row)


def check_registration(mosaic, out_dir, tiles, figures, z) -> dict:
    """Measure where the content of the test tiles sits against the direct
    computation, and run the control."""
    results, control = [], None
    for cut_from, (x, y) in registration_tiles(mosaic, tiles, figures, z).items():
        tile, pixels, grid = check_inputs(mosaic, out_dir, x, y, z)
        label = f"tile {y}_{x} ({' + '.join(cut_from)})"
        try:
            found = imagery.registration_shift(tile, pixels, grid, x, y, z)
        except ValueError as exc:
            # the search for the best match walked off the pixels read: the tile is metres out
            results.append({"tile": [x, y], "cut_from": list(cut_from), "shift_m": None, "error": str(exc),
                            "passed": False})
            print(f"  {label}: no match within the pixels read ({exc})")
        else:
            ok = found["shift_m"] < REGISTRATION_LIMIT_M and found["correlation"] >= REGISTRATION_MIN_CORRELATION
            results.append({"tile": [x, y], "cut_from": list(cut_from),
                            **{k: round(v, 4) for k, v in found.items() if k != "offset_px"}, "passed": ok})
            print(f"  {label}: content {found['east_m']:+.4f} m east, {found['north_m']:+.4f} m north of the direct "
                  f"computation; difference {found['rms_dn']:.2f} DN rms, correlation {found['correlation']:.4f}")
        if control is None and len(cut_from) == 1:
            # The same tile cut again from the source declared 0.66 px east
            # and north of where it is: the measurement must say exactly that
            displaced = imagery.window_transform(grid, CONTROL_SHIFT_PX, -CONTROL_SHIFT_PX)
            moved = imagery.cut_tile(pixels, displaced, x, y, z)
            seen = imagery.registration_shift(moved, pixels, grid, x, y, z)
            a, _, _, _, e, _ = grid
            foot = imagery.US_SURVEY_FOOT_M
            expected = (CONTROL_SHIFT_PX * a * foot, -CONTROL_SHIFT_PX * e * foot)
            error = math.hypot(seen["east_m"] - expected[0], seen["north_m"] - expected[1])
            control = {"tile": [x, y],
                       "what": f"the tile cut again from the source declared {CONTROL_SHIFT_PX} px east and "
                               f"{CONTROL_SHIFT_PX} px north of where it is",
                       "expected_east_m": round(expected[0], 4), "expected_north_m": round(expected[1], 4),
                       "measured_east_m": round(seen["east_m"], 4), "measured_north_m": round(seen["north_m"], 4),
                       "error_m": round(error, 4), "passed": error <= CONTROL_TOLERANCE_M}
            print(f"  control: a cut displaced {expected[0]:+.4f} m east, {expected[1]:+.4f} m north on purpose is "
                  f"measured at {seen['east_m']:+.4f} / {seen['north_m']:+.4f} m")
    shifts = [r["shift_m"] for r in results if r["shift_m"] is not None]
    return {
        "limit_m": REGISTRATION_LIMIT_M,
        "least_correlation": REGISTRATION_MIN_CORRELATION,
        "method": "pixelmedia.imagery.registration_shift: the stored tile against the source sampled directly at the "
                  "tile's pixel positions (Web Mercator formulas, datum.from_lonlat, bilinear lookup; no GDAL), "
                  "searching for the sampling offset of best match. east/north are along the source grid's axes.",
        "tiles": results,
        "max_shift_m": max(shifts) if len(shifts) == len(results) and shifts else None,
        "control": control,
        "passed": bool(results) and all(r["passed"] for r in results) and bool(control and control["passed"]),
    }


def software() -> dict:
    import PIL
    import pyproj
    import rasterio

    return {"rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
            "proj_in_rasterio": getattr(rasterio, "__proj_version__", None),
            "pyproj": pyproj.__version__, "proj_in_pyproj": pyproj.proj_version_str,
            "pillow": PIL.__version__, "numpy": np.__version__}


# ---------------------------------------------------------------- main


def main():
    import rasterio

    cfg = load_config()
    if imagery.service(cfg) != SERVICE:
        raise SystemExit(f"{cfg['name']}: this script cuts {SERVICE} tiles; the config's imagery service is "
                         f"{imagery.service(cfg)!r}")
    z = cfg["imagery_zoom"]
    x0, x1, y0, y1 = imagery.tile_range(cfg)
    tiles = imagery.area_tiles(cfg)
    out_dir = imagery.tiles_dir(cfg)
    area_key = imagery.manifest_key(cfg)
    print(f"{cfg['name']}: {len(tiles)} tiles at z{z} touch the ground the frames see "
          f"(range x {x0}-{x1}, y {y0}-{y1}: {(x1 - x0 + 1) * (y1 - y0 + 1)} in the box)")

    # 1. Which source files: the naming rule, checked against PASDA's index
    needed = imagery.pema_tiles_needed(tiles, z)
    index_name, index = fetch_index(cfg, z)
    urls = imagery.pema_sources(index, needed)
    print(f"source tiles (naming rule, confirmed by the index): {', '.join(needed)}")

    # How the tiles are cut. Tiles on disk are never cut again, so a folder
    # cut with other settings must not be continued or relabelled.
    cut = {
        "resampling": imagery.RESAMPLING,
        "kernel_scale": "fixed per tile (XSCALE/YSCALE at the tile centre)",
        "transform_tolerance_px": 0,
        "bands": [1, 2, 3],
        "source_margin_px": imagery.SOURCE_MARGIN_PX,
        "tile_px": imagery.TILE_PX,
        "jpeg_quality": imagery.JPEG_QUALITY,
        "jpeg_chroma_subsampling": "4:4:4",
    }
    for key, entry in read_manifest().items():
        if (key.startswith("imagery/") and key.endswith(f"/{SERVICE}/{z}") and isinstance(entry, dict)
                and entry.get("cut") not in (None, cut)):
            raise SystemExit(f"{out_dir} holds tiles cut with other settings ({key}: {entry['cut']}). "
                             "Delete the folder and those manifest entries to cut them again.")

    with ExitStack() as stack:
        # PAM off: GDAL neither reads nor writes .aux.xml files next to the
        # raw files. The block cache holds decoded 4096 px blocks of the
        # .jp2 files (67 MB each with four bands); without room for a row of
        # them every read decodes the same blocks again, three times slower.
        # rasterio takes this number in bytes, not GDAL's megabytes.
        stack.enter_context(rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_CACHEMAX=GDAL_CACHE_BYTES))

        # 2-3. Download, extract, open and check each file
        datasets, source_keys, entries = {}, [], {}
        for tile_id in needed:
            datasets[tile_id], key, entries[tile_id] = fetch_source(tile_id, urls[tile_id], stack)
            source_keys.append(key)
        terms = {(e["license"]) for e in entries.values()}
        if len(terms) != 1:
            raise SystemExit("the source tiles state different terms; read them before using this imagery")
        mosaic = imagery.pema_mosaic(datasets)

        # 4. Cut the tiles that are not on disk yet
        shown = [0]

        def progress(counts):
            done = counts["written"] + counts["existing"] + counts["without_coverage"]
            if done // 200 > shown[0] // 200 or done == len(tiles):
                print(f"  {done}/{len(tiles)}", file=sys.stderr)
            shown[0] = done

        counts = imagery.cut_tiles(mosaic, tiles, z, out_dir, report=progress)
        print(f"tiles: {counts['written']} cut, {counts['existing']} already on disk, "
              f"{counts['without_coverage']} outside the source")

        # 5. Check: all there, none blank, and in the right place
        missing = [[x, y] for x, y in tiles
                   if not (out_dir / f"{y}_{x}.jpg").exists() and not (out_dir / f"{y}_{x}.none").exists()]
        on_disk = [out_dir / f"{y}_{x}.jpg" for x, y in tiles if (out_dir / f"{y}_{x}.jpg").exists()]
        figures, histograms = imagery.scan_tiles(on_disk)
        blank = sorted(name for name, f in figures.items() if imagery.is_blank(f))
        dullest = min(figures.items(), key=lambda kv: kv[1]["luma_std"]) if figures else None
        print("registration (stored tile against the source sampled directly at its pixel positions):")
        registration = check_registration(mosaic, out_dir, tiles, figures, z)

    mid_latitude = (cfg["bbox_wgs84"][1] + cfg["bbox_wgs84"][3]) / 2
    ground_px_m = imagery.tile_pixel_size(z) * math.cos(math.radians(mid_latitude))
    source_px_m = imagery.PEMA_PIXEL_FT * imagery.US_SURVEY_FOOT_M
    check = {
        "area": cfg["name"], "service": SERVICE, "zoom": z,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tiles": {
            "needed": len(tiles),
            "rule": "tiles that intersect projection.render_ground_polygon (the ground the kept frames see, plus 50 m)",
            "tile_x_range": [x0, x1], "tile_y_range": [y0, y1],
            "tiles_in_the_range_box": (x1 - x0 + 1) * (y1 - y0 + 1),
            "on_disk": len(on_disk),
            "without_coverage": counts["without_coverage"],
            "missing": missing,
            "blank": blank,
            "blank_rule": f"luminance standard deviation under {imagery.BLANK_LUMA_STD} DN, or more than "
                          f"{imagery.BLANK_FILL_FRACTION:.0%} of the pixels black (<= 2) or white (>= 253)",
            "least_varied_tile": ({"file": dullest[0], **{k: round(v, 3) for k, v in dullest[1].items()}}
                                  if dullest else None),
            "cut_this_run": counts["written"],
            "bytes_on_disk": sum(p.stat().st_size for p in on_disk),
            "pixel_m": {"source": round(source_px_m, 4), "tile_on_the_ground": round(ground_px_m, 4)},
        },
        "source_tiles": {tile_id: {"zip": f"{SRC}/{imagery.pema_stem(tile_id)}.zip", "bytes": e["bytes"],
                                   "sha256": e["sha256"], **e["georeference"]} for tile_id, e in entries.items()},
        "registration": registration,
    }
    check["passed"] = not missing and not blank and registration["passed"]
    audit = area_dir(cfg, "audit")
    audit.mkdir(parents=True, exist_ok=True)
    (audit / "imagery_check.json").write_text(json.dumps(check, indent=2) + "\n")
    if not check["passed"]:
        raise SystemExit(f"imagery check FAILED ({len(missing)} missing, {len(blank)} blank, registration "
                         f"{'ok' if registration['passed'] else 'NOT ok'}); see {audit / 'imagery_check.json'}. "
                         f"No manifest entry was written for {area_key}.")
    print(f"check passed: {len(on_disk)} tiles, none missing, none blank; largest shift "
          f"{registration['max_shift_m']:.4f} m (limit {REGISTRATION_LIMIT_M} m)")

    # The area's manifest entry: the keys 05_build_scene.py and nodata.py
    # read (the tile range), and where the pixels came from
    old = read_manifest().get(area_key) or {}
    entry = {
        "description": f"PEMA Orthoimagery Cycle 2 (Pennsylvania Emergency Management Agency; flown {FLIGHT_DATE} "
                       f"over Media; {imagery.PEMA_PIXEL_FT} ft pixels), cut into {imagery.TILE_PX} px Web Mercator "
                       f"tiles at zoom {z} (about {ground_px_m:.3f} m on the ground) for the ground the kept "
                       "frames see",
        "tile_url_template": "none: these tiles are not downloaded from a tile server. scripts/03_fetch_imagery.py "
                             f"cuts them from the JPEG 2000 files under source_tiles into imagery/{SERVICE}/{z}/"
                             "{y}_{x}.jpg",
        "zoom": z,
        "tile_x_range": [x0, x1],
        "tile_y_range": [y0, y1],
        "tile_count": len(tiles),
        "tiles_without_coverage": counts["without_coverage"],
        "bbox_wgs84": [round(v, 7) for v in render_extent_wgs84(cfg)],
        "source_tiles": source_keys,
        "source_index": index_name,
        "flight_date": FLIGHT_DATE,
        "flight_date_source": FLIGHT_DATE_SOURCE,
        "resampling": f"{imagery.RESAMPLING} (GDAL warp kernel, widened by the reduction ratio: "
                      f"{source_px_m:.4f} m source pixels to {ground_px_m:.4f} m tile pixels)",
        "coordinates": f"source declared as {imagery.PEMA_CRS}'s projection on the working datum "
                       "(pixelmedia.datum.projected_crs_on_working_datum) and warped to EPSG:3857: map projection "
                       "only, no datum transformation; source georeference read from inside each .jp2",
        "cut": cut,
        # the versions that cut the tiles: kept from the earlier entry when this run cut none
        "software": software() if counts["written"] or "software" not in old else old["software"],
        "license": next(iter(terms)),
        "license_evidence_url": LICENSE_URL,
        "credit": CREDIT,
    }
    if record_if_changed(area_key, entry):
        print(f"manifest: wrote {area_key}")

    # The readers' own view of the result
    from pixelmedia import nodata

    gaps = nodata.missing_tile_boxes(cfg)
    if len(gaps) != counts["without_coverage"]:
        raise SystemExit(f"pixelmedia.nodata finds {len(gaps)} tiles without imagery; "
                         f"expected {counts['without_coverage']}")

    # 6. For the audit: the tiles pasted together, and their tone as it is
    thumbnail = imagery.mosaic_thumbnail(out_dir, (x0, x1, y0, y1), width=2000)
    thumbnail.save(audit / "imagery_mosaic.jpg", quality=90)
    tone = {
        "area": cfg["name"], "service": SERVICE, "zoom": z, "flight_date": FLIGHT_DATE,
        "pixels": f"every pixel of the {len(on_disk)} tiles cut for the area (the tiles that touch the ground the "
                  "frames see), as stored: decoded from the JPEG files, no correction applied",
        "tile_count": len(on_disk),
        **imagery.tone_statistics(histograms),
    }
    (audit / "imagery_tone.json").write_text(json.dumps(tone) + "\n")
    print(f"tone as stored: mean RGB {tone['mean_rgb']}, median RGB {tone['median_rgb']}, "
          f"luminance mean {tone['luminance_mean']}, median {tone['luminance_median']}")
    print(f"audit: {audit / 'imagery_check.json'}, {audit / 'imagery_mosaic.jpg'} "
          f"({thumbnail.width} x {thumbnail.height}), {audit / 'imagery_tone.json'}")


if __name__ == "__main__":
    main()
