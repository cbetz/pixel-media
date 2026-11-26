"""Download the building outlines for the area, from three sources.

No single open source draws Media's buildings well, so three are fetched and
scripts/01b_merge_footprints.py combines them into the file the scene build
reads. Each raw file covers the whole ground the kept frames see
(projection.render_ground_polygon), not only the borough.

1. data/raw/<area>_buildings_microsoft.geojson - the base outlines.
   Microsoft GlobalMLBuildingFootprints, release 2026-11-12: polygons a
   neural network drew from Bing aerial imagery (2014-2024; no date per
   building), each with an estimated `height` in metres (null for about one
   in fourteen) and a `confidence` (null for every Media polygon). They sit closest
   to the roof edges in the 2024 LiDAR of the open sources, but attached
   houses and whole block faces come as one polygon, and about one building
   in twelve is missing.
   The release is published as one gzip file of GeoJSON lines per zoom-9 map
   tile ("quadkey"). The tiles the area needs are computed, looked up in the
   release index, downloaded once into data/raw/cache/microsoft_buildings/
   (35 and 50 MB for Media) and filtered to the features that intersect the
   ground polygon. Those are written exactly as published, one feature per
   line: true WGS84 coordinates, about 1.1 m from the pipeline's working
   frame (pixelmedia.datum). The shift is applied by 01b, not here.
   License: Community Data License Agreement - Permissive, Version 2.0
   (CDLA-Permissive-2.0), text at https://cdla.dev/permissive-2-0/. It asks
   for no credit on a map, but its text must be made available with any copy
   of the data that is shared. Credit used: "Building footprints: Microsoft
   GlobalMLBuildingFootprints".

2. data/raw/<area>_buildings_dvrpc.geojson - fill-in where Microsoft has
   nothing (garages, parking decks, the water tanks, missed houses).
   Delaware Valley Regional Planning Commission, "2015 Impervious Surface -
   Delaware County, PA", the features of class 'Building': outlines captured
   in 2013 from 2010 aerials and updated with 2015 aerials, with
   `height_estimate` in feet (90th percentile of a LiDAR surface model of
   that time) and `height_std`. It is 2015 data: some buildings have since
   been demolished and newer ones are absent.
   The layer is held in a NAD83 projection, so it is requested as
   outSR=6565 and unprojected locally (sources.fetch_features, datum): the
   server's own outSR=4326 moves it 0.9 m north. The file is in the working
   frame as it is.
   License: DVRPC Data License, https://catalog.dvrpc.org/dvrpc_data_license.html
   (credit required). Credit: "Building outlines: Delaware Valley Regional
   Planning Commission (DVRPC)".

3. data/raw/<area>_buildings_osm.json - OpenStreetMap buildings, used only to
   cut block faces into their separate buildings and for names and tags.
   Every way and relation with a `building` tag in the extent's bounding
   box, as Overpass JSON with tags and geometry. OSM is the only source that
   draws the State Street storefronts one by one, but it has no buildings at
   all for whole neighbourhoods. True WGS84, like Microsoft.
   License: ODbL 1.0. Credit: "(c) OpenStreetMap contributors".

Every file is written once and recorded in data/raw/MANIFEST.json; delete a
file to fetch it again.

Usage: PM_AREA=media_borough uv run python scripts/01_fetch_buildings.py
"""

import gzip
import json

from pixelmedia import footprints, sources
from pixelmedia.projection import load_config, render_extent_wgs84, render_ground_polygon

# ---------------------------------------------------------------- Microsoft

MS_RELEASE = "2026-11-12"
MS_INDEX = f"https://bfppub.blob.core.windows.net/%24web/{MS_RELEASE}/dataset-links.csv"
# The index lists each region's tiles separately; where two regions meet, a
# quadkey has a row for each
MS_LOCATION = "UnitedStates"
# Tiles are chosen for the ground polygon grown by this much (about 250 m
# east-west, 330 m north-south): a building is filed under one tile only, so
# one reaching into the polygon across a tile edge is in the next tile's
# file. In Media's two tiles, buildings reach up to 0.0021 degrees (237 m)
# past their tile's edge, and 1,600 of each have their centre outside it
MS_TILE_MARGIN_DEG = 0.003
MS_LANDING = "https://github.com/microsoft/GlobalMLBuildingFootprints"
MS_LICENSE = "Community Data License Agreement - Permissive, Version 2.0 (CDLA-Permissive-2.0)"
MS_LICENSE_TEXT = "https://cdla.dev/permissive-2-0/"
MS_LICENSE_NOTE = ("Stated in the README (section License) and the LICENSE file of " + MS_LANDING + ". "
                   "Section 2.1: the text of the agreement must be made available with any copy of the data "
                   "that is shared; no credit is required on a map.")
MS_CREDIT = "Building footprints: Microsoft GlobalMLBuildingFootprints"
# An HTML error page sent with HTTP 200 must not be saved as data
MS_CONTENT_TYPES = ("application/octet-stream", "application/gzip", "application/x-gzip", "text/csv")

# ---------------------------------------------------------------- DVRPC

DVRPC_BASE = "https://arcgis.dvrpc.org/portal/rest/services"
DVRPC_SERVICE = "structures/impervious_2015_delaware"
# Asked for by name. The layer has nothing else but the shape's own area and
# length, and naming the fields keeps anything added later out of the file
DVRPC_FIELDS = ["objectid", "class", "height_estimate", "height_std"]
DVRPC_LICENSE = ('DVRPC Data License, https://catalog.dvrpc.org/dvrpc_data_license.html: "Recipients of DVRPC '
                 "digital files: will credit DVRPC as the source when this data is utilized in analyses, maps, "
                 'publications, reports, presentations, and/or other resources and materials"')
DVRPC_CREDIT = "Building outlines: Delaware Valley Regional Planning Commission (DVRPC)"


def _manifest() -> dict:
    return json.loads(sources.MANIFEST.read_text()) if sources.MANIFEST.exists() else {}


def _on_disk(out_name: str, bbox) -> bool:
    """Is the raw file already there? Then it is kept (raw files are
    immutable), unless it was fetched for another extent, which stops the
    run: the same rule as sources.fetch_features."""
    if not (sources.RAW / out_name).exists():
        return False
    prior = _manifest().get(out_name, {}).get("bbox_wgs84")
    if prior is not None and [round(v, 7) for v in prior] != [round(v, 7) for v in bbox]:
        raise SystemExit(f"{out_name} was fetched for bbox {prior}, not {list(bbox)}. "
                         "Delete it (and its manifest entry will be replaced) to re-fetch.")
    print(f"{out_name} already downloaded; raw files are immutable, skipping")
    return True


def _cached(url: str, dest, description: str, **extra) -> dict:
    """Download `url` to `dest` unless it is there, and make sure the
    manifest has its entry (url, bytes, sha256). Returns that entry."""
    key = dest.relative_to(sources.RAW).as_posix()
    fresh = sources.download(url, dest, expect_content_type=MS_CONTENT_TYPES)
    entry = _manifest().get(key)
    if fresh or entry is None:
        entry = {"description": description, "url": url, "bytes": dest.stat().st_size,
                 "sha256": sources.sha256_file(dest), "license": MS_LICENSE, "license_text": MS_LICENSE_TEXT,
                 "license_note": MS_LICENSE_NOTE, "credit": MS_CREDIT, **extra}
        sources.record(key, entry)
        print(f"{key}: {entry['bytes']:,} bytes" + ("" if fresh else " (already on disk; manifest entry added)"))
    return entry


def fetch_microsoft(cfg: dict):
    out_name = f"{cfg['name']}_buildings_microsoft.geojson"
    ground = render_ground_polygon(cfg)
    bbox = list(ground.bounds)
    if _on_disk(out_name, bbox):
        return
    cache = sources.RAW / "cache" / "microsoft_buildings"
    index = cache / f"{MS_RELEASE}_dataset-links.csv"
    _cached(MS_INDEX, index, f"Microsoft GlobalMLBuildingFootprints release {MS_RELEASE}: index of the release's "
            "files (Location, QuadKey, Url, Size, UploadDate)", release=MS_RELEASE)

    quadkeys = footprints.quadkeys_for(ground, margin_deg=MS_TILE_MARGIN_DEG)
    rows = footprints.index_rows(index.read_text(encoding="utf-8"), quadkeys, MS_LOCATION)
    absent = sorted(set(quadkeys) - {r["quadkey"] for r in rows})
    print(f"{cfg['name']}: zoom-{footprints.MS_ZOOM} quadkeys {', '.join(quadkeys)}"
          + (f" (not in the index for {MS_LOCATION}: {', '.join(absent)})" if absent else ""))
    if not rows:
        raise SystemExit(f"the release index has no {MS_LOCATION} file for quadkeys {quadkeys}")

    kept, tiles = [], []
    for row in rows:
        dest = cache / f"{MS_RELEASE}_{MS_LOCATION}_{row['quadkey']}.csv.gz"
        entry = _cached(row["url"], dest, f"Microsoft GlobalMLBuildingFootprints release {MS_RELEASE}, "
                        f"{MS_LOCATION}, quadkey {row['quadkey']}: gzip of GeoJSON lines, one building per line, "
                        "true WGS84", release=MS_RELEASE, quadkey=row["quadkey"])
        # The whole file is read, so a truncated or corrupt download fails
        # here (gzip checks its CRC at the end) instead of yielding a short list
        with gzip.open(dest, "rt", encoding="utf-8") as lines:
            found, stats = footprints.lines_intersecting(lines, ground)
        if stats["unreadable"]:
            print(f"  warning: {stats['unreadable']} lines of {dest.name} are not readable GeoJSON; left out")
        print(f"  quadkey {row['quadkey']}: {stats['lines']:,} buildings in the file, "
              f"{len(found):,} intersect the area")
        kept.extend(found)
        tiles.append({"quadkey": row["quadkey"], "url": row["url"], "file": dest.relative_to(sources.RAW).as_posix(),
                      "bytes": entry["bytes"], "sha256": entry["sha256"], "lines": stats["lines"],
                      "unreadable_lines": stats["unreadable"], "kept": len(found)})
    if not kept:
        raise SystemExit(f"no Microsoft building intersects the area (quadkeys {quadkeys}); nothing written")

    # One published line per feature, untouched: the file can be checked
    # against the release line by line
    text = '{"type":"FeatureCollection","features":[\n' + ",\n".join(kept) + "\n]}\n"
    features = json.loads(text)["features"]  # must parse, and to the same number of features
    if len(features) != len(kept) or any(f.get("type") != "Feature" for f in features):
        raise SystemExit(f"{out_name}: the filtered lines are not {len(kept)} GeoJSON features; nothing written")
    out = sources.RAW / out_name
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    heights = [(f.get("properties") or {}).get("height") for f in features]
    sources.record(out_name, {
        "description": f"Microsoft GlobalMLBuildingFootprints release {MS_RELEASE}: the buildings that intersect "
                       "the ground the area's frames see, exactly as published (one published line per feature)",
        "landing_page": MS_LANDING,
        "index_url": MS_INDEX,
        "release": MS_RELEASE,
        "location": MS_LOCATION,
        "source_files": tiles,
        "filter": "features whose polygon intersects pixelmedia.projection.render_ground_polygon(cfg) (the kept "
                  f"frames' ground + 50 m); tiles chosen for that polygon grown by {MS_TILE_MARGIN_DEG} degrees",
        "bbox_wgs84": bbox,
        "feature_count": len(features),
        "with_height": sum(1 for h in heights if isinstance(h, (int, float)) and h > 0),
        "coordinates": "true WGS84 longitude/latitude as published, NOT in the pipeline's working frame; "
                       "scripts/01b_merge_footprints.py applies pixelmedia.datum.wgs84_to_working",
        "sha256": sources.sha256_file(out),
        "license": MS_LICENSE,
        "license_text": MS_LICENSE_TEXT,
        "license_note": MS_LICENSE_NOTE,
        "credit": MS_CREDIT,
    })
    print(f"{out_name}: {len(features)} features")


def fetch_dvrpc(cfg: dict):
    sources.fetch_area_features(
        cfg, DVRPC_SERVICE, 0, "buildings_dvrpc",
        "DVRPC 2015 Impervious Surface - Delaware County, PA: features of class 'Building' "
        "(outlines from 2010 and 2015 aerials; height_estimate in feet)",
        base_url=DVRPC_BASE,
        where="class='Building'",
        out_fields=DVRPC_FIELDS,
        # A NAD83 layer: taken in State Plane feet and unprojected locally,
        # which puts it in the working frame with no datum operation
        out_sr=6565,
        # Paged by object id, not by offset: with resultOffset this server
        # returned the same feature on two pages (objectid 148806, Nov. 24,
        # 2026), which fetch_features refuses. "objectid > last" pages
        # cannot skip or repeat a feature
        paging="oid",
        # This server's count-only query tests a projected envelope and can
        # report features that do not intersect the query shape (3,796
        # against 3,770 for a box around Media), so a difference is printed
        # and recorded rather than treated as a failed download
        count_check="warn",
        clip=True,
        license=DVRPC_LICENSE,
        credit=DVRPC_CREDIT,
    )


def fetch_osm(cfg: dict):
    west, south, east, north = render_extent_wgs84(cfg)
    box = f"{south},{west},{north},{east}"
    # "out geom" and not "out tags geom": the shorter form prints a relation
    # without its member ways, and the courthouse (a multipolygon relation
    # with four light wells) could not be built from it. No "meta": the
    # mappers' user names are not needed and are not stored
    query = f'[out:json][timeout:180];(way["building"]({box});relation["building"]({box}););out geom;'
    sources.fetch_overpass(query, [west, south, east, north], f"{cfg['name']}_buildings_osm.json",
                           "OpenStreetMap buildings (ways and relations with a building tag; tags and geometry) "
                           "via Overpass; true WGS84", strip_contact=True)


def main():
    cfg = load_config()
    fetch_microsoft(cfg)
    fetch_dvrpc(cfg)
    fetch_osm(cfg)


if __name__ == "__main__":
    main()
