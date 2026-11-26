"""Download OpenStreetMap street, road and path centrelines for the area.

Used to find each building's street-facing walls, where porch and storefront
bands are painted (facades.front_dirs; load_streets in
scripts/05_build_scene.py reads the lines). The original pipeline took the
City of Philadelphia's centerline layer. Delaware County publishes none with
a stated licence; OpenStreetMap has 33 km of streets inside the borough,
plus service roads and footways.

Source: OpenStreetMap through the Overpass API (overpass-api.de): the live
map at the time of the fetch (the manifest records the reply's
timestamp_osm_base). License: ODbL 1.0; credit "© OpenStreetMap
contributors".

Fetched: every way whose `highway` tag is in STREET_CLASSES, the ways a car,
a bus or a person on foot can use. That is streets and roads of every class,
service roads (driveways, parking aisles, alleys) and tracks, and footways,
paths, steps and cycleways. Ways that are only planned or being built
(`proposed`, `construction`) are not, nor are things that are not ways to
travel along (platforms, rest areas, corridors inside buildings).

Writes
- data/raw/<area>_streets_overpass.json: the Overpass reply with every tag
  of every way but the contact and address tags (phone, website, addr:* and
  the like: pixelmedia.sources.CONTACT_TAGS; the manifest entry counts them
  under "tags_removed").
- data/raw/<area>_streets.geojson: one LineString per way with `highway`
  (the OSM class), `name` (null where OSM has none) and `osm_id`. Ways
  tagged area=yes (a square drawn as its outline) are left out: they are not
  centrelines.

Most of the lines are not streets a building fronts on: in Media three ways
in four are driveways, parking aisles, sidewalks, crossings and park paths.
A reader that wants the street a building faces must keep the `highway`
values in ROADS only; a driveway beside a house is nearer to it than the
street in front. (Measured on the 1,380 USA Structures outlines in the
borough: where facades.front_dirs finds a front either way, the wall it
picks first with every line differs from the one it picks with ROADS alone
for one building in five, 256 of 1,202.)

Coordinates are OpenStreetMap's own (true WGS84) and are not shifted into
the working frame (pixelmedia.datum): the 1 m difference does not matter for
a line that is met by a 25 m ray or buffered by 5 to 14 m.

This file also holds the code that 04d_fetch_highways.py (expressways) and
04e_fetch_rail.py (rail) share with it: `ways_query`, `line_features` and
`fetch_lines`.

Usage: PM_AREA=media_borough uv run python scripts/04h_fetch_streets.py
"""

import json
from collections import Counter
from pathlib import Path

from pixelmedia import osm, sources
from pixelmedia.projection import load_config, render_extent_wgs84

# Streets and roads proper, what a building's front faces. `pedestrian` is a
# street closed to cars, `busway` and `bus_guideway` one for buses only,
# `road` one whose class the mapper did not know.
ROADS = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
         "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
         "pedestrian", "busway", "bus_guideway", "road")
# Ways onto and across a property: driveways, parking aisles, alleys
# (highway=service) and farm or forest tracks
ACCESS = ("service", "track")
# Ways for people on foot. Cycleways here are shared paths.
FOOT = ("footway", "path", "steps", "cycleway", "bridleway")
STREET_CLASSES = ROADS + ACCESS + FOOT

ODBL = "Open Database License (ODbL) 1.0, https://opendatacommons.org/licenses/odbl/"
OSM_CREDIT = "© OpenStreetMap contributors"


def ways_query(key: str, values, bbox) -> str:
    """Overpass QL for every way in `bbox` ([west, south, east, north])
    whose `key` tag is exactly one of `values`, with all its tags and the
    coordinates of its nodes. `out tags geom;` is complete for ways (it is
    relations that it prints without their members)."""
    west, south, east, north = bbox
    return (f'[out:json][timeout:180];way["{key}"~"^({"|".join(values)})$"]'
            f"({south},{west},{north},{east});out tags geom;")


def street_properties(tags: dict):
    """`highway` and `name` of a street, road or path; None for a way that
    is not one (another class, or an area drawn as its outline)."""
    if tags.get("highway") not in STREET_CLASSES or tags.get("area") == "yes":
        return None
    return {"highway": tags["highway"], "name": tags.get("name")}


def line_features(body, properties_of) -> tuple[list[dict], int]:
    """(LineString features, number of ways left out) for the ways of an
    Overpass reply, in the reply's order.

    Every way becomes a LineString of [lon, lat] positions, closed ways
    included (a roundabout or a loop of track is a line, not an area).
    `properties_of(tags)` returns the properties to keep, or None to leave
    the way out; `osm_id` is added, and the feature's id is "way/<id>". Ways
    with fewer than two usable nodes have no line and are left out too."""
    ways = [el for el in body["elements"] if el.get("type") == "way"]
    features = []
    for f in osm.features(ways, as_polygon=False):
        props = properties_of(f["properties"])
        if props is None:
            continue
        features.append({"type": "Feature", "id": f["id"], "geometry": f["geometry"],
                         "properties": {**props, "osm_id": f["properties"]["osm_id"]}})
    return features, len(ways) - len(features)


def _manifest() -> dict:
    return json.loads(sources.MANIFEST.read_text()) if sources.MANIFEST.exists() else {}


def fetch_lines(cfg: dict, suffix: str, key: str, values, what: str, properties_of, count_by: str,
                script: str) -> Path:
    """Fetch the ways whose `key` tag is in `values` for the area's render
    extent and write them twice under data/raw/:

    <area>_<suffix>_overpass.json   the Overpass reply, without its contact
                                    and address tags (sources.fetch_overpass
                                    with strip_contact)
    <area>_<suffix>.geojson         LineStrings with the properties
                                    `properties_of` keeps (line_features)

    Both are immutable once written and recorded in the manifest. The
    GeoJSON's entry names the reply it was made from and that file's
    SHA-256 (`derived_from`), repeats its query, and counts the features by
    `count_by`. `what` describes the ways in the two descriptions; `script`
    is the calling script's file name, for the record of the conversion.

    Refused (SystemExit), like a file fetched for another extent: a reply on
    disk that was fetched with a different query (the class list changed
    since), and a GeoJSON on disk that was derived from a different reply.
    Delete the named file to fetch or derive it again. An area with no such
    ways gets an empty FeatureCollection: "none here" is a result, and it
    differs from "not fetched"."""
    bbox = render_extent_wgs84(cfg)
    query = ways_query(key, values, bbox)
    raw_name, out_name = f"{cfg['name']}_{suffix}_overpass.json", f"{cfg['name']}_{suffix}.geojson"
    raw = sources.fetch_overpass(query, bbox, raw_name,
                                 f"OpenStreetMap {what}: ways with their tags and geometry, via Overpass, "
                                 "stored without contact and address tags (tags_removed)", strip_contact=True)
    source = _manifest().get(raw_name, {})
    if source.get("query") not in (None, query):
        raise SystemExit(f"{raw_name} was fetched with another query ({source['query']}), not the one "
                         f"{script} asks now ({query}). Delete it and {out_name} to fetch again.")
    digest = sources.sha256_file(raw)
    out = sources.RAW / out_name
    # sources' own skip-or-refuse and write-then-rename (below), so the lines
    # behave like every other raw file
    if sources.already_fetched(out_name, bbox):
        made_from = (_manifest().get(out_name, {}).get("derived_from") or {}).get("sha256")
        if made_from not in (None, digest):
            raise SystemExit(f"{out_name} was derived from another copy of {raw_name} (SHA-256 {made_from}, "
                             f"now {digest}). Delete it to derive it again.")
        return out
    body = json.loads(raw.read_text())
    features, left_out = line_features(body, properties_of)
    sources.write_raw(out, json.dumps({"type": "FeatureCollection", "features": features}))
    names = sorted({k for f in features for k in f["properties"]})
    counts = Counter(str(f["properties"][count_by]) for f in features)
    sources.record(out_name, {
        "description": f"OpenStreetMap {what} as LineStrings, derived from {raw_name}",
        "derived_from": {"file": raw_name, "sha256": digest},
        "conversion": f"scripts/{script}: one LineString per way, in the reply's order; "
                      f"properties {', '.join(names) if names else '(no features)'}; {left_out} ways left out "
                      "(no usable geometry, a class outside the list, or an area outline)",
        "query_url": source.get("query_url", sources.OVERPASS),
        "query": source.get("query", query),
        "osm_base": (body.get("osm3s") or {}).get("timestamp_osm_base"),
        "bbox_wgs84": list(bbox),
        "feature_count": len(features),
        f"counts_by_{count_by}": dict(sorted(counts.items())),
        "ways_left_out": left_out,
        "coordinates": "OpenStreetMap's own (WGS84), not shifted into the working frame (about 1 m; immaterial "
                       "for lines that are buffered by metres or met by a 25 m ray)",
        "license": source.get("license", ODBL),
        "credit": source.get("credit", OSM_CREDIT),
    })
    print(f"{out_name}: {len(features)} lines {dict(sorted(counts.items()))}")
    return out


def main() -> None:
    cfg = load_config()
    fetch_lines(cfg, "streets", "highway", STREET_CLASSES, "streets, roads, service ways and paths",
                street_properties, "highway", Path(__file__).name)


if __name__ == "__main__":
    main()
