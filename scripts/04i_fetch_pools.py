"""Download the area's swimming pools from OpenStreetMap.

Used to keep real pools when looking for water the drawing model invents on
land (src/pixelmedia/invented_water.py): a water-coloured blob near a mapped
pool is left alone. Only each pool's position is used.

Source: OpenStreetMap, every node, way and relation tagged
leisure=swimming_pool in the fetch extent, via the Overpass API. Open
Database License 1.0; credit "© OpenStreetMap contributors". No government
layer has pools here, and the land cover does not map them as water.
OpenStreetMap is thin in Media: when this was written it had one pool in
the fetch extent, a backyard pool traced from an aerial photo. Indoor pools
are kept and marked (`location`, `indoor`); nothing of them shows from above.

Writes two files, both recorded in data/raw/MANIFEST.json:
- data/raw/<area>_pools_overpass.json: the Overpass reply, without the
  contact and address tags of its pools (pixelmedia.sources.CONTACT_TAGS; the
  manifest entry counts them under "tags_removed").
- data/raw/<area>_pools.geojson: the same pools as GeoJSON (pixelmedia.osm):
  polygons for traced outlines, points for pools mapped as a node.
  Properties are a short fixed list (name, kind, access, location, indoor,
  covered, osm_type, osm_id), not every tag an editor may have added.

Coordinates are OpenStreetMap's own (WGS84), not shifted into the working
frame: they sit about a metre from the LiDAR, which does not matter for a
pool looked up within 25 m.

Usage: PM_AREA=media_borough .venv/bin/python scripts/04i_fetch_pools.py
"""

import json

from pixelmedia import osm, privacy, sources
from pixelmedia.projection import load_config, render_extent_wgs84

# Tags copied to the GeoJSON, besides name and kind
KEEP_TAGS = ("access", "location", "indoor", "covered")


def pool_features(body) -> list:
    """GeoJSON features for the swimming pools of an Overpass reply:
    polygons and points (an open way tagged as a pool is a mapping slip and
    is left out), each with `name` (None if untagged), `kind`
    "swimming_pool", the KEEP_TAGS it has, and its OSM type and id."""
    features = []
    for f in osm.features(body, as_polygon=True):
        tags = f["properties"]
        if tags.get("leisure") != "swimming_pool" or f["geometry"]["type"] not in ("Point", "Polygon", "MultiPolygon"):
            continue
        props = {"name": tags.get("name"), "kind": "swimming_pool"}
        props.update({k: tags[k] for k in KEEP_TAGS if k in tags})
        props.update({"osm_type": tags["osm_type"], "osm_id": tags["osm_id"]})
        features.append({"type": "Feature", "id": f["id"], "geometry": f["geometry"], "properties": props})
    return features


def main():
    cfg = load_config()
    w, s, e, n = extent = render_extent_wgs84(cfg)
    # `out geom;` (not `out tags geom;`): a pool mapped as a relation comes with its member ways
    query = f'[out:json][timeout:180];nwr["leisure"="swimming_pool"]({s},{w},{n},{e});out geom;'
    raw = sources.fetch_overpass(query, extent, f"{cfg['name']}_pools_overpass.json",
                                 "OpenStreetMap swimming pools (leisure=swimming_pool) via Overpass, stored "
                                 "without contact and address tags (tags_removed)", strip_contact=True)
    out_name = f"{cfg['name']}_pools.geojson"
    if sources.already_fetched(out_name, extent):
        return
    features = pool_features(json.loads(raw.read_text()))
    privacy.assert_no_pii(features)
    sources.write_raw(sources.RAW / out_name, json.dumps({"type": "FeatureCollection", "features": features}))
    sources.record(out_name, {
        "description": "OpenStreetMap swimming pools as GeoJSON: polygons for traced outlines, points for pools "
                       "mapped as a node; properties name, kind, access, location, indoor, covered, osm_type, "
                       "osm_id",
        "derived_from": {"file": raw.name, "sha256": sources.sha256_file(raw)},
        "conversion": "pixelmedia.osm.features; elements tagged leisure=swimming_pool with point or polygon "
                      "geometry",
        "bbox_wgs84": list(extent),
        "feature_count": len(features),
        "coordinates": "OpenStreetMap's own (WGS84), not shifted into the working frame",
        "license": "Open Database License (ODbL) 1.0, https://opendatacommons.org/licenses/odbl/",
        "credit": "© OpenStreetMap contributors",
    })
    kinds = [f["geometry"]["type"] for f in features]
    print(f"{out_name}: {len(features)} pools ({kinds.count('Point')} points, {len(kinds) - kinds.count('Point')} "
          "outlines)")


if __name__ == "__main__":
    main()
