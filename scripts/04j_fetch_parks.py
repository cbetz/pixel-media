"""Download the area's parks, playing fields, playgrounds and cemeteries.

Two sources, because neither is enough alone:

1. USGS PAD-US 4.1 (Protected Areas Database of the United States), the
   "Manager Name" feature service: public parks and other protected land as
   parcel-scale polygons with names (Glen Providence Park, John K. Barrall
   Community Park, Philip Green Park...). Public domain ("This content
   describes the PAD-US dataset which is in the public domain"); credit
   "Protected areas: U.S. Geological Survey Gap Analysis Project, PAD-US
   4.1". The Media records come from WeConservePA (2023) and The Nature
   Conservancy's secured areas (2022). Delaware County's own park layer has
   more parks and better outlines, but states no licence, so it is not used.
2. OpenStreetMap via Overpass: parks, pitches, playgrounds, gardens, golf
   courses and cemeteries. It is the only source for ball fields, tennis
   courts and cemeteries, and a second opinion on parks. Open Database
   License 1.0; credit "© OpenStreetMap contributors". Coverage is thin:
   when this was written, nine parks, six pitches, two playgrounds and four
   cemeteries in the fetch extent, and no garden or golf course.

Writes four files, all recorded in data/raw/MANIFEST.json:
- data/raw/<area>_parks_padus.geojson: PAD-US as received, with an explicit
  field list. Owner, manager and easement-holder fields are not asked for.
- data/raw/<area>_parks.geojson: the PAD-US polygons to use, each with
  `name` and `kind` (park, recreation_area, conservation_area or other, from
  the PAD-US designation type) next to the fields as received. Left out: the
  generic "Municipal Land" records of 100 acres or more. Each of those lumps
  a whole township's municipal parcels into one multipolygon (the one that
  reaches this map has 397 acres); they are not parks, and they would mark
  whole neighbourhoods as parkland.
- data/raw/<area>_parks_overpass.json: the Overpass reply, without the
  contact and address tags of its elements (pixelmedia.sources.CONTACT_TAGS;
  the manifest entry counts them under "tags_removed").
- data/raw/<area>_parks_osm.geojson: its polygons (pixelmedia.osm), each
  with `name` (None where OpenStreetMap has none) and `kind` (park, pitch,
  playground, garden, golf_course or cemetery), plus sport, surface and
  access where tagged, and the OSM type and id. Elements mapped as a single
  node have no outline and are left out.

Both GeoJSON files hold polygons only (Polygon or MultiPolygon). PAD-US is
served in Web Mercator and taken as the server's lon/lat (outSR=4326);
OpenStreetMap coordinates are its own (WGS84), not shifted into the working
frame. A metre does not matter for a park.

Usage: PM_AREA=media_borough .venv/bin/python scripts/04j_fetch_parks.py
"""

import json

from pixelmedia import osm, privacy, sources
from pixelmedia.projection import load_config, render_extent_wgs84

PADUS = "https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services"
# What the map can use: names, the kind of place, size, public access, and
# where the record came from. Not asked for: Own_Type, Own_Name, Loc_Own,
# Mang_Type, Mang_Name, Loc_Mang, EsmtHldr (who owns, manages or holds an
# easement on the land) and the free-text Comments.
PADUS_FIELDS = ["OBJECTID", "Category", "Unit_Nm", "Loc_Nm", "Des_Tp", "Loc_Ds", "GIS_Acres", "Pub_Access",
                "GAP_Sts", "State_Nm", "Agg_Src", "GIS_Src", "Src_Date"]
# PAD-US designation type (Des_Tp) -> kind. Everything else is "other":
# mostly "Local Other or Unknown" (LOTH), e.g. a municipal building's grounds.
PADUS_KINDS = {
    "LP": "park", "SP": "park", "NP": "park", "PPRK": "park",
    "LREC": "recreation_area", "SREC": "recreation_area", "PREC": "recreation_area", "NRA": "recreation_area",
    "REC": "recreation_area", "RECE": "recreation_area",
    "LCA": "conservation_area", "SCA": "conservation_area", "NCA": "conservation_area", "PCON": "conservation_area",
    "CONE": "conservation_area",
}
# A record named like this and at least this large is a township's lumped
# municipal parcels, not a park
GENERIC_NAMES = ("municipal land",)
GENERIC_MIN_ACRES = 100

OSM_LEISURE = ("park", "pitch", "playground", "garden", "golf_course")
# Tags copied to the GeoJSON, besides name and kind
OSM_KEEP_TAGS = ("sport", "surface", "access")


def _name(props: dict) -> str | None:
    """The unit name, else the local name; PAD-US writes a blank for a missing one."""
    for key in ("Unit_Nm", "Loc_Nm"):
        value = (props.get(key) or "").strip()
        if value:
            return value
    return None


def _is_generic(props: dict) -> bool:
    return (_name(props) or "").lower() in GENERIC_NAMES and (props.get("GIS_Acres") or 0) >= GENERIC_MIN_ACRES


def padus_parks(features: list) -> tuple[list, list]:
    """(kept, dropped) from PAD-US features. Kept features are polygons with
    `name` (Unit_Nm, else Loc_Nm) and `kind` (PADUS_KINDS) added in front of
    the properties as received. Dropped: the generic "Municipal Land"
    records of GENERIC_MIN_ACRES or more, and features without a polygon."""
    kept, dropped = [], []
    for f in features:
        props = f.get("properties") or {}
        geometry = f.get("geometry")
        if not geometry or geometry.get("type") not in ("Polygon", "MultiPolygon") or _is_generic(props):
            dropped.append(f)
            continue
        kind = PADUS_KINDS.get(props.get("Des_Tp"), "other")
        kept.append({**f, "properties": {"name": _name(props), "kind": kind, **props}})
    return kept, dropped


def osm_kind(tags: dict) -> str | None:
    """park, pitch, playground, garden, golf_course or cemetery; None for
    anything else. A churchyard burial ground (amenity=grave_yard) is a
    cemetery."""
    if tags.get("leisure") in OSM_LEISURE:
        return tags["leisure"]
    if tags.get("landuse") == "cemetery" or tags.get("amenity") == "grave_yard":
        return "cemetery"
    return None


def osm_parks(body) -> list:
    """GeoJSON polygon features for the parks, pitches, playgrounds,
    gardens, golf courses and cemeteries of an Overpass reply, each with
    `name`, `kind`, the OSM_KEEP_TAGS it has, and its OSM type and id."""
    features = []
    for f in osm.features(body, as_polygon=True):
        tags = f["properties"]
        kind = osm_kind(tags)
        if kind is None or f["geometry"]["type"] not in ("Polygon", "MultiPolygon"):
            continue
        props = {"name": tags.get("name"), "kind": kind}
        props.update({k: tags[k] for k in OSM_KEEP_TAGS if k in tags})
        props.update({"osm_type": tags["osm_type"], "osm_id": tags["osm_id"]})
        features.append({"type": "Feature", "id": f["id"], "geometry": f["geometry"], "properties": props})
    return features


def fetch_padus(cfg: dict, extent) -> None:
    raw = sources.fetch_area_features(
        cfg, "Manager_Name_PADUS", 0, "parks_padus",
        "USGS PAD-US 4.1 (Protected Areas Database of the United States), Manager Name service: protected-area "
        "polygons as received, explicit fields without owner, manager or easement-holder names",
        base_url=PADUS, order_by="OBJECTID", out_fields=PADUS_FIELDS,
        license="Public domain. ArcGIS item d1c464bac63d44bc88a4a059dc69d259: \"This content describes the PAD-US "
                "dataset which is in the public domain.\"",
        credit="Protected areas: U.S. Geological Survey Gap Analysis Project, PAD-US 4.1")
    out_name = f"{cfg['name']}_parks.geojson"
    if sources.already_fetched(out_name, extent):
        return
    kept, dropped = padus_parks(json.loads(raw.read_text())["features"])
    privacy.assert_no_pii(kept)
    sources.write_raw(sources.RAW / out_name, json.dumps({"type": "FeatureCollection", "features": kept}))
    sources.record(out_name, {
        "description": "Parks and other protected land from USGS PAD-US 4.1, as polygons with `name` and `kind` "
                       "(park, recreation_area, conservation_area, other) added to the fields as received; "
                       f"without the generic \"Municipal Land\" records of {GENERIC_MIN_ACRES} acres or more, "
                       "which lump a township's municipal parcels into one multipolygon and are not parks",
        "derived_from": {"file": raw.name, "sha256": sources.sha256_file(raw)},
        "dropped": [{k: (f.get("properties") or {}).get(k) for k in ("OBJECTID", "Unit_Nm", "Des_Tp", "GIS_Acres")}
                    for f in dropped],
        "kinds": "from Des_Tp: " + ", ".join(f"{code} {kind}" for code, kind in PADUS_KINDS.items())
                 + "; every other code: other",
        "bbox_wgs84": list(extent),
        "feature_count": len(kept),
        "coordinates": "the server's outSR=4326 (the layer is held in Web Mercator); not shifted",
        "license": "Public domain. ArcGIS item d1c464bac63d44bc88a4a059dc69d259: \"This content describes the "
                   "PAD-US dataset which is in the public domain.\"",
        "credit": "Protected areas: U.S. Geological Survey Gap Analysis Project, PAD-US 4.1",
    })
    print(f"{out_name}: {len(kept)} polygons ({len(dropped)} dropped)")
    for f in kept:
        p = f["properties"]
        print(f"  {p['kind']:<18} {p['name']} ({p.get('GIS_Acres')} acres)")


def fetch_osm(cfg: dict, extent) -> None:
    w, s, e, n = extent
    box = f"{s},{w},{n},{e}"
    selectors = [f'nwr["leisure"~"^({"|".join(OSM_LEISURE)})$"]({box});', f'nwr["landuse"="cemetery"]({box});',
                 f'nwr["amenity"="grave_yard"]({box});']
    # `out geom;` (not `out tags geom;`): relations come with their member ways, so a park
    # or cemetery mapped as a multipolygon can be built
    query = f'[out:json][timeout:180];({"".join(selectors)});out geom;'
    raw = sources.fetch_overpass(query, list(extent), f"{cfg['name']}_parks_overpass.json",
                                 "OpenStreetMap parks, pitches, playgrounds, gardens, golf courses and "
                                 "cemeteries via Overpass, stored without contact and address tags (tags_removed)",
                                 strip_contact=True)
    out_name = f"{cfg['name']}_parks_osm.geojson"
    if sources.already_fetched(out_name, extent):
        return
    features = osm_parks(json.loads(raw.read_text()))
    privacy.assert_no_pii(features)
    sources.write_raw(sources.RAW / out_name, json.dumps({"type": "FeatureCollection", "features": features}))
    kinds = sorted({f["properties"]["kind"] for f in features})
    sources.record(out_name, {
        "description": "OpenStreetMap parks, pitches, playgrounds, gardens, golf courses and cemeteries as "
                       "GeoJSON polygons; properties name, kind, sport, surface, access, osm_type, osm_id",
        "derived_from": {"file": raw.name, "sha256": sources.sha256_file(raw)},
        "conversion": "pixelmedia.osm.features; kind is the leisure value, or cemetery for landuse=cemetery and "
                      "amenity=grave_yard; elements without a polygon (nodes, open ways) are left out",
        "bbox_wgs84": list(extent),
        "feature_count": len(features),
        "feature_count_by_kind": {k: sum(f["properties"]["kind"] == k for f in features) for k in kinds},
        "coordinates": "OpenStreetMap's own (WGS84), not shifted into the working frame",
        "license": "Open Database License (ODbL) 1.0, https://opendatacommons.org/licenses/odbl/",
        "credit": "© OpenStreetMap contributors",
    })
    print(f"{out_name}: {len(features)} polygons")
    for f in features:
        p = f["properties"]
        print(f"  {p['kind']:<12} {p['name'] or '-'}" + (f" ({p['sport']})" if p.get("sport") else ""))


def main():
    cfg = load_config()
    extent = render_extent_wgs84(cfg)
    fetch_padus(cfg, extent)
    fetch_osm(cfg, extent)


if __name__ == "__main__":
    main()
