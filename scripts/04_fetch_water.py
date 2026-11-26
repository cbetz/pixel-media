"""Write the area's open water: the streams and ponds the 2022 land cover
shows.

Source: class 1 (Water) of the EPA EnviroAtlas 1 m land cover, Pennsylvania
2022 (scripts/04s_fetch_landcover.py must have run). Every connected patch
of water cells of at least 25 m2 that touches the ground the frames see
becomes one polygon. 25 m2 is the smallest water body the land cover maps
(its minimum mapping unit for water); smaller patches are stray cells.
U.S. public domain; credit "Land cover: U.S. EPA EnviroAtlas (2022)".

Why not a hydrography layer: the open-water polygons of the USGS NHD
(waterbodies, 2001) and of the National Wetlands Inventory (1981 photos)
still draw Broomall's Lake, whose dam was breached in 2017, and treatment
basins on Ridley Creek that are buildings now. Painting them would put a
lake where there is a meadow. The 2022 land cover shows the ground as it is.
NHD stays the source of the river polygons (04b_fetch_water_nhd.py) and the
wetlands inventory a hint only (04k_fetch_wetlands.py).

What to expect: very little. Media sits on a ridge. The land cover shows
water only where no tree crown hides it: fragments of Ridley Creek along the
south-west edge of the map, and one thread inside the borough, the channel
Broomall's Run has cut through the bed of the drained lake. Swimming pools
are not water in this land cover. An empty file is a valid result.

Writes data/raw/<area>_water.geojson: polygons in the working frame
(pixelmedia.datum), properties `area_m2` and `source`, largest first. The
outlines follow the 1 m cells of the land cover, which lie 12 degrees off
north. Used where the pipeline needs to know what is water: the water share
in the redraw prompt (pixelmedia.water), the water repaint and the check
for water the drawing model invents on land.

Usage: PM_AREA=media_borough .venv/bin/python scripts/04_fetch_water.py
"""

import json

from shapely.geometry import mapping, shape
from shapely.prepared import prep

from pixelmedia import datum, landcover, sources
from pixelmedia.projection import load_config, render_extent_wgs84, render_ground_polygon

# The land cover's minimum mapping unit for water
MIN_AREA_M2 = 25.0
SOURCE = "epa_landcover_2022"


def _rounded(coords):
    """GeoJSON coordinates to datum.DECIMALS decimals (about 1 mm)."""
    if isinstance(coords[0], (int, float)):
        return [round(float(v), datum.DECIMALS) for v in coords]
    return [_rounded(c) for c in coords]


def water_features(lc, ground=None, min_area_m2: float = MIN_AREA_M2) -> list:
    """GeoJSON features for the water patches of a land cover
    (landcover.read) of at least `min_area_m2`, largest first; with `ground`
    (a shapely polygon in lon/lat) only the patches that touch it. A patch
    is kept whole, not cut at the edge of `ground`."""
    inside = prep(ground) if ground is not None else None
    patches = [(polygon, area) for polygon, area in landcover.class_polygons(lc, [landcover.WATER], min_area_m2)
               if inside is None or inside.intersects(polygon)]
    patches.sort(key=lambda p: (-p[1], p[0].bounds))
    features = []
    for polygon, area in patches:
        geometry = mapping(polygon)
        features.append({
            "type": "Feature",
            "geometry": {"type": geometry["type"], "coordinates": _rounded(geometry["coordinates"])},
            "properties": {"area_m2": round(area, 1), "source": SOURCE},
        })
    return features


def main():
    cfg = load_config()
    out_name = f"{cfg['name']}_water.geojson"
    extent = render_extent_wgs84(cfg)
    if sources.already_fetched(out_name, extent):
        return
    raster = landcover.path(cfg)
    if not raster.exists():
        raise SystemExit(f"{raster.name} is missing: run scripts/04s_fetch_landcover.py first")
    features = water_features(landcover.read(raster), render_ground_polygon(cfg))
    sources.write_raw(sources.RAW / out_name, json.dumps({"type": "FeatureCollection", "features": features}))
    total = sum(f["properties"]["area_m2"] for f in features)
    sources.record(out_name, {
        "description": "Open water as the 2022 land cover shows it: every connected patch of class 1 (Water) of "
                       f"at least {MIN_AREA_M2:g} m2 that touches the ground the frames see, as polygons along "
                       "the 1 m cell edges. Derived from the land cover instead of a hydrography layer because "
                       "the open-water polygons of the USGS NHD (waterbodies, 2001) and of the National "
                       "Wetlands Inventory (1981 photography) are stale here: both still draw Broomall's Lake, "
                       "drained when its dam was breached in 2017. Water under tree crowns is canopy in the land "
                       "cover, so a wooded creek shows only in fragments.",
        "derived_from": {"file": raster.name, "sha256": sources.sha256_file(raster)},
        "parameters": {"class": landcover.WATER, "min_area_m2": MIN_AREA_M2, "connectivity": 4,
                       "kept": "patches intersecting projection.render_ground_polygon(cfg), not cut at its edge"},
        "bbox_wgs84": list(extent),
        "feature_count": len(features),
        "total_area_m2": round(total, 1),
        "coordinates": "working frame: the land cover's NAD83 Albers cell corners unprojected with "
                       "pixelmedia.datum.to_lonlat (map projection only, no datum transformation), rounded to "
                       f"{datum.DECIMALS} decimals",
        "license": landcover.LICENSE,
        "credit": landcover.CREDIT,
    })
    print(f"{out_name}: {len(features)} polygons, {total:,.0f} m2 of water")
    for f in features:
        point = shape(f["geometry"]).representative_point()
        print(f"  {f['properties']['area_m2']:>9,.0f} m2 around {point.x:.5f}, {point.y:.5f}")


if __name__ == "__main__":
    main()
