"""Download USGS National Hydrography Dataset river polygons for the area.

Source: USGS NHD, layer 9 "Area - Large Scale" of
hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer: the polygons of
streams wide enough to be drawn with two banks. Around Media that is Ridley
Creek, along the south-west edge of the map. Public domain (the service:
"Use Constraints: None. All data are open and non-proprietary"); credit
"Hydrography: U.S. Geological Survey, National Hydrography Dataset". The
service is refreshed regularly, but the creek's polygon is dated 2001.

Only this layer is fetched. NHD's ponds and lakes (layer 12, "Waterbody")
are stale here: they still hold Broomall's Lake, drained in 2017, and seven
treatment basins that are buildings now. Open water comes from the 2022 land
cover instead (04_fetch_water.py). The land cover in turn sees little of the
creek, because tree crowns hide it; this layer gives the creek its full
width under the trees, for the water mask of the repaint after the redraw.

The layer is served in Web Mercator and is taken as the server's lon/lat
(outSR=4326): its datum is not known to the metre, and a creek bank does not
need to be.

Writes data/raw/<area>_water_nhd.geojson (recorded in MANIFEST.json).
Usage: PM_AREA=media_borough .venv/bin/python scripts/04b_fetch_water_nhd.py
"""

from pixelmedia.projection import load_config
from pixelmedia.sources import fetch_area_features

cfg = load_config()
fetch_area_features(
    cfg,
    "nhd",
    9,
    "water_nhd",
    "USGS National Hydrography Dataset, Area - Large Scale (river polygons: Ridley Creek)",
    base_url="https://hydro.nationalmap.gov/arcgis/rest/services",
    server_type="MapServer",
    order_by=None,
    license="Public domain. Service description (hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer): "
            "\"Use Constraints: None. All data are open and non-proprietary.\"",
    credit="Hydrography: U.S. Geological Survey, National Hydrography Dataset",
)
