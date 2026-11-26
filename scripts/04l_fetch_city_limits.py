"""Download the boundary of the map: the Media Borough polygon.

Configs with "clip_to_city": true keep only the frames that see the part of
their bbox inside this boundary (pixelmedia.projection.city_ground), so the
map ends at the borough line instead of filling its whole rotated rectangle.
The file name and the config key keep the names they had in Pixel Philly,
where the boundary was Philadelphia's city limits.

Source: U.S. Census Bureau TIGERweb, "Incorporated Places" (boundaries as of
January 1 of the current year), ArcGIS map service
tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/4.
Public domain (a U.S. government work); credit "U.S. Census Bureau".
The coordinates are NAD83 and are used as they are, which is the pipeline's
working frame (pixelmedia.datum). The server applies no datum shift when
asked for outSR=4326: it returns the same numbers as for outSR=4269, NAD83
(compared for this polygon, Nov. 24, 2026).

To add a neighbouring municipality later, add its GEOID to PLACES: the
boundary is the union of every feature in the file.

Writes data/raw/city_limits.geojson (one file for every area, not per area)
and records the query in data/raw/MANIFEST.json. Like every raw file it is
written once; delete it to re-fetch.

Usage: uv run python scripts/04l_fetch_city_limits.py
"""

from pixelmedia.projection import CITY_FETCH_BBOX
from pixelmedia.sources import fetch_features

TIGERWEB = "https://tigerweb.geo.census.gov/arcgis/rest/services"
# Census place GEOID -> name
PLACES = {"4248480": "Media borough, Delaware County, Pennsylvania"}
# Recorded in the manifest entry. The quoted text is the layer's own
# copyrightText, as the service states it
LICENSE = ("Public domain: a work of the U.S. government (17 U.S.C. 105). The layer's copyright text: "
           "\"Source: U.S. Census Bureau\"")
CREDIT = "U.S. Census Bureau"

geoids = ", ".join(f"'{g}'" for g in PLACES)
fetch_features("TIGERweb/Places_CouSub_ConCity_SubMCD", 4, CITY_FETCH_BBOX, "city_limits.geojson",
               "Map boundary: " + "; ".join(PLACES.values()) + " (U.S. Census Bureau TIGERweb, Incorporated Places)",
               base_url=TIGERWEB, server_type="MapServer", order_by="OBJECTID", where=f"GEOID IN ({geoids})",
               license=LICENSE, credit=CREDIT)
