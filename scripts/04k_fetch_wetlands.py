"""Download National Wetlands Inventory polygons for the area.

Used to keep possibly-real water when looking for water the drawing model
invented on land (src/pixelmedia/invented_water.py): a blob 20% or more
inside a mapped wetland, pond or stream bed is left alone.

That is all it is good for here. The inventory's "Media" project was mapped
from April 1981 photographs: its 2.2-acre pond in the borough is Broomall's
Lake, drained in 2017. Never draw water from this layer; open water comes
from the 2022 land cover (04_fetch_water.py).

Source: U.S. Fish and Wildlife Service, National Wetlands Inventory,
fwspublicservices.wim.usgs.gov/wetlandsmapservice/rest/services/Wetlands/MapServer/0.
Public domain (its metadata: "Access_Constraints: None", "Use_Constraints:
None", with a request for acknowledgement); credit "Wetlands: U.S. Fish and
Wildlife Service, National Wetlands Inventory". Served in Web Mercator and
taken as the server's lon/lat (outSR=4326); a metre does not matter for a
hint.

Writes data/raw/<area>_wetlands.geojson (recorded in MANIFEST.json).
Usage: PM_AREA=media_borough .venv/bin/python scripts/04k_fetch_wetlands.py
"""

from pixelmedia.projection import load_config
from pixelmedia.sources import fetch_area_features

cfg = load_config()
fetch_area_features(
    cfg, "Wetlands", 0, "wetlands",
    "USFWS National Wetlands Inventory polygons (mapped from 1981 photography; a hint for the invented-water "
    "check only, not a water layer)",
    base_url="https://fwspublicservices.wim.usgs.gov/wetlandsmapservice/rest/services",
    server_type="MapServer", order_by="OBJECTID",
    license="Public domain. FGDC metadata: \"Access_Constraints: None\"; \"Use_Constraints: None. [...] "
            "Acknowledgement of the U.S. Fish and Wildlife Service and (or) the National Wetlands Inventory "
            "would be appreciated in products derived from these data.\"",
    credit="Wetlands: U.S. Fish and Wildlife Service, National Wetlands Inventory",
)
