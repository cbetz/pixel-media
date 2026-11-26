"""Write the area's tree file: an empty one, because Media has no open tree
inventory.

Pixel Philly downloaded Philadelphia's street-tree inventory here. Nothing
like it exists for Media Borough under a licence that allows reuse:

- the only tree points with coordinates are the 217 downtown tree wells
  surveyed in 2025 for the Shade Tree Commission, published without any
  licence;
- the borough's Tree Health Survey lists trees by street address in PDFs,
  without coordinates and without a licence;
- the state's TreeVitalize points, OpenStreetMap (no natural=tree) and the
  county and DVRPC catalogues hold no tree points here.

So trees are not fetched. The scene build places them from the LiDAR canopy
(crowns in the December 2024 point cloud), checked against the canopy
classes of the land cover (scripts/04s_fetch_landcover.py).

The file is still written, as an empty FeatureCollection, because the scene
build opens data/raw/<area>_trees.geojson for every area (points with an
optional `tree_dbh`, inches). The manifest entry says why it is empty. If an
inventory becomes available, this is the script that would download it.

Usage: PM_AREA=media_borough .venv/bin/python scripts/02_fetch_trees.py
"""

import json

from pixelmedia import sources
from pixelmedia.projection import load_config, render_extent_wgs84

WHY_EMPTY = (
    "No open tree inventory exists for Media Borough: the 2025 downtown tree-well survey (217 points) and the "
    "borough's Tree Health Survey (PDF tables by street address) state no licence, and no other source has tree "
    "points here. The file is an empty FeatureCollection so the scene build finds its input; trees are placed "
    "from the LiDAR canopy in the scene build."
)


def main():
    cfg = load_config()
    out_name = f"{cfg['name']}_trees.geojson"
    extent = render_extent_wgs84(cfg)
    if sources.already_fetched(out_name, extent):
        return
    sources.write_raw(sources.RAW / out_name, json.dumps({"type": "FeatureCollection", "features": []}))
    sources.record(out_name, {
        "description": WHY_EMPTY,
        "source": None,
        "bbox_wgs84": list(extent),
        "feature_count": 0,
        "license": "not applicable: no data was downloaded",
        "credit": None,
    })
    print(f"{out_name}: 0 features (no open tree inventory; trees come from the LiDAR canopy)")


if __name__ == "__main__":
    main()
