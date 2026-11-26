"""Download what each lot and building is: land use, zoning, a structure
inventory and structure outlines with an occupancy class.

Used for façades (which buildings are houses, twins, shops with flats above,
churches; how many stories). The original pipeline took this from
Philadelphia's property records (04f_fetch_opa.py); Delaware County has no
open equivalent, so Media uses four open layers instead. Sources, vintages,
licences, field meanings and caveats are in src/pixelmedia/property_attrs.py.

- data/raw/<area>_landuse.geojson: DVRPC Land Use 2023 polygons. DVRPC Data
  License; credit "Delaware Valley Regional Planning Commission (DVRPC)".
- data/raw/<area>_zoning.geojson: Delaware County zoning districts, PASDA's
  copy of January 2026. PASDA metadata "Use_Constraints: None"; credit
  "Delaware County, Pennsylvania, via PASDA".
- data/raw/<area>_nsi.geojson: USACE National Structure Inventory 2026
  points. U.S. federal work; credit "U.S. Army Corps of Engineers, National
  Structure Inventory 2026".
- data/raw/<area>_structures_usa.geojson: FEMA/ORNL USA Structures outlines.
  CC BY 4.0; credit "USA Structures: ORNL; FEMA Geospatial Response Office".

Physical attributes only: every request names its fields, and no owner,
sale, assessment, tax, mailing-address, street-address, population or
dollar-value field is requested or written (pixelmedia.privacy). The extent
is the ground the area's frames see, like the footprints. Each file is
recorded in data/raw/MANIFEST.json with its query, licence and credit.

The four fetches are independent: if one source is down the others are
still fetched, and the script exits with an error naming what is missing.
Files already on disk are skipped (raw files are immutable).

Usage: PM_AREA=media_borough uv run python scripts/04f_fetch_property.py
"""

import sys

from pixelmedia import property_attrs
from pixelmedia.projection import load_config

FETCHES = (
    ("landuse", property_attrs.fetch_landuse),
    ("zoning", property_attrs.fetch_zoning),
    ("nsi", property_attrs.fetch_nsi),
    ("structures_usa", property_attrs.fetch_usa_structures),
)


def main() -> int:
    cfg = load_config()
    failed = []
    for name, fetch in FETCHES:
        try:
            fetch(cfg)
        except (Exception, SystemExit) as exc:
            # One source being down, or one file refused (sources raises
            # SystemExit for a file fetched for another extent), must not
            # stop the other three
            failed.append(name)
            print(f"{cfg['name']}_{name}.geojson: FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
    if failed:
        print(f"not fetched: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
