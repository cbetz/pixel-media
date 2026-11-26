"""Download expressway and ramp centrelines for the area from OpenStreetMap.

Used to keep elevated highway decks out of LiDAR structures
(pixelmedia.lidar.structures, through highway_mask in
scripts/05_build_scene.py): a viaduct's deck is mostly LiDAR class 1, like a
building, and without a mask it comes through as a long "structure".
highway_mask buffers each line by its `class`: 14 m each side for class 1
(a mainline carriageway: three to four lanes and shoulders), 7 m for
anything else (a ramp).

Source: OpenStreetMap through the Overpass API, the live map at the time of
the fetch. License: ODbL 1.0; credit "© OpenStreetMap contributors".

Fetched: ways tagged highway = motorway or trunk (class 1) and motorway_link
or trunk_link (class 9). The class numbers are the ones highway_mask already
reads; they come from the Philadelphia street centerline layer the original
pipeline used (1 = expressway, 9 and 10 = ramps). Near Media the only such
road is the US 1 Media Bypass. It crosses the north-west corner of the
fetch extent's bounding box (two one-way carriageways on Nov. 24, 2026, no
ramps, 1.3 km in the box) and stays outside the ground the frames show, so
it matters only because the LiDAR grid covers the whole box.

Writes
- data/raw/<area>_highways_overpass.json: the Overpass reply, without the
  contact and address tags of its ways (pixelmedia.sources.CONTACT_TAGS; the
  manifest entry counts them under "tags_removed").
- data/raw/<area>_highways.geojson: one LineString per way with `class`
  (the integer 1 or 9), `highway` (the OSM class it came from), `name` and
  `osm_id`. Empty where an area has no expressway; highway_mask then masks
  nothing, which is different from the file being absent (05 warns about
  that).

Coordinates are OpenStreetMap's own, not shifted into the working frame
(1 m against a 7 to 14 m buffer). The fetch itself is fetch_lines in
04h_fetch_streets.py, shared with the streets and rail scripts.

Usage: PM_AREA=media_borough uv run python scripts/04d_fetch_highways.py
"""

import importlib.util
from pathlib import Path

from pixelmedia.projection import REPO_ROOT, load_config

_spec = importlib.util.spec_from_file_location("fetch_streets", REPO_ROOT / "scripts" / "04h_fetch_streets.py")
streets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(streets)

# OSM highway value -> the class scripts/05_build_scene.py's highway_mask
# reads: 1 is a mainline (14 m buffer), every other value a ramp (7 m)
HIGHWAY_CLASS = {"motorway": 1, "trunk": 1, "motorway_link": 9, "trunk_link": 9}


def highway_properties(tags: dict):
    """`class`, `highway` and `name` of an expressway or ramp; None for any
    other way."""
    cls = HIGHWAY_CLASS.get(tags.get("highway"))
    if cls is None:
        return None
    return {"class": cls, "highway": tags["highway"], "name": tags.get("name")}


def main() -> None:
    cfg = load_config()
    streets.fetch_lines(cfg, "highways", "highway", tuple(HIGHWAY_CLASS), "expressways and their ramps",
                        highway_properties, "class", Path(__file__).name)


if __name__ == "__main__":
    main()
