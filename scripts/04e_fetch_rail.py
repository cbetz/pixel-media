"""Download rail and trolley track centrelines for the area from
OpenStreetMap.

Used to keep rail decks out of LiDAR structures
(pixelmedia.lidar.structures, through rail_mask in
scripts/05_build_scene.py), as 04d does for expressways: rail_mask buffers
every track in <area>_rail.geojson by 5 m each side. Masking track at grade
costs nothing, since it never rises 2.5 m to become a structure.

Source: OpenStreetMap through the Overpass API, the live map at the time of
the fetch. License: ODbL 1.0; credit "© OpenStreetMap contributors".

Fetched: ways tagged railway = rail, light_rail or tram, one line per track
(main tracks, yard tracks and crossovers alike). Around Media that is
SEPTA's Media/Wawa Regional Rail line, which runs along the borough's
southern edge without entering it (two main tracks, yard tracks and
crossovers, some of it on bridges; OSM names it "West Chester Line"), and
the D1 trolley, the old Route 101 (railway=tram, "Media Line"): a single
track in the roadway of State Street, two tracks east of Providence Road.

Writes
- data/raw/<area>_rail_overpass.json: the Overpass reply, without the
  contact and address tags of its ways (pixelmedia.sources.CONTACT_TAGS; the
  manifest entry counts them under "tags_removed").
- data/raw/<area>_rail.geojson: one LineString per track with `railway`
  (rail, light_rail or tram), `name` (null where OSM has none, as on yard
  tracks) and `osm_id`.

There is no <area>_rail_el.geojson for Media. The original pipeline fetched
one for Philadelphia's Market-Frankford elevated line; rail_mask reads
whichever of the two files exist.

Coordinates are OpenStreetMap's own, not shifted into the working frame
(1 m against a 5 m buffer). The fetch itself is fetch_lines in
04h_fetch_streets.py, shared with the streets and expressway scripts.

Usage: PM_AREA=media_borough uv run python scripts/04e_fetch_rail.py
"""

import importlib.util
from pathlib import Path

from pixelmedia.projection import REPO_ROOT, load_config

_spec = importlib.util.spec_from_file_location("fetch_streets", REPO_ROOT / "scripts" / "04h_fetch_streets.py")
streets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(streets)

# Track that carries trains or trolleys on the surface or a bridge. Left
# out: subway, monorail, funicular, and track that is disused or abandoned.
RAILWAYS = ("rail", "light_rail", "tram")


def rail_properties(tags: dict):
    """`railway` and `name` of a track; None for any other way."""
    if tags.get("railway") not in RAILWAYS:
        return None
    return {"railway": tags["railway"], "name": tags.get("name")}


def main() -> None:
    cfg = load_config()
    streets.fetch_lines(cfg, "rail", "railway", RAILWAYS, "railway and trolley tracks", rail_properties,
                        "railway", Path(__file__).name)


if __name__ == "__main__":
    main()
