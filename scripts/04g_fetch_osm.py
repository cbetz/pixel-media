"""Download OpenStreetMap buildings and building parts that carry a colour or
material tag, for the area.

Used for façade colours and materials where mappers recorded them
(src/pixelmedia/facades.py: OSM colour or material wins over any other
source; load_osm in scripts/05_build_scene.py reads the file). In
Philadelphia the downtown skyline was mapped that way. In Media no building
has either tag (none in the fetch extent on Nov. 24, 2026), so the file
holds an empty element list. That is a result, not an error, and the file is
still written: the tags are the place to record a landmark's colour by hand.
Raw files are immutable, so to pick up new tags delete the file and run this
again.

Writes data/raw/<area>_osm.json (Overpass JSON: ways and relations with a
building:colour or building:material tag, with all their tags and geometry).
License: ODbL 1.0; credit "© OpenStreetMap contributors" (recorded in the
manifest and shown in map credits).

The query ends in `out geom;`, not the `out tags geom;` it used to: the
latter prints a relation with its tags and bounds only, without the member
ways load_osm builds the outline from, so a tagged multipolygon (the
Delaware County Courthouse is one, relation 2816554) could never match a
footprint. Which elements are selected is unchanged.

Usage: PM_AREA=media_borough uv run python scripts/04g_fetch_osm.py
"""

from pixelmedia.projection import load_config, render_extent_wgs84
from pixelmedia.sources import fetch_overpass


def query(bbox) -> str:
    """Overpass QL for the buildings and building parts in `bbox` ([west,
    south, east, north]) that have a building:colour or building:material
    tag. Only those: the façade code uses nothing else, and every building
    of a whole region (South Philadelphia, ~150,000) can exceed Overpass's
    time limit."""
    w, s, e, n = bbox
    box = f"{s},{w},{n},{e}"
    sel = [f'{t}["{k}"]({box});' for t in ('way["building"]', 'way["building:part"]', 'relation["building"]',
                                             'relation["building:part"]')
           for k in ("building:colour", "building:material")]
    return f'[out:json][timeout:180];({"".join(sel)});out geom;'


def main() -> None:
    cfg = load_config()
    bbox = render_extent_wgs84(cfg)
    fetch_overpass(query(bbox), bbox, f"{cfg['name']}_osm.json",
                   "OpenStreetMap buildings and building:part shapes with a building:colour or "
                   "building:material tag (tags and geometry) via Overpass", strip_contact=True)


if __name__ == "__main__":
    main()
