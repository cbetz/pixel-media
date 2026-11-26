"""Download the static data the live transit layer needs (viewer/transit.js).

One file, one request: SEPTA's static GTFS (routes and route shapes), pinned
to one release on github.com/septadev/GTFS. SEPTA publishes a new release
every few weeks; to move to a newer one, change GTFS_RELEASE, run this script
and then scripts/35_build_transit.py. The old zip stays (raw data is
immutable); once the zip is on disk a run asks nobody. SEPTA's developer
license covers this static data (https://www3.septa.org/developer/).
Credit: SEPTA.

The original project also fetched OpenStreetMap's railway tunnels here, to
hide vehicles underground. This map has none (no railway way inside it
carries a tunnel tag: data/raw/media_borough_rail_overpass.json), so that
request is gone and 35_build_transit.py builds without tunnels.

The live vehicle positions themselves are not downloaded here;
scripts/38_live_feed.py fetches them every 15 s while it runs.

Writes data/raw/septa_gtfs_<release>.zip.
Usage: .venv/bin/python scripts/04r_fetch_transit.py
"""

import hashlib

from pixelmedia.sources import RAW, get_with_retry, record

GTFS_RELEASE = "v202611010"
GTFS_URL = f"https://github.com/septadev/GTFS/releases/download/{GTFS_RELEASE}/gtfs_public.zip"


def fetch_gtfs():
    name = f"septa_gtfs_{GTFS_RELEASE}.zip"
    out = RAW / name
    if out.exists():
        print(f"{name} already downloaded; raw files are immutable, skipping")
        return
    r = get_with_retry(GTFS_URL, timeout=300)
    out.write_bytes(r.content)
    record(name, {"description": f"SEPTA static GTFS, release {GTFS_RELEASE} (gtfs_public.zip, which holds "
                                 "google_bus.zip and google_rail.zip)",
                  "query_url": GTFS_URL, "bytes": len(r.content),
                  "sha256": hashlib.sha256(r.content).hexdigest(),
                  "license": "SEPTA developer license, https://www3.septa.org/developer/",
                  "credit": "SEPTA"})
    print(f"{name}: {len(r.content) / 1e6:.1f} MB")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    fetch_gtfs()
