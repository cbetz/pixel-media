"""Made-up vehicles, to try the live transit layer with nothing sent out.

Writes output/live/vehicles.json about once a second in the feed's own format
(scripts/38_live_feed.py), with "fetched" set to now and "made_up": true, so
the page can say that these are not SEPTA's reports. Nobody is asked. The
vehicles run along the shapes scripts/35_build_transit.py built: a trolley
each way on D1, a 110 bus and a Media/Wawa train of four cars. At the end of
its shape a vehicle leaves the file for GAP_S and then starts again.

Usage: .venv/bin/python scripts/38b_live_replay.py [--once] [--out FILE]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT

ROUTES = REPO_ROOT / "output" / "media" / "transit" / "v202611010"
OUT = REPO_ROOT / "output" / "live" / "vehicles.json"
# Longer than the viewer's 15 s between looks: it sees the vehicle gone and
# brings it back as a new one, instead of flying it back to where it started
GAP_S = 40
# source, route as the feed names it, route file, westbound?, id, destination, minutes late, cars,
# meters a second, seconds its clock is ahead. Media and Wawa are the west ends of their lines,
# 69th Street the east end: a destination rides toward its own end whatever order the shapes come in
CAST = [("tv", "D1", "D1", True, "MADEUP-1", "Media", -1, None, 8.0, 0),
        ("tv", "D1", "D1", False, "MADEUP-2", "69th St Transit Center", 4, None, 8.0, 70),
        ("tv", "110", "110", False, "MADEUP-3", "69th St Transit Center", 0, None, 8.0, 140),
        ("rr", "Media/Wawa", "MED", True, "MADEUP-4", "Wawa", 2, 4, 14.0, 20)]


def track(route, west, fit, routes=None):
    """One shape of a route as (lon, lat, meters along it): the longest of
    those that end west of where they start (or east, with west False); of
    all of them where the route was built one way only."""
    found = []
    for s in json.loads(((routes or ROUTES) / "routes" / f"{route}.json").read_text())["shapes"]:
        pts = np.asarray(s["pts"], float).reshape(-1, 2)
        lon, lat = tr.px_to_lonlat(fit, pts[:, 0], pts[:, 1])
        found.append(((lon[-1] < lon[0]) == west, lon, lat, tr.cumulative(np.column_stack(tr.local_m(lon, lat)))))
    return max(found, key=lambda t: (t[0], t[3][-1]))[1:]


def vehicles(tracks, now):
    """The feed's file at unix time `now`: where each made-up vehicle is on its track."""
    out = []
    for (src, route, _, _, vid, dest, late, cars, speed, ahead), (lon, lat, d) in zip(CAST, tracks):
        along = ((now + ahead) % (d[-1] / speed + GAP_S)) * speed
        if along > d[-1]:
            continue  # between two runs
        i = min(int(np.searchsorted(d, along, side="right")), len(d) - 1)
        east, north = (b - a for a, b in zip(tr.local_m(lon[i - 1], lat[i - 1]), tr.local_m(lon[i], lat[i])))
        # TransitView reports a compass heading; TrainView reports none
        heading = round(math.degrees(math.atan2(east, north))) % 360 if src == "tv" else None
        out.append([src, route, vid, round(float(np.interp(along, d, lon)), 6), round(float(np.interp(along, d, lat)), 6),
                    heading, late, dest, int(now), cars])
    out.sort(key=lambda v: v[0] + v[2])
    return {"fetched": int(now), "made_up": True, "vehicles": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="write one file and stop")
    ap.add_argument("--out", type=Path, default=OUT, help="the file to write (default: output/live/vehicles.json)")
    args = ap.parse_args(argv)
    if not (ROUTES / "routes.json").exists():
        raise SystemExit(f"{ROUTES} holds no route files yet: scripts/35_build_transit.py builds them")
    try:
        # The cut the routes were built from holds the fit that turns their map px back into lon/lat
        fit = tr.read_map(json.loads((ROUTES / "routes.json").read_text())["map_version"])["fit"]
    except ValueError as e:
        raise SystemExit(str(e))
    tracks = [track(route, west, fit) for _, _, route, west, *_ in CAST]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"made-up vehicles -> {args.out} (nobody is asked){'' if args.once else '; Ctrl-C stops'}", flush=True)
    try:
        while True:
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(vehicles(tracks, time.time()), separators=(",", ":")))
            tmp.replace(args.out)  # atomic: the viewer never reads a half-written file
            if args.once:
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass  # the last file stays: the page calls it out of date after two minutes


if __name__ == "__main__":
    main()
