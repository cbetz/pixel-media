"""Build the static files for the live transit layer (viewer/transit.js).

Input:  data/raw/septa_gtfs_<release>.zip (scripts/04r_fetch_transit.py),
        output/media/tiles/<version>/map.json (the lon/lat -> pixel fit, and
        the areas whose frames are the drawn ground),
        data/raw/<area>_rail_overpass.json (OpenStreetMap's railway ways,
        on disk for the scene's own tracks; no request is made here)
Output: output/media/transit/<release>/
          routes.json          every drawn route: kind, SEPTA color, name;
                               Regional Rail line names; "city": the outline
                               of drawn ground in map px (a vehicle outside
                               it isn't drawn)
          routes/<route>.json  that route's shapes in map px, cut to drawn
                               ground

SEPTA draws its rail shapes loosely (the Media/Wawa shape runs up to 60 px
beside the drawn rails), so a rail shape takes the line of OpenStreetMap's
main track where one runs beside it all the way (pixelmedia.transit.Tracks);
--no-tracks leaves it as the timetable draws it. Trolley and bus shapes are
SEPTA's as they are: the trolley's lies a median 2 px from the mapped track.

Drawn ground is every lattice cell that has a frame, not the borough line:
the map shows whole frames past that line, and the rail station stands 63 m
outside it. A route that crosses the map's lon/lat box without touching a
frame (bus 111) gets no file.

--version names the cut whose map.json is read. The fit and the lattice are
the same in every cut of one map, so one folder of route files serves them
all; routes.json records which cut it was built from.

Each GTFS release gets its own folder, like map versions. A second run
replaces the folder's files and gives the same bytes (no date is written;
routes.json names the timetable zip by its sha256 instead). The viewer reads
the folder named in viewer/transit.js (GTFS_RELEASE).

Usage: .venv/bin/python scripts/35_build_transit.py --version t2-inside [--release v202611010] [--no-tracks]
"""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT
from pixelmedia.sources import RAW

CITY_ABOUT = ("Drawn ground, not the borough line: the outline of the lattice cells that have a frame, in map "
              "pixels, one ring [x0, y0, x1, y1, ...], not closed. A vehicle outside it is not drawn.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True,
                    help="the cut whose map.json gives the fit and the lattice (a folder of output/media/tiles/)")
    ap.add_argument("--release", default="v202611010")
    ap.add_argument("--gtfs", type=Path, help="the timetable zip (default: data/raw/septa_gtfs_<release>.zip)")
    ap.add_argument("--tracks", type=Path, action="append",
                    help="OpenStreetMap railway ways (an Overpass reply) whose main track the rail shapes take; "
                         "repeatable (default: data/raw/<area>_rail_overpass.json of the map's areas)")
    ap.add_argument("--no-tracks", action="store_true", help="leave the rail shapes as the timetable draws them")
    ap.add_argument("--root", type=Path, default=REPO_ROOT,
                    help="the folder that holds output/ (map.json in, route files out); default: the repository")
    args = ap.parse_args(argv)
    t0 = time.time()

    try:
        meta = tr.read_map(args.version, args.root)
        u, size = tr.map_lattice(meta)
        ground = tr.drawn_ground(u["cells"], size)
        city = tr.ground_ring(ground)
    except ValueError as e:
        raise SystemExit(str(e))
    fit = meta["fit"]
    clip = fit["bounds_wgs84"]
    cut_to = tr.ground_local(fit, ground)
    gtfs = args.gtfs or RAW / f"septa_gtfs_{args.release}.zip"
    if not gtfs.exists():
        raise SystemExit(f"{gtfs} is missing; scripts/04r_fetch_transit.py downloads it")
    feeds = tr.read_gtfs(gtfs)
    track_files = [] if args.no_tracks else args.tracks or [
        path for a in meta["areas"] if (path := RAW / f"{a['area']}_rail_overpass.json").exists()]
    absent = [str(path) for path in track_files if not path.exists()]
    if absent:
        raise SystemExit(f"no such file: {', '.join(absent)} (--tracks takes an Overpass reply of railway ways)")
    tracks = tr.Tracks({"elements": [el for path in track_files for el in json.loads(path.read_text())["elements"]]}) \
        if track_files else None

    files, routes, rail_lines, off_ground, off_track = {}, {}, {}, [], []
    for feed in feeds.values():
        shapes = tr.shapes_by_id(feed["shapes"])
        used = defaultdict(set)
        for t in feed["trips"]:
            used[t["route_id"]].add(t["shape_id"])
        for r in feed["routes"]:
            rid = r["route_id"]
            kind = tr.route_kind(rid, r["route_type"])
            if kind is None or not used[rid]:
                continue
            ours = [shapes[sid] for sid in sorted(used[rid]) if sid in shapes]
            pieces, seen = [], set()
            for sid in sorted(used[rid]):
                if sid not in shapes:
                    continue
                found = tr.shape_pieces(*shapes[sid], fit, clip, kind, None, cut_to, tracks)
                if kind == "rail" and found and found == tr.shape_pieces(*shapes[sid], fit, clip, kind, None, cut_to):
                    off_track.append(f"{rid} shape {sid}")  # no mapped main track beside it: SEPTA's own line
                for i, piece in enumerate(found):
                    key = tuple(piece["pts"])
                    # Several GTFS shapes are the same line inside the map: one copy is kept
                    if len(key) < 4 or key in seen:
                        continue
                    seen.add(key)
                    pieces.append({"id": f"{sid}" if i == 0 else f"{sid}.{i}", **piece})
            if not pieces:
                # In the feed's box but never on a frame: said once, so nobody looks for its file
                if any(tr.shape_pieces(*s, fit, clip, kind, None) for s in ours):
                    off_ground.append(rid)
                continue
            files[f"routes/{rid}.json"] = json.dumps({"route": rid, "shapes": pieces}, separators=(",", ":"))
            routes[rid] = {"kind": kind, "color": "#" + (r.get("route_color") or "666666"),
                           "name": r.get("route_long_name") or r.get("route_short_name") or rid,
                           "short": r.get("route_short_name") or rid}
            if kind == "rail":
                # TrainView calls the line "Media/Wawa"; GTFS calls it "Media/Wawa Line"
                rail_lines[routes[rid]["name"].removesuffix(" Line")] = rid
            print(f"  {rid:>8} {kind:8} {len(pieces)} shapes")

    index = {"gtfs_release": args.release, "gtfs_sha256": hashlib.sha256(gtfs.read_bytes()).hexdigest(),
             "map_version": meta["version"], "routes": routes, "rail_lines": rail_lines, "city": city,
             "city_about": CITY_ABOUT, "rail_track": [path.name for path in track_files],
             "credit": "Vehicle positions and route shapes: SEPTA."
                       + (" Rail track: © OpenStreetMap contributors." if track_files else "")}
    files["routes.json"] = json.dumps(index, separators=(",", ":"))

    out = args.root / "output" / "media" / "transit" / args.release
    (out / "routes").mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        tmp = out / (rel + ".tmp")
        tmp.write_text(text)
        tmp.replace(out / rel)  # whole files only: the viewer may be reading while this runs
    # What an earlier run wrote and this one doesn't (a route that left the map, the
    # original project's El timetable) would be served as if it were current
    for old in sorted(out.rglob("*.json")):
        if old.relative_to(out).as_posix() not in files:
            old.unlink()
            print(f"  removed {old.relative_to(out)} (an earlier run's)")

    if off_ground:
        print(f"in the map's lon/lat box but never on drawn ground, so without a file: {', '.join(off_ground)}")
    if off_track:
        why = "--no-tracks" if args.no_tracks else "no mapped main track beside them"
        print(f"rail shapes left as the timetable draws them ({why}): {', '.join(off_track)}")
    sizes = sum(len(text.encode()) for text in files.values())
    print(f"{len(routes)} routes ({sum(r['kind'] == 'bus' for r in routes.values())} bus) for map version "
          f"{meta['version']}, drawn ground {len(u['cells'])} cells; "
          f"{sizes / 1e3:.1f} kB in {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
