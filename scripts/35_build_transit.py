"""Build the static files for the live transit layer (viewer/transit.js).

Input:  data/raw/septa_gtfs_<release>.zip (scripts/04r_fetch_transit.py): of
        both timetables the routes, trips, shapes and directions; of the
        railways' also the stations and the stop times (stops.txt,
        stop_times.txt, 2.9 MB; the bus timetable's stop times, 134 MB, the
        trolley's among them, are never opened),
        output/media/tiles/<version>/map.json (the lon/lat -> pixel fit, and
        the areas whose frames are the drawn ground),
        data/raw/<area>_rail_overpass.json (OpenStreetMap's railway and tram
        ways, on disk for the scene's own tracks; no request is made here),
        config/<area>.json of the map's areas ("wgs84_to_nad83_m")
Output: output/media/transit/<release>/
          routes.json          every drawn route: kind, SEPTA color, name;
                               Regional Rail line names; "city": the outline
                               of drawn ground in map px (a vehicle outside
                               it isn't drawn); "stamp": of the route files
          routes/<route>.json  that route's shapes in map px, cut to drawn
                               ground; a rail or trolley shape also says
                               which way it leads ("dir", "to"; "to" may
                               hold the entry "*", see below)

SEPTA draws its rail shapes loosely (the Media/Wawa shape runs up to 60 px
beside the drawn rails), so a rail shape takes the line of OpenStreetMap's
main track where one runs beside it all the way, and a trolley's the mapped
tram line (pixelmedia.transit.Tracks): each direction the track it uses, by
the ways' tags (railway:preferred_direction) or, where they say nothing, the
one to its right. --no-tracks leaves both as the timetable draws them. Bus
shapes are SEPTA's as they are, but for a spur: a stretch shorter than 15 m
on which the line turns one way and then sharply the other, where it rounds
a corner (pixelmedia.transit.spurs says it in full, with its constants). A
bus drawn on one stands across its street. The point at the spur's tip is
left out, so the line runs straight from the point before it to the point
after it, and every point left out is printed with its shape. On this map:
one point of each of D1_BUS's two shapes, where the bus leaves the trolley's
street (Nov. 27, 2026). A rail or trolley shape never loses a point this way.

Which way a shape leads. "dir" is the direction of the trips that run a rail
or trolley shape, "to" the sorted list of where they are bound: the trips'
headsigns and, for a railway, the far ends its trains run on to on other
lines (pixelmedia.transit.shape_runs). The feed names far ends that no
timetable lists, so where ONE direction of a railway runs on, the "to" of
its shapes holds the entry "*" (pixelmedia.transit.ANYWHERE: every other
place; no name, and first in the sorted list), and the shapes of the other
direction also name the stations a train can still end at from the map on.
Those are read from the railways' stops.txt and stop_times.txt
(pixelmedia.transit.stops_ahead); without them nothing more is said. The
page takes a destination that no shape of the route names for the direction
that says "*" (viewer/transit_core.js boundFor). The trolley's shapes name
what its headsigns name.

Every shape is moved by the datum shift of the map's areas before it is
projected (config "wgs84_to_nad83_m": the timetable and OpenStreetMap are
true WGS84, the map is drawn in NAD83, 1.1 m or 3.7 map px apart in Media;
the track paint moves the tracks it draws the same way).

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

The stamp. A site sends the route files to be kept for an hour, and their
names do not change when they do. routes.json, which the page asks the
server about every time, carries a stamp of the routes/<route>.json files
written with it, of their own bytes (pixelmedia.transit.stamp), and the page
asks for each of them as routes/<route>.json?v=<stamp>: a browser that has
an earlier build's route files asks for these the first time it reads this
routes.json. The site's assembly refuses route files that do not hash to it
(scripts/45_build_site.py).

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
STAMP_ABOUT = ("Of the files routes/<route>.json written with this one, by their bytes: the page asks for each "
               "as routes/<route>.json?v=<stamp>.")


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
        shift = tr.datum_shift(meta)
    except ValueError as e:
        raise SystemExit(str(e))
    fit = meta["fit"]
    clip = fit["bounds_wgs84"]
    cut_to = tr.ground_local(fit, ground)
    gtfs = args.gtfs or RAW / f"septa_gtfs_{args.release}.zip"
    if not gtfs.exists():
        raise SystemExit(f"{gtfs} is missing; scripts/04r_fetch_transit.py downloads it")
    feeds = tr.read_gtfs(gtfs, tables=("routes", "trips", "shapes", "directions"))
    track_files = [] if args.no_tracks else args.tracks or [
        path for a in meta["areas"] if (path := RAW / f"{a['area']}_rail_overpass.json").exists()]
    absent = [str(path) for path in track_files if not path.exists()]
    if absent:
        raise SystemExit(f"no such file: {', '.join(absent)} (--tracks takes an Overpass reply of railway ways)")
    tracks = tr.Tracks({"elements": [el for path in track_files for el in json.loads(path.read_text())["elements"]]},
                       shift) if track_files else None

    files, routes, rail_lines, off_ground, off_track, spurs = {}, {}, {}, [], [], []
    for feed in feeds.values():
        shapes = tr.shapes_by_id(feed["shapes"])
        # The stations a train can still be bound for from the map on, so that a railway's shapes can say
        # more of where they lead (shape_runs). The railways' stop times only: the bus feed's (134 MB, the
        # trolley's among them) are never opened, and the trolley's shapes say what they said
        ahead = tr.stops_ahead(gtfs, "rail", feed["trips"], shapes, clip, cut_to, shift) if feed is feeds.get("rail") else None
        runs = tr.shape_runs(feed["trips"], feed.get("directions", ()), ahead)
        used = defaultdict(set)
        for t in feed["trips"]:
            used[t["route_id"]].add(t["shape_id"])
        for r in feed["routes"]:
            rid = r["route_id"]
            kind = tr.route_kind(rid, r["route_type"])
            if kind is None or not used[rid]:
                continue
            ours = [shapes[sid] for sid in sorted(used[rid]) if sid in shapes]
            pieces, seen, left_out = [], {}, {}
            for sid in sorted(used[rid]):
                if sid not in shapes:
                    continue
                # What the spur rule leaves out of a bus shape (pixelmedia.transit.remove_spurs), to be said below
                gone = []
                found = tr.shape_pieces(*shapes[sid], fit, clip, kind, None, cut_to, tracks, shift, left_out=gone)
                if kind != "bus" and found and found == tr.shape_pieces(*shapes[sid], fit, clip, kind, None, cut_to,
                                                                       None, shift):
                    off_track.append(f"{rid} shape {sid}")  # no mapped track beside it: SEPTA's own line
                # Which way a rail or trolley shape leads, as the timetable says it (a bus is put on
                # its route as before, and its shapes say no more than before)
                run = runs.get(sid, {}) if kind != "bus" else {}
                for i, piece in enumerate(found):
                    key = (tuple(piece["pts"]), run.get("dir"))
                    if len(key[0]) < 4:
                        continue
                    # Several GTFS shapes are the same line inside the map: one copy is kept, and
                    # leads wherever any of them does
                    if key in seen:
                        if "to" in seen[key]:
                            seen[key]["to"] = sorted(set(seen[key]["to"]) | set(run.get("to", ())))
                        continue
                    seen[key] = {"id": f"{sid}" if i == 0 else f"{sid}.{i}", **piece}
                    if run.get("dir") is not None:
                        seen[key].update(dir=run["dir"], to=list(run["to"]))
                    pieces.append(seen[key])
                    left_out[sid] = gone  # of the shapes that are written: a second copy of a line says nothing twice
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
            for sid, gone in left_out.items():
                for g in gone:
                    spurs.append(f"{rid} shape {sid} point {g['point']}")
                    print(f"  {rid:>8} shape {sid}: left out point {g['point']} of {g['of']} (lon {g['lon']}, lat {g['lat']}; map px "
                          f"({g['px'][0]}, {g['px'][1]})): a spur, {g['aside_m']} m aside and a turn of {g['turn_deg']} degrees on")
    # A trolley route whose buses run under its name: how the page tells them, and whose shapes they run
    for rid, entry in routes.items():
        entry.update(tr.bus_under(rid, {r: e["kind"] for r, e in routes.items()}))
        if "bus" in entry:
            print(f"  {rid:>8} a vehicle numbered {entry['bus']['from']} or higher is a bus of {entry['bus']['route']}")

    index = {"gtfs_release": args.release, "gtfs_sha256": hashlib.sha256(gtfs.read_bytes()).hexdigest(),
             "map_version": meta["version"], "routes": routes, "rail_lines": rail_lines, "city": city,
             "city_about": CITY_ABOUT, "rail_track": [path.name for path in track_files],
             "datum_shift_m": list(shift) if shift else None,
             "credit": "Vehicle positions and route shapes: SEPTA."
                       + (" Rail track: © OpenStreetMap contributors." if track_files else ""),
             # Of the route files as they are written below, by their names beside this file
             "stamp": tr.stamp({rel: text.encode() for rel, text in files.items()}), "stamp_about": STAMP_ABOUT}
    files["routes.json"] = json.dumps(index, separators=(",", ":"))

    out = args.root / "output" / "media" / "transit" / args.release
    (out / "routes").mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        tmp = out / (rel + ".tmp")
        tmp.write_bytes(text.encode())  # the bytes the stamp is of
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
        why = "--no-tracks" if args.no_tracks else "no mapped track beside them"
        print(f"rail and trolley shapes left as the timetable draws them ({why}): {', '.join(off_track)}")
    print(f"spurs left out of bus shapes (pixelmedia.transit.spurs): {len(spurs)} point{'' if len(spurs) == 1 else 's'}"
          + (f": {', '.join(spurs)}" if spurs else ""))
    sizes = sum(len(text.encode()) for text in files.values())
    print(f"{len(routes)} routes ({sum(r['kind'] == 'bus' for r in routes.values())} bus) for map version "
          f"{meta['version']}, drawn ground {len(u['cells'])} cells; "
          f"{sizes / 1e3:.1f} kB in {out} ({time.time() - t0:.0f} s)")
    print(f"stamp of the {len(files) - 1} route files (routes.json \"stamp\"): {index['stamp']}")


if __name__ == "__main__":
    main()
