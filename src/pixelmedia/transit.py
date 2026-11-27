"""Static files for the live transit layer (viewer/transit.js).

The viewer draws SEPTA vehicles on the map. Live positions come from SEPTA's
TransitView (buses, trolleys) and TrainView (Regional Rail) feeds every 15 s;
see scripts/38_live_feed.py. This module builds what doesn't change between
updates, from SEPTA's static GTFS:

- route shapes in map image pixels, so a vehicle can be snapped onto its
  route and glide along it between updates instead of cutting corners. The
  shapes are cut to drawn ground (the lattice cells that have a frame): the
  map shows nothing past it, so no vehicle and no car of a train is ever
  laid out there;
- the outline of drawn ground, which the viewer tests every report against;
- rail shapes moved onto the mapped track. SEPTA draws its rail shapes
  loosely: the Media/Wawa shape strays up to 28 m from the main track (60
  map px from the nearest mapped rail), through the trees and house lots
  east of the station, while OpenStreetMap's main track lies on the drawn
  rails (Nov. 25). A train laid out on the shape would ride beside its
  track, so a rail shape takes the line of the main track that runs beside
  it (Tracks);
- each direction on its own track (Nov. 27): where a line has two tracks,
  a shape takes the one its direction uses, by the mapped ways' tags
  (railway:preferred_direction) and, where they say nothing, the one to its
  right in the direction of travel. A trolley's shape takes the mapped tram
  line the same way (it was the timetable's own line, 2 to 6 px beside the
  rails) and ends where the mapped track ends. The lines are the ones the
  track paint lays its rails along (pixelmedia.railpaint): moved by the
  config's "wgs84_to_nad83_m", corners rounded;
- the datum shift: the timetable's lines and OpenStreetMap's are true WGS84,
  the map's frame is NAD83 (pixelmedia.datum), 1.1 m apart in Media, which
  is 3.7 map px. Every shape is moved by the config's shift before it is
  projected (datum_shift), as the paint moves the tracks it draws;
- which way a shape leads: "dir" and "to" of a rail or trolley shape, from
  the timetable's trips (shape_runs), so the viewer can put a vehicle on the
  shape of its direction by what its report says (transit_core.js snap).
  Where one direction of a railway runs on onto other lines, the "to" of
  its shapes holds the entry "*" (ANYWHERE: every other place), and the
  shapes of the other direction name the stations a train can still end at
  from the map on (stops_ahead);
- which stretches of a rail or trolley shape are in a tunnel, where a map
  has any (OSM tunnel ways, matched by railway type and direction). Media
  has none: no railway way inside the map carries a tunnel tag, so the build
  passes tunnels=None and every shape's "tunnels" list is empty.

The original project also placed Market-Frankford El trains from the
timetable (SEPTA publishes no live El positions). That line ends about
12 km to the east of this map, so the timetable half is gone, and with it
the only reader of the bus timetable's stop_times.txt (134 MB unpacked, the
trolley's stop times among them): that table is never opened. The railways'
stop_times.txt (2.9 MB) IS read, with their stops.txt, by stops_ahead: the
stations a train can still be bound for once it is on the map.

Distances along shapes are in map image pixels (the same units the viewer
draws in). Vehicles sit at ground level (h = 0): elevated track (rail
viaducts) isn't modeled in the scene; it comes from the aerial photo draped
flat, so the drawn track is where the ground-level projection puts it.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, box
from shapely.strtree import STRtree

from . import datum
from .projection import REPO_ROOT, area_setup, load_config
from .regions import union_lattice
from .viewer_geo import lonlat_to_px

# Equirectangular meters around latitude 40 (Media is at 39.92): plenty for
# 10 m buffers and 5 m spacing over the map (scale error under 0.5%)
LAT0 = 40.0
M_PER_DEG_LAT = 110_540.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))

DENSIFY_M = 5.0           # spacing for tunnel tests before simplifying
SIMPLIFY_PX = 2.0         # about 0.6 m: well under a vehicle's width
# A shape laid on mapped track stays this close to the track's line, and its points keep a tenth of a
# pixel: a car is drawn centred on two rails 5 to 9 px apart, and 2 px beside them shows
TRACK_SIMPLIFY_PX = 0.25
# A rail shape that stays this close to one mapped main track, all the way, is
# that track drawn loosely (the Media/Wawa shape strays up to 28 m from it; the
# next railway over would be hundreds of meters away)
TRACK_NEAR_M = 40.0
TUNNEL_NEAR_M = 10.0      # a shape point this close to a tunnel way, running the same way, is in it
TUNNEL_ANGLE_DEG = 30.0

# Which OSM railway types can carry each kind of vehicle underground;
# trolleys may be mapped as tram, light_rail or subway.
TUNNEL_TYPES = {"trolley": {"tram", "light_rail", "subway"}, "rail": {"rail"}}
# The mapped ways a trolley's shape is laid on (Tracks); a railway's are the ways tagged usage=main
TRAM_TYPES = {"tram", "light_rail"}
# Track a vehicle in service passes only when nothing else leads on: a path over it loses to one without
SIDE_SERVICES = {"spur", "siding", "yard"}
# More ways through one junction-rich stretch than this are not searched (a town has a handful)
MAX_PATHS = 2000


def local_m(lon, lat):
    return (np.asarray(lon, float) * M_PER_DEG_LON, np.asarray(lat, float) * M_PER_DEG_LAT)


def lonlat_from_local(x, y):
    return np.asarray(x, float) / M_PER_DEG_LON, np.asarray(y, float) / M_PER_DEG_LAT


# --- GTFS reading ---------------------------------------------------------------
def read_gtfs(path, tables=("routes", "trips", "shapes")) -> dict:
    """{"bus": {table: [rows]}, "rail": {...}} from SEPTA's gtfs_public.zip,
    which holds google_bus.zip and google_rail.zip. Read in memory; nothing
    is unpacked. Only the named tables are read: route shapes need these
    three, and stop_times.txt (134 MB unpacked in the bus feed) is never
    opened unless a caller asks for it."""
    wanted = tuple(tables)
    feeds = {}
    with zipfile.ZipFile(path) as outer:
        for feed, inner_name in (("bus", "google_bus.zip"), ("rail", "google_rail.zip")):
            with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                tables = {}
                for name in wanted:
                    member = f"{name}.txt"
                    if member in inner.namelist():
                        text = inner.read(member).decode("utf-8-sig")
                        tables[name] = list(csv.DictReader(io.StringIO(text)))
                feeds[feed] = tables
    return feeds


def route_kind(route_id: str, route_type: str) -> str | None:
    """bus, trolley or rail; None for routes the layer doesn't draw:
    SEPTA's two subway lines, which are in neither live feed (the
    Market-Frankford El, L1) or underground (the Broad Street Line, B1 to
    B3). Neither comes within 10 km of this map."""
    if route_type == "2":
        return "rail"
    if route_type == "1" and (route_id == "L1" or route_id.startswith("B")):
        return None
    if route_type in ("0", "1"):  # trolleys; M1, the Norristown line, is light metro
        return "trolley"
    if route_type in ("3", "11"):  # 11: trackless trolley (59, 66, 75), drawn as a bus
        return "bus"
    return None


# A bus under a trolley route's name. Where a trolley line is cut short, buses run the rest of it, and the
# live feed reports them under the trolley's route: on Nov. 27, 2026 the trolleys of route D1 turned back
# 4 km east of this map and bus no. 3684 came through the town as "D1". Only its number tells such a bus
# from a trolley. The cars of SEPTA's two lines of this kind (D1 and D2, long known as Routes 101 and 102)
# are numbered 100 to 128, its buses carry four digits: SEPTA's own list of all vehicles, read twice on
# Nov. 27, 2026, had the trolleys 101, 108, 109, 111, 115, 116, 118 and 125 on the two lines and the buses
# 3064 to 3728 on the routes of this map. So a vehicle of such a route numbered this or higher is a bus
# (viewer/transit_core.js numberedFrom).
BUS_NUMBERS_FROM = 1000


def bus_under(route_id: str, kinds: dict) -> dict:
    """What routes.json says in the entry of a trolley route whose buses run under its name: "bus", the
    bus route they run and the number from which a vehicle is one, and "bus_about". The timetable has
    that bus route by the trolley route's name with "_BUS" after it (D1_BUS, "Route 101 Bus"; the live
    feed never used the name). `kinds`: route id -> kind, of the routes that got a file. {} for every
    other route: its entry is as it was."""
    bus = route_id + "_BUS"
    if kinds.get(route_id) != "trolley" or kinds.get(bus) != "bus":
        return {}
    return {"bus": {"route": bus, "from": BUS_NUMBERS_FROM},
            "bus_about": "A vehicle the live feed reports on this route is a bus, not a trolley, when its number is "
                         "\"from\" or higher (a whole number written in digits; SEPTA numbers the cars of its lines of "
                         "this kind 100 to 128 and its buses with four digits, seen Nov. 27, 2026). The page draws it "
                         "as a bus, on the shapes of \"route\": the bus route the timetable has for this line."}


def shapes_by_id(rows) -> dict:
    """shape_id -> (lon array, lat array) in sequence order."""
    pts = defaultdict(list)
    for r in rows:
        pts[r["shape_id"]].append((int(r["shape_pt_sequence"]), float(r["shape_pt_lon"]), float(r["shape_pt_lat"])))
    out = {}
    for sid, p in pts.items():
        p.sort()
        out[sid] = (np.array([q[1] for q in p]), np.array([q[2] for q in p]))
    return out


# In a shape's "to": every other place. A vehicle whose report names a destination that no shape of its
# route names is on a shape that says this (viewer/transit_core.js boundFor)
ANYWHERE = "*"


def shape_runs(trips, directions=(), ahead=None) -> dict:
    """shape_id -> {"dir", "to"}: which way the trips that run a shape go, in the timetable's own words.

    "dir"  the trips' direction_id ("0" or "1"); None where the table has no such column or the shape's
           trips differ
    "to"   the destinations a vehicle on the shape may be bound for, sorted: the trips' trip_headsign,
           and, for trips toward the middle of the network (directions.txt calls their direction
           "Inbound"), the headsigns of the outbound trips of other routes that the same train runs
           next (trips of one service_id and block_id). SEPTA's trains run through Center City: the
           timetable's Media/Wawa trip 3500 ends at "Center City Philadelphia", its block goes on as a
           Lansdale/Doylestown trip, and the live feed says "Doylestown" of that train while it is
           still in Media

    trips, directions: the rows of trips.txt and directions.txt (route_id, direction_id, direction);
    without directions.txt no trip is known to run on.

    ahead (stops_ahead): shape_id -> the stations a vehicle on the shape can still be bound for from
    the map on. With it, a route of two directions of which ONE runs on as other routes' trips says
    more. Which far ends a day's trains have is not the timetable's list (Nov. 27, 2026: Media/Wawa
    trains bound for "Norristown TC", "Chestnut H East", "Lansdale"; the weekday trips name five other
    ends), but the other direction ends on the line itself, at stations the timetable does list. So
    the shapes of the other direction gain their trips' stations from the map on (a train that ends
    short of the line's end names one of them: "Elwyn"), and the shapes of the direction that runs on
    gain ANYWHERE: a destination that no shape of the route names leads that way. Only where the
    stations of EVERY shape of the other direction are known: said without them, a train of the other
    direction bound for a station the headsigns do not name would be sent the wrong way. A route none
    of whose directions runs on (the trolley: each direction ends at its own end), or both, says no
    more than before; nor does any route without `ahead`."""
    way = {(d.get("route_id"), d.get("direction_id")): (d.get("direction") or "").strip().lower() for d in directions}
    blocks = defaultdict(list)
    for t in trips:
        if t.get("block_id") and way.get((t.get("route_id"), t.get("direction_id"))):
            blocks[(t.get("service_id"), t["block_id"])].append(t)
    out = {}
    of, on = defaultdict(lambda: defaultdict(set)), defaultdict(set)  # a route's shapes by direction; its directions that run on
    for t in trips:
        run = out.setdefault(t["shape_id"], {"dirs": set(), "to": set()})
        run["dirs"].add(t.get("direction_id") or None)
        of[t.get("route_id")][t.get("direction_id") or None].add(t["shape_id"])
        if t.get("trip_headsign"):
            run["to"].add(t["trip_headsign"])
        if way.get((t.get("route_id"), t.get("direction_id"))) == "inbound":
            for mate in blocks.get((t.get("service_id"), t.get("block_id")), ()):
                if mate["route_id"] != t["route_id"] and mate.get("trip_headsign") \
                        and way[(mate["route_id"], mate.get("direction_id"))] == "outbound":
                    run["to"].add(mate["trip_headsign"])
                    on[t.get("route_id")].add(t.get("direction_id"))
    for route, by_dir in of.items():
        if ahead is None or len(by_dir) != 2 or len(on[route]) != 1 or None in by_dir:
            continue
        (beyond,) = on[route]
        (own,) = set(by_dir) - {beyond}
        if any(len(out[sid]["dirs"]) != 1 for sids in by_dir.values() for sid in sids) or any(sid not in ahead for sid in by_dir[own]):
            continue  # a shape run both ways, or stations not known: nothing more is said
        for sid in by_dir[own]:
            out[sid]["to"].update(ahead[sid])
        for sid in by_dir[beyond]:
            out[sid]["to"].add(ANYWHERE)
    return {sid: {"dir": next(iter(run["dirs"])) if len(run["dirs"]) == 1 else None, "to": sorted(run["to"])}
            for sid, run in out.items()}


def stops_ahead(gtfs, feed: str, trips, lines: dict, clip_box, ground=None, shift_m=None) -> dict:
    """shape_id -> the names of the stations a vehicle on the shape can still be bound for once it is
    on the map, sorted: every stop of the shape's trips from the map on. A trip's stops are taken in
    its own order from the first one that lies at or after the place where the shape first comes onto
    the map (measured along the timetable's line); a stop the vehicle has passed before it reaches
    the map is no destination of a vehicle that is on the map (Media/Wawa outbound: Media, Elwyn,
    Wawa; not Moylan-Rose Valley, 530 m before drawn ground). A shape that never comes onto the map
    has an empty list; a shape none of whose trips has stop times is left out (not known).

    gtfs, feed: SEPTA's gtfs_public.zip and which of its two timetables ("rail"): that one's
    stops.txt and stop_times.txt are read, in memory. The railways' stop_times.txt is 2.9 MB; the bus
    feed's (134 MB, the trolley's among them) is not for this: the trolley's file says no more than
    its headsigns. A timetable without the two tables gives {}.
    trips: the rows of that timetable's trips.txt; lines: shapes_by_id of its shapes.txt.
    clip_box, ground, shift_m: the map, as shape_pieces takes them (the shape and its stops are true
    WGS84 and are moved by shift_m first; the box and the ground are the map's own)."""
    from shapely.geometry import Point

    with zipfile.ZipFile(gtfs) as outer, zipfile.ZipFile(io.BytesIO(outer.read(f"google_{feed}.zip"))) as inner:
        if not {"stops.txt", "stop_times.txt"} <= set(inner.namelist()):
            return {}
        rows = lambda name: csv.DictReader(io.StringIO(inner.read(name).decode("utf-8-sig")))
        stops = {s["stop_id"]: s for s in rows("stops.txt")}
        calls = defaultdict(list)
        for r in rows("stop_times.txt"):
            calls[r["trip_id"]].append((int(r["stop_sequence"]), r["stop_id"]))
    bx0, by0 = local_m(clip_box[0], clip_box[1])
    bx1, by1 = local_m(clip_box[2], clip_box[3])
    area = box(float(bx0), float(by0), float(bx1), float(by1))
    if ground is not None:
        area = area.intersection(ground)

    def local(lon, lat):
        if shift_m:
            lon, lat = datum.wgs84_to_working(lon, lat, shift_m=shift_m)
        return np.column_stack(local_m(lon, lat))

    runs = defaultdict(set)  # a shape's trips, each as its stops in order
    for t in trips:
        if t.get("trip_id") in calls:
            runs[t["shape_id"]].add(tuple(sid for _, sid in sorted(calls[t["trip_id"]])))
    out = {}
    for shape_id, trips_stops in runs.items():
        if shape_id not in lines:
            continue
        line = LineString(local(*lines[shape_id]))
        inside = line.intersection(area)
        parts = [g for g in getattr(inside, "geoms", [inside]) if isinstance(g, LineString) and g.length >= 1]
        names = set()
        if parts:
            first = min(line.project(Point(c)) for g in parts for c in (g.coords[0], g.coords[-1]))
            where = {}  # a stop -> how far along the line it lies
            for ids in trips_stops:
                known = [sid for sid in ids if sid in stops]
                for sid in known:
                    if sid not in where:
                        where[sid] = line.project(Point(local([float(stops[sid]["stop_lon"])], [float(stops[sid]["stop_lat"])])[0]))
                start = next((i for i, sid in enumerate(known) if where[sid] >= first), len(known))
                names.update(stops[sid].get("stop_name") or sid for sid in known[start:])
        out[shape_id] = sorted(names)
    return out


# --- tunnels ----------------------------------------------------------------------
class Tunnels:
    """OSM tunnel ways in local meters, queried by railway type."""

    def __init__(self, osm: dict):
        self.lines, self.types = [], []
        for el in osm.get("elements", []):
            geom = el.get("geometry")
            if el.get("type") != "way" or not geom or len(geom) < 2:
                continue
            x, y = local_m([g["lon"] for g in geom], [g["lat"] for g in geom])
            self.lines.append(LineString(np.column_stack([x, y])))
            self.types.append(el["tags"].get("railway"))
        self.tree = STRtree(self.lines) if self.lines else None

    def flags(self, x, y, kind: str) -> np.ndarray:
        """True for each point (local m) of a shape of `kind` that lies in a
        tunnel: within TUNNEL_NEAR_M of a tunnel way of a matching railway
        type that runs in the same direction (so a surface track crossing
        over a subway, or running beside a tunnel portal, isn't hidden)."""
        n = len(x)
        out = np.zeros(n, bool)
        allowed = TUNNEL_TYPES.get(kind)
        if not allowed or self.tree is None or n < 2:
            return out
        from shapely.geometry import Point
        dx, dy = np.gradient(np.asarray(x, float)), np.gradient(np.asarray(y, float))
        for i in range(n):
            p = Point(x[i], y[i])
            for j in self.tree.query(p.buffer(TUNNEL_NEAR_M)):
                if self.types[j] not in allowed:
                    continue
                line = self.lines[j]
                if line.distance(p) > TUNNEL_NEAR_M:
                    continue
                d = line.project(p)
                a, b = line.interpolate(max(d - 2, 0)), line.interpolate(min(d + 2, line.length))
                tx, ty = b.x - a.x, b.y - a.y
                norm = math.hypot(tx, ty) * math.hypot(dx[i], dy[i])
                if norm == 0:
                    continue
                cos = abs(tx * dx[i] + ty * dy[i]) / norm
                if cos >= math.cos(math.radians(TUNNEL_ANGLE_DEG)):
                    out[i] = True
                    break
        return out


# --- mapped track -----------------------------------------------------------------
def datum_shift(meta: dict):
    """The (east, north) meters by which true WGS84 coordinates are moved into the map's frame: the
    "wgs84_to_nad83_m" of the configs of the areas map.json names (pixelmedia.datum: the track paint
    moves OpenStreetMap's lines by it, and so must whatever is laid on the painted track). None where
    no area has the key. Areas of one map that disagree are refused: ValueError."""
    shifts = {tuple(float(v) for v in load_config(a["area"]).get("wgs84_to_nad83_m") or (0.0, 0.0))
              for a in meta.get("areas") or ()}
    if len(shifts) > 1:
        raise ValueError(f"the areas of map version {meta.get('version')} move WGS84 coordinates by different "
                         f"amounts ({sorted(shifts)}): one map has one frame, and its shapes one shift")
    shift = next(iter(shifts), (0.0, 0.0))
    return shift if any(shift) else None


def _left_of(line: LineString, points) -> float:
    """How far to the left of `line`, in its own direction, the points lie on average (negative: to its
    right). Meters, x east and y north."""
    total = 0.0
    for q in points:
        d = line.project(q)
        a, b = line.interpolate(max(d - 1.0, 0.0)), line.interpolate(min(d + 1.0, line.length))
        p = line.interpolate(d)
        total += ((b.x - a.x) * (q.y - p.y) - (b.y - a.y) * (q.x - p.x)) / max(math.hypot(b.x - a.x, b.y - a.y), 1e-9)
    return total / max(len(points), 1)


class Tracks:
    """OpenStreetMap's track, in local meters, as the lines a vehicle is laid out on.

    lines   the main-line railway track: the ways tagged railway=rail and usage=main, joined end to end
            where they meet, so each line is one track across the map (sidings, yards and crossovers
            are left out: a train is not laid out on them)
    ways    the trolley's track: every way tagged railway=tram or light_rail, each on its own with its
            tags. A trolley's line through them is found for each shape (follow): through a switch,
            over a crossover, along the track its direction uses

    Both are what the track paint draws (pixelmedia.railpaint): moved by shift_m, the config's
    "wgs84_to_nad83_m" (OpenStreetMap is true WGS84; without it they lie 1.1 m, 3.7 map px, beside
    the painted rails), and with their corners rounded as the paint rounds them (railpaint._rounded:
    a mapped curve is straight pieces that turn by up to 10 degrees, the painted one is not)."""

    def __init__(self, osm: dict, shift_m=None):
        from shapely.ops import linemerge

        from .railpaint import _rounded

        self.rounded = _rounded
        main, self.ways, self.tagged = [], [], []
        for el in osm.get("elements", []):
            tags, geom = el.get("tags") or {}, el.get("geometry")
            if el.get("type") != "way" or not geom or len(geom) < 2:
                continue
            lon, lat = [g["lon"] for g in geom], [g["lat"] for g in geom]
            if shift_m:
                lon, lat = datum.wgs84_to_working(lon, lat, shift_m=shift_m)
            line = LineString(np.column_stack(local_m(lon, lat)))
            if tags.get("railway") == "rail" and tags.get("usage") == "main":
                main.append(line)
                self.tagged.append((line, tags))
            elif tags.get("railway") in TRAM_TYPES:
                self.ways.append((line, tags))
        merged = linemerge(main) if main else None
        joined = [] if merged is None else list(getattr(merged, "geoms", [merged]))
        self.lines = [_rounded(g) for g in joined]
        # which mapped ways each joined line is made of (their tags may say which way it is run)
        self.made_of = [[(w, tags) for w, tags in self.tagged if g.distance(w.interpolate(0.5, normalized=True)) < 0.01]
                        for g in joined]

    @staticmethod
    def _against(way: LineString, tags: dict, forward: bool) -> bool:
        """Is a way run against the direction its tags give it? forward: the vehicle runs the way from
        its first point to its last."""
        said = str(tags.get("railway:preferred_direction", "")).lower()
        return (said == "forward" and not forward) or (said == "backward" and forward)

    def _paths(self, area):
        """Every line a trolley can take through the mapped ways, each in both directions: [(LineString,
        [(way, tags, forward?)])]. A line runs from a way's loose end, or from a way's end outside
        `area`, through the junctions to another such end, and takes no way twice. (A way's end outside
        the area ends the line: two tracks that meet far outside the map would otherwise be one line
        that passes the map twice.)"""
        ends = defaultdict(list)  # a node -> [(way index, is it the way's first point?)]
        for i, (line, _) in enumerate(self.ways):
            for first in (True, False):
                x, y = line.coords[0 if first else -1][:2]
                ends[(round(x, 2), round(y, 2))].append((i, first))
        from shapely.geometry import Point

        node = lambda i, first: tuple(round(v, 2) for v in self.ways[i][0].coords[0 if first else -1][:2])
        outside = {n for n in ends if not area.contains(Point(n))}
        paths = []

        def walk(i, first, steps):
            steps = steps + [(i, first)]
            there = node(i, not first)
            onward = [] if there in outside else [(j, f) for j, f in ends[there] if all(j != k for k, _ in steps)]
            if not onward:
                paths.append(steps)
            if len(paths) > MAX_PATHS:
                raise ValueError(f"more than {MAX_PATHS} lines lead through the mapped tram ways: too many "
                                 "junctions to tell a trolley's line among them (Tracks._paths)")
            for j, f in onward:
                walk(j, f, steps)

        for n, here in ends.items():
            if len(here) == 1 or n in outside:
                for i, first in here:
                    walk(i, first, [])
        out = []
        for steps in paths:
            coords = []
            for i, first in steps:
                c = list(self.ways[i][0].coords) if first else list(self.ways[i][0].coords)[::-1]
                coords.extend(c if not coords else c[1:])
            out.append((LineString(coords), [(self.ways[i][0], self.ways[i][1], first) for i, first in steps]))
        return out

    def follow(self, part: LineString, area, kind: str = "rail"):
        """`part` (a stretch of a rail or trolley shape inside `area`, local meters) moved onto the
        track that runs beside it, in the shape's direction. The track must stay within TRACK_NEAR_M
        of the shape all the way; where none does, `part` comes back as it is.

        Where more than one track does (the two tracks of a line), the shape takes the one its
        direction uses: first the one whose ways' railway:preferred_direction tags it runs with (the
        fewer meters against a tag, the better), then the one with less side track in it (a spur, a
        siding, a yard: SIDE_SERVICES), then the one to the right in the direction of travel.

        A rail shape takes the track's own stretch inside `area`: it ends where the track leaves the
        area, which is beside where the shape did, a little before or after. A trolley's takes the
        stretch beside itself: it ends abreast of the shape's end, at the track's end where the shape
        runs past it, and where the shape was cut at the area's edge, where the track leaves the area."""
        from shapely.geometry import Point
        from shapely.ops import substring

        samples = [part.interpolate(d) for d in np.append(np.arange(0.0, part.length, 10.0), part.length)]
        if kind == "rail":
            found = [(line, [(w, tags, None) for w, tags in ways]) for line, ways in zip(self.lines, self.made_of)]
        else:
            found = [(self.rounded(line), steps) for line, steps in self._paths(area)] if self.ways else []
        best, best_key, near = None, None, part.buffer(TRACK_NEAR_M)
        for line, steps in found:
            dist = [line.distance(q) for q in samples]
            if max(dist) > TRACK_NEAR_M:
                continue
            s0, s1 = line.project(samples[0]), line.project(samples[-1])
            if s0 == s1 or (kind != "rail" and s0 > s1):
                continue  # a trolley's line is searched in both directions: this is the other one
            against = side = 0.0
            for way, tags, forward in steps:
                if forward is None:  # a joined railway line: which way round the way lies in it
                    forward = (line.project(Point(way.coords[0])) < line.project(Point(way.coords[-1]))) == (s0 < s1)
                beside = way.intersection(near).length
                against += beside if self._against(way, tags, forward) else 0.0
                side += beside if tags.get("service") in SIDE_SERVICES else 0.0
            left = _left_of(line if s0 < s1 else line.reverse(), samples)
            key = (round(against, 1), round(side, 1), -round(left, 2), float(np.mean(dist)))
            if best_key is None or key < best_key:
                best, best_key = line, key
        if best is None:
            return part
        s0, s1 = best.project(samples[0]), best.project(samples[-1])
        inside = best.intersection(area)
        pieces = [g for g in getattr(inside, "geoms", [inside]) if isinstance(g, LineString) and g.length >= 1]
        if s0 == s1 or not pieces:
            return part
        # The track may cross the area more than once: the stretch beside this part of the shape
        piece = min(pieces, key=lambda g: g.distance(best.interpolate((s0 + s1) / 2)))
        a0, a1 = best.project(Point(piece.coords[0])), best.project(Point(piece.coords[-1]))
        piece = piece if (a1 - a0) * (s1 - s0) > 0 else piece.reverse()
        if kind == "rail":
            return piece
        # A trolley's shape may end in the middle of the map (a short turn, the end of the line)
        edge = area.boundary
        t0 = 0.0 if edge.distance(samples[0]) < 1.0 else piece.project(samples[0])
        t1 = piece.length if edge.distance(samples[-1]) < 1.0 else piece.project(samples[-1])
        return substring(piece, t0, t1) if t1 - t0 >= 1.0 else part


# --- drawn ground -----------------------------------------------------------------
def px_to_lonlat(fit: dict, x, y):
    """Map px -> lon/lat: map.json's fit run backward. The fit is all but
    linear over a town (its curved terms move a point by under a pixel), so
    stepping with the slope at the middle shrinks the error more than a
    thousandfold each round: after four it is below a millionth of a pixel
    on Media's map, and six are run."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cx, cy = np.asarray(fit["cx"]), np.asarray(fit["cy"])
    (a, b), (c, d) = np.linalg.inv([[cx[1], cx[2]], [cy[1], cy[2]]])
    u, v = np.zeros_like(x), np.zeros_like(y)
    for _ in range(6):
        px, py = lonlat_to_px(fit, fit["lon0"] + u * fit["su"], fit["lat0"] + v * fit["sv"])
        u, v = u + a * (x - px) + b * (y - py), v + c * (x - px) + d * (y - py)
    return fit["lon0"] + u * fit["su"], fit["lat0"] + v * fit["sv"]


# The stamp a description carries of the files it stands for: this many hex digits (64 bits)
STAMP_DIGITS = 16


def stamp(files: dict) -> str:
    """The stamp of a set of built files, by their own bytes: what routes.json says of its
    routes/<id>.json and occlusion.json of its mask tiles ("stamp"), and what the page puts into
    their addresses as ?v=<stamp> (viewer/transit.js). A browser may keep such a file for an hour
    or a day under its name; a build that changes one byte of one file changes the stamp, and so
    every address, and the page that reads the new description asks for none of the old files.

    files: {name: bytes, or the path of a file}, the name as the page asks for the file beside
    its description ("routes/MED.json", "occlusion_files/13/8_7.png"). The stamp is the first
    STAMP_DIGITS hex digits of the SHA-256 of one line a file, "<SHA-256 of its bytes>  <name>"
    and a line feed, in the order of the names as text (what `shasum -a 256 <the files, sorted>
    | shasum -a 256` prints). Nothing else is in it (no date, no folder of this machine): the
    same files give the same stamp again."""
    lines = hashlib.sha256()
    for name in sorted(files):
        data = files[name]
        lines.update(f"{hashlib.sha256(data if isinstance(data, bytes) else Path(data).read_bytes()).hexdigest()}"
                     f"  {name}\n".encode())
    return lines.hexdigest()[:STAMP_DIGITS]


def read_map(version: str, root=None) -> dict:
    """map.json of one cut of the map, <root>/output/media/tiles/<version>/
    (root: the folder that holds output/, default the repository).
    ValueError when there is no such cut."""
    path = Path(root or REPO_ROOT) / "output" / "media" / "tiles" / str(version) / "map.json"
    if not path.exists():
        raise ValueError(f"{path} is missing: the version must name a cut of the map (a folder of "
                         "output/media/tiles/)")
    return json.loads(path.read_text())


def map_lattice(meta: dict):
    """The frame lattice of a cut, from its map.json: (the union as
    regions.union_lattice gives it, the frame size). The areas map.json
    names are joined in its order, as the tile builder joined them, and the
    result must be the very canvas map.json describes (corner, size, cells
    per area), or what is built on it would not line up with the tiles:
    ValueError otherwise."""
    if not meta.get("areas"):
        raise ValueError(f"map version {meta.get('version')}: its map.json names no areas, so its lattice "
                         "cannot be told")
    cfgs = [load_config(a["area"]) for a in meta["areas"]]
    u = union_lattice([(c["name"], area_setup(c)[2]) for c in cfgs])
    size = cfgs[0]["camera"]["frame_px"]
    width, height = u["cols"] * size, u["rows"] * size
    if [u["x0"], u["y0"]] != list(meta["lattice_origin_px"]) or (width, height) != (meta["width"], meta["height"]):
        raise ValueError(f"the areas' lattice is {width} x {height} px at ({u['x0']}, {u['y0']}), but map version "
                         f"{meta.get('version')} is {meta['width']} x {meta['height']} at {meta['lattice_origin_px']}: "
                         "the area configs have changed since it was cut")
    cut = {a["area"]: a["cells"] for a in meta["areas"]}
    if u["counts"] != cut:
        raise ValueError(f"cells per area are {u['counts']} now, but map version {meta.get('version')} was cut "
                         f"from {cut}")
    return u, size


def drawn_ground(cells, size: int):
    """Drawn ground in map px, as a shapely polygon: the lattice cells
    (col, row) that have a frame. The map's canvas is the lattice's whole
    rectangle; the cells no frame covers show only the background."""
    from shapely.ops import unary_union

    # simplify(0) drops the points unary_union leaves at every cell corner along a straight edge
    return unary_union([box(c * size, r * size, (c + 1) * size, (r + 1) * size) for c, r in cells]).simplify(0)


def ground_ring(ground) -> list[int]:
    """The outline of drawn ground as one flat list [x0, y0, x1, y1, ...]
    in map px, not closed: what the viewer's point-in-polygon test takes
    (transit_core.js pointInPolygon knows one ring). Ground in several
    parts or with a hole cannot be said that way: ValueError."""
    if ground.geom_type != "Polygon" or len(ground.interiors):
        raise ValueError("drawn ground is in several parts or has a hole: one ring cannot describe it, and the "
                         "viewer's test takes one ring")
    return [int(round(v)) for v in np.asarray(ground.exterior.coords)[:-1].ravel()]


def ground_local(fit: dict, ground, step_px: float = 64.0):
    """Drawn ground (map px) in the local meters shapes are clipped in
    (shape_pieces). A cell's edge is straight in map px and very slightly
    bent in lon/lat, so the outline is first cut into steps short enough
    that the bend is far below a pixel."""
    from shapely import transform

    return transform(ground.segmentize(step_px),
                     lambda xy: np.column_stack(local_m(*px_to_lonlat(fit, xy[:, 0], xy[:, 1]))))


# --- shapes in map pixels ---------------------------------------------------------
def cumulative(pts: np.ndarray) -> np.ndarray:
    seg = np.hypot(*np.diff(pts, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(seg)])


def runs_of(flags) -> list[tuple[int, int, bool]]:
    """[(start index, end index inclusive, flag)] for runs of equal flags;
    neighboring runs share their boundary point so the line stays joined."""
    out, start = [], 0
    for i in range(1, len(flags)):
        if flags[i] != flags[start]:
            out.append((start, i, bool(flags[start])))
            start = i
    out.append((start, len(flags) - 1, bool(flags[start])))
    return out


# OSM tags a long rail tunnel in stretches, with gaps at its underground stations,
# which are mapped as stations, not tunnel (Philadelphia's Center City tunnel at
# Suburban and Jefferson: a train stopped there showed a car between skyscrapers,
# Nov. 18). The shortest open-air stretch between two tunnels on SEPTA's lines is
# far longer (the Main Line's short tunnels under highways are over 500 m apart).
TUNNEL_GAP_M = 250.0


def fill_tunnel_gaps(flags, xy):
    """Mark open stretches shorter than TUNNEL_GAP_M between two tunnel
    stretches as tunnel. flags: per point of xy (local meters, in order)."""
    flags = np.asarray(flags, bool).copy()
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.asarray(xy, float), axis=0).T))])
    for a, b, flag in runs_of(flags):
        # runs_of shares end points: an open run between tunnels starts and ends on tunnel points
        if not flag and 0 < a and b < len(flags) - 1 and d[b] - d[a] < TUNNEL_GAP_M:
            flags[a:b + 1] = True
    return flags


SPIKE_MAX_M = 50.0     # out-and-back shorter than this is a drawing error, not a route
SPIKE_RETRACE_M = 2.0  # coming back within this of where it turned off counts as retracing
SPIKE_COS = -0.94      # a turn of more than about 160 degrees


def remove_spikes(x, y):
    """Remove short out-and-back spikes from a shape (local meters).

    Some SEPTA GTFS shapes go a few meters out and come straight back over
    the same points (Wilmington/Newark shape 007201, points 84-88, about 20 m
    near University City). A vehicle laid out on that would fold back on
    itself, and clipping the shape (shapely's intersection) splits it into
    pieces there. A spike is a turn of more than about 160 degrees at the end
    of a stretch of at most SPIKE_MAX_M, after which the path comes back to
    within SPIKE_RETRACE_M of a point on that stretch; everything between is
    removed. Turnarounds that go around a block, U-turns onto another street
    and longer spurs to a terminal are kept. Returns new (x, y) arrays."""
    p = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    changed = True
    while changed and len(p) > 2:
        changed = False
        keep = np.ones(len(p), bool)
        keep[1:] = np.hypot(*np.diff(p, axis=0).T) > 1e-6  # drop repeated points
        p = p[keep]
        seg = np.diff(p, axis=0)
        length = np.hypot(*seg.T)
        cos = (seg[:-1] * seg[1:]).sum(1) / (length[:-1] * length[1:])
        for apex in np.nonzero(cos < SPIKE_COS)[0] + 1:
            # Points on the way out, up to SPIKE_MAX_M back from the turn
            out, run = [], 0.0
            for k in range(apex - 1, -1, -1):
                run += length[k]
                if run > SPIKE_MAX_M:
                    break
                out.append(k)
            if not out:
                continue
            # The first point on the way back that returns to one of them
            back = 0.0
            for j in range(apex + 1, len(p)):
                back += length[j - 1]
                if back > SPIKE_MAX_M + SPIKE_RETRACE_M:
                    break
                near = [k for k in out if np.hypot(*(p[j] - p[k])) <= SPIKE_RETRACE_M]
                if near:
                    k = max(near)
                    p = np.vstack([p[:k + 1], p[j + 1:]])
                    changed = True
                    break
            if changed:
                break
    return p[:, 0], p[:, 1]


# --- spurs ------------------------------------------------------------------------
# Where the bus that runs the trolley's line leaves the trolley's street, the timetable's own line for it
# does not turn the corner. It bears 27 degrees LEFT off the street for 13.4 m, to a point across the
# junction, and there turns 89 degrees right onto the cross street (D1_BUS, shapes 319621 and 319617, the
# 20th and the 422nd point: map px (5627, 1393), (5641, 1362) and on). The real bus turned without going
# there (Nov. 27, 2026, no. 3684), and the page drew it on that stretch, 87 degrees off its heading and
# across the street for half a minute; a bus that did not report there still ran out along it and back.
# No vehicle turns left in order to turn right. Such a stretch is a SPUR, and the build leaves it out of a
# bus shape (remove_spurs; never out of a rail or trolley shape, which lies on mapped track):
SPUR_MAX_M = 15.0        # it is shorter than this. A bus is 12.2 m long; the stretch found measures 13.4 m in
#                          the timetable's own line (the map draws it 34 px long: the camera foreshortens)
SPUR_TURN_DEG = 60.0     # at one end, its TIP, the line turns at least this sharply ...
SPUR_BACK_DEG = 150.0    # ... and no more than this: more is a turning back (a U-turn, or remove_spikes' out-and-back)
SPUR_ASIDE_DEG = 20.0    # at its other end the line turns the OTHER way, by this or more
SPUR_CORNER_DEG = 30.0   # and past it the line goes on this far, or more, off the way it came, to the tip's side


def spurs(x, y) -> list[dict]:
    """The spurs of a line (local meters, in order), as it stands: [{"tip", "points", "aside_m",
    "turn_deg", "aside_deg", "corner_deg"}], indices into the line as given.

    The line TURNS at a point where its direction changes by SPUR_ASIDE_DEG or more (a street that is
    drawn in many short pieces turns at none of them). A spur is a stretch of the line between two
    such points next to one another, where

    - the stretch, measured along the line, is shorter than SPUR_MAX_M;
    - at one of the two, the TIP, the line turns sharply: SPUR_TURN_DEG to SPUR_BACK_DEG;
    - at the other it turns the other way, and past the tip it does not turn the tip's way again
      within SPUR_MAX_M (turns to one side, one soon after the other, are a bend, a loop or a
      hairpin drawn in pieces);
    - the line then goes on as round a corner: its direction SPUR_MAX_M past the stretch is
      SPUR_CORNER_DEG or more off its direction SPUR_MAX_M before it, to the side the tip turns to.
      Where the two turns all but undo one another the line has stepped aside onto a way beside
      its own, and that is kept: an S-bend, a change of lane, a crossing whose two arms do not
      meet (bus route 118 at map px (6131, 2604): 87 degrees left and round to the right again
      within 9 m, 12 degrees in all).

    "tip": the point where the line turns sharply; "points": what is to be left out, the tip and
    whatever points lie on the stretch (which turn nowhere), so that the line runs straight from the
    stretch's other end to the point past the tip; "aside_m": the stretch; "turn_deg", "aside_deg":
    the turns at the tip and at the other end; "corner_deg": how far the line goes on off its way.
    The first and the last point of a line turn nowhere and are never left out: a line that begins
    or ends with a short stretch keeps it. A point given several times in a row is one point."""
    p = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    if len(p) < 4:
        return []
    # each distinct point by its first copy: at[k] is where the k-th one stands in the line as given
    at = np.nonzero(np.concatenate([[True], np.hypot(*np.diff(p, axis=0).T) > 1e-6]))[0]
    q = p[at]
    if len(q) < 4:
        return []
    seg = np.diff(q, axis=0)
    length = np.hypot(*seg.T)
    along = np.concatenate([[0.0], np.cumsum(length)])
    angle = lambda a, b: math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))  # to the left positive
    turn = np.zeros(len(q))
    turn[1:-1] = [angle(seg[k - 1], seg[k]) for k in range(1, len(q) - 1)]
    turning = [int(k) for k in np.nonzero(np.abs(turn) >= SPUR_ASIDE_DEG)[0]]

    def way(k, step):
        """The line's direction SPUR_MAX_M before (step -1) or past (1) its k-th point: the leg that
        lies that far along, or the line's first or last leg where it is shorter."""
        i = k if step > 0 else k - 1
        run = length[i]
        while run < SPUR_MAX_M and 0 <= i + step < len(length):
            i += step
            run += length[i]
        return seg[i]

    copies = lambda k: range(at[k], at[k + 1] if k + 1 < len(at) else len(p))
    out = []
    for n, tip in enumerate(turning):
        if not SPUR_TURN_DEG <= abs(turn[tip]) <= SPUR_BACK_DEG:
            continue
        gone, found = {tip}, None
        # the stretch may lie before the tip or after it: its other end, and the turning point past the tip
        for end, past in ((turning[n - 1] if n else None, turning[n + 1] if n + 1 < len(turning) else None),
                          (turning[n + 1] if n + 1 < len(turning) else None, turning[n - 1] if n else None)):
            if end is None or abs(along[tip] - along[end]) >= SPUR_MAX_M or turn[end] * turn[tip] >= 0:
                continue
            if past is not None and abs(along[tip] - along[past]) < SPUR_MAX_M and turn[past] * turn[tip] > 0:
                continue
            lo, hi = min(tip, end), max(tip, end)
            corner = angle(way(lo, -1), way(hi, 1))
            if abs(corner) < SPUR_CORNER_DEG or corner * turn[tip] <= 0:
                continue
            gone.update(range(lo + 1, hi))
            if found is None or abs(along[tip] - along[end]) < found["aside_m"]:
                found = {"aside_m": float(abs(along[tip] - along[end])), "turn_deg": float(abs(turn[tip])),
                         "aside_deg": float(abs(turn[end])), "corner_deg": float(abs(corner))}
        if found:
            out.append({"tip": int(at[tip]), "points": [int(i) for k in sorted(gone) for i in copies(k)], **found})
    return out


def remove_spurs(x, y, near=None):
    """A line (local meters) without its spurs (see spurs): (x, y, what was left out).

    Every spur of the line is left out at once, and the line that comes out is looked at again,
    until it has none: the result has no spur by the same rule, and a line and the same line run the
    other way lose the same points. near (a shapely geometry in local meters: the map's area): only
    spurs whose tip lies within SPUR_MAX_M of it are left out. The timetable's lines run for tens of
    kilometers past this map, and what they do there is neither this map's to mend nor to speak of.

    What was left out: the dicts of spurs, "tip" and "points" as indices into the line as GIVEN, and
    "at": the (x, y) of each of "points"."""
    from shapely.geometry import Point

    x, y = np.asarray(x, float), np.asarray(y, float)
    index = np.arange(len(x))  # of each point that is still there: where it stood in the line as given
    out = []
    while True:
        found = [s for s in spurs(x, y) if near is None or near.distance(Point(x[s["tip"]], y[s["tip"]])) < SPUR_MAX_M]
        if not found:
            return x, y, out
        keep = np.ones(len(x), bool)
        for s in found:
            keep[s["points"]] = False
            out.append({**s, "tip": int(index[s["tip"]]), "points": [int(index[i]) for i in s["points"]],
                        "at": [(float(x[i]), float(y[i])) for i in s["points"]]})
        x, y, index = x[keep], y[keep], index[keep]


def shape_pieces(lon, lat, fit: dict, clip_box, kind: str, tunnels: Tunnels | None, ground=None,
                 tracks: Tracks | None = None, shift_m=None, left_out: list | None = None):
    """One GTFS shape -> pieces inside `clip_box` (lon/lat), each
    {"pts": [x0, y0, x1, y1, ...] map px (integers), "tunnels": [[d0, d1], ...]
    px along the piece}. A route that leaves the map and comes back makes
    two pieces. `ground` (ground_local): the pieces are cut to it as well,
    so they end where drawn ground ends, not at the map's lon/lat box, most
    of whose corners no frame covers. `tracks`: a rail or trolley shape's
    pieces are moved onto the mapped track beside them (Tracks.follow); such
    a piece keeps to the track's line within TRACK_SIMPLIFY_PX and its points
    a tenth of a pixel. `shift_m` (datum_shift): the shape is true WGS84 and
    is moved by that many meters (east, north) into the map's frame first;
    `clip_box` and `ground` are the map's own and are not moved.

    A BUS shape loses its spurs on and beside the map before it is cut
    (remove_spurs; a rail or trolley shape never does). `left_out`: a list
    that is told what was left out, one entry a point of the timetable's
    line: {"point": which of the line's points, counted from 1, "of": how
    many it has, "lon", "lat": as the timetable gives it, "px": where the
    map has it, "aside_m", "turn_deg": the spur it stood on}."""
    lon0, lat0 = np.asarray(lon, float), np.asarray(lat, float)
    if shift_m:
        lon, lat = datum.wgs84_to_working(lon, lat, shift_m=shift_m)
    x0, y0 = local_m(lon, lat)
    x, y = remove_spikes(x0, y0)
    bx0, by0 = local_m(clip_box[0], clip_box[1])
    bx1, by1 = local_m(clip_box[2], clip_box[3])
    area = box(float(bx0), float(by0), float(bx1), float(by1))
    if ground is not None:
        area = area.intersection(ground)
    if kind == "bus":
        x, y, spurred = remove_spurs(x, y, area)
        for spur in spurred if left_out is not None else ():
            for mx, my in spur["at"]:
                i = int(np.nonzero((x0 == mx) & (y0 == my))[0][0])  # the point in the timetable's own line
                where = lonlat_to_px(fit, *lonlat_from_local(mx, my))
                left_out.append({"point": i + 1, "of": len(lon0), "lon": float(lon0[i]), "lat": float(lat0[i]),
                                 "px": [int(round(float(v))) for v in where],
                                 "aside_m": round(spur["aside_m"], 1), "turn_deg": round(spur["turn_deg"])})
    line = LineString(np.column_stack([x, y]))
    clipped = line.intersection(area)
    parts = [clipped] if isinstance(clipped, LineString) else list(getattr(clipped, "geoms", []))
    out = []
    for part in parts:
        if not isinstance(part, LineString) or part.length < 1:
            continue
        laid = part
        if tracks is not None and kind in ("rail", "trolley"):
            part = tracks.follow(part, area, kind)
        tolerance, digits = (SIMPLIFY_PX, 0) if part is laid else (TRACK_SIMPLIFY_PX, 1)
        dense = np.asarray(part.segmentize(DENSIFY_M).coords)
        flags = tunnels.flags(dense[:, 0], dense[:, 1], kind) if tunnels else np.zeros(len(dense), bool)
        flags = fill_tunnel_gaps(flags, dense)
        plon, plat = lonlat_from_local(dense[:, 0], dense[:, 1])
        px = np.column_stack(lonlat_to_px(fit, plon, plat))
        pieces_px, tunnel_flags = [], []
        for a, b, flag in runs_of(flags):
            seg = LineString(px[a:b + 1]) if b > a else None
            if seg is None:
                continue
            coords = np.asarray(seg.simplify(tolerance, preserve_topology=False).coords)
            if pieces_px:
                coords = coords[1:]  # shared with the end of the previous run
            pieces_px.append(coords)
            tunnel_flags.append((len(coords), flag))
        if not pieces_px:
            continue
        pts = np.vstack(pieces_px)
        d = cumulative(pts)
        tunnel_runs, i = [], 0
        for count, flag in tunnel_flags:
            start = max(i - 1, 0)
            end = i + count - 1
            if flag:
                tunnel_runs.append([round(float(d[start]), 1), round(float(d[end]), 1)])
            i += count
        # whole pixels, or tenths on mapped track (a whole number is written as one either way)
        whole = [round(float(v), digits) for v in pts.ravel()]
        out.append({"pts": [int(v) if v == int(v) else v for v in whole], "tunnels": tunnel_runs})
    return out
