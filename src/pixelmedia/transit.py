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
- which stretches of a rail or trolley shape are in a tunnel, where a map
  has any (OSM tunnel ways, matched by railway type and direction). Media
  has none: no railway way inside the map carries a tunnel tag, so the build
  passes tunnels=None and every shape's "tunnels" list is empty.

The original project also placed Market-Frankford El trains from the
timetable (SEPTA publishes no live El positions). That line ends about
12 km to the east of this map, so the timetable half is gone, and with it
the only reader of stop_times.txt (134 MB unpacked).

Distances along shapes are in map image pixels (the same units the viewer
draws in). Vehicles sit at ground level (h = 0): elevated track (rail
viaducts) isn't modeled in the scene; it comes from the aerial photo draped
flat, so the drawn track is where the ground-level projection puts it.
"""

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, box
from shapely.strtree import STRtree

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
# A rail shape that stays this close to one mapped main track, all the way, is
# that track drawn loosely (the Media/Wawa shape strays up to 28 m from it; the
# next railway over would be hundreds of meters away)
TRACK_NEAR_M = 40.0
TUNNEL_NEAR_M = 10.0      # a shape point this close to a tunnel way, running the same way, is in it
TUNNEL_ANGLE_DEG = 30.0

# Which OSM railway types can carry each kind of vehicle underground;
# trolleys may be mapped as tram, light_rail or subway.
TUNNEL_TYPES = {"trolley": {"tram", "light_rail", "subway"}, "rail": {"rail"}}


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
class Tracks:
    """OpenStreetMap's main-line railway track, in local meters: the ways
    tagged railway=rail and usage=main, joined end to end where they meet,
    so each line is one track across the map (sidings, yards and crossovers
    are left out: a train is not laid out on them)."""

    def __init__(self, osm: dict):
        from shapely.ops import linemerge

        ways = []
        for el in osm.get("elements", []):
            tags, geom = el.get("tags") or {}, el.get("geometry")
            if el.get("type") != "way" or tags.get("railway") != "rail" or tags.get("usage") != "main":
                continue
            if geom and len(geom) >= 2:
                ways.append(LineString(np.column_stack(local_m([g["lon"] for g in geom], [g["lat"] for g in geom]))))
        merged = linemerge(ways) if ways else None
        self.lines = [] if merged is None else list(getattr(merged, "geoms", [merged]))

    def follow(self, part: LineString, area):
        """`part` (a stretch of a rail shape inside `area`, local meters)
        moved onto the track that runs beside it: that track's own stretch
        inside `area`, in the shape's direction. It ends where the track
        leaves the area, which is beside where the shape did, a little
        before or after. The track must stay within TRACK_NEAR_M of the
        shape all the way (the nearest on average wins); where none does,
        `part` comes back as it is."""
        from shapely.geometry import Point

        samples = [part.interpolate(d) for d in np.append(np.arange(0.0, part.length, 10.0), part.length)]
        best, best_mean = None, math.inf
        for line in self.lines:
            dist = [line.distance(q) for q in samples]
            if max(dist) <= TRACK_NEAR_M and np.mean(dist) < best_mean:
                best, best_mean = line, float(np.mean(dist))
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
        return piece if (a1 - a0) * (s1 - s0) > 0 else piece.reverse()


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


def shape_pieces(lon, lat, fit: dict, clip_box, kind: str, tunnels: Tunnels | None, ground=None,
                 tracks: Tracks | None = None):
    """One GTFS shape -> pieces inside `clip_box` (lon/lat), each
    {"pts": [x0, y0, x1, y1, ...] map px (integers), "tunnels": [[d0, d1], ...]
    px along the piece}. A route that leaves the map and comes back makes
    two pieces. `ground` (ground_local): the pieces are cut to it as well,
    so they end where drawn ground ends, not at the map's lon/lat box, most
    of whose corners no frame covers. `tracks`: a rail shape's pieces are
    moved onto the mapped track beside them (Tracks.follow)."""
    x, y = remove_spikes(*local_m(lon, lat))
    line = LineString(np.column_stack([x, y]))
    bx0, by0 = local_m(clip_box[0], clip_box[1])
    bx1, by1 = local_m(clip_box[2], clip_box[3])
    area = box(float(bx0), float(by0), float(bx1), float(by1))
    if ground is not None:
        area = area.intersection(ground)
    clipped = line.intersection(area)
    parts = [clipped] if isinstance(clipped, LineString) else list(getattr(clipped, "geoms", []))
    out = []
    for part in parts:
        if not isinstance(part, LineString) or part.length < 1:
            continue
        if tracks is not None and kind == "rail":
            part = tracks.follow(part, area)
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
            coords = np.asarray(seg.simplify(SIMPLIFY_PX, preserve_topology=False).coords)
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
        out.append({"pts": [int(round(v)) for v in pts.ravel()], "tunnels": tunnel_runs})
    return out
