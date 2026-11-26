"""Paint on the ground photo: railway and trolley tracks.

The scene has no track. The ground is the aerial photo, and in it a track
bed is a grey-brown band with two rails a hand wide: at the map's scale
(0.293 m a pixel, seen at 45 degrees) the rails are gone and the band is
blurred, 20 to 35 px wide. Whatever redraws the render reads that band as a
road: the newest drawing of Media (Nov. 26, 2026) drew the regional rail
line, its yard and the trolley's own bed as grey lanes in six frames, some
with a dashed centre line, the plain model and the styled one alike. A
teacher shown the same ground twice as large drew two thin rails with
sleepers on a grey bed. So the tracks are painted into the photo, as the
last photo step of scripts/05_build_scene.py ("rail_paint"), at sizes that
are still a track in the render:

area_lines    the tracks (data/raw/<area>_rail.geojson) and the streets
              (<area>_streets.geojson) in local meters, each with what
              OpenStreetMap's tags say of it: on a bridge, in a tunnel.
layout        what is painted where, as shapes in local meters: the bed,
              the sleepers, the rails.
paint_tracks  those shapes on the photo: a light bed with a soft edge,
              brown sleepers across it, two dark rails on top.
paint_area    the three in one call, for the build's step.
checked       the options a config gives, checked before the build's work.
own_ground    the ground along the tracks where they have a bed, by the
              rule layout paints by, for whoever else must know where a
              track runs on its own ground (pixelmedia.trees keeps a
              trolley's track in sight there, and not in a street).

What a track is, by the data:
- on its own ground: a bed, sleepers and two rails;
- in a roadway (within a road's half width of its centre line: the trolley
  in State Street, 2.4 m beside the centre line all the way, and any level
  crossing): the two rails and nothing else, so the street stays a street;
- under a bridge that carries a road or a path (a way of the streets file
  tagged bridge): nothing, the deck is in the photo and covers the track;
- on a bridge of its own (a track way tagged bridge), and for
  BRIDGE_APPROACH_M of track before and after it: the whole track, over
  the road it crosses;
- in a tunnel (a track way tagged tunnel): not painted at all.
The tags are not in the two GeoJSON files, which keep a way's kind, name
and id only: they are read from the Overpass replies the fetch scripts
store beside them (<area>_rail_overpass.json, <area>_streets_overpass.json)
and joined by the way's id. Without a reply no way is on a bridge: a track
then crosses every road as a level crossing does (the report says which
replies were read, and how many ways each knew).

The sizes are not a track's own. A rail is 7 cm wide, a sleeper 25 cm, and
neither would be a tenth of a pixel. What is painted has to pass two
filters: the ground's median filter ("ground_filter", 5 px of the photo's
0.229 m), which takes out anything under three photo pixels (0.69 m) wide
(checked refuses sizes it would take out), and the render, which draws a
photo pixel as 0.78 of a map pixel across the screen and 0.55 up it. So
rails and sleepers are RAIL_M and SLEEPER_M wide (0.7 m: three photo
pixels, 1.7 to 2.4 map pixels), a railway's rails GAUGE_M apart from
centre to centre (2.1 m, not 1.5: the clear 1.4 m between them is 3.4 to
4.8 map pixels) and the sleepers SLEEPER_PITCH_M apart (2.1 m, not 0.6:
5.1 to 7.2 map pixels). The sleepers end at the rails' outer edges: the
ladder is 2.8 m wide, and the two tracks of a line stay two ladders
(Media's main line has them 3.65 m apart and more: 0.85 m of bed between
the ladders). A tram's tracks lie closer together (Media's trolley: 3.2 to
3.3 m), so its rails are TRAM_GAUGE_M apart (1.7 m: ladders of 2.4 m with
0.8 m between them; at 1.9 m the gap was under three photo pixels, the
median filter closed it in places and the two tracks were one band with
three rails). Edges are hard, pixel by pixel: a soft-edged line three
pixels wide comes out of a median filter at half its darkness wherever it
lies across the pixel lattice.

The colours are the ones a teacher drew tracks in when it saw the ground
larger (the training set's targets: ties of 96/77/63 to 111/96/77 on a
bed of 157/154/148 to 160/159/156, thin dark rails): a light bed, brown
sleepers, dark rails. The first paint had the sleepers nearly as dark as
the rails (72/60/52 against 40/37/36, 16 to 24 levels apart in the
render) on a bed of the photo's own ballast grey (124/119/112): each
track was a dark stripe with a row of light dots, which is how a lane
with a dashed centre line looks, and across the screen its two rails were
not seen as rails. With brown sleepers the rails stand 43 to 46 levels
below them in Media's render (luma 58 to 60 against 101 to 104) and the
bed 52 above (155). The bed is lighter than the photo's ballast
(108/105/100 in the median, with its shadows) and than the asphalt of the
roads (about 139), on purpose.

The bed is wider than a track's own too, for another reason. The mapped
line is OpenStreetMap's and lies beside the photo's track by up to 2.5 m
(Media's main line east of the yard, where the LiDAR's ground has the
bank's top where the photo has the bed, 1.5 to 2 m beside the line; and at
the station, where the line lies on the platform's edge). The track is
painted on the mapped line, as the trees are kept off it, and the bed
reaches BED_HALF_M to each side, so that it covers the photo's own bed and
no second band is left beside the painted one (at Media's station it also
covers the platforms' edges with their yellow lines: no file here says
where a platform is). Lines moved onto the photo's track would do better;
nothing here measures where that is. The mapped line's corners are
rounded (_rounded: a curve is mapped as straight pieces that turn by up
to 10 degrees where they meet), which moves it by 0.7 m at most.

Nothing is painted on a building's plan (the photo there is the roof's
picture, and the roof wears it), nor where the photo holds no picture.
"""

from __future__ import annotations

import json

import numpy as np

# ---------------------------------------------------------------- sizes and colours
#
# Meters on the ground. See the module's text for why they are not a
# track's own; each is a keyword of layout() or paint_tracks() and of
# paint_area(), whose keywords a config may give under "rail_paint"
# (scripts/05_build_scene.py RAIL_PAINT_OPTIONS).

# The two rails, centre to centre (standard gauge is 1.435 m between the
# rails' inner faces, 1.5 m from centre to centre; the trolley's is 1.581 m).
# A railway's and a tram's: the tracks of a tram line lie closer together
# (Media's trolley 3.2 to 3.3 m, its railway 3.65 m and more), and two
# ladders need RAIL_M of bed between them to stay two
GAUGE_M = 2.1
TRAM_GAUGE_M = 1.7
# The width of a rail and of a sleeper
RAIL_M = 0.7
SLEEPER_M = 0.7
# From one sleeper to the next. Along a track the pitch is stretched or
# squeezed a little so that a whole number of sleepers fills it
SLEEPER_PITCH_M = 2.1
# The bed, to each side of a track's centre line, and the soft edge inside
# its outline. A real bed is 2 to 2.5 m to a side at its foot; 4.5 m covers
# the photo's bed where the mapped line lies up to 2 m beside the photo's
# track (with 3 m a strip of the photo's bed 7 to 10 map pixels wide stayed
# beside the painted one in frame_07_05, and the photo's own dark track
# beside the painted tracks at the station in frame_06_05). The two tracks
# of Media's main line, 3.7 m apart, get a bed of 12.7 m; the photo's is 9
# to 10 m
BED_HALF_M = 4.5
BED_EDGE_M = 0.7
# Ballast in the sun, a warm grey: within 1.5 m of Media's mapped tracks
# the photo's median is 108 / 105 / 100 and its upper quartile 123 in
# luma, the first with the shadows that lie across the bed, the second
# without them. Sleepers are weathered wood, rails darker still
BED_RGB = (158, 156, 153)
SLEEPER_RGB = (112, 98, 79)
RAIL_RGB = (40, 37, 36)
# Road classes of the streets file whose roadway a track can lie in
# (pixelmedia.trees.ROAD_CLASSES: no service ways, paths or footways), and
# a roadway's half width by class (the carriageway; ROAD_HALF_M for a class
# not listed, pixelmedia.roofs.ROAD_HALF_WIDTH_M)
ROAD_CLASSES = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
                "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
                "busway", "bus_guideway", "road")
ROAD_HALF_M = 5.0
ROAD_HALF_BY_CLASS_M = {"motorway": 8.0, "trunk": 8.0, "primary": 7.0, "secondary": 6.0, "tertiary": 5.5}
# A bridge deck is wider than its roadway (sidewalks, parapets); a bridge
# that carries a path, a footway or a driveway is this wide to each side
DECK_EXTRA_M = 2.0
PATH_DECK_HALF_M = 2.0
# A track's own bridge carries the track also this far along the track
# before and after the way that is tagged as the bridge
BRIDGE_APPROACH_M = 10.0
# Lines that meet at a switch are one line when they turn by no more than
# this where they meet (a turnout leaves its track at 3 to 7 degrees)
JOIN_MAX_DEG = 30.0
# A line's corners are rounded over this far to each side, if they turn by
# ROUND_MIN_DEG to ROUND_MAX_DEG; the arc is drawn in pieces that turn by
# ROUND_STEP_DEG
ROUND_REACH_M = 15.0
ROUND_MIN_DEG = 0.5
ROUND_MAX_DEG = 45.0
ROUND_STEP_DEG = 0.5
# A rail of a track laid later is left out where it comes this close to a
# ladder already laid (and on until it is a rail's width off it); a stretch
# of rail shorter than RAIL_MIN_RUN_M is not drawn
LADDER_CLEAR_M = 0.5
RAIL_MIN_RUN_M = 6.0
# No paint this close to a building's plan
PLAN_MARGIN_M = 0.5

# The keywords a config may give under "rail_paint" and what each is
# without one (paint_area's keywords; scripts/05_build_scene.py
# RAIL_PAINT_OPTIONS names the same)
OPTIONS = {"gauge_m": GAUGE_M, "tram_gauge_m": TRAM_GAUGE_M, "rail_m": RAIL_M, "sleeper_m": SLEEPER_M,
           "pitch_m": SLEEPER_PITCH_M, "bed_half_m": BED_HALF_M, "edge_m": BED_EDGE_M, "bed": BED_RGB,
           "sleeper": SLEEPER_RGB, "rail": RAIL_RGB}


# ---------------------------------------------------------------- the lines


def _on(tags: dict, key: str) -> bool:
    """Does a way's tag say yes (anything but "no")?"""
    return str(tags.get(key, "no")).lower() not in ("no", "false", "0", "")


def _json(path) -> dict:
    """A JSON file's object. ValueError naming the file when it holds
    none: the build stops on a message that says which file to look at."""
    try:
        data = json.loads(path.read_text())
    except ValueError as error:
        raise ValueError(f"{path} is no JSON file ({error})") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} holds no JSON object")
    return data


def way_tags(path) -> dict | None:
    """{way id: tags} of an Overpass reply (the JSON the fetch scripts
    store: {"elements": [{"type": "way", "id", "tags"}, ...]}), or None
    when the file is not there."""
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    return {e["id"]: e.get("tags") or {} for e in _json(path).get("elements") or ()
            if isinstance(e, dict) and e.get("type") == "way" and "id" in e}


def _lines(path, frame, shift_m):
    """[(properties, LineString in local meters)] of a GeoJSON file of
    lines: every part of a MultiLineString is a line of its own; anything
    that is no line, or has fewer than two points, is left out. ValueError
    naming the file when it cannot be read as GeoJSON."""
    import shapely
    from shapely.geometry import shape

    from . import datum

    out, data = [], _json(path)
    try:
        for feature in data.get("features") or ():
            if not feature.get("geometry"):
                continue
            geom = shape(feature["geometry"])
            if shift_m:
                geom = datum.shift_geometry(geom, shift_m)
            for part in getattr(geom, "geoms", [geom]):
                if part.geom_type != "LineString" or part.is_empty or len(part.coords) < 2:
                    continue
                local = shapely.transform(part, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))
                if local.length > 0:
                    out.append((feature.get("properties") or {}, local))
    except (AttributeError, KeyError, TypeError, IndexError, ValueError, shapely.errors.ShapelyError) as error:
        raise ValueError(f"{path} is no GeoJSON file of lines ({type(error).__name__}: {error})") from error
    return out


def area_lines(cfg: dict, raw=None) -> dict:
    """The tracks and streets of an area, from its files in data/raw (or
    `raw`), in local meters:

    "tracks"  [{"line", "railway", "bridge", "track", "id"}]: every line
              of <area>_rail.geojson (scripts/04e_fetch_rail.py: rail,
              light_rail, tram; each part of a MultiLineString is a line
              of its own), but for those in a tunnel. "track" says which
              track of its line a way is, for telling the main track from
              the crossover at a switch: (the file's "name", the reply's
              "service", "usage" and "railway:track_ref" tags), or None
              when all four are missing
    "roads"   [{"line", "highway", "bridge", "id"}]: every line of
              <area>_streets.geojson, a path as well as a road, but for
              those in a tunnel: a road under the ground is no roadway a
              track lies in ([] when the area has no such file: no track
              is in a roadway then)
    "tags"    {"rail": bool, "streets": bool}: whether the Overpass reply
              beside each file was there to say which ways are bridges and
              tunnels (<area>_rail_overpass.json, <area>_streets_overpass
              .json, joined by "osm_id"). A way without a reply is on no
              bridge and in no tunnel
    "tagged"  {"rail": int, "streets": int}: how many of each file's lines
              the reply had a way for. A reply that is there and matches
              none (ids of another area, or of another kind) says nothing,
              and this is where that shows

    The ids are joined as text, so a file that writes them as strings and a
    reply that writes them as numbers still meet. The lines are
    OpenStreetMap's, in true WGS84: they are moved by the config's
    "wgs84_to_nad83_m" into the working frame (pixelmedia.datum), as the
    trees and the roofs move them. FileNotFoundError when the area has no
    rail file: a paint that is switched on and has nothing to read must
    not pass for one that found no track. ValueError naming the file when
    one of the four cannot be read."""
    from . import sources
    from .projection import local_frame

    raw = sources.RAW if raw is None else raw
    name = cfg["name"]
    rail = raw / f"{name}_rail.geojson"
    if not rail.exists():
        raise FileNotFoundError(f'"rail_paint" is set, but the area has no track file to paint from: {rail} '
                                "(scripts/04e_fetch_rail.py fetches it; or take the option out)")
    frame, shift = local_frame(cfg), cfg.get("wgs84_to_nad83_m")
    replies = {"rail": way_tags(raw / f"{name}_rail_overpass.json"),
               "streets": way_tags(raw / f"{name}_streets_overpass.json")}
    by_id = {kind: {str(way): tags for way, tags in (reply or {}).items()} for kind, reply in replies.items()}
    tagged = {"rail": 0, "streets": 0}

    def tags_of(kind, props):
        tags = by_id[kind].get(str(props.get("osm_id")))
        tagged[kind] += tags is not None
        return tags or {}

    tracks = []
    for props, line in _lines(rail, frame, shift):
        tags = tags_of("rail", props)
        if _on(tags, "tunnel"):
            continue
        label = (props.get("name"), tags.get("service"), tags.get("usage"), tags.get("railway:track_ref"))
        tracks.append({"line": line, "railway": props.get("railway"), "bridge": _on(tags, "bridge"),
                       "track": label if any(label) else None, "id": props.get("osm_id")})
    roads = []
    streets = raw / f"{name}_streets.geojson"
    if streets.exists():
        for props, line in _lines(streets, frame, shift):
            tags = tags_of("streets", props)
            if _on(tags, "tunnel"):
                continue  # a road under the ground is no roadway a track lies in
            roads.append({"line": line, "highway": props.get("highway"), "bridge": _on(tags, "bridge"),
                          "id": props.get("osm_id")})
    return {"tracks": tracks, "roads": roads, "tags": {kind: reply is not None for kind, reply in replies.items()},
            "tagged": tagged}


# ---------------------------------------------------------------- what is painted where


def _union(geoms):
    """The union of shapely geometries; an empty polygon for none."""
    import shapely
    from shapely.geometry import Polygon

    geoms = [g for g in geoms if g is not None and not g.is_empty]
    return shapely.union_all(geoms) if geoms else Polygon()


def _polygons(geom):
    """What a shapely geometry holds of polygons, as one (multi)polygon:
    the lines and points a difference or an intersection can leave are
    dropped."""
    return _union(_parts(geom))


def _turn_deg(a, b) -> float:
    """By how many degrees a path turns that runs along direction a and
    then along direction b (0: straight on; 180: back the way it came)."""
    return float(np.degrees(abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))))


def _routes(lines, same=None) -> list:
    """Lines that meet end to end, joined into the routes a train takes.

    Where two lines meet they are one (whatever the angle: OpenStreetMap
    cuts a track into ways wherever a tag changes). Where three or more
    meet, at a switch, two of them are one line and the third leaves it,
    so a main track is one line through all its switches and a branch
    begins at its side: first two lines of the same track (`same`: a label
    for each line, None for a line of which nothing is known), then the
    two that run most nearly straight through one another; lines that
    would turn by more than JOIN_MAX_DEG there stay apart. The label
    matters: a main track on a curve turns by more at a switch (6 degrees
    at one of Media's) than the crossover that leaves it there (3). Returns
    LineStrings; a line that meets no other comes back as it is."""
    from itertools import combinations

    from shapely.geometry import LineString

    coords = [np.asarray(line.coords, float)[:, :2] for line in lines]
    ends = {}  # a node -> the line ends there, as (line, at its start?)
    for i, c in enumerate(coords):
        if (c[0] == c[-1]).all():
            continue  # a closed loop meets itself: it is joined to nothing
        for at_start in (True, False):
            p = c[0] if at_start else c[-1]
            ends.setdefault((round(float(p[0]), 3), round(float(p[1]), 3)), []).append((i, at_start))
    link = {}
    for there in ends.values():
        if len(there) == 2 and there[0][0] != there[1][0]:
            link[there[0]], link[there[1]] = there[1], there[0]
        elif len(there) > 2:
            away = {}
            for i, at_start in there:  # the direction in which each line leaves the node
                v = coords[i][1] - coords[i][0] if at_start else coords[i][-2] - coords[i][-1]
                away[(i, at_start)] = v / max(float(np.hypot(*v)), 1e-12)
            pairs = sorted((not (same is not None and same[p[0]] is not None and same[p[0]] == same[q[0]]),
                            _turn_deg(-away[p], away[q]), p, q) for p, q in combinations(there, 2) if p[0] != q[0])
            for _, turn, p, q in pairs:
                if turn <= JOIN_MAX_DEG and p not in link and q not in link:
                    link[p], link[q] = q, p
    out, seen = [], set()

    def walk(i, at_start):
        """The coordinates of the route that enters line i at one of its ends, to the route's end."""
        points = []
        while i not in seen:
            seen.add(i)
            c = coords[i] if at_start else coords[i][::-1]
            points.extend(c if not points else c[1:])
            after = link.get((i, not at_start))
            if after is None:
                break
            i, at_start = after
        return points

    # a route begins at a line end that is joined to nothing; what is left after those are rings of lines
    for begins_at_an_end in (True, False):
        for i in range(len(coords)):
            for at_start in (True, False):
                if i not in seen and (not begins_at_an_end or (i, at_start) not in link):
                    out.append(LineString(walk(i, at_start)))
    return out


def _rounded(line, reach_m: float | None = None):
    """A line with its corners rounded. OpenStreetMap draws a curve as
    straight pieces (Media's railway: 20 to 260 m long) that turn by up to
    10 degrees where they meet, and a track painted along them bends at
    every such point. Each corner of ROUND_MIN_DEG to ROUND_MAX_DEG becomes
    an arc that leaves the one piece and joins the other in their own
    directions (a parabola), from reach_m (ROUND_REACH_M) before the corner
    to reach_m after it, or half a piece where a piece is shorter. The ends
    stay where they are, a sharper corner stays a corner, and no point
    moves further than reach_m * sin(turn / 2) / 2 (0.7 m for 15 m and 10
    degrees: well inside the bed). A line without such a corner comes back
    as it is."""
    import shapely
    from shapely.geometry import LineString

    reach_m = ROUND_REACH_M if reach_m is None else float(reach_m)
    p = shapely.get_coordinates(line)
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-9]]
    if len(p) < 3 or reach_m <= 0:
        return line
    d = np.diff(p, axis=0)
    length = np.hypot(d[:, 0], d[:, 1])
    u = d / length[:, None]
    out, any_round = [p[0]], False
    for i in range(1, len(p) - 1):
        turn = _turn_deg(u[i - 1], u[i])
        if not ROUND_MIN_DEG <= turn <= ROUND_MAX_DEG:
            out.append(p[i])
            continue
        any_round = True
        a = p[i] - u[i - 1] * min(reach_m, length[i - 1] / 2.0)
        b = p[i] + u[i] * min(reach_m, length[i] / 2.0)
        t = np.linspace(0.0, 1.0, max(int(np.ceil(turn / ROUND_STEP_DEG)), 2) + 1)[:, None]
        out.extend((1 - t) ** 2 * a + 2 * (1 - t) * t * p[i] + t ** 2 * b)
    if not any_round:
        return line
    out = np.asarray([*out, p[-1]])
    return LineString(out[np.r_[True, np.hypot(*np.diff(out, axis=0).T) > 1e-9]])


def _sleepers(line, pitch_m: float, length_m: float, width_m: float):
    """(rectangles, where): the sleepers along one line, as an array of
    shapely rectangles in the line's own units, and how far along the line
    each lies. A whole number of sleepers fills the line, the first and the
    last half a pitch from its ends; each lies square to the line's
    direction over the meter around it."""
    import shapely

    total = float(line.length)
    count = max(int(round(total / pitch_m)), 1)
    at = (np.arange(count) + 0.5) * (total / count)
    centre = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
    back = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(at - 0.5, 0.0)))
    ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(at + 0.5, total)))
    along = ahead - back
    along /= np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-9)[:, None]
    across = np.column_stack([-along[:, 1], along[:, 0]])
    a, b = along * (width_m / 2.0), across * (length_m / 2.0)
    return shapely.polygons(np.stack([centre - a - b, centre + a - b, centre + a + b, centre - a + b], axis=1)), at


def _abreast(line, shape, join_m: float) -> list:
    """[(from, to)]: the stretches of `line`, in meters along it, abreast
    of the polygons of `shape`. Stretches less than join_m apart are one,
    and one that begins or ends less than join_m from an end of the line
    reaches that end: what would be left between them is too short to be
    seen as a rail."""
    import shapely

    runs = []
    for part in _parts(shape):
        at = shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(part)))
        runs.append([float(at.min()), float(at.max())])
    out = []
    for run in sorted(runs):
        if out and run[0] - out[-1][1] < join_m:
            out[-1][1] = max(out[-1][1], run[1])
        else:
            out.append(run)
    if out and out[0][0] < join_m:
        out[0][0] = 0.0
    if out and float(line.length) - out[-1][1] < join_m:
        out[-1][1] = float(line.length)
    return [(a, b) for a, b in out if b > a]


def _not_its_own(tracks, roads, bed_half_m: float):
    """(whole, no_rails, no_bed): the tracks' lines as one geometry, and
    the ground where a track is not on ground of its own, as layout()'s
    text says it: no_rails under a deck (a street-file way tagged bridge),
    no_bed there and in a roadway (a road of ROAD_CLASSES at grade), and
    neither where the track is on top (within bed_half_m of a track way
    tagged bridge and of the BRIDGE_APPROACH_M of track on either side of
    it). The one place that says what a roadway is for a track: layout()
    paints by it, own_ground() answers by it. tracks: those with a line."""
    import shapely
    from shapely.geometry import MultiLineString
    from shapely.ops import linemerge

    roadway, decks = [], []
    for road in roads:
        line, kind = road["line"], road.get("highway")
        if line is None or line.is_empty:
            continue
        half = ROAD_HALF_BY_CLASS_M.get(kind, ROAD_HALF_M)
        if road.get("bridge"):
            decks.append(line.buffer(half + DECK_EXTRA_M if kind in ROAD_CLASSES else PATH_DECK_HALF_M, cap_style="flat"))
        elif kind in ROAD_CLASSES:
            roadway.append(line.buffer(half, cap_style="flat"))
    lines = [t["line"] for t in tracks]
    whole = shapely.union_all(lines)
    # where the track is on top: along the ways that are bridges themselves and the track that leads onto them
    on_top = []
    for track in tracks:
        if track.get("bridge"):
            near = whole.intersection(track["line"].buffer(BRIDGE_APPROACH_M))
            near = [g for g in getattr(near, "geoms", [near]) if g.geom_type == "LineString"]
            near = linemerge(MultiLineString(near)) if len(near) > 1 else _union(near)
            on_top.append(near.buffer(bed_half_m, cap_style="flat"))
    on_top = _union(on_top)
    return whole, _union(decks).difference(on_top), _union([*roadway, *decks]).difference(on_top)


def own_ground(tracks, roads=(), *, half_m: float = BED_HALF_M, kinds=None):
    """The ground within half_m of the tracks where they run on ground of
    their own, as one shapely (multi)polygon in local meters (empty when
    there is none): the bed layout() would paint along them were a bed
    half_m wide to each side. Not in a roadway, not under a deck, and so
    not along a track in a street (layout()'s rule, the same code:
    _not_its_own); square where a track enters a roadway and where it ends.

    tracks, roads  as layout() takes them (area_lines' "tracks" and
                   "roads"). All of the tracks say where a track is on top
                   of a road (a bridge of a track's own)
    kinds          the "railway" values of the tracks whose ground is
                   wanted (("tram", "light_rail"): the trolley's); None
                   for every track's

    The strip lies along the tracks as layout() lays them, not along the
    mapped lines: the ways of `kinds` that meet end to end are joined
    into routes (_routes) and the routes' corners rounded (_rounded: up
    to 0.7 m beside the mapped line at a corner of 10 degrees, 2.9 m at
    one of 45), so it is centred on the painted track.

    layout() joins the ways of one gauge, a "tram" at the tram's and
    every other kind at the railway's; here the ways of `kinds` are
    joined, whatever their gauge. Those are the same routes wherever
    `kinds` are tracks of one gauge: ("tram",), and ("tram", "light_rail")
    in an area whose trolley is all "tram", as Media's is. Where a tram
    way meets a light_rail way at a corner they are not: here the two are
    one route, rounded as one, for layout() two routes that end at the
    corner, and the strip leaves the painted track there. Made up, for no
    area on file has a light_rail way: at a corner of 30 degrees 2.1 m2 of
    painted rail lie outside a strip of 2.5 m, at 45 degrees 5.4 m2, at 10
    degrees none (review of round R2b, Nov. 26, 2026)."""
    if not 0 < float(half_m) < float("inf"):
        raise ValueError(f"half_m must be a width in meters above 0, not {half_m!r}")
    tracks = [t for t in tracks if t["line"] is not None and not t["line"].is_empty]
    mine = [t for t in tracks if kinds is None or t.get("railway") in kinds]
    if not mine:
        return _union([])
    _, _, no_bed = _not_its_own(tracks, roads, float(half_m))
    routes = [_rounded(line) for line in _routes([t["line"] for t in mine], [t.get("track") for t in mine])]
    return _polygons(_union([line.difference(no_bed).buffer(float(half_m), cap_style="flat")
                             for line in routes]).difference(no_bed))


def layout(tracks, roads=(), *, gauge_m: float = GAUGE_M, tram_gauge_m: float = TRAM_GAUGE_M, rail_m: float = RAIL_M,
           sleeper_m: float = SLEEPER_M, pitch_m: float = SLEEPER_PITCH_M, bed_half_m: float = BED_HALF_M) -> dict:
    """What is painted where, in local meters, from the lines of
    area_lines (or any lists of that form; "railway", "highway", "bridge",
    "track" and "id" may be missing: a way is then a railway's, at grade,
    of no known track, and a street with no class is a path). Shapely
    (multi)polygons:

    "bed"       within bed_half_m of every track outside roadways and
                decks (square at the track's ends), and never in a
                roadway or under a deck
    "sleepers"  rectangles across every track outside roadways and decks,
                pitch_m apart (stretched to a whole number per line), as
                long as the rails' outer edges are apart, sleeper_m wide
    "rails"     two strips rail_m wide along every track, less the decks:
                gauge_m apart from centre to centre, a tram's
                ("railway": "tram") tram_gauge_m
    and "lengths": meters of mapped track by what it is painted as: "bed"
    (the whole track), "roadway" (rails only), "deck" (nothing: under a
    bridge), and "bridge", the part of "bed" on a bridge of the track's
    own.

    A roadway is a road of ROAD_CLASSES at grade, widened by its class's
    half width; a deck is a street-file way tagged bridge, of any class,
    widened by that and DECK_EXTRA_M (a path's: PATH_DECK_HALF_M). Neither
    counts along a track way that is itself tagged bridge, nor along the
    BRIDGE_APPROACH_M of track on either side of it: there the track is on
    top (the way OpenStreetMap tags as the bridge may be shorter than the
    road under it is taken to be wide: Media's railway over Park Avenue is
    two ways of 9 m over a road taken to be 10 m). Two things this does
    not tell apart, for want of the ways' layers: a track in the roadway
    of a bridge it shares with a road (both ways tagged bridge) gets its
    bed there, and a track that passes under another track's bridge is
    painted across it. (The rule is _not_its_own's code, which
    own_ground() reads as well.)

    The ways of one gauge that meet end to end are joined into routes
    before anything is laid (_routes: a main track is one line through its
    switches, told by the ways' "track" labels and then by how straight
    they run), so the sleepers' rhythm does not jump at a way's end, and
    the routes' corners are rounded (_rounded). Where tracks meet at a
    switch or cross, their ladders would lie on one another and fill the
    gaps between rails and sleepers with rails and sleepers of the other
    track (a black wedge 10 to 15 m long at every switch). So the routes
    are laid one after the other, the longest first, and a rail of a later
    one is left out where it comes within LADDER_CLEAR_M of a ladder
    already laid, and from there on until it is a rail's width off it:
    that is the gap the ground's median filter leaves open, so the rail
    begins beside the other track and not hooked to it. Never a part of a
    rail's width: a rail begins and ends square, and what would be shorter
    than RAIL_MIN_RUN_M is left out. A sleeper lies only where both its
    rails do. So a branch's far rail leaves the side of the track first,
    its near rail and its sleepers follow where the two tracks are apart,
    and a crossover between two tracks too close for a rail between their
    ladders is not drawn. (Tracks that run side by side with LADDER_CLEAR_M
    or more between their ladders are each whole.)"""
    import shapely
    from shapely.ops import substring

    if not (gauge_m > rail_m > 0 and tram_gauge_m > rail_m and sleeper_m > 0 and pitch_m > sleeper_m
            and bed_half_m > 0):
        raise ValueError(f"the track's sizes must be positive, the rails wider apart than a rail is wide and the "
                         f"sleepers further apart than one is wide: gauge {gauge_m}, a tram's {tram_gauge_m}, rail "
                         f"{rail_m}, sleeper {sleeper_m}, pitch {pitch_m}, bed {bed_half_m}")
    tracks = [t for t in tracks if t["line"] is not None and not t["line"].is_empty]
    if not tracks:
        return {"bed": _union([]), "sleepers": _union([]), "rails": _union([]),
                "lengths": {"bed": 0.0, "roadway": 0.0, "deck": 0.0, "bridge": 0.0}}
    whole, no_rails, no_bed = _not_its_own(tracks, roads, bed_half_m)
    by_gauge = {}
    for track in tracks:
        by_gauge.setdefault(float(tram_gauge_m if track.get("railway") == "tram" else gauge_m), []).append(track)
    routes = [(gauge, _rounded(line)) for gauge, of in by_gauge.items()
              for line in _routes([t["line"] for t in of], [t.get("track") for t in of])]
    routes.sort(key=lambda route: (-route[1].length, route[1].bounds, route[0]))
    rails, sleepers, guards = [], [], []
    for gauge, line in routes:
        outer, inner = (gauge + rail_m) / 2.0, (gauge - rail_m) / 2.0
        steel = line.buffer(outer, cap_style="flat").difference(line.buffer(inner, cap_style="flat"))
        wood, at = _sleepers(line, pitch_m, gauge + rail_m, sleeper_m)
        if guards:
            close, apart = (_union([g[i] for g in guards]) for i in (0, 1))
            keep = shapely.disjoint(wood, close)
            for side in (1.0, -1.0):  # the rail to the left of the line, the rail to its right
                rail = steel.intersection(line.buffer(side * (outer + 0.01), cap_style="flat", single_sided=True))
                too_close = _abreast(line, rail.intersection(close), 0.0)
                for start, end in _abreast(line, rail.intersection(apart), RAIL_MIN_RUN_M):
                    if any(a <= end and b >= start for a, b in too_close):
                        rail = rail.difference(substring(line, start, end).buffer(outer + 0.01, cap_style="flat"))
                        keep &= (at < start) | (at > end)
                rails.append(rail)
            wood = wood[keep]
        else:
            rails.append(steel)
        sleepers.extend(wood)
        # too close to this ladder, for a rail laid later; and what counts as apart from it again
        guards.append([line.buffer(outer + clear, cap_style="flat")
                       for clear in (LADDER_CLEAR_M, max(rail_m, LADDER_CLEAR_M))])
    rails = _polygons(_union(rails).difference(no_rails))
    # the bed along the track that lies on its own ground, not beside a track in a roadway: a bed as wide as
    # this one reaches past the roadway's edge, and would lie on the pavement along the whole street. It ends
    # square where the track enters a roadway, and where the track ends
    bed = _polygons(_union([line.difference(no_bed).buffer(bed_half_m, cap_style="flat")
                            for _, line in routes]).difference(no_bed))
    if not no_bed.is_empty and sleepers:  # a sleeper lies where its middle does: none in a roadway, none under a deck
        shapely.prepare(no_bed)
        sleepers = [s for s, out in zip(sleepers, shapely.contains(no_bed, shapely.point_on_surface(sleepers))) if not out]
    hidden = whole.intersection(no_rails).length if not no_rails.is_empty else 0.0
    bare = whole.intersection(no_bed).length if not no_bed.is_empty else 0.0
    lengths = {"bed": whole.length - bare, "roadway": bare - hidden, "deck": hidden,
               "bridge": sum(t["line"].length for t in tracks if t.get("bridge"))}
    return {"bed": bed, "sleepers": _union(sleepers), "rails": rails,
            "lengths": {k: round(float(v), 1) for k, v in lengths.items()}}


# ---------------------------------------------------------------- the paint


def _box_share(mask: np.ndarray, r: int) -> np.ndarray:
    """The share of True cells in the (2r + 1) square around every cell
    (beyond the rim: none), float32."""
    k = 2 * r + 1
    c = np.cumsum(np.pad(np.asarray(mask, np.int32), ((r + 1, r), (0, 0))), axis=0)
    a = c[k:] - c[:-k]
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r))), axis=1)
    return ((c[:, k:] - c[:, :-k]) / float(k * k)).astype(np.float32)


def _parts(geom) -> list:
    """The polygons of a shapely (multi)polygon or collection."""
    if geom is None or geom.is_empty:
        return []
    return [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and not g.is_empty]


class _Layer:
    """Polygons on a grid's pixel lattice, to be burnt into windows of it:
    a pixel is in a polygon when its centre is (no soft edges: see the
    module's text)."""

    def __init__(self, polygons):
        from shapely.strtree import STRtree

        self.polygons = list(polygons)
        self.tree = STRtree(self.polygons) if self.polygons else None

    def burn(self, col: int, row: int, width: int, height: int) -> np.ndarray:
        """bool (height, width): the polygons' pixels in the window whose
        top-left pixel is (col, row)."""
        from rasterio.features import rasterize
        from rasterio.transform import Affine
        from shapely.geometry import box

        out = np.zeros((height, width), bool)
        if self.tree is None:
            return out
        near = [self.polygons[i] for i in self.tree.query(box(col, row, col + width, row + height))]
        if not near:
            return out
        return rasterize(near, out_shape=(height, width), transform=Affine.translation(col, row), fill=0,
                         default_value=1, dtype="uint8").astype(bool)


def _to_px(grid):
    """A function for shapely.transform: local meters -> the grid's
    continuous pixel coordinates, exactly (MosaicGrid.local_to_px)."""
    def move(coords):
        x, y = grid.local_to_px(coords[:, 0], coords[:, 1])
        return np.column_stack([x, y])

    return move


def _colour(value, name: str) -> np.ndarray:
    colour = np.asarray(value, np.float32)
    if colour.shape != (3,) or not ((colour >= 0) & (colour <= 255)).all():
        raise ValueError(f"the {name}'s colour must be three numbers from 0 to 255, not {value!r}")
    return colour


def paint_tracks(rgb: np.ndarray, grid, shapes: dict, *, plans=(), valid: np.ndarray | None = None,
                 edge_m: float = BED_EDGE_M, bed=BED_RGB, sleeper=SLEEPER_RGB, rail=RAIL_RGB,
                 in_place: bool = False, block_px: int = 2048):
    """(photo, report): the photo with the tracks of `shapes` painted in.

    rgb       (grid.height, grid.width, 3) uint8 on `grid`, a
              photogrid.MosaicGrid: the photo after its other steps (the
              colours are final ones)
    shapes    layout()'s result, in the grid's local meters
    plans     the buildings' plans (shapely polygons, local meters): no
              paint on them nor within PLAN_MARGIN_M of them
    valid     where the photo holds a picture; other pixels stay
    edge_m    the bed fades in over this far inside its outline, so the
              ground beside it keeps its own pixels; sleepers and rails
              have hard edges
    bed, sleeper, rail   the three colours (BED_RGB, SLEEPER_RGB, RAIL_RGB)
    in_place  write into `rgb` instead of a copy

    The bed first, the sleepers on it, the rails on top; rails also where
    there is no bed (a roadway), sleepers only on the bed. No pixel outside
    the bed's outline and the rails changes. With nothing to paint `rgb`
    itself comes back. The report: "pixels" (changed), "bed_px",
    "sleeper_px", "rail_px" (painted as each, a sleeper under a rail
    counted as rail), "plans" (the plans the paint was kept off: those
    within PLAN_MARGIN_M of a shape), the colours and edge_m. A pixel's
    value depends on its place, on its own value in the photo and on the
    shapes within the edge of it, not on the photo around it: blocks, and
    any window of the photo, give the whole photo's values."""
    import shapely

    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or rgb.shape[:2] != grid.shape:
        raise ValueError(f"rgb must be (grid.height, grid.width, 3) uint8, got {rgb.dtype} {rgb.shape} for {grid!r}")
    if valid is not None and np.asarray(valid).shape != grid.shape:
        raise ValueError(f"valid is {np.asarray(valid).shape}, the photo is {grid.shape}")
    if not 0 <= float(edge_m) < float("inf"):
        raise ValueError(f"edge_m must be a width in meters, 0 or more, not {edge_m!r}")
    colours = {"bed": _colour(bed, "bed"), "sleeper": _colour(sleeper, "sleeper"), "rail": _colour(rail, "rail")}
    report = {"pixels": 0, "bed_px": 0, "sleeper_px": 0, "rail_px": 0, "plans": 0,
              **{name: [int(v) if float(v) == int(v) else float(v) for v in colour] for name, colour in colours.items()},
              "edge_m": float(edge_m)}
    move = _to_px(grid)
    beds = _Layer(_parts(shapely.transform(shapes["bed"], move)))
    rails = _Layer(_parts(shapely.transform(shapes["rails"], move)))
    sleepers = _Layer(_parts(shapely.transform(shapes["sleepers"], move)))
    if beds.tree is None and rails.tree is None:
        return rgb, report
    # the plans the paint could reach, grown by the margin: a town's other buildings are not looked at again
    reach = _union([shapes["bed"], shapes["rails"]]).buffer(PLAN_MARGIN_M)
    shapely.prepare(reach)
    plans = [p for p in plans if p is not None and not p.is_empty]
    plans = [p for p, near in zip(plans, shapely.intersects(reach, plans)) if near] if plans else []
    report["plans"] = len(plans)
    roofs = _Layer(_parts(shapely.transform(_union([p.buffer(PLAN_MARGIN_M) for p in plans]), move)))
    r = max(int(round(float(edge_m) / grid.pixel_m)), 0)
    painted = []  # (where, pixels) of every block that changes, written at the end
    for core in grid.blocks(int(block_px)):
        rows, cols = core.slices_in(grid)
        here = (cols.start, rows.start, core.width, core.height)
        # the bed in the block and r pixels around it, also beyond the photo's rim: a pixel's weight reads the
        # bed within r pixels of it, wherever a block or the photo ends
        around = beds.burn(cols.start - r, rows.start - r, core.width + 2 * r, core.height + 2 * r)
        inner = (slice(r, r + core.height), slice(r, r + core.width))
        ballast, steel = around[inner], rails.burn(*here)
        if not ballast.any() and not steel.any():
            continue
        # the bed's weight: 0 on its outline, 1 from r pixels inside it
        weight = np.clip(2.0 * _box_share(around, r)[inner] - 1.0, 0.0, 1.0) * ballast if r > 0 else ballast.astype(np.float32)
        wood = sleepers.burn(*here) & ballast
        keep = ~roofs.burn(*here)
        if valid is not None:
            keep &= np.asarray(valid)[rows, cols]
        src = rgb[rows, cols]
        block = src + (weight * keep)[..., None] * (colours["bed"] - src)  # float32
        block[wood & keep] = colours["sleeper"]
        block[steel & keep] = colours["rail"]
        block = np.clip(np.rint(block), 0, 255).astype(np.uint8)
        changed = int((block != src).any(axis=2).sum())
        if changed:
            painted.append(((rows, cols), block))
            report["pixels"] += changed
            steel, wood, ballast = (m & keep for m in (steel, wood, ballast))
            report["rail_px"] += int(steel.sum())
            report["sleeper_px"] += int((wood & ~steel).sum())
            report["bed_px"] += int((ballast & ~wood & ~steel).sum())
    if not painted:
        return rgb, report
    out = rgb if in_place else rgb.copy()
    for where, block in painted:
        out[where] = block
    return out, report


def checked(options=None, *, pixel_m: float | None = None, median_px: int | None = None) -> dict:
    """The sizes and colours a paint will use: OPTIONS' defaults with
    `options` (what a config gives under "rail_paint") over them. ValueError
    naming the option for one that is unknown, is no number (a colour:
    three numbers from 0 to 255), is not positive ("edge_m" may be 0), or
    makes no track (the rails no wider apart than a rail is wide, the
    sleepers no further apart than one is wide).

    With pixel_m (the photo's meters a pixel) and median_px (the ground's
    median filter, "ground_filter") also for a size the filter would take
    out: a median filter of n pixels removes whatever is under (n + 1) / 2
    pixels wide, so a rail, a sleeper, the bed between the rails and the
    bed between two sleepers must each be that wide in the photo (0.69 m
    for 5 px of 0.229 m). The paint would report its pixels all the same,
    and the render would show a bed without a track."""
    options = dict(options or {})
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        raise ValueError(f'unknown "rail_paint" options: {", ".join(unknown)} (known: {", ".join(OPTIONS)})')
    out = {**OPTIONS, **options}
    for name, value in out.items():
        if name in ("bed", "sleeper", "rail"):
            try:
                out[name] = tuple(float(v) for v in _colour(value, name))
            except (TypeError, ValueError):
                raise ValueError(f'"rail_paint": "{name}" must be a colour, three numbers from 0 to 255, '
                                 f"not {value!r}") from None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) \
                or value < 0 or (value == 0 and name != "edge_m"):
            raise ValueError(f'"rail_paint": "{name}" must be a number of meters above 0'
                             f'{" (or 0)" if name == "edge_m" else ""}, not {value!r}')
        out[name] = float(value)
    for gauge in ("gauge_m", "tram_gauge_m"):
        if out[gauge] <= out["rail_m"]:
            raise ValueError(f'"rail_paint": "{gauge}" ({out[gauge]:g} m, the rails from centre to centre) must be '
                             f'more than "rail_m" ({out["rail_m"]:g} m, a rail\'s width)')
    if out["pitch_m"] <= out["sleeper_m"]:
        raise ValueError(f'"rail_paint": "pitch_m" ({out["pitch_m"]:g} m from sleeper to sleeper) must be more than '
                         f'"sleeper_m" ({out["sleeper_m"]:g} m, a sleeper\'s width)')
    if pixel_m and median_px and int(median_px) > 1:
        least = (int(median_px) + 1) / 2.0 * float(pixel_m)
        widths = {"rail_m": out["rail_m"], "sleeper_m": out["sleeper_m"],
                  'the bed between the rails ("gauge_m" less "rail_m")': out["gauge_m"] - out["rail_m"],
                  'the bed between a tram\'s rails ("tram_gauge_m" less "rail_m")': out["tram_gauge_m"] - out["rail_m"],
                  'the bed between two sleepers ("pitch_m" less "sleeper_m")': out["pitch_m"] - out["sleeper_m"]}
        for name, width in widths.items():
            if width < least - 1e-9:
                name = f'"{name}"' if name.endswith("_m") else name
                raise ValueError(f'"rail_paint": {name} is {width:g} m, and the ground\'s median filter of '
                                 f"{int(median_px)} px takes out what is under {(int(median_px) + 1) // 2} photo pixels "
                                 f"({least:.2f} m) wide: the render would show a bed without a track")
    return out


def paint_area(cfg: dict, rgb: np.ndarray, grid, *, plans=(), valid: np.ndarray | None = None, raw=None,
               gauge_m: float = GAUGE_M, tram_gauge_m: float = TRAM_GAUGE_M, rail_m: float = RAIL_M,
               sleeper_m: float = SLEEPER_M, pitch_m: float = SLEEPER_PITCH_M, bed_half_m: float = BED_HALF_M,
               edge_m: float = BED_EDGE_M, bed=BED_RGB, sleeper=SLEEPER_RGB, rail=RAIL_RGB, in_place: bool = False):
    """(photo, report): an area's tracks painted into its photo: area_lines,
    layout and paint_tracks in one call, with the sizes and colours a
    config may give under "rail_paint" (every keyword from gauge_m to
    rail: OPTIONS). The report is paint_tracks's, with "tracks" (how many
    lines of each kind were painted from: a way, or each part of a way
    that is a MultiLineString), "length_m" (layout's lengths: meters of
    track with a bed, in a roadway, under a deck, on a bridge),
    "bridge_tags" (which Overpass replies were there to say where the
    bridges are: {"rail", "streets"}), "tagged_ways" (how many lines of
    each file its reply knew: area_lines' "tagged") and the sizes used."""
    lines = area_lines(cfg, raw)
    sizes = {"gauge_m": float(gauge_m), "tram_gauge_m": float(tram_gauge_m), "rail_m": float(rail_m),
             "sleeper_m": float(sleeper_m), "pitch_m": float(pitch_m), "bed_half_m": float(bed_half_m)}
    shapes = layout(lines["tracks"], lines["roads"], **sizes)
    out, report = paint_tracks(rgb, grid, shapes, plans=plans, valid=valid, edge_m=edge_m, bed=bed, sleeper=sleeper,
                               rail=rail, in_place=in_place)
    by_kind = {}
    for track in lines["tracks"]:
        by_kind[str(track["railway"])] = by_kind.get(str(track["railway"]), 0) + 1
    return out, {**report, "tracks": dict(sorted(by_kind.items())), "length_m": shapes["lengths"],
                 "bridge_tags": lines["tags"], "tagged_ways": lines["tagged"], **sizes}
