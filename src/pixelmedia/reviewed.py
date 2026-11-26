"""Reviewed corrections to source data, applied in the scene build
(scripts/05_build_scene.py).

Some QA hits are errors in the data, not in our rules. Each correction is
an entry someone checked against the aerial, with the reason, the source
checked and the date; nothing here is inferred automatically.

- config/height_overrides.json: footprints whose recorded height is wrong.
  "neighbor" gives the footprint the median height of the other footprints
  within NEIGHBOR_RADIUS_M (the default height if there are none);
  "meters" sets a fixed height. An overridden footprint is not LiDAR-shaped
  (b["height_override"]), so the grid can't bring the bad height back.
  Pixel Philly's first entry: 5458 Tacony St, a ~6 m round object recorded
  at 138 ft.
- config/stadium_exclusions.json: footprints that pass the stand-terrace
  rule (lidar.stand_terraces) but are not stadiums, e.g. Philadelphia's
  airport terminal and garage complex. Their parts keep ordinary walls.
- config/structure_exclusions.json: a reviewed point. The LiDAR structure
  region within STRUCTURE_MATCH_M of it is dropped: an object the LiDAR saw
  that the aerial shows is gone or is not a building.
- config/part_caps.json: a reviewed point, radius and height. LiDAR-shaped
  footprint parts ("<footprint>-<k>") within the radius and taller than
  max_m are dropped; the footprint's other parts stay. For objects the
  LiDAR shaped into a roof that the aerial shows aren't buildings, e.g. the
  container cranes beside the Walt Whitman Bridge's PA tower.

Three more lists hold single places that no rule gets right. Each entry is a
reviewed place: id (a name for the entry), area (the config it applies to),
lonlat, reason, source, reviewed (the date, YYYY-MM-DD), and what its list
needs besides. An entry that cannot do what its author meant must not load
and do nothing: entry_problems says what an entry lacks or asks for beyond
any sense (a blank reason, a diameter of 20 km), place_problems what is
wrong with where it lies on its area's map (latitude before longitude is
14,960 km away). The loaders roof_shapes, ground_fills and photo_overrides
return one area's entries and refuse a list with an entry that fails
either, or that names an area this map has no config for:

- config/roof_shapes.json: a roof of a known shape. kind "round" with
  diameter_m (a water tank, a digester dome); kind "spire" with radius_m and
  levels (a steeple, built up in that many narrowing prisms).
  roof_shape_options turns the entries into the shapes pixelmedia.roofs
  takes, in local metres.
- config/ground_fills.json: the roof picture of a building that is gone,
  to be painted out of the ground photo: one footprint of the footprint
  file (footprint: its objectid) or one polygon (a ring of lon/lat points),
  grown by buffer_m. ground_fill_shapes gives the shapes in local metres.
- config/photo_overrides.json: a building wrongly taken for newer than the
  photo, or wrongly not: new_since_photo true or false for the building at
  lonlat. photo_override_points gives the points in local metres.

Every list belongs to one map: an entry names a footprint id of that map's
footprint file, or a place on it. Pixel Philly's entries were Philadelphia's
(City objectids, points in Philadelphia), and an id from another map can
only ever hit an unrelated footprint, so for Media the four lists start
empty. The old entries are kept as test data and as examples of what an
entry looks like, in tests/fixtures/reviewed/. tests/test_reviewed.py also
checks the lists in config/: every entry documented, every id a footprint
of this map, every point on it.

A footprint not listed is untouched, so areas without entries build
byte-identical scenes. Tested in tests/test_reviewed.py.
"""

from __future__ import annotations

import json
from pathlib import Path

from .projection import REPO_ROOT

HEIGHT_OVERRIDES = REPO_ROOT / "config" / "height_overrides.json"
STADIUM_EXCLUSIONS = REPO_ROOT / "config" / "stadium_exclusions.json"
MODES = ("neighbor", "meters")
NEIGHBOR_RADIUS_M = 25.0


def load(path: Path) -> dict:
    """{str(id): entry} from a reviewed list ({"entries": [...]}); {} if the
    file doesn't exist."""
    path = Path(path)
    if not path.exists():
        return {}
    return {str(e["id"]): e for e in json.loads(path.read_text())["entries"]}


def apply_height_overrides(buildings: list[dict], overrides: dict, default_m: float) -> list[dict]:
    """Apply overrides in place to footprints ({"id", "h", "polys"} in local
    m). Neighbor heights come from the original, unoverridden footprints.
    Returns one QA record per footprint changed."""
    if not overrides:
        return []
    from statistics import median

    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    hits = [i for i, b in enumerate(buildings) if str(b["id"]) in overrides]
    if not hits:
        return []
    geoms = [unary_union([Polygon(p[0], p[1:]) for p in b["polys"]]).buffer(0) for b in buildings]
    tree = STRtree(geoms)
    heights = [b["h"] for b in buildings]
    out = []
    for i in hits:
        b, e = buildings[i], overrides[str(buildings[i]["id"])]
        mode = e.get("mode")
        if mode not in MODES:
            raise ValueError(f"height override for {b['id']}: mode {mode!r} is not one of {MODES}")
        n = 0
        if mode == "meters":
            h = float(e["meters"])
        else:
            near = [heights[k] for k in tree.query(geoms[i], predicate="dwithin", distance=NEIGHBOR_RADIUS_M)
                    if k != i and str(buildings[k]["id"]) not in overrides]
            n = len(near)
            h = float(median(near)) if near else float(default_m)
        out.append({"id": b["id"], "mode": mode, "from_m": b["h"], "to_m": round(h, 2),
                    **({"neighbors": n} if mode == "neighbor" else {})})
        b["h"] = round(h, 2)
        b["ceiling_m"] = None
        b["typical_m"] = None
        b["height_override"] = True
    return out


def stadium_excluded(building_id, exclusions: dict) -> bool:
    return str(building_id) in exclusions


STRUCTURE_EXCLUSIONS = REPO_ROOT / "config" / "structure_exclusions.json"
STRUCTURE_MATCH_M = 5.0


def drop_excluded_structures(parts: list[dict], exclusions: dict, to_local):
    """(kept parts, dropped exclusion ids). LiDAR structure parts ({"region",
    "polys"} in local m) of every region within STRUCTURE_MATCH_M of a
    reviewed point (config/structure_exclusions.json, "lonlat") are dropped.
    to_local: (lon, lat) -> local (e, n)."""
    if not exclusions or not parts:
        return parts, []
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    regions = {}
    for p in parts:
        regions.setdefault(p["region"], []).extend(Polygon(r[0], r[1:]) for r in p["polys"])
    shapes = {k: unary_union(v) for k, v in regions.items()}
    drop, hit = set(), []
    for key, e in exclusions.items():
        pt = Point(*to_local(*e["lonlat"]))
        found = [k for k, g in shapes.items() if g.distance(pt) <= STRUCTURE_MATCH_M]
        if found:
            drop.update(found)
            hit.append(key)
    return [p for p in parts if p["region"] not in drop], hit


PART_CAPS = REPO_ROOT / "config" / "part_caps.json"


def _is_footprint_part(pid) -> bool:
    """LiDAR-shaped footprint part ids are "<footprint>-<k>" strings; single-
    height footprints are ints and structures "s<region>-<k>"."""
    a, sep, b = str(pid).partition("-")
    return bool(sep) and a.isdigit() and b.isdigit()


def drop_capped_parts(parts: list[dict], caps: dict, to_local):
    """(kept parts, {cap id: [dropped part ids]}). A LiDAR-shaped footprint
    part within a cap's radius_m of its reviewed point ("lonlat") and taller
    than its max_m is dropped. to_local: (lon, lat) -> local (e, n)."""
    if not caps or not parts:
        return parts, {}
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    points = {k: (Point(*to_local(*e["lonlat"])), float(e["radius_m"]), float(e["max_m"])) for k, e in caps.items()}
    kept, hit = [], {}
    for b in parts:
        key = None
        if _is_footprint_part(b.get("id")):
            for k, (pt, r, max_m) in points.items():
                if b.get("h", 0) > max_m:
                    g = unary_union([Polygon(p[0], p[1:]).buffer(0) for p in b["polys"]])
                    if g.distance(pt) <= r:
                        key = k
                        break
        if key is None:
            kept.append(b)
        else:
            hit.setdefault(key, []).append(b["id"])
    return kept, hit


# ---------------------------------------------------------------- reviewed places
#
# Roof shapes, ground fills and photo overrides: lists of {"about",
# "entries"} like the ones above, whose entries are places on the map.

ROOF_SHAPES = REPO_ROOT / "config" / "roof_shapes.json"
GROUND_FILLS = REPO_ROOT / "config" / "ground_fills.json"
PHOTO_OVERRIDES = REPO_ROOT / "config" / "photo_overrides.json"
PLACE_LISTS = ("roof_shapes", "ground_fills", "photo_overrides")
# What every entry of the three lists says besides its place (lonlat)
PLACE_FIELDS = ("id", "area", "reason", "source", "reviewed")
# Kind of a roof shape -> the measures it needs
ROOF_SHAPE_KINDS = {"round": ("diameter_m",), "spire": ("radius_m", "levels")}
# The most an entry may ask for. Wide of anything a town holds, and narrow
# enough to stop metres written as millimetres or centimetres
MAX_DIAMETER_M = 150.0  # a round roof (a gas holder is 60 to 80 m across)
MAX_SPIRE_RADIUS_M = 20.0  # half the width of a steeple's foot
MAX_SPIRE_LEVELS = 20  # the prisms a spire is built of
MAX_BUFFER_M = 20.0  # eaves and the lean of a roof's picture are a few metres
# A ground fill smaller than this paints nothing (three points on one line
# are 0 m2), and a fill's shape lies at the entry's own place: within this
# distance of its lonlat (a footprint id that exists elsewhere on the map,
# a polygon typed for another entry)
MIN_FILL_M2 = 1.0
SHAPE_NEAR_M = 25.0
# What roof_shape_options computes itself: an entry's field of that name is never handed on
COMPUTED_FIELDS = ("kind", "e", "n")


def _is_number(value) -> bool:
    import math

    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_lonlat(value) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_number(v) for v in value)
            and -180.0 <= value[0] <= 180.0 and -90.0 <= value[1] <= 90.0)


def _is_date(value) -> bool:
    """A day written YYYY-MM-DD, as every reviewed list writes it."""
    import re
    from datetime import date

    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def entry_problems(kind: str, entry: dict) -> list[str]:
    """What an entry of one of the three lists of reviewed places lacks, as
    sentences; [] for an entry that can be applied. kind: "roof_shapes",
    "ground_fills" or "photo_overrides".

    Every entry needs id (a name), area, reason and source (text, not
    blank), reviewed (the date of the review, YYYY-MM-DD) and lonlat
    ([longitude, latitude], two numbers within +-180 and +-90). Besides:
      roof_shapes      kind "round" with diameter_m > 0 (MAX_DIAMETER_M at
                       most), or kind "spire" with radius_m > 0
                       (MAX_SPIRE_RADIUS_M at most) and levels (a whole
                       number from 1 to MAX_SPIRE_LEVELS)
      ground_fills     buffer_m from 0 to MAX_BUFFER_M and either footprint
                       (an objectid) or polygon (a ring of three or more
                       [lon, lat] points)
      photo_overrides  new_since_photo, true or false
    A field the list does not know is left alone (a note, a name). Whether
    the place is on the area's map is judged by place_problems, which needs
    the area's config, and whether a footprint exists by
    ground_fill_shapes, which is given the footprint file."""
    if kind not in PLACE_LISTS:
        raise ValueError(f"unknown reviewed list {kind!r} (known: {', '.join(PLACE_LISTS)})")
    if not isinstance(entry, dict):
        return [f"an entry must be an object, not {entry!r}"]
    out = []
    for key in PLACE_FIELDS:
        value = entry.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            out.append(f"{key} is missing")
        elif key == "id":
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                out.append(f"id must be a name for the entry, not {value!r}")
        elif key == "reviewed":
            if not _is_date(value):
                out.append(f"reviewed must be the date of the review as YYYY-MM-DD, not {value!r}")
        elif not isinstance(value, str):
            out.append(f"{key} must be text, not {value!r}")
    if not _is_lonlat(entry.get("lonlat")):
        out.append(f"lonlat must be [longitude, latitude], two numbers, not {entry.get('lonlat')!r}")
    if kind == "roof_shapes":
        shape = entry.get("kind")
        if shape not in ROOF_SHAPE_KINDS:
            out.append(f"kind must be one of {sorted(ROOF_SHAPE_KINDS)}, not {shape!r}")
        else:
            for key in ROOF_SHAPE_KINDS[shape]:
                value = entry.get(key)
                if key == "levels":
                    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_SPIRE_LEVELS:
                        out.append(f"levels must be a whole number from 1 to {MAX_SPIRE_LEVELS}, not {value!r}")
                else:
                    most = MAX_DIAMETER_M if key == "diameter_m" else MAX_SPIRE_RADIUS_M
                    if not _is_number(value) or not 0 < value <= most:
                        out.append(f"{key} must be a positive number of metres, {most:g} at most, not {value!r}")
    elif kind == "ground_fills":
        buffer_m = entry.get("buffer_m")
        if not _is_number(buffer_m) or not 0 <= buffer_m <= MAX_BUFFER_M:
            out.append(f"buffer_m must be a number of metres from 0 to {MAX_BUFFER_M:g}, not {buffer_m!r}")
        if ("footprint" in entry) == ("polygon" in entry):
            out.append("a ground fill needs either footprint (an objectid of the footprint file) or polygon "
                       "(a ring of [longitude, latitude] points), one of the two")
        elif "footprint" in entry:
            if isinstance(entry["footprint"], bool) or not isinstance(entry["footprint"], (int, str)) \
                    or str(entry["footprint"]).strip() == "":
                out.append(f"footprint must be an objectid of the footprint file, not {entry['footprint']!r}")
        else:
            ring = entry["polygon"]
            if not isinstance(ring, (list, tuple)) or len(ring) < 3 or not all(_is_lonlat(pt) for pt in ring):
                out.append("polygon must be a ring of three or more [longitude, latitude] points")
    else:
        if type(entry.get("new_since_photo")) is not bool:
            out.append(f"new_since_photo must be true or false, not {entry.get('new_since_photo')!r}")
    return out


def _fill_shape(entry: dict, to_local, footprints: dict | None):
    """(shape in local metres, None) for a ground fill, before it is grown,
    or (None, what is wrong with it): a footprint the file does not have, a
    polygon that crosses itself, a shape under MIN_FILL_M2, a shape farther
    than SHAPE_NEAR_M from the entry's lonlat. footprints None: a footprint
    entry cannot be judged here and comes back as (None, None)."""
    from shapely.geometry import Point, Polygon

    if "footprint" in entry:
        if footprints is None:
            return None, None
        shape, what = footprints.get(str(entry["footprint"])), f"footprint {entry['footprint']}"
        if shape is None:
            return None, f"footprint {entry['footprint']} is not in the footprint file"
    else:
        shape, what = Polygon([to_local(lon, lat) for lon, lat in entry["polygon"]]), "its polygon"
        # points on one line span nothing; a ring that spans something and is no outline crosses itself
        if shape.convex_hull.area >= MIN_FILL_M2 and not shape.is_valid:
            return None, "its polygon crosses itself (the points are not in the order of the outline)"
    covered = shape.area if shape.is_valid else 0.0
    if shape.is_empty or covered < MIN_FILL_M2:
        return None, f"{what} covers {covered:.2f} m2: nothing to fill"
    away = shape.distance(Point(*to_local(*entry["lonlat"])))
    if away > SHAPE_NEAR_M:
        return None, f"{what} lies {away:,.0f} m from the entry's lonlat"
    return shape, None


def place_problems(kind: str, entry: dict, cfg: dict, ground=None) -> list[str]:
    """What is wrong with where an entry lies on its area's map, as
    sentences; [] for a place that can be applied. The entry has passed
    entry_problems; cfg is the config of the entry's area.

    The entry's lonlat, and every point of a ground fill's polygon, must
    lie on the ground the area's frames show
    (projection.render_ground_polygon(cfg), or `ground`, the same shape
    computed once for several entries): a place the map does not draw is a
    correction that does nothing. A polygon must not cross itself, must
    cover MIN_FILL_M2 and must lie within SHAPE_NEAR_M of its lonlat.

    A pair of numbers with the latitude first passes entry_problems like
    any other; only the map can tell."""
    from shapely.geometry import Point

    from . import projection

    if ground is None:
        ground = projection.render_ground_polygon(cfg)
    if not ground.contains(Point(*entry["lonlat"])):
        return [f"lonlat {list(entry['lonlat'])} is not on the ground the frames of {cfg['name']} show"]
    if kind == "ground_fills" and "polygon" in entry:
        off = [pt for pt in entry["polygon"] if not ground.contains(Point(*pt))]
        if off:
            return [f"polygon point {list(off[0])} is not on the ground the frames of {cfg['name']} show"]
        _, wrong = _fill_shape(entry, projection.local_frame(cfg).to_local, None)
        if wrong:
            return [wrong]
    return []


def _checked(kind: str, entries, where: str) -> list[dict]:
    """The entries, or ValueError naming the first that cannot be applied."""
    for entry in entries:
        problems = entry_problems(kind, entry)
        if problems:
            name = entry.get("id") if isinstance(entry, dict) else None
            raise ValueError(f"{where}: entry {name!r}: " + "; ".join(problems))
    return list(entries)


def _is_area(name) -> bool:
    """Is `name` an area of this map: config/<name>.json, an area config
    that carries that very name? (A name that differs in case on a file
    system that does not mind, a path to a config in another folder and a
    file of another kind are not.)"""
    if not isinstance(name, str) or not name:
        return False
    try:
        data = json.loads((REPO_ROOT / "config" / f"{name}.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "bbox_wgs84" in data and data.get("name") == name


def _place_list(kind: str, area, path) -> list[dict]:
    """One area's entries of a list of reviewed places, in file order; []
    if the file does not exist. area: the area's name or its config (a
    build hands over the config it runs with, which need not be a file).

    Every entry of the file is checked first, whatever its area
    (entry_problems), no name may be used twice, and every entry must name
    an area of this map: one with a config under config/, or the config
    handed over. The area's own entries are then judged on its map
    (place_problems). Any failure raises ValueError naming the entry: the
    list belongs to one map, and an entry that would silently do nothing is
    the thing these lists must not do. An area no entry names gets []."""
    from . import projection

    cfg = area if isinstance(area, dict) else None
    name = cfg["name"] if cfg is not None else area
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f'{path.name}: expected {{"about": ..., "entries": [...]}}')
    entries = _checked(kind, data["entries"], path.name)
    names = [str(e["id"]) for e in entries]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"{path.name}: entry name(s) used twice: {', '.join(twice)}")
    known = {name: True} if cfg is not None else {}
    for e in entries:
        if e["area"] not in known:
            known[e["area"]] = _is_area(e["area"])
        if not known[e["area"]]:
            raise ValueError(f"{path.name}: entry {e['id']!r}: area {e['area']!r} is no area of this map (there is "
                             f"no area config config/{e['area']}.json)")
    mine = [e for e in entries if e["area"] == name]
    if mine:
        if cfg is None:
            cfg = projection.load_config(name)
        ground = projection.render_ground_polygon(cfg)
        for e in mine:
            problems = place_problems(kind, e, cfg, ground)
            if problems:
                raise ValueError(f"{path.name}: entry {e['id']!r}: " + "; ".join(problems))
    return mine


def roof_shapes(area, path=None) -> list[dict]:
    """The area's reviewed roof shapes (config/roof_shapes.json, or `path`).
    area: its name or its config (_place_list)."""
    return _place_list("roof_shapes", area, ROOF_SHAPES if path is None else path)


def ground_fills(area, path=None) -> list[dict]:
    """The area's reviewed ground fills (config/ground_fills.json, or `path`).
    area: its name or its config (_place_list)."""
    return _place_list("ground_fills", area, GROUND_FILLS if path is None else path)


def photo_overrides(area, path=None) -> list[dict]:
    """The area's reviewed photo overrides (config/photo_overrides.json, or
    `path`). area: its name or its config (_place_list)."""
    return _place_list("photo_overrides", area, PHOTO_OVERRIDES if path is None else path)


def roof_shape_options(entries: list[dict], to_local) -> list[dict]:
    """Reviewed roof shapes as pixelmedia.roofs takes them (options["shapes"]),
    in the order given: {"kind": "round", "e", "n", "diameter_m"} and
    {"kind": "spire", "e", "n", "radius_m", "levels"}, e and n in local
    metres. to_local: (lon, lat) -> local (e, n). The entry's paperwork (id,
    area, lonlat, reason, source, reviewed) stays behind; any other field of
    an entry is handed on as it is, except one named like what is computed
    here (COMPUTED_FIELDS: a note called "n" is not the northing)."""
    out = []
    for entry in _checked("roof_shapes", entries, "roof shapes"):
        e, n = to_local(*entry["lonlat"])
        rest = {k: v for k, v in entry.items() if k not in (*PLACE_FIELDS, "lonlat", *COMPUTED_FIELDS)}
        out.append({"kind": entry["kind"], "e": float(e), "n": float(n), **rest})
    return out


def ground_fill_shapes(entries: list[dict], to_local, footprints: dict | None = None) -> list:
    """One shapely shape in local metres per reviewed ground fill, in the
    order given: the entry's polygon, or the footprint it names, grown by
    its buffer_m. to_local: (lon, lat) -> local (e, n). footprints:
    {objectid as text: shape in local metres} of the area's footprint file.

    ValueError for a fill that would paint nothing or the wrong place: a
    footprint that is not in the file, a polygon that crosses itself, a
    shape under MIN_FILL_M2, a shape farther than SHAPE_NEAR_M from the
    entry's lonlat (_fill_shape)."""
    out = []
    for entry in _checked("ground_fills", entries, "ground fills"):
        shape, wrong = _fill_shape(entry, to_local, footprints or {})
        if wrong:
            raise ValueError(f"ground fill {entry['id']!r}: {wrong}")
        out.append(shape.buffer(float(entry["buffer_m"])) if entry["buffer_m"] else shape)
    return out


def photo_override_points(entries: list[dict], to_local) -> list[dict]:
    """Reviewed photo overrides as points in local metres, in the order
    given: {"id", "e", "n", "new_since_photo"}. The building at (e, n) is
    the one the entry is about. to_local: (lon, lat) -> local (e, n)."""
    out = []
    for entry in _checked("photo_overrides", entries, "photo overrides"):
        e, n = to_local(*entry["lonlat"])
        out.append({"id": entry["id"], "e": float(e), "n": float(n), "new_since_photo": entry["new_since_photo"]})
    return out
