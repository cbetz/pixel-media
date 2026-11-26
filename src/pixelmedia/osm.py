"""Overpass JSON -> GeoJSON features.

The Overpass fetches (sources.fetch_overpass) store the server's JSON as
received: nodes carry lat/lon, ways carry their node coordinates in
"geometry", relations carry their member ways with each one's coordinates.
This module turns that into GeoJSON so the same files can feed code that
expects features (streets, rail, parks, pools, footprints).

Which `out` statement the query ends in matters for relations. `out tags
geom;` is complete for nodes and ways, but it prints a relation with its
tags and bounds only, no members (checked against overpass-api.de, Nov. 24,
2026: the Delaware County Courthouse, relation 2816554, comes back that
way), so there is nothing to build its outline from. A query whose relations
matter must end in `out geom;`, which adds the members (and, for ways, the
node ids). Relations that arrive without members are left out with a
warning.

- node -> Point
- way -> Polygon when it is closed and area-like, else LineString. A closed
  way is a loop of road, track or fence as often as it is an area, so the
  default rule follows OSM's own convention: closed, and not tagged
  `highway`, `railway` or `barrier` unless it also says `area=yes`
  (`area=no` always keeps a line).
- relation with type=multipolygon or type=boundary -> Polygon or
  MultiPolygon built from its member ways: "outer" ways (and ways with no
  role) are joined end to end into rings, "inner" rings become holes of the
  outer ring that contains them. A relation whose rings cannot be closed
  (a member missing or cut off) is dropped rather than guessed at. Other
  relation types (routes, restrictions) are skipped.

An `out geom(bbox);` statement prints null for every node outside its box.
A line simply loses those nodes. An area must not: a square with one corner
cut off would come out as a triangle of half the size, a valid shape that
is wrong. So a closed way that would be a Polygon, and a multipolygon or
boundary relation, with a null among the nodes of its outline is incomplete
and is left out with a warning that names it. (No query in this repository
clips its geometry, so this guards a future one.)

Each feature's properties are the element's tags plus "osm_type" and
"osm_id"; its "id" is "<type>/<id>". Coordinates are OpenStreetMap's own
(true WGS84), in input order; nothing is shifted, simplified or repaired
here (see pixelmedia.datum for the shift into the working frame).

Data (c) OpenStreetMap contributors, ODbL 1.0.
"""

from __future__ import annotations

import warnings

# Tags that mark a closed way as linear (a roundabout, a loop of track, a
# fence around a yard) unless area=yes says otherwise
LINEAR_KEYS = ("highway", "railway", "barrier")


def area_like(tags: dict) -> bool:
    """The default rule for whether a closed way is an area."""
    area = tags.get("area")
    if area == "yes":
        return True
    if area == "no":
        return False
    return not any(k in tags for k in LINEAR_KEYS)


class _CutOff(Exception):
    """An area with a node missing from its outline (see the module docstring)."""


def _positions(geometry) -> list[list[float]]:
    """[{lat, lon}, ...] -> [[lon, lat], ...]. Overpass writes null for a
    node outside the bounding box of an `out geom(bbox)` statement."""
    return [[p["lon"], p["lat"]] for p in geometry or [] if p]


def _has_null(geometry) -> bool:
    """Is one of a way's nodes missing (printed as null)?"""
    return any(not p for p in geometry or [])


def _closed(pts) -> bool:
    return len(pts) >= 4 and pts[0] == pts[-1]


def _is_ring(element, pts) -> bool:
    """Is this way, some of whose nodes are missing, a closed one? Yes if
    the nodes that are left still close, or if its node ids (`out geom;`
    prints them, `out tags geom;` does not) begin and end with the same
    node: the closing node itself may be the one that was cut off. Without
    ids a way whose ends are missing cannot be told from an open one and is
    read as open."""
    nodes = element.get("nodes") or []
    return _closed(pts) or (len(nodes) >= 4 and nodes[0] == nodes[-1])


def _rings(ways):
    """Join ways end to end into closed rings. None if any piece is left
    over or a ring cannot be closed."""
    rings, pieces = [], []
    for w in ways:
        (rings if _closed(w) else pieces).append(list(w))
    while pieces:
        ring = pieces.pop(0)
        while ring[0] != ring[-1]:
            for i, w in enumerate(pieces):
                if w[0] == ring[-1]:
                    ring += w[1:]
                    break
                if w[-1] == ring[-1]:
                    ring += w[-2::-1]
                    break
            else:
                return None
            pieces.pop(i)
        if len(ring) < 4:
            return None
        rings.append(ring)
    return rings


def _multipolygon(element):
    """GeoJSON geometry of a multipolygon or boundary relation, or None.
    Raises _CutOff if a member way of its outline has a node missing."""
    from shapely.geometry import Point, Polygon

    outer, inner = [], []
    for m in element.get("members", []):
        if m.get("type") != "way":
            continue
        role = m.get("role") or "outer"
        if role not in ("outer", "inner"):
            continue
        if _has_null(m.get("geometry")):
            raise _CutOff  # a ring with a node missing would close into a smaller shape
        pts = _positions(m.get("geometry"))
        if len(pts) < 2:
            return None  # a member way without its coordinates: the outline is incomplete
        (outer if role == "outer" else inner).append(pts)
    outer_rings = _rings(outer)
    inner_rings = _rings(inner)
    if not outer_rings or inner_rings is None:
        return None
    shells = [Polygon(r) for r in outer_rings]
    holes = [[] for _ in shells]
    for ring in inner_rings:
        hole = Polygon(ring)
        # The smallest shell that holds the whole ring: an island inside a
        # lake inside an island... One point of the hole does not settle
        # that, because it can lie on an island that stands in the hole
        # (the lake would then be cut out of its own island). The point is
        # the fallback for a hole drawn a little across its shell's outline.
        inside = [i for i, s in enumerate(shells) if hole.is_valid and s.is_valid and s.covers(hole)]
        if not inside:
            probe = hole.representative_point() if hole.is_valid else Point(ring[0])
            inside = [i for i, s in enumerate(shells) if s.covers(probe)]
        if inside:
            holes[min(inside, key=lambda i: shells[i].area)].append(ring)
    polygons = [[shell, *hs] for shell, hs in zip(outer_rings, holes)]
    if len(polygons) == 1:
        return {"type": "Polygon", "coordinates": polygons[0]}
    return {"type": "MultiPolygon", "coordinates": polygons}


def _wants_polygon(tags, as_polygon) -> bool:
    if as_polygon is None:
        return area_like(tags)
    if isinstance(as_polygon, bool):
        return as_polygon
    return bool(as_polygon(tags))


def _geometry(element, as_polygon):
    """GeoJSON geometry of one element, or None if it has none that can be
    used. Raises _CutOff for an area whose outline has a node missing."""
    kind = element.get("type")
    tags = element.get("tags") or {}
    if kind == "node":
        if "lon" not in element or "lat" not in element:
            return None
        return {"type": "Point", "coordinates": [element["lon"], element["lat"]]}
    if kind == "way":
        pts = _positions(element.get("geometry"))
        if _has_null(element.get("geometry")):
            if _is_ring(element, pts) and _wants_polygon(tags, as_polygon):
                raise _CutOff
            # A line, or a way that cannot be told from one: the nodes that are there
            return {"type": "LineString", "coordinates": pts} if len(pts) >= 2 else None
        if len(pts) < 2:
            return None
        if _closed(pts) and _wants_polygon(tags, as_polygon):
            return {"type": "Polygon", "coordinates": [pts]}
        return {"type": "LineString", "coordinates": pts}
    if kind == "relation" and tags.get("type") in ("multipolygon", "boundary"):
        return _multipolygon(element)
    return None


def features(body, *, as_polygon=None) -> list[dict]:
    """GeoJSON features for the elements of an Overpass response.

    `body` is the parsed JSON (a dict with "elements") or the element list.
    `as_polygon` replaces the default area rule for closed ways: a function
    of the way's tags returning True for a Polygon, or a plain bool for
    every closed way (False: streets and rail stay lines). Open ways are
    always LineStrings. Elements without usable geometry are left out;
    multipolygon relations that came without members (a query ending in
    `out tags geom;`) are left out with a UserWarning that names them, and
    so are areas with a node missing from their outline (`out geom(bbox);`
    prints null for nodes outside its box): a closed way that would be a
    Polygon, or a multipolygon or boundary relation. A line with missing
    nodes keeps the nodes it has."""
    elements = body["elements"] if isinstance(body, dict) else body
    out, memberless, cut_off = [], [], []
    for el in elements:
        try:
            geometry = _geometry(el, as_polygon)
        except _CutOff:
            cut_off.append(f"{el['type']}/{el['id']}")
            continue
        if geometry is None:
            if (el.get("type") == "relation" and "members" not in el
                    and (el.get("tags") or {}).get("type") in ("multipolygon", "boundary")):
                memberless.append(el["id"])
            continue
        out.append({
            "type": "Feature",
            "id": f"{el['type']}/{el['id']}",
            "geometry": geometry,
            "properties": {**(el.get("tags") or {}), "osm_type": el["type"], "osm_id": el["id"]},
        })
    if memberless:
        shown = ", ".join(map(str, memberless[:5])) + (", ..." if len(memberless) > 5 else "")
        warnings.warn(
            f"{len(memberless)} multipolygon relation(s) have no members and were left out ({shown}): "
            "the Overpass query must end in 'out geom;' ('out tags geom;' prints relations without members)",
            stacklevel=2,
        )
    if cut_off:
        shown = ", ".join(cut_off[:5]) + (", ..." if len(cut_off) > 5 else "")
        warnings.warn(
            f"{len(cut_off)} area(s) have nodes missing from their outline and were left out ({shown}): "
            "'out geom(bbox);' prints null for the nodes outside its box, and an outline closed without them "
            "would be a smaller shape",
            stacklevel=2,
        )
    return out


def feature_collection(body, keep=None, **kw) -> dict:
    """features(body, **kw) as a GeoJSON FeatureCollection. `keep` is an
    optional predicate on a feature (e.g. only polygons, only named ones)."""
    feats = features(body, **kw)
    if keep is not None:
        feats = [f for f in feats if keep(f)]
    return {"type": "FeatureCollection", "features": feats}
