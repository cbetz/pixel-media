"""Scene QA scans run before paying for a GPU drawing.

The needle scan turns the one-off check that caught downtown's stray spires
(CHANGELOG, Oct. 23) into a repeatable gate: something that is small in
plan, tall, and far above everything within a few meters is almost always
stray LiDAR returns. Real towers are larger than the size cap. Every hit
still gets checked against the aerial by a person; the scan only finds
candidates, and a hit that turns out to be real (a steeple, a mast) goes
into config/qa_exceptions.json.

The thresholds were set on Philadelphia's skyline (a 40 m sliver there, a
20 m jump, more than twice what is around). A town of two and three storeys
needs lower ones, so a config may set them under "qa":

    "qa": {"needle_min_h_m": 18, "needle_min_jump_m": 8, "needle_max_m2": 40,
           "needle_min_ratio": 1}

Any key left out keeps its default below, and a config without "qa" scans
exactly as before (needle_thresholds). "needle_min_ratio" is the "twice"
of the rule: a top must be more than that many times what is around it;
1 leaves the jump as the only test (a 31 m spire on a 16 m nave is not
twice the nave).

Parts are the scene's buildings: {"id", "h", "polys"} in local meters, and
since the roofs are shaped as stacked prisms also "z0", the height a prism
starts at (0 if absent). What the scan judges is a STACK: the small prisms
of one building whose plans lie over each other (the last tiers of a roof,
a steeple built up in steps), taken as one object: its highest top, its
plan, and everything near it that is not part of it. A part that overlaps
no other small prism of its building is a stack of one, judged as parts
always were, so a scene whose parts lie side by side (no prisms) scans to
the same records as ever. A stack is judged by its top, whatever it stands
on: a sliver reads as a spire whether it stands on the ground or floats.

Prisms that overlap are not always one object: a spike that hangs over the
edge of a roof tier is stacked with the tier, and the two cover more than
either. When the plans of a stack together reach the size cap, the stack is
not a needle as a whole, and its highest prism is judged with its COLUMN:
the prisms it stands on (each sharing more than half of the smaller plan
with it), taken from the narrowest outward for as long as their plans stay
under the cap. Everything else, the rest of its own stack included, is what
is around it; what is left of the stack is stacked and judged again, so
every small prism is part of one judged object (review of the fix round,
R-infra-02: 390 of Media's 4,851 stacks of more than one prism reached the
cap and were never judged).

A prism of kind "spire" (a reviewed roof shape) whose id names no building
of the scene joins the prisms of ONE building: the one it shares the most
plan with. A spire with all its levels is one object; set down across two
neighbours it would otherwise tie both into one stack.

Before stacks, each prism was held against every prism within reach, those
it stands on included, so a spire in steps always had a neighbor as tall as
itself and was never seen (review of Nov. 24, RI-06: 0 hits in Media's
scene where the Presbyterian steeple is one).
"""

from __future__ import annotations

NEEDLE_MAX_M2 = 40.0  # same size cap as the spike rule in lidar.py
NEEDLE_MIN_H_M = 40.0  # lower slivers don't read as spires at map zoom
NEEDLE_NEAR_M = 3.0  # "around it": parts within this distance
NEEDLE_MIN_JUMP_M = 20.0
NEEDLE_MIN_RATIO = 2.0  # "more than twice" what is around it
# Two small prisms of one building are stacked when their plans share more
# than this much of the smaller one. Tiers and steeple steps are nested (a
# share of 1); parts that lie side by side share an edge (0). A quarter
# leaves room for outlines that were rounded to a centimeter
STACK_OVERLAP = 0.25
# A prism stands on another (is part of its column) when the two share more
# than this much of the smaller plan: most of it rests there. A spike with
# a third of itself on a tier is beside the tier, not on it
COLUMN_OVERLAP = 0.5

# Config key under "qa" -> (find_needles argument, default)
NEEDLE_KEYS = {
    "needle_min_h_m": ("min_h_m", NEEDLE_MIN_H_M),
    "needle_min_jump_m": ("min_jump_m", NEEDLE_MIN_JUMP_M),
    "needle_max_m2": ("max_m2", NEEDLE_MAX_M2),
    "needle_min_ratio": ("min_ratio", NEEDLE_MIN_RATIO),
}


def needle_thresholds(cfg: dict | None) -> dict:
    """find_needles' keyword arguments for an area: {"min_h_m", "min_jump_m",
    "max_m2", "min_ratio"}, each from the config's "qa" block if it is set
    there (NEEDLE_KEYS), else the default. Other keys of "qa" belong to
    other checks and are ignored, but a key that starts with "needle_" and
    is not one of the four is a misspelling and raises ValueError, as does a
    value that is not a positive number (or a ratio under 1, which would
    test nothing): a threshold that silently fell back to the default would
    let the gate pass for the wrong reason."""
    block = (cfg or {}).get("qa") or {}
    if not isinstance(block, dict):
        raise ValueError(f'config "qa" must be an object, not {block!r}')
    unknown = sorted(k for k in block if str(k).startswith("needle_") and k not in NEEDLE_KEYS)
    if unknown:
        raise ValueError(f'unknown needle settings under "qa": {unknown} (known: {sorted(NEEDLE_KEYS)})')
    out = {}
    for key, (argument, default) in NEEDLE_KEYS.items():
        value = block.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise ValueError(f'config "qa".{key} must be a positive number, not {value!r}')
        if key == "needle_min_ratio" and value < 1:
            raise ValueError(f'config "qa".needle_min_ratio must be 1 or more, not {value!r}')
        out[argument] = float(value)
    return out


def _polygon(part):
    from shapely.geometry import Polygon

    rings = part["polys"][0]
    return Polygon(rings[0], rings[1:])


def _stacks(parts, geoms, max_m2: float) -> list[tuple[list[int], float]]:
    """[(indices, plan area)] of the objects among the parts under `max_m2`,
    in the order of each one's first part; every such part is in exactly
    one.

    A stack: small prisms of one building (footprint_id) whose plans share
    more than STACK_OVERLAP of the smaller, directly or through others. A
    part that overlaps no other is a stack of one, with its own area; a
    larger stack has the area of its plans taken together. Outlines that
    cross themselves are repaired for the comparison only (half of Media's
    tiers did after rounding).

    Prisms of kind "spire": one whose id names a building of the scene (any
    part of it that is no spire, large or small) is a prism of that building
    like any other. The others are spires whose ids say nothing: those that
    overlap are one spire, and the spire joins the stacked prisms of one
    building, the one it shares the most plan with (the earlier in the scene
    when two share the same).

    A stack whose plans reach `max_m2` gives its highest prism's column
    instead (_column), and what is left of it is stacked again."""
    import shapely
    from shapely.strtree import STRtree

    small = [i for i, g in enumerate(geoms) if g.area < max_m2]
    if len(small) < 2:
        return [([i], geoms[i].area) for i in small]
    clean = {i: geoms[i] if geoms[i].is_valid else geoms[i].buffer(0) for i in small}
    keys = {i: footprint_id(parts[i]["id"]) for i in small}
    buildings = {footprint_id(p["id"]) for p in parts if p.get("kind") != "spire"}
    # the building a small prism belongs to by its id; None for a spire whose id names none
    home = {i: keys[i] if parts[i].get("kind") != "spire" or keys[i] in buildings else None for i in small}
    parent = {i: i for i in small}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = STRtree([clean[i] for i in small])
    links: dict[int, set[int]] = {i: set() for i in small}  # prisms stacked directly, for what is left of a split stack
    across = []  # (spire without a building, a building's prism, the plan they share)
    for i in small:
        if clean[i].is_empty:
            continue
        for b in tree.query(clean[i], predicate="intersects"):
            j = small[int(b)]
            if j <= i or (home[i] != home[j] and home[i] is not None and home[j] is not None):
                continue
            shared = clean[i].intersection(clean[j]).area
            if shared <= STACK_OVERLAP * min(clean[i].area, clean[j].area):
                continue
            if home[i] == home[j]:  # one building, or two prisms of a spire
                parent[find(i)] = find(j)
                links[i].add(j)
                links[j].add(i)
            else:
                across.append((i, j, shared) if home[i] is None else (j, i, shared))
    # Each spire without a building (all its prisms, as joined above) joins the one building it shares the
    # most plan with; shares are compared to a square millimeter, so that two equal ones are a tie
    spire_of = {s: find(s) for s, _, _ in across}
    shares: dict[int, dict[str, float]] = {}
    for s, j, shared in across:
        on = shares.setdefault(spire_of[s], {})
        on[home[j]] = on.get(home[j], 0.0) + shared
    first: dict[str, int] = {}  # building -> its first small prism, to settle a tie
    for i in small:
        first.setdefault(home[i], i)
    chosen = {spire: min(on, key=lambda k: (-round(on[k], 6), first[k])) for spire, on in shares.items()}
    for s, j, _ in across:
        if home[j] == chosen[spire_of[s]]:
            parent[find(s)] = find(j)
            links[s].add(j)
            links[j].add(s)
    groups: dict[int, list[int]] = {}
    for i in small:
        groups.setdefault(find(i), []).append(i)
    heights = [p["h"] for p in parts]
    out, todo = [], list(groups.values())
    while todo:
        members = todo.pop()
        if len(members) == 1:
            out.append((members, geoms[members[0]].area))
            continue
        area = shapely.union_all([clean[i] for i in members]).area
        if area < max_m2:
            out.append((members, area))
            continue
        column, area = _column(members, clean, heights, max_m2)
        if len(column) == 1:  # a lone prism has its own area, as a stack of one has
            area = geoms[column[0]].area
        out.append((column, area))
        # what is left: the prisms that are still stacked with each other
        left, seen = set(members) - set(column), set()
        for i in sorted(left):
            if i in seen:
                continue
            group, queue = [], [i]
            while queue:
                k = queue.pop()
                if k in seen:
                    continue
                seen.add(k)
                group.append(k)
                queue += [m for m in links[k] if m in left and m not in seen]
            todo.append(sorted(group))
    return sorted(out, key=lambda stack: stack[0][0])


def _column(members, clean, heights, max_m2: float) -> tuple[list[int], float]:
    """(indices, plan area) of the column of a stack's highest prism: that
    prism and the members it stands on or holds (each sharing more than
    COLUMN_OVERLAP of the smaller plan with it), added from the smallest
    plan to the largest for as long as the plans together stay under
    `max_m2`. The first that would reach the cap ends the column: it and
    what is wider are what the column stands on, not the column."""
    top = max(members, key=lambda i: heights[i])
    plan, column = clean[top], [top]
    under = [i for i in members if i != top and not clean[i].is_empty
             and clean[i].intersection(clean[top]).area > COLUMN_OVERLAP * min(clean[i].area, clean[top].area)]
    for i in sorted(under, key=lambda i: (clean[i].area, i)):
        wider = plan.union(clean[i])
        if wider.area >= max_m2:
            break
        plan, column = wider, column + [i]
    return sorted(column), plan.area


def find_needles(parts, *, min_h_m: float = NEEDLE_MIN_H_M, min_jump_m: float = NEEDLE_MIN_JUMP_M,
                 max_m2: float = NEEDLE_MAX_M2, min_ratio: float = NEEDLE_MIN_RATIO) -> list[dict]:
    """Stacks (see the module docstring; a lone part is a stack of one)
    under `max_m2` in plan, at least `min_h_m` tall at their highest top,
    more than `min_ratio` times the tallest part within NEEDLE_NEAR_M that
    is not in the stack, and over `min_jump_m` above it. Where the plans of
    a stack reach `max_m2`, the column of its highest prism is judged in its
    place (_column), with the rest of the stack around it. The defaults are
    the thresholds this scan always had; needle_thresholds(cfg) gives an
    area's own.

    parts: scene buildings ({"id", "h", "polys"}, optionally "z0" and
    "kind") in local meters. `h` is the top of a part, whatever its `z0`.
    Only a part's first polygon is looked at, as before.

    One hit per stack or column: {"id" (its highest prism), "h_m" (that
    prism's top), "neighbor_max_m", "area_m2" (the plan of what was judged),
    "local_xy" (the highest prism's center)}, "z0_m" if that prism has a
    "z0", and "prisms" (how many) when more than one was judged as one."""
    from shapely.strtree import STRtree

    geoms = [_polygon(p) for p in parts]
    heights = [p["h"] for p in parts]
    tree = STRtree(geoms)
    hits = []
    for members, area in _stacks(parts, geoms, max_m2):
        j = max(members, key=lambda i: heights[i])
        h = heights[j]
        if area >= max_m2 or h < min_h_m:
            continue
        inside = set(members)
        near = set()
        for i in members:
            near.update(int(k) for k in tree.query(geoms[i], predicate="dwithin", distance=NEEDLE_NEAR_M))
        top = max((heights[k] for k in near if k not in inside), default=0.0)
        if h > min_ratio * top and h - top > min_jump_m:
            part = parts[j]
            c = geoms[j].centroid
            hit = {"id": part["id"], "h_m": h, "neighbor_max_m": top, "area_m2": round(area, 1),
                   "local_xy": [round(c.x, 1), round(c.y, 1)]}
            if "z0" in part:
                hit["z0_m"] = part["z0"]
            if len(members) > 1:
                hit["prisms"] = len(members)
            hits.append(hit)
    return hits


def footprint_id(part_id, known=None) -> str:
    """The footprint (or structure region) a scene part belongs to: whole
    buildings keep the footprint file's integer objectid, LiDAR parts are
    "<objectid>-<part>", structures "s<region>-<part>".

    With `known` (the ids of the footprint file, as strings) the answer is
    the id itself if it is a footprint's, else the longest "-"-separated
    prefix that is, so "<objectid>-<kind>-<n>" finds its footprint too. An
    id with no known prefix falls back to the rule above."""
    text = str(part_id)
    if known is not None:
        candidate = text
        while True:
            if candidate in known:
                return candidate
            if "-" not in candidate:
                break
            candidate = candidate.rsplit("-", 1)[0]
    return text.rsplit("-", 1)[0] if "-" in text else text


# What a report says about a footprint, by the kind of file it came from
# (pixelmedia.footprints.buildings_path): the composite of Microsoft, DVRPC
# and OpenStreetMap, or a single downloaded layer with the City of
# Philadelphia's fields. Report key -> property in the file.
COMPOSITE_FIELDS = {"source": "source", "src_id": "src_id", "height_attr_m": "height_attr_m", "osm_id": "osm_id",
                    "osm_name": "osm_name", "osm_building": "osm_building"}
CITY_FIELDS = {"address": "address", "approx_hgt_ft": "approx_hgt", "max_hgt_ft": "max_hgt"}


def describe_footprint(props: dict | None, composite: bool) -> dict:
    """What a QA report says about one footprint, from its properties in the
    footprint file (None or {} for an id the file does not have: every value
    is then None).

    composite=True: the composite file's fields, {"source", "src_id",
    "height_attr_m", "osm_id", "osm_name", "osm_building"}. It has no
    address and no heights in feet. composite=False: the original three,
    {"address", "approx_hgt_ft", "max_hgt_ft"}."""
    props = props or {}
    fields = COMPOSITE_FIELDS if composite else CITY_FIELDS
    return {key: props.get(name) for key, name in fields.items()}


def footprint_label(description: dict) -> str:
    """A footprint in a few words for a printed line: its address; else its
    OpenStreetMap name; else its source and that source's id ("dvrpc
    205619"); "unknown footprint" when the description is empty."""
    if description.get("address"):
        return str(description["address"])
    if description.get("osm_name"):
        return str(description["osm_name"])
    if description.get("source"):
        return f"{description['source']} {description.get('src_id')}"
    return "unknown footprint"


def structure_summary(parts: dict, top: int = 20) -> dict:
    """{"count", "top_by_area"} for the LiDAR structures among the scene
    parts (ids "s<region>-<part>"): one entry per region with its tallest
    part's height, its total area and its center in local m, the `top`
    largest first. parts: {id: scene building}."""
    from shapely.geometry import Polygon

    regions = {}
    for pid, b in parts.items():
        if not str(pid).startswith("s"):
            continue
        polys = [Polygon(p[0], p[1:]) for p in b["polys"]]
        r = regions.setdefault(str(pid).rsplit("-", 1)[0], {"h_m": 0.0, "area_m2": 0.0, "_x": 0.0, "_y": 0.0})
        for g in polys:
            r["area_m2"] += g.area
            r["_x"] += g.centroid.x * g.area
            r["_y"] += g.centroid.y * g.area
        r["h_m"] = max(r["h_m"], b["h"])
    largest = sorted(regions.items(), key=lambda kv: -kv[1]["area_m2"])[:top]
    return {"count": len(regions), "top_by_area": [
        {"id": k, "h_m": round(v["h_m"], 1), "area_m2": round(v["area_m2"], 1),
         "local_xy": [round(v["_x"] / v["area_m2"], 1), round(v["_y"] / v["area_m2"], 1)]}
        for k, v in largest]}


def scan_report(area: str, parts: dict, footprints: dict, scene_qa: dict, thresholds: dict | None = None,
                composite: bool = False) -> dict:
    """The QA scan of one area, as scripts/18_qa_scan.py writes it to
    output/<area>/qa_scan.json.

    parts        {id: scene building} of every scene of the area
    footprints   {objectid as text: properties} of the area's footprint file
    scene_qa     data/processed/<area>_qa.json, the scene build's own counts
    thresholds   find_needles' keyword arguments (needle_thresholds(cfg));
                 None scans with the defaults
    composite    which fields a footprint is described with
                 (describe_footprint)

    Each needle (a stack is named by its highest prism), and each footprint
    the scene build treated as a stadium, is described from the footprint
    file. "needle_thresholds" records what the scan was run with."""
    thresholds = dict(thresholds or {})
    needles = find_needles(list(parts.values()), **thresholds)
    for n in needles:
        n.update(describe_footprint(footprints.get(footprint_id(n["id"], footprints)), composite))
    used = {argument: thresholds.get(argument, default) for argument, default in NEEDLE_KEYS.values()}
    return {
        "area": area,
        "parts": len(parts),
        "needle_thresholds": {**used, "near_m": NEEDLE_NEAR_M},
        "needles": needles,
        "stadiums": [{"id": i, **describe_footprint(footprints.get(footprint_id(i, footprints)), composite)}
                     for i in scene_qa.get("lidar_stadiums", [])],
        "lidar_fallback_single_height": scene_qa.get("lidar_fallback_single_height"),
        "lidar_terrace_parts": scene_qa.get("lidar_terrace_parts"),
        "structures": structure_summary(parts),
    }
