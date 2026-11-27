"""Decks: what is drawn over a vehicle's path and is no building.

The live transit layer (viewer/transit.js) hides a vehicle behind a building
with the building masks (scripts/36_build_occlusion.py): white in a mask
tile is a building, and whatever of a vehicle lies under white is erased. A
road bridge over a railway is no building, and it is not everybody's cover
either: a train passes under its deck, a bus drives on it. So a deck is a
second colour in the same tiles (UNDER_RGB, blue), and occlusion.json says
under "under" which kinds of vehicle pass under each place. The page erases
those kinds there, pixel for pixel as it erases every vehicle under white,
and leaves the others whole. A page that knows white only reads a tile's
red, which blue has none of, and draws as it did.

places    where a mapped track passes under the deck of a street bridge, by
          the files the track paint reads (pixelmedia.railpaint.area_lines:
          a way of the streets file tagged bridge, a track way that is not);
          and, for the build's report only, where a track is on a bridge of
          its own over a road (nothing is covered there: see scripts/36).
          Data that is not there is refused, not read as "no such place".
covers    each place's cover, from the cut's own pixels: the roadway as the
          map shows it, not the mapped deck. The mapped lines say where to
          look and how far; the picture says which pixels.
apart     refuses covers the page could not tell apart (APART_PX).
lost      the places an earlier build covered and this one does not.
paint     the covers into the tiles of a mask pyramid.

What a cover is. The camera looks down at 45 degrees and the road of a
bridge lies above the track, so wherever the picture shows that road, the
road is in front of a vehicle on the track, its roof as well: every pixel
of a car that falls on the drawn roadway is hidden, and no other. The
roadway is found in the picture by its colour, from the bridge's own mapped
centre line outward: the grey the map draws under that line (GREY_SPREAD,
GREY_LUMA) as far as it is joined to it, and the light warm strip along its
sides (the deck's kerbs and sidewalks, KERB_WARM), which is where the drawn
rails end. A track's bed is drawn in nearly the road's grey; it is the
kerbs and the grass that part the two in the picture. The cover is kept to
the ground a vehicle under the bridge can reach: within REACH_PX of the
mapped tracks that pass under (three times as far as a car reaches across
its track) and within the bridge's mapped width and SIDE_M of its line,
drawn on at both ends. Along a track it must
end by the picture, not by that limit: a cover that still lies on a track's
line where the roadway is no longer looked for has run on along the bed
and is refused (RUN_PX), as is a bridge whose deck the picture does not
show over the track.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

# A deck in a mask tile: no red, so a page that reads white only (red as the
# mask) does not see it; full blue, which no building pixel has without red
UNDER_RGB = (0, 0, 255)
# The page's kinds of vehicle (viewer/transit.js) by a track's railway value
KINDS = {"rail": "rail", "tram": "trolley", "light_rail": "trolley"}
# How far from the mapped tracks under a bridge its roadway is followed, map
# px. A car on a track reaches no farther than 16 px across it: a rail car's
# farthest pixel is 48.6 px from its ground point, but along its length,
# 15.5 px across (output/media/transit/sprites.png, measured Nov. 2026), and
# along the track the cover ends by the picture and the deck's mapped width,
# not by this number. Three times a car's reach across, for a path that lies
# some px beside its mapped track
REACH_PX = 48
# The mapped line of a street lies up to 2.5 m beside the drawn one
# (pixelmedia.railpaint): the roadway is looked for this far past the deck's
# mapped width
SIDE_M = 3.0
# Decks whose mapped outlines come this close are one place (a road's bridge
# and the bridge of its sidewalk, mapped as a way of its own)
JOIN_M = 3.0
# Roadway: a neutral grey (largest channel less smallest) within GREY_LUMA of
# the grey drawn under the bridge's mapped line
GREY_SPREAD = 10
GREY_LUMA = 16
# Kerb: lighter than the roadway and warm (red above blue by this much, and
# not a green), within KERB_PX of the roadway
KERB_WARM = 14
KERB_PX = 8
# A cover found on a track's line this close to the side of where the roadway
# is looked for was not ended by the picture: it has run on along the bed
RUN_PX = 3
# The tiles hold ONE colour for every place, and the page takes a place's
# deck from the tiles inside the place's box and two screen px around it
# (viewer/transit.js frame), which is 20 map px at the smallest scale a
# vehicle is drawn at, and a pixel of the coarsest level more. Two places
# that hide different kinds of vehicle and lie nearer than this would hide
# each other's vehicles there: refused (apart)
APART_PX = 24
# The four files of data/raw a place is found from, by the area's name
FILES = ("rail.geojson", "rail_overpass.json", "streets.geojson", "streets_overpass.json")


def _half_m(kind) -> float:
    """A deck's half width by the street's class, as the track paint takes it."""
    from . import railpaint as rp

    if kind in rp.ROAD_CLASSES:
        return rp.ROAD_HALF_BY_CLASS_M.get(kind, rp.ROAD_HALF_M) + rp.DECK_EXTRA_M
    return rp.PATH_DECK_HALF_M


def places(cfg: dict, raw=None) -> dict:
    """{"under": [...], "on_top": [...]} of one area, in local meters.

    "under": where a track passes under a street's bridge, one entry a
    place: {"ways" (the bridge ways' ids, sorted), "name" (the street's, as
    OpenStreetMap has it, or None), "kinds" (the page's kinds of vehicle
    that pass under, sorted), "roads" ([(line, half width in m)] of the
    bridge ways, a roadway's before a path's), "deck" (their mapped decks as
    one polygon), "tracks" ([(way id, line)] of the tracks under it)}.
    "on_top": [{"ways", "over"}], the track ways tagged bridge and the names
    of the roads at grade that cross under them.

    A deck is a way of the streets file tagged bridge, as wide as the track
    paint takes it; a track under it is a track way that is not itself
    tagged bridge and crosses the deck. Both by pixelmedia.railpaint
    .area_lines, so in the working frame and with the same reading of the
    tags.

    An area without mapped track has no place: neither of its two track
    files (FILES) is in data/raw and its config does not set "rail_paint". Any
    other area needs all four files, each reply naming ways of its file:
    ValueError naming what is missing otherwise. A missing file must not
    pass for a town without a bridge: the masks would be built without
    the cover and the page would draw a train across the road again."""
    import shapely

    from . import railpaint as rp
    from . import sources

    raw = sources.RAW if raw is None else Path(raw)
    files = {part: raw / f"{cfg['name']}_{part}" for part in FILES}
    there = {part for part, path in files.items() if path.exists()}
    if not cfg.get("rail_paint") and not there & set(FILES[:2]):
        return {"under": [], "on_top": []}
    if len(there) < len(FILES):
        gone = ", no ".join(str(files[part]) for part in FILES if part not in there)
        raise ValueError(f"the mapped data is not all there: no {gone} (scripts/04e_fetch_rail.py and "
                         "scripts/04h_fetch_streets.py fetch them): whether a track passes under a street's "
                         "bridge cannot be told")
    lines = rp.area_lines(cfg, raw)
    for found, tagged, part, reply in (("tracks", "rail", *FILES[:2]), ("roads", "streets", *FILES[2:])):
        if lines[found] and not lines["tagged"][tagged]:
            raise ValueError(f"{files[reply]} names none of the ways of {files[part]}: which of them are bridges "
                             "cannot be told")
    names = {str(way): tags.get("name") for way, tags in
             (rp.way_tags(raw / f"{cfg['name']}_streets_overpass.json") or {}).items()}
    tracks = [t for t in lines["tracks"] if t["railway"] in KINDS]
    decks = []
    for road in lines["roads"]:
        if not road["bridge"]:
            continue
        half = _half_m(road["highway"])
        deck = road["line"].buffer(half, cap_style="flat")
        below = [t for t in tracks if not t["bridge"] and t["line"].intersects(deck)]
        if below:
            decks.append({"way": road["id"], "line": road["line"], "half": half, "deck": deck, "below": below,
                          "roadway": road["highway"] in rp.ROAD_CLASSES})
    # one place per group of decks that touch
    groups = []
    for deck in sorted(decks, key=lambda d: str(d["way"])):
        near = [g for g in groups if any(o["deck"].distance(deck["deck"]) <= JOIN_M for o in g)]
        for g in near:
            groups.remove(g)
        groups.append([o for g in near for o in g] + [deck])
    under = []
    for group in groups:
        group.sort(key=lambda d: (not d["roadway"], str(d["way"])))
        below = {str(t["id"]): t for d in group for t in d["below"]}
        under.append({"ways": sorted((d["way"] for d in group), key=str),
                      "name": next((names.get(str(d["way"])) for d in group if names.get(str(d["way"]))), None),
                      "kinds": sorted({KINDS[t["railway"]] for t in below.values()}),
                      "roads": [(d["line"], d["half"]) for d in group],
                      "deck": shapely.union_all([d["deck"] for d in group]),
                      "tracks": [(t["id"], t["line"]) for _, t in sorted(below.items())]})
    under.sort(key=lambda p: [str(w) for w in p["ways"]])
    on_top = []
    for track in lines["tracks"]:
        if track["bridge"]:
            over = sorted({names.get(str(r["id"])) or f"way {r['id']}" for r in lines["roads"]
                           if not r["bridge"] and r["highway"] in rp.ROAD_CLASSES and r["line"].intersects(track["line"])})
            on_top.append({"way": track["id"], "over": over})
    return {"under": under, "on_top": on_top}


# ---------------------------------------------------------------- the cut's own pixels


def picture_tiles(tiles: Path, meta: dict):
    """(folder of the top level's tiles, extension, tile size, overlap) of a cut, or None when the cut
    has no tiles on disk to read."""
    name = meta.get("dzi")
    dzi = tiles / name if name else None
    if dzi is None or not dzi.exists():
        return None
    text = dzi.read_text()
    fmt, size, overlap = (re.search(rf'{key}="(\w+)"', text) for key in ("Format", "TileSize", "Overlap"))
    files = tiles / f"{Path(name).stem}_files"
    levels = sorted(int(p.name) for p in files.iterdir() if p.name.isdigit()) if files.is_dir() else []
    if not (fmt and size and overlap and levels):
        return None
    return files / str(levels[-1]), fmt.group(1), int(size.group(1)), int(overlap.group(1))


def read_window(tiles: Path, meta: dict, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """The cut's own pixels: (h, w, 3) uint8 of its full-size level from x0, y0. ValueError when a tile
    the window needs is missing (a window on drawn ground has them all)."""
    from PIL import Image

    folder, ext, size, overlap = picture_tiles(tiles, meta)
    out = np.zeros((h, w, 3), np.uint8)
    for col in range(x0 // size, (x0 + w - 1) // size + 1):
        for row in range(y0 // size, (y0 + h - 1) // size + 1):
            path = folder / f"{col}_{row}.{ext}"
            if not path.exists():
                raise ValueError(f"{path} is missing: the cut's own picture cannot be read there")
            tile = np.asarray(Image.open(path).convert("RGB"))
            # a tile holds `overlap` px of its neighbours on every side that has one
            tile = tile[overlap if row else 0:, overlap if col else 0:][:size, :size]
            tx, ty = col * size, row * size
            ax, ay, bx, by = max(tx, x0), max(ty, y0), min(tx + tile.shape[1], x0 + w), min(ty + tile.shape[0], y0 + h)
            if bx > ax and by > ay:
                out[ay - y0:by - y0, ax - x0:bx - x0] = tile[ay - ty:by - ty, ax - tx:bx - tx]
    return out


def _burn(geom, x0: int, y0: int, w: int, h: int, width: int = 0) -> np.ndarray:
    """A shapely geometry in map px as a boolean window: polygons filled (their holes not), lines
    `width` px wide. A pixel is its centre: map px (i, j) is the point (i + 0.5, j + 0.5)."""
    from PIL import Image, ImageDraw

    img = Image.new("1", (w, h), 0)
    draw = ImageDraw.Draw(img)
    for part in getattr(geom, "geoms", [geom]):
        if part.is_empty:
            continue
        if part.geom_type == "Polygon":
            draw.polygon([(x - x0 - 0.5, y - y0 - 0.5) for x, y in part.exterior.coords], fill=1)
            for hole in part.interiors:
                draw.polygon([(x - x0 - 0.5, y - y0 - 0.5) for x, y in hole.coords], fill=0)
        elif part.geom_type == "LineString":
            draw.line([(x - x0 - 0.5, y - y0 - 0.5) for x, y in part.coords], fill=1, width=max(1, width))
    return np.asarray(img, bool)


def _grow(mask: np.ndarray, diagonal: bool = True) -> np.ndarray:
    """The mask and every pixel next to it (its eight neighbours, or its four)."""
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    if diagonal:
        out[1:, 1:] |= mask[:-1, :-1]
        out[1:, :-1] |= mask[:-1, 1:]
        out[:-1, 1:] |= mask[1:, :-1]
        out[:-1, :-1] |= mask[1:, 1:]
    return out


def _joined(seeds: np.ndarray, within: np.ndarray) -> np.ndarray:
    """The pixels of `within` joined to a seed, side to side (not across a corner)."""
    got = seeds & within
    while True:
        more = _grow(got, diagonal=False) & within
        if more.sum() == got.sum():
            return got
        got = more


def roadway(rgb: np.ndarray, seeds: np.ndarray, region: np.ndarray) -> np.ndarray:
    """The drawn roadway of a bridge in a window of the map: boolean, True = the roadway or its kerb.

    rgb     the map's own pixels, (h, w, 3)
    seeds   the pixels under the bridge's mapped centre line
    region  how far the roadway is followed (see the module's text)

    The road's grey is read under the seeds (the median of those that are a neutral grey at all); the
    roadway is every pixel of that grey joined to a seed inside the region; the kerb is what is lighter
    and warm within KERB_PX of the roadway. Gaps a pixel wide are closed. ValueError when the picture has
    no grey under the mapped line."""
    c = rgb.astype(np.int16)
    spread = c.max(axis=2) - c.min(axis=2)
    luma = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
    neutral = spread <= GREY_SPREAD
    under_line = seeds & neutral & region
    if not under_line.any():
        raise ValueError("no grey is drawn under the bridge's mapped line")
    road_luma = float(np.median(luma[under_line]))
    grey = neutral & (np.abs(luma - road_luma) <= GREY_LUMA)
    road = _joined(under_line & grey, grey & region)
    kerb = ((c[..., 0] - c[..., 2] >= KERB_WARM) & (c[..., 1] - c[..., 0] < 6) & (luma > road_luma)) & region
    cover = road.copy()
    for _ in range(KERB_PX):
        cover |= _grow(cover) & kerb
    # close what is a pixel wide between the roadway and its kerb (the drawing blends the two there), but
    # for what is plainly something else: a green, or darker than the road's grey
    green = (c[..., 1] - c[..., 0] >= 8) & (c[..., 1] - c[..., 2] >= 8)
    closed = ~_grow(~_grow(cover)) & ~green & (luma >= road_luma - GREY_LUMA)
    return (cover | closed) & region


def covers(meta: dict, tiles, cfgs, raw=None) -> list:
    """The covers of one cut: [{"name", "ways", "kinds", "box" [x0, y0, x1, y1] in map px (x1, y1 past
    the last pixel), "px" (pixels covered), "tracks" ([{"way", "px"}]: the length of each track's line
    under the cover), "origin" (x, y) and "mask" (boolean window at origin)}], by place.

    meta   the cut's map.json (its fit puts the mapped lines on the map)
    tiles  the cut's folder (output/media/tiles/<version>)
    cfgs   the configs of the areas the cut is made of

    ValueError, naming the bridge, when the picture does not show what the mapped data says: no grey
    under the bridge's line, no deck over a track, or a cover that runs on along a track; when the mapped
    data is not all there (places); and when two covers lie too near for the page (apart)."""
    import shapely
    from shapely.geometry import LineString, Point

    from .projection import local_frame
    from .viewer_geo import lonlat_to_px

    fit, width, height = meta["fit"], meta["width"], meta["height"]
    out = []
    for cfg in cfgs:
        frame = local_frame(cfg)

        def to_px(geom):
            def move(c):
                lon, lat = frame.to_wgs84(c[:, 0], c[:, 1])
                return np.column_stack(lonlat_to_px(fit, lon, lat))
            return shapely.transform(geom, move)

        for place in places(cfg, raw)["under"]:
            name = f"{place['name'] or 'a bridge'} (ways {', '.join(str(w) for w in place['ways'])})"
            deck = to_px(place["deck"])
            # how far the roadway is followed: along the bridge's line drawn on at both ends, as wide as
            # the deck is mapped and SIDE_M more; and within a sprite's reach of the tracks under it
            reach_m = REACH_PX * cfg["camera"]["meters_per_pixel"] / math.sin(math.radians(cfg["camera"]["elevation_deg"]))
            lanes = []
            for line, half in place["roads"]:
                (ax, ay), (bx, by) = line.coords[0], line.coords[-1]
                (a2x, a2y), (b2x, b2y) = line.coords[1], line.coords[-2]
                da, db = math.hypot(ax - a2x, ay - a2y), math.hypot(bx - b2x, by - b2y)
                longer = LineString([(ax + (ax - a2x) / da * reach_m, ay + (ay - a2y) / da * reach_m), *line.coords,
                                     (bx + (bx - b2x) / db * reach_m, by + (by - b2y) / db * reach_m)])
                lanes.append(longer.buffer(half + SIDE_M, cap_style="flat"))
            lane = to_px(shapely.union_all(lanes))
            below = [(way, to_px(line).intersection(lane)) for way, line in place["tracks"]]
            near = shapely.union_all([line.buffer(REACH_PX) for _, line in below]).intersection(lane)
            x0, y0, x1, y1 = (int(math.floor(v)) for v in near.bounds)
            x0, y0, x1, y1 = max(0, x0 - 2), max(0, y0 - 2), min(width, x1 + 3), min(height, y1 + 3)
            if x1 <= x0 or y1 <= y0:
                continue  # a bridge past the map's edge
            w, h = x1 - x0, y1 - y0
            try:
                rgb = read_window(Path(tiles), meta, x0, y0, w, h)
                seeds = np.zeros((h, w), bool)
                for line, _ in place["roads"][:1]:
                    seeds |= _burn(to_px(line), x0, y0, w, h, 1)
                mask = roadway(rgb, seeds, _burn(near, x0, y0, w, h))
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            # what the cover is for: every track under the deck must pass under the cover, and the cover
            # must end along the track before the side of where the roadway is looked for
            report, side = [], lane.boundary
            for way, line in below:
                parts = [g for g in getattr(line, "geoms", [line]) if g.geom_type == "LineString" and g.length > 0]
                steps = [part.interpolate(d) for part in parts for d in np.arange(0.0, part.length, 1.0)]
                on = [p for p in steps if 0 <= int(p.x) - x0 < w and 0 <= int(p.y) - y0 < h and mask[int(p.y) - y0, int(p.x) - x0]]
                if not [p for p in on if deck.contains(p)]:
                    raise ValueError(f"{name}: the picture shows no roadway over track way {way}, which the mapped "
                                     "data puts under the bridge")
                far = [p for p in on if side.distance(p) <= RUN_PX]
                if far:
                    raise ValueError(f"{name}: the roadway's grey runs on along track way {way} as far as it is "
                                     f"looked for (map px {far[0].x:.0f}, {far[0].y:.0f}): the picture does not end "
                                     "the deck there, and the cover cannot be told from it")
                report.append({"way": way, "px": len(on)})
            ys, xs = np.nonzero(mask)
            out.append({"name": place["name"], "ways": place["ways"], "kinds": place["kinds"],
                        "box": [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max()) + 1, int(y0 + ys.max()) + 1],
                        "px": int(mask.sum()), "tracks": report, "origin": (x0, y0), "mask": mask})
    apart(out)
    return out


def _meet(a, b, gap: int = 0) -> bool:
    """Whether two boxes [x0, y0, x1, y1] (x1, y1 past the last pixel) meet, or come within `gap` px."""
    return a[0] - gap < b[2] and b[0] - gap < a[2] and a[1] - gap < b[3] and b[1] - gap < a[3]


def said(place: dict) -> str:
    """A place in words: "South Orange Street (ways 190618093, 84679530)"."""
    ways = place.get("ways") if isinstance(place.get("ways"), list) else []
    return f"{place.get('name') or 'a bridge'} (ways {', '.join(str(w) for w in ways)})"


def apart(found: list) -> None:
    """ValueError when two covers that hide different kinds of vehicle lie nearer than APART_PX: the
    tiles hold one colour for all of them, and the page, which hides a place's kinds under whatever
    deck is drawn in and close around the place's box, would hide them under the other's deck too
    (a bus on a road's bridge, where the other place is a railway's bridge over the bus's street).
    Covers that hide the same kinds may lie as near as they like: either deck hides them."""
    for i, a in enumerate(found):
        for b in found[i + 1:]:
            if sorted(a["kinds"]) != sorted(b["kinds"]) and _meet(a["box"], b["box"], APART_PX):
                raise ValueError(f"{said(a)} hides {', '.join(a['kinds'])} and {said(b)} hides {', '.join(b['kinds'])}, "
                                 f"and their covers lie less than {APART_PX} px apart (map px {a['box']} and {b['box']}): "
                                 "the mask's tiles hold one colour for every place, and the page could not tell the "
                                 "two apart there (viewer/transit.js layersOf)")


def lost(before, found: list) -> list:
    """The places of `before` that `found` does not cover again. before: the "places" an earlier
    build wrote under "under" in its occlusion.json (anything else in it is passed over); found: this
    build's covers. A place is covered again when a cover's box meets its box and hides every kind it
    hid: the bridge's ways may be mapped anew and the cover may be read a little differently, but the
    roadway that hid a train must hide it still. What comes back is what a build that goes on would
    lose without a word: the page would draw those vehicles across the roadway again."""
    def box(place):
        b = place.get("box") if isinstance(place, dict) else None
        return b if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b) else None

    def again(old):
        kinds = old.get("kinds") if isinstance(old.get("kinds"), list) else []
        return any(set(kinds) <= set(new["kinds"]) and _meet(box(old), new["box"]) for new in found)

    return [old for old in (before if isinstance(before, list) else []) if box(old) and not again(old)]


# ---------------------------------------------------------------- into the tiles


def paint(files: Path, levels, tile: int, found: list) -> list:
    """The covers into the tiles of a mask pyramid (<files>/<level>/<col>_<row>.png, 1-bit, white = a
    building): a tile a cover falls on is written again with three colours, black, white and UNDER_RGB
    where a cover is and no building. At the full-size level a cover is its own pixels; a level below
    takes a pixel when at least half of the pixels it stands for are covered. Every other tile keeps its
    bytes. Returns the tiles written, as "<level>/<col>_<row>"."""
    from PIL import Image

    top, written = max(levels), []
    for level in sorted(levels):
        step = 2 ** (top - level)
        tiles = {}
        for cover in found:
            x0, y0 = cover["origin"]
            mask = cover["mask"]
            # on the level's lattice: pad to whole steps, then the share of each step x step block
            px0, py0 = x0 // step * step, y0 // step * step
            px1, py1 = -(-(x0 + mask.shape[1]) // step) * step, -(-(y0 + mask.shape[0]) // step) * step
            full = np.zeros((py1 - py0, px1 - px0), bool)
            full[y0 - py0:y0 - py0 + mask.shape[0], x0 - px0:x0 - px0 + mask.shape[1]] = mask
            small = full.reshape(full.shape[0] // step, step, full.shape[1] // step, step).mean(axis=(1, 3)) >= 0.5
            for y, x in zip(*np.nonzero(small)):
                lx, ly = px0 // step + int(x), py0 // step + int(y)
                tiles.setdefault((lx // tile, ly // tile), []).append((lx % tile, ly % tile))
        for (col, row), pixels in sorted(tiles.items()):
            path = files / str(level) / f"{col}_{row}.png"
            index = (np.asarray(Image.open(path).convert("L")) > 127).astype(np.uint8)
            xs, ys = np.array(pixels).T
            index[ys, xs] = np.where(index[ys, xs] == 1, 1, 2)
            img = Image.frombytes("P", (index.shape[1], index.shape[0]), index.tobytes())
            img.putpalette([0, 0, 0, 255, 255, 255, *UNDER_RGB, 0, 0, 0])
            img.save(path, format="PNG", bits=2, optimize=False, compress_level=9)
            written.append(f"{level}/{col}_{row}")
    return written
