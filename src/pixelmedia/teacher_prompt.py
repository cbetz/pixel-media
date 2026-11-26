"""The water sentence of a teacher prompt, from the water an area's render shows.

scripts/07_redraw.py puts one sentence of ground truth about water into the
prompt of every frame (pixelmedia.water.water_sentence, tiny.london's
trick). The share that sentence is built from has to be the water one can
see in the frame's render. Which shapes show it is a matter of the area:

- "river": the fetched water layer, data/raw/<area>_water.geojson, as
  pixelmedia.water reads it. Every area without "water_paint" in its config,
  which is every area of the parent project: the shapes, the share and the
  sentence are pixelmedia.water's own, called here and not copied, so such
  an area gets the sentence it always got.
- "bodies": an area whose scene build paints the open water it confirmed
  into the ground photo ("water_paint": Media). Its render shows water
  where the build's bodies lie (data/processed/<area>_water_bodies.geojson,
  the very shapes that were painted: a pond, a pool, clarifier tanks, the
  open reaches of a creek) and no tree crown of the scene stands over them,
  and nowhere else. The fetched layer is the land cover's guess for such an
  area: the build confirmed about half of Media's, and the rest is a creek
  under trees, which the render shows as woods. Read alone it put every
  frame of Media under 1 %, so all 28 prompts said "none" while six frames
  show water (Nov. 25, 2026).

No colour is read: the shapes are the build's, the crowns the scene's (the
discs the water repaint takes for them, pixelmedia.waterpaint.tree_discs).
What the shapes leave out is a building that stands in front of water; in
Media's 28 frames no building does (the build keeps water off the plans).

Measured on Media's frames against the render's own painted water inside
the shapes: frame_03_05 (the pond) 1.19 % here and 1.10 % painted,
frame_03_04 (the pool, a brook) 0.80 % and 0.57 %, frame_05_06 (two tanks,
a creek) 0.72 % and 0.52 %; without the crowns the shapes gave 1.61 %,
0.83 % and 1.47 %. The paint fades towards a body's edge, so the painted
count is the lower of the two.

This module holds the code and not pixelmedia.water or
pixelmedia.waterpaint: the scene build keeps waterpaint's code in the cache
keys of three steps, and a rule added there would cost the area a cold
build of its ground photo.
"""

from __future__ import annotations

import json

import numpy as np

from . import sources, water, waterpaint
from .scenes import scene_paths
from .water import water_share  # noqa: F401  (the share of a view: the parent's own function, for either kind)

RIVER = "river"
BODIES = "bodies"

# An area of bodies is told of water from this share of the view on: 0.01 %,
# about 100 px of a 1,024 px picture, a patch 10 px square. Under it the view
# holds a sliver at its edge or a glimpse between two crowns, and the
# sentence says "none", as it does for a river under 1 %. The floor was
# 0.02 % (the size from which the water repaint takes a polygon for a body
# of its own, waterpaint.BODY_MIN_SAMPLES px) until Nov. 26, 2026: Media's
# frame_02_03 shows a small blue pool of which 0.018 % of the frame lies
# open, and was told that nothing in it is water. At 0.01 % it is told of
# the pool, and no other of Media's 28 frames gets another sentence.
SMALL_WATER_FLOOR = 0.0001

CROWN_SEGMENTS = 16  # per quarter circle: such a polygon has 0.998 of its disc's area


def water_kind(cfg: dict) -> str:
    """BODIES for an area whose build paints its confirmed water into the
    ground photo ("water_paint" in the config, true or an object of
    options), RIVER for every other area."""
    return BODIES if cfg.get("water_paint") else RIVER


def scene_crowns(cfg: dict, cam) -> np.ndarray:
    """The tree crowns the area's scene draws, as discs in screen px: rows
    of (x, y, radius), placed as the water repaint places them
    (waterpaint.tree_discs: the renderer draws a ball of the tree's radius
    1.5 + 1.1 r m above its foot). The scene files (pixelmedia.scenes names
    them) are read under data/processed beside sources.RAW as it is when
    this is called, as the water-bodies file is
    (waterpaint.water_bodies_path); a tree two render tiles share is taken
    once."""
    root = sources.RAW.parent.parent
    seen, trees = set(), []
    for rel in scene_paths(cfg):
        path = root / rel
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: the water sentence of {cfg['name']} needs the scene's trees "
                                    "(run scripts/05_build_scene.py)")
        for t in json.loads(path.read_text()).get("trees") or []:
            key = tuple(t)
            if key not in seen:
                seen.add(key)
                trees.append(t)
    return np.asarray(waterpaint.tree_discs(trees, cam, 0.0, 0.0), float).reshape(-1, 3)


def uncovered(shapes, discs):
    """`shapes` (one geometry, screen px) without what the discs (rows of
    x, y, radius) cover: the water no crown stands over."""
    import shapely

    discs = np.asarray(discs, float).reshape(-1, 3)
    if shapes.is_empty or not len(discs):
        return shapes
    x0, y0, x1, y1 = shapes.bounds
    x, y, r = discs.T
    near = (x + r > x0) & (x - r < x1) & (y + r > y0) & (y - r < y1)
    if not near.any():
        return shapes
    points = shapely.points(x[near], y[near])
    touching = shapely.distance(points, shapes) < r[near]
    if not touching.any():
        return shapes
    crowns = shapely.union_all(shapely.buffer(points[touching], r[near][touching], quad_segs=CROWN_SEGMENTS))
    return shapes.difference(crowns)


def water_shapes(cfg: dict, frame, cam):
    """(shapes, kind): the water the area's render shows, as one geometry in
    screen px, and the kind of the area (water_kind). The share of a view is
    water_share(shapes, x0, y0, size), for either kind.

    RIVER: pixelmedia.water.water_screen_geometry, as before. BODIES: the
    scene build's water bodies without the crowns the scene draws over
    them; FileNotFoundError when the build has not written them (a sentence
    that said "none" for want of the file would be the mistake this module
    is here to end)."""
    if water_kind(cfg) == RIVER:
        return water.water_screen_geometry(cfg, frame, cam), RIVER
    path = waterpaint.water_bodies_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f'{path} is missing: {cfg["name"]} paints its water ("water_paint"), and the '
                                "water sentence reads the bodies the scene build writes there "
                                "(run scripts/05_build_scene.py)")
    bodies = waterpaint.water_bodies_geometry(cfg, frame, cam, 0.0, 0.0)
    return uncovered(bodies, scene_crowns(cfg, cam)), BODIES


def water_source(cfg: dict) -> str:
    """One line for a person: which shapes the area's water sentence reads."""
    if water_kind(cfg) == RIVER:
        return f"the fetched water layer (data/raw/{cfg['name']}_water.geojson)"
    return (f"the water bodies the scene build painted (data/processed/{waterpaint.water_bodies_path(cfg).name}) "
            "without the tree crowns the scene draws over them")


def water_sentence(share: float, kind: str = RIVER) -> str:
    """The sentence of ground truth for a view that is `share` water.

    RIVER: pixelmedia.water.water_sentence, word for word.

    BODIES: a pond is no river, and a model told of a river looks for one
    (a road is long and grey). The parent's steps do not suit small water
    either: its river filled a good part of a view or lay outside it, so
    "none" under 1 % lost at most a sliver at a corner; a pool that fills
    0.8 % of a view is a whole thing, and "nothing in this view is water"
    would have it drawn as something else. So, in the parent's wording:
    - under SMALL_WATER_FLOOR: the parent's "none", word for word;
    - from there to under 1 % (water.WATER_THRESHOLD): "less than 1%";
    - from 1 % on: "about N%", N rounded as the parent rounds it.
    Both steps keep the parent's two instructions and end with its "none"
    turned to what else is in the view: 99 % of such a view is lawn, wood
    and paving, and the sentence is there to stop lawns being painted as
    ponds."""
    if kind == RIVER:
        return water.water_sentence(share)
    if kind != BODIES:
        raise ValueError(f"the kind of an area's water is {RIVER!r} or {BODIES!r}, not {kind!r}")
    if share < SMALL_WATER_FLOOR:
        return water.water_sentence(0.0)
    if share < water.WATER_THRESHOLD:
        amount, what = "less than 1%", "a small pond, pool or stream"
    else:
        amount, what = f"about {round(share * 100)}%", "a pond, a pool or a stream"
    return (
        f"WATER IN THIS VIEW: {amount} of the image is water: {what}. Draw it as "
        "calm water in one consistent water colour, exactly where the render shows it. "
        "Put nothing on the water that the render does not show there. "
        "Nothing else in this view is water, so nothing else uses the water colour."
    )
