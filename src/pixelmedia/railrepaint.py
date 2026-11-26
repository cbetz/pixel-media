"""Repaint on finished frames: a trolley's two rails where it runs in a street.

The render has the trolley's rails painted into the roadway (pixelmedia
.railpaint: in a roadway a tram track is its two rails alone, no bed). The
drawing made from it drew them along part of the street and stopped in
mid-street (Media, drawing 4 of Nov. 26, 2026: State Street's eastern
718 m carry the two rails, the western 405 m to the line's end are a plain
street; review of round T4). This module continues them on the finished
frames, as the water step repaints water: no model, no new drawing.
scripts/10c_repaint_rails.py runs it over a run's frames.

street_rails  where the rail paint lays a tram's rails in a roadway, as
              samples one map pixel apart along each rail.
judge         what each sample is in a window of the map: hidden in the
              render, drawn already, not on drawn roadway, or to paint.
repaint       the window with the rails painted where judge says so, and
              what was painted.

A rail is painted at a sample only where all of this holds:
- the rail paint lays a rail there and no bed (street_rails);
- the render the drawing was made from shows it: its pixels on the planned
  line are darker than the street on both sides of it by RENDER_CONTRAST
  and no colour (RENDER_CHROMA), no building mask lies there and no
  rendered canopy (`keep_out`). Behind a roof or a tree the render shows
  no rail, and none is painted;
- the drawing shows roadway there: the rail's own pixel, and every pixel
  the paint touches, is a flat grey (roadway: ROAD_LUMA, ROAD_CHROMA,
  ROAD_FLAT, ROAD_ALIKE). A drawn building, tree, outline, kerb, car or
  marking is none of that and is never painted over;
- the drawing does not show the rail already (DRAWN_CONTRAST, measured as
  the review of round T4 measured a drawn rail): where the model drew its
  rails nothing changes;
- and the stretch is long enough to read as a rail (MIN_RUN_PX).

What is painted is what the model drew further east, measured there (the
model's rails in frame_06_04, frame_06_03, frame_07_03 and the east of
frame_05_04): each rail a row of dark dots 2 px across, 4 px apart along
the track, on a faint dark line; between the two rails the street a little
lighter and warmer. The dots are laid out by how far along the route they
lie, in map pixels from the route's start, so the two rails' dots lie
abreast and the rows go on across a frame border as if there were none.
"""

from __future__ import annotations

import numpy as np

from . import railpaint

# ---------------------------------------------------------------- the plan

# Along a route a sample is taken every STEP_M on the ground before the
# rails are laid out in map pixels (a map pixel is 0.29 m and more)
STEP_M = 0.05
# The direction of a route at a point: over this far to each side of it
DIRECTION_M = 0.5


def street_rails(tracks, roads, to_px, *, kinds=("tram",), **sizes) -> list:
    """The rails of the tracks of `kinds` where they run in a roadway, in
    map pixels: [{"route", "s", "m", "x", "y", "road"}], one entry for
    each stretch of a route with a rail in a roadway.

    tracks, roads  as railpaint.layout takes them (railpaint.area_lines'
                   "tracks" and "roads"), in local meters
    to_px          (east, north) arrays in local meters -> (x, y) arrays in
                   map pixels (the camera's screen pixels less the mosaic's
                   corner)
    kinds          the "railway" values of the tracks whose rails are
                   wanted: a tram's, as the rail paint tells them
    sizes          railpaint.layout's keywords, when an area's config gives
                   the rail paint other sizes than its own

    "route" numbers the routes of `kinds` (the longest first). The samples
    lie one pixel apart along the route's own line: "s" says how far along
    it each lies, in pixels from the route's start, "m" the same in meters.
    "x" and "y" are (2, n): the centre line of the rail to the left of the
    route's direction (row 0) and of the one to its right (row 1), each
    half the gauge beside the route; "road" (2, n) says which of them is
    in a roadway at the sample. The two rails share "s", and it does not
    depend on the frames: what is laid out by it lines up from rail to
    rail and across frame borders.

    Where a roadway is, is the rail paint's answer and not a rule of this
    module: a rail is in a roadway where railpaint.layout lays a rail and
    no bed under it ("rails" less "bed"; under a road's bridge it lays no
    rail at all). The routes are the ones layout lays its rails along (the
    ways of one gauge that meet end to end joined, the corners rounded)."""
    import shapely

    shapes = railpaint.layout(tracks, roads, **sizes)
    bare = shapes["rails"].difference(shapes["bed"])  # rails painted with no bed under them
    if bare.is_empty:
        return []
    shapely.prepare(bare)
    tram = float(sizes.get("tram_gauge_m", railpaint.TRAM_GAUGE_M))
    other = float(sizes.get("gauge_m", railpaint.GAUGE_M))
    by_gauge = {}
    for track in tracks:  # as layout groups them: the ways of one gauge are joined into routes
        if track["line"] is not None and not track["line"].is_empty and track.get("railway") in kinds:
            by_gauge.setdefault(tram if track.get("railway") == "tram" else other, []).append(track)
    routes = [(gauge, railpaint._rounded(line)) for gauge, of in by_gauge.items()
              for line in railpaint._routes([t["line"] for t in of], [t.get("track") for t in of])]
    routes.sort(key=lambda route: (-route[1].length, route[1].bounds, route[0]))
    out = []
    for number, (gauge, line) in enumerate(routes):
        total = float(line.length)
        at = np.linspace(0.0, total, max(int(np.ceil(total / STEP_M)), 1) + 1)
        here = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
        back = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(at - DIRECTION_M, 0.0)))
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(at + DIRECTION_M, total)))
        along = ahead - back
        along /= np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-9)[:, None]
        left = np.column_stack([-along[:, 1], along[:, 0]])
        cx, cy = (np.asarray(v, float) for v in to_px(here[:, 0], here[:, 1]))
        far = np.r_[0.0, np.cumsum(np.hypot(np.diff(cx), np.diff(cy)))]  # pixels along the route's own line
        if far[-1] < 1.0:
            continue
        s = np.arange(int(far[-1])) + 0.5
        nearest = np.clip(np.searchsorted(far, s), 0, len(far) - 1)
        x, y, road = [], [], []
        for side in (1.0, -1.0):
            rail = here + side * (gauge / 2.0) * left
            rx, ry = (np.asarray(v, float) for v in to_px(rail[:, 0], rail[:, 1]))
            x.append(np.interp(s, far, rx))
            y.append(np.interp(s, far, ry))
            road.append(shapely.contains(bare, shapely.points(rail))[nearest])
        x, y, road, m = np.array(x), np.array(y), np.array(road), np.interp(s, far, at)
        edges = np.flatnonzero(np.diff(np.r_[False, road.any(axis=0), False].astype(np.int8)))
        for a, b in zip(edges[::2], edges[1::2]):
            out.append({"route": number, "s": s[a:b], "m": m[a:b], "x": x[:, a:b], "y": y[:, a:b], "road": road[:, a:b]})
    return out


# ---------------------------------------------------------------- the tests
#
# Levels are of luma (0.299 R + 0.587 G + 0.114 B), 0 to 255; a colour's
# chroma here is its largest channel less its smallest.

# The render shows a rail where its pixel on the planned line is this much
# darker than the street 3 px outside the track and than the street midway
# between the two rails (the painted rail is 52 in Media's renders, the
# street beside it 123 to 150, between the rails 134 to 144; the review of
# round T4 took 20 for a rail), and is no colour (the rail 8 to 13; a
# canopy's green 40 and more). Both as most of the RENDER_VOTE samples
# round one say: a speck is no rail, a speck's gap no gap
RENDER_CONTRAST = 20.0
RENDER_CHROMA = 30.0
RENDER_OUTSIDE_PX = 3.0
RENDER_VOTE = 9
# The drawing shows a rail already where, averaged over DRAWN_ALONG px
# along the track, its darkest pixel within DRAWN_REACH_PX of the planned
# line is this much darker than the lightest within DRAWN_BESIDE_PX on
# either side of that pixel. The review of round T4 counted a rail from 20
# levels on (9 px along, 1.5 px reach, 3 px beside); here 12 are enough to
# keep the paint off: a faint rail of the model's is left as it is
DRAWN_CONTRAST = 12.0
DRAWN_ALONG = 9
DRAWN_REACH_PX = 1.5
DRAWN_BESIDE_PX = 3.0
# Roadway in the drawing: a grey of these levels with no more chroma than
# this (the model's asphalt in State Street: 133 to 138, chroma 1 to 3, in
# the west; 119 to 135 in the east; a kerb or a pavement is 180 and more,
# an outline under 60, a canopy's green has a chroma of 60 and more), and
# flat: ROAD_ALIKE of the nine pixels of the square round it, itself among
# them, are within ROAD_FLAT levels of it. The soft edge of whatever is
# drawn beside the roadway is a grey of the roadway's levels too, but one
# pixel wide: three of the nine are like it, and it is no roadway; the
# street's own pixel beside it has six, and is
ROAD_LUMA = (105.0, 165.0)
ROAD_CHROMA = 14.0
ROAD_FLAT = 8.0
ROAD_ALIKE = 5
# A stretch of rail to paint that is shorter than this, three dots' length,
# is left out: a dot or two between a roof and a tree is no rail
MIN_RUN_PX = 12

# What a sample of a planned rail is (judge)
OFF = -1       # not in a roadway, or not in the window, or in no kept frame
HIDDEN = 0     # the render shows no rail there (a roof, a tree in front, or a mask)
DRAWN = 1      # the drawing shows the rail already
NOT_ROAD = 2   # the drawing shows no roadway there
SHORT = 3      # all tests passed, but the stretch is too short to paint
PAINT = 4
STATES = {OFF: "off", HIDDEN: "hidden in the render", DRAWN: "drawn already", NOT_ROAD: "no roadway in the drawing",
          SHORT: "too short a stretch", PAINT: "painted"}


def luma(rgb) -> np.ndarray:
    """The luma of (..., 3) colours, float32."""
    a = np.asarray(rgb, np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def chroma(rgb) -> np.ndarray:
    """A colour's largest channel less its smallest, of (..., 3), float32."""
    a = np.asarray(rgb, np.float32)
    return a.max(axis=-1) - a.min(axis=-1)


def roadway(drawing: np.ndarray) -> np.ndarray:
    """bool (h, w): which pixels of a drawing are roadway by their look: a
    flat grey (ROAD_LUMA, ROAD_CHROMA, and ROAD_ALIKE of the nine pixels
    of the square round the pixel within ROAD_FLAT levels of it; beyond
    the picture's rim its own pixels repeat)."""
    level = luma(drawing)
    grey = (level >= ROAD_LUMA[0]) & (level <= ROAD_LUMA[1]) & (chroma(drawing) <= ROAD_CHROMA)
    h, w = level.shape
    around = np.pad(level, 1, mode="edge")
    alike = np.zeros((h, w), np.int8)
    for dy in range(3):
        for dx in range(3):
            alike += np.abs(around[dy:dy + h, dx:dx + w] - level) <= ROAD_FLAT
    return grey & (alike >= ROAD_ALIKE)


def _at(image: np.ndarray, x, y, origin):
    """(values, inside): the pixels of a window at map coordinates (the
    pixel a point lies in; the window's top-left pixel is `origin`), and
    which of the points lie in the window (the others get its rim)."""
    h, w = image.shape[:2]
    ix = np.floor(np.asarray(x, float)).astype(np.int64) - int(origin[0])
    iy = np.floor(np.asarray(y, float)).astype(np.int64) - int(origin[1])
    inside = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
    return image[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)], inside


def _box_along(a: np.ndarray, k: int) -> np.ndarray:
    """The mean over k samples along the last axis (the ends repeat)."""
    r = k // 2
    c = np.cumsum(np.pad(a, [(0, 0)] * (a.ndim - 1) + [(r + 1, r)], mode="edge"), axis=-1, dtype=np.float64)
    return ((c[..., k:] - c[..., :-k]) / k).astype(np.float32)


def _vote(flags: np.ndarray, k: int) -> np.ndarray:
    """What most of the k samples round each one say (the ends repeat)."""
    return _box_along(flags.astype(np.float32), k) > 0.5


def _runs(flags: np.ndarray) -> list:
    """[(from, to)] of the unbroken runs of True, `to` past the last."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def judge(stretch: dict, render: np.ndarray, drawing: np.ndarray, keep_out: np.ndarray, shown: np.ndarray | None = None,
          origin=(0, 0)) -> np.ndarray:
    """(2, n) int8: what each sample of a stretch's two rails is (OFF,
    HIDDEN, DRAWN, NOT_ROAD, SHORT or PAINT; the rules are in the module's
    text).

    stretch   one of street_rails' entries
    render    (h, w, 3) uint8: the render the drawing was made from, a
              window of the map whose top-left pixel is `origin`
    drawing   (h, w, 3) uint8: the same window of the finished frames
    keep_out  (h, w) bool: where nothing is painted whatever the pictures
              show: the scene's building masks (grown) and its rendered
              canopies
    shown     (h, w) bool: the pixels of the window that lie in a kept
              frame (None: all)

    A sample's state reads the pictures within 8 px of it, and how long
    the stretch of samples to paint is that it lies in: a window that
    holds the samples and that much round them, and cuts no such stretch
    short, gives the states any larger window would (the script judges a
    stretch whole, in one window)."""
    x, y, on = stretch["x"], stretch["y"], stretch["road"]
    n = x.shape[1]
    out = np.full((2, n), OFF, np.int8)
    if n == 0:
        return out
    road = roadway(drawing)
    for r in (0, 1):
        px, py = x[r], y[r]
        ux, uy = x[1 - r] - px, y[1 - r] - py  # across the track, towards the other rail
        half = np.maximum(np.hypot(ux, uy), 1e-9) / 2.0
        ux, uy = ux / (2.0 * half), uy / (2.0 * half)
        _, inside = _at(render, px, py, origin)
        there = on[r] & inside
        if shown is not None:
            there &= _at(shown, px, py, origin)[0]
        if not there.any():
            continue
        # the render: the rail's pixel against the street outside the track and between the rails
        rail = _at(render, px, py, origin)[0]
        beside = [luma(_at(render, px + d * ux, py + d * uy, origin)[0]) for d in (-RENDER_OUTSIDE_PX, half)]
        dark = (np.minimum(*beside) - luma(rail) >= RENDER_CONTRAST) & (chroma(rail) <= RENDER_CHROMA)
        seen = _vote(dark, RENDER_VOTE) & ~_at(keep_out, px, py, origin)[0]
        # the drawing: a rail there already?
        reach = np.arange(-DRAWN_REACH_PX, DRAWN_REACH_PX + 0.01, 0.5)
        offsets = np.arange(-DRAWN_REACH_PX - DRAWN_BESIDE_PX, DRAWN_REACH_PX + DRAWN_BESIDE_PX + 0.01, 0.5)
        level = _box_along(np.stack([luma(_at(drawing, px + d * ux, py + d * uy, origin)[0]) for d in offsets]), DRAWN_ALONG)
        first = int(round(DRAWN_BESIDE_PX / 0.5))  # the row of the offset -DRAWN_REACH_PX
        j = first + np.argmin(level[first:first + len(reach)], axis=0)
        wide, cols = int(round(DRAWN_BESIDE_PX / 0.5)), np.arange(n)
        outside = np.max(np.stack([level[j - k, cols] for k in range(2, wide + 1)]), axis=0)
        between = np.max(np.stack([level[j + k, cols] for k in range(2, wide + 1)]), axis=0)
        drawn = np.minimum(outside, between) - level[j, cols] >= DRAWN_CONTRAST
        # the drawing: roadway at the rail's own pixel (what a dot touches beside it is judged dot by dot)
        clear = _at(road, px, py, origin)[0]
        state = np.where(~seen, HIDDEN, np.where(drawn, DRAWN, np.where(~clear, NOT_ROAD, PAINT))).astype(np.int8)
        state[~there] = OFF
        for a, b in _runs(state == PAINT):
            if b - a < MIN_RUN_PX:
                state[a:b] = SHORT
        out[r] = state
    return out


# ---------------------------------------------------------------- the paint
#
# The model's rails in State Street, east of where they stop (Media, drawing
# 4; 2,101 samples of each rail): a row of dots, each about 2 px across and
# near black at its core (the darkest three tenths of a rail's pixels:
# 28/27/20), 4 px from one to the next along the track (the rail's levels
# repeat after 4 px and are opposed after 2 and 6), the pixels between two
# dots darker than the street (85 to 120 against 129); between the rails a
# strip 3.5 px wide, lighter and warmer than the street (151/147/139
# against 130/129/128).

DOT_PITCH_PX = 4.0
DOT_PX = 2.0
DOT_RGB = (28, 27, 20)
# A dot is painted on the roadway pixels it covers, and only when they are this much of it: beside a
# kerb or an outline a dot loses its rim, and a sliver of a dot is no dot
DOT_MIN_COVER = 0.6
# The faint line the dots lie on: the pixels on the rail's line, this much
# of the way from the street's colour to the dots'
LINE_STRENGTH = 0.22
# Between the rails, where both are painted: this much of the way to BAND_RGB
BAND_RGB = (151, 147, 139)
BAND_STRENGTH = 1.0
BAND_INSET_PX = 1.0
# The ways to paint, by what is laid down: the dots alone; the dots on
# their faint line; and those with the strip between the rails
WAYS = {"dots": (), "line": ("line",), "band": ("line", "band")}
WAY = "band"


def _cover(centre: float, size: float, lo: np.ndarray) -> np.ndarray:
    """How much of each pixel [lo, lo + 1) a stroke `size` wide round
    `centre` covers along one axis, 0 to 1."""
    return np.clip(np.minimum(lo + 1.0, centre + size / 2.0) - np.maximum(lo, centre - size / 2.0), 0.0, 1.0)


def repaint(stretch: dict, render: np.ndarray, drawing: np.ndarray, keep_out: np.ndarray,
            shown: np.ndarray | None = None, origin=(0, 0), way: str = WAY):
    """(window, states, report): a window of the finished frames with a
    stretch's rails painted where judge says so.

    stretch, render, drawing, keep_out, shown, origin   as judge takes them
    way       one of WAYS: what is laid down

    The window comes back as a copy (`drawing` itself when nothing is
    painted). No pixel changes but roadway pixels of the drawing (roadway)
    off `keep_out` and inside `shown`, within 2 px of a rail that judge
    gives PAINT or, for the strip, between two such rails. states is
    judge's. report: {"painted": [one entry for each painted stretch of
    one rail: "rail" (0 left, 1 right), "from" and "to" (sample numbers of
    the stretch, `to` past the last), "px", "dots"], "pixels" (changed),
    "dot_px", "line_px", "band_px" (of those: under a dot, on the faint
    line between two dots, on the strip between the rails)}.

    A pixel's new colour depends on its place on the map, on its own
    colour in the drawing and on the states of the samples near it: the
    same pixel comes out the same from any window that holds it and
    judge's 8 px round the samples that touch it."""
    if way not in WAYS:
        raise ValueError(f"way must be one of {', '.join(WAYS)}, not {way!r}")
    states = judge(stretch, render, drawing, keep_out, shown, origin)
    report = {"painted": [], "pixels": 0, "band_px": 0, "line_px": 0, "dot_px": 0}
    paint = states == PAINT
    if not paint.any():
        return drawing, states, report
    h, w = drawing.shape[:2]
    x, y, s = stretch["x"], stretch["y"], stretch["s"]
    n = len(s)
    free = roadway(drawing) & ~np.asarray(keep_out, bool)
    if shown is not None:
        free &= np.asarray(shown, bool)
    band = np.zeros((h, w), np.float32)   # how far each pixel goes towards BAND_RGB
    line = np.zeros((h, w), np.float32)   # ... and then towards DOT_RGB: the faint line
    dark = np.zeros((h, w), np.float32)   # ... and the dots on it
    ox, oy = int(origin[0]), int(origin[1])

    def put(layer, px, py, value):
        """layer = max(layer, value) at map pixels (float arrays), inside the window."""
        ix, iy = np.floor(px).astype(np.int64) - ox, np.floor(py).astype(np.int64) - oy
        ok = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
        np.maximum.at(layer, (iy[ok], ix[ok]), np.broadcast_to(np.asarray(value, np.float32), ix.shape)[ok])

    if "band" in WAYS[way]:
        # at every half pixel along the track where both rails are painted, at every half pixel across it from
        # BAND_INSET_PX inside the one rail to as far inside the other: no pixel between them is passed over
        half = np.arange(2 * n - 1) / 2.0
        lower, upper = np.floor(half).astype(np.int64), np.ceil(half).astype(np.int64)
        both = (paint[0] & paint[1])[lower] & (paint[0] & paint[1])[upper]
        if both.any():
            ax, ay, bx, by = (np.interp(half, np.arange(n), v)[both] for v in (x[0], y[0], x[1], y[1]))
            gap = np.hypot(bx - ax, by - ay)
            for t in np.arange(BAND_INSET_PX, float(gap.max()) - BAND_INSET_PX + 0.01, 0.5):
                keep = t <= gap - BAND_INSET_PX
                f = (t / gap)[keep]
                put(band, ax[keep] + f * (bx - ax)[keep], ay[keep] + f * (by - ay)[keep], BAND_STRENGTH)
    for r in (0, 1):
        for a, b in _runs(paint[r]):
            if "line" in WAYS[way]:
                put(line, x[r][a:b], y[r][a:b], LINE_STRENGTH)
            # the dots whose middle lies on this stretch: at whole pitches from the route's start
            first = int(np.ceil(s[a] / DOT_PITCH_PX))
            last = int(np.floor(s[b - 1] / DOT_PITCH_PX))
            dots = 0
            for k in range(first, last + 1):
                at = k * DOT_PITCH_PX
                cx, cy = float(np.interp(at, s, x[r])), float(np.interp(at, s, y[r]))
                lx = np.arange(int(np.floor(cx - DOT_PX / 2.0)), int(np.floor(cx + DOT_PX / 2.0)) + 1)
                ly = np.arange(int(np.floor(cy - DOT_PX / 2.0)), int(np.floor(cy + DOT_PX / 2.0)) + 1)
                cover = np.outer(_cover(cy, DOT_PX, ly.astype(float)), _cover(cx, DOT_PX, lx.astype(float)))
                gx, gy = np.meshgrid(lx - ox, ly - oy)
                ok = (gx >= 0) & (gy >= 0) & (gx < w) & (gy < h)
                ok[ok] = free[gy[ok], gx[ok]]
                if cover[ok].sum() < DOT_MIN_COVER * cover.sum():
                    continue  # most of a dot lies on roadway, or the dot is not there
                np.maximum.at(dark, (gy[ok], gx[ok]), cover[ok].astype(np.float32))
                dots += 1
            report["painted"].append({"rail": r, "from": int(a), "to": int(b), "px": int(b - a), "dots": dots})
    band, line, dark = band * free, line * free, dark * free
    old = drawing.astype(np.float32)
    new = old + band[..., None] * (np.asarray(BAND_RGB, np.float32) - old)
    new = new + np.maximum(line, dark)[..., None] * (np.asarray(DOT_RGB, np.float32) - new)
    new = np.clip(np.rint(new), 0, 255).astype(np.uint8)
    changed = (new != drawing).any(axis=2)
    if not changed.any():
        return drawing, states, report
    report["pixels"] = int(changed.sum())
    report["dot_px"] = int((changed & (dark > 0)).sum())
    report["line_px"] = int((changed & (line > 0) & (dark <= 0)).sum())
    report["band_px"] = int((changed & (band > 0) & (line <= 0) & (dark <= 0)).sum())
    return new, states, report
