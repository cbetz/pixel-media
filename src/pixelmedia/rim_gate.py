"""Rim against middle: does a joint drawing read the ground at the rim of the
map as it reads it in the middle?

Media's second drawing (layout "inside") is redrawn throughout and shows no
line of the machinery, and still its rim is not its middle: pale roofs come
out dark, cars are lost, and on some sides pavement is read as lawn (round
D1, cause-check, whose gate.py this module holds). The first drawing hides
the question behind another fault: black in its windows held the rim near the
render. Four numbers, from the drawing and its renders alone:

  still render       share of the rim's 16 px blocks within 4 levels of the
                     render. Read it first: a rim held near the render passes
                     the other three (the first drawing: 11.6 %).
  pale drawn dark    share of the render's pale pixels (roofs, concrete)
                     drawn dark, in the rim; and on how many open sides it is
                     over 4 %. It rests on few objects (one roof is 2.7 of the
                     second drawing's 9.3 points), which is why the sides are
                     counted beside the share.
  lawn on pavement   share of the render's neutral gray drawn green, over what
                     the same drawing's control frames do with the same kind
                     of ground (15 kinds: how green and how gray the render is
                     within 136 px). The number is this in the rim over the
                     same in the band, the rim frames' own ground further in.
                     With it, how many open sides lie 0.25 or more above the
                     highest of the control frames' own edge strips: pooled
                     shares hide raised sides. That count is a reason to look
                     from five control frames on (SIDES_MIN_CONTROL_FRAMES).
  small things kept  cars and the like (small_things): the share the drawing
                     still shows in the rim over the share in the inner zone.
                     The weakest of the four: one standard error is about
                     0.06, and the finder sees lone blobs, not cars in rows.

Zones, from the lattice alone (which cells hold a frame):
  control  the frames whose eight neighbours all hold a frame: the same
           windows draw them in every layout
  rim      the other frames within 384 px of a point without a frame (448 px
           for small things)
  band     the other frames 768 to 1,024 px from such a point
  inner    the other frames from 768 px on
The distances, and the least ground a strip or a kind must hold, are those of
1,024 px frames, the sampler's window. They shrink with the frame, so that a
made-up lattice of small frames is cut and counted the same way.

The limits (LIMITS) come from Media's two paid drawings, both by the plain
model without a style file: a reason to look, not a verdict. The two ratios
hold the rim against the same drawing's middle, so a model or a style that
reads all ground another way moves both sides of them. Pale drawn dark is a
share, so its limits are held against the control frames as well (see
PALE_OVER_CONTROL): the same fault in the middle is no fault of the rim.
Still render stands alone: a held rim is no reading at all. Every colour
bound here was set on those two drawings, so the control frames' own numbers
come with the four. Outside CONTROL_RANGES the comparison with the paid
drawings is off, and a fault that is everywhere shows there and nowhere else.

For a drawing made with a style file, look again at the bounds that read the
drawing's colours (DRAWING_RULES): green is G over R and over B by more than
25 levels, dark is luma under 100, a small thing is kept from 30 levels off
its ground, a block is still render within 4 levels. A style that paints
lawns olive, shadows lighter or small things fainter moves what they count.
Neutral gray and pale are read in the render (RENDER_RULES) and move with
the renders alone. "shares" in rim_against_middle()'s answer holds the raw
shares and px behind every ratio, so that a reader can judge without the
limits.

Where a share would be divided by nought there is no ratio, and that must not
read as a quiet rim. Control frames that draw none of their gray green give
nothing to expect: the rim's own share of gray drawn green is then held
against the top of the control frames' range in the paid drawings (LAWN_TOP,
4.6 %), and so is each open side's; at or under it lawn on pavement stays
"not measured". A band that draws none of its gray green is under any green
of the rim's.

What the numbers cannot see: a fault that is the same in rim and middle (the
control frames' own numbers are there for that); ground of a kind the control
frames do not hold, which is expected to stay gray and so makes the rim look
raised ("rim_gray_unmatched"; 0 % in Media, where 1.2 % takes a pooled rate);
and chance: single lots flip between two drawings of one layout, so a side
under 0.25 above the bar is not counted (SIDE_MARGIN), and small things that
differ by under 0.1 say nothing.

Everything takes arrays (tests/test_rim_gate.py); scripts/15b_first_look.py
reads the frames and prints the section.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CELL_PX = 8  # every count is kept by 8 px cell, a latent cell of the sampler
FRAME_PX = 1024  # the frames the distances and least counts below are given for
RIM_PX = 384
# Small things are few, so their rim is a little wider (342 of them in Media's)
RIM_THINGS_PX = 448
INNER_PX = 768
BAND_PX = (768, 1024)
# Lawn on pavement in the outermost strip over the next one: the second drawing's outer 64 px stand out (1.21)
FRINGE_PX = 64
NEXT_PX = 256
SIDES = {"L": (-1, 0), "R": (1, 0), "U": (0, -1), "D": (0, 1)}  # (columns, rows) to the neighbour, as the first look
MEASURES = ("still_render", "pale_drawn_dark", "lawn_on_pavement", "small_things_kept")  # in the order to read them

# The render's neutral gray: pavement and gray roofs
GRAY_SATURATION = 0.08
GRAY_LUMA = (70, 200)
GRAY_RED_BLUE = 10
GREEN_OVER = 25  # green: G over R and over B by more than this
PALE_LUMA = 165
PALE_SATURATION = 0.18
DARK_LUMA = 100
STILL_BLOCK_PX = 16
# A block the model left alone comes back within 4 levels. qa.copied_blocks asks for the render's grain as
# well and fails a frame by it; this one only counts, and a flat fill in the render's own tone counts too
STILL_LEVELS = 4.0
# A small thing is kept where the drawing shows this much contrast in its place (small_things)
THING_KEPT_LEVELS = 30
# Which of the bounds above read the drawing's colours and which the render's. The first were set on the plain
# model's two drawings and are to be looked at again for a drawing made with a style file (a style that paints
# lawns olive, shadows lighter or small things fainter moves them); the second move with the renders alone
DRAWING_RULES = ("GREEN_OVER", "DARK_LUMA", "THING_KEPT_LEVELS", "STILL_LEVELS")
RENDER_RULES = ("GRAY_SATURATION", "GRAY_LUMA", "GRAY_RED_BLUE", "PALE_LUMA", "PALE_SATURATION")

# The kinds of ground lawn on pavement is held by: the render's green share and its neutral gray share within
# 17 cells, five steps of the one by three of the other
NEAR_CELLS = 17
GREEN_SHARES = (0.10, 0.25, 0.45, 0.65)
GRAY_SHARES = (0.10, 0.30)
# A kind with less neutral gray than this in the control frames takes the rate of its green step's three kinds
KIND_MIN_PX = 3000
# An open side's outer strip, and how much of the ground in question it must hold to be counted
SIDE_PX = 256
SIDE_MIN_GRAY_PX = 5000
PALE_SIDE_PX = 384
PALE_SIDE_MIN_PX = 3000
PALE_SIDE_OVER = 0.04

# Where a number says LOOK. First drawing | second: still render 11.6 | 0.2 % (control frames 0.3 %); pale drawn
# dark 2.7 % and 2 of 18 sides | 9.3 % and 10 (3.0 to 4.6 % where the first had fully drawn; inner 1.9 | 2.4 %);
# lawn on pavement 0.38 and 2 of 25 sides | 0.98 and 9 (a sound rim is 1.0); small things 1.09 | 0.79 (0.89 to
# 1.02 where the first had fully drawn)
LIMITS = {"still_render": 0.010, "pale_drawn_dark": 0.045, "pale_drawn_dark_sides": 4, "lawn_on_pavement": 1.15,
          "lawn_on_pavement_sides": 3, "small_things_kept": 0.85}
# The control frames' own numbers in the two paid drawings (4.2 and 4.3 %, 1.2 and 1.3 %, 0.73 and 0.73), with
# room for another seed. Outside them the middle itself is drawn otherwise than in those two
CONTROL_RANGES = {"lawn_on_pavement": (0.040, 0.046), "pale_drawn_dark": (0.010, 0.016),
                  "small_things_kept": (0.68, 0.78)}
# Pale drawn dark says LOOK only where the rim is also this many times the control frames' own share: its limit
# over the top of their range. In the paid drawings that bar lies at 3.5 and 3.6 % (a side's at 3.1 and 3.2 %),
# under the limit, and changes nothing; where the middle draws pale things dark too it takes the limit's place
PALE_OVER_CONTROL = LIMITS["pale_drawn_dark"] / CONTROL_RANGES["pale_drawn_dark"][1]
PALE_SIDE_OVER_CONTROL = PALE_SIDE_OVER / CONTROL_RANGES["pale_drawn_dark"][1]
# For the cause of the second drawing's lawn, in a drawing whose windows do not end on the rim: the rim against
# the control frames at most the first mark says those windows made it, from the second on that they did not
CAUSE_MARKS = (1.15, 1.35)
# An open side counts as raised from this far above the highest control strip: single lots flip between two
# drawings of one layout, and a side under 0.25 apart says nothing (cause-check). Of the second drawing's nine
# sides above 1.65 seven lie at 2.02 and more and two at 1.83 and 1.67; of the first drawing's two, one (2.80
# and 1.85). A sound made-up town with 12 control strips had seven sides 0.002 to 0.056 above its bar
SIDE_MARGIN = 0.25
# The bar is the highest of the control frames' strips, four a frame, and with few of them a sound drawing's
# sides lie above it by chance: by ranks alone 4 or more do in 4 % of drawings with Media's 28 strips and 25
# sides, in 11 % with 12 strips and 18 sides, in 27 % with 4 and 12 (verify-rim-gate, D2). Under this many
# control frames the sides are counted and named, and their count is no reason to look
SIDES_MIN_CONTROL_FRAMES = 5
# Where the control frames give no share to expect, a share cannot be divided by it. The rim's own share (and a
# side's) is then held against the most a middle shows in the paid drawings: over it the rim paints more
# pavement green than any control frames known, whatever its own did
LAWN_TOP = CONTROL_RANGES["lawn_on_pavement"][1]


def tones(picture):
    """(luma, saturation, green, |R - B|) of an RGB picture, pixel by pixel."""
    f = np.asarray(picture)[..., :3].astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx, mn = f.max(2), f.min(2)
    return (0.299 * r + 0.587 * g + 0.114 * b, (mx - mn) / np.maximum(mx, 1.0),
            (g > r + GREEN_OVER) & (g > b + GREEN_OVER), np.abs(r - b))


def lawn_on_pavement(render, drawing):
    """(gray, green): the render's neutral gray pixels, and those of them the
    drawing paints green."""
    return _lawn_on_pavement(tones(render), tones(drawing))


def _lawn_on_pavement(of_render, of_drawing):
    luma, saturation, _, red_blue = of_render
    gray = ((saturation < GRAY_SATURATION) & (luma > GRAY_LUMA[0]) & (luma < GRAY_LUMA[1])
            & (red_blue < GRAY_RED_BLUE))
    return gray, gray & of_drawing[2]


def pale_drawn_dark(render, drawing):
    """(pale, dark): the render's pale pixels, and those of them the drawing
    paints dark."""
    return _pale_drawn_dark(tones(render), tones(drawing))


def _pale_drawn_dark(of_render, of_drawing):
    pale = (of_render[0] > PALE_LUMA) & (of_render[1] < PALE_SATURATION)
    return pale, pale & (of_drawing[0] < DARK_LUMA)


def still_render(render, drawing):
    """One cell per STILL_BLOCK_PX block: True where the drawing lies within
    STILL_LEVELS of the render on average."""
    apart = np.abs(np.asarray(drawing)[..., :3].astype(np.float32)
                   - np.asarray(render)[..., :3].astype(np.float32)).mean(2)
    return _cell_sums(apart, STILL_BLOCK_PX) / STILL_BLOCK_PX**2 < STILL_LEVELS


def _cell_sums(a, k=CELL_PX):
    h, w = a.shape
    return a.reshape(h // k, k, w // k, k).sum((1, 3)).astype(np.float64)


def _grow(mask, k):
    """A small bool array dilated by a k x k square: along the rows, then
    along the columns."""
    p = k // 2
    rows = sliding_window_view(np.pad(mask, ((0, 0), (p, p))), k, axis=1).max(-1)
    return sliding_window_view(np.pad(rows, ((p, p), (0, 0))), k, axis=0).max(-1)


def _label_small(mask, rounds=40):
    """The connected parts (eight neighbours) of a bool map, each under a
    number of its own, by handing the highest number on; a part that has not
    settled after `rounds` rounds (more than about 40 px across) gets 0."""
    h, w = mask.shape
    labels = np.arange(1, h * w + 1, dtype=np.int32).reshape(h, w) * mask

    def spread(x):
        # The highest of the 3 x 3 around each pixel, along the rows and then along the columns
        along = x.copy()
        np.maximum(along[:, 1:], x[:, :-1], out=along[:, 1:])
        np.maximum(along[:, :-1], x[:, 1:], out=along[:, :-1])
        out = along.copy()
        np.maximum(out[1:], along[:-1], out=out[1:])
        np.maximum(out[:-1], along[1:], out=out[:-1])
        return out * mask

    for _ in range(rounds):
        labels = spread(labels)
    after = spread(labels)
    moving = after != labels
    if moving.any():
        unsettled = np.union1d(np.unique(labels[moving]), np.unique(after[moving]))
        labels[np.isin(labels, unsettled)] = 0
    return labels


def small_things(render, drawing):
    """The render's small things on gray ground, and whether the drawing shows
    something in their place: [(x, y, kept)] in the picture's px.

    A small thing is a blob of 20 to 400 px and at most 36 px either way that
    is dark (luma under 70), strongly coloured and not green (saturation over
    0.35) or bright (luma over 215), with gray ground (saturation under 0.14,
    luma 70 to 200) on at least 70 % of the 5 px ring around it, and 35
    levels or more off that ring. Kept: in the drawing the blob, grown by
    3 px, is 30 levels or more off the ring's mean colour at its 85th
    percentile. So "kept" says that something of contrast is drawn there (a
    white mark counts), and cars parked in a row are one blob too large to
    be found. A blob within 8 px of the picture's edge is left out."""
    return _small_things(tones(render), render, drawing)


def _small_things(render_tones, render, drawing):
    luma, saturation, green, _ = render_tones
    ground = (saturation < 0.14) & (luma > 70) & (luma < 200)
    labels = _label_small((luma < 70) | ((saturation > 0.35) & ~green) | (luma > 215))
    ys, xs = np.nonzero(labels)
    out = []
    if not len(ys):
        return out
    order = np.argsort(labels[ys, xs], kind="mergesort")
    ys, xs = ys[order], xs[order]
    numbers = labels[ys, xs]
    starts = np.flatnonzero(np.diff(np.concatenate(([-1], numbers))))
    ends = np.concatenate((starts[1:], [len(numbers)]))
    h, w = labels.shape
    rf, df = (np.asarray(p)[..., :3].astype(np.float32) for p in (render, drawing))
    for s, e in zip(starts, ends):
        if not 20 <= e - s <= 400:
            continue
        by, bx = ys[s:e], xs[s:e]
        y0, y1, x0, x1 = by.min(), by.max() + 1, bx.min(), bx.max() + 1
        if y1 - y0 > 36 or x1 - x0 > 36:
            continue
        top, bottom, left, right = max(0, y0 - 8), min(h, y1 + 8), max(0, x0 - 8), min(w, x1 + 8)
        if top == 0 or left == 0 or bottom == h or right == w:
            continue
        blob = np.zeros((bottom - top, right - left), bool)
        blob[by - top, bx - left] = True
        grown = _grow(blob, 7)
        ring = _grow(blob, 17) & ~grown
        if ring.sum() < 20 or ground[top:bottom, left:right][ring].mean() < 0.70:
            continue
        there = rf[top:bottom, left:right]
        if np.abs(there[blob].mean(0) - there[ring].mean(0)).max() < 35:
            continue
        drawn = df[top:bottom, left:right]
        kept = np.percentile(np.abs(drawn[grown] - drawn[ring].mean(0)).max(1), 85) >= THING_KEPT_LEVELS
        out.append((float(bx.mean()), float(by.mean()), bool(kept)))
    return out


COUNTS = ("gray", "gray_drawn_green", "pale", "pale_drawn_dark", "green", "still")


def frame_counts(render, drawing):
    """What one frame adds to the numbers: by 8 px cell the render's neutral
    gray, pale and green pixels, the gray drawn green and the pale drawn
    dark, and the cells of blocks that are still the render (COUNTS); with
    them its small things. The pictures are RGB arrays of one size, a
    multiple of 16 px."""
    render, drawing = np.asarray(render), np.asarray(drawing)
    if render.shape != drawing.shape:
        raise ValueError(f"render {render.shape} and drawing {drawing.shape} differ in size")
    if render.shape[0] % STILL_BLOCK_PX or render.shape[1] % STILL_BLOCK_PX:
        raise ValueError(f"a picture of {render.shape[1]} x {render.shape[0]} px is no multiple of "
                         f"{STILL_BLOCK_PX} px")
    of_render, of_drawing = tones(render), tones(drawing)  # once for all the measures: half a frame's time
    gray, green = _lawn_on_pavement(of_render, of_drawing)
    pale, dark = _pale_drawn_dark(of_render, of_drawing)
    two = STILL_BLOCK_PX // CELL_PX
    return {"gray": _cell_sums(gray), "gray_drawn_green": _cell_sums(green), "pale": _cell_sums(pale),
            "pale_drawn_dark": _cell_sums(dark), "green": _cell_sums(of_render[2]),
            "still": np.kron(still_render(render, drawing), np.ones((two, two))),
            "things": _small_things(of_render, render, drawing)}


def cell_map(cells):
    """(have, (col0, row0)): [rows, cols] bool over the rectangle the frames
    span, True where a cell holds one. cells: the frames' (col, row)."""
    cells = list(cells)
    if not cells:
        raise ValueError("no frames")
    c0, r0 = min(c for c, _ in cells), min(r for _, r in cells)
    have = np.zeros((max(r for _, r in cells) - r0 + 1, max(c for c, _ in cells) - c0 + 1), bool)
    for c, r in cells:
        have[r - r0, c - c0] = True
    return have, (c0, r0)


def control_cells(have):
    """[rows, cols] bool: the frames whose eight neighbours all hold a frame."""
    rows, cols = have.shape
    padded = np.pad(have, 1)
    return np.logical_and.reduce([padded[dr:dr + rows, dc:dc + cols] for dr in range(3) for dc in range(3)])


def why_not(have, frame_px=FRAME_PX):
    """Why the rim of this lattice cannot be held against its middle, or None."""
    if not control_cells(have).any():
        return "no frame has all eight neighbours, so there are no control frames to hold the rim against"
    if frame_px % 64:
        return (f"its frames are {frame_px} px, and the zones are cut for a multiple of 64 px ({FRAME_PX} px in "
                "every area)")
    return None


def zones(have, frame_px=FRAME_PX):
    """The zones as bool maps with one cell per 8 px over the rectangle of
    `have` (cell_map): "frames", "control", "rim", "rim_things", "band",
    "inner", "fringe" and "next". All but the first two lie in the frames
    that are no control frames, by the distance from a cell's centre to the
    nearest point without a frame; beyond the rectangle there is none."""
    if frame_px % 64:
        raise ValueError(f"frames of {frame_px} px: the zones are cut for a multiple of 64 px")
    rows, cols = have.shape
    per = frame_px // CELL_PX
    frames = np.kron(have, np.ones((per, per), bool)).astype(bool)
    control = np.kron(control_cells(have), np.ones((per, per), bool)).astype(bool)
    y = (np.arange(rows * per) + 0.5) * CELL_PX
    x = (np.arange(cols * per) + 0.5) * CELL_PX
    open_px = np.full(frames.shape, np.inf)
    for r in range(-1, rows + 1):
        for c in range(-1, cols + 1):
            if 0 <= r < rows and 0 <= c < cols and have[r, c]:
                continue
            dy = np.maximum(np.maximum(r * frame_px - y, y - (r + 1) * frame_px), 0)[:, None]
            dx = np.maximum(np.maximum(c * frame_px - x, x - (c + 1) * frame_px), 0)[None, :]
            open_px = np.minimum(open_px, np.sqrt(dy * dy + dx * dx))
    scale = frame_px / FRAME_PX
    others = frames & ~control
    return {"frames": frames, "control": control,
            "rim": others & (open_px < RIM_PX * scale), "rim_things": others & (open_px < RIM_THINGS_PX * scale),
            "band": others & (open_px >= BAND_PX[0] * scale) & (open_px < BAND_PX[1] * scale),
            "inner": others & (open_px >= INNER_PX * scale),
            "fringe": others & (open_px < FRINGE_PX * scale),
            "next": others & (open_px >= FRINGE_PX * scale) & (open_px < NEXT_PX * scale)}


def _box_sums(a, k=NEAR_CELLS):
    """Sum over the k x k cells around each cell; cells beyond the array add nothing."""
    p = k // 2
    c = np.pad(a.astype(np.float64), ((p + 1, p), (p + 1, p))).cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def _over(a, b):
    return a / b if a is not None and b else None


def _by_axis(sides):
    """[raised, counted] of the open sides above and below, and of those to the left and right: beyond the first
    a mirrored town stands on its head, beyond the second it is only flipped."""
    return {axis: [sum(s["raised"] for s in sides if s["side"] in axis), sum(s["side"] in axis for s in sides)]
            for axis in ("UD", "LR")}


def _mark(value, limit, at_least=False):
    if value is None:
        return "not measured"
    if at_least:
        return "under" if value < limit else "within"
    return "over" if value > limit else "within"


def _rules(names):
    """{name: value} of this module's bounds `names`, as a report can hold them."""
    return {n.lower(): list(v) if isinstance(v, tuple) else v for n, v in ((n, globals()[n]) for n in names)}


def _without_ratio(rim, band, control):
    """(mark, why, whether the rim's own share is held) for lawn on pavement
    where rim over band cannot be formed: a share that would be divided by
    nought must not hide a rim whose pavement is lawn.

    Nothing expected of the rim's gray (control frames that draw none of
    theirs green, or none of its kind): the rim's own share is held against
    LAWN_TOP. A band that draws none of its gray green under a rim that
    does: over, as it is for a band that draws one pixel green. All else
    stays "not measured"."""
    if rim["against_control"] is None:
        if not rim["gray_px"]:
            return "not measured", "the rim holds no neutral gray", False
        why = ("the control frames draw none of their gray green" if not control["share"]
               else "the control frames draw no ground like the rim's gray green")
        return ("over" if rim["share"] > LAWN_TOP else "not measured"), why, True
    if band["against_control"] is None:
        return "not measured", ("the band holds no neutral gray" if not band["gray_px"] else
                                "the control frames draw no ground like the band's gray green"), False
    if rim["against_control"] > 0:
        return "over", "the band draws none of its gray green", False
    return "not measured", "neither the rim nor the band draws any of its gray green", False


def rim_against_middle(cells, counts):
    """The four numbers of a drawing with their marks, the control frames'
    own numbers, the open sides one by one, and LOOK or QUIET.

    cells: {name: (col, row)} of every frame of the lattice; counts: {name:
    frame_counts(render, drawing)} for each of them. Raises ValueError where
    why_not() has a reason.

    A number that cannot be measured is None and marked "not measured" (no
    such ground in a zone): it says neither LOOK nor QUIET. Lawn on pavement
    without a ratio is marked by _without_ratio, with the reason under
    "no_ratio". "look" names the numbers that say LOOK. Where still render is
    among them it is the only one: a held rim passes the other three, so
    they say nothing then.

    The open sides come one by one ("sides") and counted by axis
    ("sides_by_axis"). A lawn side is raised SIDE_MARGIN or more above the
    highest control strip ("sides_raised"; "sides_above_bar" counts those
    above it at all, as cause-check's gate.py did); a side of whose gray
    nothing is expected is raised over LAWN_TOP of it drawn green. With
    fewer than SIDES_MIN_CONTROL_FRAMES control frames the lawn sides are
    marked "not judged": counted, and no reason to look.

    "shares" under each number holds the raw shares and px behind every
    ratio, zone by zone, "kinds" and "control_strip_shares" what the control
    frames do with each kind of ground and in each of their strips, and
    "colour_rules" the bounds the shares were counted by.
    """
    names = sorted(cells)
    missing = [n for n in names if n not in counts]
    if missing:
        raise ValueError(f"no counts for {len(missing)} frame(s) of the lattice, e.g. {missing[:3]}")
    sizes = {counts[n]["gray"].shape for n in names}
    per = next(iter(sizes))[0]
    if sizes != {(per, per)}:
        raise ValueError(f"the frames are not all one size and square: {sorted(sizes)} cells")
    frame_px = per * CELL_PX
    have, (c0, r0) = cell_map(cells.values())
    reason = why_not(have, frame_px)
    if reason:
        raise ValueError(reason)
    zone = zones(have, frame_px)
    rows, cols = have.shape
    place = {n: (cells[n][1] - r0, cells[n][0] - c0) for n in names}  # (row, col) in the rectangle
    is_control = control_cells(have)
    control = [n for n in names if is_control[place[n]]]
    scale = frame_px / FRAME_PX
    area = scale * scale  # the least counts are px of ground, so they shrink with a frame's area

    canvas = {k: np.zeros(zone["frames"].shape) for k in COUNTS}
    thing_y, thing_x, thing_kept = [], [], []
    for n in names:
        r, c = place[n]
        for k in COUNTS:
            canvas[k][r * per:(r + 1) * per, c * per:(c + 1) * per] = counts[n][k]
        for x, y, kept in counts[n]["things"]:
            thing_x.append(c * per + min(int(x // CELL_PX), per - 1))
            thing_y.append(r * per + min(int(y // CELL_PX), per - 1))
            thing_kept.append(kept)
    thing_y, thing_x, thing_kept = np.array(thing_y, int), np.array(thing_x, int), np.array(thing_kept, bool)

    # The kind of ground at each cell, and the share of each kind's gray the control frames draw green
    steps = len(GRAY_SHARES) + 1
    kinds = (len(GREEN_SHARES) + 1) * steps
    near_px = np.maximum(_box_sums(zone["frames"]), 1.0) * CELL_PX**2
    kind = (np.digitize(_box_sums(canvas["green"]) / near_px, GREEN_SHARES) * steps
            + np.digitize(_box_sums(canvas["gray"]) / near_px, GRAY_SHARES))
    gray_of = np.bincount(kind[zone["control"]], weights=canvas["gray"][zone["control"]], minlength=kinds)
    green_of = np.bincount(kind[zone["control"]], weights=canvas["gray_drawn_green"][zone["control"]],
                           minlength=kinds)
    rates, unmatched = np.zeros(kinds), np.zeros(kinds, bool)
    for k in range(kinds):
        alike = np.arange(kinds) // steps == k // steps
        unmatched[k] = gray_of[alike].sum() == 0
        rates[k] = (green_of[k] / gray_of[k] if gray_of[k] >= KIND_MIN_PX * area
                    else green_of[alike].sum() / max(gray_of[alike].sum(), 1.0))

    def lawn(mask):
        """Lawn on pavement within `mask`: its gray px, those of them drawn green, their share, the share the
        control frames give such ground, and the first share over the second (None where they give none)."""
        gray = np.bincount(kind[mask], weights=canvas["gray"][mask], minlength=kinds)
        total, green = canvas["gray"][mask].sum(), canvas["gray_drawn_green"][mask].sum()
        seen = green / max(total, 1.0)
        expected = (gray * rates).sum() / max(gray.sum(), 1.0)
        return {"gray_px": int(total), "drawn_green_px": int(round(green)), "share": float(seen),
                "expected": float(expected), "against_control": float(seen / expected) if expected > 0 else None}

    def pale(mask):
        px, dark = canvas["pale"][mask].sum(), canvas["pale_drawn_dark"][mask].sum()
        return {"pale_px": int(px), "drawn_dark_px": int(round(dark)), "share": float(dark / px) if px else None}

    def kept(mask):
        inside = mask[thing_y, thing_x]
        return {"things": int(inside.sum()), "kept": int(thing_kept[inside].sum()),
                "share": float(thing_kept[inside].mean()) if inside.any() else None}

    def still(mask):
        return {"cells": int(mask.sum()), "still_cells": int(round(canvas["still"][mask].sum())),
                "share": float(canvas["still"][mask].mean()) if mask.any() else None}

    def strip(name, side, px):
        """The outer `px` (as given for FRAME_PX frames) of a frame along one side."""
        r, c = place[name]
        deep = px * per // FRAME_PX
        ys, xs = [r * per, (r + 1) * per], [c * per, (c + 1) * per]
        if side == "U":
            ys[1] = ys[0] + deep
        elif side == "D":
            ys[0] = ys[1] - deep
        elif side == "L":
            xs[1] = xs[0] + deep
        else:
            xs[0] = xs[1] - deep
        mask = np.zeros(zone["frames"].shape, bool)
        mask[ys[0]:ys[1], xs[0]:xs[1]] = True
        return mask

    def is_open(name, side):
        dc, dr = SIDES[side]
        r, c = place[name][0] + dr, place[name][1] + dc
        return not (0 <= r < rows and 0 <= c < cols and have[r, c])

    pale_control = pale(zone["control"])
    # Over the limit, and over what the middle does with its own pale ground
    pale_bar = max(LIMITS["pale_drawn_dark"], PALE_OVER_CONTROL * (pale_control["share"] or 0.0))
    pale_side_bar = max(PALE_SIDE_OVER, PALE_SIDE_OVER_CONTROL * (pale_control["share"] or 0.0))
    control_strips, lawn_sides, pale_sides = [], [], []
    for n in names:
        for side in SIDES:
            if n in control:
                # The control frames' own four edge strips say how far a sound strip lies from the pooled rate
                got = lawn(strip(n, side, SIDE_PX))
                if got["gray_px"] >= SIDE_MIN_GRAY_PX * area and got["against_control"] is not None:
                    control_strips.append({"frame": n, "side": side, **got})
                continue
            if not is_open(n, side):
                continue
            got = lawn(strip(n, side, SIDE_PX))
            if got["gray_px"] >= SIDE_MIN_GRAY_PX * area:
                lawn_sides.append({"frame": n, "side": side, **got})
            got = pale(strip(n, side, PALE_SIDE_PX))
            if got["pale_px"] >= PALE_SIDE_MIN_PX * area:
                pale_sides.append({"frame": n, "side": side, "share": got["share"], "pale_px": got["pale_px"],
                                   "raised": bool(got["share"] > pale_side_bar)})
    bar = max(s["against_control"] for s in control_strips) if control_strips else None
    for s in lawn_sides:
        against = s["against_control"]
        if against is None:
            # Nothing is expected of this strip's gray, so it has no ratio to hold against the bar: its own share
            s["above_bar"], s["raised"] = False, bool(s["share"] > LAWN_TOP)
        else:
            s["above_bar"] = bool(bar is not None and against > bar)
            s["raised"] = bool(bar is not None and against >= bar + SIDE_MARGIN)
    lawn_raised = sum(s["raised"] for s in lawn_sides)
    # The sides can be held where a control strip sets the bar, or where a side's own share stands in for it
    sides_held = bar is not None or any(s["against_control"] is None for s in lawn_sides)
    lawn_sides_mark = _mark(lawn_raised if sides_held else None, LIMITS["lawn_on_pavement_sides"])
    if lawn_sides_mark != "not measured" and len(control) < SIDES_MIN_CONTROL_FRAMES:
        lawn_sides_mark = "not judged"
    with_ratio = [s["against_control"] for s in lawn_sides if s["against_control"] is not None]

    rim, band, inner, ctrl = (lawn(zone[k]) for k in ("rim", "band", "inner", "control"))
    fringe, following = lawn(zone["fringe"]), lawn(zone["next"])
    lawn_number = _over(rim["against_control"], band["against_control"])
    lawn_mark, no_ratio, own_share_held = _mark(lawn_number, LIMITS["lawn_on_pavement"]), None, False
    if lawn_number is None:
        lawn_mark, no_ratio, own_share_held = _without_ratio(rim, band, ctrl)
    pale_rim, pale_inner = pale(zone["rim"]), pale(zone["inner"])
    pale_raised = sum(s["raised"] for s in pale_sides)
    kept_rim, kept_inner, kept_control = kept(zone["rim_things"]), kept(zone["inner"]), kept(zone["control"])
    things_number = _over(kept_rim["share"], kept_inner["share"])
    still_rim, still_control = still(zone["rim"]), still(zone["control"])
    out = {
        "frames": len(names), "frame_px": frame_px, "control_frames": control,
        "zones_px": {"rim": RIM_PX * scale, "rim_small_things": RIM_THINGS_PX * scale,
                     "band": [BAND_PX[0] * scale, BAND_PX[1] * scale], "inner_from": INNER_PX * scale,
                     "fringe": [FRINGE_PX * scale, NEXT_PX * scale], "side_strip": SIDE_PX * scale,
                     "pale_side_strip": PALE_SIDE_PX * scale},
        "still_render": {
            "rim": still_rim["share"], "control": still_control["share"],
            "limit": LIMITS["still_render"], "mark": _mark(still_rim["share"], LIMITS["still_render"])},
        "pale_drawn_dark": {
            "rim": pale_rim["share"], "rim_pale_px": pale_rim["pale_px"], "inner": pale_inner["share"],
            "control": pale_control["share"], "rim_over_control": _over(pale_rim["share"], pale_control["share"]),
            "limit": LIMITS["pale_drawn_dark"], "bar": pale_bar, "mark": _mark(pale_rim["share"], pale_bar),
            "sides_judged": len(pale_sides), "sides_raised": pale_raised, "side_over": PALE_SIDE_OVER,
            "side_bar": pale_side_bar, "sides_limit": LIMITS["pale_drawn_dark_sides"],
            "sides_mark": _mark(pale_raised, LIMITS["pale_drawn_dark_sides"]), "sides_by_axis": _by_axis(pale_sides),
            "sides": pale_sides},
        "lawn_on_pavement": {
            "rim_over_band": lawn_number, "limit": LIMITS["lawn_on_pavement"], "mark": lawn_mark,
            "no_ratio": no_ratio, "own_share_held": own_share_held, "top": LAWN_TOP,
            "rim_against_control": rim["against_control"], "band_against_control": band["against_control"],
            "inner_against_control": inner["against_control"], "control_against_control": ctrl["against_control"],
            "rim_share": rim["share"], "rim_expected": rim["expected"], "rim_gray_px": rim["gray_px"],
            "rim_gray_unmatched": float(canvas["gray"][zone["rim"] & unmatched[kind]].sum() / max(rim["gray_px"], 1)),
            "control_share": ctrl["share"],
            "outer_64_over_next_192": _over(fringe["against_control"], following["against_control"]),
            "highest_control_strip": bar, "control_strips": len(control_strips),
            "sides_judged": len(lawn_sides), "sides_raised": lawn_raised, "side_margin": SIDE_MARGIN,
            "sides_above_bar": sum(s["above_bar"] for s in lawn_sides),
            "sides_median": float(np.median(with_ratio)) if with_ratio else None,
            "sides_limit": LIMITS["lawn_on_pavement_sides"], "sides_mark": lawn_sides_mark,
            "sides_min_control_frames": SIDES_MIN_CONTROL_FRAMES,
            "sides_by_axis": _by_axis(lawn_sides), "sides": lawn_sides},
        "small_things_kept": {
            "rim_over_inner": things_number, "limit": LIMITS["small_things_kept"],
            "mark": _mark(things_number, LIMITS["small_things_kept"], at_least=True),
            "rim": kept_rim["share"], "rim_things": kept_rim["things"], "inner": kept_inner["share"],
            "inner_things": kept_inner["things"], "control": kept_control["share"],
            "control_things": kept_control["things"]},
    }
    own = {"lawn_on_pavement": ctrl["share"] if ctrl["gray_px"] else None, "pale_drawn_dark": pale_control["share"],
           "small_things_kept": kept_control["share"]}
    out["control"] = {**own, "ranges": {k: list(v) for k, v in CONTROL_RANGES.items()},
                      "outside": [k for k, v in own.items()
                                  if v is None or not CONTROL_RANGES[k][0] <= v <= CONTROL_RANGES[k][1]]}
    # What every ratio above is made of, for a reader who would judge without the limits
    rim_gray_of = np.bincount(kind[zone["rim"]], weights=canvas["gray"][zone["rim"]], minlength=kinds)
    out["shares"] = {
        "still_render": {"rim": still_rim, "control": still_control},
        "pale_drawn_dark": {"rim": pale_rim, "inner": pale_inner, "control": pale_control},
        "lawn_on_pavement": {
            "rim": rim, "band": band, "inner": inner, "control": ctrl, "outermost": fringe, "next": following,
            "control_strips": control_strips,
            "kind_steps": {"render_green_share": list(GREEN_SHARES), "render_gray_share": list(GRAY_SHARES),
                           "within_px": NEAR_CELLS * CELL_PX},
            "kinds": [{"render_green_step": k // steps, "render_gray_step": k % steps,
                       "control_gray_px": int(gray_of[k]), "control_drawn_green_px": int(round(green_of[k])),
                       "rate": float(rates[k]),
                       "rate_of": ("no such ground" if unmatched[k] else "its own" if gray_of[k] >= KIND_MIN_PX * area
                                   else "its green step"),
                       "rim_gray_px": int(rim_gray_of[k])} for k in range(kinds)]},
        "small_things_kept": {"rim": kept_rim, "inner": kept_inner, "control": kept_control},
    }
    out["colour_rules"] = {"read_in_the_drawing": _rules(DRAWING_RULES), "read_in_the_render": _rules(RENDER_RULES)}
    marks = {k: {out[k]["mark"], out[k].get("sides_mark", "within")} for k in MEASURES}
    out["not_measured"] = [k for k, m in marks.items() if "not measured" in m]
    out["look"] = [k for k, m in marks.items() if m & {"over", "under"}]
    if "still_render" in out["look"]:
        out["look"] = ["still_render"]
    out["word"] = "LOOK" if out["look"] else "QUIET"
    return out
