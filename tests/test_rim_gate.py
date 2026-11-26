"""pixelmedia.rim_gate: the rim of a drawing held against its middle.

The zones are checked on small lattices against distances worked out another
way. The measures are checked pixel by pixel at their bounds, and then on a
made-up town: 21 frames of 256 px on a lattice of 5 x 5 cells without its
corners, which has five control frames, twenty open sides and four frames
that touch an empty cell by a corner only. Its sound drawing has the control
frames' numbers of Media's two paid drawings (4.2 % of the gray drawn green,
1.4 % of the pale drawn dark, three small things in four kept), the same in
every part of the map, so that each fault put into it stands alone.

test_first_look.py takes the town from here for the section the first look
prints.
"""

import json

import numpy as np
import pytest
from PIL import Image
from test_qa import photo_grain

from pixelmedia import rim_gate
from pixelmedia.projection import REPO_ROOT

PX = 256  # a made-up frame: the zones are cut at a quarter of Media's distances
LOT = 64  # the town's lots: 44 px inside a ring of road, so that a frame's border runs along the middle of a road
TOWN = [(c, r) for r in range(5) for c in range(5) if (c, r) not in ((0, 0), (4, 0), (0, 4), (4, 4))]
CONTROL = [(2, 1), (1, 2), (2, 2), (3, 2), (2, 3)]
# The render's tones, and what the drawing makes of them
ROAD, LAWN, ROOF = (135, 134, 133), (96, 132, 78), (204, 198, 188)
CAR, RED, TREE = (40, 42, 48), (170, 44, 40), (58, 108, 48)
DRAWN = {"road": (152, 153, 150), "lawn": (111, 162, 79), "roof": (228, 224, 214), "car": (36, 38, 46),
         "red": (190, 40, 36), "tree": (62, 138, 58), "dark": (60, 58, 56)}


def name_of(cell):
    return f"frame_{cell[0]:02d}_{cell[1]:02d}"


def cells_of(lattice):
    return {name_of(cell): cell for cell in lattice}


def open_px(lattice, px=PX, at=1):
    """How far every point of the lattice's rectangle lies from the nearest
    point without a frame: one value per `at` px square, at its centre. Worked
    out apart from rim_gate.zones: the nearest point of each empty cell's
    square, by clipping."""
    c0, r0 = min(c for c, _ in lattice), min(r for _, r in lattice)
    cols, rows = max(c for c, _ in lattice) - c0 + 1, max(r for _, r in lattice) - r0 + 1
    y, x = np.meshgrid((np.arange(rows * px // at) + 0.5) * at, (np.arange(cols * px // at) + 0.5) * at, indexing="ij")
    out = np.full(y.shape, np.inf)
    for r in range(-1, rows + 1):
        for c in range(-1, cols + 1):
            if (c + c0, r + r0) in lattice:
                continue
            out = np.minimum(out, np.hypot(y - np.clip(y, r * px, (r + 1) * px), x - np.clip(x, c * px, (c + 1) * px)))
    return out


def frames_mask(lattice, which, px=PX, at=1):
    """The squares of the frames `which` on the lattice's rectangle."""
    c0, r0 = min(c for c, _ in lattice), min(r for _, r in lattice)
    cols, rows = max(c for c, _ in lattice) - c0 + 1, max(r for _, r in lattice) - r0 + 1
    out = np.zeros((rows * px // at, cols * px // at), bool)
    for c, r in which:
        out[(r - r0) * px // at:(r - r0 + 1) * px // at, (c - c0) * px // at:(c - c0 + 1) * px // at] = True
    return out


def town(seed=0):
    """(render, parts) of the made-up town on TOWN's rectangle: lots of 64 px,
    each a ring of road around a car park with four cars, a lawn with a pale
    roof, or a lawn with a tree; photo grain on everything. parts: {"gray",
    "road", "lawn": bool maps; "roofs", "cars", "trees": lists of boxes
    (x0, y0, x1, y1); "colours": the cars' drawn colours}."""
    rng = np.random.default_rng(seed)
    size = 5 * PX
    img = np.empty((size, size, 3))
    img[:] = ROAD
    road, lawn = np.ones((size, size), bool), np.zeros((size, size), bool)
    parts = {"roofs": [], "cars": [], "trees": [], "colours": []}
    for ly in range(size // LOT):
        for lx in range(size // LOT):
            x, y = lx * LOT + 10, ly * LOT + 10  # the lot inside its ring of road
            road[y:y + 44, x:x + 44] = False
            kind = rng.choice(3, p=[0.45, 0.35, 0.20])
            if kind == 0:  # a car park: its pavement is gray like the road
                for cx, cy in ((5, 6), (26, 6), (5, 26), (26, 26)):
                    cx, cy = x + cx + int(rng.integers(0, 3)), y + cy + int(rng.integers(0, 3))
                    colour = "red" if rng.random() < 0.25 else "car"
                    img[cy:cy + 7, cx:cx + 12] = RED if colour == "red" else CAR
                    parts["cars"].append((cx, cy, cx + 12, cy + 7))
                    parts["colours"].append(colour)
                continue
            img[y:y + 44, x:x + 44] = LAWN
            lawn[y:y + 44, x:x + 44] = True
            if kind == 1:
                rx, ry = x + 8 + int(rng.integers(0, 5)), y + 12 + int(rng.integers(0, 5))
                img[ry:ry + 20, rx:rx + 28] = ROOF
                parts["roofs"].append((rx, ry, rx + 28, ry + 20))
            else:
                tx, ty = x + 12 + int(rng.integers(0, 5)), y + 12 + int(rng.integers(0, 5))
                img[ty:ty + 18, tx:tx + 18] = TREE
                parts["trees"].append((tx, ty, tx + 18, ty + 18))
    parts.update(road=road, lawn=lawn, gray=~lawn & ~box_mask(parts["cars"], size))
    img += photo_grain((size, size), rng, 3.0)[..., None]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), parts


def box_mask(boxes, size=5 * PX):
    out = np.zeros((size, size), bool)
    for x0, y0, x1, y1 in boxes:
        out[y0:y1, x0:x1] = True
    return out


def centres_in(boxes, where):
    """The places in `boxes` of those whose centre lies in the bool map `where`."""
    return {i for i, b in enumerate(boxes) if where[(b[1] + b[3]) // 2, (b[0] + b[2]) // 2]}


def drawing_of(render, parts, green=None, dark=None, gone=None, still=None, seed=1):
    """The town as the model draws it: every shape where it is, in flat tones
    of its own. Sound: dashes of 3 px on 4.3 % of the gray painted green, a
    mark of 8 px on every pale roof (1.4 % of it) drawn dark, one car of each
    car park's four left out.

    The faults, each a bool map of where it strikes: `green` paints a
    quarter of the road there green (two verges of every lot, clear of the
    lines a frame border runs on), `dark` draws every other pale roof there
    dark, `gone` leaves two more of a car park's four cars out there,
    `still` hands the render back there (as through the VAE: a little
    softer, a level or two of noise)."""
    size = render.shape[0]
    none = np.zeros((size, size), bool)
    green, dark, gone, still = (none if m is None else m for m in (green, dark, gone, still))
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.empty((size, size, 3))
    img[:] = DRAWN["road"]
    img[parts["lawn"]] = DRAWN["lawn"]
    img[box_mask(parts["trees"], size)] = DRAWN["tree"]
    img[parts["gray"] & (xx % 7 < 3) & (yy % 10 == 0)] = DRAWN["lawn"]
    along, across = (xx % LOT >= 12) & (xx % LOT < 52), (yy % LOT >= 12) & (yy % LOT < 52)
    verges = (along & (yy % LOT >= 2) & (yy % LOT < 9)) | (across & (xx % LOT >= 2) & (xx % LOT < 9))
    img[green & parts["road"] & verges] = DRAWN["lawn"]
    darkened = centres_in(parts["roofs"], dark)
    for i, (x0, y0, x1, y1) in enumerate(parts["roofs"]):
        img[y0:y1, x0:x1] = DRAWN["roof"]
        img[y0 + 3:y0 + 5, x0 + 3:x0 + 7] = DRAWN["dark"]
        if i in darkened and i % 2:
            img[y0:y1, x0:x1] = DRAWN["dark"]
    left_out = centres_in(parts["cars"], gone)
    for i, ((x0, y0, x1, y1), colour) in enumerate(zip(parts["cars"], parts["colours"])):
        if i % 4 != 3 and not (i in left_out and i % 4):
            img[y0:y1, x0:x1] = DRAWN[colour]
    rng = np.random.default_rng(seed)
    img += rng.normal(0.0, 0.4, img.shape)
    if still.any():
        a = np.pad(render.astype(float), ((1, 1), (1, 1), (0, 0)), mode="edge")
        soft = sum(a[y:y + size, x:x + size] for y in range(3) for x in range(3)) / 9.0
        img[still] = (0.6 * render + 0.4 * soft + rng.normal(0.0, 1.5, img.shape))[still]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def cut(picture, cell, px=PX):
    c, r = cell
    return picture[r * px:(r + 1) * px, c * px:(c + 1) * px]


def numbers(render, drawing, lattice=TOWN):
    counts = {name_of(cell): rim_gate.frame_counts(cut(render, cell), cut(drawing, cell)) for cell in lattice}
    return rim_gate.rim_against_middle(cells_of(lattice), counts)


RENDER, PARTS = town()
# Where the made-up faults strike. FROM_OPEN is worked out here, not taken from the module
FROM_OPEN = open_px(TOWN)
OTHERS = frames_mask(TOWN, [cell for cell in TOWN if cell not in CONTROL])
RIM = OTHERS & (FROM_OPEN < 112)
MIDDLE = frames_mask(TOWN, CONTROL)
EVERYWHERE = frames_mask(TOWN, TOWN)
FAULTS = {"green": "lawn_on_pavement", "dark": "pale_drawn_dark", "gone": "small_things_kept", "still": "still_render"}


@pytest.fixture(scope="module")
def sound():
    return numbers(RENDER, drawing_of(RENDER, PARTS))


def marks(got):
    return {k: (got[k]["mark"], got[k].get("sides_mark")) for k in rim_gate.MEASURES}


PARTS_IN_ORDER = ("lawn_on_pavement", "pale_drawn_dark", "small_things_kept", "still_render")
WITHIN = {"still_render": ("within", None), "pale_drawn_dark": ("within", "within"),
          "lawn_on_pavement": ("within", "within"), "small_things_kept": ("within", None)}


# The zones


MEDIA = [(c, r) for c, r in ((2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (7, 2), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3),
                             (7, 3), (8, 3), (9, 3), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (7, 4), (8, 4), (3, 5),
                             (4, 5), (5, 5), (6, 5), (7, 5), (4, 6), (5, 6))]
RING = [(c, r) for r in range(4) for c in range(4) if (c, r) != (1, 1)]  # 4 x 4 around a hole


def control_of(lattice):
    have, (c0, r0) = rim_gate.cell_map(lattice)
    return sorted((int(c) + c0, int(r) + r0) for r, c in zip(*np.nonzero(rim_gate.control_cells(have))))


def test_control_frames_are_those_with_all_eight_neighbours():
    assert control_of(TOWN) == sorted(CONTROL)
    # Media's seven, which every layout draws with the same windows
    assert control_of(MEDIA) == [(3, 3), (4, 3), (4, 4), (5, 3), (5, 4), (6, 3), (6, 4)]
    assert control_of([(c, r) for r in range(3) for c in range(3)]) == [(1, 1)]
    # a corner neighbour counts: the hole at (1, 1) takes every frame around it, and (2, 2) touches it by a corner
    assert control_of(RING) == []
    holed = [(c, r) for r in range(5) for c in range(5) if (c, r) != (1, 1)]
    assert control_of(holed) == [(1, 3), (2, 3), (3, 1), (3, 2), (3, 3)]
    two_rows = [(c, r) for r in range(2) for c in range(4)]
    for lattice in ([(0, 0)], [(c, 0) for c in range(6)], [(0, 0), (1, 1)], two_rows):
        assert control_of(lattice) == []
        assert "no frame has all eight neighbours" in rim_gate.why_not(rim_gate.cell_map(lattice)[0], 1024)
    with pytest.raises(ValueError, match="no frames"):
        rim_gate.cell_map([])


@pytest.mark.parametrize("lattice, px", [(TOWN, 128), (TOWN, 256), (MEDIA, 1024), (RING, 64),
                                         ([(c, r) for r in range(3) for c in range(3)], 192)],
                         ids=["town 128", "town 256", "media 1024", "ring 64", "nine 192"])
def test_the_zones_follow_the_distance_to_the_nearest_point_without_a_frame(lattice, px):
    have, _ = rim_gate.cell_map(lattice)
    zone = rim_gate.zones(have, px)
    far = open_px(lattice, px, at=8)  # at the centre of every 8 px cell, worked out here
    control = frames_mask(lattice, control_of(lattice), px, at=8)
    others = frames_mask(lattice, lattice, px, at=8) & ~control
    share = px / 1024
    assert np.array_equal(zone["frames"], frames_mask(lattice, lattice, px, at=8))
    assert np.array_equal(zone["control"], control)
    for name, lo, hi in (("rim", 0, 384), ("rim_things", 0, 448), ("band", 768, 1024), ("inner", 768, 1e9),
                         ("fringe", 0, 64), ("next", 64, 256)):
        assert np.array_equal(zone[name], others & (far >= lo * share) & (far < hi * share)), name
    # every zone lies in the frames that are no control frames, and the rim's parts nest
    assert not (zone["rim"] & zone["control"]).any() and not (zone["inner"] & ~zone["frames"]).any()
    assert not (zone["rim"] & ~zone["rim_things"]).any() and not (zone["band"] & ~zone["inner"]).any()
    assert not (zone["rim_things"] & zone["inner"]).any()


def test_the_zones_cell_by_cell_on_the_town():
    """Frames of 128 px, 16 cells each: rim 48 px, small things 56, band 96 to
    128, the outermost strip 8 and the next to 32."""
    zone = rim_gate.zones(rim_gate.cell_map(TOWN)[0], 128)

    def of(cell, name):
        c, r = cell
        return zone[name][r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]

    def rows(a):
        """The rows of a frame's cells a zone fills, where it fills whole rows."""
        full = a.all(axis=1)
        assert np.array_equal(a, np.repeat(full[:, None], 16, axis=1))
        return [int(i) for i in np.flatnonzero(full)]

    # (2, 0) has one open side, above it, and that is the end of the rectangle too
    assert rows(of((2, 0), "rim")) == [0, 1, 2, 3, 4, 5] and rows(of((2, 0), "rim_things")) == [0, 1, 2, 3, 4, 5, 6]
    assert rows(of((2, 0), "band")) == rows(of((2, 0), "inner")) == [12, 13, 14, 15]
    assert rows(of((2, 0), "fringe")) == [0] and rows(of((2, 0), "next")) == [1, 2, 3]
    # (2, 4) the same from below, (0, 2) from the left
    assert rows(of((2, 4), "rim")) == [10, 11, 12, 13, 14, 15] and rows(of((2, 4), "band")) == [0, 1, 2, 3]
    assert rows(of((0, 2), "rim").T) == [0, 1, 2, 3, 4, 5]
    # (1, 0) is open above and, the corner cell (0, 0) being empty, to the left
    rim = of((1, 0), "rim")
    assert rim[:6].all() and rim[:, :6].all() and not rim[6:, 6:].any()
    assert np.array_equal(of((1, 0), "inner"), np.pad(np.ones((4, 4), bool), ((12, 0), (12, 0))))
    # (1, 1) touches the empty corner cell by its corner only: the distance runs from that one point
    yy, xx = np.mgrid[0:16, 0:16] * 8 + 4
    from_corner = np.hypot(yy, xx)
    assert np.array_equal(of((1, 1), "rim"), from_corner < 48)
    assert of((1, 1), "rim")[5, 0] and not of((1, 1), "rim")[5, 2]  # 44.2 px and 48.3 px: not 44 px, as by rows
    assert np.array_equal(of((1, 1), "band"), (from_corner >= 96) & (from_corner < 128))
    assert np.array_equal(of((1, 1), "inner"), from_corner >= 96)
    assert (of((1, 1), "rim").sum(), of((1, 1), "band").sum(), of((1, 1), "inner").sum()) == (28, 91, 144)
    # the control frames lie in no zone but their own
    for cell in CONTROL:
        assert of(cell, "control").all() and not any(of(cell, k).any() for k in zone if k not in ("frames", "control"))
    assert zone["control"].sum() == 5 * 256 and zone["frames"].sum() == 21 * 256


def test_the_zones_need_frames_of_a_multiple_of_64_px():
    have, _ = rim_gate.cell_map(TOWN)
    assert rim_gate.why_not(have, 1024) is None and rim_gate.why_not(have, 64) is None
    assert "160 px" in rim_gate.why_not(have, 160) and "multiple of 64 px" in rim_gate.why_not(have, 160)
    with pytest.raises(ValueError, match="multiple of 64 px"):
        rim_gate.zones(have, 160)
    # no control frames is said first: it is the lattice's doing, the size the pictures'
    assert "eight neighbours" in rim_gate.why_not(rim_gate.cell_map(RING)[0], 160)


# The measures, pixel by pixel


def px_of(*colours):
    return np.array([colours], np.uint8)


def test_lawn_on_pavement_takes_the_renders_neutral_gray_and_the_drawings_green_at_their_bounds():
    gray = (128, 128, 128)
    render = px_of(gray, (135, 134, 133), (128, 128, 137), (128, 128, 139), (140, 128, 128), (70, 70, 70), (71, 71, 71),
                   (199, 199, 199), (200, 200, 200), (128, 139, 128), (128, 140, 128), (96, 132, 78))
    is_gray, _ = rim_gate.lawn_on_pavement(render, render)
    #                             gray  road  R-B 9  R-B 11  red    luma 70  71    199    200   sat .079  .086   lawn
    assert is_gray[0].tolist() == [True, True, True, False, False, False, True, True, False, True, False, False]
    drawn = px_of((142, 143, 141), (111, 162, 79), (100, 126, 100), (100, 125, 100), (100, 126, 102), (90, 130, 60))
    render = np.repeat(px_of(gray), 6, axis=1)
    _, green = rim_gate.lawn_on_pavement(render, drawn)
    #                           gray   lawn  G 26 over  25     B 24 under  green
    assert green[0].tolist() == [False, True, True, False, False, True]
    # only where the render is neutral gray: green drawn on the render's lawn is no lawn on pavement
    assert not rim_gate.lawn_on_pavement(px_of(LAWN), px_of(DRAWN["lawn"]))[1].any()


def test_pale_drawn_dark_takes_the_renders_pale_and_the_drawings_dark_at_their_bounds():
    render = px_of(ROOF, (166, 166, 166), (165, 165, 165), (230, 230, 190), (230, 230, 188), (240, 240, 240), ROAD)
    pale, _ = rim_gate.pale_drawn_dark(render, render)
    #                           roof  luma 166  165   sat .174  .183   white  road
    assert pale[0].tolist() == [True, True, False, True, False, True, False]
    drawn = px_of(DRAWN["roof"], DRAWN["dark"], (99, 99, 99), (100, 100, 100), (30, 180, 30))
    _, dark = rim_gate.pale_drawn_dark(np.repeat(px_of(ROOF), 5, axis=1), drawn)
    assert dark[0].tolist() == [False, True, True, False, False]
    assert not rim_gate.pale_drawn_dark(px_of(ROAD), px_of(DRAWN["dark"]))[1].any()


def test_still_render_is_a_block_within_four_levels_of_the_render():
    render = np.full((32, 48, 3), 120, np.uint8)
    drawing = render.copy()
    drawing[:16, 16:32] += 3  # within four levels
    drawing[:16, 32:] += 4  # four levels: drawn
    drawing[16:, :16, 0] += 11  # 3.7 levels over the three channels
    drawing[16:, 16:32, 0] += 12  # four
    drawing[16:, 32:, :] = 120
    drawing[16:24, 32:, :] = 129  # half a block 9 levels off: 4.5 on the block
    assert rim_gate.still_render(render, drawing).tolist() == [[True, True, False], [True, False, False]]
    assert rim_gate.still_render(render, render).all()


def parking(size=96):
    """A piece of pavement for the small things: (render, drawing) in the town's tones, gray throughout."""
    return np.full((size, size, 3), ROAD, np.uint8), np.full((size, size, 3), DRAWN["road"], np.uint8)


def test_small_things_are_found_on_gray_ground_and_kept_where_something_is_drawn():
    render, drawing = parking()
    spots = {"kept": (10, 12), "gone": (40, 12), "mark": (70, 12), "red": (10, 40), "faint": (40, 40),
             "bright": (70, 40), "pale": (10, 70)}
    for (x, y), colour in zip(spots.values(), (CAR, CAR, CAR, RED, CAR, (235, 235, 235), (175, 174, 173))):
        render[y:y + 7, x:x + 12] = colour
    drawing[12:19, 10:22] = DRAWN["car"]
    drawing[13:18, 71:81] = (240, 240, 240)  # a white mark where the third car stood: something of contrast
    drawing[40:47, 10:22] = DRAWN["red"]
    drawing[40:47, 40:52] = (130, 131, 129)  # 22 levels off the pavement: under 30
    drawing[40:47, 70:82] = (236, 236, 232)
    found = {(round(x), round(y)): kept for x, y, kept in rim_gate.small_things(render, drawing)}
    # each by its centre; the pale thing is 40 levels off the pavement but neither dark, coloured nor bright
    assert found == {(16, 15): True, (46, 15): False, (76, 15): True, (16, 43): True, (46, 43): False, (76, 43): True}
    # "kept" asks for contrast on 15 % of the thing grown by 3 px: a mark of 18 px in a car's place is too little
    drawing[13:18, 71:81] = DRAWN["road"]
    drawing[14:17, 73:79] = (240, 240, 240)
    assert {(round(x), round(y)): kept for x, y, kept in rim_gate.small_things(render, drawing)}[(76, 15)] is False
    # the bound itself, a rule on the drawing's colours: 29 levels off the pavement is nothing kept, 30 is
    assert rim_gate.THING_KEPT_LEVELS == 30
    for levels, kept in ((29, False), (30, True)):
        drawing[40:47, 40:52] = np.array(DRAWN["road"]) - levels
        assert {(round(x), round(y)): k for x, y, k in rim_gate.small_things(render, drawing)}[(46, 43)] is kept


@pytest.mark.parametrize("case", ["too small", "too long", "a row of cars", "at the edge", "on lawn", "green", "faint",
                                  "among others"])
def test_what_is_no_small_thing(case):
    render, drawing = parking()
    box = {"too small": (40, 40, 46, 43), "too long": (30, 40, 67, 47), "at the edge": (8, 40, 20, 47)}.get(
        case, (40, 40, 52, 47))
    x0, y0, x1, y1 = box
    render[y0:y1, x0:x1] = (60, 140, 50) if case == "green" else (104, 103, 102) if case == "faint" else CAR
    if case == "a row of cars":  # 1 px apart: by eight neighbours still three blobs, 2 px apart in a line of 40 px
        for i in range(1, 3):
            render[40:47, 40 + 13 * i:52 + 13 * i] = CAR
        render[40:47, 52:53] = render[40:47, 65:66] = CAR
    if case == "on lawn":
        render[:] = LAWN
        render[y0:y1, x0:x1] = CAR
    if case == "among others":  # under 70 % of the ring is gray ground
        render[30:38, 30:62] = render[49:57, 30:62] = (60, 30, 30)
    things = rim_gate.small_things(render, drawing)
    assert [t for t in things if abs(t[0] - 45.5) < 3 and abs(t[1] - 43) < 3] == [], things
    # the same car by itself, 9 px from the edge, is one
    render, drawing = parking()
    render[40:47, 9:21] = CAR
    assert [(round(x), round(y), kept) for x, y, kept in rim_gate.small_things(render, drawing)] == [(14, 43, False)]


def test_frame_counts_are_the_measures_by_8_px_cell():
    cell = (1, 0)
    render, drawing = cut(RENDER, cell), cut(drawing_of(RENDER, PARTS), cell)
    counts = rim_gate.frame_counts(render, drawing)
    assert set(counts) == {*rim_gate.COUNTS, "things"}
    assert all(counts[k].shape == (32, 32) and counts[k].dtype == np.float64 for k in rim_gate.COUNTS)

    def by_cell(mask):
        return mask.reshape(32, 8, 32, 8).sum((1, 3))

    gray, green = rim_gate.lawn_on_pavement(render, drawing)
    pale, dark = rim_gate.pale_drawn_dark(render, drawing)
    assert np.array_equal(counts["gray"], by_cell(gray)) and np.array_equal(counts["gray_drawn_green"], by_cell(green))
    assert np.array_equal(counts["pale"], by_cell(pale)) and np.array_equal(counts["pale_drawn_dark"], by_cell(dark))
    assert np.array_equal(counts["green"], by_cell(rim_gate.tones(render)[2]))
    assert np.array_equal(counts["still"], np.kron(rim_gate.still_render(render, drawing), np.ones((2, 2))))
    assert counts["things"] == rim_gate.small_things(render, drawing) and len(counts["things"]) > 20
    # the town as it was laid out: its gray is the render's neutral gray, its roofs the pale, its lawns the green
    assert np.array_equal(gray, cut(PARTS["gray"], cell))
    assert np.array_equal(pale, cut(box_mask(PARTS["roofs"]), cell))
    assert np.array_equal(rim_gate.tones(render)[2], cut(PARTS["lawn"] & ~box_mask(PARTS["roofs"]), cell))
    assert 0.040 < green.sum() / gray.sum() < 0.046 and dark.sum() / pale.sum() == pytest.approx(8 / 560)
    assert counts["still"].sum() == 0
    # the same on pictures of every tone: the counts are the measures, whatever the picture holds
    rng = np.random.default_rng(3)
    for _ in range(3):
        a, b = (rng.integers(0, 256, (64, 64, 3)).astype(np.uint8) // 16 * 17 for _ in range(2))
        # half of each in grays, which random colours hardly ever are
        a[:32], b[:, 32:] = np.sort(a[:32], axis=2)[..., [1, 1, 1]], np.sort(b[:, 32:], axis=2)[..., [1, 1, 1]]
        mine = rim_gate.frame_counts(a, b)
        (gray, green), (pale, dark) = rim_gate.lawn_on_pavement(a, b), rim_gate.pale_drawn_dark(a, b)
        assert min(gray.sum(), green.sum(), pale.sum(), dark.sum()) > 20
        for key, mask in (("gray", gray), ("gray_drawn_green", green), ("pale", pale), ("pale_drawn_dark", dark)):
            assert np.array_equal(mine[key], mask.reshape(8, 8, 8, 8).sum((1, 3))), key
    # an alpha channel is no colour, and a picture is cut into whole 16 px blocks
    alpha = np.dstack([render, np.full(render.shape[:2], 255, np.uint8)])
    assert np.array_equal(rim_gate.frame_counts(alpha, np.dstack([drawing, alpha[..., 3]]))["gray"], counts["gray"])
    with pytest.raises(ValueError, match="differ in size"):
        rim_gate.frame_counts(render, drawing[:128])
    with pytest.raises(ValueError, match="no multiple of 16 px"):
        rim_gate.frame_counts(render[:250, :250], drawing[:250, :250])


# The numbers on counts made by hand: every cell alike, so that each number is known beforehand


def even(lattice=TOWN, px=PX):
    """Counts of a drawing that treats every 8 px cell alike: 40 px of gray
    with 2 of them drawn green, 8 pale px with 0.1 drawn dark, 10 px green
    in the render, no block still render, and a small thing in every fourth
    cell each way, three of four kept."""
    per = px // 8
    one = np.ones((per, per))
    things = [(x * 8 + 4.0, y * 8 + 4.0, bool((x // 4 + y // 2) % 4))
              for y in range(2, per, 4) for x in range(2, per, 4)]
    return {name_of(cell): {"gray": 40 * one, "gray_drawn_green": 2 * one, "pale": 8 * one,
                            "pale_drawn_dark": 0.1 * one, "green": 10 * one, "still": 0 * one, "things": list(things)}
            for cell in lattice}


def strike(counts, where, lattice=TOWN, px=PX, kept=None, **values):
    """Set counts in the cells of the bool map `where` (one cell per 8 px on
    the lattice's rectangle), and `kept` for the small things there."""
    per = px // 8
    c0, r0 = min(c for c, _ in lattice), min(r for _, r in lattice)
    for cell in lattice:
        here = where[(cell[1] - r0) * per:(cell[1] - r0 + 1) * per, (cell[0] - c0) * per:(cell[0] - c0 + 1) * per]
        mine = counts[name_of(cell)]
        for key, value in values.items():
            mine[key] = np.where(here, value, mine[key])
        if kept is not None:
            mine["things"] = [(x, y, kept if here[int(y // 8), int(x // 8)] else k) for x, y, k in mine["things"]]
    return counts


FAR = open_px(TOWN, at=8)
OTHER_CELLS = frames_mask(TOWN, [cell for cell in TOWN if cell not in CONTROL], at=8)


def between(lo, hi):
    return OTHER_CELLS & (FAR >= lo) & (FAR < hi)


def side_strip(cell, side, deep, px=PX):
    """The outer `deep` px of one side of a frame, as a map of 8 px cells."""
    per, d = px // 8, deep // 8
    c, r = cell
    out = np.zeros((5 * per, 5 * per), bool)
    ys, xs = slice(r * per, (r + 1) * per), slice(c * per, (c + 1) * per)
    if side in "UD":
        ys = slice(r * per, r * per + d) if side == "U" else slice((r + 1) * per - d, (r + 1) * per)
    else:
        xs = slice(c * per, c * per + d) if side == "L" else slice((c + 1) * per - d, (c + 1) * per)
    out[ys, xs] = True
    return out


def gate(counts, lattice=TOWN):
    return rim_gate.rim_against_middle(cells_of(lattice), counts)


def test_a_drawing_that_treats_every_cell_alike_gives_one_throughout():
    got = gate(even())
    assert got["word"] == "QUIET" and got["look"] == [] and got["not_measured"] == [] and marks(got) == WITHIN
    assert got["frames"] == 21 and got["frame_px"] == 256
    assert got["control_frames"] == [name_of(c) for c in sorted(CONTROL)]
    assert got["zones_px"] == {"rim": 96.0, "rim_small_things": 112.0, "band": [192.0, 256.0], "inner_from": 192.0,
                               "fringe": [16.0, 64.0], "side_strip": 64.0, "pale_side_strip": 96.0}
    lawn, pale, things, still = (got[k] for k in PARTS_IN_ORDER)
    for key in ("rim_over_band", "rim_against_control", "band_against_control", "inner_against_control",
                "control_against_control", "outer_64_over_next_192", "highest_control_strip", "sides_median"):
        assert lawn[key] == pytest.approx(1.0), key
    assert lawn["rim_share"] == lawn["rim_expected"] == lawn["control_share"] == pytest.approx(0.05)
    assert lawn["rim_gray_px"] == 40 * between(0, 96).sum() and lawn["rim_gray_unmatched"] == 0.0
    # twenty open sides and the control frames' own twenty strips, each with ground enough to be counted
    assert (lawn["sides_judged"], lawn["control_strips"], pale["sides_judged"]) == (20, 20, 20)
    assert sorted((s["frame"], s["side"]) for s in lawn["sides"]) == sorted(
        (name_of((c, r)), side) for c, r in TOWN if (c, r) not in CONTROL
        for side, (dc, dr) in rim_gate.SIDES.items() if (c + dc, r + dr) not in TOWN)
    assert all(pale[k] == pytest.approx(0.0125) for k in ("rim", "inner", "control"))
    assert pale["rim_pale_px"] == 8 * between(0, 96).sum()
    assert (pale["bar"], pale["side_bar"], pale["sides_raised"]) == (0.045, 0.04, 0)
    assert things["rim_over_inner"] == pytest.approx(1.0, abs=0.05) and things["control"] == 0.75
    assert things["rim_things"] + things["inner_things"] < 16 * 64 and things["control_things"] == 5 * 64
    assert still == {"rim": 0.0, "control": 0.0, "limit": 0.01, "mark": "within"}
    assert got["control"]["outside"] == ["lawn_on_pavement"]  # 5 % where the paid drawings have 4.0 to 4.6


@pytest.mark.parametrize("lo, hi, rim, band, inner", [
    (0, 96, 2.0, 1.0, 1.0),  # the rim
    (96, 192, 1.0, 1.0, 1.0),  # between rim and band: in neither
    (192, 256, 1.0, 2.0, None),  # the band
    (256, 1000, 1.0, 1.0, None),  # beyond the band: the far corners of the four frames that touch a corner only
    (192, 1000, 1.0, 2.0, 2.0),  # the inner zone
])
def test_lawn_on_pavement_is_the_rim_over_the_band_each_over_the_control_frames(lo, hi, rim, band, inner):
    got = gate(strike(even(), between(lo, hi), gray_drawn_green=4.0))["lawn_on_pavement"]
    assert got["rim_against_control"] == pytest.approx(rim) and got["band_against_control"] == pytest.approx(band)
    assert got["rim_over_band"] == pytest.approx(rim / band) and got["control_share"] == pytest.approx(0.05)
    assert got["mark"] == ("over" if rim / band > 1.15 else "within")
    if inner is not None:
        assert got["inner_against_control"] == pytest.approx(inner)
    else:
        assert 1.0 < got["inner_against_control"] < 2.0
    # the limit itself: 1.15 is within, a little more is over
    at = gate(strike(even(), between(0, 96), gray_drawn_green=2.3))["lawn_on_pavement"]
    assert at["rim_over_band"] == pytest.approx(1.15)
    assert at["mark"] == ("within" if at["rim_over_band"] <= 1.15 else "over")
    assert gate(strike(even(), between(0, 96), gray_drawn_green=2.32))["lawn_on_pavement"]["mark"] == "over"


def test_what_the_control_frames_do_everywhere_is_no_fault_of_the_rim():
    """Twice the green on all the map's gray: the control frames set the rate."""
    got = gate(strike(even(), frames_mask(TOWN, TOWN, at=8), gray_drawn_green=4.0))
    assert got["lawn_on_pavement"]["rim_over_band"] == pytest.approx(1.0) and got["word"] == "QUIET"
    assert got["lawn_on_pavement"]["control_share"] == pytest.approx(0.10)
    # ... and green in the control frames alone lowers the rim and the band alike
    got = gate(strike(even(), frames_mask(TOWN, CONTROL, at=8), gray_drawn_green=4.0))["lawn_on_pavement"]
    assert got["rim_against_control"] == got["band_against_control"] == pytest.approx(0.5)
    assert got["rim_over_band"] == pytest.approx(1.0) and got["sides_raised"] == 0


def test_the_outermost_strip_is_held_against_the_next():
    got = gate(strike(even(), between(0, 16), gray_drawn_green=4.0))["lawn_on_pavement"]
    assert got["outer_64_over_next_192"] == pytest.approx(2.0)
    got = gate(strike(even(), between(16, 64), gray_drawn_green=4.0))["lawn_on_pavement"]
    assert got["outer_64_over_next_192"] == pytest.approx(0.5)


OPEN_SIDES = [((2, 0), "U"), ((0, 2), "L"), ((4, 2), "R"), ((2, 4), "D"), ((1, 0), "L"), ((3, 4), "R")]


@pytest.mark.parametrize("raised", [0, 3, 4, 6])
def test_open_sides_a_quarter_above_the_control_frames_own_strips_are_counted_one_by_one(raised):
    counts = even()
    # one control strip a tenth greener than the rest: the bar the open sides are held against
    strike(counts, side_strip((2, 2), "U", 64), gray_drawn_green=2.2)
    for cell, side in OPEN_SIDES[:raised]:
        strike(counts, side_strip(cell, side, 64), gray_drawn_green=2.8)
    # an open side a fifth above the bar, one as green as that control strip, and one just under it: none counts
    strike(counts, side_strip((1, 4), "D", 64), gray_drawn_green=2.6)
    strike(counts, side_strip((4, 1), "R", 64), gray_drawn_green=2.2)
    strike(counts, side_strip((0, 3), "L", 64), gray_drawn_green=2.1)
    lawn = gate(counts)["lawn_on_pavement"]
    bar = lawn["highest_control_strip"]
    assert 1.09 < bar < 1.1 and lawn["control_strips"] == 20 and lawn["sides_judged"] == 20
    assert lawn["side_margin"] == rim_gate.SIDE_MARGIN == 0.25
    assert sorted((s["frame"], s["side"]) for s in lawn["sides"] if s["raised"]) == sorted(
        (name_of(cell), side) for cell, side in OPEN_SIDES[:raised])
    assert lawn["sides_raised"] == raised and lawn["sides_mark"] == ("over" if raised > 3 else "within")
    # above and below against left and right: the first two of the six are U and L, the fourth D, the others L and R
    above_below = (raised > 0) + (raised > 3)
    assert lawn["sides_by_axis"] == {"UD": [above_below, 10], "LR": [raised - above_below, 10]}
    by_side = {(s["frame"], s["side"]): s for s in lawn["sides"]}
    assert by_side[("frame_04_01", "R")]["against_control"] == pytest.approx(bar)
    assert by_side[("frame_00_03", "L")]["against_control"] < bar
    # above the bar at all, as cause-check's gate.py counted them: the raised ones and the one a fifth above it,
    # which a second drawing of the same layout may as well show under the bar
    near = by_side[("frame_01_04", "D")]
    assert bar + 0.15 < near["against_control"] < bar + 0.25 and near["above_bar"] and not near["raised"]
    # (the last two of the six are frames with two open sides: their other strip shares a corner square with the
    # raised one, which lifts it over the bar and not a quarter over it)
    assert lawn["sides_above_bar"] == raised + 1 + (2 if raised == 6 else 0)
    assert not by_side[("frame_04_01", "R")]["above_bar"] and not by_side[("frame_00_03", "L")]["above_bar"]
    # every side comes with the shares its ratio is made of
    assert near["share"] == pytest.approx(2.6 / 40) and near["expected"] == pytest.approx(lawn["control_share"])
    assert near["against_control"] == near["share"] / near["expected"] and near["gray_px"] == 40 * 8 * 32
    # the margin itself: 0.24 above the bar is not counted, 0.26 is
    for above, counted in ((0.24, 0), (0.26, 1)):
        edge = strike(even(), side_strip((2, 2), "U", 64), gray_drawn_green=2.2)
        strike(edge, side_strip((2, 0), "U", 64), gray_drawn_green=(bar + above) * lawn["control_share"] * 40)
        got = gate(edge)["lawn_on_pavement"]
        assert got["highest_control_strip"] == pytest.approx(bar)
        assert (got["sides_raised"], got["sides_above_bar"]) == (counted, 1)
    # the pooled number may be within while the sides say LOOK: the second drawing's case
    if raised == 4:
        assert lawn["mark"] == "within" and gate(counts)["look"] == ["lawn_on_pavement"]
    # a strip deeper than 64 px is another strip: green behind the strip raises no side
    behind = gate(strike(even(), side_strip((2, 0), "U", 128) & ~side_strip((2, 0), "U", 64), gray_drawn_green=20.0))
    assert behind["lawn_on_pavement"]["sides_raised"] == 0
    # an inner side of a frame at the rim is no open side: (2, 0) faces the control frame (2, 1) below
    inner_side = gate(strike(even(), side_strip((2, 0), "D", 64), gray_drawn_green=20.0))["lawn_on_pavement"]
    assert inner_side["sides_raised"] == 0 and inner_side["band_against_control"] > 1.5


def test_a_side_needs_ground_enough_to_be_counted():
    counts = strike(even(), side_strip((2, 0), "U", 64), gray=1.0, gray_drawn_green=1.0)  # 256 px of gray: under 312
    lawn = gate(counts)["lawn_on_pavement"]
    assert lawn["sides_judged"] == 19 and ("frame_02_00", "U") not in {(s["frame"], s["side"]) for s in lawn["sides"]}
    counts = strike(even(), side_strip((2, 0), "U", 96), pale=0.5, pale_drawn_dark=0.5)  # 192 px: just enough
    pale = gate(counts)["pale_drawn_dark"]
    assert pale["sides_judged"] == 20 and pale["sides_raised"] == 1
    counts = strike(even(), side_strip((2, 0), "U", 96), pale=0.25, pale_drawn_dark=0.25)  # 96 px
    assert gate(counts)["pale_drawn_dark"]["sides_judged"] == 19
    # a control frame's strip with as little gray sets no bar, however green it is: all of this one's gray is
    # green, twenty times the control frames' share (the bar is the strip beside it, which holds its corner square)
    got = gate(strike(even(), side_strip((2, 2), "U", 64), gray=1.0, gray_drawn_green=1.0))
    lawn = got["lawn_on_pavement"]
    assert lawn["control_strips"] == 19 and 1.0 < lawn["highest_control_strip"] < 1.2 and lawn["sides_raised"] == 0
    assert ("frame_02_02", "U") not in {(s["frame"], s["side"])
                                        for s in got["shares"]["lawn_on_pavement"]["control_strips"]}
    # at Media's size the same strips ask for 5,000 px of gray and 3,000 pale px
    assert (rim_gate.SIDE_MIN_GRAY_PX, rim_gate.PALE_SIDE_MIN_PX, rim_gate.KIND_MIN_PX) == (5000, 3000, 3000)


FOUR = [(c, r) for r in range(4) for c in range(4)]  # a full block: four control frames, sixteen open sides


def test_the_count_of_raised_lawn_sides_is_no_reason_to_look_with_few_control_frames():
    """The bar is the highest of the control frames' strips, and above the
    highest of few strips a sound drawing's sides lie by chance: under five
    control frames the sides are counted and named, and say nothing."""
    assert rim_gate.SIDES_MIN_CONTROL_FRAMES == 5
    sides = [((1, 0), "U"), ((2, 0), "U"), ((3, 0), "U"), ((0, 1), "L"), ((0, 2), "L")]  # open on both lattices

    def struck(lattice, control):
        counts = strike(even(lattice), side_strip(control, "U", 64), lattice, gray_drawn_green=2.2)
        for cell, side in sides:
            strike(counts, side_strip(cell, side, 64), lattice, gray_drawn_green=2.9)
        return gate(counts, lattice)

    got = struck(FOUR, (1, 1))
    lawn = got["lawn_on_pavement"]
    assert len(got["control_frames"]) == 4 and lawn["control_strips"] == 16 and lawn["sides_judged"] == 16
    # (above the bar at all is one side more: the corner frame's other strip, which shares a corner square)
    assert (lawn["sides_raised"], lawn["sides_above_bar"], lawn["sides_limit"]) == (5, 6, 3)
    assert lawn["sides_mark"] == "not judged" and lawn["sides_min_control_frames"] == 5
    assert sorted((s["frame"], s["side"]) for s in lawn["sides"] if s["raised"]) == sorted(
        (name_of(cell), side) for cell, side in sides)
    # counted, and neither LOOK nor a number that was not measured
    assert lawn["mark"] == "within" and got["look"] == [] and got["not_measured"] == [] and got["word"] == "QUIET"
    # the same five sides on the town, which has five control frames, say LOOK
    got = struck(TOWN, (2, 2))
    lawn = got["lawn_on_pavement"]
    assert len(got["control_frames"]) == 5 and lawn["sides_raised"] == 5 and lawn["mark"] == "within"
    assert lawn["sides_mark"] == "over" and got["look"] == ["lawn_on_pavement"] and got["word"] == "LOOK"
    # the pooled number is held against its limit however few the control frames are, and so are the pale sides
    green = gate(strike(even(FOUR), frames_mask(FOUR, FOUR, at=8) & (open_px(FOUR, at=8) < 96), FOUR,
                        gray_drawn_green=4.0, pale_drawn_dark=4.0), FOUR)
    assert green["lawn_on_pavement"]["mark"] == "over" and green["lawn_on_pavement"]["sides_mark"] == "not judged"
    assert green["pale_drawn_dark"]["sides_mark"] == "over" and green["look"] == ["pale_drawn_dark", "lawn_on_pavement"]


def test_control_frames_that_draw_none_of_their_gray_green_do_not_hide_a_green_rim():
    """Nothing is expected then, and a share cannot be divided by nothing.
    The rim's own share is held against the most a middle shows in the paid
    drawings (4.6 %), and each open side's with it."""
    middle = frames_mask(TOWN, CONTROL, at=8)
    assert rim_gate.LAWN_TOP == rim_gate.CONTROL_RANGES["lawn_on_pavement"][1] == 0.046
    # half the rim's gray drawn green and none of the control frames': the rim's pavement is lawn
    got = gate(strike(strike(even(), middle, gray_drawn_green=0.0), between(0, 96), gray_drawn_green=20.0))
    lawn = got["lawn_on_pavement"]
    assert lawn["rim_over_band"] is None and lawn["rim_against_control"] is None and lawn["rim_expected"] == 0.0
    assert lawn["rim_share"] == pytest.approx(0.5) and lawn["control_share"] == 0.0
    assert (lawn["mark"], lawn["own_share_held"], lawn["top"]) == ("over", True, 0.046)
    assert lawn["no_ratio"] == "the control frames draw none of their gray green"
    # its sides are counted, each by its own share: the control frames have no strip to set a bar
    assert lawn["highest_control_strip"] is None and lawn["control_strips"] == 0 and lawn["sides_median"] is None
    assert (lawn["sides_judged"], lawn["sides_raised"], lawn["sides_above_bar"]) == (20, 20, 0)
    assert lawn["sides_mark"] == "over" and lawn["sides_by_axis"] == {"UD": [10, 10], "LR": [10, 10]}
    assert all(s["against_control"] is None and s["share"] == pytest.approx(0.5) and s["raised"] for s in lawn["sides"])
    assert got["look"] == ["lawn_on_pavement"] and got["not_measured"] == [] and got["word"] == "LOOK"
    assert got["control"]["lawn_on_pavement"] == 0.0 and "lawn_on_pavement" in got["control"]["outside"]
    # the top of the range is the bar: 4.5 % of the gray drawn green is what a middle shows, 4.75 % is more
    for green, mark in ((1.8, "not measured"), (1.9, "over")):
        got = gate(strike(strike(even(), middle, gray_drawn_green=0.0), OTHER_CELLS, gray_drawn_green=green))
        lawn = got["lawn_on_pavement"]
        assert lawn["mark"] == mark and lawn["own_share_held"] and lawn["rim_share"] == pytest.approx(green / 40)
        assert (lawn["sides_raised"], lawn["sides_mark"]) == ((20, "over") if mark == "over" else (0, "within"))
        assert got["word"] == ("LOOK" if mark == "over" else "QUIET")
        assert got["not_measured"] == ([] if mark == "over" else ["lawn_on_pavement"])
    # one side alone over it is one side raised
    one = gate(strike(strike(even(), frames_mask(TOWN, TOWN, at=8), gray_drawn_green=0.0),
                      side_strip((2, 0), "U", 64), gray_drawn_green=20.0))["lawn_on_pavement"]
    assert [(s["frame"], s["side"]) for s in one["sides"] if s["raised"]] == [("frame_02_00", "U")]
    assert (one["sides_raised"], one["sides_mark"]) == (1, "within")
    # control frames that draw 1 px in 4,000 green give a ratio, and it says the same of that rim: no edge at nought
    got = gate(strike(strike(even(), middle, gray_drawn_green=0.01), between(0, 96), gray_drawn_green=20.0))
    lawn = got["lawn_on_pavement"]
    assert lawn["rim_over_band"] == pytest.approx(10.0) and lawn["mark"] == "over" and lawn["no_ratio"] is None
    assert lawn["own_share_held"] is False and got["word"] == "LOOK"


def test_a_band_that_draws_none_of_its_gray_green_is_under_any_green_of_the_rims():
    """The other share rim over band is divided by."""
    got = gate(strike(even(), between(192, 256), gray_drawn_green=0.0))
    lawn = got["lawn_on_pavement"]
    assert lawn["band_against_control"] == 0.0 and lawn["rim_against_control"] == pytest.approx(1.0)
    assert lawn["rim_over_band"] is None and (lawn["mark"], lawn["own_share_held"]) == ("over", False)
    assert lawn["no_ratio"] == "the band draws none of its gray green"
    assert got["look"] == ["lawn_on_pavement"] and got["not_measured"] == [] and got["word"] == "LOOK"
    # as it is over a band that draws a thousandth of a pixel in each cell green
    hardly = gate(strike(even(), between(192, 256), gray_drawn_green=0.001))["lawn_on_pavement"]
    assert hardly["rim_over_band"] > 1000 and hardly["mark"] == "over" and hardly["no_ratio"] is None
    # a rim that draws none either has nothing over the band, and a band without gray is no band
    for struck, why in ((strike(even(), between(0, 96) | between(192, 256), gray_drawn_green=0.0),
                         "neither the rim nor the band draws any of its gray green"),
                        (strike(even(), between(192, 256), gray=0.0, gray_drawn_green=0.0),
                         "the band holds no neutral gray")):
        got = gate(struck)
        lawn = got["lawn_on_pavement"]
        assert lawn["rim_over_band"] is None and (lawn["mark"], lawn["no_ratio"]) == ("not measured", why)
        assert got["not_measured"] == ["lawn_on_pavement"] and got["look"] == [] and got["word"] == "QUIET"


@pytest.mark.parametrize("lo, hi, share", [(0, 96, 0.5), (96, 192, 0.0125), (192, 1000, 0.0125)])
def test_pale_drawn_dark_is_the_share_within_the_rim(lo, hi, share):
    got = gate(strike(even(), between(lo, hi), pale_drawn_dark=4.0))
    pale = got["pale_drawn_dark"]
    assert pale["rim"] == pytest.approx(share) and pale["control"] == pytest.approx(0.0125)
    assert pale["inner"] == pytest.approx(0.5 if lo == 192 else 0.0125)
    assert pale["mark"] == ("over" if lo == 0 else "within") and (got["word"] == "LOOK") == (lo == 0)
    # its sides are the outer 96 px: all twenty where the rim is struck, none where the ground further in is
    assert pale["sides_raised"] == (20 if lo == 0 else 0) and pale["sides_mark"] == ("over" if lo == 0 else "within")
    # the limit: 4.5 % is within, more is over
    assert gate(strike(even(), between(0, 96), pale_drawn_dark=0.36))["pale_drawn_dark"]["mark"] == "within"
    assert gate(strike(even(), between(0, 96), pale_drawn_dark=0.37))["pale_drawn_dark"]["mark"] == "over"


@pytest.mark.parametrize("sides", [4, 5])
def test_pale_sides_over_four_percent_are_counted(sides):
    counts = even()
    for cell, side in OPEN_SIDES[:sides]:
        strike(counts, side_strip(cell, side, 96) & ~side_strip(cell, side, 88), pale_drawn_dark=4.4)
    strike(counts, side_strip((4, 1), "R", 96) & ~side_strip((4, 1), "R", 88), pale_drawn_dark=2.7)  # 3.96 %: not over
    pale = gate(counts)["pale_drawn_dark"]
    assert sorted((s["frame"], s["side"]) for s in pale["sides"] if s["raised"]) == sorted(
        (name_of(cell), side) for cell, side in OPEN_SIDES[:sides])
    assert pale["sides_raised"] == sides and pale["sides_mark"] == ("over" if sides > 4 else "within")
    by_side = {(s["frame"], s["side"]): s["share"] for s in pale["sides"]}
    assert by_side[("frame_02_00", "U")] == pytest.approx((11 * 0.1 + 4.4) / 96)
    assert by_side[("frame_04_01", "R")] == pytest.approx(3.8 / 96) and 0.039 < 3.8 / 96 < 0.04
    assert pale["rim"] < 0.045 and pale["mark"] == "within"  # the pooled share hides them


def test_pale_drawn_dark_is_held_against_the_control_frames_too():
    """The limits are shares. Where the middle itself draws pale things dark,
    the rim says LOOK only when it does so 2.8 times as often (4.5 % over
    1.6 %, the top of the control frames' range in the paid drawings), a
    side 2.5 times."""
    assert rim_gate.PALE_OVER_CONTROL == pytest.approx(2.8125) and rim_gate.PALE_SIDE_OVER_CONTROL == pytest.approx(2.5)
    everywhere = frames_mask(TOWN, TOWN, at=8)
    got = gate(strike(even(), everywhere, pale_drawn_dark=4.0))  # half of all pale ground drawn dark
    pale = got["pale_drawn_dark"]
    assert pale["rim"] == pale["control"] == pytest.approx(0.5) and pale["bar"] == pytest.approx(0.5 * 2.8125)
    assert (pale["mark"], pale["sides_mark"], pale["sides_raised"]) == ("within", "within", 0)
    assert got["word"] == "QUIET"
    assert got["control"]["outside"] == ["lawn_on_pavement", "pale_drawn_dark"]
    assert pale["rim_over_control"] == pytest.approx(1.0)
    # 2 % in the middle: the bar is 5.6 %, a side's 5 %
    for rim, mark in ((0.44, "within"), (0.46, "over")):
        counts = strike(strike(even(), everywhere, pale_drawn_dark=0.16), between(0, 96), pale_drawn_dark=rim)
        pale = gate(counts)["pale_drawn_dark"]
        assert pale["bar"] == pytest.approx(0.05625) and pale["side_bar"] == pytest.approx(0.05)
        assert pale["mark"] == mark
        assert pale["sides_raised"] == 20  # 5.5 % and more on every side
        # how many times the control frames' share the rim's is comes with the mark: 2.75 passes, and is said
        assert pale["rim_over_control"] == pytest.approx(rim / 0.16) == pale["rim"] / pale["control"]
    # in the control frames' own range and under it the limits stand as set
    for control in (0.0, 0.08, 0.128):
        pale = gate(strike(even(), everywhere, pale_drawn_dark=control))["pale_drawn_dark"]
        assert (pale["bar"], pale["side_bar"]) == pytest.approx((0.045, 0.04))
        assert pale["rim_over_control"] == (pytest.approx(1.0) if control else None)  # nothing to be a multiple of


@pytest.mark.parametrize("lo, hi, rim, inner", [(0, 112, 0.0, 0.75), (96, 112, None, 0.75), (112, 192, 0.75, 0.75),
                                                (192, 1000, 0.75, 0.0)])
def test_small_things_kept_is_the_rim_within_448_px_over_the_inner_zone(lo, hi, rim, inner):
    counts = strike(even(), between(lo, hi), kept=False)
    got = gate(counts)
    things = got["small_things_kept"]
    mine = [(k, FAR[int(y // 8) + r * 32, int(x // 8) + c * 32]) for (c, r) in TOWN if (c, r) not in CONTROL
            for x, y, k in counts[name_of((c, r))]["things"]]
    in_rim, in_inner = [k for k, far in mine if far < 112], [k for k, far in mine if far >= 192]
    assert things["rim_things"] == len(in_rim) and things["inner_things"] == len(in_inner)
    assert things["rim"] == pytest.approx(np.mean(in_rim)) and things["inner"] == pytest.approx(np.mean(in_inner))
    assert things["control"] == 0.75 and things["control_things"] == 320
    if rim is None:  # the strip between 96 and 112 px is rim for the small things, and for nothing else
        assert 0.5 < things["rim"] < 0.72 and things["rim_over_inner"] < 0.97
    else:
        assert things["rim"] == pytest.approx(rim, abs=0.05) and things["inner"] == pytest.approx(inner, abs=0.05)
    if inner == 0.0:
        assert things["rim_over_inner"] is None and things["mark"] == "not measured"
        assert got["not_measured"] == ["small_things_kept"] and got["word"] == "QUIET"
    else:
        assert things["rim_over_inner"] == pytest.approx(things["rim"] / things["inner"])
        assert things["mark"] == ("under" if things["rim_over_inner"] < 0.85 else "within")
        assert (got["look"] == ["small_things_kept"]) == (lo == 0)


def test_still_render_is_the_share_of_the_rims_blocks_and_takes_the_word_alone():
    got = gate(strike(even(), between(0, 96) & side_strip((2, 0), "U", 96), still=1.0))
    rim_cells = between(0, 96).sum()
    assert got["still_render"]["rim"] == pytest.approx(12 * 32 / rim_cells) and got["still_render"]["control"] == 0.0
    assert got["still_render"]["mark"] == "over" and got["look"] == ["still_render"]
    # 1 % is the limit: 69 of the rim's 6,976 cells are within it, 70 are over
    assert rim_cells == 6976
    for cells, mark in ((69, "within"), (70, "over")):
        some = np.zeros(between(0, 96).size, bool)
        some[np.flatnonzero(between(0, 96))[:cells]] = True
        few = gate(strike(even(), some.reshape(between(0, 96).shape), still=1.0))
        assert few["still_render"]["rim"] == pytest.approx(cells / rim_cells) and few["still_render"]["mark"] == mark
        assert few["word"] == ("QUIET" if cells == 69 else "LOOK")
    # blocks still render further in or in the control frames are not the rim's
    for where in (between(96, 1000), frames_mask(TOWN, CONTROL, at=8)):
        got = gate(strike(even(), where, still=1.0))
        assert got["still_render"]["rim"] == 0.0 and got["word"] == "QUIET"
    assert gate(strike(even(), frames_mask(TOWN, CONTROL, at=8), still=1.0))["still_render"]["control"] == 1.0
    # a held rim passes the other three, so with it nothing else is named: here it is green and dark as well
    held = gate(strike(even(), between(0, 96), still=1.0, gray_drawn_green=20.0, pale_drawn_dark=4.0))
    assert marks(held)["lawn_on_pavement"][0] == marks(held)["pale_drawn_dark"][0] == "over"
    assert held["look"] == ["still_render"] and held["word"] == "LOOK"


def kinds_of_ground(leafy, in_control=((2, 2),)):
    """Pavement in two kinds of ground: among lawns, where a fifth of it is
    drawn green, and in paved ground, where a fiftieth is. `leafy` says where
    the lawns are outside the control frames; of those, the frames
    `in_control` are leafy and the others paved."""
    counts = strike(even(), frames_mask(TOWN, TOWN, at=8), gray=40.0, green=0.0, gray_drawn_green=0.8)
    return strike(counts, leafy | frames_mask(TOWN, in_control, at=8), gray=16.0, green=48.0, gray_drawn_green=3.2)


def test_pavement_is_held_against_the_control_frames_ground_of_its_own_kind():
    """The rim leafy, the ground further in paved."""
    counts = kinds_of_ground(between(0, 96))
    lawn = gate(counts)["lawn_on_pavement"]
    # a fifth of the rim's gray is drawn green and a fiftieth of the band's: ten times as much, and no fault
    assert lawn["rim_share"] == pytest.approx(0.2) and 0.9 < lawn["rim_against_control"] < 1.1
    assert 0.9 < lawn["band_against_control"] < 1.1 and 0.9 < lawn["rim_over_band"] < 1.1 and lawn["mark"] == "within"
    assert lawn["rim_expected"] == pytest.approx(0.2, rel=0.1) and lawn["rim_gray_unmatched"] == 0.0
    # with the rim's pavement drawn green twice as often as the control frames draw theirs of that kind it shows
    twice = gate(strike(counts, between(0, 96), gray_drawn_green=6.4))["lawn_on_pavement"]
    assert twice["rim_against_control"] == pytest.approx(2 * lawn["rim_against_control"]) and twice["mark"] == "over"


def test_ground_of_a_kind_the_control_frames_lack_is_said():
    """It is expected to stay gray, which makes the rim look raised: the
    share of the rim's gray without like ground in the control frames comes
    with the number."""
    top = between(0, 96) & frames_mask(TOWN, [(1, 0), (2, 0), (3, 0)], at=8)
    lawn = gate(kinds_of_ground(top, in_control=()))["lawn_on_pavement"]
    assert 0.1 < lawn["rim_gray_unmatched"] < 0.2 and lawn["rim_against_control"] > 1.5 and lawn["mark"] == "over"
    assert gate(kinds_of_ground(top))["lawn_on_pavement"]["rim_gray_unmatched"] == 0.0
    # where all of the rim's gray is of such a kind nothing is expected of it, and there is no ratio. A fifth of
    # it drawn green is more than any middle of the paid drawings shows: its own share says LOOK
    leafy = kinds_of_ground(between(0, 96), in_control=())
    got = gate(leafy)
    lawn = got["lawn_on_pavement"]
    assert lawn["rim_gray_unmatched"] == 1.0 and lawn["rim_against_control"] is None and lawn["rim_over_band"] is None
    assert lawn["rim_share"] == pytest.approx(0.2) and (lawn["mark"], lawn["own_share_held"]) == ("over", True)
    assert lawn["no_ratio"] == "the control frames draw no ground like the rim's gray green"
    assert got["look"] == ["lawn_on_pavement"]
    # ... and a twenty-fifth of it is what a middle shows there: not measured
    got = gate(strike(leafy, between(0, 96), gray_drawn_green=0.64))
    assert got["lawn_on_pavement"]["rim_share"] == pytest.approx(0.04)
    assert got["lawn_on_pavement"]["mark"] == "not measured" and got["not_measured"] == ["lawn_on_pavement"]
    assert got["look"] == [] and got["word"] == "QUIET"


def test_what_cannot_be_measured_says_neither_look_nor_quiet():
    everywhere = frames_mask(TOWN, TOWN, at=8)
    # control frames that paint no pavement green give nothing to hold the rim against: a rim that draws as much
    # of its gray green as a middle of the paid drawings does (4.5 %) is not measured ...
    clean_middle = strike(strike(even(), everywhere, gray_drawn_green=1.8), frames_mask(TOWN, CONTROL, at=8),
                          gray_drawn_green=0.0)
    got = gate(clean_middle)
    lawn = got["lawn_on_pavement"]
    assert lawn["rim_over_band"] is None and lawn["rim_against_control"] is None
    assert lawn["highest_control_strip"] is None and lawn["rim_share"] == pytest.approx(0.045)
    assert (lawn["mark"], lawn["sides_mark"], lawn["sides_judged"], lawn["sides_raised"]) == (
        "not measured", "within", 20, 0)
    assert got["not_measured"] == ["lawn_on_pavement"] and got["look"] == [] and got["word"] == "QUIET"
    assert got["control"]["lawn_on_pavement"] == 0.0 and "lawn_on_pavement" in got["control"]["outside"]
    # ... and one that draws more of it green says LOOK (the same control frames under the even drawing's 5 %):
    # test_control_frames_that_draw_none_of_their_gray_green_do_not_hide_a_green_rim
    got = gate(strike(even(), frames_mask(TOWN, CONTROL, at=8), gray_drawn_green=0.0))
    assert got["lawn_on_pavement"]["mark"] == "over" and got["word"] == "LOOK"
    # control strips with too little gray to set a bar, under open sides that have a ratio: the sides not measured
    thin = strike(even(), frames_mask(TOWN, CONTROL, at=8), gray=1.0, gray_drawn_green=0.05)
    lawn = gate(thin)["lawn_on_pavement"]
    assert lawn["control_strips"] == 0 and lawn["highest_control_strip"] is None and lawn["sides_judged"] == 20
    assert lawn["sides_mark"] == "not measured" and lawn["sides_raised"] == 0 and lawn["mark"] == "within"
    # no pale ground at all, no gray at all, no small things
    got = gate(strike(even(), everywhere, pale=0.0, pale_drawn_dark=0.0))
    assert got["pale_drawn_dark"]["rim"] is None and got["pale_drawn_dark"]["mark"] == "not measured"
    assert got["control"]["pale_drawn_dark"] is None
    assert got["control"]["outside"] == ["lawn_on_pavement", "pale_drawn_dark"]
    got = gate(strike(even(), everywhere, gray=0.0, gray_drawn_green=0.0))
    assert got["lawn_on_pavement"]["mark"] == "not measured" and got["control"]["lawn_on_pavement"] is None
    assert got["lawn_on_pavement"]["no_ratio"] == "the rim holds no neutral gray"
    assert got["lawn_on_pavement"]["own_share_held"] is False
    counts = even()
    for mine in counts.values():
        mine["things"] = []
    got = gate(counts)
    assert got["small_things_kept"] == {"rim_over_inner": None, "limit": 0.85, "mark": "not measured", "rim": None,
                                        "rim_things": 0, "inner": None, "inner_things": 0, "control": None,
                                        "control_things": 0}
    assert got["not_measured"] == ["small_things_kept"] and got["word"] == "QUIET"
    # a number that says LOOK does so beside one that cannot be measured
    got = gate(strike(counts, between(0, 96), pale_drawn_dark=4.0))
    assert got["look"] == ["pale_drawn_dark"] and got["not_measured"] == ["small_things_kept"] and got["word"] == "LOOK"


def test_lattices_and_counts_that_cannot_be_compared_are_refused():
    with pytest.raises(ValueError, match="no frame has all eight neighbours"):
        gate(even(RING), RING)
    with pytest.raises(ValueError, match=r"no counts for 1 frame\(s\) of the lattice, e.g. \['frame_02_02'\]"):
        gate({k: v for k, v in even().items() if k != "frame_02_02"})
    counts = even()
    counts["frame_02_02"] = even(px=128)["frame_02_02"]
    with pytest.raises(ValueError, match="not all one size"):
        gate(counts)
    with pytest.raises(ValueError, match="multiple of 64 px"):
        gate(even(px=160))
    # a lattice elsewhere on the plane is the same lattice
    moved = [(c + 7, r + 3) for c, r in TOWN]
    here = gate(strike(even(), between(0, 96), gray_drawn_green=4.0))
    there = rim_gate.rim_against_middle({name_of(m): m for m in moved}, {
        name_of(m): v for m, v in zip(moved, strike(even(), between(0, 96), gray_drawn_green=4.0).values())})
    assert there["lawn_on_pavement"]["rim_over_band"] == here["lawn_on_pavement"]["rim_over_band"] == pytest.approx(2.0)
    assert there["control_frames"] == [name_of((c + 7, r + 3)) for c, r in sorted(CONTROL)]


def test_the_raw_shares_behind_every_ratio_come_with_the_numbers():
    """For a reader who would judge without the limits (a drawing made with a
    style file moves what the colour rules count): every ratio of the
    answer can be made again from "shares", and the rules are named."""
    everywhere = frames_mask(TOWN, TOWN, at=8)
    counts = strike(strike(even(), everywhere, pale_drawn_dark=1.0), between(0, 96), gray_drawn_green=4.0,
                    pale_drawn_dark=2.0)
    got = gate(strike(counts, between(192, 256), gray_drawn_green=3.0))
    shares = got["shares"]
    assert set(shares) == set(rim_gate.MEASURES)
    lawn, raw = got["lawn_on_pavement"], shares["lawn_on_pavement"]
    zones = ("rim", "band", "inner", "control", "outermost", "next")
    assert set(raw) == {*zones, "control_strips", "kind_steps", "kinds"}
    for zone in zones:
        part = raw[zone]
        assert set(part) == {"gray_px", "drawn_green_px", "share", "expected", "against_control"}
        assert part["share"] == part["drawn_green_px"] / part["gray_px"] and part["expected"] == pytest.approx(0.05)
        assert part["against_control"] == part["share"] / part["expected"]
    assert (raw["rim"]["share"], raw["band"]["share"], raw["control"]["share"]) == pytest.approx((0.1, 0.075, 0.05))
    assert lawn["rim_over_band"] == raw["rim"]["against_control"] / raw["band"]["against_control"]
    assert lawn["rim_over_band"] == pytest.approx(4 / 3)
    assert lawn["outer_64_over_next_192"] == raw["outermost"]["against_control"] / raw["next"]["against_control"]
    assert (lawn["rim_share"], lawn["rim_expected"], lawn["rim_gray_px"], lawn["control_share"]) == (
        raw["rim"]["share"], raw["rim"]["expected"], raw["rim"]["gray_px"], raw["control"]["share"])
    assert raw["rim"]["gray_px"] == 40 * between(0, 96).sum() and raw["control"]["gray_px"] == 40 * 5 * 1024
    # the control frames' strips one by one, and what the control frames do with each kind of ground
    strips = raw["control_strips"]
    assert len(strips) == lawn["control_strips"] == 20
    assert max(s["against_control"] for s in strips) == lawn["highest_control_strip"]
    assert all(set(s) == {"frame", "side", "gray_px", "drawn_green_px", "share", "expected", "against_control"}
               and s["frame"] in got["control_frames"] for s in strips)
    assert raw["kind_steps"] == {"render_green_share": [0.10, 0.25, 0.45, 0.65], "render_gray_share": [0.10, 0.30],
                                 "within_px": 136}
    kinds = raw["kinds"]
    assert len(kinds) == 15 and sum(k["control_gray_px"] for k in kinds) == raw["control"]["gray_px"]
    assert sum(k["rim_gray_px"] for k in kinds) == raw["rim"]["gray_px"]
    held = [k for k in kinds if k["control_gray_px"]]
    # every cell of the even drawing is one kind of ground: 10 of 64 px green, 40 neutral gray
    assert len(held) == 1 and (held[0]["render_green_step"], held[0]["render_gray_step"]) == (1, 2)
    assert held[0]["rate"] == pytest.approx(0.05) and held[0]["rate_of"] == "its own"
    assert held[0]["control_drawn_green_px"] == 2 * 5 * 1024
    assert {k["rate_of"] for k in kinds if k["render_green_step"] != 1} == {"no such ground"}
    assert {k["rate_of"] for k in kinds if k["render_green_step"] == 1 and not k["control_gray_px"]} == {
        "its green step"}
    # pale drawn dark, small things and still render: shares with what they are shares of
    pale, raw = got["pale_drawn_dark"], shares["pale_drawn_dark"]
    assert set(raw) == {"rim", "inner", "control"}
    assert all(set(v) == {"pale_px", "drawn_dark_px", "share"} and v["share"] == v["drawn_dark_px"] / v["pale_px"]
               for v in raw.values())
    assert (pale["rim"], pale["inner"], pale["control"]) == tuple(raw[k]["share"] for k in ("rim", "inner", "control"))
    assert pale["rim_over_control"] == raw["rim"]["share"] / raw["control"]["share"] == 2.0
    things, raw = got["small_things_kept"], shares["small_things_kept"]
    assert all(set(v) == {"things", "kept", "share"} and v["share"] == v["kept"] / v["things"] for v in raw.values())
    assert things["rim_over_inner"] == raw["rim"]["share"] / raw["inner"]["share"]
    assert (things["rim_things"], things["control_things"]) == (raw["rim"]["things"], raw["control"]["things"])
    raw = shares["still_render"]
    assert raw["rim"] == {"cells": int(between(0, 96).sum()), "still_cells": 0, "share": 0.0}
    assert raw["control"] == {"cells": 5 * 1024, "still_cells": 0, "share": 0.0}
    # the rules the shares were counted by: those read in the drawing are the ones a style moves
    assert got["colour_rules"] == {
        "read_in_the_drawing": {"green_over": 25, "dark_luma": 100, "thing_kept_levels": 30, "still_levels": 4.0},
        "read_in_the_render": {"gray_saturation": 0.08, "gray_luma": [70, 200], "gray_red_blue": 10, "pale_luma": 165,
                               "pale_saturation": 0.18}}
    assert json.loads(json.dumps(got, allow_nan=False)) == got  # a report can hold all of it as it is


# The made-up town, from its pixels


def test_a_sound_drawing_of_the_town_is_quiet_with_the_paid_drawings_control_numbers(sound):
    assert sound["word"] == "QUIET" and sound["look"] == [] and sound["not_measured"] == [] and marks(sound) == WITHIN
    assert sound["control"]["outside"] == []
    assert sound["control"]["lawn_on_pavement"] == pytest.approx(0.043, abs=0.001)
    assert sound["control"]["pale_drawn_dark"] == pytest.approx(8 / 560, abs=0.001)
    assert sound["control"]["small_things_kept"] == 0.75
    lawn, pale, things = sound["lawn_on_pavement"], sound["pale_drawn_dark"], sound["small_things_kept"]
    assert lawn["rim_over_band"] == pytest.approx(1.0, abs=0.05)
    assert lawn["sides_raised"] <= 1 and lawn["sides_judged"] == 20
    assert pale["rim"] == pytest.approx(8 / 560, abs=0.002) and pale["sides_raised"] == 0 and pale["sides_judged"] >= 15
    assert things["rim_over_inner"] == pytest.approx(1.0, abs=0.03)
    assert min(things["rim_things"], things["inner_things"], things["control_things"]) > 100
    assert sound["still_render"]["rim"] == 0.0 and lawn["rim_gray_unmatched"] == 0.0


@pytest.mark.parametrize("fault", FAULTS)
def test_each_fault_in_the_rim_of_the_town_says_look_by_its_own_number(sound, fault):
    got = numbers(RENDER, drawing_of(RENDER, PARTS, **{fault: RIM}))
    assert got["word"] == "LOOK" and got["look"] == [FAULTS[fault]]
    # the control frames are as they were: the comparison is as fair as before
    assert got["control"] == sound["control"]
    lawn, pale, things, still = (got[k] for k in PARTS_IN_ORDER)
    if fault == "green":
        assert lawn["rim_over_band"] > 5 and lawn["mark"] == "over" and lawn["sides_raised"] == 20
        assert lawn["band_against_control"] == sound["lawn_on_pavement"]["band_against_control"]
    elif fault == "dark":
        assert 0.4 < pale["rim"] < 0.6 and pale["mark"] == "over" and pale["sides_raised"] > 10
        assert pale["inner"] == sound["pale_drawn_dark"]["inner"] < 0.016
    elif fault == "gone":
        assert things["rim"] == pytest.approx(0.25, abs=0.01) and things["rim_over_inner"] < 0.4
        assert things["mark"] == "under"
        assert things["inner"] == sound["small_things_kept"]["inner"]
    else:
        assert still["rim"] > 0.9 and still["mark"] == "over" and still["control"] == 0.0
    # each fault moves its own number and leaves the other three where the sound drawing has them
    # (a rim handed back as the render moves all four: it has none of the drawing's green, dark marks or gaps)
    for other in set() if fault == "still" else set(FAULTS.values()) - {FAULTS[fault], "still_render"}:
        assert got[other] == sound[other], other


def test_the_same_faults_everywhere_in_the_town_are_quiet_and_the_control_frames_show_them(sound):
    got = numbers(RENDER, drawing_of(RENDER, PARTS, green=EVERYWHERE, dark=EVERYWHERE, gone=EVERYWHERE))
    assert got["word"] == "QUIET" and got["look"] == [] and got["not_measured"] == [] and marks(got) == WITHIN
    # ... the rim reads the ground as the middle does, and the middle not as in the paid drawings
    assert got["control"]["outside"] == ["lawn_on_pavement", "pale_drawn_dark", "small_things_kept"]
    assert got["control"]["lawn_on_pavement"] > 0.2 and got["control"]["pale_drawn_dark"] > 0.4
    assert got["control"]["small_things_kept"] == 0.25
    assert got["lawn_on_pavement"]["rim_over_band"] == pytest.approx(1.0, abs=0.05)
    assert got["small_things_kept"]["rim_over_inner"] == pytest.approx(1.0, abs=0.05)
    assert got["pale_drawn_dark"]["rim"] > 0.4 and got["pale_drawn_dark"]["bar"] > 1.0
    # the same three in the middle alone: no fault of the rim either
    got = numbers(RENDER, drawing_of(RENDER, PARTS, green=MIDDLE, dark=MIDDLE, gone=MIDDLE))
    assert got["word"] == "QUIET"
    assert got["control"]["outside"] == ["lawn_on_pavement", "pale_drawn_dark", "small_things_kept"]
    assert got["pale_drawn_dark"]["rim"] == sound["pale_drawn_dark"]["rim"]
    assert got["small_things_kept"]["rim_over_inner"] == sound["small_things_kept"]["rim_over_inner"]


def test_a_town_handed_back_as_its_render_is_still_render_and_nothing_else():
    got = numbers(RENDER, drawing_of(RENDER, PARTS, still=EVERYWHERE))
    assert got["word"] == "LOOK" and got["look"] == ["still_render"] and got["not_measured"] == ["lawn_on_pavement"]
    assert got["still_render"]["rim"] > 0.9 and got["still_render"]["control"] > 0.9
    assert got["pale_drawn_dark"]["rim"] == 0.0 and got["small_things_kept"]["rim_over_inner"] == 1.0
    # the render itself: every block
    same = numbers(RENDER, RENDER)
    assert same["still_render"]["rim"] == same["still_render"]["control"] == 1.0 and same["look"] == ["still_render"]


# Media's two paid drawings


AREA = REPO_ROOT / "output" / "media_borough"
# The four lines cause-check's gate.py printed for each (output/media_borough/audit/phaseD1/cause-check/gate_t1.txt
# and gate_t2.txt), with its words PASS and FAIL for a number within and outside its limit
PAID = {
    "qwen_joint_light8_nolora_t1": [
        "G1 lawn on pavement, rim over the band 768-1024 px       0.38   PASS  (at most 1.15, and at most 3 open sides "
        "above the highest control strip: 2 of 25 above 1.65, median side 0.28)   against control: rim 0.50 (2.8 % of "
        "1238079 neutral px, expected 5.5 %), band 1.32, all beyond 768 px 1.50; control 4.2 %; outermost 64 px over "
        "the next 192 px 0.66",
        "G2 pale drawn dark in the rim                             2.7 % PASS  (at most 4.5 %, and at most 4 sides "
        "over 4 %: 2 of 18)   inner 1.9 %; control 1.2 %",
        "G3 small things kept, rim over inner                     1.09   PASS  (at least 0.85)   rim 0.67 of 342; "
        "inner 0.61 of 224; control 0.73 of 419",
        "G4 still render in the rim (16 px blocks)                11.6 % FAIL  (at most 1.0 %)   control 0.3 %"],
    "qwen_joint_light8_nolora_t2_inside": [
        "G1 lawn on pavement, rim over the band 768-1024 px       0.98   FAIL  (at most 1.15, and at most 3 open sides "
        "above the highest control strip: 9 of 25 above 1.65, median side 1.11)   against control: rim 1.43 (8.3 % of "
        "1238079 neutral px, expected 5.8 %), band 1.46, all beyond 768 px 1.76; control 4.3 %; outermost 64 px over "
        "the next 192 px 1.21",
        "G2 pale drawn dark in the rim                             9.3 % FAIL  (at most 4.5 %, and at most 4 sides "
        "over 4 %: 10 of 18)   inner 2.4 %; control 1.3 %",
        "G3 small things kept, rim over inner                     0.79   FAIL  (at least 0.85)   rim 0.48 of 342; "
        "inner 0.61 of 224; control 0.73 of 419",
        "G4 still render in the rim (16 px blocks)                 0.2 % PASS  (at most 1.0 %)   control 0.3 %"],
}


def as_gate_printed(got):
    """The module's numbers in the four lines of cause-check's gate.py, digit for digit."""
    lawn, pale, things, still = (got[k] for k in PARTS_IN_ORDER)

    def word(*marks):
        return "PASS" if set(marks) == {"within"} else "FAIL"

    return [
        "G1 lawn on pavement, rim over the band 768-1024 px      %5.2f   %s  (at most %.2f, and at most %d open sides "
        "above the highest control strip: %d of %d above %.2f, median side %.2f)   against control: rim %.2f (%.1f %% "
        "of %d neutral px, expected %.1f %%), band %.2f, all beyond 768 px %.2f; control %.1f %%; outermost 64 px over "
        "the next 192 px %.2f" % (
            # gate.py counted every side above the bar ("sides_above_bar"); the section now counts a side from a
            # quarter above it ("sides_raised"), which leaves PASS and FAIL of both drawings where gate.py had them
            lawn["rim_over_band"], word(lawn["mark"], lawn["sides_mark"]), lawn["limit"], lawn["sides_limit"],
            lawn["sides_above_bar"], lawn["sides_judged"], lawn["highest_control_strip"], lawn["sides_median"],
            lawn["rim_against_control"], 100 * lawn["rim_share"], lawn["rim_gray_px"], 100 * lawn["rim_expected"],
            lawn["band_against_control"], lawn["inner_against_control"], 100 * lawn["control_share"],
            lawn["outer_64_over_next_192"]),
        "G2 pale drawn dark in the rim                           %5.1f %% %s  (at most %.1f %%, and at most %d sides "
        "over 4 %%: %d of %d)   inner %.1f %%; control %.1f %%" % (
            100 * pale["rim"], word(pale["mark"], pale["sides_mark"]), 100 * pale["limit"], pale["sides_limit"],
            pale["sides_raised"], pale["sides_judged"], 100 * pale["inner"], 100 * pale["control"]),
        "G3 small things kept, rim over inner                    %5.2f   %s  (at least %.2f)   rim %.2f of %d; inner "
        "%.2f of %d; control %.2f of %d" % (
            things["rim_over_inner"], word(things["mark"]), things["limit"], things["rim"], things["rim_things"],
            things["inner"], things["inner_things"], things["control"], things["control_things"]),
        "G4 still render in the rim (16 px blocks)               %5.1f %% %s  (at most %.1f %%)   control %.1f %%" % (
            100 * still["rim"], word(still["mark"]), 100 * still["limit"], 100 * still["control"])]


# The renders the two paid drawings were made from: Media's 28 frames as they were until round R1 (Nov. 26, 2026)
# painted the railway's tracks into the ground. A drawing's numbers hold against the renders it was drawn from and no
# others, so the frames are named by what they are: one sha256 over "<sha256 of the file>  <frame>.png" for the 28
# frames in the order of their names, joined by newlines. They are looked for where the renders are and where round
# R1 kept them before it changed them
RENDERS_OF_THE_PAID_DRAWINGS = "dca24b52f57d35e0de480bf3fa725a2151a511e9ea65d67ab496a88160b10be7"
RENDER_FOLDERS = (AREA / "renders", AREA / "audit" / "phaseR1" / "before" / "renders")
_FOUND = {}


def renders_of_the_paid_drawings(names):
    """The folder that holds the renders the paid drawings were made from
    (the first of RENDER_FOLDERS whose frames are those, byte for byte), or
    None when this machine has them nowhere. Looked up once."""
    import hashlib

    if "folder" not in _FOUND:
        _FOUND["folder"] = None
        for folder in RENDER_FOLDERS:
            files = [folder / f"{n}.png" for n in sorted(names)]
            if not all(f.exists() for f in files):
                continue
            listing = "\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}" for f in files)
            if hashlib.sha256(listing.encode()).hexdigest() == RENDERS_OF_THE_PAID_DRAWINGS:
                _FOUND["folder"] = folder
                break
    return _FOUND["folder"]


@pytest.mark.parametrize("run", PAID)
def test_medias_two_paid_drawings_give_the_numbers_cause_checks_gate_printed(run):
    """Reads Media's renders and drawings and writes nothing."""
    names = [name_of(cell) for cell in MEDIA]
    if not all((AREA / "redraws" / run / f"{n}.png").exists() for n in names):
        pytest.skip("Media's paid drawings are not on this machine")
    renders = renders_of_the_paid_drawings(names)
    if renders is None:
        pytest.skip("the renders the paid drawings were made from are not on this machine (the renders in place are "
                    "later ones: a drawing's numbers hold against its own renders only)")
    counts = {n: rim_gate.frame_counts(*(np.asarray(Image.open(folder / f"{n}.png").convert("RGB"))
                                         for folder in (renders, AREA / "redraws" / run))) for n in names}
    got = rim_gate.rim_against_middle(cells_of(MEDIA), counts)
    assert as_gate_printed(got) == PAID[run]
    first = run.endswith("_t1")
    assert got["frame_px"] == 1024 and got["control_frames"] == [name_of(c) for c in (
        (3, 3), (4, 3), (4, 4), (5, 3), (5, 4), (6, 3), (6, 4))]
    assert got["zones_px"] == {"rim": 384.0, "rim_small_things": 448.0, "band": [768.0, 1024.0], "inner_from": 768.0,
                               "fringe": [64.0, 256.0], "side_strip": 256.0, "pale_side_strip": 384.0}
    # the first: a rim held near the render, which passes the other three; the second: three numbers and no copy
    assert got["word"] == "LOOK" and got["not_measured"] == [] and got["control"]["outside"] == []
    assert got["look"] == (["still_render"] if first else ["pale_drawn_dark", "lawn_on_pavement", "small_things_kept"])
    assert marks(got) == ({**WITHIN, "still_render": ("over", None)} if first else {
        "still_render": ("within", None), "pale_drawn_dark": ("over", "over"),
        "lawn_on_pavement": ("within", "over"), "small_things_kept": ("under", None)})
    # holding pale drawn dark against the control frames as well changes nothing here: the bars are the limits
    assert (got["pale_drawn_dark"]["bar"], got["pale_drawn_dark"]["side_bar"]) == (0.045, 0.04)
    assert got["pale_drawn_dark"]["sides_by_axis"] == ({"UD": [1, 11], "LR": [1, 7]} if first else
                                                      {"UD": [5, 11], "LR": [5, 7]})
    # the lawn sides both ways: above the highest control strip at all (1.65: 2 and 9, as gate.py printed), and a
    # quarter or more above it (1 and 7: 09_03 R at 1.85 in the first, 08_04 R at 1.83 and 08_04 D at 1.67 in the
    # second lie under 1.90). Seven are still over the limit of three
    lawn = got["lawn_on_pavement"]
    assert lawn["highest_control_strip"] == pytest.approx(1.65, abs=0.005) and lawn["side_margin"] == 0.25
    assert (lawn["sides_above_bar"], lawn["sides_raised"], lawn["sides_judged"]) == (
        (2, 1, 25) if first else (9, 7, 25))
    above = [(s["frame"][6:], s["side"]) for s in lawn["sides"] if s["above_bar"]]
    assert sorted(above) == ([("09_03", "R"), ("09_03", "U")] if first else [
        ("02_02", "L"), ("02_02", "U"), ("02_04", "D"), ("03_02", "U"), ("07_05", "D"), ("08_04", "D"), ("08_04", "R"),
        ("09_03", "R"), ("09_03", "U")])
    raised = [(s["frame"][6:], s["side"]) for s in lawn["sides"] if s["raised"]]
    assert sorted(raised) == ([("09_03", "U")] if first else [
        ("02_02", "L"), ("02_02", "U"), ("02_04", "D"), ("03_02", "U"), ("07_05", "D"), ("09_03", "R"), ("09_03", "U")])
    assert lawn["sides_by_axis"] == ({"UD": [1, 15], "LR": [0, 10]} if first else {"UD": [5, 15], "LR": [2, 10]})
    assert lawn["sides_mark"] == ("within" if first else "over") and lawn["no_ratio"] is None
    assert lawn["rim_gray_unmatched"] == 0.0
    # how many times the control frames' share of pale drawn dark the rim's is: 2.2 and 7.3
    assert got["pale_drawn_dark"]["rim_over_control"] == pytest.approx(2.20 if first else 7.30, abs=0.01)
    # the raw shares are the numbers gate.py printed: 2.8 % and 8.3 % of 1,238,079 neutral px, 5.5 % and 5.8 % expected
    rim = got["shares"]["lawn_on_pavement"]["rim"]
    assert rim["gray_px"] == 1238079 and round(100 * rim["share"], 1) == (2.8 if first else 8.3)
    assert round(100 * rim["expected"], 1) == (5.5 if first else 5.8)
    assert len(got["shares"]["lawn_on_pavement"]["control_strips"]) == 28
