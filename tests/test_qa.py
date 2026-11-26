import numpy as np
import pytest
from PIL import Image

from pixelmedia.qa import flat_share, registration_shift, seam_ratio


def noisy(h, w, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(100, 130, (h, w, 3)).astype(np.uint8)


def test_seam_ratio_near_one_without_seams():
    assert seam_ratio(noisy(256, 256), 64) == pytest.approx(1.0, abs=0.05)


def test_seam_ratio_high_with_tile_offsets():
    img = noisy(256, 256).astype(int)
    # Checkerboard of tile brightness: every border is a 30-level step, three
    # times the ~10-level noise jump between ordinary neighbors
    for r in range(4):
        for c in range(4):
            if (r + c) % 2:
                img[r * 64 : (r + 1) * 64, c * 64 : (c + 1) * 64] += 30
    assert seam_ratio(np.clip(img, 0, 255).astype(np.uint8), 64) > 2.0


def test_flat_share_extremes():
    flat = np.full((50, 50, 3), 120, np.uint8)
    assert flat_share(flat) == 1.0
    rng = np.random.default_rng(1)
    photo = rng.integers(0, 255, (50, 50, 3)).astype(np.uint8)
    assert flat_share(photo) < 0.01


def test_registration_shift_recovers_known_offset():
    rng = np.random.default_rng(2)
    base = (rng.random((256, 256)) > 0.97).astype(np.uint8) * 255
    a = Image.fromarray(base)
    b = Image.fromarray(np.roll(base, (5, -7), axis=(0, 1)))
    assert registration_shift(a, b) == (7, -5)
    assert registration_shift(a, a) == (0, 0)


def test_local_seam_ratio_ignores_global_content_but_sees_seams():
    from pixelmedia.qa import seam_ratio_local

    img = noisy(256, 256).astype(int)
    # A busy left half and a quiet right half: content, not a seam
    img[:, :128] += np.random.default_rng(3).integers(0, 60, (256, 128, 3))
    clean = np.clip(img, 0, 255).astype(np.uint8)
    assert seam_ratio_local(clean, [64, 192], [64, 192]) == pytest.approx(1.0, abs=0.15)
    seamed = img.copy()
    seamed[:, 64:] += 40  # a hard step at x = 64
    seamed[64:, :] += 40  # and at y = 64
    assert seam_ratio_local(np.clip(seamed, 0, 255).astype(np.uint8), [64], [64]) > 2.0


# The copy check (copied_blocks, copied_share). The pictures stand in for one
# frame of the map: a render with an aerial photo's grain, what the model
# makes of it when it redraws it, and what comes back when it does not.
LAWN, ROAD, ROOF, WALL, CROWN = (108, 126, 86), (135, 134, 133), (124, 124, 125), (103, 83, 74), (58, 108, 48)
# Lawn, road, roof and wall as the first Media drawing has them on average
DRAWN = ((111, 162, 79), (142, 143, 141), (126, 127, 125), (100, 79, 70))


def photo_grain(shape, rng, levels):
    """Noise softened over 3 px with `levels` of it left: the grain of a
    blurred aerial photo."""
    h, w = shape
    n = rng.normal(0.0, 3.0 * levels, (h + 2, w + 2))
    return sum(n[y : y + h, x : x + w] for y in range(3) for x in range(3)) / 9.0


def render_like(size=320, seed=0):
    """(picture, parts): a lawn crossed by roads, five roofs each over a
    wall, faceted tree balls, and photo grain on all the ground. parts is
    (label map: 0 lawn, 1 road, 2 roof, 3 wall, 4 tree; the trees' discs)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    label = np.zeros((size, size), np.uint8)
    label[(xx + yy // 3) % 160 < 40] = 1
    for _ in range(5):
        x0, y0 = int(rng.integers(10, size - 70)), int(rng.integers(10, size - 60))
        label[y0 : y0 + 40, x0 : x0 + 56] = 2
        label[y0 + 40 : y0 + 52, x0 : x0 + 56] = 3
    img = np.array([LAWN, ROAD, ROOF, WALL], float)[label] + photo_grain((size, size), rng, 3.0)[..., None]
    discs = []
    for _ in range(size * size // 2600):
        cx, cy, r = int(rng.integers(0, size)), int(rng.integers(0, size)), int(rng.integers(11, 19))
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        # The renderer's low-poly balls: flat facets, lighter to the upper left
        facets = rng.normal(0.0, 9.0, (size // 7 + 2, size // 7 + 2))[yy // 7, xx // 7]
        shade = facets - 7.0 * ((xx - cx) + (yy - cy)) / r
        img[m] = np.array(CROWN) + shade[m][:, None] * np.array([0.8, 1.0, 0.7])
        label[m] = 4
        discs.append((cx, cy, r))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), (label, discs)


def redraw_of(parts, seed=1):
    """The same place as the model draws it: every shape where it was, flat
    fills in tones of its own, dark outlines around the buildings, two-tone
    trees with a rim; none of the render's grain."""
    label, discs = parts
    size = label.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.array([*DRAWN, DRAWN[0]], float)[label]
    for cx, cy, r in discs:
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        img[d2 <= r * r] = (62, 138, 58)
        img[(d2 <= r * r) & ((xx - cx) + (yy - cy) > r // 2)] = (44, 110, 46)
        img[(d2 <= r * r) & (d2 > (r - 1.5) ** 2)] = (30, 70, 34)
    built = (label == 2) | (label == 3)
    edge = np.zeros(label.shape, bool)
    edge[:, 1:] |= (label[:, 1:] != label[:, :-1]) & (built[:, 1:] | built[:, :-1])
    edge[1:] |= (label[1:] != label[:-1]) & (built[1:] | built[:-1])
    img[edge] = (60, 58, 56)
    img += np.random.default_rng(seed).normal(0.0, 0.4, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def handed_back(img, seed=2, noise=3.0):
    """What comes back when the model does not redraw: the same picture
    through the VAE, a little softer and a few levels noisy. (A block of the
    first Media drawing's undrawn areas is 3.5 levels from the render at the
    median; part of that is tone, which is kinder to the rule than noise.)"""
    a = np.pad(img.astype(float), ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w = img.shape[:2]
    soft = sum(a[y : y + h, x : x + w] for y in range(3) for x in range(3)) / 9.0
    out = 0.6 * img + 0.4 * soft + np.random.default_rng(seed).normal(0.0, noise, img.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def block_diff(render, drawing, block=16):
    """Mean difference of each block, the first half of the rule."""
    d = np.abs(drawing.astype(float) - render).mean(axis=2)
    return d.reshape(d.shape[0] // block, block, d.shape[1] // block, block).mean(axis=(1, 3))


def test_copied_share_of_the_render_against_itself_is_all():
    from pixelmedia.qa import copied_blocks, copied_share

    render, _ = render_like()
    assert copied_share(render, render) == 1.0
    back = handed_back(render)
    assert 2.0 < np.median(block_diff(render, back)) < 5.3  # about as far off as the real thing
    blocks = copied_blocks(render, back)
    assert blocks.shape == (20, 20) and blocks.dtype == bool and blocks.all()
    # the blocks by themselves, no neighbourhood asked
    assert copied_blocks(render, back, near=0).mean() > 0.97


def test_copied_share_of_a_real_redraw_is_none():
    from pixelmedia.qa import copied_blocks, copied_share

    render, parts = render_like()
    drawing = redraw_of(parts)
    assert copied_share(render, drawing) == 0.0
    assert copied_blocks(render, drawing, near=0).mean() < 0.02


def test_copied_share_of_a_frame_pasted_half_from_the_render_is_about_half():
    from pixelmedia.qa import copied_blocks, copied_share

    render, parts = render_like()
    back, half = handed_back(render), redraw_of(parts)
    half[:, :160] = back[:, :160]
    blocks = copied_blocks(render, half)
    assert blocks[:, :10].all() and not blocks[:, 10:].any()
    assert copied_share(render, half) == 0.5
    assert copied_share(render, half, block=32) == 0.5
    # A paste that ends inside a block
    ragged = redraw_of(parts)
    ragged[:, :150] = back[:, :150]
    assert 0.42 <= copied_share(render, ragged) <= 0.5
    # A round paste of 37 % of the frame: the blocks on its rim, where under
    # 60 % of the neighbourhood is copy, are not counted
    yy, xx = np.mgrid[0:320, 0:320]
    disc = (xx - 160) ** 2 + (yy - 160) ** 2 <= 110**2
    spot = redraw_of(parts)
    spot[disc] = back[disc]
    assert 0.28 <= copied_share(render, spot) <= disc.mean()


@pytest.mark.parametrize("ground, drawn_as", [((135, 134, 133), (139, 139, 138)), ((108, 126, 86), (104, 131, 84)),
                                              ((88, 124, 140), (92, 128, 146))], ids=["road", "lawn", "water"])
def test_flat_ground_drawn_in_nearly_the_same_colour_is_no_copy(ground, drawn_as):
    """A grey road drawn flat in nearly the same grey is within 8 levels
    everywhere, which is all that the difference alone can say. What tells
    it from a copy is the photo's grain: the copy has it, the redraw not."""
    from pixelmedia.qa import copied_blocks, copied_share

    rng = np.random.default_rng(5)
    photo = np.clip(np.rint(np.array(ground) + photo_grain((320, 320), rng, 2.0)[..., None]), 0, 255).astype(np.uint8)
    flat = np.full_like(photo, drawn_as)
    assert block_diff(photo, flat).max() < 8.0
    assert copied_share(photo, flat) == 0.0
    assert not copied_blocks(photo, flat, near=0).any()
    assert copied_share(photo, handed_back(photo)) == 1.0


def test_copied_share_follows_a_drawing_that_sits_a_few_pixels_off():
    """Grain matches pixel for pixel or not at all: a copy moved by a few
    pixels is not seen in place, and is seen again once the shift that
    registration_shift measures is handed over. A redraw is none either way."""
    from pixelmedia.qa import copied_blocks, copied_share

    render, parts = render_like()
    moved = np.roll(handed_back(render), (2, 3), axis=(0, 1))  # 3 px right, 2 px down
    shift = registration_shift(Image.fromarray(render), Image.fromarray(moved))
    assert shift == (-3, -2)
    assert copied_share(render, moved) < 0.05
    assert copied_share(render, moved, shift=shift) > 0.95
    assert copied_share(render, np.roll(handed_back(render), (-4, 0), axis=(0, 1)), shift=(0, 4)) > 0.95
    # Moved back, the last columns and rows hold what came round from the
    # other side, no drawing of that place: those blocks are not judged
    alone = copied_blocks(render, moved, shift=shift, near=0)
    assert alone[:-1, :-1].mean() > 0.97 and not alone[-1].any() and not alone[:, -1].any()
    alone = copied_blocks(render, np.roll(handed_back(render), (-2, -3), axis=(0, 1)), shift=(3, 2), near=0)
    assert alone[1:, 1:].mean() > 0.97 and not alone[0].any() and not alone[:, 0].any()
    redrawn = np.roll(redraw_of(parts), (2, 3), axis=(0, 1))
    assert copied_share(render, redrawn) == 0.0
    assert copied_share(render, redrawn, shift=shift) == 0.0


def test_a_pictures_edge_is_no_fine_detail():
    """The detail is what a pixel has over the 5 x 5 px around it; at the
    picture's edge that window is cut, not filled with black. Black would
    make the edge a detail of tens of levels, the same in render and
    drawing, and so a piece of "kept grain" in every block along a frame's
    border."""
    from pixelmedia.qa import _fine_detail

    assert not _fine_detail(np.full((20, 24, 3), 140, np.uint8)).any()
    ramp = np.tile(np.arange(24, dtype=np.uint8) * 10, (20, 1))
    detail = _fine_detail(ramp)
    assert detail.shape == (20, 24) and np.abs(detail[:, 2:-2]).max() < 1e-4  # a ramp is its own mean
    assert detail[:, 0] == pytest.approx(-10.0) and detail[:, -1] == pytest.approx(10.0)


def test_lone_copied_blocks_are_no_area_and_lone_redrawn_blocks_no_hole():
    from pixelmedia.qa import copied_blocks, copied_share

    render, parts = render_like()
    back, drawing = handed_back(render), redraw_of(parts)
    here = np.zeros((320, 320), bool)
    for by in range(1, 20, 4):
        for bx in range(1, 20, 4):
            here[by * 16 : by * 16 + 16, bx * 16 : bx * 16 + 16] = True
    dotted = drawing.copy()
    dotted[here] = back[here]  # a roof here and there that the model left as it found it
    assert copied_blocks(render, dotted, near=0).mean() == pytest.approx(25 / 400, abs=0.02)
    assert copied_share(render, dotted) == 0.0
    holed = back.copy()
    holed[here] = drawing[here]  # a car painted here and there into ground it left standing
    assert copied_blocks(render, holed, near=0).mean() == pytest.approx(375 / 400, abs=0.02)
    assert copied_share(render, holed) == 1.0


def flat_in_its_own_colours(render, parts, lift=3):
    """Every lawn, road, roof, wall and crown as one flat fill in its own
    mean colour of the render, `lift` levels up."""
    label, discs = parts
    size = label.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    region = label.astype(int)
    for i, (cx, cy, r) in enumerate(discs):
        region[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 5 + i
    out = np.zeros(render.shape)
    for v in np.unique(region):
        out[region == v] = render[region == v].mean(axis=0) + lift
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def test_outlines_kept_in_their_place_are_no_copy():
    """Trees drawn as trees of nearly the same green, roofs as roofs of the
    same grey: every outline where the render has it and every tone within
    a few levels, so the difference says copy in most blocks and so would a
    correlation, which the outlines carry. The grain is gone: no copy."""
    from pixelmedia.qa import copied_blocks, copied_share

    render, parts = render_like()
    flat = flat_in_its_own_colours(render, parts)
    assert (block_diff(render, flat) < 8.0).mean() > 0.9
    assert copied_share(render, flat) == 0.0
    assert copied_blocks(render, flat, near=0).mean() < 0.05
    grainy = np.clip(flat + np.random.default_rng(3).normal(0.0, 0.6, flat.shape), 0, 255).astype(np.uint8)
    assert copied_share(render, grainy) == 0.0


def test_a_dim_frame_is_judged_like_a_bright_one():
    """In a dim frame everything is within 8 levels of everything, so the
    grain decides alone."""
    from pixelmedia.qa import copied_share

    render, parts = render_like()
    dim = (render * 0.4).astype(np.uint8)
    drawing = (redraw_of(parts) * 0.4).astype(np.uint8)
    assert block_diff(dim, drawing).max() < 20.0 and (block_diff(dim, drawing) < 8.0).mean() > 0.5
    assert copied_share(dim, drawing) == 0.0
    assert copied_share(dim, handed_back(dim, noise=1.0)) > 0.95


def house_fronts(wall, pane, grain, seed=4, size=320):
    """Walls full of windows, 8 x 12 px panes on a grid of 20 x 24 px."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.array(wall, float) + photo_grain((size, size), rng, grain)[..., None]
    img[(xx % 20 < 8) & (yy % 24 < 12)] = pane
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def test_a_dark_frame_is_no_copy_for_being_dark():
    """House fronts redrawn in tones of their own, every window where it
    was. At full light they are 20 levels from the render. At a quarter of
    the light they are under 8, the photo's grain is under a level, and the
    windows' outlines, kept in their place, are all the detail there is:
    without the smaller limit for dark blocks the whole frame reads as copy.
    A dim copy with its grain left is still one."""
    from pixelmedia.qa import copied_blocks, copied_share

    render = house_fronts((150, 120, 100), (40, 44, 52), grain=3.0)
    drawing = house_fronts((176, 140, 108), (24, 26, 40), grain=0.15, seed=5)
    assert block_diff(render, drawing).min() > 15.0 and copied_share(render, drawing) == 0.0
    dark, dark_drawing = (render * 0.25).astype(np.uint8), (drawing * 0.25).astype(np.uint8)
    assert block_diff(dark, dark_drawing).max() < 8.0
    assert copied_share(dark, dark_drawing) == 0.0
    assert not copied_blocks(dark, dark_drawing, near=0).any()
    # the windows alone would carry it: lift the limit and every block is "the render's own"
    assert copied_share(dark, dark_drawing, max_diff=40.0) == 1.0
    dim = (render * 0.5).astype(np.uint8)
    assert copied_share(dim, handed_back(dim, noise=1.0)) == 1.0


def test_a_flat_fill_has_nothing_a_copy_could_be_told_by():
    """Painted water or a no-data colour: a copy and a flat redraw in the
    same colour are one picture there, so such blocks are never copies by
    themselves and only go with the blocks around them. (Calling them copies
    would fail every frame whose no-data grey the model leaves grey.)"""
    from pixelmedia.qa import copied_blocks, copied_share

    flat = np.full((160, 160, 3), 128, np.uint8)
    assert copied_share(flat, flat) == 0.0
    render, _ = render_like()
    render[96:208, 96:208] = (88, 124, 140)  # a pond of 7 x 7 blocks
    blocks = copied_blocks(render, render)
    pond = np.zeros((20, 20), bool)
    pond[6:13, 6:13] = True
    assert blocks[~pond].all()
    assert not blocks[7:12, 7:12].any()
    assert not copied_blocks(render, render, near=0)[pond].any()
    # one flat block among grainy ones goes with them
    render, _ = render_like()
    render[96:112, 96:112] = (88, 124, 140)
    assert copied_share(render, handed_back(render)) == 1.0


def test_copied_blocks_colour_limit_and_picture_kinds():
    from pixelmedia.qa import copied_blocks, copied_share

    render, parts = render_like()
    back = handed_back(render)
    # The same grain 12 levels brighter is not "under 8 levels": no copy by
    # the rule, a copy once the limit is lifted
    lifted = np.clip(back.astype(int) + 12, 0, 255).astype(np.uint8)
    assert copied_share(render, lifted) == 0.0
    assert copied_share(render, lifted, max_diff=20.0) == 1.0
    # grey pictures, PIL pictures, and sizes that are no multiple of a block
    grey = lambda a: np.asarray(Image.fromarray(a).convert("L"))  # noqa: E731
    assert copied_share(grey(render), grey(back)) == 1.0
    assert copied_share(grey(render), grey(redraw_of(parts))) == 0.0
    assert copied_share(Image.fromarray(render), Image.fromarray(back)) == 1.0
    # An alpha channel is no colour: 10 levels off stays no copy (over four channels it would be 7.5)
    rgba = lambda a: np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])  # noqa: E731
    ten = np.clip(back.astype(int) + 10, 0, 255).astype(np.uint8)
    assert copied_share(render, ten) == 0.0 and copied_share(rgba(render), rgba(ten)) == 0.0
    assert copied_share(rgba(render), rgba(back)) == 1.0
    assert copied_blocks(render[:300, :310], back[:300, :310]).shape == (18, 19)
    assert copied_share(render[:10, :10], back[:10, :10]) == 0.0  # less than one block: nothing to judge
    with pytest.raises(ValueError, match="differ in size"):
        copied_blocks(render, back[:100])
