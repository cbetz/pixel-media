"""Image quality measures used across the pipeline.

seam_ratio and flat_share follow the checks described in the tiny.london
write-up (https://tiny.london/how/); registration_shift is the phase
correlation used to catch redraws that drift off the render's geometry.
"""

import numpy as np
from PIL import Image, ImageFilter


def seam_ratio_lines(img: np.ndarray, cols, rows) -> float:
    """Mean color jump across the given boundary lines / mean jump elsewhere.

    `cols` are x positions b where a vertical boundary falls between pixel
    columns b-1 and b; `rows` likewise for horizontal boundaries. About 1.0
    means the lines are invisible; well above 1 means seams. Jumps are mean
    absolute differences between adjacent pixels, averaged over channels.
    """
    m = img.astype(float)
    if m.ndim == 2:
        m = m[..., None]
    dx = np.abs(np.diff(m, axis=1)).mean(axis=2)
    dy = np.abs(np.diff(m, axis=0)).mean(axis=2)
    bx = [b - 1 for b in cols]
    by = [b - 1 for b in rows]
    seam = np.concatenate([dx[:, bx].ravel(), dy[by, :].ravel()])
    keep_x = np.ones(dx.shape[1], bool)
    keep_x[bx] = False
    keep_y = np.ones(dy.shape[0], bool)
    keep_y[by] = False
    other = np.concatenate([dx[:, keep_x].ravel(), dy[keep_y, :].ravel()])
    return float(seam.mean() / other.mean())


def seam_ratio(mosaic: np.ndarray, tile: int) -> float:
    """seam_ratio_lines with boundaries every `tile` pixels (frame borders)."""
    cols = list(range(tile, mosaic.shape[1], tile))
    rows = list(range(tile, mosaic.shape[0], tile))
    return seam_ratio_lines(mosaic, cols, rows)


def flat_share(img: np.ndarray, tol: int = 6) -> float:
    """Share of pixels whose whole 3x3 neighborhood is within `tol` levels.

    Pixel art is mostly flat fills; a photo is not. tiny.london used this to
    reject redraws that were really the photo with a filter on it.
    """
    a = img.astype(int)
    c = a[1:-1, 1:-1]
    ok = np.ones(c.shape[:2], bool)
    h, w = a.shape[:2]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            n = a[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
            ok &= np.abs(n - c).max(axis=2) <= tol
    return float(ok.mean())


def _edges(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("L").filter(ImageFilter.FIND_EDGES), float)
    return (a - a.mean()) / (a.std() + 1e-9)


def registration_shift(reference: Image.Image, other: Image.Image):
    """(dx, dy) translation of `other` relative to `reference`, by phase
    correlation of edge maps. (0, 0) means the redraw sits on the render."""
    a, b = _edges(reference), _edges(other)
    f = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    r = np.fft.ifft2(f / (np.abs(f) + 1e-9)).real
    y, x = np.unravel_index(r.argmax(), r.shape)
    h, w = a.shape
    return int((x + w // 2) % w - w // 2), int((y + h // 2) % h - h // 2)


def seam_ratio_local(img: np.ndarray, cols, rows, band: int = 16) -> float:
    """Like seam_ratio_lines, but each boundary line is compared with the
    lines up to `band` px on either side of it instead of the whole image.

    With few boundary lines, the global version is swayed by content that
    happens to sit on a line (one building edge on a window border read as a
    "seam" in the Phase D crop test). Comparing against immediate neighbors
    cancels most of that. Returns the median per-line ratio; about 1.0 means
    no seam.
    """
    m = img.astype(float)
    if m.ndim == 2:
        m = m[..., None]
    px = np.abs(np.diff(m, axis=1)).mean(axis=(0, 2))  # jump between col b-1 and b at index b-1
    py = np.abs(np.diff(m, axis=0)).mean(axis=(1, 2))
    ratios = []
    for prof, lines in ((px, cols), (py, rows)):
        for b in lines:
            i = b - 1
            lo, hi = max(0, i - band), min(len(prof), i + band + 1)
            nb = np.r_[prof[lo : max(lo, i - 1)], prof[min(hi, i + 2) : hi]]
            if len(nb) and nb.mean() > 0:
                ratios.append(prof[i] / nb.mean())
    return float(np.median(ratios))


def alignment_failed(row: dict) -> bool:
    """The alignment check's verdict on one frame of
    output/<area>/masks/alignment_report.json (scripts/09_check_alignment.py;
    the region runner's gate uses the same rule).

    Frames that are mostly river carry too few building pixels for the
    shift search to mean anything; only frames with real content are
    judged. On sparse frames the search can also tie between offsets while
    the overlap is near perfect (downtown frame_23_09: IoU 0.995, "shift"
    -4,-2); a real 4 px offset would pull IoU well below 0.99, so a shift
    only fails a frame whose IoU is also under 0.99. Judged on the 1 px
    tolerant IoU (edge rounding isn't misalignment); the raw IoU stays in
    the report."""
    dx, dy = row["best_shift_px"]
    tiou = row["iou_1px"]
    shifted = max(abs(dx), abs(dy)) > 2 and tiou < 0.99
    return row["building_px"] > 5000 and (tiou < 0.97 or shifted)


# The copy check: a frame, or part of one, that the model did not redraw.
#
# Such a frame registers at (0, 0) and has no seam, so neither check above
# sees it: the first drawing of Media Borough passed both with frame_03_05
# more than half render (the sampler's windows at the rim of the map looked
# at empty cells and handed their input back). The rule follows the two
# reviewers who found it, with their numbers: 16 px blocks, 8 levels, 60 % of
# the 80 px around a block.
COPY_BLOCK_PX = 16
# A block the model left alone comes back through the VAE a few levels off
# (the first drawing's undrawn areas: 3.5 at the median); a block it redrew
# is about 21 levels off, and one in thirty is under 8
COPY_MAX_DIFF = 8.0
# ... and less where the render is darker than this (mean luma of the block):
# the limit shrinks with the light, so that it stays an eighth of it. In the
# dark 8 levels is no small difference: at a quarter of the light every
# redraw is within 8 levels of its render, and the first drawing's redrawn
# frames, darkened so, read up to 9 % copy without this (their outlines,
# which stand where the render has them, are then all the detail there is).
# One block in fifty of Media's renders is that dark
COPY_DARK_BELOW = 64.0
# The grain test, pixel by pixel. A pixel counts where the render's fine
# detail is at least one level (less is rounding), and its detail is kept
# when the drawing's points the same way and is at least a quarter as large.
# The VAE softens grain and adds a level or two of noise: hence a quarter,
# and three pixels in five and not all of them
COPY_DETAIL_MIN = 1.0
COPY_DETAIL_KEPT = 0.25
COPY_PIXELS_KEPT = 0.6
# Under a quarter of a block's pixels with any detail in the render: a flat
# fill or deep shade, nothing a copy could be told by
COPY_PIXELS_NEEDED = 0.25
COPY_NEAR_BLOCKS = 2  # the 5 x 5 blocks around a block, 80 px
COPY_AREA_SHARE = 0.6


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Sum over the (2r+1) x (2r+1) cells around each cell; cells outside
    the array add nothing."""
    h, w = a.shape
    p = np.pad(a, r)
    rows = sum(p[i : i + h] for i in range(2 * r + 1))
    return sum(rows[:, j : j + w] for j in range(2 * r + 1))


def _luma(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.float32)
    return a if a.ndim == 2 else a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _fine_detail(img: np.ndarray) -> np.ndarray:
    """Luma minus its mean over the 5 x 5 px around each pixel. The window is
    cut at the picture's edge: zero padding would make the edge itself a
    detail, and the same one in render and drawing."""
    lum = _luma(img)
    return lum - _box_sum(lum, 2) / _box_sum(np.ones(lum.shape, np.float32), 2)


def copied_blocks(render, drawing, shift=(0, 0), block: int = COPY_BLOCK_PX,
                  max_diff: float = COPY_MAX_DIFF, near: int = COPY_NEAR_BLOCKS) -> np.ndarray:
    """Where a drawn frame is still its render: a boolean map with one cell
    per `block` px square (rows and columns left over at the far edges are
    not judged).

    A block is the render's own when (1) the drawing differs from the render
    by under `max_diff` levels on average (by less in a dark block: see
    COPY_DARK_BELOW), and (2) the render's grain is
    still in it, at the same pixels (the COPY_ numbers above). (2) is what
    tells a copy from a road drawn flat in nearly the same grey: an aerial
    photo has grain everywhere and a copy carries it over pixel for pixel,
    while a redraw puts its own fill in its place. It is asked of each pixel
    and by direction, not as one correlation over the block, because a
    redraw keeps every outline where it was, and a single hard edge in its
    place would carry a correlation by itself.

    A block lies in a copied area, which is what the map marks, when at least
    COPY_AREA_SHARE of the blocks within `near` of it (those inside the
    frame) are the render's own. So a lone block does not count (a roof the
    model left as it found it), and a block the model painted over inside an
    area it left standing does. near=0 gives the blocks by themselves.

    `shift` is what registration_shift(render, drawing) returned; the
    drawing is moved by it first, since a copy that sits a pixel off no
    longer matches pixel for pixel. Blocks the move leaves without a drawing
    are not judged.

    What it cannot see: a flat fill (painted water, a no-data colour, ground
    so dark that its grain is under a level) has nothing a copy could be
    told by, so there a copy and a flat redraw in the same colour are one
    picture, and such blocks only go with the blocks around them. Soft
    ground is understated for the same reason: a blurred lawn that the VAE
    softened further keeps under half of its detail (the first drawing,
    frame_08_04), and a copy blurred over 5 px is not seen. And a redraw
    that keeps every tone within `max_diff` levels and the fine detail too
    is a copy by this rule."""
    r, d = np.asarray(render), np.asarray(drawing)
    if r.shape != d.shape:
        raise ValueError(f"render {r.shape} and drawing {d.shape} differ in size")
    if r.ndim == 3 and r.shape[2] > 3:
        # An alpha channel is no colour: equal in both, it would thin the difference by a quarter
        r, d = r[..., :3], d[..., :3]
    dx, dy = (int(v) for v in shift)
    h, w = r.shape[:2]
    seen = np.ones((h, w), bool)
    if dx or dy:
        d = np.roll(d, (dy, dx), axis=(0, 1))
        # What came round from the other side is no drawing of this place;
        # 2 px more, because the detail's window reaches that far
        if dy:
            seen[slice(None, dy + 2) if dy > 0 else slice(dy - 2, None)] = False
        if dx:
            seen[:, slice(None, dx + 2) if dx > 0 else slice(dx - 2, None)] = False
    diff = np.abs(d.astype(np.float32) - r.astype(np.float32))
    if diff.ndim == 3:
        diff = diff.mean(axis=2)
    hr, hd = _fine_detail(r), _fine_detail(d)
    counts = np.abs(hr) >= COPY_DETAIL_MIN
    kept = counts & (hr * hd >= COPY_DETAIL_KEPT * hr * hr)

    rows, cols = h // block, w // block

    def blocks(a):
        return a[: rows * block, : cols * block].reshape(rows, block, cols, block)

    n = blocks(counts).sum(axis=(1, 3))
    limit = max_diff * np.minimum(1.0, blocks(_luma(r)).mean(axis=(1, 3)) / COPY_DARK_BELOW)
    own = (blocks(seen).all(axis=(1, 3)) & (blocks(diff).mean(axis=(1, 3)) < limit)
           & (n >= COPY_PIXELS_NEEDED * block * block)
           & (blocks(kept).sum(axis=(1, 3)) >= COPY_PIXELS_KEPT * n - 1e-9))
    if near <= 0:
        return own
    inside = _box_sum(np.ones(own.shape, np.int32), near)
    return _box_sum(own.astype(np.int32), near) >= COPY_AREA_SHARE * inside - 1e-9


def copied_share(render, drawing, shift=(0, 0), **rule) -> float:
    """Share of a drawn frame that lies in copied areas (copied_blocks, with
    its arguments): 0.0 for a frame redrawn throughout, 1.0 for the render
    itself. The first Media drawing: 0.0 in the seven frames whose windows
    saw no empty cell, 0.58 in frame_03_05."""
    m = copied_blocks(render, drawing, shift, **rule)
    return float(m.mean()) if m.size else 0.0
