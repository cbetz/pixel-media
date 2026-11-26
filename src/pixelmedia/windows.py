"""Window grids and blending weights for joint denoising.

All sizes here are in LATENT cells. Qwen-Image's VAE downsamples 8x and the
transformer packs latents 2x2, so one latent cell is 8 image pixels and every
window offset must be even for the 2x2 packing to line up.

Defaults follow tiny.london's sampler: 1,024 px windows (128 latents) on a
768 px stride (96 latents), with a second grid shifted half a stride (48
latents) used on alternate steps so window edges never sit in the same place
two steps running.

A canvas whose lattice has cells without a frame can be covered in two ways:
active_grids keeps every regular window that touches a frame, inside_grids
(with inside_weight) lets no window reach over an empty cell.
"""

from __future__ import annotations

import numpy as np

WIN = 128
STRIDE = 96
SHIFT = 48


def positions(length: int, win: int = WIN, stride: int = STRIDE, offset: int = 0) -> list[int]:
    """Start positions along one axis that cover [0, length).

    Starts are offset + k * stride, plus 0 and the last full window
    (length - win) so the canvas edges are always covered. All are even.
    """
    if length < win:
        raise ValueError(f"canvas axis {length} is smaller than the window {win}")
    last = length - win
    starts = {0, last}
    s = offset
    while s < last:
        starts.add(s)
        s += stride
    out = sorted(starts)
    if any(p % 2 for p in out):
        raise ValueError(f"odd window offset in {out}; use even sizes for 2x2 packing")
    return out


def grid(height: int, width: int, offset: int = 0, win: int = WIN, stride: int = STRIDE):
    """(y, x) top-left latent coordinates of every window in one grid."""
    return [(y, x) for y in positions(height, win, stride, offset) for x in positions(width, win, stride, offset)]


def two_grids(height: int, width: int, win: int = WIN, stride: int = STRIDE, shift: int = SHIFT):
    """Grid A (no offset) and grid B (shifted), used on alternating steps."""
    return [grid(height, width, 0, win, stride), grid(height, width, shift, win, stride)]


def tent(win: int = WIN, ramp: int = WIN - STRIDE, at_start: bool = False, at_end: bool = False) -> np.ndarray:
    """1-D window weight: linear ramps of `ramp` cells at each end, flat 1 in
    between. A side that touches the canvas edge gets no ramp, otherwise the
    edge cells would be weighted near zero with nothing overlapping them.
    Ramp values are (i + 0.5) / ramp, so no weight is exactly zero.
    """
    w = np.ones(win, dtype=np.float32)
    r = (np.arange(ramp, dtype=np.float32) + 0.5) / ramp
    if not at_start:
        w[:ramp] = r
    if not at_end:
        w[win - ramp :] = r[::-1]
    return w


def window_weight(y: int, x: int, height: int, width: int, win: int = WIN, ramp: int = WIN - STRIDE) -> np.ndarray:
    """2-D tent weight (win x win) for the window at (y, x)."""
    wy = tent(win, ramp, at_start=(y == 0), at_end=(y + win == height))
    wx = tent(win, ramp, at_start=(x == 0), at_end=(x + win == width))
    return np.outer(wy, wx)


def weight_sum(height: int, width: int, windows, win: int = WIN, active: np.ndarray | None = None) -> np.ndarray:
    """Total weight at every latent cell for one grid (must be > 0 everywhere).
    With `active`, the weights of an inside_grids layout (inside_weight)."""
    total = np.zeros((height, width), dtype=np.float32)
    for y, x in windows:
        w = window_weight(y, x, height, width, win) if active is None else inside_weight(y, x, active, win)
        total[y : y + win, x : x + win] += w
    return total


def active_grids(grids, active: np.ndarray, win: int = WIN):
    """Keep only windows that touch an active latent cell.

    For a large area seen at ~45 degrees about half the rectangular canvas is
    empty corner; running windows there would cost GPU time for nothing. Each
    full grid covers every cell, so every active cell stays covered."""
    return [[(y, x) for y, x in g if active[y : y + win, x : x + win].any()] for g in grids]


def inside_grids(grids, cells: np.ndarray, cell: int = WIN, win: int = WIN):
    """Grids in which no window overlaps a lattice cell without a frame.

    active_grids keeps every regular window that touches a frame, so along a
    ragged rim windows hang over empty cells: there the model is conditioned
    on black and reads latents that no step fits. In Media's first drawing
    5.6 % of the map came back as the render, nearly all of it under such
    windows, while the frames on the canvas' own edge, where positions()
    ends the windows, were drawn to the last pixel. This layout ends the
    windows at every empty cell as well.

    cells: [rows, cols] bool, True where the lattice cell holds a frame;
    cell: latent cells per frame side (at least win). A regular window that
    lies wholly on frames stays where it is, so frames away from the rim are
    covered exactly as by active_grids. Any other window is replaced, for
    each frame it overlaps, by the least moved windows that lie on frames
    only and still cover what it covered of that frame: pushed back along one
    axis into the frame's own row or column (both where both fit, which an
    inner corner needs), else onto the frame itself. So whatever a regular
    grid covered of a frame stays covered. Each grid comes back sorted by
    (y, x) without duplicates: the order does not depend on the input's.
    """
    cells = np.asarray(cells, bool)
    rows, cols = cells.shape
    if cell < win:
        raise ValueError(f"a frame of {cell} latent cells is smaller than the window {win}: no window fits on it alone")
    if cell % 2 or win % 2:
        raise ValueError(f"odd frame side {cell} or window {win}; use even sizes for 2x2 packing")

    def on_frames(y, x):
        return bool(cells[y // cell : (y + win - 1) // cell + 1, x // cell : (x + win - 1) // cell + 1].all())

    out = []
    for g in grids:
        kept = set()
        for y, x in g:
            if not (0 <= y <= rows * cell - win and 0 <= x <= cols * cell - win):
                raise ValueError(f"window ({y}, {x}) lies outside a canvas of {rows} x {cols} frames")
            if on_frames(y, x):
                kept.add((y, x))
                continue
            for r in range(y // cell, (y + win - 1) // cell + 1):
                for c in range(x // cell, (x + win - 1) // cell + 1):
                    if not cells[r, c]:
                        continue
                    # The least move that takes the window off the other rows (columns)
                    yr = min(max(y, r * cell), (r + 1) * cell - win)
                    xc = min(max(x, c * cell), (c + 1) * cell - win)
                    one_axis = [p for p in ((yr, x), (y, xc)) if on_frames(*p)]
                    kept.update(one_axis or [(yr, xc)])
        out.append(sorted(kept))
    return out


def check_inside(grids, active: np.ndarray, win: int = WIN) -> None:
    """Raise RuntimeError if a window holds an inactive latent cell. A latent
    cell is 8 x 8 px of the canvas, so this is also the statement that no
    window's 1,024 px crop holds a pixel of a cell without a frame."""
    for i, g in enumerate(grids):
        for y, x in g:
            patch = active[y : y + win, x : x + win]
            if patch.shape != (win, win) or not patch.all():
                raise RuntimeError(f"window ({y}, {x}) of grid {i} reaches over cells without a frame "
                                   f"({patch.size - int(patch.sum())} of its {win * win} latent cells)")


def inside_weight(y: int, x: int, active: np.ndarray, win: int = WIN, ramp: int = WIN - STRIDE) -> np.ndarray:
    """2-D weight (win x win) for the window at (y, x) of an inside_grids layout.

    window_weight drops a side's ramp on the canvas edge, where nothing lies
    beyond to blend with. Here an empty cell counts as that edge: a side
    ramps only where an active cell lies just beyond it, cell by cell along
    the side. No ramp where something lies beyond would switch the window on
    at full weight beside the windows that cross that line (a step); a ramp
    where nothing lies beyond would weight the rim near zero for no partner.
    Away from empty cells this is window_weight exactly, bit for bit.

    A side that faces a frame on one stretch and an empty cell on the other
    ends its ramp where the empty cell begins. That is an inner corner of the
    area: no window can hold such a corner in its middle, so the windows
    from its two sides hand over to each other within a few cells of it.
    """
    if 2 * ramp > win:
        raise ValueError(f"ramp {ramp} is longer than half the window {win}")
    height, width = active.shape
    rising = tent(win, ramp, at_end=True)  # the ramp from a side inward, then 1
    nothing = np.zeros(win, bool)

    def side(beyond):
        """[depth from the side, place along it]: the ramp where a cell lies beyond, else 1."""
        return np.where(beyond[None, :], rising[:, None], np.float32(1.0))

    top = side(active[y - 1, x : x + win] if y > 0 else nothing)
    bottom = side(active[y + win, x : x + win] if y + win < height else nothing)[::-1]
    left = side(active[y : y + win, x - 1] if x > 0 else nothing).T
    right = side(active[y : y + win, x + win] if x + win < width else nothing)[::-1].T
    return (top * bottom) * (left * right)
