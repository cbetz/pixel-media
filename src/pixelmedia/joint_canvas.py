"""The canvas of a joint run: which lattice cells hold a frame, and what follows from it.

AreaSampler.joint_volume (gpu/modal_app.py) lays the frames of an area on
one canvas that runs from lattice cell (0, 0) to the last frame's cell. A
clipped area leaves cells of that rectangle without a frame. Three window
layouts deal with them (15_joint_sample.py --windows):

  "touching"  every regular window that touches a frame runs
              (windows.active_grids). Along a ragged rim such windows hang
              over empty cells, which are black in the picture a window is
              conditioned on and hold latents that no step fits. In Media's
              first drawing 5.6 % of the map came back as the render, nearly
              all of it under such windows.
  "inside"    no window holds any part of an empty cell
              (windows.inside_grids), and a frame is decoded without reading
              one (decode_tile): every empty cell is treated as the canvas'
              edge, where the first drawing had no such fault. In Media's
              second drawing every window then ended on the rim: the map's
              outer strip was drawn from one window place at every step with
              nothing beyond it, and there pale roofs came out dark and cars
              were lost.
  "context"   the frames are drawn together with one ring of context cells
              that hold the mirrored renders of their neighbours
              (context_cells, fill_context), by the "inside" rules on frames
              plus ring (context_grids), and only the frames are kept. Every
              window that touches a frame is then a regular one with its
              full ramps, both grids take turns on the rim as in the middle,
              and every frame decodes with a drawn halo on all four sides.

Everything here takes arrays, so the GPU job's part is plain calls and the
logic is tested on a CPU (tests/test_joint_canvas.py).
"""

from __future__ import annotations

import numpy as np

from .windows import (SHIFT, STRIDE, WIN, active_grids, check_inside, inside_grids, inside_weight, positions, tent,
                      two_grids)

LAYOUTS = ("touching", "inside", "context")
HALO = 16  # latent cells = 128 px a frame is decoded with beyond each side
EMPTY, FRAME, CONTEXT = 0, 1, 2  # what a cell of the "context" canvas holds (context_cells)
# The eight cells round a cell, sides before corners: where two frames are equally near a context
# pixel, the first of them in this order is its source (context_sources)
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
# Seconds on an H100 by the records of Media's two drawings (Nov. 25, 2026: 564 passes over 141
# windows in 321.2 s, 496 over 115 in 277.3 s; 28 frames decoded in each): one model pass, one
# window's prompt and VAE encoding, one cell decoded and saved. Start-up and idle time are not in them
SECONDS_PER_PASS = 0.48
SECONDS_PER_ENCODE = 0.20
SECONDS_PER_DECODE = 0.69


def check_layout(windows: str, known_frames=None, landmarks=None) -> None:
    """Raise ValueError for a layout that does not exist or is not built for
    this kind of run. The launch script calls it before anything is uploaded,
    the GPU job before anything is read."""
    if windows not in LAYOUTS:
        raise ValueError(f"windows must be one of {', '.join(LAYOUTS)}, not {windows!r}")
    if windows != "touching" and (known_frames or landmarks):
        # The known band's repair pass and the landmark plan both pick their
        # windows from the touching grids of the canvas without context cells
        raise ValueError(f'windows="{windows}" is not built for known frames or landmarks yet; '
                         'use "touching" for those runs')


def cell_map(frames) -> np.ndarray:
    """[rows, cols] bool, True where the lattice cell holds one of `frames`
    ({"col", "row"} as joint_volume gets them). The canvas runs from cell
    (0, 0) to the last frame's cell, as joint_volume builds it."""
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    cells = np.zeros((max(f["row"] for f in frames) + 1, max(f["col"] for f in frames) + 1), bool)
    for f in frames:
        cells[f["row"], f["col"]] = True
    return cells


def latent_active(cells: np.ndarray, cell: int) -> np.ndarray:
    """The cell map at latent resolution: [rows * cell, cols * cell] bool."""
    return np.repeat(np.repeat(np.asarray(cells, bool), cell, axis=0), cell, axis=1)


def context_cells(cells: np.ndarray):
    """The lattice of a "context" run: (kind [rows, cols] uint8, (top, left)).

    kind is FRAME where a frame lies, CONTEXT in every cell without a frame
    among the eight neighbours of a frame, EMPTY elsewhere. A regular window
    that touches a frame reaches less than one window beyond it, so it lies
    within the frame's 3 x 3 cells: on frames and context cells only, the
    diagonal ones included.

    The canvas grows by one cell at the bottom and at the right (cell_map
    ends on the last frame's row and column, so both always need it) and by
    one at the top or left only where a frame lies in row 0 or column 0:
    (top, left) is that shift in cells, by which every frame moves. Media has
    no frame there, so its origin stays and every regular window keeps the
    place it had in the earlier drawings.
    """
    cells = np.asarray(cells, bool)
    top, left = int(cells[0].any()), int(cells[:, 0].any())
    rows, cols = cells.shape
    frame = np.zeros((rows + top + 1, cols + left + 1), bool)
    frame[top:top + rows, left:left + cols] = cells
    near = np.zeros(frame.shape, bool)
    for dr, dc in NEIGHBOURS:
        src = frame[max(0, -dr):frame.shape[0] - max(0, dr), max(0, -dc):frame.shape[1] - max(0, dc)]
        near[max(0, dr):frame.shape[0] - max(0, -dr), max(0, dc):frame.shape[1] - max(0, -dc)] |= src
    kind = np.full(frame.shape, EMPTY, np.uint8)
    kind[near] = CONTEXT
    kind[frame] = FRAME
    return kind, (top, left)


def context_frames(kind: np.ndarray, shift=(0, 0)) -> list[dict]:
    """The context cells as joint_volume takes frames: {"name", "col", "row"}
    by the area's own lattice, so that context_CC_RR lies where frame_CC_RR
    would. On a canvas that shifted, the cells above row 0 and left of
    column 0 have row or column -1."""
    top, left = shift
    return [{"name": f"context_{c - left:02d}_{r - top:02d}", "col": int(c - left), "row": int(r - top)}
            for r, c in zip(*np.nonzero(kind == CONTEXT))]


def context_sources(kind: np.ndarray, r: int, c: int, n: int):
    """Where the context cell (r, c) of side n takes its pixels from:
    (sy, sx, which), each [n, n]; sy, sx are canvas coordinates of the source
    pixel and `which` the index in NEIGHBOURS of the frame it lies in.

    Every pixel is the mirror image across the nearest frame side ("nearest
    fold"): its source is the neighbouring frame nearest to it, reflected in
    the line(s) between the two cells. Beside a straight side that is the
    plain mirror; in a cell that touches a frame by a corner only, the
    double mirror (numpy's symmetric padding); a cell with frames on two
    sides, an inner corner of the area, is split along the bisector, each
    half the plain mirror of its nearer frame. So the picture runs on
    unbroken from every frame side, and the one hard cut, on the diagonal,
    meets the frames at the corner point only. Nothing is blended: a blurred
    or cross-faded stretch is input without content, which the model handed
    back as it was in Media's first drawing.
    """
    rows, cols = kind.shape
    i = np.arange(n, dtype=np.int64)
    before, after, same = i + 1, n - i, np.zeros(n, np.int64)  # steps to the cell before, the cell after, this one
    best = np.full((n, n), np.iinfo(np.int64).max)
    which = np.full((n, n), -1, np.int8)
    for k, (dr, dc) in enumerate(NEIGHBOURS):
        if not (0 <= r + dr < rows and 0 <= c + dc < cols) or kind[r + dr, c + dc] != FRAME:
            continue
        dy = (before, same, after)[dr + 1][:, None]
        dx = (before, same, after)[dc + 1][None, :]
        d2 = dy * dy + dx * dx
        nearer = d2 < best  # strictly: of two frames equally near, the first in NEIGHBOURS stays
        best[nearer] = d2[nearer]
        which[nearer] = k
    if (which < 0).any():
        raise ValueError(f"cell ({r}, {c}) has no frame among its neighbours")
    y = np.broadcast_to((r * n + i)[:, None], (n, n))
    x = np.broadcast_to((c * n + i)[None, :], (n, n))
    dr = np.array([d[0] for d in NEIGHBOURS])[which]
    dc = np.array([d[1] for d in NEIGHBOURS])[which]
    sy = np.where(dr == 0, y, np.where(dr < 0, 2 * r * n - 1 - y, 2 * (r + 1) * n - 1 - y))
    sx = np.where(dc == 0, x, np.where(dc < 0, 2 * c * n - 1 - x, 2 * (c + 1) * n - 1 - x))
    return sy, sx, which


def fill_context(canvas: np.ndarray, kind: np.ndarray, n: int) -> np.ndarray:
    """Fill every CONTEXT cell of canvas [rows * n, cols * n, ...] in place
    with the mirrored frames beside it (context_sources) and return it.
    Frame cells and EMPTY cells are not written, and every source pixel lies
    in a frame, so the cells can be filled in any order.

    joint_volume calls it on the render canvas BEFORE the first window crop
    is cut: a window conditioned on a context cell that is still black is
    the fault of Media's first drawing again.
    """
    for r, c in zip(*np.nonzero(kind == CONTEXT)):
        sy, sx, _ = context_sources(kind, int(r), int(c), n)
        canvas[r * n:(r + 1) * n, c * n:(c + 1) * n] = canvas[sy, sx]
    return canvas


def regular_grids(height: int, width: int, oy: int = 0, ox: int = 0, win: int = WIN, stride: int = STRIDE,
                  shift: int = SHIFT):
    """two_grids for a canvas whose origin moved by (oy, ox) latent cells:
    the windows keep the places they have on the canvas that did not move,
    seen from the frames. Without it a canvas that grew by one cell at the
    top or left (128 cells, not a whole number of strides of 96) would move
    every window by 256 px against the frames. With (0, 0) this is two_grids,
    window for window in the same order."""
    return [[(y, x) for y in positions(height, win, stride, (oy + s) % stride)
             for x in positions(width, win, stride, (ox + s) % stride)] for s in (0, shift)]


def context_grids(kind: np.ndarray, cell: int, shift=(0, 0), win: int = WIN):
    """The two grids of layout "context" on its canvas: inside_grids with the
    frames and the context cells together as the cells that count.

    Every regular window that touches a frame lies wholly on them
    (context_cells) and so stays where it is; what inside_grids moves or
    drops are windows on context cells alone, at the ring's own outer rim.
    The ring is drawn like the frames, by both grids at every step: with
    windows that merely touched the frames, half of the ring they read would
    be stepped by one grid only, and be at another noise level than the
    model is told (joint_sampler.joint_denoise, inside).
    """
    on = np.asarray(kind) != EMPTY
    regular = regular_grids(on.shape[0] * cell, on.shape[1] * cell, shift[0] * cell, shift[1] * cell, win)
    return inside_grids(regular, on, cell, win)


def windows_touching(grids, mask: np.ndarray, win: int = WIN) -> list[int]:
    """Per grid, the windows that hold a latent cell of `mask` [H, W] bool."""
    return [sum(1 for y, x in g if mask[y:y + win, x:x + win].any()) for g in grids]


def context_noise(draw, channels: int, old_hw, new_hw, offset):
    """The starting noise of a "context" canvas [channels, *new_hw].

    draw(shape) gives the next noise of that shape from the run's seeded
    generator. The canvas without context cells is drawn FIRST, by the call
    every drawing before this layout made, and pasted at `offset` (latent
    cells) into the larger canvas drawn next: every frame then starts from
    the noise it had in the earlier drawings of the same seed, so that the
    drawings can be compared frame by frame. Context cells start from fresh
    noise, not from mirrored noise.
    """
    first = draw((channels, *old_hw))
    noise = draw((channels, *new_hw))
    oy, ox = offset
    noise[:, oy:oy + old_hw[0], ox:ox + old_hw[1]] = first
    return noise


def layout_grids(cells: np.ndarray, cell: int, windows: str = "touching", win: int = WIN):
    """The two window grids of a run. "touching" is the expression
    joint_volume has always used, window for window in the same order.
    "context" gives them on its own larger canvas (context_cells)."""
    check_layout(windows)
    if windows == "context":
        kind, shift = context_cells(cells)
        return context_grids(kind, cell, shift, win)
    active = latent_active(cells, cell)
    regular = two_grids(*active.shape, win=win)
    if windows == "inside":
        return inside_grids(regular, cells, cell, win)
    return active_grids(regular, active, win)


def layout_counts(cells: np.ndarray, cell: int, steps: int, win: int = WIN) -> dict:
    """What each layout runs: windows a grid, distinct windows (each is
    encoded once), windows that hold part of an empty cell, and model passes
    for `steps` steps at cfg 1 (the grids take turns; cfg above 1 doubles
    them). "inside" and "context" are left out where a frame is smaller than
    the window. "context" also says how many context cells it draws, how
    many of its windows touch a frame, and how many of its passes are made
    by windows that touch none (on context cells alone, which are thrown
    away)."""
    active = latent_active(cells, cell)
    out = {}
    for name in LAYOUTS:
        if name != "touching" and cell < win:
            continue
        grids = layout_grids(cells, cell, name, win)
        on = active
        if name == "context":
            kind, _ = context_cells(cells)
            on = latent_active(kind != EMPTY, cell)  # for this layout a context cell is not empty
        out[name] = {
            "windows_per_grid": [len(g) for g in grids],
            "windows": len({k for g in grids for k in g}),
            "windows_on_empty_cells": sum(1 for g in grids for y, x in g if not on[y:y + win, x:x + win].all()),
            "forwards": sum(len(grids[i % len(grids)]) for i in range(int(steps))),
        }
        if name == "context":
            touching = windows_touching(grids, latent_active(kind == FRAME, cell), win)
            out[name].update(
                context_cells=int((kind == CONTEXT).sum()), windows_touching_frames_per_grid=touching,
                forwards_on_context_only=out[name]["forwards"] - sum(touching[i % len(touching)]
                                                                     for i in range(int(steps))))
    return out


def drawing_seconds(count: dict, decodes: int, passes: int = 1) -> float:
    """GPU seconds of one drawing by a layout's counts (an entry of
    layout_counts): its model passes (`passes` is 2 at cfg above 1, where
    every window runs with and without the prompt), the encoding of its
    windows and `decodes` decoded cells (the frames, and for "context" its
    context cells when their pictures are made). Measured at cfg 1 on
    Media's two drawings, which it gives back within 2 %."""
    return (count["forwards"] * passes * SECONDS_PER_PASS + count["windows"] * SECONDS_PER_ENCODE
            + decodes * SECONDS_PER_DECODE)


def decode_tile(latents, row: int, col: int, cells: np.ndarray, cell: int, halo: int = HALO):
    """The latent tile the frame at (row, col) is decoded from in an "inside" run.

    Returns (tile [C, h, w], oy, ox): the frame's own cell starts at latent
    (oy, ox) of the tile. The tile reaches `halo` cells beyond a side whose
    neighbour holds a frame, so that the frame's edge decodes with context,
    and ends at a side without one, as it always has at the canvas edge: an
    empty cell holds noise no window ever stepped. Where two sides have their
    halo but the diagonal cell between them is empty, that corner of the
    rectangle is filled by reflection: the two halo strips mirrored into it
    and cross-faded, each strongest beside itself, so the fill runs on from
    both strips without an edge. Nothing is read from an empty cell.

    With all eight neighbours present the tile is the slice the "touching"
    decode takes. `latents` is a torch tensor [C, H, W] on any device.
    """
    import torch

    rows, cols = cells.shape
    if not cells[row, col]:
        raise ValueError(f"cell ({row}, {col}) holds no frame")
    if halo > cell:
        raise ValueError(f"halo {halo} is wider than a frame of {cell} latent cells")

    def has(r, c):
        return 0 <= r < rows and 0 <= c < cols and bool(cells[r, c])

    y0, x0 = row * cell, col * cell
    y1, x1 = y0 + cell, x0 + cell
    up, down = (halo if has(row - 1, col) else 0), (halo if has(row + 1, col) else 0)
    left, right = (halo if has(row, col - 1) else 0), (halo if has(row, col + 1) else 0)
    tile = latents.new_empty((latents.shape[0], up + cell + down, left + cell + right))
    # The frame with its halo strips: a cross of two bands
    tile[:, :, left:left + cell] = latents[:, y0 - up:y1 + down, x0:x1]
    tile[:, up:up + cell, :] = latents[:, y0:y1, x0 - left:x1 + right]

    k = torch.arange(halo, device=latents.device, dtype=latents.dtype)
    for above, v in ((True, up), (False, down)):
        for before, h in ((True, left), (False, right)):
            if not (v and h):
                continue
            ys = slice(y0 - halo, y0) if above else slice(y1, y1 + halo)  # the corner's place on the canvas
            xs = slice(x0 - halo, x0) if before else slice(x1, x1 + halo)
            ty = slice(0, halo) if above else slice(up + cell, up + cell + halo)  # and in the tile
            tx = slice(0, halo) if before else slice(left + cell, left + cell + halo)
            if has(row - 1 if above else row + 1, col - 1 if before else col + 1):
                tile[:, ty, tx] = latents[:, ys, xs]
                continue
            # The strip above or below the frame, mirrored across the frame's side line,
            # and the strip beside the frame, mirrored across its top or bottom line
            own_x = slice(x0, x0 + halo) if before else slice(x1 - halo, x1)
            own_y = slice(y0, y0 + halo) if above else slice(y1 - halo, y1)
            from_rows = latents[:, ys, own_x].flip(2)
            from_cols = latents[:, own_y, xs].flip(1)
            a = (k.flip(0) if above else k)[:, None]  # steps away from the strip beside the frame
            b = (k.flip(0) if before else k)[None, :]  # steps away from the strip above or below it
            share = (a + 0.5) / (a + b + 1.0)
            tile[:, ty, tx] = share * from_rows + (1.0 - share) * from_cols
    return tile, up, left


def inside_smoke() -> dict:
    """The "inside" layout, its weights and decode_tile on a toy canvas with
    empty cells and a toy predictor (no model), for check_env: the launch
    then shows that the deployed code has them, and an import or shape error
    shows up on a CPU instead of on an H100.

    The latents of the empty cells are NaN and the predictor's answer hangs
    on its whole window, as the model's does, so one window or one decode
    tile that reads an empty cell turns frames NaN. The touching layout on
    the same canvas does exactly that, which shows the check can see it.
    """
    import torch

    from .joint_sampler import joint_denoise

    cell, C, sigmas = WIN, 4, [1.0, 0.5, 0.0]
    # 3 x 3 cells with three corners empty: the middle frame's tile needs three
    # reflected corners and one real one
    frames = [{"name": f"f{c}{r}", "col": c, "row": r} for c, r in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2))]
    cells = cell_map(frames)
    active = latent_active(cells, cell)
    act = torch.from_numpy(active)
    lh, lw = active.shape
    grids = layout_grids(cells, cell, "inside")
    touching = layout_grids(cells, cell, "touching")

    def on_empty(layout):
        return sum(1 for g in layout for y, x in g if not active[y:y + WIN, x:x + WIN].all())

    yy, xx = torch.meshgrid(torch.arange(lh, dtype=torch.float32), torch.arange(lw, dtype=torch.float32), indexing="ij")
    x0 = torch.stack([torch.sin(yy / 40 + c) * torch.cos(xx / 55 - c) for c in range(C)])
    noise = torch.randn((C, lh, lw), generator=torch.Generator().manual_seed(0))
    noise[:, ~act] = float("nan")

    def predict(x_win, y, x, sigma):  # toward x0, and NaN all over if any cell of the window is
        return (x_win - x0[:, y:y + x_win.shape[1], x:x + x_win.shape[2]]) / max(sigma, 1e-6) + 0.0 * x_win.sum()

    # The sampler itself refuses a window over an empty cell (windows.check_inside)
    lat = joint_denoise(noise, sigmas, grids, predict, WIN, active=act, inside=True)
    if not torch.allclose(lat[:, act], x0[:, act], atol=1e-4):  # NaN is not close to anything
        raise RuntimeError("the inside layout does not give the oracle's picture on the frames: "
                           "a window read an empty cell, or the weights do not share out one prediction")
    leak = joint_denoise(noise, sigmas, touching, predict, WIN, active=act)
    if bool(torch.isfinite(leak[:, act]).all()):
        raise RuntimeError("the check cannot see a window that reads an empty cell")

    tiles = {}
    for f in frames:
        tile, oy, ox = decode_tile(lat, f["row"], f["col"], cells, cell)
        if not bool(torch.isfinite(tile).all()):
            raise RuntimeError(f"the decode tile of {f['name']} read an empty cell")
        own = lat[:, f["row"] * cell:(f["row"] + 1) * cell, f["col"] * cell:(f["col"] + 1) * cell]
        if not torch.equal(tile[:, oy:oy + cell, ox:ox + cell], own):
            raise RuntimeError(f"the decode tile of {f['name']} does not hold the frame where it says")
        tiles[f["name"]] = [int(tile.shape[1]), int(tile.shape[2]), int(oy), int(ox)]
    return {"canvas_cells": [lh, lw], "frames": len(frames),
            "windows_touching": [len(g) for g in touching], "touching_on_empty_cells": on_empty(touching),
            "windows_inside": [len(g) for g in grids], "inside_on_empty_cells": on_empty(grids),
            "oracle_exact": True, "touching_reads_empty_cells": True, "tiles_h_w_oy_ox": tiles}


def context_smoke() -> dict:
    """The "context" layout on a toy lattice and a toy predictor (no model),
    for check_env: the launch then shows that the deployed code has it, and
    an import or shape error shows up on a CPU instead of on an H100.

    The four frames lie in row 0 and column 0 as well, so the canvas shifts
    and the grids need their offsets. Checked, each with an error that says
    what broke: every window that touches a frame is a regular one with its
    full ramps; the fill; the frames' starting noise; the oracle's picture on
    frames and context cells with NaN in the empty cells (one window over an
    empty cell turns them NaN); every frame's decode tile with a drawn halo
    on all four sides. Regular windows that merely touch the frames, laid
    over the same canvas, leave ring cells they read off the oracle's
    picture: that shows the check can see a ring that is not drawn on
    schedule.
    """
    import torch

    from .joint_sampler import joint_denoise

    cell, C, sigmas = WIN, 4, [1.0, 0.5, 0.0]
    frames = [{"name": f"f{c}{r}", "col": c, "row": r} for c, r in ((0, 0), (1, 0), (1, 1), (2, 1))]
    cells = cell_map(frames)
    kind, (top, left) = context_cells(cells)
    on = kind != EMPTY
    active, on_frames = latent_active(on, cell), latent_active(kind == FRAME, cell)
    lh, lw = active.shape
    lh0, lw0 = cells.shape[0] * cell, cells.shape[1] * cell
    oy, ox = top * cell, left * cell
    grids = context_grids(kind, cell, (top, left))
    check_inside(grids, active)
    full = np.outer(tent(), tent())
    for g, phase in zip(grids, (0, SHIFT)):
        for y, x in g:
            if on_frames[y:y + WIN, x:x + WIN].any() and not (
                    (y - oy) % STRIDE == phase and (x - ox) % STRIDE == phase
                    and np.array_equal(inside_weight(y, x, active), full)):
                raise RuntimeError(f"window ({y}, {x}) touches a frame and is not a regular window with full ramps")

    # The fill, on a made-up picture of 16 px a cell: black wherever no frame lies
    n = 16
    px_kind = np.repeat(np.repeat(kind, n, axis=0), n, axis=1)
    picture = np.random.default_rng(0).integers(1, 255, (*px_kind.shape, 3), dtype=np.uint8)
    picture[px_kind != FRAME] = 0
    before = picture.copy()
    fill_context(picture, kind, n)
    above = picture[(top - 1) * n:top * n, left * n:(left + 1) * n]  # the cell over the first frame: a straight side
    if not (np.array_equal(picture[px_kind == FRAME], before[px_kind == FRAME]) and picture[px_kind == CONTEXT].all()
            and not picture[px_kind == EMPTY].any()
            and np.array_equal(above, picture[top * n:(top + 1) * n, left * n:(left + 1) * n][::-1])):
        raise RuntimeError("the fill changed a frame, left a context pixel black, wrote into an empty cell "
                           "or is no mirror beside a frame")

    gen = torch.Generator().manual_seed(0)
    noise = context_noise(lambda shape: torch.randn(shape, generator=gen), C, (lh0, lw0), (lh, lw), (oy, ox))
    if not torch.equal(noise[:, oy:oy + lh0, ox:ox + lw0], torch.randn((C, lh0, lw0),
                                                                     generator=torch.Generator().manual_seed(0))):
        raise RuntimeError("the frames do not start from the noise of the canvas without context cells")
    act, frm = torch.from_numpy(active), torch.from_numpy(on_frames)
    noise[:, ~act] = float("nan")
    yy, xx = torch.meshgrid(torch.arange(lh, dtype=torch.float32), torch.arange(lw, dtype=torch.float32), indexing="ij")
    x0 = torch.stack([torch.sin(yy / 40 + c) * torch.cos(xx / 55 - c) for c in range(C)])

    def predict(x_win, y, x, sigma):  # toward x0, and NaN all over if any cell of the window is
        return (x_win - x0[:, y:y + x_win.shape[1], x:x + x_win.shape[2]]) / max(sigma, 1e-6) + 0.0 * x_win.sum()

    lat = joint_denoise(noise, sigmas, grids, predict, WIN, active=act, inside=True)
    if not torch.allclose(lat[:, act], x0[:, act], atol=1e-4):  # NaN is not close to anything
        raise RuntimeError("the context layout does not give the oracle's picture on frames and context cells: "
                           "a window read an empty cell, or the ring is not drawn at every step")
    # The same canvas under regular windows that only touch the frames: the ring cells they read
    # are stepped by one grid and not by the other
    literal = active_grids(regular_grids(lh, lw, oy, ox), on_frames)
    read = np.zeros((lh, lw), bool)
    for g in literal:
        for y, x in g:
            read[y:y + WIN, x:x + WIN] = True
    ring = torch.from_numpy(read) & act & ~frm
    leak = joint_denoise(noise, sigmas, literal, predict, WIN, active=frm)
    if not bool(ring.any()) or torch.allclose(leak[:, ring], x0[:, ring], atol=1e-4):
        raise RuntimeError("the check cannot see a ring that is stepped by one grid only")

    for f in frames:
        r, c = f["row"] + top, f["col"] + left
        tile, ty, tx = decode_tile(lat, r, c, on, cell)
        plain = lat[:, r * cell - HALO:(r + 1) * cell + HALO, c * cell - HALO:(c + 1) * cell + HALO]
        if (ty, tx) != (HALO, HALO) or not torch.equal(tile, plain) or not bool(torch.isfinite(tile).all()):
            raise RuntimeError(f"the decode tile of {f['name']} is not the frame with a drawn halo on all four sides")
    return {"canvas_cells": [lh, lw], "shift_cells": [top, left], "frames": len(frames),
            "context_cells": int((kind == CONTEXT).sum()), "windows_context": [len(g) for g in grids],
            "windows_touching_frames": windows_touching(grids, on_frames), "context_on_empty_cells": 0,
            "frames_on_regular_windows": True, "fill_is_a_mirror": True, "frame_noise_kept": True,
            "oracle_exact": True, "ring_under_touching_windows_off_the_oracle": True,
            "tile_h_w": [cell + 2 * HALO, cell + 2 * HALO]}
