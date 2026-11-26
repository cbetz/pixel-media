"""The joint canvas' cells without a frame: the layout switch, the ring of
context cells and its mirror fill, the decode tile, the launch smokes, and
the GPU job's and the launch script's own lines.

Nothing here reaches Modal. gpu/modal_app.py and scripts/15_joint_sample.py
are loaded with a stand-in for the modal package (fake_modal), and the GPU
method runs on the CPU against a stand-in pipeline (FakePipe) whose "model"
redraws the render as it is: that exercises every line the job runs between
the upload and the saved frames, which otherwise only a paid drawing would.
"""

import importlib.machinery
import importlib.util
import inspect
import json
import os
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from pixelmedia.joint_canvas import (
    CONTEXT,
    EMPTY,
    FRAME,
    HALO,
    LAYOUTS,
    NEIGHBOURS,
    cell_map,
    check_layout,
    context_cells,
    context_frames,
    context_grids,
    context_noise,
    context_smoke,
    context_sources,
    decode_tile,
    drawing_seconds,
    fill_context,
    inside_smoke,
    latent_active,
    layout_counts,
    layout_grids,
)
from pixelmedia.projection import REPO_ROOT
from pixelmedia.windows import WIN, active_grids, inside_grids, two_grids

MEDIA_ROWS = {2: range(2, 8), 3: range(2, 10), 4: range(2, 9), 5: range(3, 8), 6: range(4, 6)}  # row -> columns


def media_frames():
    return [{"name": f"frame_{c:02d}_{r:02d}", "col": c, "row": r} for r, cs in MEDIA_ROWS.items() for c in cs]


# --- The cell map and the switch ---

def test_cell_map_runs_from_cell_zero_to_the_last_frame():
    cells = cell_map(media_frames())
    assert cells.shape == (7, 10) and cells.sum() == 28
    assert not cells[:2].any() and not cells[:, :2].any() and cells[6, 4] and not cells[6, 6]
    assert latent_active(cells, 128).shape == (896, 1280)
    assert np.array_equal(latent_active(np.array([[1, 0]], bool), 2), np.array([[1, 1, 0, 0], [1, 1, 0, 0]], bool))
    with pytest.raises(ValueError, match="no frames"):
        cell_map([])


def test_check_layout_refuses_what_is_not_built():
    assert LAYOUTS == ("touching", "inside", "context")
    check_layout("touching", ["frame_00_00"], {"windows": []})  # today's path takes both
    check_layout("inside")
    check_layout("inside", [], None)
    with pytest.raises(ValueError, match="not built for known frames or landmarks"):
        check_layout("inside", ["frame_00_00"])
    with pytest.raises(ValueError, match="not built for known frames or landmarks"):
        check_layout("inside", None, {"windows": []})
    with pytest.raises(ValueError, match="must be one of touching, inside, context, not 'outside'"):
        check_layout("outside")
    # The layout with context cells: like "inside", its windows are not the ones the known band's
    # repair pass and the landmark plan are made for
    check_layout("context")
    check_layout("context", [], None)
    with pytest.raises(ValueError, match='windows="context" is not built for known frames or landmarks'):
        check_layout("context", ["frame_00_00"])
    with pytest.raises(ValueError, match='windows="context" is not built for known frames or landmarks'):
        check_layout("context", None, {"windows": []})
    reviewed = 'windows="inside" is not built for known frames or landmarks yet; use "touching" for those runs'
    with pytest.raises(ValueError) as refusal:
        check_layout("inside", ["frame_00_00"])
    assert str(refusal.value) == reviewed, "the words of the refusal that was reviewed, unchanged"


def test_layout_grids_touching_is_the_expression_the_job_has_always_used():
    rng = np.random.default_rng(11)
    maps = [cell_map(media_frames())] + [rng.random((rng.integers(1, 6), rng.integers(1, 6))) < 0.7 for _ in range(20)]
    for cells in maps:
        if not cells.any():
            continue
        active = latent_active(cells, WIN)
        regular = two_grids(*active.shape)
        assert layout_grids(cells, WIN, "touching") == active_grids(regular, active)
        assert layout_grids(cells, WIN) == active_grids(regular, active)  # the default
        assert layout_grids(cells, WIN, "inside") == inside_grids(regular, cells, WIN)
    with pytest.raises(ValueError):
        layout_grids(maps[0], WIN, "outside")


def test_layout_counts_on_medias_lattice():
    # What the first drawing's result.json reports (63 and 78 windows, 564 passes), and what the
    # next one must report with --windows inside
    counts = layout_counts(cell_map(media_frames()), 128, 8)
    assert counts == {
        "touching": {"windows_per_grid": [63, 78], "windows": 141, "windows_on_empty_cells": 80, "forwards": 564},
        "inside": {"windows_per_grid": [62, 62], "windows": 115, "windows_on_empty_cells": 0, "forwards": 496},
        # ... and the third with --windows context: 30 context cells round the 28 frames; 147 of its
        # windows touch a frame, and 388 of the 976 passes are made by windows that touch none
        "context": {"windows_per_grid": [116, 128], "windows": 234, "windows_on_empty_cells": 0, "forwards": 976,
                    "context_cells": 30, "windows_touching_frames_per_grid": [69, 78],
                    "forwards_on_context_only": 388},
    }
    # Frames smaller than a window cannot be drawn alone: only today's layout is counted
    assert list(layout_counts(np.ones((4, 4), bool), 64, 8)) == ["touching"]
    # An odd number of steps: the first grid runs once more, also among the windows that touch a frame
    odd = layout_counts(cell_map(media_frames()), 128, 5)["context"]
    assert (odd["forwards"], odd["forwards_on_context_only"]) == (3 * 116 + 2 * 128, 3 * (116 - 69) + 2 * (128 - 78))


def test_drawing_seconds_gives_back_medias_two_drawings():
    # The estimate the launch prints: the two drawings' own records within 2 % (321.2 s and 277.3 s on
    # the GPU), and the context layout with and without the pictures of its 30 context cells
    counts = layout_counts(cell_map(media_frames()), 128, 8)
    assert drawing_seconds(counts["touching"], 28) == pytest.approx(321.2, rel=0.02)
    assert drawing_seconds(counts["inside"], 28) == pytest.approx(277.3, rel=0.02)
    assert drawing_seconds(counts["context"], 58) == pytest.approx(555.3, abs=0.1)
    assert drawing_seconds(counts["context"], 28) == pytest.approx(534.6, abs=0.1)
    # cfg above 1 runs every window twice a step: the passes double, the encoding and decoding do not
    twice = drawing_seconds(counts["inside"], 28, passes=2) - drawing_seconds(counts["inside"], 28)
    assert twice == pytest.approx(496 * 0.48)


# --- The context layout: one ring of cells round the frames, filled with their mirror ---

def lattice(kind):
    return ["".join(".F+"[v] for v in row) for row in kind]


def cells_of(rows):
    return np.array([[ch == "F" for ch in row] for row in rows], bool)


def test_context_cells_are_one_ring_round_the_frames():
    kind, shift = context_cells(cell_map(media_frames()))
    # No frame in row 0 or column 0: the origin stays, the canvas grows one cell right and one below
    assert shift == (0, 0) and kind.dtype == np.uint8
    assert lattice(kind) == ["...........",
                             ".++++++++..",
                             ".+FFFFFF+++",
                             ".+FFFFFFFF+",
                             ".+FFFFFFF++",
                             ".++FFFFF++.",
                             "..++FF+++..",
                             "...++++...."]
    assert [(kind == v).sum() for v in (FRAME, CONTEXT, EMPTY)] == [28, 30, 30]
    assert kind[1, 1] == CONTEXT, "a cell that touches a frame by a corner only belongs to the ring"
    # The suite's S has frames in row 0 and in column 0: the canvas grows there too, and the frames shift
    kind, shift = context_cells(cell_map(TOY))
    assert shift == (1, 1) and lattice(kind) == ["++++.", "+FF++", "++FF+", ".++++"]
    # One axis alone: a frame in row 0 but none in column 0
    kind, shift = context_cells(cells_of([".F", ".F"]))
    assert shift == (1, 0) and lattice(kind) == ["+++", "+F+", "+F+", "+++"]
    kind, shift = context_cells(cells_of(["F"]))
    assert shift == (1, 1) and lattice(kind) == ["+++", "+F+", "+++"]
    # A gap of one cell, a notch and a hole are context cells like any other
    assert lattice(context_cells(cells_of(["F.F"]))[0]) == ["+++++", "+F+F+", "+++++"]
    assert lattice(context_cells(cells_of(["FFF", "F.F", "FFF"]))[0])[2] == "+F+F+"


def test_context_cells_on_random_maps_follow_the_rule():
    # Written out cell by cell: a cell is FRAME where the map has a frame, CONTEXT where it has none
    # and one of its eight neighbours has, EMPTY elsewhere; the map lies at the shift, and the canvas
    # has exactly one more row below and one more column to the right
    rng = np.random.default_rng(5)
    for _ in range(200):
        cells = rng.random((rng.integers(1, 6), rng.integers(1, 7))) < rng.uniform(0.1, 0.9)
        if not cells[-1].any() or not cells[:, -1].any():
            continue  # cell_map always ends on a frame's row and column
        kind, (top, left) = context_cells(cells)
        assert (top, left) == (int(cells[0].any()), int(cells[:, 0].any()))
        assert kind.shape == (cells.shape[0] + top + 1, cells.shape[1] + left + 1)
        for r in range(kind.shape[0]):
            for c in range(kind.shape[1]):
                def frame(rr, cc):
                    rr, cc = rr - top, cc - left
                    return 0 <= rr < cells.shape[0] and 0 <= cc < cells.shape[1] and bool(cells[rr, cc])

                near = any(frame(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1))
                assert kind[r, c] == (FRAME if frame(r, c) else CONTEXT if near else EMPTY), (r, c)


def test_context_frames_are_named_by_the_areas_own_lattice():
    kind, shift = context_cells(cell_map(media_frames()))
    ring = context_frames(kind, shift)
    assert len(ring) == 30 and ring[0] == {"name": "context_01_01", "col": 1, "row": 1}
    assert ring[-1] == {"name": "context_06_07", "col": 6, "row": 7}
    # context_08_02 lies where frame_08_02 would: right of frame_07_02, the last frame of row 2
    assert {"name": "context_08_02", "col": 8, "row": 2} in ring
    assert not {f["name"] for f in ring} & {f["name"] for f in media_frames()}
    # On a canvas that shifted, the ring's first row and column lie before the area's row and column 0
    kind, shift = context_cells(cell_map(TOY))
    ring = context_frames(kind, shift)
    assert [f["name"] for f in ring][:5] == ["context_-1_-1", "context_00_-1", "context_01_-1", "context_02_-1",
                                             "context_-1_00"]
    assert all(kind[f["row"] + shift[0], f["col"] + shift[1]] == CONTEXT for f in ring) and len(ring) == 14
    assert all(type(f["col"]) is int and type(f["row"]) is int for f in ring), "the job's result goes through JSON"


def nearest_fold_reference(picture, kind, n):
    """fill_context written out plainly: each context cell from numpy's
    symmetric padding of every frame beside it, pixel by pixel the frame whose
    cell is nearest (sides before corners where two are equally near)."""
    out = picture.copy()
    rows, cols = kind.shape
    for r, c in zip(*np.nonzero(kind == CONTEXT)):
        yy, xx = np.mgrid[r * n:(r + 1) * n, c * n:(c + 1) * n]
        best = np.full((n, n), np.inf)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            fr, fc = r + dr, c + dc
            if not (0 <= fr < rows and 0 <= fc < cols) or kind[fr, fc] != FRAME:
                continue
            frame = picture[fr * n:(fr + 1) * n, fc * n:(fc + 1) * n]
            mirrored = np.pad(frame, ((n, n), (n, n), (0, 0)), mode="symmetric")
            image = mirrored[(1 - dr) * n:(2 - dr) * n, (1 - dc) * n:(2 - dc) * n]  # the frame continued into this cell
            dy = np.maximum(0, np.maximum(fr * n - yy, yy - ((fr + 1) * n - 1)))  # steps to the frame's cell
            dx = np.maximum(0, np.maximum(fc * n - xx, xx - ((fc + 1) * n - 1)))
            nearer = dy * dy + dx * dx < best
            best[nearer] = (dy * dy + dx * dx)[nearer]
            out[r * n:(r + 1) * n, c * n:(c + 1) * n][nearer] = image[nearer]
    return out


def made_up_picture(kind, n, seed=1):
    """A picture of n px a cell: random colours 1..254 on the frames, black elsewhere."""
    px_kind = np.repeat(np.repeat(kind, n, axis=0), n, axis=1)
    picture = np.random.default_rng(seed).integers(1, 255, (*px_kind.shape, 3), dtype=np.uint8)
    picture[px_kind != FRAME] = 0
    return picture, px_kind


CONTEXT_SHAPES = {
    "Media": ["..........", "..........", "..FFFFFF..", "..FFFFFFFF", "..FFFFFFF.", "...FFFFF..", "....FF...."],
    "the suite's S": ["FF.", ".FF"],
    "the smoke's six": [".F.", "FFF", ".FF"],
    "one frame": ["F"],
    "a gap of one cell": ["F.F"],
    "a notch": ["FFF", "F.F"],
    "a hole": ["FFF", "F.F", "FFF"],
    "a diagonal pair": ["F.", ".F"],
}


@pytest.mark.parametrize("name", list(CONTEXT_SHAPES))
def test_fill_context_fills_the_ring_and_nothing_else(name):
    kind, _ = context_cells(cells_of(CONTEXT_SHAPES[name]))
    n = 12
    picture, px_kind = made_up_picture(kind, n)
    before = picture.copy()
    assert fill_context(picture, kind, n) is picture, "in place: the job's render canvas is 277 MB"
    assert np.array_equal(picture[px_kind == FRAME], before[px_kind == FRAME]), "a frame pixel changed"
    assert picture[px_kind == CONTEXT].all(), "a context pixel was left black"
    assert not picture[px_kind == EMPTY].any(), "an empty cell was written"
    assert np.array_equal(picture, nearest_fold_reference(before, kind, n))
    # Every pixel of the ring is a pixel of the frame context_sources names for it
    for r, c in zip(*np.nonzero(kind == CONTEXT)):
        sy, sx, which = context_sources(kind, int(r), int(c), n)
        dr, dc = np.array(NEIGHBOURS)[which].transpose(2, 0, 1)
        assert np.array_equal(sy // n, r + dr) and np.array_equal(sx // n, c + dc)
        assert (px_kind[sy, sx] == FRAME).all()
        assert np.array_equal(picture[r * n:(r + 1) * n, c * n:(c + 1) * n], before[sy, sx])


def test_fill_context_mirror_rules_cell_by_cell():
    # Three frames in an L: straight sides on every side of the L, cells that touch a frame by a corner
    # only, and one inner corner (frames above and to the left of cell (2, 2))
    kind, shift = context_cells(cells_of(["FF", "F."]))
    assert shift == (1, 1) and lattice(kind) == ["++++", "+FF+", "+F++", "+++."]
    n = 10
    picture, _ = made_up_picture(kind, n, seed=2)
    fill_context(picture, kind, n)

    def cell(r, c):
        return picture[r * n:(r + 1) * n, c * n:(c + 1) * n]

    # A straight side: the plain mirror of the frame beside it, also where a second frame touches by a corner
    assert np.array_equal(cell(0, 1), cell(1, 1)[::-1]) and np.array_equal(cell(0, 2), cell(1, 2)[::-1])
    assert np.array_equal(cell(1, 0), cell(1, 1)[:, ::-1]) and np.array_equal(cell(2, 0), cell(2, 1)[:, ::-1])
    assert np.array_equal(cell(1, 3), cell(1, 2)[:, ::-1]) and np.array_equal(cell(3, 1), cell(2, 1)[::-1])
    # A corner only: the double mirror, numpy's symmetric padding
    padded = np.pad(cell(1, 1), ((n, n), (n, n), (0, 0)), mode="symmetric")
    assert np.array_equal(cell(0, 0), padded[:n, :n]) and np.array_equal(cell(0, 0), cell(1, 1)[::-1, ::-1])
    assert np.array_equal(cell(0, 3), cell(1, 2)[::-1, ::-1]) and np.array_equal(cell(2, 3), cell(1, 2)[::-1, ::-1])
    assert np.array_equal(cell(3, 0), cell(2, 1)[::-1, ::-1]) and np.array_equal(cell(3, 2), cell(2, 1)[::-1, ::-1])
    # The inner corner: split on the bisector, each half the plain mirror of its nearer frame. A hard
    # cut and no blend: every pixel is one frame's pixel. The diagonal itself goes to the frame above
    # (sides in the order up, down, left, right)
    i, j = np.mgrid[0:n, 0:n]
    from_above, from_left = cell(1, 2)[::-1], cell(2, 1)[:, ::-1]
    assert np.array_equal(cell(2, 2)[i <= j], from_above[i <= j])
    assert np.array_equal(cell(2, 2)[i > j], from_left[i > j])
    assert not np.array_equal(cell(2, 2), from_above) and not np.array_equal(cell(2, 2), from_left)
    _, _, which = context_sources(kind, 2, 2, n)
    assert sorted(np.unique(which).tolist()) == [0, 2] and (which[i == j] == 0).all()
    with pytest.raises(ValueError, match="has no frame among its neighbours"):
        context_sources(kind, 3, 3, n)


def fold_lines(picture, kind, n):
    """Per frame side that faces a context cell: (side, pixels of the first
    line beyond the fold that differ from the frame's last line before it,
    pixels of that line taken from another frame)."""
    rows, cols = kind.shape
    out = []
    for r, c in zip(*np.nonzero(kind == CONTEXT)):
        _, _, which = context_sources(kind, int(r), int(c), n)
        for k, (dr, dc) in enumerate(NEIGHBOURS[:4]):
            if not (0 <= r + dr < rows and 0 <= c + dc < cols) or kind[r + dr, c + dc] != FRAME:
                continue
            if dr:
                mine = picture[r * n if dr < 0 else (r + 1) * n - 1, c * n:(c + 1) * n]
                theirs = picture[r * n - 1 if dr < 0 else (r + 1) * n, c * n:(c + 1) * n]
                own = which[0 if dr < 0 else n - 1] == k
            else:
                mine = picture[r * n:(r + 1) * n, c * n if dc < 0 else (c + 1) * n - 1]
                theirs = picture[r * n:(r + 1) * n, c * n - 1 if dc < 0 else (c + 1) * n]
                own = which[:, 0 if dc < 0 else n - 1] == k
            assert np.array_equal(mine[own], theirs[own]), "no mirror beside the fold"
            out.append((("up", "down", "left", "right")[k], int((mine != theirs).any(axis=1).sum()), int((~own).sum())))
    return out


def test_fill_context_is_an_exact_mirror_at_every_fold_of_media():
    # 26 frame sides of Media face a context cell. Beside each the picture runs on as its own mirror,
    # pixel for pixel, but for one pixel on six of them: the corner pixel of an inner-corner cell, which
    # lies on the bisector and goes to the frame above or below
    kind, _ = context_cells(cell_map(media_frames()))
    n = 16
    picture, _ = made_up_picture(kind, n, seed=3)
    fill_context(picture, kind, n)
    folds = fold_lines(picture, kind, n)
    # the frame sides: a context cell's "up" is the bottom side of the frame above it
    assert len(folds) == 26 and [sum(1 for s, _, _ in folds if s == side) for side in ("up", "down", "left", "right")] \
        == [8, 8, 5, 5]
    assert sorted(other for _, _, other in folds) == [0] * 20 + [1] * 6
    assert all(differ <= other for _, differ, other in folds)
    # The rules by cell: 14 beside a straight side, 10 at a corner only, 6 at an inner corner
    rules = []
    for r, c in zip(*np.nonzero(kind == CONTEXT)):
        used = np.unique(context_sources(kind, int(r), int(c), n)[2]).tolist()
        rules.append("corner" if used[0] >= 4 else "straight" if len(used) == 1 else "inner")
    assert [rules.count(k) for k in ("straight", "corner", "inner")] == [14, 10, 6]


@pytest.mark.parametrize("cells,shift", [(["..", ".F"], (0, 0)), (["FF.", ".FF"], (1, 1)), ([".F"], (1, 0))])
def test_context_noise_starts_the_frames_from_the_noise_they_had(cells, shift):
    # The canvas without the ring is drawn first, by the call every earlier drawing made (torch.randn
    # of that shape from the seeded generator), the larger canvas next from the same generator
    cells = cells_of(cells)
    kind, got = context_cells(cells)
    assert got == shift
    cell, C, seed = 8, 3, 7
    old, new = (cells.shape[0] * cell, cells.shape[1] * cell), (kind.shape[0] * cell, kind.shape[1] * cell)
    oy, ox = shift[0] * cell, shift[1] * cell
    gen = torch.Generator().manual_seed(seed)
    shapes = []

    def draw(shape):
        shapes.append(tuple(shape))
        return torch.randn(shape, generator=gen)

    noise = context_noise(draw, C, old, new, (oy, ox))
    assert shapes == [(C, *old), (C, *new)] and tuple(noise.shape) == (C, *new)
    earlier = torch.randn((C, *old), generator=torch.Generator().manual_seed(seed))
    assert torch.equal(noise[:, oy:oy + old[0], ox:ox + old[1]], earlier)
    # Outside that block the noise is the second draw's: fresh, and not the first draw laid elsewhere
    again = torch.Generator().manual_seed(seed)
    torch.randn((C, *old), generator=again)
    second = torch.randn((C, *new), generator=again)
    outside = torch.ones(new, dtype=torch.bool)
    outside[oy:oy + old[0], ox:ox + old[1]] = False
    assert torch.equal(noise[:, outside], second[:, outside])
    # A canvas drawn at the larger shape alone gives the frames other noise: that is what must not happen
    alone = torch.randn((C, *new), generator=torch.Generator().manual_seed(seed))
    assert not torch.equal(alone[:, oy:oy + old[0], ox:ox + old[1]], earlier)


def test_layout_grids_context_is_the_inside_layout_of_frames_and_ring():
    for name, rows in CONTEXT_SHAPES.items():
        cells = cells_of(rows)
        kind, shift = context_cells(cells)
        grids = layout_grids(cells, WIN, "context")
        assert grids == context_grids(kind, WIN, shift), name
        on = latent_active(kind != EMPTY, WIN)
        assert all(on[y:y + WIN, x:x + WIN].all() for g in grids for y, x in g), name
        if shift == (0, 0):
            # the origin did not move: the "inside" layout of the larger cell map, window for window
            assert grids == layout_grids(kind != EMPTY, WIN, "inside"), name
    # where the origin moved, the "inside" layout of the larger map is NOT it: its windows would lie
    # 256 px off the places they have without the ring
    cells = cells_of(CONTEXT_SHAPES["the suite's S"])
    kind, _ = context_cells(cells)
    assert layout_grids(cells, WIN, "context") != layout_grids(kind != EMPTY, WIN, "inside")
    with pytest.raises(ValueError, match="smaller than the window"):
        layout_grids(np.ones((2, 2), bool), 64, "context")


# --- The decode tile ---

def reference_tile(lat, row, col, cells, cell, halo):
    """decode_tile written out cell by cell: slow, and plain to read."""
    rows, cols = cells.shape

    def has(r, c):
        return 0 <= r < rows and 0 <= c < cols and bool(cells[r, c])

    y0, x0 = row * cell, col * cell
    y1, x1 = y0 + cell, x0 + cell
    up, down = (halo if has(row - 1, col) else 0), (halo if has(row + 1, col) else 0)
    left, right = (halo if has(row, col - 1) else 0), (halo if has(row, col + 1) else 0)
    out = np.full((lat.shape[0], up + cell + down, left + cell + right), np.nan, np.float64)
    for i in range(out.shape[1]):
        for j in range(out.shape[2]):
            y, x = y0 - up + i, x0 - left + j
            if has(y // cell, x // cell):
                out[:, i, j] = lat[:, y, x]
                continue
            # A corner of the rectangle on an empty diagonal cell: a steps beyond the frame's
            # top or bottom line, b steps beyond its side line
            a = y0 - 1 - y if y < y0 else y - y1
            b = x0 - 1 - x if x < x0 else x - x1
            mirror_y = y0 + a if y < y0 else y1 - 1 - a
            mirror_x = x0 + b if x < x0 else x1 - 1 - b
            share = (a + 0.5) / (a + b + 1.0)
            out[:, i, j] = share * lat[:, y, mirror_x] + (1 - share) * lat[:, mirror_y, x]
    return out, up, left


def test_decode_tile_on_every_neighbourhood_there_is():
    # All 512 maps of 3 x 3 cells, every frame of each: the canvas edge on any side, any of the
    # eight neighbours missing. The empty cells hold NaN: one value read from them would show
    cell, halo = 4, 2
    lat = torch.randn(2, 3 * cell, 3 * cell, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    tiles = 0
    for bits in range(512):
        cells = np.array([(bits >> k) & 1 for k in range(9)], bool).reshape(3, 3)
        poisoned = lat.clone()
        poisoned[:, ~torch.from_numpy(latent_active(cells, cell))] = float("nan")
        for row, col in zip(*np.nonzero(cells)):
            tile, oy, ox = decode_tile(poisoned, int(row), int(col), cells, cell, halo)
            want, up, left = reference_tile(lat.numpy(), row, col, cells, cell, halo)
            assert (oy, ox) == (up, left) and tuple(tile.shape) == want.shape
            assert torch.isfinite(tile).all(), "the tile read an empty cell"
            assert np.allclose(tile.numpy(), want, rtol=0, atol=1e-12)
            own = lat[:, row * cell:(row + 1) * cell, col * cell:(col + 1) * cell]
            assert torch.equal(tile[:, oy:oy + cell, ox:ox + cell], own)
            tiles += 1
    assert tiles == 9 * 256


def test_decode_tile_with_all_neighbours_is_todays_slice():
    # ... which the "touching" decode still takes: the halo cut at the canvas edge
    rows, cols, cell = 3, 4, 2 * HALO
    cells = np.ones((rows, cols), bool)
    lat = torch.randn(3, rows * cell, cols * cell, generator=torch.Generator().manual_seed(2))
    lh, lw = lat.shape[1:]
    for row in range(rows):
        for col in range(cols):
            y0, x0 = row * cell, col * cell
            ya, xa = max(0, y0 - HALO), max(0, x0 - HALO)
            yb, xb = min(lh, y0 + cell + HALO), min(lw, x0 + cell + HALO)
            tile, oy, ox = decode_tile(lat, row, col, cells, cell)
            assert torch.equal(tile, lat[:, ya:yb, xa:xb]) and (oy, ox) == (y0 - ya, x0 - xa)
            assert tile.dtype == lat.dtype


def test_decode_tile_has_a_halo_only_towards_frames():
    cell = 2 * HALO
    cells = np.array([[0, 1, 0], [1, 1, 0], [0, 0, 0]], bool)
    lat = torch.randn(3, 3 * cell, 3 * cell, generator=torch.Generator().manual_seed(3))
    tile, oy, ox = decode_tile(lat, 1, 1, cells, cell)
    # A frame above and to the left, none below and to the right
    assert tuple(tile.shape) == (3, HALO + cell, HALO + cell) and (oy, ox) == (HALO, HALO)
    assert torch.equal(tile[:, :HALO, HALO:], lat[:, cell - HALO:cell, cell:2 * cell])
    assert torch.equal(tile[:, HALO:, :HALO], lat[:, cell:2 * cell, cell - HALO:cell])
    # The frame alone at the canvas' corner: the bare cell
    alone, oy, ox = decode_tile(lat, 0, 0, np.array([[1, 0], [0, 1]], bool), cell)
    assert torch.equal(alone, lat[:, :cell, :cell]) and (oy, ox) == (0, 0)


def test_decode_tile_reflected_corner_runs_on_from_both_strips():
    # Two halo strips with an empty cell between them: the corner of the rectangle is made of the
    # strips themselves. A flat picture stays flat, and on a smooth one the fill meets each strip
    # with no more than the picture's own step from cell to cell (measured half of it; one strip
    # mirrored alone meets the other strip with ten times it)
    cell = 4 * HALO
    cells = np.array([[0, 1], [1, 1]], bool)
    flat = torch.full((2, 2 * cell, 2 * cell), 0.25)
    flat[:, :cell, :cell] = float("nan")
    tile, _, _ = decode_tile(flat, 1, 1, cells, cell)
    assert torch.equal(tile, torch.full_like(tile, 0.25))

    yy, xx = torch.meshgrid(torch.arange(2 * cell, dtype=torch.float64), torch.arange(2 * cell, dtype=torch.float64),
                            indexing="ij")
    smooth = torch.stack([torch.sin(yy / 9) + torch.cos(xx / 7), yy * 0.01 - xx * 0.02])
    own_step = max(float((smooth[:, 1:] - smooth[:, :-1]).abs().max()),
                   float((smooth[:, :, 1:] - smooth[:, :, :-1]).abs().max()))
    smooth[:, :cell, :cell] = float("nan")
    tile, oy, ox = decode_tile(smooth, 1, 1, cells, cell)
    corner = tile[:, :HALO, :HALO]
    assert torch.isfinite(tile).all() and (oy, ox) == (HALO, HALO)
    assert float((corner[:, :, -1] - tile[:, :HALO, HALO]).abs().max()) <= own_step  # against the strip above
    assert float((corner[:, -1, :] - tile[:, HALO, :HALO]).abs().max()) <= own_step  # against the strip beside
    mirrored = tile[:, HALO:2 * HALO, :HALO].flip(1)  # the strip beside the frame alone, mirrored upwards
    assert float((mirrored[:, :, -1] - tile[:, :HALO, HALO]).abs().max()) > 5 * own_step
    # Every value of the fill lies between the values it was mixed from
    src = torch.cat([tile[:, :HALO, HALO:2 * HALO].flatten(1), tile[:, HALO:2 * HALO, :HALO].flatten(1)], dim=1)
    assert (corner.flatten(1).min(1).values >= src.min(1).values - 1e-12).all()
    assert (corner.flatten(1).max(1).values <= src.max(1).values + 1e-12).all()


def test_decode_tile_refuses_an_empty_cell_and_a_halo_wider_than_a_frame():
    cells = np.array([[1, 0]], bool)
    lat = torch.zeros(1, 8, 16)
    with pytest.raises(ValueError, match="holds no frame"):
        decode_tile(lat, 0, 1, cells, 8, 2)
    with pytest.raises(ValueError, match="wider than a frame"):
        decode_tile(lat, 0, 0, cells, 8, 9)


def test_decode_tile_stays_on_the_latents_device():
    # On the GPU job the latents are on CUDA; here the Mac's own GPU stands in for it
    if not torch.backends.mps.is_available():
        pytest.skip("no second device on this machine")
    cell = 2 * HALO
    cells = np.array([[0, 1], [1, 1]], bool)
    lat = torch.randn(3, 2 * cell, 2 * cell, generator=torch.Generator().manual_seed(4))
    want, oy, ox = decode_tile(lat, 1, 1, cells, cell)
    tile, ty, tx = decode_tile(lat.to("mps"), 1, 1, cells, cell)
    assert tile.device.type == "mps" and tile.dtype == torch.float32 and (ty, tx) == (oy, ox)
    assert torch.allclose(tile.cpu(), want, atol=1e-6)


SMOKE_FRAMES = [{"col": c, "row": r} for c, r in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2))]


def test_inside_smoke_is_what_check_env_will_answer():
    assert inside_smoke() == {
        "canvas_cells": [384, 384], "frames": 6,
        "windows_touching": [13, 22], "touching_on_empty_cells": 22,
        "windows_inside": [12, 19], "inside_on_empty_cells": 0,
        "oracle_exact": True, "touching_reads_empty_cells": True,
        "tiles_h_w_oy_ox": {"f10": [144, 128, 0, 0], "f01": [128, 144, 0, 0], "f11": [160, 160, 16, 16],
                            "f21": [144, 144, 0, 16], "f12": [144, 144, 16, 0], "f22": [144, 144, 16, 16]},
    }


def test_inside_smoke_fails_when_a_window_or_a_tile_reads_an_empty_cell(monkeypatch):
    # check_env must stop the launch if the deployed code ever lost the layout or the tile
    import pixelmedia.joint_canvas as canvas

    def todays_tile(latents, row, col, cells, cell, halo=HALO):
        y0, x0 = row * cell, col * cell
        ya, xa = max(0, y0 - halo), max(0, x0 - halo)
        return latents[:, ya:y0 + cell + halo, xa:x0 + cell + halo], y0 - ya, x0 - xa

    with monkeypatch.context() as patch:
        patch.setattr(canvas, "decode_tile", todays_tile)
        with pytest.raises(RuntimeError, match="the decode tile of f10 read an empty cell"):
            inside_smoke()
    with monkeypatch.context() as patch:
        patch.setattr(canvas, "inside_grids",
                      lambda regular, cells, cell, win: active_grids(regular, latent_active(cells, cell)))
        with pytest.raises(RuntimeError, match="reaches over cells without a frame"):
            inside_smoke()
    # A sampler that lost the layout (today's windows whatever it is asked): the frames turn NaN
    import pixelmedia.joint_sampler as sampler

    real = sampler.joint_denoise

    def lost(noise, sigmas, grids, predict, win, active=None, inside=False):
        return real(noise, sigmas, layout_grids(cell_map(SMOKE_FRAMES), WIN, "touching"), predict, win, active=active)

    with monkeypatch.context() as patch:
        patch.setattr(sampler, "joint_denoise", lost)
        with pytest.raises(RuntimeError, match="does not give the oracle's picture on the frames"):
            inside_smoke()
    # The smoke proves on today's layout that its toy model can see a leak; without one to see
    # (both layouts the same) it must say that it proved nothing
    real_grids = canvas.layout_grids
    with monkeypatch.context() as patch:
        patch.setattr(canvas, "layout_grids",
                      lambda cells, cell, windows="touching", win=WIN: real_grids(cells, cell, "inside", win))
        with pytest.raises(RuntimeError, match="cannot see a window that reads an empty cell"):
            inside_smoke()
    assert inside_smoke()["inside_on_empty_cells"] == 0


# --- gpu/modal_app.py, without Modal and without a GPU ---

def fake_modal():
    """A stand-in for the modal package that records what the app declares
    and can reach nothing. Returns (module, what was declared)."""
    declared = {"cls": {}, "function": {}}

    class Chain:  # modal.Image: every builder call gives the image back
        def __getattr__(self, name):
            return lambda *a, **k: self

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, **kw):
            def register(fn):
                declared["function"][fn.__name__] = kw
                return fn
            return register

        def cls(self, **kw):
            def register(c):
                declared["cls"][c.__name__] = kw
                return c
            return register

    class Volume:
        def reload(self):
            pass

        def commit(self):
            pass

    mod = types.ModuleType("modal")
    mod.App = App
    mod.Volume = types.SimpleNamespace(from_name=lambda *a, **k: Volume())
    mod.Image = types.SimpleNamespace(debian_slim=lambda **k: Chain())
    mod.enter = lambda: (lambda fn: fn)
    mod.method = lambda: (lambda fn: fn)
    return mod, declared


def load_gpu_app(monkeypatch, path=None):
    """gpu/modal_app.py (or another copy of it) as a module, on fake_modal."""
    modal, declared = fake_modal()
    monkeypatch.setitem(sys.modules, "modal", modal)
    path = path or REPO_ROOT / "gpu" / "modal_app.py"
    spec = importlib.util.spec_from_file_location("gpu_modal_app_under_test", path)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    assert app.modal is modal
    return app, declared


def test_area_sampler_never_runs_on_two_gpu_containers(monkeypatch):
    _, declared = load_gpu_app(monkeypatch)
    assert declared["cls"]["AreaSampler"]["max_containers"] == 1
    assert declared["cls"]["AreaSampler"]["gpu"] == "H100"
    # The parameter exists under this name in the modal package the project installs (read from
    # its source: the package itself is not imported)
    installed = importlib.machinery.PathFinder.find_spec("modal")
    if installed is not None:
        source = open(os.path.join(installed.submodule_search_locations[0], "app.py")).read()
        assert "max_containers: int | None = None" in source.split("    def cls(")[1].split("    def ")[0]


def test_joint_volume_default_is_todays_layout_and_inside_refuses_at_once(monkeypatch):
    app, _ = load_gpu_app(monkeypatch)
    params = inspect.signature(app.AreaSampler.joint_volume).parameters
    assert params["windows"].default == "touching"
    # save_context came with the "context" layout, after windows, and is on unless the launch says otherwise
    assert list(params)[-2:] == ["windows", "save_context"], \
        "a new parameter goes last: the launch script passes the first ones by place"
    assert params["save_context"].default is True
    frames = [{"name": "frame_00_00", "col": 0, "row": 0}]

    class Untouched:  # nothing of the job may be used before the refusal
        def __getattribute__(self, name):
            raise AssertionError(f"self.{name} was used before the layout was checked")

    for kwargs in ({"known_frames": ["frame_00_00"]}, {"landmarks": {"windows": []}}):
        with pytest.raises(ValueError, match="not built for known frames or landmarks"):
            app.AreaSampler.joint_volume(Untouched(), "area", "run", frames, 1024, "p", 8, 1.0, 0, windows="inside",
                                         **kwargs)
        with pytest.raises(ValueError, match='windows="context" is not built for known frames or landmarks'):
            app.AreaSampler.joint_volume(Untouched(), "area", "run", frames, 1024, "p", 8, 1.0, 0, windows="context",
                                         **kwargs)
    with pytest.raises(ValueError, match="must be one of touching, inside"):
        app.AreaSampler.joint_volume(Untouched(), "area", "run", frames, 1024, "p", 8, 1.0, 0, windows="outside")


def test_check_env_runs_the_inside_smoke(monkeypatch):
    app, _ = load_gpu_app(monkeypatch)
    assert 'out["inside_windows"] = _inside_windows_smoke()' in inspect.getsource(app.check_env)
    assert app._inside_windows_smoke() == inside_smoke()
    assert app._known_band_smoke()["known_exact"] is True  # the smoke beside it still runs


def test_check_env_runs_the_context_smoke(monkeypatch):
    # The launch refuses --windows context on an app whose check_env answer has no context_windows
    app, _ = load_gpu_app(monkeypatch)
    assert 'out["context_windows"] = _context_windows_smoke()' in inspect.getsource(app.check_env)
    assert app._context_windows_smoke() == context_smoke()


def test_context_smoke_is_what_check_env_will_answer():
    # Four frames in an S with a frame in row 0 and in column 0: the canvas shifts by one cell each way
    assert context_smoke() == {
        "canvas_cells": [512, 640], "shift_cells": [1, 1], "frames": 4, "context_cells": 14,
        "windows_context": [38, 41], "windows_touching_frames": [16, 17], "context_on_empty_cells": 0,
        "frames_on_regular_windows": True, "fill_is_a_mirror": True, "frame_noise_kept": True,
        "oracle_exact": True, "ring_under_touching_windows_off_the_oracle": True, "tile_h_w": [160, 160],
    }


def test_context_smoke_fails_when_a_part_of_the_layout_is_lost(monkeypatch):
    # check_env must stop the launch if the deployed code ever lost one of the layout's parts
    import pixelmedia.joint_canvas as canvas
    import pixelmedia.joint_sampler as sampler

    real = {name: getattr(canvas, name) for name in ("regular_grids", "context_cells", "context_noise", "decode_tile",
                                                     "active_grids", "context_grids")}
    real_denoise = sampler.joint_denoise

    def no_diagonals(cells):  # the ring without the cells that touch a frame by a corner only
        kind, shift = real["context_cells"](cells)
        for r, c in zip(*np.nonzero(kind == CONTEXT)):
            if not any(0 <= r + dr < kind.shape[0] and 0 <= c + dc < kind.shape[1] and kind[r + dr, c + dc] == FRAME
                       for dr, dc in NEIGHBOURS[:4]):
                kind[r, c] = EMPTY
        return kind, shift

    def unshifted_tile(latents, row, col, cells, cell, halo=HALO):
        return real["decode_tile"](latents, row - 1, col - 1, cells, cell, halo)

    def ring_left_to_touching_windows(noise, sigmas, grids, predict, win, active=None, inside=False):
        kind, (top, left) = real["context_cells"](cell_map(TOY))
        frames = latent_active(kind == FRAME, WIN)
        literal = real["active_grids"](real["regular_grids"](*frames.shape, top * WIN, left * WIN), frames)
        return real_denoise(noise, sigmas, literal, predict, win, active=torch.from_numpy(frames))

    def the_layouts_own_windows(regular, mask):
        kind, shift = real["context_cells"](cell_map(TOY))
        return real["context_grids"](kind, WIN, shift)

    faults = [
        ("fill_context", lambda canvas_, kind, n: canvas_, "left a context pixel black"),
        ("regular_grids", lambda h, w, oy=0, ox=0, win=WIN: real["regular_grids"](h, w, 0, 0, win),
         "touches a frame and is not a regular window with full ramps"),
        ("context_cells", no_diagonals, "touches a frame and is not a regular window with full ramps"),
        ("context_noise", lambda draw, channels, old_hw, new_hw, offset: draw((channels, *new_hw)),
         "do not start from the noise of the canvas without context cells"),
        ("inside_grids", lambda regular, cells, cell, win: regular, "reaches over cells without a frame"),
        ("decode_tile", unshifted_tile, "is not the frame with a drawn halo on all four sides"),
        # nothing left for the smoke to see: the windows it lays over the ring as "touching" are the layout's own
        ("active_grids", the_layouts_own_windows, "cannot see a ring that is stepped by one grid only"),
    ]
    for name, fault, message in faults:
        with monkeypatch.context() as patch:
            patch.setattr(canvas, name, fault)
            with pytest.raises(RuntimeError, match=message):
                context_smoke()
    with monkeypatch.context() as patch:
        patch.setattr(sampler, "joint_denoise", ring_left_to_touching_windows)
        with pytest.raises(RuntimeError, match="does not give the oracle's picture on frames and context cells"):
            context_smoke()
    assert context_smoke()["oracle_exact"] is True


class FakePipe:
    """Stands in for QwenImageEditPlusPipeline with the shapes joint_volume
    relies on. Its "model" is the perfect copyist: the velocity that turns
    the noisy tokens into the render tokens beside them. The "VAE" averages
    8 x 8 px into one latent cell and paints one cell as 8 x 8 px."""

    def __init__(self, channels=4):
        C = self.C = channels
        self.forwards = []
        self.decoded = []
        self.encodes = 0
        pipe = self

        def transformer(hidden_states, timestep, guidance, encoder_hidden_states_mask, encoder_hidden_states,
                        img_shapes, return_dict):
            n = hidden_states.shape[1] // 2
            x, render = hidden_states[:, :n].float(), hidden_states[:, n:].float()
            pipe.forwards.append(float(timestep[0]))
            return (torch.cat([(x - render) / timestep.float(), torch.zeros_like(render)], dim=1),)

        transformer.config = types.SimpleNamespace(in_channels=4 * C)
        self.transformer = transformer
        self.scheduler = types.SimpleNamespace(config={}, sigmas=None)
        self.scheduler.set_timesteps = lambda sigmas, mu, device: setattr(
            self.scheduler, "sigmas", torch.tensor([*sigmas, 0.0]))

        def decode(lat, return_dict):
            assert lat.dtype == torch.bfloat16 and lat.dim() == 5
            pipe.decoded.append(tuple(lat.shape[-2:]))
            rgb = lat[:, :3, 0].float()
            return (torch.nn.functional.interpolate(rgb, scale_factor=8, mode="nearest").unsqueeze(2),)

        self.vae = types.SimpleNamespace(dtype=torch.bfloat16, decode=decode, disable_tiling=lambda: None,
                                         config=types.SimpleNamespace(latents_mean=[0.0] * C, latents_std=[1.0] * C))

        def preprocess(img, height, width):
            return torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)

        def postprocess(img, output_type):
            arr = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().permute(1, 2, 0).numpy().astype(np.uint8)
            return [Image.fromarray(arr)]

        self.image_processor = types.SimpleNamespace(resize=lambda img, height, width: img.resize((width, height)),
                                                     preprocess=preprocess, postprocess=postprocess)

    def encode_prompt(self, prompt, image, device):
        self.encodes += 1
        return torch.zeros(1, 2, 8), torch.ones(1, 2, dtype=torch.bool)

    def _encode_vae_image(self, image, generator):
        assert image.dtype == torch.bfloat16 and image.dim() == 5
        lat = torch.nn.functional.avg_pool2d(image[:, :, 0].float(), 8)
        return torch.cat([lat, lat[:, :1].repeat(1, self.C - 3, 1, 1)], dim=1).unsqueeze(2)

    @staticmethod
    def _pack_latents(latents, batch, channels, height, width):
        x = latents.reshape(batch, channels, height // 2, 2, width // 2, 2).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(batch, (height // 2) * (width // 2), channels * 4)

    @staticmethod
    def _unpack_latents(tokens, height, width, scale):
        batch, _, c4 = tokens.shape
        h, w = height // scale, width // scale
        x = tokens.reshape(batch, h // 2, w // 2, c4 // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(batch, c4 // 4, 1, h, w)


class CpuTorch:
    """torch as the job's self.torch, with "cuda" meaning this machine's CPU."""

    cuda = types.SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None,
                                 max_memory_allocated=lambda: 0)

    def __init__(self, remap):
        self.remap = remap

    def __getattr__(self, name):
        return getattr(torch, name)

    def Generator(self, device=None):
        return torch.Generator()

    def randn(self, *args, device=None, **kwargs):
        return torch.randn(*args, **kwargs)

    def full(self, *args, device=None, **kwargs):
        return torch.full(*args, **kwargs)

    def zeros(self, *args, device=None, **kwargs):
        return torch.zeros(*args, **kwargs)

    def save(self, obj, path):
        torch.save(obj, self.remap(path))


def toy_render(col, row, size=1024):
    """A render frame no other frame could be mistaken for, flat in 8 px
    blocks so that the fake VAE gives it back as it is."""
    yy, xx = np.mgrid[0:size // 8, 0:size // 8]
    small = np.stack([40 + 60 * col + xx // 4, 30 + 70 * row + yy // 4, 20 + (xx + 2 * yy) // 2], axis=-1)
    return np.repeat(np.repeat(small.astype(np.uint8), 8, axis=0), 8, axis=1)


def dry_run(monkeypatch, tmp_path, frames, windows=None, app_path=None, steps=2, seed=0, pipe=None, commit=None,
            **kwargs):
    """AreaSampler.joint_volume on the CPU: FakePipe for the pipeline, a tmp
    folder for the /runs Volume. Returns (result, {frame: array}, pipe).

    pipe.commits says what the job committed and when: per commit of the
    Volume, (cells decoded before it, the run's files it took). The collect
    reads from the Volume, so a file is there for it only once a commit has
    taken it. `commit(k)`, a test's own, runs first in the k-th commit the
    job asks for and may raise: the Volume has then taken nothing."""
    app, _ = load_gpu_app(monkeypatch, app_path)
    root = tmp_path / "volume"
    out = root / "areas" / "toy" / "joint" / "run"

    def remap(path):
        path = str(path)
        return str(root / path[len("/runs/"):]) if path.startswith("/runs/") else path

    renders = root / "areas" / "toy" / "renders"
    renders.mkdir(parents=True, exist_ok=True)
    for f in frames:
        Image.fromarray(toy_render(f["col"], f["row"])).save(renders / f"{f['name']}.png")

    fake = types.ModuleType("diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus")
    fake.CONDITION_IMAGE_SIZE, fake.VAE_IMAGE_SIZE = 64 * 64, 1024 * 1024
    fake.calculate_dimensions = lambda area, ratio: (64, 64)
    fake.calculate_shift = lambda *a: 0.0
    for name in ("diffusers", "diffusers.pipelines", "diffusers.pipelines.qwenimage"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, fake.__name__, fake)

    real_to, real_open, real_save, real_makedirs = torch.Tensor.to, Image.open, Image.Image.save, os.makedirs

    def to(self, *args, **kw):
        args = tuple("cpu" if isinstance(a, str) and a == "cuda" else a for a in args)
        return real_to(self, *args, **kw)

    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(Image, "open", lambda path, *a, **k: real_open(remap(path), *a, **k))
    monkeypatch.setattr(Image.Image, "save", lambda self, path, *a, **k: real_save(self, remap(path), *a, **k))
    monkeypatch.setattr(os, "makedirs", lambda path, *a, **k: real_makedirs(remap(path), *a, **k))

    # What the job asks of the sampler (it imports joint_denoise when it runs)
    import pixelmedia.joint_sampler as sampler

    real_denoise = sampler.joint_denoise
    pipe = pipe or FakePipe()

    def denoise(*args, **kw):
        pipe.sampler_inside = kw.get("inside", False)
        pipe.sampler_noise, pipe.sampler_active = args[0].clone(), kw.get("active")
        pipe.sampler_grids = [list(grid) for grid in args[2]]  # the windows themselves, not only how many
        return real_denoise(*args, **kw)

    monkeypatch.setattr(sampler, "joint_denoise", denoise)
    pipe.commits, asked = [], []

    def commit_volume():
        asked.append(len(asked) + 1)
        if commit:
            commit(asked[-1])
        pipe.commits.append((len(pipe.decoded), sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                                                       if p.is_file())))

    app.runs.commit = commit_volume
    job = types.SimpleNamespace(torch=CpuTorch(remap), pipe=pipe, _configure=lambda lightning, style: None)
    extra = {} if windows is None else {"windows": windows}
    result = app.AreaSampler.joint_volume(job, "toy", "run", frames, 1024, "a prompt", steps, 1.0, seed,
                                          **extra, **kwargs)
    drawn = {f["name"]: np.asarray(real_open(out / "frames" / f"{f['name']}.png").convert("RGB")) for f in frames}
    assert (out / "latent.pt").exists()
    # Whatever the run: the collect fetches every frame and picture the job lists, so a commit took each
    listed = [f"frames/{n}.png" for n in result["decoded_frames"]]
    listed += [f"context/{n}.png" for n in result.get("context_frames", [])]
    assert set(listed) <= set(pipe.commits[-1][1]), "the job lists a file that no commit of the Volume took"
    return result, drawn, pipe


# An S of four frames on 2 x 3 cells: two inner corners, sides with and without a neighbour
TOY = [{"name": f"frame_{c:02d}_{r:02d}", "col": c, "row": r} for c, r in ((0, 0), (1, 0), (1, 1), (2, 1))]


@pytest.mark.parametrize("windows", [None, "touching", "inside"])
def test_joint_volume_runs_end_to_end_on_the_cpu(monkeypatch, tmp_path, windows):
    result, drawn, pipe = dry_run(monkeypatch, tmp_path, TOY, windows)
    layout = windows or "touching"
    counts = layout_counts(cell_map(TOY), 128, 2)[layout]
    assert result["window_layout"] == layout
    # the job names its model, so that the collect's result.json does and a map cut from it can
    assert result["model"] == "Qwen/Qwen-Image-Edit-2511"
    assert result["windows_per_grid"] == counts["windows_per_grid"] and result["windows"] == counts["windows"]
    assert result["forwards"] == counts["forwards"] == len(pipe.forwards) and pipe.encodes == counts["windows"]
    assert pipe.sampler_inside is (layout == "inside"), "the sampler must be told which weights and check to use"
    # ... and is handed the layout's own windows, window for window in the order they run
    assert pipe.sampler_grids == layout_grids(cell_map(TOY), 128, layout)
    assert result["decoded_frames"] == [f["name"] for f in TOY] and result["canvas_px"] == [3072, 2048]
    # Two commits, as in every drawing so far: the latent canvas before anything is decoded, then the frames
    frame_files = [f"frames/{f['name']}.png" for f in TOY]
    assert pipe.commits == [(0, ["latent.pt"]), (len(TOY), sorted([*frame_files, "latent.pt"]))]
    # Every frame comes back as its own render: the tile is cut where the frame lies in it
    for f in TOY:
        want = toy_render(f["col"], f["row"]).astype(int)
        assert np.abs(drawn[f["name"]].astype(int) - want).max() <= 3, f["name"]
    # The tiles: frame_01_00 has a frame to its left and one below and an empty cell to its right
    if layout == "inside":
        assert pipe.decoded == [(128, 144), (144, 144), (144, 144), (128, 144)]
    else:
        assert pipe.decoded == [(144, 144), (144, 160), (144, 160), (144, 144)]


def test_joint_volume_inside_stops_before_the_first_encode_on_a_faulty_layout(monkeypatch, tmp_path):
    # The layout is checked where the crops are cut. Were it ever wrong (here: inside_grids swapped
    # for today's layout), the job must stop at once, not after encoding every window
    import pixelmedia.windows as windows

    monkeypatch.setattr(windows, "inside_grids",
                        lambda grids, cells, cell: windows.active_grids(grids, latent_active(cells, cell)))
    pipe = FakePipe()
    with pytest.raises(RuntimeError, match="reaches over cells without a frame"):
        dry_run(monkeypatch, tmp_path, TOY, "inside", pipe=pipe)
    assert pipe.encodes == 0 and pipe.forwards == []


def test_joint_volume_inside_leaves_the_empty_cells_alone(monkeypatch, tmp_path):
    # The copyist's last step lands on the render whatever was beside it, so both layouts draw the
    # frames alike here; what differs is what the job touched on the way: with "inside" no window
    # ever held an empty cell, so those cells still hold the noise the seed gave them
    inside, _, _ = dry_run(monkeypatch, tmp_path / "a", TOY, "inside")
    touching, _, _ = dry_run(monkeypatch, tmp_path / "b", TOY, "touching")
    assert inside["windows_per_grid"] != touching["windows_per_grid"]
    lat_in = torch.load(tmp_path / "a" / "volume" / "areas" / "toy" / "joint" / "run" / "latent.pt")
    lat_to = torch.load(tmp_path / "b" / "volume" / "areas" / "toy" / "joint" / "run" / "latent.pt")
    empty = ~torch.from_numpy(latent_active(cell_map(TOY), 128))
    noise = torch.randn(lat_in.shape, generator=torch.Generator().manual_seed(0))
    assert torch.equal(lat_in[:, empty], noise[:, empty]), "inside: the empty cells keep the noise they began with"
    assert not torch.equal(lat_to[:, empty], noise[:, empty]), "touching: windows stepped the empty cells"


# --- The job with windows="context" ---

# Three frames in an L away from row 0 and column 0: the canvas keeps its origin, as Media's does
CORNER = [{"name": f"frame_{c:02d}_{r:02d}", "col": c, "row": r} for c, r in ((1, 1), (2, 1), (1, 2))]
# A full rectangle: no cell without a frame, and still a ring round it
BLOCK = [{"name": f"frame_{c:02d}_{r:02d}", "col": c, "row": r} for r in range(2) for c in range(2)]
# One axis alone: frames in row 0 and none in column 0, so that the canvas grows at the top and not at the
# left, on a canvas wider than high; and the same turned round. On the three lattices above the shift is the
# same both ways, and a line of the job that took its rows for its columns passed every test
ROW0 = [{"name": f"frame_{c:02d}_{r:02d}", "col": c, "row": r} for c, r in ((1, 0), (2, 0), (3, 0), (2, 1))]
COL0 = [{"name": f"frame_{c:02d}_{r:02d}", "col": c, "row": r} for c, r in ((0, 1), (0, 2), (0, 3), (1, 2))]


def run_folder(tmp_path):
    return tmp_path / "volume" / "areas" / "toy" / "joint" / "run"


def mirrored_renders(frames, size=1024):
    """What a context run is conditioned on, made here from the toy renders:
    (canvas, kind, (top, left))."""
    kind, (top, left) = context_cells(cell_map(frames))
    canvas = np.zeros((kind.shape[0] * size, kind.shape[1] * size, 3), np.uint8)
    for f in frames:
        r, c = f["row"] + top, f["col"] + left
        canvas[r * size:(r + 1) * size, c * size:(c + 1) * size] = toy_render(f["col"], f["row"], size)
    return fill_context(canvas, kind, size), kind, (top, left)


def in_blocks(picture):
    """A picture as the stand-in VAE gives it back: the mean of every 8 x 8 px.
    That is the picture itself but on the diagonal cut of an inner-corner cell."""
    h, w, _ = picture.shape
    mean = picture.reshape(h // 8, 8, w // 8, 8, 3).astype(float).mean(axis=(1, 3))
    return np.repeat(np.repeat(mean, 8, axis=0), 8, axis=1)


def watch_crops(pipe):
    """Count the window crops the job cuts, and those with a black pixel: the
    toy renders hold none, so black is a cell nothing was put in."""
    seen = {"crops": 0, "black": 0}
    resize = pipe.image_processor.resize

    def watched(img, height, width):
        seen["crops"] += 1
        seen["black"] += int((np.asarray(img).sum(axis=2) == 0).any())
        return resize(img, height, width)

    pipe.image_processor.resize = watched
    return seen


@pytest.mark.parametrize("frames,shift,canvas_px", [(TOY, [1, 1], [5120, 4096]), (CORNER, [0, 0], [4096, 4096]),
                                                    (BLOCK, [1, 1], [4096, 4096]), (ROW0, [1, 0], [5120, 4096]),
                                                    (COL0, [0, 1], [4096, 5120])])
def test_joint_volume_context_runs_end_to_end_on_the_cpu(monkeypatch, tmp_path, frames, shift, canvas_px):
    pipe = FakePipe()
    crops = watch_crops(pipe)
    result, drawn, _ = dry_run(monkeypatch, tmp_path, frames, "context", pipe=pipe)
    counts = layout_counts(cell_map(frames), 128, 2)["context"]
    want, kind, (top, left) = mirrored_renders(frames)
    ring = context_frames(kind, (top, left))
    assert result["window_layout"] == "context" and result["model"] == "Qwen/Qwen-Image-Edit-2511"
    assert result["windows_per_grid"] == counts["windows_per_grid"] and result["windows"] == counts["windows"]
    assert result["forwards"] == counts["forwards"] == len(pipe.forwards) and pipe.encodes == counts["windows"]
    assert result["windows_touching_frames_per_grid"] == counts["windows_touching_frames_per_grid"]
    assert (result["canvas_px"], result["canvas_shift_cells"]) == (canvas_px, shift) == (canvas_px, [top, left])
    assert result["context_cells"] == len(ring) == counts["context_cells"] and result["context_fill"] == "mirror"
    assert pipe.sampler_inside is True, "the sampler must check the windows and end their ramps at empty cells"
    # The windows the sampler is handed are the layout's own on its larger canvas, in the order they run.
    # Their counts alone do not tell: grids laid at another offset can hold as many windows
    assert pipe.sampler_grids == layout_grids(cell_map(frames), 128, "context")
    # Frames and ring are the cells the sampler draws; an empty cell is neither read nor written
    assert np.array_equal(pipe.sampler_active.numpy(), latent_active(kind != EMPTY, 128))
    # The ring was filled before the first crop was cut: no window is conditioned on a black pixel
    assert crops == {"crops": counts["windows"], "black": 0}

    # Only the frames come back, each as its own render, each decoded with a drawn halo on all four sides
    assert result["decoded_frames"] == [f["name"] for f in frames]
    for f in frames:
        assert np.abs(drawn[f["name"]].astype(int) - toy_render(f["col"], f["row"]).astype(int)).max() <= 3, f["name"]
    assert pipe.decoded[:len(frames)] == [(160, 160)] * len(frames)

    # The frames start from the noise the canvas without a ring is given, the rest from the next draw
    C, cell = 4, 128
    lh0, lw0 = (max(f["row"] for f in frames) + 1) * cell, (max(f["col"] for f in frames) + 1) * cell
    gen = torch.Generator().manual_seed(0)
    first = torch.randn((C, lh0, lw0), generator=gen)
    second = torch.randn((C, kind.shape[0] * cell, kind.shape[1] * cell), generator=gen)
    block = (slice(None), slice(top * cell, top * cell + lh0), slice(left * cell, left * cell + lw0))
    assert torch.equal(pipe.sampler_noise[block], first)
    second[block] = first
    assert torch.equal(pipe.sampler_noise, second)
    # ... and the empty cells still hold it when the run is over, in the latent canvas of the larger size
    out = run_folder(tmp_path)
    lat = torch.load(out / "latent.pt")
    empty = ~torch.from_numpy(latent_active(kind != EMPTY, cell))
    assert tuple(lat.shape) == tuple(second.shape) and int(empty.sum()) == int((kind == EMPTY).sum()) * cell * cell
    assert torch.equal(lat[:, empty], second[:, empty]) and not torch.equal(lat[:, ~empty], second[:, ~empty])

    # The ring's pictures: in a folder of their own, what the copyist made of the mirrored renders
    assert result["context_frames"] == [f["name"] for f in ring] and "context_error" not in result
    assert sorted(p.name for p in (out / "context").iterdir()) == sorted(f"{f['name']}.png" for f in ring)
    assert sorted(p.name for p in (out / "frames").iterdir()) == sorted(f"{f['name']}.png" for f in frames)
    assert len(pipe.decoded) == len(frames) + len(ring)
    for f in ring:
        r, c = f["row"] + top, f["col"] + left
        got = np.asarray(Image.open(out / "context" / f"{f['name']}.png").convert("RGB")).astype(float)
        mirror = in_blocks(want[r * 1024:(r + 1) * 1024, c * 1024:(c + 1) * 1024])
        assert got.shape == mirror.shape and np.abs(got - mirror).max() <= 3, f["name"]

    # Three commits, each before the next thing that can fail: the latent canvas before any decode, the
    # frames before the first picture of the ring is decoded, the ring's pictures before the job answers
    frame_files = [f"frames/{f['name']}.png" for f in frames]
    ring_files = [f"context/{f['name']}.png" for f in ring]
    assert pipe.commits == [(0, ["latent.pt"]), (len(frames), sorted([*frame_files, "latent.pt"])),
                            (len(frames) + len(ring), sorted([*ring_files, *frame_files, "latent.pt"]))]


EARLIER_RESULT_KEYS = ["area", "canvas_px", "decoded_frames", "denoise_seconds", "encode_seconds", "forwards",
                       "frames", "known_frames", "known_ramp_cells", "main_forwards", "model", "name", "peak_gb",
                       "repair", "sigmas", "total_seconds", "window_layout", "windows", "windows_per_grid"]


@pytest.mark.parametrize("windows,more", [
    (None, []), ("touching", []), ("inside", []),
    ("context", ["canvas_shift_cells", "context_cells", "context_fill", "context_frames",
                 "windows_touching_frames_per_grid"]),
])
def test_joint_volume_answers_the_keys_of_its_layout(monkeypatch, tmp_path, windows, more):
    # What the job answers goes into result.json as it is. The two layouts that were drawn answer the
    # keys they answered then, none more; the context layout adds its own
    result, _, _ = dry_run(monkeypatch, tmp_path, TOY, windows)
    assert sorted(result) == sorted(EARLIER_RESULT_KEYS + more)
    assert result["canvas_px"] == ([5120, 4096] if windows == "context" else [3072, 2048])
    json.dumps(result)  # the answer crosses the wire and is written down: plain numbers, lists and strings


def test_joint_volume_context_without_the_pictures_of_the_ring(monkeypatch, tmp_path):
    result, drawn, pipe = dry_run(monkeypatch, tmp_path, TOY, "context", save_context=False)
    assert result["context_frames"] == [] and result["context_cells"] == 14 and "context_error" not in result
    assert pipe.decoded == [(160, 160)] * len(TOY) and not (run_folder(tmp_path) / "context").exists()
    assert [decoded for decoded, _ in pipe.commits] == [0, len(TOY)], "no pictures of the ring: no third commit"
    assert result["forwards"] == layout_counts(cell_map(TOY), 128, 2)["context"]["forwards"]
    for f in TOY:
        assert np.abs(drawn[f["name"]].astype(int) - toy_render(f["col"], f["row"]).astype(int)).max() <= 3


def test_joint_volume_context_keeps_the_drawing_when_a_picture_of_the_ring_fails(monkeypatch, tmp_path):
    # The pictures of the ring are made after the frames are saved. A fault there must not turn a
    # drawing that is paid for into a failed call: the job answers, and says what went wrong
    pipe = FakePipe()
    decode = pipe.vae.decode

    def failing(lat, return_dict):
        if len(pipe.decoded) >= len(TOY) + 2:
            raise RuntimeError("no memory left, say")
        return decode(lat, return_dict)

    pipe.vae.decode = failing
    result, drawn, _ = dry_run(monkeypatch, tmp_path, TOY, "context", pipe=pipe)
    assert result["decoded_frames"] == [f["name"] for f in TOY] and result["window_layout"] == "context"
    assert result["context_error"] == "RuntimeError: no memory left, say"
    assert result["context_frames"] == ["context_-1_-1", "context_00_-1"]
    assert sorted(p.name for p in (run_folder(tmp_path) / "context").iterdir()) == ["context_-1_-1.png",
                                                                                   "context_00_-1.png"]
    for f in TOY:
        assert np.abs(drawn[f["name"]].astype(int) - toy_render(f["col"], f["row"]).astype(int)).max() <= 3
    # The two pictures made before the fault are committed all the same, a third commit after the frames'
    # own: the job lists them, and the collect reads what is listed
    assert [decoded for decoded, _ in pipe.commits] == [0, len(TOY), len(TOY) + 2]
    assert [n for n in pipe.commits[-1][1] if n.startswith("context/")] == ["context/context_-1_-1.png",
                                                                           "context/context_00_-1.png"]


def test_joint_volume_context_keeps_the_drawing_when_the_commit_of_the_ring_fails(monkeypatch, tmp_path):
    # The commit after the ring's pictures is a call to the Volume, and can fail as the decode before it
    # can. It stood outside the guard: a fault in it failed a job whose frames were saved and committed,
    # and the collect had no answer to fetch them by. Now the job answers. It lists none of the ring's
    # pictures: the collect reads every listed one from the Volume, and no commit has taken these
    asked = []

    def commit(k):
        asked.append(k)
        if k == 3:
            raise ConnectionError("the Volume is away, say")

    result, drawn, pipe = dry_run(monkeypatch, tmp_path, TOY, "context", commit=commit)
    assert asked == [1, 2, 3], "the latent canvas, the frames, the ring's pictures: the third failed"
    assert result["context_error"] == "ConnectionError: the Volume is away, say" and result["context_frames"] == []
    assert result["decoded_frames"] == [f["name"] for f in TOY] and result["window_layout"] == "context"
    assert result["context_cells"] == 14 and len(pipe.decoded) == len(TOY) + 14, "every picture had been made"
    assert result["forwards"] == layout_counts(cell_map(TOY), 128, 2)["context"]["forwards"]
    # What the Volume holds is what the second commit took: the latent canvas and every frame
    assert pipe.commits[-1] == (len(TOY), sorted([*(f"frames/{f['name']}.png" for f in TOY), "latent.pt"]))
    for f in TOY:
        assert np.abs(drawn[f["name"]].astype(int) - toy_render(f["col"], f["row"]).astype(int)).max() <= 3
    json.dumps(result)

    # The two commits before it are the drawing itself and are not under that guard: without the frames
    # in the Volume there is nothing to answer for, and the job fails as it always has
    def frames_commit(k):
        if k == 2:
            raise ConnectionError("the Volume is away, say")

    with pytest.raises(ConnectionError, match="the Volume is away, say"):
        dry_run(monkeypatch, tmp_path / "frames", TOY, "context", commit=frames_commit)


def test_joint_volume_context_stops_before_the_first_encode_on_a_faulty_layout(monkeypatch, tmp_path):
    # As for "inside": were the grids ever to hold a window over an empty cell (here: the regular grids
    # of the whole canvas), the job stops where the crops would be cut, not after encoding every window
    import pixelmedia.joint_canvas as canvas

    monkeypatch.setattr(canvas, "context_grids", lambda kind, cell, shift=(0, 0), win=WIN: canvas.regular_grids(
        kind.shape[0] * cell, kind.shape[1] * cell, shift[0] * cell, shift[1] * cell, win))
    pipe = FakePipe()
    with pytest.raises(RuntimeError, match="reaches over cells without a frame"):
        dry_run(monkeypatch, tmp_path, TOY, "context", pipe=pipe)
    assert pipe.encodes == 0 and pipe.forwards == []


def test_joint_volume_context_draws_the_ring_at_every_step(monkeypatch, tmp_path):
    # What the layout is for. Every cell a window reads is stepped by both grids, so after each step
    # the whole of every window is at the noise level the model is told. Were the ring left to regular
    # windows that merely touch the frames, the windows of the second step would read ring cells the
    # first step never moved: the model's input there is seen below, through its own eyes
    seen = {}

    class Watching(FakePipe):
        def __init__(self):
            super().__init__()
            model = self.transformer

            def transformer(hidden_states, timestep, **kw):
                n = hidden_states.shape[1] // 2
                x, render = hidden_states[:, :n].float(), hidden_states[:, n:].float()
                sigma = float(timestep[0])
                noise_share = ((x - (1 - sigma) * render) / sigma).std() if sigma < 1 else torch.tensor(1.0)
                seen.setdefault(round(sigma, 3), []).append(float(noise_share))
                return model(hidden_states, timestep, **kw)

            transformer.config = model.config
            self.transformer = transformer

    dry_run(monkeypatch, tmp_path / "context", TOY, "context", pipe=Watching())
    # At the second step (sigma 0.5) every window holds x = 0.5 render + 0.5 noise: what is left after the
    # render's share is taken out is unit noise in every window
    assert set(seen) == {1.0, 0.5} and all(abs(v - 1.0) < 0.05 for v in seen[0.5]), (min(seen[0.5]), max(seen[0.5]))
    # The measure sees a cell that missed a step: the touching windows hang over empty cells that the
    # first grid did not cover, and hold twice the noise they should there
    seen.clear()
    dry_run(monkeypatch, tmp_path / "touching", TOY, "touching", pipe=Watching())
    assert max(seen[0.5]) > 1.2


# --- scripts/15_joint_sample.py, without Modal ---

def load_launch_script():
    spec = importlib.util.spec_from_file_location("joint_sample_15", REPO_ROOT / "scripts" / "15_joint_sample.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unreachable_modal():
    """A modal that fails the test if anything of it is used."""
    def reached(name):
        raise AssertionError(f"modal.{name} was reached")

    mod = types.ModuleType("modal")
    mod.__getattr__ = reached
    return mod


@pytest.mark.parametrize("argv,message", [
    (["--full", "--name", "x", "--windows", "inside"], "--windows inside needs --full --volume"),
    (["--test-crop", "--name", "x", "--windows", "inside"], "--windows inside needs --full --volume"),
    (["--full", "--volume", "--name", "x", "--windows", "inside", "--known-area", "y"], "not built for known frames"),
    (["--full", "--volume", "--name", "x", "--windows", "inside", "--landmarks"], "not built for known frames"),
    (["--full", "--volume", "--name", "x", "--windows", "outside"], "invalid choice"),
    (["--full", "--name", "x", "--windows", "context"], "--windows context needs --full --volume"),
    (["--test-crop", "--name", "x", "--windows", "context"], "--windows context needs --full --volume"),
    (["--collect", "--name", "x", "--windows", "context"], "--windows context needs --full --volume"),
    (["--full", "--volume", "--name", "x", "--windows", "context", "--known-area", "y"],
     'windows="context" is not built for known frames'),
    (["--full", "--volume", "--name", "x", "--windows", "context", "--landmarks"],
     'windows="context" is not built for known frames'),
    (["--full", "--volume", "--name", "x", "--windows", "context", "--known-area", "toy", "--redraw", "frame_01_01"],
     'windows="context" is not built for known frames'),
    (["--full", "--volume", "--name", "x", "--windows", "inside", "--no-context-pictures"],
     "--no-context-pictures needs --windows context"),
    (["--full", "--volume", "--name", "x", "--no-context-pictures"], "--no-context-pictures needs --windows context"),
])
def test_launch_script_refuses_inside_where_it_is_not_built(monkeypatch, capsys, argv, message):
    script = load_launch_script()
    monkeypatch.setitem(sys.modules, "modal", unreachable_modal())
    monkeypatch.setattr(sys, "argv", ["15_joint_sample.py", *argv])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 2 and message in capsys.readouterr().err


def test_launch_script_help_says_what_the_layouts_are(monkeypatch, capsys):
    script = load_launch_script()
    monkeypatch.setitem(sys.modules, "modal", unreachable_modal())
    monkeypatch.setattr(sys, "argv", ["15_joint_sample.py", "--help"])
    with pytest.raises(SystemExit):
        script.main()
    text = " ".join(capsys.readouterr().out.split())
    assert "--windows {touching,inside,context}" in text
    assert "touching (default, as every earlier drawing)" in text and "no window and no decode halo" in text
    assert "context: the frames are drawn together with a ring of context cells that hold the mirrored renders" in text
    assert "inside and context are not built for --known-area or --landmarks" in text
    assert "--no-context-pictures" in text and "output/<area>/joint/<name>/context/" in text


def launch_modal(env, result=None):
    """A modal for the launch script: check_env answers `env`, a spawn is
    recorded, a collected call answers `result`. Reaches nothing."""
    seen = {"spawn": [], "uploads": [], "reads": []}

    class Batch:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def put_file(self, local, remote):
            seen["uploads"].append(remote)

    class Volume:
        def batch_upload(self, force):
            return Batch()

        def read_file(self, path):
            seen["reads"].append(path)
            buf = __import__("io").BytesIO()
            Image.new("RGB", (8, 8), (9, 9, 9)).save(buf, "PNG")
            return [buf.getvalue()]

    class Method:
        def spawn(self, *args, **kwargs):
            seen["spawn"].append((args, kwargs))
            return types.SimpleNamespace(object_id="fc-test")

    mod = types.ModuleType("modal")
    mod.Function = types.SimpleNamespace(from_name=lambda app, name: types.SimpleNamespace(remote=lambda: env))
    mod.Volume = types.SimpleNamespace(from_name=lambda *a, **k: Volume())
    mod.Cls = types.SimpleNamespace(from_name=lambda app, name: (lambda: types.SimpleNamespace(joint_volume=Method())))
    mod.FunctionCall = types.SimpleNamespace(from_id=lambda call_id: types.SimpleNamespace(get=lambda timeout: result))
    return mod, seen


def toy_area(script, monkeypatch, tmp_path, lattice=TOY):
    """Point the launch script at a toy area in tmp_path: four frames in an S (or the cells of
    `lattice`), their renders present."""
    from pixelmedia.projection import Frame

    frames = [Frame(col=f["col"], row=f["row"], x0=0, y0=0, size=1024) for f in lattice]
    cfg = {"name": "toy", "camera": {"frame_px": 1024}}
    monkeypatch.setattr(script, "area_setup", lambda cfg: (None, None, frames))
    monkeypatch.setattr(script, "area_dir", lambda cfg, *parts: tmp_path.joinpath("toy", *parts))
    monkeypatch.setattr(script, "load_config", lambda name=None: cfg)
    monkeypatch.setattr(script, "log_run", lambda entry: None)
    (tmp_path / "toy" / "renders").mkdir(parents=True)
    for f in frames:
        (tmp_path / "toy" / "renders" / f"{f.name}.png").write_bytes(b"png")
    return cfg


SETTINGS = {"steps": 8, "cfg": 1.0, "seed": 0, "lightning": "8", "style": None}


def test_launch_script_passes_the_layout_on_and_writes_it_down(monkeypatch, tmp_path, capsys):
    script = load_launch_script()
    cfg = toy_area(script, monkeypatch, tmp_path)
    modal, seen = launch_modal({})
    monkeypatch.setitem(sys.modules, "modal", modal)

    script.start_volume_run(cfg, "run_in", "a prompt", SETTINGS, windows="inside")
    args, kwargs = seen["spawn"][-1]
    assert kwargs["windows"] == "inside" and args[:2] == ("toy", "run_in")
    assert json.loads((tmp_path / "toy" / "joint" / "run_in" / "call.json").read_text())["window_layout"] == "inside"
    said = capsys.readouterr().out
    counts = layout_counts(cell_map(TOY), 128, 8)
    assert f"inside (this run) {counts['inside']['windows_per_grid']} a grid, 0 over empty cells" in said

    # The default call is the one the deployed app has always been sent: no windows argument
    script.start_volume_run(cfg, "run_to", "a prompt", SETTINGS)
    args, kwargs = seen["spawn"][-1]
    assert "windows" not in kwargs
    assert json.loads((tmp_path / "toy" / "joint" / "run_to" / "call.json").read_text())["window_layout"] == "touching"
    assert "windows:" not in capsys.readouterr().out

    with pytest.raises(ValueError, match="not built for known frames or landmarks"):
        script.start_volume_run(cfg, "run_no", "a prompt", SETTINGS, landmark_baseline="some_run", windows="inside")
    # Frames smaller than a window cannot be drawn alone: said here, not by the GPU job
    with pytest.raises(SystemExit, match="needs frames of at least 1024 px"):
        script.start_volume_run({"name": "toy", "camera": {"frame_px": 512}}, "run_small", "a prompt", SETTINGS,
                                windows="inside")
    assert len(seen["spawn"]) == 2 and len(seen["uploads"]) == 2 * len(TOY)


# Media's two layouts: windows a grid, touching [63, 78] and inside [62, 62] (test_layout_counts_on_medias_lattice).
# The grids take turns over the steps, the first one first, and cfg above 1 runs every window twice
@pytest.mark.parametrize("steps,cfg,touching,inside", [
    (8, 1.0, 564, 496),             # the first drawing's settings
    (4, 1.0, 282, 248),             # --lightning 4
    (40, 4.0, 5640, 4960),          # --lightning none: 40 steps, each window with and without the prompt
    (5, 1.0, 3 * 63 + 2 * 78, 310),  # an odd count: the first grid runs once more than the second
])
def test_launch_script_prints_the_passes_of_this_runs_steps_and_cfg(monkeypatch, tmp_path, capsys, steps, cfg, touching,
                                                                    inside):
    # Only 8 steps at cfg 1 were ever printed in a test: a line that counted 8 steps whatever the run's, or
    # did not double for cfg, passed (review of C2, R-rim-04). The job's own result.json is what the
    # count is compared with after a drawing
    script = load_launch_script()
    cfg_area = toy_area(script, monkeypatch, tmp_path, lattice=media_frames())
    modal, seen = launch_modal({})
    monkeypatch.setitem(sys.modules, "modal", modal)
    settings = {**SETTINGS, "steps": steps, "cfg": cfg}
    script.start_volume_run(cfg_area, "run_in", "a prompt", settings, windows="inside")
    said = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("windows: ")]
    assert said == [f"windows: touching [63, 78] a grid, 80 over empty cells, {touching} model passes; "
                    f"inside (this run) [62, 62] a grid, 0 over empty cells, {inside} model passes"]
    # what was spawned is this run's settings, and all 28 renders went up
    args, kwargs = seen["spawn"][-1]
    assert (kwargs["steps"], kwargs["cfg"], kwargs["windows"]) == (steps, cfg, "inside") and len(seen["uploads"]) == 28


def test_collect_names_the_layout_of_an_inside_run(monkeypatch, tmp_path, capsys):
    # The one line of the collect that says which layout was drawn (R-rim-04): after an "inside" run
    # it names the layout and the job's windows a grid, after a "touching" run there is no such line
    script = load_launch_script()
    cfg = toy_area(script, monkeypatch, tmp_path)
    joint = tmp_path / "toy" / "joint" / "run"
    joint.mkdir(parents=True)
    for layout, line in (("inside", ["windows inside: [12, 19] a grid"]), ("touching", [])):
        res = {"decoded_frames": [f["name"] for f in TOY], "total_seconds": 60.0, "windows": 31, "forwards": 124,
               "peak_gb": 1.0, "windows_per_grid": [12, 19], "window_layout": layout}
        modal, _ = launch_modal({}, res)
        monkeypatch.setitem(sys.modules, "modal", modal)
        info = {"call_id": "fc-test", "volume": True, "prompt": "p", "settings": SETTINGS, "started_at": "now",
                "window_layout": layout}
        (joint / "call.json").write_text(json.dumps(info))
        script.collect(cfg, "run")
        said = capsys.readouterr().out.splitlines()
        assert [ln for ln in said if ln.startswith("windows")] == line and not [ln for ln in said if "WARNING" in ln]


def test_launch_script_will_not_start_inside_on_an_app_without_it(monkeypatch, tmp_path, capsys):
    # check_env's answer is printed at every launch; an app deployed before the layout existed has
    # no inside_windows in it, and the job would fail on the GPU
    script = load_launch_script()
    toy_area(script, monkeypatch, tmp_path)
    line = ["15_joint_sample.py", "--full", "--volume", "--name", "run", "--prompt-text", "p", "--windows", "inside"]
    monkeypatch.setattr(sys, "argv", line)
    modal, seen = launch_modal({"torch": "2.14.1", "known_band": {}})
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit, match="redeploy gpu/modal_app.py first"):
        script.main()
    assert seen["spawn"] == [] and seen["uploads"] == []

    modal, seen = launch_modal({"torch": "2.14.1", "inside_windows": inside_smoke()})
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main()
    assert len(seen["spawn"]) == 1 and seen["spawn"][0][1]["windows"] == "inside"
    assert len(seen["uploads"]) == len(TOY)
    assert "'inside_windows'" in capsys.readouterr().out


def test_launch_line_without_windows_is_the_first_drawings(monkeypatch, tmp_path, capsys):
    # The first drawing's own launch line, on an app deployed before the layout existed: it starts,
    # sends no windows argument, and call.json says touching
    script = load_launch_script()
    toy_area(script, monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["15_joint_sample.py", "--full", "--volume", "--name", "run", "--prompt-text", "p"])
    modal, seen = launch_modal({"torch": "2.14.1", "known_band": {}})
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main()
    assert len(seen["spawn"]) == 1 and "windows" not in seen["spawn"][0][1]
    assert json.loads((tmp_path / "toy" / "joint" / "run" / "call.json").read_text())["window_layout"] == "touching"
    assert "windows:" not in capsys.readouterr().out


@pytest.mark.parametrize("extra", [[], ["--windows", "touching"]])
def test_launch_of_a_touching_run_says_and_sends_what_it_always_did(monkeypatch, tmp_path, capsys, extra):
    # The lines about the three layouts and the estimate belong to the other two layouts. A launch
    # without --windows, or with --windows touching, prints the two lines it printed before any layout
    # existed, sends neither windows nor save_context, and writes call.json with the keys it had
    script = load_launch_script()
    toy_area(script, monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["15_joint_sample.py", "--full", "--volume", "--name", "run", "--prompt-text", "p",
                                      *extra])
    modal, seen = launch_modal({"torch": "2.14.1"})
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main()
    assert capsys.readouterr().out.splitlines() == [
        "environment: {'torch': '2.14.1'}",
        "uploaded 4 renders and 0 known frames; started run on Modal: call fc-test"]
    args, sent = seen["spawn"][0]
    assert args == ("toy", "run", [{"name": f["name"], "col": f["col"], "row": f["row"]} for f in TOY], 1024, "p")
    assert sent == {"known_frames": None, "known_ramp_cells": 0, "repair_width_px": 200, "repair_sigma": 0.6,
                    "steps": 8, "cfg": 1.0, "seed": 0, "lightning": "8", "style": None}
    call = json.loads((tmp_path / "toy" / "joint" / "run" / "call.json").read_text())
    assert sorted(call) == ["call_id", "prompt", "settings", "started_at", "volume", "window_layout"]


# --- The launch and the collect of a "context" run ---

MEDIA_WINDOWS = ("windows: touching [63, 78] a grid, 80 over empty cells, {} model passes; "
                 "inside{} [62, 62] a grid, 0 over empty cells, {} model passes")
MEDIA_CONTEXT = ("context{}: [116, 128] a grid over the frames and 30 context cells, 0 over empty cells, "
                 "{} model passes ({} of them by windows that touch no frame)")
MEDIA_ESTIMATE = "estimate (GPU seconds by Media's two drawings, $3.95 an hour, start-up not in it): "


@pytest.mark.parametrize("windows,settings,kwargs,lines", [
    # the third drawing's line: 8 steps at cfg 1, the pictures of the ring made
    ("context", {}, {}, [MEDIA_WINDOWS.format(564, "", 496), MEDIA_CONTEXT.format(" (this run)", 976, 388),
                         MEDIA_ESTIMATE + "touching 318 s $0.35; inside 280 s $0.31; context (this run) 555 s $0.61"]),
    # without those pictures the job decodes 28 cells, not 58
    ("context", {}, {"save_context": False},
     [MEDIA_WINDOWS.format(564, "", 496), MEDIA_CONTEXT.format(" (this run)", 976, 388),
      MEDIA_ESTIMATE + "touching 318 s $0.35; inside 280 s $0.31; context (this run) 535 s $0.59"]),
    # 40 steps, each window with and without the prompt
    ("context", {"steps": 40, "cfg": 4.0}, {},
     [MEDIA_WINDOWS.format(5640, "", 4960), MEDIA_CONTEXT.format(" (this run)", 9760, 3880),
      MEDIA_ESTIMATE + "touching 2755 s $3.02; inside 2423 s $2.66; context (this run) 4772 s $5.24"]),
    # an odd count of steps: the first grid runs once more
    ("context", {"steps": 5}, {},
     [MEDIA_WINDOWS.format(345, "", 310), MEDIA_CONTEXT.format(" (this run)", 604, 241),
      MEDIA_ESTIMATE + "touching 213 s $0.23; inside 191 s $0.21; context (this run) 377 s $0.41"]),
    # an "inside" launch says the same three layouts, with its own marked
    ("inside", {}, {}, [MEDIA_WINDOWS.format(564, " (this run)", 496), MEDIA_CONTEXT.format("", 976, 388),
                        MEDIA_ESTIMATE + "touching 318 s $0.35; inside (this run) 280 s $0.31; context 555 s $0.61"]),
])
def test_launch_script_says_all_three_layouts_before_anything_is_uploaded(monkeypatch, tmp_path, capsys, windows,
                                                                          settings, kwargs, lines):
    script = load_launch_script()
    cfg_area = toy_area(script, monkeypatch, tmp_path, lattice=media_frames())
    modal, seen = launch_modal({})
    monkeypatch.setitem(sys.modules, "modal", modal)
    settings = {**SETTINGS, **settings}
    script.start_volume_run(cfg_area, "run", "a prompt", settings, windows=windows, **kwargs)
    said = capsys.readouterr().out.splitlines()
    assert said[:3] == lines and said[3].startswith("uploaded 28 renders")
    # What was spawned and written down: the layout, and the switch only where it is turned off
    args, sent = seen["spawn"][-1]
    assert sent["windows"] == windows and (sent["steps"], sent["cfg"]) == (settings["steps"], settings["cfg"])
    assert sent.get("save_context", "not sent") == ("not sent" if kwargs.get("save_context", True) else False)
    call = json.loads((tmp_path / "toy" / "joint" / "run" / "call.json").read_text())
    assert call["window_layout"] == windows
    assert call.get("save_context", "not written") == (kwargs.get("save_context", True) if windows == "context"
                                                       else "not written")
    assert len(seen["uploads"]) == 28 and all("/renders/frame_" in path for path in seen["uploads"])

    # The lines are said BEFORE the upload: a launch that dies at the upload has said them
    def no_upload(*a, **k):
        raise RuntimeError("no upload in this test")

    modal.Volume = types.SimpleNamespace(from_name=no_upload)
    with pytest.raises(RuntimeError, match="no upload in this test"):
        script.start_volume_run(cfg_area, "run2", "a prompt", settings, windows=windows, **kwargs)
    assert capsys.readouterr().out.splitlines() == lines and len(seen["spawn"]) == 1


def test_launch_script_will_not_start_context_on_an_app_without_it(monkeypatch, tmp_path, capsys):
    # An app deployed when only "inside" existed answers check_env without context_windows: the job
    # would fail on the GPU, after its start-up was paid for. The launch stops before any upload
    script = load_launch_script()
    toy_area(script, monkeypatch, tmp_path)
    line = ["15_joint_sample.py", "--full", "--volume", "--name", "run", "--prompt-text", "p", "--windows", "context"]
    monkeypatch.setattr(sys, "argv", line)
    modal, seen = launch_modal({"torch": "2.14.1", "known_band": {}, "inside_windows": inside_smoke()})
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit, match=r"does not know --windows context \(no context_windows in its check_env "
                                         r"answer\): redeploy gpu/modal_app.py first"):
        script.main()
    assert seen["spawn"] == [] and seen["uploads"] == []
    assert not (tmp_path / "toy" / "joint").exists(), "no call.json for a run that did not start"

    modal, seen = launch_modal({"torch": "2.14.1", "inside_windows": inside_smoke(),
                                "context_windows": context_smoke()})
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main()
    assert len(seen["spawn"]) == 1 and seen["spawn"][0][1]["windows"] == "context"
    assert "save_context" not in seen["spawn"][0][1] and len(seen["uploads"]) == len(TOY)
    said = capsys.readouterr().out
    assert "'context_windows'" in said
    assert "context (this run): [38, 41] a grid over the frames and 14 context cells" in said
    call = json.loads((tmp_path / "toy" / "joint" / "run" / "call.json").read_text())
    assert (call["window_layout"], call["save_context"]) == ("context", True)

    # --no-context-pictures reaches the job and the record
    monkeypatch.setattr(sys, "argv", [*line[:4], "run_bare", *line[5:], "--no-context-pictures"])
    script.main()
    assert seen["spawn"][-1][1]["save_context"] is False and seen["spawn"][-1][1]["windows"] == "context"
    call = json.loads((tmp_path / "toy" / "joint" / "run_bare" / "call.json").read_text())
    assert (call["window_layout"], call["save_context"]) == ("context", False)


def test_launch_script_refuses_context_for_frames_smaller_than_a_window(monkeypatch, tmp_path):
    script = load_launch_script()
    cfg = toy_area(script, monkeypatch, tmp_path)
    modal, seen = launch_modal({})
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit, match="--windows context needs frames of at least 1024 px; this area's are 512 px"):
        script.start_volume_run({"name": "toy", "camera": {"frame_px": 512}}, "run_small", "a prompt", SETTINGS,
                                windows="context")
    with pytest.raises(ValueError, match='windows="context" is not built for known frames or landmarks'):
        script.start_volume_run(cfg, "run_no", "a prompt", SETTINGS, landmark_baseline="some_run", windows="context")
    assert seen["spawn"] == [] and seen["uploads"] == []


def context_answer(**more):
    """What the GPU job answers for a context run of the suite's S (TOY)."""
    ring = [f["name"] for f in context_frames(*context_cells(cell_map(TOY)))]
    return {"decoded_frames": [f["name"] for f in TOY], "total_seconds": 60.0, "windows": 73, "forwards": 79,
            "peak_gb": 1.0, "windows_per_grid": [38, 41], "window_layout": "context", "canvas_px": [5120, 4096],
            "canvas_shift_cells": [1, 1], "context_cells": 14, "context_fill": "mirror",
            "windows_touching_frames_per_grid": [16, 17], "context_frames": ring, **more}


def collect_context_run(script, monkeypatch, tmp_path, res):
    cfg = toy_area(script, monkeypatch, tmp_path)
    modal, seen = launch_modal({}, res)
    monkeypatch.setitem(sys.modules, "modal", modal)
    joint = tmp_path / "toy" / "joint" / "run"
    joint.mkdir(parents=True)
    info = {"call_id": "fc-test", "volume": True, "prompt": "p", "settings": SETTINGS, "started_at": "now",
            "window_layout": "context", "save_context": True}
    (joint / "call.json").write_text(json.dumps(info))
    script.collect(cfg, "run")
    return joint, seen


def test_collect_fetches_the_context_pictures_beside_the_records(monkeypatch, tmp_path, capsys):
    script = load_launch_script()
    res = context_answer()
    joint, seen = collect_context_run(script, monkeypatch, tmp_path, res)
    frames, ring = res["decoded_frames"], res["context_frames"]
    # The frames into redraws/, the ring's pictures into joint/<name>/context/: never a context cell in redraws/
    redraws = tmp_path / "toy" / "redraws" / "run"
    assert sorted(p.name for p in redraws.iterdir()) == sorted(f"{n}.png" for n in frames)
    assert sorted(p.name for p in (joint / "context").iterdir()) == sorted(f"{n}.png" for n in ring) and len(ring) == 14
    assert seen["reads"] == ([f"/areas/toy/joint/run/frames/{n}.png" for n in frames]
                             + [f"/areas/toy/joint/run/context/{n}.png" for n in ring])
    assert not list((tmp_path / "toy").rglob("renders/context_*")), "nothing of the ring among the renders either"
    # result.json holds what the job reports of the layout
    record = json.loads((joint / "result.json").read_text())
    for key in ("window_layout", "canvas_px", "canvas_shift_cells", "context_cells", "context_fill", "windows_per_grid",
                "windows", "forwards", "windows_touching_frames_per_grid", "context_frames", "decoded_frames"):
        assert record[key] == res[key], key
    said = capsys.readouterr().out.splitlines()
    assert "windows context: [38, 41] a grid" in said
    assert ("context cells: 14 drawn round the frames and thrown away; "
            f"14 pictures of them in {joint / 'context'}") in said
    assert not [ln for ln in said if "WARNING" in ln]


def test_collect_of_a_context_run_without_pictures_or_with_a_fault(monkeypatch, tmp_path, capsys):
    script = load_launch_script()
    joint, seen = collect_context_run(script, monkeypatch, tmp_path / "bare", context_answer(context_frames=[]))
    assert not (joint / "context").exists() and len(seen["reads"]) == len(TOY)
    said = capsys.readouterr().out.splitlines()
    assert "context cells: 14 drawn round the frames and thrown away; no pictures of them" in said
    # The job could not make every picture: the frames are fetched all the same, and the collect says so
    res = context_answer(context_frames=["context_-1_-1"], context_error="RuntimeError: no memory left, say")
    joint, seen = collect_context_run(script, monkeypatch, tmp_path / "fault", res)
    assert [p.name for p in (joint / "context").iterdir()] == ["context_-1_-1.png"]
    assert len(list((tmp_path / "fault" / "toy" / "redraws" / "run").glob("*.png"))) == len(TOY)
    said = capsys.readouterr().out
    assert "WARNING: the pictures of the context cells are incomplete (RuntimeError: no memory left, say)" in said
    assert json.loads((joint / "result.json").read_text())["context_error"] == "RuntimeError: no memory left, say"
    # ... or could not commit them, and so lists none: no picture is asked of the Volume, the frames are
    # fetched and the record is written, with the reason
    why = "ConnectionError: the Volume is away, say"
    joint, seen = collect_context_run(script, monkeypatch, tmp_path / "commit",
                                      context_answer(context_frames=[], context_error=why))
    assert not (joint / "context").exists() and len(seen["reads"]) == len(TOY)
    assert len(list((tmp_path / "commit" / "toy" / "redraws" / "run").glob("*.png"))) == len(TOY)
    said = capsys.readouterr().out
    assert "context cells: 14 drawn round the frames and thrown away; no pictures of them" in said
    assert f"WARNING: the pictures of the context cells are incomplete ({why})" in said
    assert json.loads((joint / "result.json").read_text())["context_error"] == why


@pytest.mark.parametrize("asked,reported,layout,warns", [
    ("context", "context", "context", False),
    ("context", None, "touching", True),     # an app without the layout drew it
    ("context", "inside", "inside", True),
    ("inside", "inside", "inside", False),
    ("inside", None, "touching", True),      # an app without the option drew it
    (None, None, "touching", False),         # a run from before the option existed
    ("touching", "touching", "touching", False),
])
def test_collect_writes_the_layout_the_job_reports(monkeypatch, tmp_path, capsys, asked, reported, layout, warns):
    script = load_launch_script()
    cfg = toy_area(script, monkeypatch, tmp_path)
    res = {"decoded_frames": [f["name"] for f in TOY], "total_seconds": 60.0, "windows": 31, "forwards": 124,
           "peak_gb": 1.0, "windows_per_grid": [12, 19]}
    if reported:
        res["window_layout"] = reported
    modal, _ = launch_modal({}, res)
    monkeypatch.setitem(sys.modules, "modal", modal)
    joint = tmp_path / "toy" / "joint" / "run"
    joint.mkdir(parents=True)
    info = {"call_id": "fc-test", "volume": True, "prompt": "p", "settings": SETTINGS, "started_at": "now"}
    if asked:
        info["window_layout"] = asked
    (joint / "call.json").write_text(json.dumps(info))
    script.collect(cfg, "run")
    assert json.loads((joint / "result.json").read_text())["window_layout"] == layout
    assert "model" not in json.loads((joint / "result.json").read_text()), "a job that named none: none is made up"
    assert ("WARNING" in capsys.readouterr().out) == warns
    assert len(list((tmp_path / "toy" / "redraws" / "run").glob("*.png"))) == len(TOY)


def test_collect_hands_on_the_model_the_job_names(monkeypatch, tmp_path):
    # The map's pages read the model from result.json: the collect is the one link between the job and that file
    script = load_launch_script()
    cfg = toy_area(script, monkeypatch, tmp_path)
    res = {"decoded_frames": [f["name"] for f in TOY], "total_seconds": 60.0, "windows": 31, "forwards": 124,
           "peak_gb": 1.0, "windows_per_grid": [12, 19], "window_layout": "inside", "model": "Job/Model-9"}
    modal, _ = launch_modal({}, res)
    monkeypatch.setitem(sys.modules, "modal", modal)
    joint = tmp_path / "toy" / "joint" / "run"
    joint.mkdir(parents=True)
    info = {"call_id": "fc-test", "volume": True, "prompt": "p", "settings": SETTINGS, "started_at": "now",
            "window_layout": "inside"}
    (joint / "call.json").write_text(json.dumps(info))
    script.collect(cfg, "run")
    assert json.loads((joint / "result.json").read_text())["model"] == "Job/Model-9"
