import numpy as np
import pytest

from pixelmedia.windows import SHIFT, STRIDE, WIN, grid, positions, tent, two_grids, weight_sum

# The Old City canvas: 6,144 x 5,120 px = 768 x 640 latent cells
H, W = 640, 768


@pytest.mark.parametrize("offset", [0, SHIFT])
def test_grid_covers_every_cell_with_positive_weight(offset):
    g = grid(H, W, offset)
    total = weight_sum(H, W, g)
    assert total.min() > 0, "some latent cell has zero total weight"


def test_offsets_are_even_and_in_bounds():
    for g in two_grids(H, W):
        for y, x in g:
            assert y % 2 == 0 and x % 2 == 0
            assert 0 <= y <= H - WIN and 0 <= x <= W - WIN


def test_grids_differ_so_edges_move_between_steps():
    a, b = two_grids(H, W)
    assert set(a) != set(b)


def test_regular_interior_weights_sum_to_one():
    # Away from clamped edge windows, ramps equal the overlap, so the tents
    # of a regular grid sum to exactly 1 along each axis
    starts = range(0, 5 * STRIDE, STRIDE)
    total = np.zeros(5 * STRIDE + WIN)
    for s in starts:
        total[s : s + WIN] += tent()
    interior = total[WIN : 4 * STRIDE]
    assert np.allclose(interior, 1.0)


def test_edge_windows_have_no_ramp_at_canvas_edge():
    t = tent(at_start=True)
    assert t[0] == 1.0 and t[-1] < 0.05


def test_positions_reject_canvas_smaller_than_window():
    with pytest.raises(ValueError):
        positions(100)


# --- The inside layout: no window may hold part of a lattice cell without a frame ---

MEDIA_ROWS = {2: range(2, 8), 3: range(2, 10), 4: range(2, 9), 5: range(3, 8), 6: range(4, 6)}  # row -> columns


def cell_shapes():
    """Lattice cell maps the inside layout must handle, by name."""
    media = np.zeros((7, 10), bool)
    for r, cs in MEDIA_ROWS.items():
        media[r, list(cs)] = True
    alone = np.zeros((3, 4), bool)
    alone[2, 3] = True
    row = np.zeros((3, 5), bool)
    row[2] = True
    return {
        "one frame as the whole canvas": np.ones((1, 1), bool),
        "one frame alone": alone,
        "a row of frames": row,
        "an L": np.array([[1, 0, 0], [1, 0, 0], [1, 1, 1]], bool),
        "a ring with a hole": np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], bool),
        "a diagonal pair": np.array([[1, 0], [0, 1]], bool),
        "stairs": np.array([[0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 0]], bool),
        "Media's 28 frames": media,
    }


def latent(cells, cell=WIN):
    return np.repeat(np.repeat(cells, cell, axis=0), cell, axis=1)


def check_layout_rules(cells, cell=WIN):
    """Rules 1 to 4 and 6 of the inside layout on one cell map."""
    from pixelmedia.windows import check_inside, inside_grids

    active = latent(cells, cell)
    h, w = active.shape
    regular = two_grids(h, w)
    grids = inside_grids(regular, cells, cell)
    check_inside(grids, active)
    for reg, g in zip(regular, grids):
        covered = np.zeros((h, w), bool)
        pair_x = np.zeros((h, w - 1), bool)
        pair_y = np.zeros((h - 1, w), bool)
        for y, x in g:
            assert active[y : y + WIN, x : x + WIN].all(), f"window ({y}, {x}) reaches over an empty cell"
            assert y % 2 == 0 and x % 2 == 0 and 0 <= y <= h - WIN and 0 <= x <= w - WIN
            covered[y : y + WIN, x : x + WIN] = True
            pair_x[y : y + WIN, x : x + WIN - 1] = True
            pair_y[y : y + WIN - 1, x : x + WIN] = True
        assert covered[active].all(), "an active cell is not covered"
        assert not covered[~active].any()
        assert weight_sum(h, w, g, active=active)[active].min() > 0
        # No line along which every window ends: two neighbouring cells of the area always share a window
        assert pair_x[active[:, 1:] & active[:, :-1]].all() and pair_y[active[1:] & active[:-1]].all()
        on_frames = [k for k in reg if active[k[0] : k[0] + WIN, k[1] : k[1] + WIN].all()]
        assert set(on_frames) <= set(g), "a regular window that lies wholly on frames was moved or dropped"
        assert g == sorted(set(g)), "the order is not fixed"
    return grids


@pytest.mark.parametrize("name", list(cell_shapes()))
def test_inside_layout_rules_hold_on_named_shapes(name):
    check_layout_rules(cell_shapes()[name])


def test_inside_layout_rules_hold_on_random_cell_maps():
    rng = np.random.default_rng(20261125)
    done = 0
    while done < 120:
        cells = rng.random((rng.integers(1, 7), rng.integers(1, 7))) < rng.uniform(0.25, 0.95)
        if cells.any():
            check_layout_rules(cells)
            done += 1


@pytest.mark.parametrize("name", ["an L", "a ring with a hole", "Media's 28 frames"])
def test_weight_sum_with_active_adds_up_the_inside_weights(name):
    # check_layout_rules asks only whether this sum is positive, and the sampler adds its weights up
    # itself: a weight_sum that ignored `active` passed every test (review of C2, R-rim-05)
    from pixelmedia.windows import inside_grids, inside_weight

    cells = cell_shapes()[name]
    active = latent(cells)
    h, w = active.shape
    for g in inside_grids(two_grids(h, w), cells):
        want = np.zeros((h, w), np.float32)
        for y, x in g:
            want[y : y + WIN, x : x + WIN] += inside_weight(y, x, active)
        got = weight_sum(h, w, g, active=active)
        assert got.dtype == np.float32 and np.allclose(got, want, rtol=0, atol=1e-6)
        # not today's weights, which ramp down towards a cell without a frame as towards a neighbour
        assert np.abs(got - weight_sum(h, w, g)).max() > 0.5


@pytest.mark.parametrize("rows,cols", [(1, 1), (1, 4), (3, 1), (5, 6), (7, 10)])
def test_inside_layout_of_a_full_rectangle_is_todays(rows, cols):
    from pixelmedia.windows import active_grids, inside_grids, inside_weight, window_weight

    cells = np.ones((rows, cols), bool)
    active = latent(cells)
    h, w = active.shape
    regular = two_grids(h, w)
    assert inside_grids(regular, cells) == regular == active_grids(regular, active)
    for g in regular:
        for y, x in g:
            old, new = window_weight(y, x, h, w), inside_weight(y, x, active)
            assert new.dtype == old.dtype and np.array_equal(new, old), "a weight differs from today's"


def test_inside_layout_order_does_not_depend_on_the_input_order():
    from pixelmedia.windows import inside_grids

    cells = cell_shapes()["Media's 28 frames"]
    regular = two_grids(*latent(cells).shape)
    rng = np.random.default_rng(3)
    shuffled = [[g[i] for i in rng.permutation(len(g))] for g in regular]
    first = inside_grids(regular, cells)
    assert inside_grids(shuffled, cells) == first == inside_grids(regular, cells)
    assert all(type(v) is int for g in first for k in g for v in k)


def test_inside_layout_on_medias_lattice():
    # The numbers the next drawing must report (result.json: windows_per_grid, forwards at 8 steps)
    from pixelmedia.windows import active_grids, inside_grids

    cells = cell_shapes()["Media's 28 frames"]
    active = latent(cells)
    regular = two_grids(*active.shape)
    touching, inside = active_grids(regular, active), inside_grids(regular, cells)
    assert [len(g) for g in touching] == [63, 78]
    assert sum(not active[y : y + WIN, x : x + WIN].all() for g in touching for y, x in g) == 80
    assert [len(g) for g in inside] == [62, 62]
    assert [len(set(a) & set(b)) for a, b in zip(touching, inside)] == [33, 28]
    assert sum(len(touching[i % 2]) for i in range(8)) == 564
    assert sum(len(inside[i % 2]) for i in range(8)) == 496


def test_inside_layout_moves_a_window_no_further_than_it_must():
    from pixelmedia.windows import inside_grids

    # Frames in row 1 only, columns 1 to 3: a straight rim above and below, ends left and right
    cells = np.zeros((3, 5), bool)
    cells[1, 1:4] = True
    # Hanging over the rim above or below: pushed back into the row, its place along the row kept
    assert inside_grids([[(64, 200)]], cells) == [[(128, 200)]]
    assert inside_grids([[(190, 200)]], cells) == [[(128, 200)]]
    # Hanging over the row's end as well: nothing left but the end frame itself
    assert inside_grids([[(64, 100)]], cells) == [[(128, 128)]]
    assert inside_grids([[(128, 448)]], cells) == [[(128, 384)]]
    # Wholly on frames: untouched. Wholly on empty cells: dropped
    assert inside_grids([[(128, 200)], [(0, 0), (256, 512)]], cells) == [[(128, 200)], []]


def test_inside_layout_at_an_inner_corner_needs_both_moves():
    from pixelmedia.windows import inside_grids

    # Three frames round an empty cell at the top left
    cells = np.array([[0, 1], [1, 1]], bool)
    # A window over all four cells: one copy pushed down into row 1 (covers the two lower frames'
    # parts), one pushed right into column 1 (covers the upper right frame's part)
    assert inside_grids([[(96, 96)]], cells) == [[(96, 128), (128, 96)]]
    # At an outer corner (one frame, three empty cells) only the frame itself is left
    assert inside_grids([[(96, 96)]], np.array([[0, 0], [0, 1]], bool)) == [[(128, 128)]]


def test_inside_layout_with_frames_larger_than_the_window():
    from pixelmedia.windows import check_inside, inside_grids

    cell = 2 * WIN
    cells = np.array([[1, 0], [1, 1]], bool)
    active = latent(cells, cell)
    grids = inside_grids(two_grids(*active.shape), cells, cell)
    check_inside(grids, active)
    for g in grids:
        covered = np.zeros(active.shape, bool)
        for y, x in g:
            covered[y : y + WIN, x : x + WIN] = True
        assert covered[active].all() and not covered[~active].any()
    # Pushed back only as far as the frame's own edge, not onto its corner
    assert inside_grids([[(40, 200)]], cells, cell) == [[(40, 128)]]


def test_inside_layout_refuses_what_it_cannot_do():
    from pixelmedia.windows import inside_grids

    with pytest.raises(ValueError, match="smaller than the window"):
        inside_grids([[(0, 0)]], np.ones((4, 4), bool), cell=64)
    with pytest.raises(ValueError, match="odd"):
        inside_grids([[(0, 0)]], np.ones((2, 2), bool), cell=129)
    with pytest.raises(ValueError, match="outside a canvas"):
        inside_grids([[(0, 256)]], np.ones((2, 2), bool))


def test_check_inside_names_a_window_that_reaches_over_an_empty_cell():
    from pixelmedia.windows import active_grids, check_inside, inside_grids

    cells = cell_shapes()["an L"]
    active = latent(cells)
    regular = two_grids(*active.shape)
    check_inside(inside_grids(regular, cells), active)
    with pytest.raises(RuntimeError, match=r"window \(0, 96\) of grid 0 reaches over cells without a frame"):
        check_inside(active_grids(regular, active), active)
    with pytest.raises(RuntimeError, match="reaches over"):
        check_inside([[(300, 300)]], active)  # beyond the canvas counts as empty


def test_inside_weight_has_a_ramp_only_where_a_frame_lies_beyond():
    from pixelmedia.windows import inside_weight

    ramp = WIN - STRIDE
    cells = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)  # a plus
    active = latent(cells)
    # The middle frame: a frame beyond every side, so today's tent on all four
    mid = inside_weight(WIN, WIN, active)
    assert np.array_equal(mid, np.outer(tent(), tent()))
    # The top arm: empty cells left and right and the canvas edge above: no ramp there, one below
    top = inside_weight(0, WIN, active)
    assert np.array_equal(top, np.outer(tent(at_start=True), np.ones(WIN, np.float32)))
    assert top[0, 0] == 1.0 and top[-1, 0] == np.float32(0.5 / ramp)
    # A window on the middle row that straddles the left arm and the middle: above it lies an
    # empty cell on the left stretch and the top arm on the right stretch
    w = inside_weight(WIN, 64, active)
    assert (w[:, :ramp] < 1).all(), "the left side faces the left arm: a ramp"
    assert np.array_equal(w[0, ramp:64], np.ones(64 - ramp, np.float32)), "no ramp under the empty cell"
    assert np.allclose(w[0, 64:WIN - ramp], 0.5 / ramp), "a ramp under the top arm"
    assert w.min() > 0


def test_inside_weight_refuses_a_ramp_longer_than_half_the_window():
    from pixelmedia.windows import inside_weight

    with pytest.raises(ValueError, match="longer than half"):
        inside_weight(0, 0, np.ones((64, 64), bool), win=64, ramp=40)


def share_jumps(grid, active, weight):
    """Per pair of neighbouring active cells: how much of the blend changes
    hands between them, half the summed absolute change of the windows'
    shares (1 = a hard seam, 1/32 = one regular ramp)."""
    h, w = active.shape
    total = np.zeros((h, w))
    for y, x in grid:
        total[y : y + WIN, x : x + WIN] += weight(y, x)
    jy, jx = np.zeros((h - 1, w)), np.zeros((h, w - 1))
    for y, x in grid:
        y0, y1, x0, x1 = max(0, y - 1), min(h, y + WIN + 1), max(0, x - 1), min(w, x + WIN + 1)
        s = np.zeros((y1 - y0, x1 - x0))
        s[y - y0 : y - y0 + WIN, x - x0 : x - x0 + WIN] = weight(y, x)
        s = s / np.maximum(total[y0:y1, x0:x1], 1e-30)
        jy[y0 : y1 - 1, x0:x1] += np.abs(s[1:] - s[:-1])
        jx[y0:y1, x0 : x1 - 1] += np.abs(s[:, 1:] - s[:, :-1])
    return 0.5 * jy * (active[1:] & active[:-1]), 0.5 * jx * (active[:, 1:] & active[:, :-1])


def inner_corner_distance(cells, cell=WIN):
    """Per latent cell: steps to the nearest lattice point with three frames
    and one empty cell round it (inf without one)."""
    h, w = cells.shape[0] * cell, cells.shape[1] * cell
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.full((h, w), np.inf)
    for r in range(1, cells.shape[0]):
        for c in range(1, cells.shape[1]):
            if cells[r - 1 : r + 1, c - 1 : c + 1].sum() == 3:
                dist = np.minimum(dist, np.maximum(np.abs(yy - r * cell + 0.5), np.abs(xx - c * cell + 0.5)))
    return dist


@pytest.mark.parametrize("name", ["one frame alone", "a row of frames", "an L", "a ring with a hole", "stairs",
                                  "Media's 28 frames"])
def test_inside_weights_hand_over_gently_everywhere_but_at_inner_corners(name):
    # The regular grid changes hands by 1/32 a cell (0.044 where its last, clamped window overlaps).
    # Where a moved window lies beside a regular one two ramps run side by side (2/32, measured up
    # to 0.067). At an inner corner of the area no window can hold the corner in its middle, so the
    # windows from its two sides hand over within a few cells of it: half the blend in the cell at
    # the corner, an eighth of it eight cells away
    from pixelmedia.windows import inside_grids, inside_weight

    cells = cell_shapes()[name]
    active = latent(cells)
    near = inner_corner_distance(cells)
    for g in inside_grids(two_grids(*active.shape), cells):
        jy, jx = share_jumps(g, active, lambda y, x: inside_weight(y, x, active))
        for j, d in ((jy, np.maximum(near[1:], near[:-1])), (jx, np.maximum(near[:, 1:], near[:, :-1]))):
            assert j[d > 24].max(initial=0) < 0.075, "a step away from any inner corner"
            assert j[d > 8].max(initial=0) < 0.13
            assert j.max(initial=0) < 0.52


def test_share_jumps_see_a_ramp_dropped_where_a_frame_lies_beyond():
    # The wrong rule (no ramp on a side as soon as part of it faces an empty cell) switches a window
    # on at full weight beside the windows that cross that line: the measure above must see it
    from pixelmedia.windows import inside_grids

    cells = cell_shapes()["stairs"]
    active = latent(cells)
    near = inner_corner_distance(cells)

    def wrong(y, x):
        h, w = active.shape
        sides = [y == 0 or not active[y - 1, x : x + WIN].all(), y + WIN == h or not active[y + WIN, x : x + WIN].all(),
                 x == 0 or not active[y : y + WIN, x - 1].all(), x + WIN == w or not active[y : y + WIN, x + WIN].all()]
        return np.outer(tent(at_start=sides[0], at_end=sides[1]), tent(at_start=sides[2], at_end=sides[3]))

    worst = 0.0
    for g in inside_grids(two_grids(*active.shape), cells):
        jy, jx = share_jumps(g, active, wrong)
        worst = max(worst, jy[np.maximum(near[1:], near[:-1]) > 24].max(),
                    jx[np.maximum(near[:, 1:], near[:, :-1]) > 24].max())
    assert worst > 0.3


def test_inside_weights_hand_over_gently_on_random_cell_maps():
    from pixelmedia.windows import inside_grids, inside_weight

    rng = np.random.default_rng(7)
    done = 0
    while done < 40:
        cells = rng.random((rng.integers(1, 6), rng.integers(1, 6))) < rng.uniform(0.3, 0.95)
        if not cells.any():
            continue
        done += 1
        active = latent(cells)
        near = inner_corner_distance(cells)
        for g in inside_grids(two_grids(*active.shape), cells):
            jy, jx = share_jumps(g, active, lambda y, x: inside_weight(y, x, active))
            for j, d in ((jy, np.maximum(near[1:], near[:-1])), (jx, np.maximum(near[:, 1:], near[:, :-1]))):
                assert j[d > 24].max(initial=0) < 0.075 and j[d > 8].max(initial=0) < 0.13 and j.max(initial=0) < 0.52


def test_inside_layout_leaves_medias_seven_inner_frames_as_they_are():
    # The frames whose windows hold no empty cell today are the next drawing's control: with the
    # inside layout the same windows lie over them, with the same weights, bit for bit. Every other
    # frame gets at least one moved window
    from pixelmedia.windows import active_grids, inside_grids, inside_weight, window_weight

    cells = cell_shapes()["Media's 28 frames"]
    active = latent(cells)
    h, w = active.shape
    regular = two_grids(h, w)
    touching, inside = active_grids(regular, active), inside_grids(regular, cells)
    unchanged = []
    for r, c in zip(*np.nonzero(cells)):
        y0, x0 = r * WIN, c * WIN
        same = True
        for old, new in zip(touching, inside):
            over = [[k for k in g if k[0] < y0 + WIN and k[0] + WIN > y0 and k[1] < x0 + WIN and k[1] + WIN > x0]
                    for g in (old, new)]
            same = same and over[0] == over[1]
            if not same:
                break
            for y, x in over[0]:
                ys = slice(max(y, y0) - y, min(y + WIN, y0 + WIN) - y)
                xs = slice(max(x, x0) - x, min(x + WIN, x0 + WIN) - x)
                assert np.array_equal(window_weight(y, x, h, w)[ys, xs], inside_weight(y, x, active)[ys, xs])
                assert active[y : y + WIN, x : x + WIN].all()
        if same:
            unchanged.append(f"{c:02d}_{r:02d}")
    assert sorted(unchanged) == ["03_03", "04_03", "04_04", "05_03", "05_04", "06_03", "06_04"]


# --- The context layout: the inside layout of the frames plus one ring of context cells ---

CONTEXT_SHAPES = {
    "one frame": ["F"],
    "a gap of one cell": ["F.F"],
    "a notch": ["FFF", "F.F"],
    "a hole": ["FFF", "F.F", "FFF"],
    "a diagonal pair": ["F.", ".F"],
    "the suite's S": ["FF.", ".FF"],
    "the smoke's six": [".F.", "FFF", ".FF"],
    "a long row": ["FFFFFFF"],
    "Media's 28 frames": ["..........", "..........", "..FFFFFF..", "..FFFFFFFF", "..FFFFFFF.", "...FFFFF..",
                          "....FF...."],
}


def endless_lattice(length, origin, phase):
    """Along one axis of `length` latent cells: (windows over each cell, their
    summed tent weight) for a regular grid that never ends, in the phase the
    canvas has whose cell 0 lies at `origin`."""
    count, weight = np.zeros(length, np.int64), np.zeros(length)
    for start in range(-WIN, length):
        if (start - origin) % STRIDE != phase:
            continue
        a, b = max(start, 0), min(start + WIN, length)
        count[a:b] += 1
        weight[a:b] += tent()[a - start : b - start]
    return count, weight


def check_context_rules(cells, cell=WIN):
    """The rules of the context layout on one cell map. Returns (grids, kind, (top, left))."""
    from pixelmedia.joint_canvas import EMPTY, FRAME, context_cells, context_grids
    from pixelmedia.windows import check_inside, inside_weight

    kind, (top, left) = context_cells(cells)
    on, frames = latent(kind != EMPTY, cell), latent(kind == FRAME, cell)
    h, w = on.shape
    grids = context_grids(kind, cell, (top, left))
    check_inside(grids, on)
    full = np.outer(tent(), tent())
    for g, phase in zip(grids, (0, SHIFT)):
        count, total = np.zeros((h, w), np.int64), np.zeros((h, w))
        for y, x in g:
            assert on[y : y + WIN, x : x + WIN].all(), f"window ({y}, {x}) reaches over an empty cell"
            assert y % 2 == 0 and x % 2 == 0 and 0 <= y <= h - WIN and 0 <= x <= w - WIN
            weight = inside_weight(y, x, on)
            count[y : y + WIN, x : x + WIN] += 1
            total[y : y + WIN, x : x + WIN] += weight
            if frames[y : y + WIN, x : x + WIN].any():
                # On the regular lattice, in the phase of the canvas without the ring, with every ramp
                assert (y - top * cell) % STRIDE == phase and (x - left * cell) % STRIDE == phase, (y, x)
                assert np.array_equal(weight, full), f"window ({y}, {x}) touches a frame without its full tent"
        # On the frames the blend is that of a regular grid without an end: window for window, weight for weight
        (cy, wy), (cx, wx) = endless_lattice(h, top * cell, phase), endless_lattice(w, left * cell, phase)
        assert np.array_equal(count[frames], np.outer(cy, cx)[frames])
        assert np.allclose(total[frames], np.outer(wy, wx)[frames], rtol=0, atol=1e-6)
        assert total[on].min() > 0, "a cell of the ring is not drawn by this grid"
        assert not count[~on].any() and g == sorted(set(g))
    return grids, kind, (top, left)


@pytest.mark.parametrize("name", list(CONTEXT_SHAPES))
def test_context_layout_rules_hold_on_named_shapes(name):
    check_context_rules(np.array([[ch == "F" for ch in row] for row in CONTEXT_SHAPES[name]], bool))


def test_context_layout_rules_hold_on_random_cell_maps():
    rng = np.random.default_rng(20261126)
    done = 0
    while done < 40:
        cells = rng.random((rng.integers(1, 5), rng.integers(1, 6))) < rng.uniform(0.2, 0.95)
        if cells[-1].any() and cells[:, -1].any():  # as cell_map gives it: the last row and column hold a frame
            check_context_rules(cells)
            done += 1


def test_context_layout_with_frames_larger_than_the_window():
    grids, kind, shift = check_context_rules(np.array([[1, 0], [1, 1]], bool), cell=2 * WIN)
    assert shift == (1, 1) and kind.shape == (4, 4)


def test_regular_grids_keep_their_places_when_the_origin_moves():
    from pixelmedia.joint_canvas import regular_grids

    # The origin where it was: two_grids, window for window in the same order
    for h, w in ((128, 128), (384, 640), (896, 1280), (1024, 1408)):
        assert regular_grids(h, w) == two_grids(h, w)
    # A canvas grown by one cell of 128 at the top and left: seen from the old origin every regular
    # window is where it was. 128 is not a whole number of strides, so without the offsets all would
    # lie 32 latent cells (256 px) off
    h, w, cell = 256, 384, 128
    old, new = two_grids(h, w), regular_grids(h + 2 * cell, w + 2 * cell, cell, cell)
    for g_old, g_new, phase in zip(old, new, (0, SHIFT)):
        moved = {(y + cell, x + cell) for y, x in g_old if y % STRIDE == phase and x % STRIDE == phase}
        assert moved and moved <= set(g_new)
        inner = [(y, x) for y, x in g_new if 0 < y < h + 2 * cell - WIN and 0 < x < w + 2 * cell - WIN]
        assert inner and all((y - cell) % STRIDE == phase and (x - cell) % STRIDE == phase for y, x in inner)
    plain = regular_grids(h + 2 * cell, w + 2 * cell)
    assert all((y + cell, x + cell) not in set(plain[0]) for y, x in old[0] if 0 < y and 0 < x and (y, x) != (0, 0))
    # One axis alone
    rows_only = regular_grids(h + 2 * cell, w + cell, cell, 0)
    assert {x for _, x in rows_only[0]} == {x for _, x in two_grids(h + 2 * cell, w + cell)[0]}
    assert {y for y, _ in rows_only[0]} != {y for y, _ in two_grids(h + 2 * cell, w + cell)[0]}


def test_context_layout_on_medias_lattice():
    # The numbers the third drawing must report (result.json: windows_per_grid, windows, forwards at 8
    # steps, windows_touching_frames_per_grid), and how its windows over the frames differ from the first drawing's
    from pixelmedia.joint_canvas import FRAME
    from pixelmedia.windows import active_grids

    cells = cell_shapes()["Media's 28 frames"]
    grids, kind, shift = check_context_rules(cells)
    assert shift == (0, 0) and kind.shape == (8, 11), "Media keeps its origin: one cell more to the right and below"
    assert [len(g) for g in grids] == [116, 128]
    assert len({k for g in grids for k in g}) == 234
    assert sum(len(grids[i % 2]) for i in range(8)) == 976
    frames = latent(kind == FRAME)
    on_frames = [[k for k in g if frames[k[0] : k[0] + WIN, k[1] : k[1] + WIN].any()] for g in grids]
    assert [len(g) for g in on_frames] == [69, 78] and [len(g) - len(f) for g, f in zip(grids, on_frames)] == [47, 50]
    # Against the first drawing (touching, on the canvas that ended with the last frame): every window
    # of its first grid is still there, with six regular ones more at the new right end (x = 9,984 px,
    # on frame_09_03) and bottom end (y = 6,912 px, on frames 04_06 and 05_06). Of its second grid the
    # six windows that the canvas' ends had pushed back (to x = 9,216 px and y = 6,144 px) are replaced
    # by the regular ones (x = 9,600 px, y = 6,528 px). All the other 135 are the same windows
    active = latent(cells)
    touching = active_grids(two_grids(*active.shape), active)
    assert set(touching[0]) <= set(on_frames[0])
    assert sorted(set(on_frames[0]) - set(touching[0])) == [(288, 1248), (384, 1248), (480, 1248), (864, 480),
                                                            (864, 576), (864, 672)]
    assert sorted(set(touching[1]) - set(on_frames[1])) == [(336, 1152), (432, 1152), (768, 432), (768, 528),
                                                            (768, 624), (768, 720)]
    assert sorted(set(on_frames[1]) - set(touching[1])) == [(336, 1200), (432, 1200), (816, 432), (816, 528),
                                                            (816, 624), (816, 720)]
    assert [len(set(a) & set(b)) for a, b in zip(touching, on_frames)] == [63, 72]
    # No regular window reaches a whole cell beyond a frame: one ring is enough
    reach = 0
    for g in on_frames:
        for y, x in g:
            ys, xs = np.nonzero(frames[y : y + WIN, x : x + WIN])
            reach = max(reach, ys.min(), xs.min(), WIN - 1 - ys.max(), WIN - 1 - xs.max())
    assert reach == 112


def test_context_layout_leaves_medias_seven_inner_frames_as_they_are():
    # The control frames of the drawings: the same windows lie over them in all three layouts, with the
    # same weights, bit for bit, and none of those windows holds a context cell
    from pixelmedia.joint_canvas import EMPTY, FRAME
    from pixelmedia.windows import active_grids, inside_grids, inside_weight, window_weight

    cells = cell_shapes()["Media's 28 frames"]
    grids, kind, _ = check_context_rules(cells)
    active, on, frames = latent(cells), latent(kind != EMPTY), latent(kind == FRAME)
    h, w = active.shape
    regular = two_grids(h, w)
    touching, inside = active_grids(regular, active), inside_grids(regular, cells)
    seen = [set(), set()]
    for name in ("03_03", "04_03", "04_04", "05_03", "05_04", "06_03", "06_04"):
        c, r = (int(v) for v in name.split("_"))
        y0, x0 = r * WIN, c * WIN
        for i, (first, second, third) in enumerate(zip(touching, inside, grids)):
            over = [[k for k in g if k[0] < y0 + WIN and k[0] + WIN > y0 and k[1] < x0 + WIN and k[1] + WIN > x0]
                    for g in (first, second, third)]
            assert over[0] == over[1] == over[2], name
            for y, x in over[2]:
                assert frames[y : y + WIN, x : x + WIN].all(), "a window over a control frame holds a context cell"
                assert np.array_equal(inside_weight(y, x, on), window_weight(y, x, h, w))
                assert np.array_equal(inside_weight(y, x, on), inside_weight(y, x, active))
            seen[i].update(over[2])
    assert [len(s) for s in seen] == [26, 22]
