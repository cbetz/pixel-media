"""CPU tests of the joint sampler with toy 'models'.

Each toy window predicts the true image plus its own constant color bias:
the per-frame tone drift seen in the Gemini pilot, in miniature. Denoising
windows independently must leave seams; denoising jointly must not.
"""

import numpy as np
import pytest
import torch

from pixelmedia.joint_sampler import independent_tiles, joint_denoise
from pixelmedia.qa import seam_ratio_lines
from pixelmedia.windows import WIN, two_grids

C, H, W = 3, 320, 320
SIGMAS = [1.0, 0.75, 0.5, 0.25, 0.0]


def make_target(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(C, H, W, generator=g) * 0.1


def biased_predictor(x0, seed=1, amplitude=1.0):
    """Flow-matching velocity toward x0 plus a per-window constant bias."""
    rng = np.random.default_rng(seed)
    biases = {}

    def predict(x_win, y, x, sigma):
        if (y, x) not in biases:
            biases[(y, x)] = torch.tensor(rng.normal(0, amplitude, C), dtype=x_win.dtype)[:, None, None]
        h, w = x_win.shape[1:]
        target = x0[:, y : y + h, x : x + w] + biases[(y, x)]
        return (x_win - target) / sigma

    return predict


def to_image(t):
    return t.permute(1, 2, 0).numpy()


def test_oracle_predictor_recovers_target_exactly():
    x0 = make_target()
    noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(5))
    oracle = lambda xw, y, x, s: (xw - x0[:, y : y + xw.shape[1], x : x + xw.shape[2]]) / s  # noqa: E731
    out = joint_denoise(noise, SIGMAS, two_grids(H, W), oracle)
    assert torch.allclose(out, x0, atol=1e-5)


def test_independent_tiles_leave_seams_joint_does_not():
    x0 = make_target()
    noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(5))
    lines = [128, 256]  # tile borders of the independent baseline

    tiled = independent_tiles(noise, SIGMAS, 128, biased_predictor(x0))
    joint = joint_denoise(noise, SIGMAS, two_grids(H, W), biased_predictor(x0))

    tiled_ratio = seam_ratio_lines(to_image(tiled), lines, lines)
    # For the joint result, check every edge of every window in both grids
    edges = sorted({p for g in two_grids(H, W) for y, x in g for p in (y, y + WIN, x, x + WIN)} - {0, H, W})
    joint_ratio = seam_ratio_lines(to_image(joint), edges, edges)
    reference = seam_ratio_lines(to_image(x0), edges, edges)

    assert tiled_ratio > 2.0, tiled_ratio
    assert joint_ratio < reference + 0.15, (joint_ratio, reference)


def test_same_seed_same_output():
    x0 = make_target()
    runs = []
    for _ in range(2):
        noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(9))
        runs.append(joint_denoise(noise, SIGMAS, two_grids(H, W), biased_predictor(x0, seed=3)))
    assert torch.equal(runs[0], runs[1])


def l_shaped_active():
    """An L-shaped region inside the canvas; the rest is inactive."""
    active = np.zeros((H, W), bool)
    active[:, :160] = True
    active[160:, :] = True
    return active


def test_active_mask_leaves_inactive_cells_untouched():
    from pixelmedia.windows import active_grids

    x0 = make_target()
    noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(5))
    active = l_shaped_active()
    grids = active_grids(two_grids(H, W), active)
    oracle = lambda xw, y, x, s: (xw - x0[:, y : y + xw.shape[1], x : x + xw.shape[2]]) / s  # noqa: E731
    out = joint_denoise(noise, SIGMAS, grids, oracle, active=torch.from_numpy(active))
    act = torch.from_numpy(active)
    # Active cells are fully denoised; inactive cells far from the region keep their noise
    assert torch.allclose(out[:, act], x0[:, act], atol=1e-5)
    far = ~torch.from_numpy(np.pad(active, 0))
    far[:, :160 + WIN] = False
    far[160 - WIN :, :] = False
    assert torch.equal(out[:, far], noise[:, far])


def test_active_mask_still_seamless():
    from pixelmedia.windows import active_grids

    x0 = make_target()
    noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(5))
    active = l_shaped_active()
    grids = active_grids(two_grids(H, W), active)
    joint = joint_denoise(noise, SIGMAS, grids, biased_predictor(x0), active=torch.from_numpy(active))
    edges = sorted({p for g in grids for y, x in g for p in (y, y + WIN, x, x + WIN)} - {0, H, W})
    # Measure only inside the active region (the bottom band is active across the full width)
    band = to_image(joint)[160:, :]
    ref = to_image(x0)[160:, :]
    cols = [e for e in edges if 0 < e < W]
    assert seam_ratio_lines(band, cols, []) < seam_ratio_lines(ref, cols, []) + 0.15


# --- Known-region conditioning: drawing a region next to an existing one ---

def band_mask(rows=100, ramp=8):
    """Known band along the top: 1 for rows < rows, ramping to 0 over `ramp`."""
    m = torch.zeros(H, W)
    m[:rows] = 1.0
    for k in range(ramp):
        m[rows + k] = 1.0 - (k + 1) / (ramp + 1)
    return m


def test_known_band_is_reproduced_exactly():
    # South Philly's drawn frames along the shared edge must come back
    # unchanged, so the merged map keeps South's pixels
    x0 = make_target()
    known = make_target(seed=7)  # a different, already-drawn image
    noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(5))
    mask = band_mask()
    out = joint_denoise(noise, SIGMAS, two_grids(H, W), biased_predictor(x0), known=(known, mask))
    full = mask == 1.0
    assert torch.allclose(out[:, full], known[:, full], atol=1e-6)


def test_ramp_leaves_no_hard_edge_at_the_band():
    # With an oracle model drawing x0 and a known band that is x0 + 1 (a
    # different tone), the transition spreads over the ramp: no row-to-row
    # jump bigger than one ramp step
    x0 = make_target()
    known = x0 + 1.0
    noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(5))
    oracle = lambda xw, y, x, s: (xw - x0[:, y : y + xw.shape[1], x : x + xw.shape[2]]) / s  # noqa: E731
    out = joint_denoise(noise, SIGMAS, two_grids(H, W), oracle, known=(known, band_mask(ramp=8)))
    offset = (out - x0).mean(dim=(0, 2))  # per-row tone offset
    jumps = (offset[1:] - offset[:-1]).abs()
    assert offset[:100].min() > 0.99 and offset[120:].abs().max() < 1e-4
    assert jumps.max() < 1.0 / 9 + 1e-3, float(jumps.max())


def test_no_known_region_changes_nothing():
    x0 = make_target()
    noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(9))
    a = joint_denoise(noise, SIGMAS, two_grids(H, W), biased_predictor(x0, seed=3))
    b = joint_denoise(noise, SIGMAS, two_grids(H, W), biased_predictor(x0, seed=3), known=None)
    assert torch.equal(a, b)


def test_start_none_or_noise_changes_nothing():
    x0 = make_target()
    noise = torch.randn(C, H, W, generator=torch.Generator().manual_seed(9))
    a = joint_denoise(noise, SIGMAS, two_grids(H, W), biased_predictor(x0, seed=3))
    b = joint_denoise(noise, SIGMAS, two_grids(H, W), biased_predictor(x0, seed=3), start=None)
    c = joint_denoise(noise, SIGMAS, two_grids(H, W), biased_predictor(x0, seed=3), start=noise.clone())
    assert torch.equal(a, b) and torch.equal(a, c)


def _repair(x0_cur, strip, predict, sigmas, k):
    """The repair pass as AreaSampler.joint_volume runs it: re-noise the
    finished canvas to sigmas[k] with fresh noise, then denoise the tail with
    every cell outside the strip held at x0_cur."""
    from pixelmedia.windows import active_grids

    noise2 = torch.randn(x0_cur.shape, generator=torch.Generator().manual_seed(1))
    s0 = sigmas[k]
    start = (1 - s0) * x0_cur + s0 * noise2
    fixed = (~strip).float()
    grids = active_grids(two_grids(H, W), strip.numpy())
    return joint_denoise(noise2, sigmas[k:], grids, predict, start=start, active=strip,
                         known=(x0_cur, fixed))


def test_repair_redraws_only_the_strip():
    # Region join repair (tiny.london's repair step, SDEdit-style): South's
    # cells and the new interior stay exactly as drawn
    x0_cur = make_target(seed=11)
    strip = torch.zeros(H, W, dtype=torch.bool)
    strip[150:175] = True  # 25 cells below a join at row 150
    out = _repair(x0_cur, strip, biased_predictor(make_target(), seed=4), [1.0, 0.6, 0.4, 0.2, 0.0], 1)
    assert torch.equal(out[:, ~strip], x0_cur[:, ~strip])
    assert not torch.allclose(out[:, strip], x0_cur[:, strip])


def test_repair_pulls_the_strip_toward_both_sides():
    # The new side was drawn a tone darker than the known side. In the
    # repair the model sees both, so a predictor that draws the tone of the
    # window's own surroundings (fixed cells it can see) closes part of the gap
    known_tone, new_tone = 1.0, 0.0
    x0_cur = torch.full((C, H, W), new_tone)
    x0_cur[:, :150] = known_tone
    strip = torch.zeros(H, W, dtype=torch.bool)
    strip[150:175] = True

    def context(x_win, y, x, sigma):
        win = x0_cur[:, y : y + x_win.shape[1], x : x + x_win.shape[2]]
        target = torch.full_like(x_win, float(win.mean()))  # the tone the window sees around it
        return (x_win - target) / sigma

    out = _repair(x0_cur, strip, context, [1.0, 0.6, 0.4, 0.2, 0.0], 1)
    row = out.mean(dim=(0, 2))
    # The strip takes a tone between the two sides, so the original hard
    # 1 -> 0 edge becomes two smaller steps
    assert new_tone + 0.1 < float(row[160]) < known_tone - 0.1
    jumps = (row[141:185] - row[140:184]).abs()
    assert float(jumps.max()) < 0.75 * (known_tone - new_tone)


# --- The inside layout: windows end at empty cells as they do at the canvas edge ---

CELL = WIN  # latent cells per frame side


def cell_canvas(cells):
    """(active [H, W] bool tensor, the two inside grids, the two touching grids) for a lattice cell map."""
    from pixelmedia.windows import active_grids, inside_grids

    cells = np.asarray(cells, bool)
    active = np.repeat(np.repeat(cells, CELL, axis=0), CELL, axis=1)
    regular = two_grids(*active.shape)
    return torch.from_numpy(active), inside_grids(regular, cells, CELL), active_grids(regular, active)


STAIRS = [[0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 0]]
RING = [[1, 1, 1], [1, 0, 1], [1, 1, 1]]
ALONE = [[0, 0, 0], [0, 0, 1]]
DIAGONAL = [[1, 0], [0, 1]]


def smooth_target(h, w):
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    return torch.stack([torch.sin(yy / 37 + c) * torch.cos(xx / 53 - c) for c in range(C)]) * 0.3


def context_predictor(x0):
    """Like the model, the answer for every cell hangs on the whole window:
    the oracle's velocity plus the window's own mean."""
    def predict(x_win, y, x, sigma):
        target = x0[:, y : y + x_win.shape[1], x : x + x_win.shape[2]]
        return (x_win - target) / sigma + x_win.clone().mean()

    return predict


@pytest.mark.parametrize("cells", [STAIRS, RING, ALONE, DIAGONAL])
def test_inside_constant_field_comes_back_exactly(cells):
    # Whatever the weights are at a rim, they must still share out exactly one prediction
    active, grids, _ = cell_canvas(cells)
    h, w = active.shape
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    oracle = lambda xw, y, x, s: (xw - 0.37) / s  # noqa: E731
    out = joint_denoise(noise, SIGMAS, grids, oracle, active=active, inside=True)
    assert torch.allclose(out[:, active], torch.full_like(out[:, active], 0.37), atol=1e-5)
    # ... and a cell without a frame is not written
    assert torch.equal(out[:, ~active], noise[:, ~active])


@pytest.mark.parametrize("cells", [STAIRS, RING])
def test_inside_never_reads_an_empty_cell(cells):
    # Two canvases that differ only in the empty cells (the second holds NaN there) must come out
    # the same on the frames. With the touching windows they do not: that is the fault of
    # Media's first drawing, in miniature
    active, grids, touching = cell_canvas(cells)
    h, w = active.shape
    x0 = smooth_target(h, w)
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    other = noise.clone()
    other[:, ~active] = float("nan")
    a = joint_denoise(noise, SIGMAS, grids, context_predictor(x0), active=active, inside=True)
    b = joint_denoise(other, SIGMAS, grids, context_predictor(x0), active=active, inside=True)
    assert torch.equal(a[:, active], b[:, active])
    leaked = joint_denoise(other, SIGMAS, touching, context_predictor(x0), active=active)
    assert torch.isnan(leaked[:, active]).any(), "the touching windows should read the empty cells"


def test_inside_frames_beside_empty_cells_are_drawn_as_on_a_canvas_of_their_own():
    # Every empty cell is treated as the canvas' edge: a 2 x 2 block of frames with empty cells above
    # and to its left comes out bit for bit as the same block on its own canvas. (Three cells of
    # margin, 384 latent cells, is a whole number of strides, so the block's own regular windows
    # fall on the big canvas' regular positions.)
    cells = np.zeros((5, 5), bool)
    cells[3:, 3:] = True
    active, grids, touching = cell_canvas(cells)
    off = 3 * CELL
    own = two_grids(2 * CELL, 2 * CELL)
    assert [[(y - off, x - off) for y, x in g] for g in grids] == own
    x0 = smooth_target(2 * CELL, 2 * CELL)
    noise = torch.randn(C, 5 * CELL, 5 * CELL, generator=torch.Generator().manual_seed(5))
    small = context_predictor(x0)
    big = lambda xw, y, x, s: small(xw, y - off, x - off, s)  # noqa: E731
    alone = joint_denoise(noise[:, off:, off:].clone(), SIGMAS, own, small)
    inside = joint_denoise(noise, SIGMAS, grids, big, active=active, inside=True)
    assert torch.equal(inside[:, off:, off:], alone)
    # The touching windows hang over the empty cells and read their noise
    x0_big = torch.zeros(C, 5 * CELL, 5 * CELL)
    x0_big[:, off:, off:] = x0
    before = joint_denoise(noise, SIGMAS, touching, context_predictor(x0_big), active=active)
    assert float((before[:, off:, off:] - alone).abs().max()) > 0.003  # far beyond rounding


def blend_steps(out, x0, active, biases):
    """Largest change of the drawn tone offset (out - x0) between neighbouring
    active cells, in units of the spread of the windows' own biases, as
    (down the columns, along the rows) maps."""
    spread = max(biases) - min(biases)
    off = (out - x0).mean(dim=0)
    dy = (off[1:] - off[:-1]).abs() * (active[1:] & active[:-1])
    dx = (off[:, 1:] - off[:, :-1]).abs() * (active[:, 1:] & active[:, :-1])
    return dy / spread, dx / spread


def toned_predictor(x0, seed=1):
    """biased_predictor with one tone offset for all channels a window, and
    the offsets kept for the test to read."""
    rng = np.random.default_rng(seed)
    biases = {}

    def predict(x_win, y, x, sigma):
        if (y, x) not in biases:
            biases[(y, x)] = float(rng.normal(0, 1.0))
        target = x0[:, y : y + x_win.shape[1], x : x + x_win.shape[2]] + biases[(y, x)]
        return (x_win - target) / sigma

    return predict, biases


@pytest.mark.parametrize("steps", [3, 4])  # the last step decides the tone: once grid A, once grid B
def test_inside_smooth_field_shows_no_step_at_a_rim(steps, monkeypatch):
    # A 2 x 3 block of frames with empty cells on all four sides, each window drawing its own tone.
    # The windows that end at the rim must blend like those at the canvas edge: nowhere may the
    # tone change by more than two ramps' worth (2/32 of the spread, measured 0.06) from one cell
    # to the next
    cells = np.zeros((4, 5), bool)
    cells[1:3, 1:4] = True
    active, grids, _ = cell_canvas(cells)
    h, w = active.shape
    x0 = torch.randn(C, h, w, generator=torch.Generator().manual_seed(0)) * 0.1  # as make_target
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    sigmas = [1.0 - i / steps for i in range(steps + 1)]
    predict, biases = toned_predictor(x0)
    out = joint_denoise(noise, sigmas, grids, predict, active=active, inside=True)
    dy, dx = blend_steps(out, x0, active, biases.values())
    assert float(dy.max()) < 0.075 and float(dx.max()) < 0.075, (float(dy.max()), float(dx.max()))
    # The same on the lines where windows end, as the other tests of this file measure it
    block, ref = to_image(out[:, CELL : 3 * CELL, CELL : 4 * CELL]), to_image(x0[:, CELL : 3 * CELL, CELL : 4 * CELL])
    rows = sorted({p - CELL for g in grids for y, x in g for p in (y, y + WIN)} - {0, 2 * CELL})
    cols = sorted({p - CELL for g in grids for y, x in g for p in (x, x + WIN)} - {0, 3 * CELL})
    assert seam_ratio_lines(block, cols, rows) < seam_ratio_lines(ref, cols, rows) + 0.15

    # The measure sees a step: the same run with windows that do not ramp at all
    import pixelmedia.joint_sampler as sampler

    monkeypatch.setattr(sampler, "inside_weight", lambda y, x, active, win: np.ones((win, win), np.float32))
    predict, biases = toned_predictor(x0)
    flat = joint_denoise(noise, sigmas, grids, predict, active=active, inside=True)
    dy, dx = blend_steps(flat, x0, active, biases.values())
    assert max(float(dy.max()), float(dx.max())) > 0.2


def test_inside_steps_only_at_inner_corners():
    # At an inner corner of the area (three frames round an empty cell) no window can hold the
    # corner in its middle; the windows from its two sides hand over to each other within a few
    # cells of it. Everywhere else the tone runs as smoothly as on a full canvas
    cells = np.asarray(STAIRS, bool)
    active, grids, _ = cell_canvas(cells)
    h, w = active.shape
    x0 = smooth_target(h, w)
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    near = torch.full((h, w), 1e9)
    for r in range(1, cells.shape[0]):
        for c in range(1, cells.shape[1]):
            if cells[r - 1 : r + 1, c - 1 : c + 1].sum() == 3:
                near = torch.minimum(near, torch.maximum((yy - r * CELL).abs(), (xx - c * CELL).abs()).float())
    for sigmas in (SIGMAS, SIGMAS[1:]):
        predict, biases = toned_predictor(x0)
        out = joint_denoise(noise, sigmas, grids, predict, active=active, inside=True)
        dy, dx = blend_steps(out, x0, active, biases.values())
        assert float(dy[near[1:] > 24].max()) < 0.075 and float(dx[near[:, 1:] > 24].max()) < 0.075
        assert float(dy.max()) < 0.52 and float(dx.max()) < 0.52


def test_inside_checks_the_windows_before_the_first_prediction():
    active, grids, touching = cell_canvas(STAIRS)
    h, w = active.shape
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    calls = []

    def predict(x_win, y, x, sigma):
        calls.append((y, x))
        return x_win / sigma

    with pytest.raises(RuntimeError, match="reaches over cells without a frame"):
        joint_denoise(noise, SIGMAS, touching, predict, active=active, inside=True)
    with pytest.raises(ValueError, match="needs the active mask"):
        joint_denoise(noise, SIGMAS, grids, predict, inside=True)
    assert calls == []
    joint_denoise(noise, SIGMAS, grids, predict, active=active, inside=True)
    assert len(calls) == sum(len(grids[i % 2]) for i in range(len(SIGMAS) - 1))


def test_inside_weights_follow_the_canvas_device():
    # joint_denoise builds the weights in numpy from the active mask, wherever the canvas lives:
    # on the GPU job that is CUDA; here the Mac's own GPU stands in for it
    if not torch.backends.mps.is_available():
        pytest.skip("no second device on this machine")
    active, grids, _ = cell_canvas(STAIRS)
    h, w = active.shape
    x0 = smooth_target(h, w)
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    cpu = joint_denoise(noise, SIGMAS, grids, context_predictor(x0), active=active, inside=True)
    dev = torch.device("mps")
    there = joint_denoise(noise.to(dev), SIGMAS, grids, context_predictor(x0.to(dev)), active=active.to(dev),
                          inside=True)
    assert there.device.type == "mps"
    assert torch.allclose(there.cpu()[:, active], cpu[:, active], atol=1e-4)


# --- The context layout: the frames and a ring of context cells are drawn together ---

MEDIA = ["..........", "..........", "..FFFFFF..", "..FFFFFFFF", "..FFFFFFF.", "...FFFFF..", "....FF...."]


def context_canvas(cells):
    """For a lattice cell map (rows of 0/1, or of "F" and "."): (on [H, W]
    bool tensor: frames and ring; frames [H, W]; the layout's two grids; the
    regular windows that merely touch the frames, per grid)."""
    from pixelmedia.joint_canvas import EMPTY, FRAME, context_cells, context_grids, latent_active, regular_grids
    from pixelmedia.windows import active_grids

    cells = np.array([[v in (1, "F") for v in row] for row in cells], bool)
    kind, (top, left) = context_cells(cells)
    on, frames = latent_active(kind != EMPTY, CELL), latent_active(kind == FRAME, CELL)
    literal = active_grids(regular_grids(*on.shape, top * CELL, left * CELL), frames)
    return torch.from_numpy(on), torch.from_numpy(frames), context_grids(kind, CELL, (top, left)), literal


def reading_oracle(x0):
    """The oracle's velocity, and NaN for the whole window if one cell of it is."""
    def predict(x_win, y, x, sigma):
        return (x_win - x0[:, y : y + x_win.shape[1], x : x + x_win.shape[2]]) / sigma + 0.0 * x_win.sum()

    return predict


@pytest.mark.parametrize("cells", [STAIRS, RING, ALONE, DIAGONAL, MEDIA])
def test_context_gives_the_oracles_picture_on_frames_and_ring(cells):
    # NaN in every empty cell: one window over one of them would turn what it covers NaN
    on, frames, grids, _ = context_canvas(cells)
    h, w = on.shape
    x0 = smooth_target(h, w)
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    noise[:, ~on] = float("nan")
    out = joint_denoise(noise, SIGMAS, grids, reading_oracle(x0), active=on, inside=True)
    assert torch.allclose(out[:, on], x0[:, on], atol=1e-5), "frames and ring: the oracle's picture"
    assert torch.isnan(out[:, ~on]).all(), "an empty cell is not written"
    # Whatever the weights are at the ring's own rim, they share out exactly one prediction
    flat = joint_denoise(torch.nan_to_num(noise), SIGMAS, grids, lambda xw, y, x, s: (xw - 0.37) / s, active=on,
                         inside=True)
    assert torch.allclose(flat[:, on], torch.full_like(flat[:, on], 0.37), atol=1e-5)


@pytest.mark.parametrize("cells", [STAIRS, DIAGONAL, MEDIA])
def test_context_ring_left_to_touching_windows_is_off_the_oracle(cells):
    # The idea taken literally: mirrored cells under regular windows that merely touch the frames. The
    # windows read ring cells that only one grid covers. Those the first grid alone covers are never
    # moved by the last step and stay 0.375 noise at the end: at every step they are at another noise
    # level than the model is told, in windows that also hold frames. The layout's own grids leave none
    on, frames, grids, literal = context_canvas(cells)
    h, w = on.shape
    x0 = smooth_target(h, w)
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    noise[:, ~on] = float("nan")
    out = joint_denoise(noise, SIGMAS, literal, reading_oracle(x0), active=frames)
    covered = []
    for g in literal:
        cover = torch.zeros(h, w, dtype=torch.bool)
        for y, x in g:
            cover[y : y + WIN, x : x + WIN] = True
        covered.append(cover)
    ring = on & ~frames
    first_only, second_only = ring & covered[0] & ~covered[1], ring & covered[1] & ~covered[0]
    assert first_only.any() and second_only.any()
    assert not torch.isnan(out[:, on]).any(), "a regular window that touches a frame stays on frames and ring"
    # (a cell could lie on the picture by chance of its noise: nearly all, not all)
    off = (out - x0).abs().amax(dim=0) > 1e-3
    assert float(off[first_only].float().mean()) > 0.999, "stepped by the first grid only: not on the oracle's picture"
    # what such a cell holds: the noise share the first grid's two steps left it, 1 -> 0.75 and 0.5 -> 0.25
    assert torch.allclose(out[:, first_only], 0.375 * noise[:, first_only] + 0.625 * x0[:, first_only], atol=1e-5)
    read_by_one_grid = float((first_only | second_only).sum() / (ring & (covered[0] | covered[1])).sum())
    assert read_by_one_grid > 0.3, read_by_one_grid
    # ... and the layout's grids: each of the two covers the frames and the whole ring, and nothing else
    for g in grids:
        cover = torch.zeros(h, w, dtype=torch.bool)
        for y, x in g:
            cover[y : y + WIN, x : x + WIN] = True
        assert torch.equal(cover, on)


def test_context_media_ring_read_by_one_grid_is_nearly_half():
    # Media's number for the literal idea (design-context, D1): of the ring's latent cells that the
    # frame-touching windows read, 47.8 % are covered by one grid only
    on, frames, _, literal = context_canvas(MEDIA)
    cover = []
    for g in literal:
        c = torch.zeros(on.shape, dtype=torch.bool)
        for y, x in g:
            c[y : y + WIN, x : x + WIN] = True
        cover.append(c)
    ring = on & ~frames
    read, one = ring & (cover[0] | cover[1]), ring & (cover[0] ^ cover[1])
    assert [len(g) for g in literal] == [69, 78]
    assert (int(read.sum()), int(one.sum())) == (369408, 176640)


@pytest.mark.parametrize("cells", [STAIRS, RING, MEDIA])
def test_context_never_reads_an_empty_cell(cells):
    # As for "inside": two canvases that differ only in the empty cells come out the same on frames and
    # ring, with a model whose answer for every cell hangs on its whole window
    on, _, grids, _ = context_canvas(cells)
    h, w = on.shape
    x0 = smooth_target(h, w)
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    other = noise.clone()
    other[:, ~on] = float("nan")
    sigmas = SIGMAS if len(cells) < 7 else SIGMAS[2:]  # Media's canvas: two steps are enough to read a cell
    a = joint_denoise(noise, sigmas, grids, context_predictor(x0), active=on, inside=True)
    b = joint_denoise(other, sigmas, grids, context_predictor(x0), active=on, inside=True)
    assert torch.equal(a[:, on], b[:, on]) and torch.equal(a[:, ~on], noise[:, ~on])


def test_context_frames_blend_as_in_the_middle_of_a_map():
    # A 2 x 3 block of frames, each window drawing its own tone. With the ring every window over the
    # block is a regular one with all its ramps, so on the frames, their rim included, the tone changes
    # from cell to cell by no more than one regular ramp's worth (1/32 of the spread of the windows'
    # tones; measured 0.024)
    cells = np.zeros((4, 5), bool)
    cells[1:3, 1:4] = True
    on, frames, grids, _ = context_canvas(cells)
    h, w = on.shape
    x0 = torch.randn(C, h, w, generator=torch.Generator().manual_seed(0)) * 0.1
    noise = torch.randn(C, h, w, generator=torch.Generator().manual_seed(5))
    for steps in (3, 4):
        sigmas = [1.0 - i / steps for i in range(steps + 1)]
        predict, biases = toned_predictor(x0)
        out = joint_denoise(noise, sigmas, grids, predict, active=on, inside=True)
        dy, dx = blend_steps(out, x0, frames, biases.values())
        assert float(dy.max()) < 1 / 32 and float(dx.max()) < 1 / 32, (float(dy.max()), float(dx.max()))
