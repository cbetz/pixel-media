"""pixelmedia.browser_render: a scene the page cannot load fails at once.

The page throws while it builds a scene it cannot draw (no scene file, a
ground texture over the GPU's limit or cut short on disk, a prism it cannot
extrude), and it will never report itself ready after that. The renderer
used to wait out its whole five-minute limit before saying so; it now gives
up as soon as the page has thrown. Needs playwright's Chromium, like the
other render tests.
"""

import json
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pixelmedia import browser_render
from pixelmedia.projection import REPO_ROOT, IsoCamera

pytest.importorskip("playwright.sync_api")


def test_a_scene_that_cannot_load_fails_at_once():
    started = time.monotonic()
    with pytest.raises(SystemExit) as failure:
        with browser_render.Renderer("output/_no_such_scene_for_the_test.json", 64):
            pass
    assert "scene failed to load" in str(failure.value)
    # the page's own error is reported, and long before the time limit
    assert str(failure.value).rstrip("]").strip() != "scene failed to load: ["
    assert time.monotonic() - started < browser_render.LOAD_TIMEOUT_S / 5


def test_a_page_that_is_never_ready_stops_at_the_time_limit(monkeypatch, tmp_path):
    # A page that throws nothing and never sets sceneReady: the limit still ends the wait
    from pixelmedia.projection import REPO_ROOT

    page = REPO_ROOT / "output" / f"_test_never_ready_{tmp_path.name}.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text("<!doctype html><title>never ready</title>")
    monkeypatch.setattr(browser_render, "LOAD_TIMEOUT_S", 2.0)
    monkeypatch.setattr(browser_render, "LOAD_POLL_MS", 250)
    started = time.monotonic()
    try:
        with pytest.raises(SystemExit) as failure:
            with browser_render.Renderer("x.json", 64, page=page.relative_to(REPO_ROOT).as_posix()):
                pass
    finally:
        page.unlink(missing_ok=True)
    assert "scene failed to load" in str(failure.value)
    assert 1.5 < time.monotonic() - started < 30


# ---------------------------------------------------------------- a ground texture that is not whole

SIZE = 128
CAM = IsoCamera(54.0, 45.0, 0.293)


@pytest.fixture
def stage():
    """A folder of this test's own under output/ (the renderer serves the repository), removed afterwards, with
    a checked ground picture in memory and a function that writes a scene around a texture file."""
    (REPO_ROOT / "output").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="_test_texture_", dir=REPO_ROOT / "output"))
    yy, xx = np.mgrid[0:512, 0:512]
    picture = np.stack([(xx // 32 % 2) * 120 + 60, (yy // 32 % 2) * 120 + 60, np.full_like(xx, 90)],
                       axis=2).astype(np.uint8)
    sx, sy = CAM.world_to_screen(0.0, 0.0, 0.0)
    x0, y0 = int(round(float(sx) - SIZE / 2)), int(round(float(sy) - SIZE / 2))
    frame = {"name": "f", "col": 0, "row": 0, "left": x0 * 0.293, "right": (x0 + SIZE) * 0.293,
             "top": -y0 * 0.293, "bottom": -(y0 + SIZE) * 0.293}

    def scene(texture: Path, half_m: float = 60.0) -> str:
        """Write a scene whose ground (2 x half_m across) wears `texture`; its path as the renderer wants it."""
        rel = texture.relative_to(REPO_ROOT).as_posix()
        data = {"name": "t", "camera": CAM.three_js_params(3000.0), "meters_per_pixel": 0.293, "frame_px": SIZE,
                "frames": [frame], "trees": [],
                "ground": {"image": rel, "extent_m": [-half_m, -half_m, half_m, half_m],
                           "uv_poly": {"u": [0.5 / half_m, 0, 0.5, 0, 0, 0], "v": [0, 0.5 / half_m, 0.5, 0, 0, 0]}},
                "buildings": [{"id": "1-0", "h": 4.0, "color": [150, 82, 62],
                               "polys": [[[[-4, -4], [4, -4], [4, 4], [-4, 4]]]]}]}
        path = texture.with_suffix(".json")
        path.write_text(json.dumps(data))
        return path.relative_to(REPO_ROOT).as_posix()

    yield SimpleNamespace(root=root, picture=picture, scene=scene)
    shutil.rmtree(root, ignore_errors=True)


@pytest.mark.parametrize("fmt, suffix, options", [("JPEG", ".jpg", {"quality": 92}), ("PNG", ".png", {})])
def test_a_ground_texture_cut_short_fails_instead_of_rendering_black(stage, fmt, suffix, options):
    # A build killed while it wrote the texture used to leave half a file under the real name. The page loaded
    # it without an error (the image's load event fires, and image.decode() resolves), its pixels never
    # reached the GPU, and the ground and every roof were drawn black: 98.9 % of the review's frame
    whole = stage.root / f"whole{suffix}"
    Image.fromarray(stage.picture).save(whole, format=fmt, **options)
    with browser_render.Renderer(stage.scene(whole), SIZE) as r:
        frame = np.asarray(r.frame(0)).astype(int)
        mask = np.asarray(r.frame(0, "mask"))
    assert (frame.max(axis=2) > 40).mean() > 0.99 and (mask > 127).any()  # the picture, not black
    data = whole.read_bytes()
    for share in (0.5, 0.97):
        cut = stage.root / f"cut_{int(share * 100)}{suffix}"
        cut.write_bytes(data[:int(len(data) * share)])
        started = time.monotonic()
        with pytest.raises(SystemExit) as failure:
            with browser_render.Renderer(stage.scene(cut), SIZE):
                pass
        assert "ground texture" in str(failure.value) and cut.name in str(failure.value)
        assert time.monotonic() - started < browser_render.LOAD_TIMEOUT_S / 5


def test_fill_grey_and_background_come_out_of_the_renderer_as_the_frame_check_counts_them(stage):
    # frame_shares looks for the photo's fill grey and the renderer's background within one level. Through the
    # real renderer: a texture that is nothing but fill grey (as a JPEG, like the build's), on ground that
    # covers only the middle of the frame, so that the background shows around it
    grey = stage.root / "grey.jpg"
    Image.new("RGB", (512, 512), browser_render.FILL_RGB).save(grey, quality=92)
    with browser_render.Renderer(stage.scene(grey, half_m=9.0), SIZE) as r:
        frame = r.frame(0)
    shares = browser_render.frame_shares(frame)
    # 18 m of ground across a frame 37.5 m wide, seen at 45 degrees: about 16 % of the frame, less the box on it
    assert 0.10 < shares["fill"] < 0.17 and shares["background"] > 0.80 and shares["black"] == 0.0
    assert shares["fill"] + shares["background"] > 0.95
    faults = browser_render.frame_faults(frame, browser_render.FRAME_LIMITS)
    assert len(faults) == 2 and "background" in faults[0] and "fill grey" in faults[1]
    # the checked picture of the other tests holds neither
    whole = stage.root / "whole.jpg"
    Image.fromarray(stage.picture).save(whole, quality=92)
    with browser_render.Renderer(stage.scene(whole), SIZE) as r:
        assert browser_render.frame_faults(r.frame(0), browser_render.FRAME_LIMITS) == []


# ---------------------------------------------------------------- the tint of a tree ball


def _tree_frames(stage, name, trees, tint):
    """The colour frame of the stage's scene with `trees` on it; tint: the scene's "tree_tint" or None."""
    texture = stage.root / "whole.jpg"
    if not texture.exists():
        Image.fromarray(stage.picture).save(texture, quality=92)
    data = json.loads((REPO_ROOT / stage.scene(texture)).read_text())
    data["trees"] = trees
    data["buildings"] = []
    if tint is not None:
        data["tree_tint"] = tint
    path = stage.root / f"{name}.json"
    path.write_text(json.dumps(data))
    with browser_render.Renderer(path.relative_to(REPO_ROOT).as_posix(), SIZE) as r:
        return np.asarray(r.frame(0)).astype(int)


def _ball_box(tree, margin=3):
    """The frame's pixels a tree ball can touch: (c0, r0, c1, r1), `margin` px around its outline."""
    e, n, r = tree
    sx, sy = CAM.world_to_screen(0.0, 0.0, 0.0)
    x0, y0 = int(round(float(sx) - SIZE / 2)), int(round(float(sy) - SIZE / 2))
    cx, cy = CAM.world_to_screen(e, n, 1.5 + r * 1.1)  # the ball's centre, as render.js places it
    reach = r / 0.293 + margin
    return (int(float(cx) - x0 - reach), int(float(cy) - y0 - reach), int(float(cx) - x0 + reach) + 1,
            int(float(cy) - y0 + reach) + 1)


def test_a_tree_balls_tint_follows_its_position_when_the_scene_asks(stage):
    # R-facades-trees-11. The tints came from one seeded sequence in list order: every ball listed after a
    # dropped one changed colour (4,031 of Media's 18,928 with one rule's change), and a comparison of frames
    # before and after lit up wherever a later tree stood. With "tree_tint": "position" in the scene a ball's
    # tint is made from its own place: dropping one tree recolours no other
    trees = [[float(e), float(n), 1.6] for n in (-12.0, -4.0, 4.0, 12.0) for e in (-12.0, -4.0, 4.0, 12.0)]
    dropped = 5
    fewer = trees[:dropped] + trees[dropped + 1:]
    c0, r0, c1, r1 = _ball_box(trees[dropped])

    def changed(a, b):
        """(pixels that differ inside the dropped ball's box, pixels that differ anywhere else)."""
        differ = (a != b).any(axis=2)
        inside = int(differ[max(r0, 0):r1, max(c0, 0):c1].sum())
        return inside, int(differ.sum()) - inside

    by_place = _tree_frames(stage, "all_by_place", trees, "position")
    inside, elsewhere = changed(by_place, _tree_frames(stage, "fewer_by_place", fewer, "position"))
    assert inside > 50 and elsewhere == 0
    # the balls are tinted, and not all alike: 16 balls, more than 8 tints at their centres
    centres = []
    for tree in trees:
        a, b, c, d = _ball_box(tree, margin=0)
        centres.append(tuple(by_place[(b + d) // 2, (a + c) // 2]))
    assert len(set(centres)) > 8 and all(g > r and g > b for r, g, b in centres)  # greens
    # the same place, the same tint, wherever the ball stands in the list
    again = _tree_frames(stage, "reversed_by_place", trees[::-1], "position")
    assert np.array_equal(again, by_place)
    # without the key the page draws as it always did: tints in list order, so the balls after the dropped one
    # change colour with it
    in_order = _tree_frames(stage, "all_in_order", trees, None)
    inside, elsewhere = changed(in_order, _tree_frames(stage, "fewer_in_order", fewer, None))
    assert inside > 50 and elsewhere > 500
    assert not np.array_equal(in_order, by_place)
    assert np.array_equal(_tree_frames(stage, "all_in_order_named", trees, "order"), in_order)
