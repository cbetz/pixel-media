"""Roof tiers whose sides are drawn as roof (render/render.js, scene key
"sides": "roof"; scripts/05_build_scene.py writes it with "roof_tier_sides":
"photo").

A pitched roof is a stack of thin prisms. Lit like walls, their sides come
out lighter or darker than the photo on their tops and the roof is striped
tier by tier. With the key a tier's sides wear what its top wears, unlit:
the photo at their plan position, or the flat roof color. Through the real
renderer in headless Chromium, on a photo of two flat colors, so every
pixel has a known answer. Paint only: the mask must not change.
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pixelmedia.projection import REPO_ROOT, IsoCamera

pytest.importorskip("playwright.sync_api")

SIZE = 256
MPP = 0.293
WEST, EAST = (210, 180, 60), (60, 110, 200)  # the photo: west of east = 0 and east of it
WALL = (150, 140, 130)
TIER = (220, 30, 30)  # the tier's own "color": a red neither the photo nor the walls have
FLAT = (30, 200, 90)
CAM = IsoCamera(54.0, 45.0, MPP)
BODY = [[-10, -10], [10, -10], [10, 10], [-10, 10]]
INNER = [[-8, -8], [8, -8], [8, 8], [-8, 8]]


def _frame():
    sx, sy = CAM.world_to_screen(0.0, 0.0, 5.0)
    x0, y0 = int(round(float(sx) - SIZE / 2)), int(round(float(sy) - SIZE / 2))
    return x0, y0, {"name": "f", "col": 0, "row": 0, "left": x0 * MPP, "right": (x0 + SIZE) * MPP,
                    "top": -y0 * MPP, "bottom": -(y0 + SIZE) * MPP}


def _at(image, east, north, height):
    """Median color of the 3 x 3 pixels around a point of the scene."""
    x0, y0, _ = _frame()
    sx, sy = CAM.world_to_screen(east, north, height)
    c, r = int(float(sx) - x0), int(float(sy) - y0)
    return np.median(image[r - 1:r + 2, c - 1:c + 2].reshape(-1, 3), axis=0)


@pytest.fixture(scope="module")
def renders(request):
    """{name: (color image, mask image)} of a 20 m box with one roof tier on it, on a two-color photo: the tier
    lit as before ("lit"), with roof sides ("photo"), and both again with a flat roof color."""
    from pixelmedia.browser_render import Renderer

    (REPO_ROOT / "output").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="_test_render_sides_", dir=REPO_ROOT / "output"))
    request.addfinalizer(lambda: shutil.rmtree(root, ignore_errors=True))
    rel = root.relative_to(REPO_ROOT).as_posix()
    photo = np.zeros((256, 256, 3), np.uint8)
    photo[:, :128], photo[:, 128:] = WEST, EAST
    Image.fromarray(photo).save(root / "ground.png")
    _, _, frame = _frame()
    scene = {"name": "t", "camera": CAM.three_js_params(3000.0), "meters_per_pixel": MPP, "frame_px": SIZE,
             "frames": [frame], "trees": [],
             "ground": {"image": f"{rel}/ground.png", "extent_m": [-100, -100, 100, 100],
                        "uv_poly": {"u": [0.005, 0, 0.5, 0, 0, 0], "v": [0, 0.005, 0.5, 0, 0, 0]}}}
    body = {"id": "1-0", "h": 4.0, "color": list(WALL), "polys": [[BODY]]}
    tier = {"id": "1-1", "h": 8.0, "z0": 4.0, "color": list(TIER), "polys": [[INNER]]}
    variants = {"lit": tier, "photo": {**tier, "sides": "roof"}, "flat_lit": {**tier, "roof_rgb": list(FLAT)},
                "flat_photo": {**tier, "roof_rgb": list(FLAT), "sides": "roof"}}
    out = {}
    for name, part in variants.items():
        (root / f"{name}.json").write_text(json.dumps({**scene, "buildings": [body, part]}))
        with Renderer(f"{rel}/{name}.json", SIZE) as r:
            out[name] = (np.asarray(r.frame(0, "color")).astype(int), np.asarray(r.frame(0, "mask")).astype(int))
    return out


def _close(color, want, tol=8):
    return bool(np.abs(np.asarray(color) - np.asarray(want)).max() <= tol)


def test_lit_sides_take_the_tiers_color_as_before(renders):
    image, _ = renders["lit"]
    south, west = _at(image, -5.0, -8.0, 6.0), _at(image, -8.0, 0.0, 6.0)
    for side in (south, west):  # a lit red, not the photo
        assert side[0] > side[1] + 40 and side[0] > side[2] + 40
    assert not _close(south, west), "the two walls a frame shows are lit differently"
    assert _close(_at(image, -3.0, 0.0, 8.0), WEST) and _close(_at(image, 3.0, 0.0, 8.0), EAST)  # the top: the photo


def test_roof_sides_wear_the_photo_at_their_own_place(renders):
    image, _ = renders["photo"]
    # the south side runs across the photo's two colors and shows each where it stands; the west side is all west
    assert _close(_at(image, -5.0, -8.0, 6.0), WEST) and _close(_at(image, 5.0, -8.0, 6.0), EAST)
    assert _close(_at(image, -8.0, 0.0, 6.0), WEST) and _close(_at(image, -8.0, 5.0, 5.0), WEST)
    # and nothing of the tier is lit: no red anywhere
    red = (image[..., 0] > image[..., 1] + 40) & (image[..., 0] > image[..., 2] + 40)
    assert not red.any()
    assert renders["lit"][0][..., 0].max() > 150 and ((renders["lit"][0][..., 0] > renders["lit"][0][..., 1] + 40)
                                                    & (renders["lit"][0][..., 0] > renders["lit"][0][..., 2] + 40)).any()


def test_the_walls_under_the_tier_are_lit_either_way(renders):
    for east, north in ((0.0, -10.0), (-10.0, 0.0)):  # the body's south and west walls
        a, b = _at(renders["lit"][0], east, north, 2.0), _at(renders["photo"][0], east, north, 2.0)
        assert _close(a, b, 1) and not _close(a, WEST) and not _close(a, EAST)


def test_roof_sides_with_a_flat_roof_color_are_that_color(renders):
    lit, photo = renders["flat_lit"][0], renders["flat_photo"][0]
    for point in ((-5.0, -8.0, 6.0), (5.0, -8.0, 6.0), (-8.0, 0.0, 6.0), (0.0, 0.0, 8.0)):
        assert _close(_at(photo, *point), FLAT, 3)
    assert _close(_at(lit, 0.0, 0.0, 8.0), FLAT, 3)  # the top is flat either way
    assert not _close(_at(lit, -5.0, -8.0, 6.0), FLAT, 20)  # lit sides are the tier's lit color


def test_the_mask_is_the_same_with_and_without_roof_sides(renders):
    assert np.array_equal(renders["lit"][1], renders["photo"][1])
    assert np.array_equal(renders["lit"][1], renders["flat_photo"][1])
    assert (renders["lit"][1] > 127).any()
