"""Headless smoke test of the procedural façade shader (render/render.js)."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from pixelmedia.browser_render import Renderer
from pixelmedia.facades import compact, facade_spec
from pixelmedia.projection import REPO_ROOT, IsoCamera, load_config

SIZE = 256
GRAY = (128, 128, 128)


@pytest.fixture(scope="module")
def scenes(request):
    """Two scenes of one 20 x 20 x 30 m building on a flat gray aerial:
    with and without a façade. Written under output/, because the renderer
    serves the repo, in a folder of this run's own (output/_test_render_*),
    which is the only thing removed afterwards: two test runs at the same
    time used to share one folder and delete each other's scenes."""
    from shapely.geometry import box

    (REPO_ROOT / "output").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="_test_render_", dir=REPO_ROOT / "output"))
    request.addfinalizer(lambda: shutil.rmtree(root, ignore_errors=True))  # also when the setup below fails
    rel = _rel(root)
    Image.new("RGB", (64, 64), GRAY).save(root / "ground.png")
    cfg = load_config("oldcity")
    cam = IsoCamera.from_config(cfg)
    sx, sy = cam.world_to_screen(np.array([0.0]), np.array([0.0]), 15.0)
    mpp = cfg["camera"]["meters_per_pixel"]
    half = SIZE / 2
    frame = {"name": "f", "col": 0, "row": 0,
             "left": (float(sx[0]) - half) * mpp, "right": (float(sx[0]) + half) * mpp,
             "top": -(float(sy[0]) - half) * mpp, "bottom": -(float(sy[0]) + half) * mpp}
    base = json.loads((REPO_ROOT / "data" / "processed" / "oldcity_scene.json").read_text())
    ring = [[-10, -10], [10, -10], [10, 10], [-10, 10]]
    building = {"id": 1, "h": 30.0, "color": [150, 140, 130], "polys": [[ring]]}
    spec = facade_spec({"building_code_description": "APT 2-4 UNITS 5 STY MASON",
                        "building_code_description_new": "ROW MIXED-COM/RES", "number_stories": 8}, 30.0,
                       box(-10, -10, 10, 10), 1)
    scene = {"name": "t", "camera": base["camera"], "meters_per_pixel": mpp, "frame_px": SIZE, "frames": [frame],
             "ground": {"image": f"{rel}/ground.png", "extent_m": [-100, -100, 100, 100],
                        "uv_poly": {"u": [0.005, 0, 0.5, 0, 0, 0], "v": [0, 0.005, 0.5, 0, 0, 0]}},
             "trees": []}
    (root / "plain.json").write_text(json.dumps({**scene, "buildings": [building]}))
    (root / "facade.json").write_text(json.dumps({**scene, "buildings": [{**building, "facade": compact(spec)}]}))
    # The renderer as it was before façades, for the no-facade comparison
    old = root / "old"
    old.mkdir()
    (old / "render.js").write_text(subprocess.run(["git", "show", "HEAD:render/render.js"], cwd=REPO_ROOT,
                                                  capture_output=True, text=True, check=True).stdout)
    shutil.copy(REPO_ROOT / "render" / "index.html", old / "index.html")
    (old / "vendor").symlink_to(REPO_ROOT / "render" / "vendor")
    return root


def _rel(root):
    """The run's folder as the renderer's server sees it: relative to the repo."""
    return root.relative_to(REPO_ROOT).as_posix()


def _render(scene_rel, mode="color", page="render/index.html"):
    with Renderer(scene_rel, SIZE, page=page) as r:
        return np.asarray(r.frame(0, mode)).astype(int)


def test_windows_on_walls_not_roofs_and_masks_unchanged(scenes):
    rel = _rel(scenes)
    plain = _render(f"{rel}/plain.json")
    fac = _render(f"{rel}/facade.json")
    gray = np.array(GRAY)
    walls = np.abs(plain - gray).max(axis=2) > 6  # walls are the only non-aerial surfaces
    diff = np.abs(fac - plain).max(axis=2) > 6
    assert walls.sum() > 2000
    # Antialiased wall edges blend into the ground, so allow 2 px around the walls
    near = np.asarray(Image.fromarray(walls.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0
    assert not (diff & ~near).any(), "roofs and ground are untouched"
    # Two tones on the walls: brick and windows (darker)
    lum = fac[walls].mean(axis=1)
    dark = lum < np.median(lum) - 25
    assert 0.05 < dark.mean() < 0.6, dark.mean()
    assert np.array_equal(_render(f"{rel}/plain.json", "mask"),
                          _render(f"{rel}/facade.json", "mask"))


def test_no_facade_data_renders_exactly_as_before(scenes):
    rel = _rel(scenes)
    now = _render(f"{rel}/plain.json")
    before = _render(f"{rel}/plain.json", page=f"{rel}/old/index.html")
    assert np.array_equal(now, before)


def test_porch_band_only_on_street_facing_walls(scenes):
    # Paint only: the porch (roof band, shadowed recess, posts) goes on the
    # walls facing the street (facade "d"). Of four directions, two point at
    # walls the camera sees and change the image; two point at hidden walls
    # and leave it identical to the same building without a porch
    from shapely.geometry import box

    root, rel = scenes, _rel(scenes)
    scene = json.loads((root / "plain.json").read_text())
    rec = {"building_code_description": "ROW 2 STY MASONRY", "building_code_description_new": "ROW PORCH FRONT",
           "number_stories": 2}
    spec = facade_spec(rec, 8.0, box(-10, -10, 10, 10), 1)
    b0 = {**scene["buildings"][0], "h": 8.0}
    no_porch = {**compact(spec), "b": compact(spec)["b"] & ~2}
    (root / "noporch.json").write_text(json.dumps({**scene, "buildings": [{**b0, "facade": no_porch}]}))
    base = _render(f"{rel}/noporch.json")
    changed = []
    for d in ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]):
        f = {**compact(spec), "d": d + [0.0, 0.0]}
        (root / "porch.json").write_text(json.dumps({**scene, "buildings": [{**b0, "facade": f}]}))
        changed.append(int((np.abs(_render(f"{rel}/porch.json") - base).max(axis=2) > 6).sum()))
    assert sorted(c > 50 for c in changed) == [False, False, True, True], changed
    assert sorted(changed)[:2] == [0, 0], changed


# --- two floor heights per prism (facade "f0", "fu": pixelmedia.facade_attrs.scene_fields) ----------
#
# A box with one wall square to the camera, drawn at 16 px to the meter: on that wall a height above
# the ground is an image row, so what the shader paints at a height can be read off the picture.

WALL, GLASS = [200, 80, 60], [40, 60, 200]


def _front_wall(root, name, facade, top, page="render/index.html"):
    """The render of a 12 x 8 m box `top` m high whose long wall faces the camera squarely, in the wall
    color WALL with `facade` (None: a plain wall), on the fixture's gray ground."""
    cam = IsoCamera.from_config(load_config("oldcity"))
    forward, right, up = cam.basis
    away = np.array([forward[0], forward[1]]) / np.hypot(forward[0], forward[1])   # horizontal, away from the camera
    along = right[:2]
    ring = [[float(v) for v in a * along + b * away] for a, b in ((-6, -4), (6, -4), (6, 4), (-6, 4))]
    mid = np.array([*(-4 * away), top / 2])            # the middle of the wall that faces the camera
    x, y, half = float(mid @ right), float(mid @ up), 8.0
    scene = json.loads((root / "plain.json").read_text())
    scene["frames"] = [{"name": "f", "col": 0, "row": 0, "left": x - half, "right": x + half, "top": y + half,
                        "bottom": y - half}]
    building = {"id": 1, "h": top, "color": WALL, "polys": [[ring]]}
    if facade is not None:
        building["facade"] = facade
    scene["buildings"] = [building]
    (root / f"{name}.json").write_text(json.dumps(scene))
    return _render(f"{_rel(root)}/{name}.json", page=page)


def _wall_rows(root, top):
    """(first row, last row, first column, last column) of the camera-facing wall in a _front_wall
    picture, its edge rows and columns left out, and a function from a height in meters to its row."""
    bare = _front_wall(root, "bare", None, top)
    wall = np.abs(bare - np.array(GRAY)).max(axis=2) > 6
    rows, cols = np.nonzero(wall.any(axis=1))[0], np.nonzero(wall.any(axis=0))[0]
    r0, r1 = int(rows[0]), int(rows[-1])
    assert r1 - r0 > 50 and cols[-1] - cols[0] > 150, "the wall fills the frame: 16 px to the meter, 11 px a meter up"

    def row(height_m):
        """The row whose center lies nearest to that height on the wall (its foot is the bottom of row r1)."""
        return int(round(r1 + 0.5 - height_m / top * (r1 - r0 + 1)))

    return r0 + 1, r1 - 1, int(cols[0]) + 2, int(cols[-1]) - 2, row


def test_two_floor_heights_put_the_band_on_its_line_under_whole_rows(scenes):
    # R-facades-trees-04. A wing of 5.0 m on a house whose floors are 3.4 m: with the record's floor height
    # the porch is on the building's line and the second row of windows (4.42 to 5.95 m) is cut by the
    # wing's top. Such a facade carries two heights: the ground floor "f0" (3.4 m: the band's line) and the
    # floors above it "fu" (1.7 m: one whole row from 3.91 to 4.675 m). The picture is then, below the line,
    # that of floors of f0, and above it that of floors of fu (f0 is two of them here, so one floor height
    # of 1.7 m paints the same rows above the line)
    f0, fu, top = 3.4, 1.7, 5.0
    one = {"s": 7, "w": WALL, "g": GLASS, "p": 3.0, "b": 2}          # a porch on every wall (no "d")
    two = _front_wall(scenes, "two", {**one, "f": f0, "f0": f0, "fu": fu}, top)
    line = _front_wall(scenes, "line", {**one, "f": f0}, top)
    rows = _front_wall(scenes, "rows", {**one, "f": fu}, top)
    r0, r1, c0, c1, row = _wall_rows(scenes, top)
    # read off the picture itself: glass (the window color) up the wall
    def glass(img, low, high):
        """Where the wall shows the window color (blue over red) between two heights."""
        part = img[row(high):row(low) + 1, c0:c1]
        return part[..., 2] > part[..., 0] + 20

    assert glass(two, 4.0, 4.6).any(), "the row of the floor above the band"
    assert not glass(two, 4.75, 4.95).any(), "and wall above it: the row is whole under the wall's top"
    assert glass(line, 4.75, 4.95).any(), "(one floor height runs the row into the top: the cut row)"
    assert not glass(two, 3.45, 3.85).any() and not glass(two, 2.5, 3.3).any(), \
        "the porch roof on its line, no pane in it"
    assert glass(rows, 2.5, 3.3).any(), "(floors of fu alone would put a row of windows there)"
    # and pixel for pixel: every row of the wall is the picture of floors of fu, or below them that of
    # the ground floor f0, and the two meet on the line of f0
    like_rows = [bool((two[r, c0:c1] == rows[r, c0:c1]).all()) for r in range(r0, r1 + 1)]
    like_line = [bool((two[r, c0:c1] == line[r, c0:c1]).all()) for r in range(r0, r1 + 1)]
    splits = [k for k in range(len(like_line) + 1) if all(like_rows[:k]) and all(like_line[k:])]
    assert splits, "every row of the wall is painted with floors of fu or with the ground floor f0"
    at = min((r0 + k for k in splits), key=lambda r: abs(r - row(f0)))
    assert abs(at - row(f0)) <= 2, f"the two meet on the line of f0: row {at}, expected {row(f0)}"
    assert not all(like_line) and not all(like_rows), "which is another picture than either floor height alone gives"
    # where the two heights are given they are what is painted, whatever "f" says (with "band_line":
    # "rows" it is another height than f0: the one a renderer of one floor height would use)
    assert np.array_equal(_front_wall(scenes, "other", {**one, "f": 2.85, "f0": f0, "fu": fu}, top), two)
    # the mask is what it was
    assert np.array_equal(_render(f"{_rel(scenes)}/two.json", "mask"), _render(f"{_rel(scenes)}/line.json", "mask"))


def test_a_facade_without_two_heights_renders_exactly_as_before(scenes):
    # Paint only, and only where a facade asks for it: every scene written before the two heights, and
    # every prism that carries one floor height, is drawn pixel for pixel as the committed renderer draws it
    rel, old = _rel(scenes), f"{_rel(scenes)}/old/index.html"
    assert np.array_equal(_render(f"{rel}/facade.json"), _render(f"{rel}/facade.json", page=old))
    one = {"s": 7, "w": WALL, "g": GLASS, "p": 3.0, "b": 2}
    for name, facade in (("line", {**one, "f": 3.4}), ("rows", {**one, "f": 1.7}), ("deck", {**one, "f": 3.0, "b": 8}),
                         ("shop", {**one, "f": 4.2, "b": 5, "d": [-1.0, 0.0, 0.0, 0.0]})):
        now, before = _front_wall(scenes, name, facade, 5.0), _front_wall(scenes, name, facade, 5.0, page=old)
        assert np.array_equal(now, before), name
    # two heights are read only where both are given: a facade with a ground floor and no height for
    # the floors above it (or the other way round, or zeros) is a facade of one floor height, "f"
    line = _front_wall(scenes, "line", {**one, "f": 3.4}, 5.0)
    for name, more in (("zero", {"f0": 0, "fu": 1.7}), ("none", {"f0": None, "fu": None}), ("alone", {"f0": 3.4}),
                       ("flat", {"f0": 3.4, "fu": 0}), ("above", {"fu": 1.7})):
        assert np.array_equal(_front_wall(scenes, name, {**one, "f": 3.4, **more}, 5.0), line), name
