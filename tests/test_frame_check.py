"""What a colour frame must not show (pixelmedia.browser_render.frame_shares, frame_limits, frame_faults)
and the stop scripts/06_render.py makes of it.

No gate looked at a colour frame: the alignment check reads masks, which need no ground texture. A texture
that never reached the GPU gave 28 frames of black ground and black roofs and a passing run. With the config
key "frame_check" the render script now stops at the first colour frame with more than 1 % of its pixels in
a patch of black, of the renderer's background or of the photo's fill grey. Without the key frames are not
checked, as before. No browser is needed here: the script runs against a stand-in renderer.
"""

import importlib.util
import json
import sys

import numpy as np
import pytest
from PIL import Image

from pixelmedia import browser_render
from pixelmedia.projection import REPO_ROOT

BACKGROUND, FILL = (191, 200, 210), (128, 128, 128)  # the renderer's background, the photo's fill grey


def _picture(size=200, seed=5):
    """A frame like a real one as far as the check goes: every pixel differs from its neighbours."""
    rng = np.random.default_rng(seed)
    return rng.integers(30, 226, (size, size, 3), dtype=np.uint8)


def test_the_colours_are_the_renderers_and_the_photos_own():
    import re

    from pixelmedia import photogrid

    assert browser_render.FILL_RGB == FILL == tuple(photogrid.FILL_CLIPPED)
    page = (REPO_ROOT / "render" / "render.js").read_text()
    colour = re.search(r"const background = new THREE\.Color\(0x([0-9a-f]{6})\);", page).group(1)
    assert browser_render.BACKGROUND_RGB == BACKGROUND == tuple(int(colour[i:i + 2], 16) for i in (0, 2, 4))


def test_frame_shares_count_patches_not_single_pixels():
    frame = _picture()
    assert browser_render.frame_shares(frame) == {"black": 0.0, "background": 0.0, "fill": 0.0}
    frame[20:60, 30:130] = 0             # 4,000 px of black: 10 % of the frame
    frame[100:120, 0:100] = BACKGROUND   # 2,000 px: ground the scene does not hold
    frame[150:200, 160:200] = FILL       # 2,000 px in the corner: ground no tile covers
    shares = browser_render.frame_shares(frame)
    assert shares == {"black": 0.1, "background": 0.05, "fill": 0.05}
    # a PIL image is taken as well, and near misses by one level count (JPEG, the GPU's rounding)
    frame[150:200, 160:200] = (127, 129, 128)
    frame[20:60, 30:130] = (3, 0, 8)
    assert browser_render.frame_shares(Image.fromarray(frame)) == shares
    # single pixels of those colours, as asphalt and deep shade have them, are no patch
    speckled = _picture(seed=6)
    speckled[::3, ::3] = FILL
    speckled[1::3, 1::3] = 0
    assert browser_render.frame_shares(speckled) == {"black": 0.0, "background": 0.0, "fill": 0.0}
    # grey two levels off, or one channel off, is the photo's own grey
    frame = _picture(seed=7)
    frame[:100] = (130, 130, 130)
    frame[100:] = (128, 128, 140)
    assert browser_render.frame_shares(frame)["fill"] == 0.0
    # a frame that is nothing but black
    assert browser_render.frame_shares(np.zeros((64, 64, 3), np.uint8))["black"] == 1.0
    with pytest.raises(ValueError, match="RGB"):
        browser_render.frame_shares(np.zeros((64, 64), np.uint8))


def test_frame_limits_come_from_the_config_and_default_to_no_check():
    limits = browser_render.frame_limits
    assert limits({}) is None and limits({"frame_check": False}) is None and limits({"frame_check": None}) is None
    assert limits({"frame_check": True}) == {"black": 0.01, "background": 0.01, "fill": 0.01}
    assert limits({"frame_check": {}}) == browser_render.FRAME_LIMITS
    assert limits({"frame_check": {"fill": 0.05}}) == {"black": 0.01, "background": 0.01, "fill": 0.05}
    assert limits({"frame_check": {"background": None}}) == {"black": 0.01, "background": None, "fill": 0.01}
    for bad, message in (({"grey": 0.1}, "grey"), ({"fill": "much"}, "fill"), ({"fill": 1.5}, "fill"), ("yes", "frame_check")):
        with pytest.raises(ValueError, match=message):
            limits({"frame_check": bad})
    assert browser_render.FRAME_LIMITS == {"black": 0.01, "background": 0.01, "fill": 0.01}  # not changed by a call


def test_frame_faults_name_what_is_over_its_limit():
    frame = _picture()
    limits = dict(browser_render.FRAME_LIMITS)
    assert browser_render.frame_faults(frame, limits) == []
    frame[0:10, 0:40] = 0  # 400 px, exactly 1 %: at the limit, not over it
    assert browser_render.frame_faults(frame, limits) == []
    frame[0:10, 0:44] = 0
    faults = browser_render.frame_faults(frame, limits)
    assert len(faults) == 1 and "black" in faults[0] and "1.1 %" in faults[0] and "limit 1 %" in faults[0]
    frame[100:200] = FILL
    faults = browser_render.frame_faults(frame, limits)
    assert len(faults) == 2 and "fill grey" in faults[1] and "50.0 %" in faults[1]
    # a limit of None switches that one off; no limits at all: nothing is looked at
    assert len(browser_render.frame_faults(frame, {**limits, "fill": None})) == 1
    assert browser_render.frame_faults(frame, None) == []


# ---------------------------------------------------------------- scripts/06_render.py


class _Renderer:
    """Stands for pixelmedia.browser_render.Renderer: frames from a list, no browser."""

    frames = {}

    def __init__(self, scene_rel, size):
        self.info = {"gpu": "none"}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def frame(self, index, mode="color"):
        return Image.fromarray(self.frames[mode][index])


@pytest.fixture
def render_script(tmp_path, monkeypatch):
    """scripts/06_render.py against a three-frame scene in tmp_path and the stand-in renderer. Returns
    (run(cfg, *args), out): run calls the script's main(), out is the area's output folder."""
    spec = importlib.util.spec_from_file_location("render_script", REPO_ROOT / "scripts" / "06_render.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    frames = [{"name": f"frame_0{i}_00", "col": i, "row": 0} for i in range(3)]
    (tmp_path / "scene.json").write_text(json.dumps({"frame_px": 64, "frames": frames}))
    good = [_picture(64, seed=i) for i in range(3)]
    black = _picture(64, seed=9)
    black[:32] = 0  # half the frame: the texture did not reach the GPU
    _Renderer.frames = {"color": [good[0], black, good[2]], "mask": [np.zeros((64, 64, 3), np.uint8)] * 3}
    monkeypatch.setattr(script, "Renderer", _Renderer)
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(script, "scene_paths", lambda cfg: ["scene.json"])
    monkeypatch.setattr(script, "area_dir", lambda cfg, *parts: tmp_path.joinpath("out", *parts))

    def run(cfg, *args):
        monkeypatch.setattr(script, "load_config", lambda: cfg)
        monkeypatch.setattr(sys, "argv", ["06_render.py", *args])
        script.main()

    return run, tmp_path / "out"


def test_the_render_script_stops_at_a_colour_frame_that_is_black(render_script, capsys):
    run, out = render_script
    with pytest.raises(SystemExit) as stop:
        run({"name": "t", "frame_check": True})
    assert "frame_01_00" in str(stop.value) and "black" in str(stop.value) and "50.0 %" in str(stop.value)
    # the frames before it are written; the frame itself is kept for a look under a name no later step reads
    # as a frame; nothing after it is drawn
    assert sorted(p.name for p in (out / "renders").iterdir()) == ["frame_00_00.png", "rejected_frame_01_00.png"]
    with Image.open(out / "renders" / "rejected_frame_01_00.png") as kept:
        assert np.array_equal(np.asarray(kept), _Renderer.frames["color"][1])
    # a limit of its own for the area: the frame passes, and the picture kept apart is gone
    run({"name": "t", "frame_check": {"black": 0.6}})
    assert sorted(p.name for p in (out / "renders").iterdir()) == [
        "frame_00_00.png", "frame_01_00.png", "frame_02_00.png", "mosaic.png", "mosaic_preview.jpg"]


def test_without_the_key_frames_are_not_checked_and_masks_never_are(render_script):
    run, out = render_script
    run({"name": "t"})  # as the script always ran
    assert sorted(p.name for p in (out / "renders").iterdir()) == [
        "frame_00_00.png", "frame_01_00.png", "frame_02_00.png", "mosaic.png", "mosaic_preview.jpg"]
    with Image.open(out / "renders" / "frame_01_00.png") as written:
        assert np.array_equal(np.asarray(written), _Renderer.frames["color"][1])
    # masks are black by nature: the check is for colour frames
    run({"name": "t", "frame_check": True}, "--mode", "mask")
    assert sorted(p.name for p in (out / "masks").iterdir()) == ["frame_00_00.png", "frame_01_00.png",
                                                                 "frame_02_00.png"]
    # one frame alone is checked like the rest
    with pytest.raises(SystemExit, match="frame_01_00"):
        run({"name": "t", "frame_check": True}, "--only", "frame_01_00")
    run({"name": "t", "frame_check": True}, "--only", "frame_02_00")


# ---------------------------------------------------------------- a scene and its texture belong together


def test_a_scene_names_its_texture_and_another_texture_is_a_fault(tmp_path):
    # R-build-10. Scene and texture are renamed one after the other: a build killed in between leaves the new
    # scene over the texture of the build before, and a render of the two drew roofs of one photo with tier
    # colours of another. A scene of the build's cached steps names its texture's sha256
    import hashlib

    fault = browser_render.texture_fault
    texture = tmp_path / "data" / "processed" / "t_ground.jpg"
    texture.parent.mkdir(parents=True)
    texture.write_bytes(b"the texture this scene was written with")
    named = hashlib.sha256(texture.read_bytes()).hexdigest()
    scene = {"name": "t", "ground": {"image": "data/processed/t_ground.jpg", "sha256": named}}
    assert fault(scene, tmp_path) is None
    texture.write_bytes(b"the texture of the build before it")
    said = fault(scene, tmp_path)
    assert "data/processed/t_ground.jpg" in said and "05_build_scene" in said and named[:12] in said
    texture.unlink()
    assert "is not there" in fault(scene, tmp_path)
    # a scene that names no hash (every scene written before, every other area's) is not judged: as before
    for unnamed in ({"name": "t", "ground": {"image": "data/processed/t_ground.jpg"}}, {"name": "t"},
                    {"name": "t", "ground": {"image": "data/processed/t_ground.jpg", "sha256": None}}):
        assert fault(unnamed, tmp_path) is None
    # the default root is the repository
    assert fault({"ground": {"image": "data/processed/no_such_texture.jpg", "sha256": named}}) is not None


def test_the_render_script_refuses_a_scene_whose_texture_on_disk_is_another(render_script, tmp_path):
    import hashlib

    run, out = render_script
    scene = json.loads((tmp_path / "scene.json").read_text())
    texture = tmp_path / "ground.jpg"
    texture.write_bytes(b"the texture this scene was written with")

    def names(**ground):
        (tmp_path / "scene.json").write_text(json.dumps({**scene, "ground": {"image": "ground.jpg", **ground}}))

    names(sha256=hashlib.sha256(texture.read_bytes()).hexdigest())
    run({"name": "t"})
    rendered = sorted(p.name for p in (out / "renders").iterdir())
    assert rendered == ["frame_00_00.png", "frame_01_00.png", "frame_02_00.png", "mosaic.png", "mosaic_preview.jpg"]
    for p in (out / "renders").iterdir():
        p.unlink()
    # the texture of the build before (the build that wrote this scene was killed before it renamed its own)
    texture.write_bytes(b"the texture of the build before it")
    for args in ((), ("--mode", "mask"), ("--only", "frame_00_00")):
        with pytest.raises(SystemExit) as stop:
            run({"name": "t"}, *args)
        assert "scene.json" in str(stop.value) and "ground.jpg" in str(stop.value) and "05_build_scene" in str(stop.value)
    assert not list((out / "renders").iterdir()) and not list((out / "masks").glob("*"))  # no frame was drawn
    # a scene that names no hash renders as it always did, whatever the texture
    names()
    run({"name": "t"})
    assert sorted(p.name for p in (out / "renders").iterdir()) == rendered
