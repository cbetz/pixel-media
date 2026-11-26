"""Where the water repaint (scripts/10_repaint_water.py) puts a river, and
the same pixel origin in the compare page (08) and the training set (13).

Bug (review of Nov. 24, D-01): Media's frames start at lattice column 2,
row 2, because only the frames that see the borough are kept. The render
mosaic and every per-frame file sit on the lattice rectangle, whose corner
is cell (0, 0) whether or not that frame is kept (regions.mosaic_origin).
Three scripts took the corner of the first KEPT frame instead, and so put
Ridley Creek 2,048 px away, through the middle of town.

The area here is made the same way: a 4 x 4 lattice of 128 px frames of
which three are kept, the first at column 2, row 2, with one water polygon
inside that frame.
"""

import importlib.util
import json
import re
import sys

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Polygon, box

from pixelmedia import nodata, sources, waterpaint
from pixelmedia.projection import REPO_ROOT, Frame, IsoCamera, LocalFrame
from pixelmedia.regions import mosaic_origin

SIZE = 128
CORNER = (-3 * SIZE, -2 * SIZE)  # screen px of lattice cell (0, 0)
KEPT = [(2, 2), (3, 2), (2, 3)]
LAWN, RIVER, DRAWN = (90, 140, 60), (60, 70, 80), (200, 180, 150)
STYLE = {waterpaint.WATER_STYLE[k] for k in ("base", "ripple", "shore")}


def _script(name):
    spec = importlib.util.spec_from_file_location(name.split(".")[0], REPO_ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lattice():
    frame = LocalFrame([-75.40, 39.91, -75.38, 39.93])
    cam = IsoCamera(54, 45, 1.0)
    frames = [Frame(col=c, row=r, x0=CORNER[0] + c * SIZE, y0=CORNER[1] + r * SIZE, size=SIZE) for c, r in KEPT]
    return frame, cam, frames


def _river_screen(frames):
    """The river's rectangle in screen px: 100 x 100 px in the middle of the first kept frame."""
    f = frames[0]
    return box(f.x0 + 14, f.y0 + 14, f.x0 + 114, f.y0 + 114)


def _area(tmp_path, monkeypatch, script, **keys):
    """Lay the area out under tmp_path as the render step leaves it and point
    the script at it. Returns (cfg, frame, cam, frames)."""
    cfg = {"name": "t", "label": "Test", "camera": {"frame_px": SIZE, "meters_per_pixel": 1.0},
           "bridge_bands": False, **keys}
    frame, cam, frames = _lattice()
    out = tmp_path / "output" / "t"
    raw = tmp_path / "data" / "raw"
    for d in (out / "renders", out / "masks", out / "redraws" / "run1", raw):
        d.mkdir(parents=True)
    # the river, as a file of lon/lat polygons like the fetched ones
    x0, y0, x1, y1 = _river_screen(frames).bounds
    e, n = cam.screen_to_ground([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], 0.0)
    lon, lat = frame.to_wgs84(e, n)
    (raw / "t_water_nhd.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [
            [[float(a), float(b)] for a, b in zip(lon, lat)]]}}]}))
    cols = max(f.col for f in frames) + 1
    rows = max(f.row for f in frames) + 1
    mosaic = Image.new("RGB", (cols * SIZE, rows * SIZE))  # empty cells are black, as 06 leaves them
    for f in frames:
        render = np.zeros((SIZE, SIZE, 3), np.uint8)
        render[:] = LAWN
        if f is frames[0]:
            render[14:114, 14:114] = RIVER
        Image.fromarray(render).save(out / "renders" / f"{f.name}.png")
        mosaic.paste(Image.fromarray(render), (f.col * SIZE, f.row * SIZE))
        Image.new("L", (SIZE, SIZE)).save(out / "masks" / f"{f.name}.png")
        Image.new("RGB", (SIZE, SIZE), DRAWN).save(out / "redraws" / "run1" / f"{f.name}.png")
    mosaic.save(out / "renders" / "mosaic.png")
    monkeypatch.setattr(script, "load_config", lambda *a: cfg)
    monkeypatch.setattr(script, "area_setup", lambda c: (frame, cam, frames))
    monkeypatch.setattr(script, "area_dir", lambda c, *parts: tmp_path.joinpath("output", c["name"], *parts))
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sources, "RAW", raw)
    monkeypatch.setattr(nodata, "nodata_geometry", lambda *a: Polygon())  # imagery everywhere
    return cfg, frame, cam, frames


def _repainted(path):
    """Boolean mask of the pixels of a finished frame that carry the water style."""
    img = np.asarray(Image.open(path).convert("RGB"))
    return np.isin(img.reshape(-1, 3).view([("", img.dtype)] * 3), np.array(sorted(STYLE), img.dtype).view(
        [("", img.dtype)] * 3)).reshape(img.shape[:2])


def test_the_lattice_of_this_test_starts_at_column_2_row_2():
    _, _, frames = _lattice()
    assert (frames[0].col, frames[0].row) == (2, 2) and min(f.col for f in frames) == min(f.row for f in frames) == 2
    # the corner of the mosaic is cell (0, 0), two frames up and left of the first kept frame
    assert mosaic_origin(frames) == CORNER
    assert (min(f.x0 for f in frames), min(f.y0 for f in frames)) == (CORNER[0] + 2 * SIZE, CORNER[1] + 2 * SIZE)


# (the stand-in drawings are one flat color, so the seam ratio the one-mosaic repaint prints divides by zero)
@pytest.mark.filterwarnings("ignore:divide by zero encountered:RuntimeWarning")
@pytest.mark.parametrize("keys, branch", [
    ({"clip_to_city": True}, "per-frame with halo"),  # Media: frames kept by the borough line
    ({}, None),                                        # any other lattice with an empty first column and row
    ({"render_tile_frames": 4}, "per-frame with halo"),
])
def test_the_river_lands_on_the_frame_that_shows_it(tmp_path, monkeypatch, keys, branch):
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, **keys)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    first = _repainted(done / f"{frames[0].name}.png")
    # the river is repainted where the render shows it: the middle of the first kept frame
    assert first[20:108, 20:108].all(), "the river was not repainted on the frame that shows it"
    assert not first[:10].any() and not first[:, :10].any() and not first[118:].any() and not first[:, 118:].any()
    assert 9000 <= int(first.sum()) <= 10000
    # ... and nowhere else: the other frames are the drawing, untouched
    for f in frames[1:]:
        assert (np.asarray(Image.open(done / f"{f.name}.png").convert("RGB")) == DRAWN).all(), f.name
    report = json.loads((done / "report.json").read_text())
    assert report["render_water_median_rgb"] == list(map(float, RIVER))  # the model was sampled on the river
    assert 9000 <= report["water_px_repainted"] <= 10000
    assert report.get("mode") == branch


def test_the_runners_command_runs_through_for_an_area_clipped_to_the_city(tmp_path, monkeypatch):
    # Step 10 as pixelmedia.region_runner plans it: the repaint, then the
    # invented-water pass over the finished frames (never run on Media before
    # the review: the config had lost "render_tile_frames" after the last run)
    from pixelmedia import region_runner

    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True)
    step = {s.name: s for s in region_runner.plan(cfg, tmp_path, [f.name for f in frames], region_runner.Options(
        run_name="run1", known=[], prompt_text="x"))}["10"]
    assert step.cmd == ["scripts/10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"]
    monkeypatch.setattr(sys, "argv", step.cmd)
    rp.main()
    assert step.outputs[0].exists()  # the report the runner waits for, where the runner looks for it
    report = json.loads(step.outputs[0].read_text())
    assert report["mode"] == "per-frame with halo" and 9000 <= report["water_px_repainted"] <= 10000
    assert report["invented_water"] == {"blobs": [], "frames_rewritten": [], "min_area_px": 400}
    assert _repainted(step.outputs[0].parent / f"{frames[0].name}.png")[20:108, 20:108].all()


def test_which_areas_are_repainted_frame_by_frame(tmp_path, monkeypatch):
    rp = _script("10_repaint_water.py")
    monkeypatch.setattr(sources, "RAW", tmp_path / "data" / "raw")
    assert rp.frame_by_frame({"name": "t", "render_tile_frames": 4})  # tiled scenes, as always
    assert rp.frame_by_frame({"name": "t", "clip_to_city": True})     # frames kept by the city line
    assert not rp.frame_by_frame({"name": "t"}) and not rp.frame_by_frame({"name": "t", "clip_frames_to_area": True})


POND = (84, 120, 136)  # the water color the scene build paints a confirmed water body with, give or take


def _pond(tmp_path, frames, frame, cam):
    """A 70 x 70 px pond in the second kept frame: painted in its render, and
    written where the scene build writes its water bodies. Returns its box in
    that frame's pixels."""
    f = frames[1]
    out = tmp_path / "output" / "t"
    render = np.asarray(Image.open(out / "renders" / f"{f.name}.png").convert("RGB")).copy()
    render[30:100, 30:100] = POND
    Image.fromarray(render).save(out / "renders" / f"{f.name}.png")
    e, n = cam.screen_to_ground([f.x0 + 30, f.x0 + 100, f.x0 + 100, f.x0 + 30, f.x0 + 30],
                                [f.y0 + 30, f.y0 + 30, f.y0 + 100, f.y0 + 100, f.y0 + 30], 0.0)
    lon, lat = frame.to_wgs84(e, n)
    bodies = waterpaint.water_bodies_path({"name": "t"})
    bodies.parent.mkdir(parents=True, exist_ok=True)
    bodies.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"source": "lidar_void", "area_m2": 4900.0, "nir_median": 30.0},
         "geometry": {"type": "Polygon", "coordinates": [[[float(a), float(b)] for a, b in zip(lon, lat)]]}}]}))
    (bodies.parent / "t_scene.json").write_text(json.dumps({"trees": []}))
    return f, (30, 30, 100, 100)


@pytest.mark.parametrize("keys", [{"clip_to_city": True}, {}])
def test_the_scene_builds_water_bodies_are_repainted(tmp_path, monkeypatch, keys):
    # A pond the build found (no NHD, no fetched water file has it): repainted
    # like the river, in the frame that shows it. The file alone sends an
    # area through the frame-by-frame repaint, the only one that models bodies
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, **keys)
    f, (x0, y0, x1, y1) = _pond(tmp_path, frames, frame, cam)
    assert rp.frame_by_frame(cfg)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    pond = _repainted(done / f"{f.name}.png")
    assert pond[y0 + 6:y1 - 6, x0 + 6:x1 - 6].all(), "the pond was not repainted"
    assert not pond[:y0 - 4].any() and not pond[y1 + 4:].any() and not pond[:, :x0 - 4].any()
    # the river is still repainted, and the third frame is still the drawing
    assert _repainted(done / f"{frames[0].name}.png")[20:108, 20:108].all()
    assert (np.asarray(Image.open(done / f"{frames[2].name}.png").convert("RGB")) == DRAWN).all()
    report = json.loads((done / "report.json").read_text())
    assert report["mode"] == "per-frame with halo" and len(report["water_bodies"]) == 1
    assert report["water_bodies"][0]["median_rgb"] == list(map(float, POND))


@pytest.mark.parametrize("keys", [{"clip_to_city": True, "repaint_river": False}, {"repaint_river": False}])
def test_an_area_can_leave_its_river_to_the_water_bodies(tmp_path, monkeypatch, keys):
    # Ridley Creek runs under tree canopies: the river model learned the green
    # of the rendered tree balls (55/108/43, threshold 80) and repainted 22,634
    # px of them as water (review of Nov. 24, D-03; measured after the origin
    # was fixed). "repaint_river": false leaves the NHD polygons out of the
    # repaint; the water bodies the scene build confirmed are still repainted
    from shapely.geometry import Point

    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, **keys)
    f, (x0, y0, x1, y1) = _pond(tmp_path, frames, frame, cam)
    assert rp.frame_by_frame(cfg)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    # the river's frame is the drawing, untouched; the pond is repainted
    assert (np.asarray(Image.open(done / f"{frames[0].name}.png").convert("RGB")) == DRAWN).all()
    assert _repainted(done / f"{f.name}.png")[y0 + 6:y1 - 6, x0 + 6:x1 - 6].all()
    report = json.loads((done / "report.json").read_text())
    assert report["render_water_median_rgb"] is None and report["color_threshold"] is None
    assert report["river"] == "left out (repaint_river: false)" and len(report["water_bodies"]) == 1
    # the river is still mapped water for the invented-water scan: what the model draws there is not invented
    water, _, _ = rp.invented_water_context(cfg, frame, cam, *mosaic_origin(frames))
    assert water.contains(Point(frames[0].col * SIZE + 64, frames[0].row * SIZE + 64))


# ---------------------------------------------------------------- water the scene build painted
#
# With "water_paint" the build paints its confirmed water in the repaint's base colour times 0.75 to 1.25
# (groundpaint.paint_water), so that is what the renders show. Both passes here take that range for water.

BASE = np.array(waterpaint.WATER_STYLE["base"], float)
DRAWN_WATER = (104, 150, 170)  # a drawing's own water colour


def _painted_pond(tmp_path, frames, frame, cam, factors, bodies_file=True):
    """The 70 x 70 px pond of _pond, painted in the base colour times `factors` (70 x 70) in its render and
    drawn as water, a little wider, in the drawing; written to the water-bodies file unless told not to."""
    f = frames[1]
    out = tmp_path / "output" / "t"
    render = np.asarray(Image.open(out / "renders" / f"{f.name}.png").convert("RGB")).copy()
    render[30:100, 30:100] = np.clip(np.rint(BASE * np.asarray(factors, float)[..., None]), 0, 255)
    Image.fromarray(render).save(out / "renders" / f"{f.name}.png")
    drawing = np.zeros((SIZE, SIZE, 3), np.uint8)
    drawing[:] = DRAWN
    drawing[28:102, 28:102] = DRAWN_WATER
    Image.fromarray(drawing).save(out / "redraws" / "run1" / f"{f.name}.png")
    processed = waterpaint.water_bodies_path({"name": "t"}).parent
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "t_scene.json").write_text(json.dumps({"trees": []}))
    if bodies_file:
        e, n = cam.screen_to_ground([f.x0 + 30, f.x0 + 100, f.x0 + 100, f.x0 + 30, f.x0 + 30],
                                    [f.y0 + 30, f.y0 + 30, f.y0 + 100, f.y0 + 100, f.y0 + 30], 0.0)
        lon, lat = frame.to_wgs84(e, n)
        (processed / "t_water_bodies.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"source": "lidar_void"},
             "geometry": {"type": "Polygon", "coordinates": [[[float(a), float(b)] for a, b in zip(lon, lat)]]}}]}))
    return f


def _pond_after(tmp_path, monkeypatch, factors, bodies_file=True, **keys):
    """Run the runner's step 10 on the painted pond. Returns (share of the pond in the water style, share left
    as the drawing drew it, the report)."""
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, **keys)
    f = _painted_pond(tmp_path, frames, frame, cam, factors, bodies_file)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    img = np.asarray(Image.open(done / f"{f.name}.png").convert("RGB"))[30:100, 30:100]
    styled = _repainted(done / f"{f.name}.png")[30:100, 30:100]
    as_drawn = (img == np.array(DRAWN_WATER, np.uint8)).all(axis=2)
    return float(styled.mean()), float(as_drawn.mean()), json.loads((done / "report.json").read_text())


YS, XS = np.mgrid[0:70, 0:70]
STREAKS = np.where(YS % 14 == 0, 0.75, np.where(YS % 14 == 7, 1.25, 1.0))  # flat water, a seventh of it in streaks
SPREADS = {
    "flat": np.ones((70, 70)),
    "every factor": np.random.default_rng(7).uniform(0.75, 1.25, (70, 70)),
    "streaks": STREAKS,
    "dark": np.random.default_rng(7).uniform(0.75, 0.80, (70, 70)),
    "light": np.random.default_rng(7).uniform(1.20, 1.25, (70, 70)),
    "half in shade": np.where(XS < 32, 0.75, 1.25),  # 45 % dark, 55 % light: no colour fits six tenths of it
    "a ramp": 0.75 + 0.5 * XS / 69.0,
}


@pytest.mark.parametrize("spread", sorted(SPREADS))
def test_the_repaint_takes_every_colour_the_build_paints_water_with(tmp_path, monkeypatch, spread):
    styled, as_drawn, report = _pond_after(tmp_path, monkeypatch, SPREADS[spread], water_paint=True)
    assert styled == 1.0 and as_drawn == 0.0, f"{styled:.1%} of the pond repainted, {as_drawn:.1%} left as drawn"
    assert len(report["water_bodies"]) == 1 and report["invented_water"]["blobs"] == []
    assert report["painted_water"] == {"color": [88, 124, 140], "texture": 0.25}


@pytest.mark.parametrize("spread, repainted", [("flat", 1.0), ("every factor", 1.0), ("streaks", 60 / 70),
                                               ("half in shade", 0.0)])
def test_an_area_that_does_not_paint_its_water_is_repainted_as_before(tmp_path, monkeypatch, spread, repainted):
    # Opt-in: without "water_paint" a body is what its own colour model takes, as it always was. (A pond in
    # these colours without the key is a stand-in: only the key says that the build painted it.)
    styled, as_drawn, report = _pond_after(tmp_path, monkeypatch, SPREADS[spread])
    assert styled == pytest.approx(repainted) and as_drawn == pytest.approx(1.0 - repainted)
    assert "painted_water" not in report


@pytest.mark.parametrize("spread", ["dark", "streaks", "half in shade"])
def test_the_scan_takes_painted_water_for_water_without_being_told_where_it_is(tmp_path, monkeypatch, spread):
    # The scan knows the build's water from the water-bodies file. Where the file does not reach (a body the
    # build painted and did not list, a file of another build), what the render shows must do: a pond painted
    # at the dark end of the range was not water-coloured for the scan (its value is under the band), was
    # flagged as invented and painted out of the drawing
    styled, as_drawn, report = _pond_after(tmp_path, monkeypatch, SPREADS[spread], bodies_file=False,
                                           water_paint=True)
    assert as_drawn == 1.0 and styled == 0.0  # no file, no body to repaint: the pond stays as the model drew it
    assert report["invented_water"]["frames_rewritten"] == []
    assert [b["exempt"] for b in report["invented_water"]["blobs"]] in ([], ["render shows water"])


def test_without_the_key_the_scan_judges_a_dark_pond_as_before(tmp_path, monkeypatch):
    styled, as_drawn, report = _pond_after(tmp_path, monkeypatch, SPREADS["dark"], bodies_file=False)
    (blob,) = report["invented_water"]["blobs"]
    assert blob["exempt"] is None and as_drawn == 0.0  # flagged, and painted out
    # and water drawn where the render shows none is still invented for an area that paints its water
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path / "b", monkeypatch, rp, clip_to_city=True, water_paint=True)
    f = _painted_pond(tmp_path / "b", frames, frame, cam, SPREADS["flat"], bodies_file=False)
    render = np.zeros((SIZE, SIZE, 3), np.uint8)
    render[:] = LAWN
    Image.fromarray(render).save(tmp_path / "b" / "output" / "t" / "renders" / f"{f.name}.png")  # no pond painted
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"])
    rp.main()
    done = tmp_path / "b" / "output" / "t" / "postprocessed" / "run1" / "water"
    report = json.loads((done / "report.json").read_text())
    assert [b["exempt"] for b in report["invented_water"]["blobs"]] == [None]


def test_the_river_is_repainted_unless_the_config_says_otherwise(tmp_path, monkeypatch):
    rp = _script("10_repaint_water.py")
    monkeypatch.setattr(sources, "RAW", tmp_path / "data" / "raw")
    assert rp.repaints_river({"name": "t"}) and rp.repaints_river({"name": "t", "repaint_river": True})
    assert not rp.repaints_river({"name": "t", "repaint_river": False})
    # only false switches it off: a key that is there without a verdict is refused
    for odd in (None, 0, "no", "false"):
        with pytest.raises(ValueError, match="repaint_river"):
            rp.repaints_river({"name": "t", "repaint_river": odd})
    assert not rp.frame_by_frame({"name": "t"}) and rp.frame_by_frame({"name": "t", "repaint_river": False})


def test_a_water_body_of_the_build_is_mapped_water_for_the_invented_water_scan(tmp_path, monkeypatch):
    from shapely.geometry import Point

    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True)
    centre = Point(frames[1].col * SIZE + 65, frames[1].row * SIZE + 65)  # the pond's middle, mosaic px
    water, pools, wetlands = rp.invented_water_context(cfg, frame, cam, *mosaic_origin(frames))
    assert not water.contains(centre)  # only the river is mapped
    _pond(tmp_path, frames, frame, cam)
    water, pools, wetlands = rp.invented_water_context(cfg, frame, cam, *mosaic_origin(frames))
    # drawn water on the pond is the pond, not something the model invented
    assert water.contains(centre) and water.contains(Point(frames[1].col * SIZE + 30 - 20, frames[1].row * SIZE + 65))


def test_which_areas_are_repainted_frame_by_frame_with_a_bodies_file(tmp_path, monkeypatch):
    rp = _script("10_repaint_water.py")
    monkeypatch.setattr(sources, "RAW", tmp_path / "data" / "raw")
    assert not rp.frame_by_frame({"name": "t"})
    bodies = waterpaint.water_bodies_path({"name": "t"})
    bodies.parent.mkdir(parents=True)
    bodies.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    assert rp.frame_by_frame({"name": "t"}) and not rp.frame_by_frame({"name": "another"})


def test_only_media_changes_branch_among_the_configs_in_config():
    # Every other area is repainted by the branch it always was
    rp = _script("10_repaint_water.py")
    changed = []
    for path in sorted((REPO_ROOT / "config").glob("*.json")):
        cfg = json.loads(path.read_text())
        if isinstance(cfg, dict) and "bbox_wgs84" in cfg and "name" in cfg:
            if rp.frame_by_frame(cfg) != bool(cfg.get("render_tile_frames")):
                changed.append(cfg["name"])
    assert changed == ["media_borough"]


def test_an_area_without_river_samples_is_repainted_without_a_river(tmp_path, monkeypatch):
    # No NHD polygon reaches 5,000 px in any frame (a town with a brook): the
    # per-frame repaint used to stop with "need at least one array to concatenate"
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True)
    (tmp_path / "data" / "raw" / "t_water_nhd.geojson").unlink()
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    for f in frames:
        assert (np.asarray(Image.open(done / f"{f.name}.png").convert("RGB")) == DRAWN).all(), f.name
    report = json.loads((done / "report.json").read_text())
    assert report["water_px_repainted"] == 0 and report["render_water_median_rgb"] is None


@pytest.mark.filterwarnings("ignore:divide by zero encountered:RuntimeWarning")
def test_compare_page_draws_the_water_outline_on_the_mosaic(tmp_path, monkeypatch):
    page = _script("08_compare_page.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, page)
    river = _river_screen(frames)
    monkeypatch.setattr(page, "water_screen_geometry", lambda c, fr, cm: river)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "t_qa.json").write_text(json.dumps({
        "buildings_in_scene": 1, "trees_in_scene": 2, "height_outliers_max_gt_ratio_x_approx": [],
        "height_source_counts": {}}))
    monkeypatch.setattr(sys, "argv", ["08_compare_page.py", "--prompt", "run1", "--stage", "raw"])
    page.main()
    html = (tmp_path / "output" / "t" / "compare" / "index.html").read_text()
    d = re.search(r'<path class="water" d="([^"]*)"', html).group(1)
    points = np.array([[float(v) for v in pair.split(",")] for pair in re.findall(r"-?[\d.]+,-?[\d.]+", d)])
    scale = page.MOSAIC_DISPLAY_W / (4 * SIZE)
    # the outline lies on the first kept frame's cell of the mosaic: column 2, row 2
    f = frames[0]
    assert points[:, 0].min() == pytest.approx((f.col * SIZE + 14) * scale, abs=0.11)
    assert points[:, 1].min() == pytest.approx((f.row * SIZE + 14) * scale, abs=0.11)
    assert points[:, 0].max() == pytest.approx((f.col * SIZE + 114) * scale, abs=0.11)


def test_training_views_are_placed_on_the_mosaic(tmp_path, monkeypatch):
    ts = _script("13_build_trainset.py")
    frame, cam, _ = _lattice()
    # the training lattice is 1,024 px frames in columns 0 to 3; the first kept frame is column 2, row 2
    size = 1024
    frames = [Frame(col=c, row=r, x0=-3 * size + c * size, y0=-2 * size + r * size, size=size) for c, r in KEPT]
    cfg = {"name": "t", "camera": {"frame_px": size, "meters_per_pixel": 0.293}}
    asked = {}
    monkeypatch.setattr(ts, "load_config", lambda *a: cfg)
    monkeypatch.setattr(ts, "area_setup", lambda c: (frame, cam, frames))
    monkeypatch.setattr(ts, "water_screen_geometry", lambda c, fr, cm: Polygon())
    monkeypatch.setattr(ts, "water_share", lambda geom, x0, y0, span: asked.setdefault((x0, y0, span), 0.0))
    monkeypatch.setattr(sys, "argv", ["13_build_trainset.py", "--dry-run"])
    ts.main()
    # every lattice view is asked about at its own frame's place on the screen
    for f in frames:
        assert (f.x0, f.y0, size) in asked, f.name
    assert ts.frustum(2 * size, 2 * size, size, *mosaic_origin(frames), 0.293) == frames[0].frustum(0.293)


# ---------------------------------------------------------------- the bodies as the model drew them
#
# The first drawing of Media (review of Nov. 25): the model drew the pool and the pond 2 to 8 px wider than
# the render's water and bright blue, and the repaint, which paints where the render shows water, left a
# slate body in a ring of the model's blue. Two settings of an area, each off without its key:
# "repaint_bodies": "grow" repaints the drawn water with the body, "repaint_bodies": false leaves the bodies
# to the model. A third, "repaint_round_plain", paints small round tanks without shore band and ripples.
# And the mosaic is pasted after the invented-water pass, not before it.


def _rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def _is(img, color):
    return (img == np.array(color, np.uint8)).all(axis=2)


def _step_10(tmp_path, monkeypatch, scene, **keys):
    """Lay out the test area, let `scene(tmp_path, frames, frame, cam)` put its water in, and run the runner's
    step 10 (the repaint with --invented-water fix). Returns (frames, the folder of the result, the report)."""
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, **keys)
    scene(tmp_path, frames, frame, cam)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    return frames, done, json.loads((done / "report.json").read_text())


def _flat_pond(tmp_path, frames, frame, cam):
    _painted_pond(tmp_path, frames, frame, cam, SPREADS["flat"])  # rendered at 30..100, drawn at 28..102


def test_the_ring_of_drawn_water_is_repainted_with_the_body(tmp_path, monkeypatch):
    # as it was, and is without the key: the body where the render shows it, the drawing's ring left round it
    frames, done, report = _step_10(tmp_path / "a", monkeypatch, _flat_pond, water_paint=True)
    before = _rgb(done / f"{frames[1].name}.png")
    assert int(_is(before, DRAWN_WATER).sum()) == 74 * 74 - 70 * 70
    assert int(_repainted(done / f"{frames[1].name}.png").sum()) == 4900
    assert "bodies" not in report and "round_plain_bodies" not in report  # a report as it always was
    # "grow": the ring goes with the body, and nothing else does
    frames, grown, report = _step_10(tmp_path / "b", monkeypatch, _flat_pond, water_paint=True, repaint_bodies="grow")
    after = _rgb(grown / f"{frames[1].name}.png")
    styled = _repainted(grown / f"{frames[1].name}.png")
    assert not _is(after, DRAWN_WATER).any(), "the model's water is still there beside the repaint's"
    assert styled[28:102, 28:102].all() and int(styled.sum()) == 74 * 74 and _is(after, DRAWN)[~styled].all()
    # the shore band lies at the drawn pond's edge now
    assert _is(after, waterpaint.WATER_STYLE["shore"])[28:32, 28:102].all()
    assert report["bodies"] == {"repaint_bodies": "grow", "reach_px": 24, "grown": [
        {"area_px": 4900, "bbox": [frames[1].col * SIZE + 30, frames[1].row * SIZE + 30, frames[1].col * SIZE + 100,
                                   frames[1].row * SIZE + 100], "render_water_px": 4900, "repainted_px": 74 * 74,
         "round_tank": False}]}
    assert len(report["water_bodies"]) == 1 and report["invented_water"]["blobs"] == []
    # the river and the frame without water come out as without the key
    for f in (frames[0], frames[2]):
        assert (_rgb(grown / f"{f.name}.png") == _rgb(done / f"{f.name}.png")).all(), f.name


def test_a_body_the_model_drew_as_lawn_is_still_repainted_where_the_render_shows_it(tmp_path, monkeypatch):
    def lawn_pond(tmp_path, frames, frame, cam):
        f = _painted_pond(tmp_path, frames, frame, cam, SPREADS["flat"])
        Image.new("RGB", (SIZE, SIZE), DRAWN).save(tmp_path / "output" / "t" / "redraws" / "run1" / f"{f.name}.png")

    frames, done, report = _step_10(tmp_path, monkeypatch, lawn_pond, water_paint=True, repaint_bodies="grow")
    styled = _repainted(done / f"{frames[1].name}.png")
    assert styled[30:100, 30:100].all() and int(styled.sum()) == 4900  # the render's water, and no more


def test_an_area_can_leave_its_bodies_as_the_model_drew_them(tmp_path, monkeypatch, capsys):
    def scene(tmp_path, frames, frame, cam):
        _flat_pond(tmp_path, frames, frame, cam)
        # water the model invented on the lawn of the third frame (an L, so that it is no missing roof)
        drawing = np.full((SIZE, SIZE, 3), DRAWN, np.uint8)
        drawing[40:80, 40:60] = DRAWN_WATER
        drawing[60:80, 60:90] = DRAWN_WATER
        Image.fromarray(drawing).save(tmp_path / "output" / "t" / "redraws" / "run1" / f"{frames[2].name}.png")

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies=False)
    pond = frames[1]
    # the pond is the drawing, pixel for pixel
    drawn = _rgb(tmp_path / "output" / "t" / "redraws" / "run1" / f"{pond.name}.png")
    assert (_rgb(done / f"{pond.name}.png") == drawn).all()
    assert not _repainted(done / f"{pond.name}.png").any()
    # the report says so, and what the drawing shows where the render has the pond's water
    x0, y0 = pond.col * SIZE, pond.row * SIZE
    assert report["water_bodies"] == [] and report["bodies"] == {"repaint_bodies": False, "left_as_drawn": [
        {"area_px": 4900, "bbox": [x0 + 30, y0 + 30, x0 + 100, y0 + 100], "render_water_px": 4900,
         "drawn_as_water": 1.0}]}
    assert "bodies left as drawn" not in capsys.readouterr().out
    # the river is repainted as ever (it is not a body), and counted alone
    assert _repainted(done / f"{frames[0].name}.png")[20:108, 20:108].all()
    assert 9000 <= report["water_px_repainted"] <= 10000
    # the invented-water pass still runs: the pond is water the map has, the L on the lawn is not
    assert [b["exempt"] for b in report["invented_water"]["blobs"]] == [None]
    assert report["invented_water"]["frames_rewritten"] == [frames[2].name]
    assert not _is(_rgb(done / f"{frames[2].name}.png"), DRAWN_WATER).any()


def test_a_body_left_as_drawn_that_the_model_did_not_draw_is_named(tmp_path, monkeypatch, capsys):
    # Nothing restores a pond the model drew as lawn when the bodies are not repainted: the run says it
    def lawn_pond(tmp_path, frames, frame, cam):
        f = _painted_pond(tmp_path, frames, frame, cam, SPREADS["flat"])
        Image.new("RGB", (SIZE, SIZE), DRAWN).save(tmp_path / "output" / "t" / "redraws" / "run1" / f"{f.name}.png")

    frames, done, report = _step_10(tmp_path, monkeypatch, lawn_pond, water_paint=True, repaint_bodies=False)
    (body,) = report["bodies"]["left_as_drawn"]
    assert body["drawn_as_water"] == 0.0 and body["render_water_px"] == 4900
    said = capsys.readouterr().out
    assert "bodies left as drawn: 1 of 1 are not water in the drawing" in said and str(body["bbox"]) in said
    assert _is(_rgb(done / f"{frames[1].name}.png"), DRAWN).all()


def test_a_body_across_a_frame_border_grows_as_one_piece(tmp_path, monkeypatch):
    # A pond over the border of the first two kept frames, drawn 3 px wider than rendered all round. Each
    # frame is repainted in its own view; the body is grown once, whole
    def scene(tmp_path, frames, frame, cam):
        a, b = frames[0], frames[1]
        assert (b.x0, b.y0) == (a.x0 + SIZE, a.y0)
        (tmp_path / "data" / "raw" / "t_water_nhd.geojson").unlink()  # no river: the pond lies where it was
        out = tmp_path / "output" / "t"
        for f, cols, wide in ((a, slice(100, SIZE), slice(97, SIZE)), (b, slice(0, 40), slice(0, 43))):
            render = np.full((SIZE, SIZE, 3), LAWN, np.uint8)
            render[30:100, cols] = BASE
            Image.fromarray(render).save(out / "renders" / f"{f.name}.png")
            drawing = np.full((SIZE, SIZE, 3), DRAWN, np.uint8)
            drawing[27:103, wide] = DRAWN_WATER
            Image.fromarray(drawing).save(out / "redraws" / "run1" / f"{f.name}.png")
        e, n = cam.screen_to_ground([a.x0 + 100, a.x0 + 168, a.x0 + 168, a.x0 + 100, a.x0 + 100],
                                    [a.y0 + 30, a.y0 + 30, a.y0 + 100, a.y0 + 100, a.y0 + 30], 0.0)
        lon, lat = frame.to_wgs84(e, n)
        processed = waterpaint.water_bodies_path({"name": "t"}).parent
        processed.mkdir(parents=True, exist_ok=True)
        (processed / "t_scene.json").write_text(json.dumps({"trees": []}))
        (processed / "t_water_bodies.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"source": "lidar_void"},
             "geometry": {"type": "Polygon", "coordinates": [[[float(x), float(y)] for x, y in zip(lon, lat)]]}}]}))

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="grow")
    left, right = _rgb(done / f"{frames[0].name}.png"), _rgb(done / f"{frames[1].name}.png")
    assert not _is(left, DRAWN_WATER).any() and not _is(right, DRAWN_WATER).any()
    styled_l, styled_r = _repainted(done / f"{frames[0].name}.png"), _repainted(done / f"{frames[1].name}.png")
    assert styled_l[27:103, 97:].all() and int(styled_l.sum()) == 76 * 31
    assert styled_r[27:103, :43].all() and int(styled_r.sum()) == 76 * 43
    # no shore band runs down the frames' border: the pond is one water
    shore = waterpaint.WATER_STYLE["shore"]
    assert not _is(left, shore)[32:98, 124:].any() and not _is(right, shore)[32:98, :4].any()
    assert _is(left, shore)[27:31, 97:].all() and _is(right, shore)[27:31, :43].all()
    (body,) = report["bodies"]["grown"]
    assert body["render_water_px"] == 70 * 68 and body["repainted_px"] == 76 * 74


def _tank_and_pond(tmp_path, frames, frame, cam):
    """At 0.25 m a pixel: a round tank of 24 m in the second kept frame, mapped and rendered as its two halves
    0.75 m apart, drawn 3 px wider with its bridge; and a square pond of 17.5 m in the third, drawn 2 px
    wider."""
    from shapely.affinity import scale, translate
    from shapely.geometry import Point

    out = tmp_path / "output" / "t"
    (tmp_path / "data" / "raw" / "t_water_nhd.geojson").unlink()
    tank, pond = frames[1], frames[2]
    disc = scale(Point(64, 64).buffer(1.0, 64), 48, 34)  # 24 m across on the ground, seen at 45 degrees
    halves = [disc.intersection(box(0, 0, 62.5, SIZE)), disc.intersection(box(65.5, 0, SIZE, SIZE))]
    render = np.full((SIZE, SIZE, 3), LAWN, np.uint8)
    drawing = np.full((SIZE, SIZE, 3), DRAWN, np.uint8)
    for half in halves:
        render[waterpaint.rasterize_view(half, 0, 0, 1.0, SIZE, SIZE)] = BASE
        drawing[waterpaint.rasterize_view(half.buffer(3), 0, 0, 1.0, SIZE, SIZE)] = TANK_WATER
    bridge = waterpaint.rasterize_view(disc.buffer(3), 0, 0, 1.0, SIZE, SIZE)
    bridge[:, :62] = bridge[:, 66:] = False
    drawing[bridge] = (150, 153, 154)
    Image.fromarray(render).save(out / "renders" / f"{tank.name}.png")
    Image.fromarray(drawing).save(out / "redraws" / "run1" / f"{tank.name}.png")
    render = np.full((SIZE, SIZE, 3), LAWN, np.uint8)
    render[30:100, 30:100] = BASE
    drawing = np.full((SIZE, SIZE, 3), DRAWN, np.uint8)
    drawing[28:102, 28:102] = DRAWN_WATER
    Image.fromarray(render).save(out / "renders" / f"{pond.name}.png")
    Image.fromarray(drawing).save(out / "redraws" / "run1" / f"{pond.name}.png")
    Image.new("RGB", (SIZE, SIZE), LAWN).save(out / "renders" / f"{frames[0].name}.png")
    features = []
    for f, shape in ((tank, halves[0]), (tank, halves[1]), (pond, box(30, 30, 100, 100))):
        xs, ys = np.asarray(translate(shape, f.x0, f.y0).exterior.coords).T
        lon, lat = frame.to_wgs84(*cam.screen_to_ground(xs, ys, 0.0))
        features.append({"type": "Feature", "properties": {"source": "lidar_void"}, "geometry": {
            "type": "Polygon", "coordinates": [[[float(x), float(y)] for x, y in zip(lon, lat)]]}})
    processed = waterpaint.water_bodies_path({"name": "t"}).parent
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "t_scene.json").write_text(json.dumps({"trees": []}))
    (processed / "t_water_bodies.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))


TANK_WATER = (70, 112, 129)  # a tank of Media as the model drew it


def _tanks_after(tmp_path, monkeypatch, **keys):
    """Step 10 on _tank_and_pond with a camera of 0.25 m a pixel. Returns (the tank's frame, the pond's frame,
    the report)."""
    from pixelmedia.projection import IsoCamera

    rp = _script("10_repaint_water.py")
    cfg, frame, _, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, water_paint=True, **keys)
    cam = IsoCamera(54, 45, 0.25)
    cfg["camera"]["meters_per_pixel"] = 0.25
    monkeypatch.setattr(rp, "area_setup", lambda c: (frame, cam, frames))
    _tank_and_pond(tmp_path, frames, frame, cam)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    report = json.loads((done / "report.json").read_text())
    return _rgb(done / f"{frames[1].name}.png"), _rgb(done / f"{frames[2].name}.png"), report


def test_small_round_tanks_are_painted_without_shore_band_and_ripples(tmp_path, monkeypatch):
    style = waterpaint.WATER_STYLE
    # as it was, and is without the key: each half of the tank has its shore band
    tank, pond, report = _tanks_after(tmp_path / "a", monkeypatch)
    water = _is(tank, style["base"]) | _is(tank, style["ripple"]) | _is(tank, style["shore"])
    assert 4500 < int(water.sum()) < 5200 and int(_is(tank, style["shore"]).sum()) > 1000
    assert "round_plain_bodies" not in report and len(report["water_bodies"]) == 3
    # with it the tank is the base colour alone, over the same water
    plain_tank, plain_pond, report = _tanks_after(tmp_path / "b", monkeypatch, repaint_round_plain=True)
    assert (_is(plain_tank, style["base"]) == water).all(), "the tank's water is not the base colour alone"
    assert not _is(plain_tank, style["shore"]).any() and not _is(plain_tank, style["ripple"]).any()
    assert (plain_tank[~water] == tank[~water]).all() and report["round_plain_bodies"] == 2
    # the square pond beside it is no tank, small as it is (17.5 m): it keeps its band
    assert (plain_pond == pond).all() and _is(pond, style["shore"])[30:34, 30:100].all()


def test_a_round_tank_is_not_grown_into_the_drawn_water_and_a_pond_is(tmp_path, monkeypatch):
    style = waterpaint.WATER_STYLE
    tank, pond, _ = _tanks_after(tmp_path / "a", monkeypatch)
    grown_tank, grown_pond, report = _tanks_after(tmp_path / "b", monkeypatch, repaint_bodies="grow",
                                                  repaint_round_plain=True)
    # the tank's water ends where the render shows it: the 3 px the model drew past it stay as drawn
    water = _is(tank, style["base"]) | _is(tank, style["ripple"]) | _is(tank, style["shore"])
    assert (_is(grown_tank, style["base"]) == water).all() and int(_is(grown_tank, TANK_WATER).sum()) > 500
    assert int(_is(grown_tank, TANK_WATER).sum()) == int(_is(tank, TANK_WATER).sum())
    # the pond grew into its ring
    assert int(_is(pond, DRAWN_WATER).sum()) == 74 * 74 - 70 * 70 and not _is(grown_pond, DRAWN_WATER).any()
    by_size = sorted(report["bodies"]["grown"], key=lambda b: b["area_px"])
    assert [b["round_tank"] for b in by_size] == [True, True, False]
    assert all(b["repainted_px"] == b["render_water_px"] for b in by_size[:2])
    assert by_size[2]["render_water_px"] == 4900 and by_size[2]["repainted_px"] == 74 * 74


def test_the_mosaic_shows_the_frames_as_the_invented_water_pass_left_them(tmp_path, monkeypatch):
    # The frame-by-frame repaint pasted mosaic.png before the invented-water pass rewrote frames: Media's
    # mosaic showed two frames without the repairs their own files had (review of Nov. 25, R-prod-04)
    def scene(tmp_path, frames, frame, cam):
        drawing = np.full((SIZE, SIZE, 3), DRAWN, np.uint8)
        drawing[40:80, 40:60] = DRAWN_WATER  # water the model invented on the lawn of the third frame
        drawing[60:80, 60:90] = DRAWN_WATER
        Image.fromarray(drawing).save(tmp_path / "output" / "t" / "redraws" / "run1" / f"{frames[2].name}.png")

    frames, done, report = _step_10(tmp_path, monkeypatch, scene)
    assert report["invented_water"]["frames_rewritten"] == [frames[2].name]
    mosaic = _rgb(done / "mosaic.png")
    assert mosaic.shape[:2] == (4 * SIZE, 4 * SIZE)
    kept = np.zeros(mosaic.shape[:2], bool)
    for f in frames:
        cell = (slice(f.row * SIZE, (f.row + 1) * SIZE), slice(f.col * SIZE, (f.col + 1) * SIZE))
        kept[cell] = True
        assert (mosaic[cell] == _rgb(done / f"{f.name}.png")).all(), f"the mosaic does not show {f.name} as its file is"
    assert not _is(mosaic, DRAWN_WATER).any() and not mosaic[~kept].any()  # the repair is in it; empty cells are black


def test_the_invented_water_pass_says_how_many_of_its_blobs_were_paving(tmp_path, monkeypatch, capsys):
    # The printed line called every repaired blob invented water: Media's two were paving the model had
    # drawn blue-gray, and the report's "kind" said so (review of Nov. 25, R-water-10)
    def pool(tmp_path, frames, frame, cam):
        drawing = np.full((SIZE, SIZE, 3), DRAWN, np.uint8)
        drawing[40:80, 40:60] = DRAWN_WATER  # water the model invented on the lawn of the third frame
        drawing[60:80, 60:90] = DRAWN_WATER
        Image.fromarray(drawing).save(tmp_path / "output" / "t" / "redraws" / "run1" / f"{frames[2].name}.png")

    def pool_and_paving(tmp_path, frames, frame, cam):
        pool(tmp_path, frames, frame, cam)
        out, name = tmp_path / "output" / "t", f"{frames[1].name}.png"
        render = np.full((SIZE, SIZE, 3), LAWN, np.uint8)
        render[40:70, 40:80] = (118, 119, 120)  # paving in the render of the second frame ...
        Image.fromarray(render).save(out / "renders" / name)
        drawing = np.full((SIZE, SIZE, 3), DRAWN, np.uint8)
        drawing[40:70, 40:80] = (98, 117, 129)  # ... which the model drew blue-gray
        Image.fromarray(drawing).save(out / "redraws" / "run1" / name)

    frames, done, report = _step_10(tmp_path / "a", monkeypatch, pool_and_paving)
    assert [(b["frames"], b["kind"]) for b in report["invented_water"]["blobs"]] == [
        ([frames[2].name], "invented water"), ([frames[1].name], "blue cast on paving")]
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("invented water:")]
    assert said == ["invented water: 2 blobs repaired in 2 frames (1 of them a blue cast on paving), 0 exempt"]
    assert _is(_rgb(done / f"{frames[1].name}.png"), (113, 113, 113))[40:70, 40:80].all()  # the paving, gray
    # without such a blob the line is the one it always was
    _step_10(tmp_path / "b", monkeypatch, pool)
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("invented water:")]
    assert said == ["invented water: 1 blobs repaired in 1 frames, 0 exempt"]


def test_how_the_bodies_are_repainted_is_true_false_grow_or_lost(tmp_path, monkeypatch):
    rp = _script("10_repaint_water.py")
    monkeypatch.setattr(sources, "RAW", tmp_path / "data" / "raw")
    assert rp.repaints_bodies({"name": "t"}) is True
    assert rp.repaints_bodies({"name": "t", "repaint_bodies": True}) is True
    assert rp.repaints_bodies({"name": "t", "repaint_bodies": False}) is False
    assert rp.repaints_bodies({"name": "t", "repaint_bodies": "grow"}) == "grow"
    assert rp.repaints_bodies({"name": "t", "repaint_bodies": "lost"}) == "lost"
    for odd in (None, 0, 1, "yes", "Grow", "false", "keep", "Lost", "lost ", ["lost"], [], {"grow": True}):
        with pytest.raises(ValueError, match="repaint_bodies"):
            rp.repaints_bodies({"name": "t", "repaint_bodies": odd})
    assert rp.round_plain({"name": "t"}) is False
    assert rp.round_plain({"name": "t", "repaint_round_plain": False}) is False
    assert rp.round_plain({"name": "t", "repaint_round_plain": True}) is True
    for odd in (None, 0, 1, "yes", "true", []):
        with pytest.raises(ValueError, match="repaint_round_plain"):
            rp.round_plain({"name": "t", "repaint_round_plain": odd})
    # a setting of the bodies sends an area through the frame-by-frame repaint, the only one that has bodies;
    # an area that leaves them alone, or sets nothing, goes the way it always went
    assert not rp.frame_by_frame({"name": "t"})
    assert rp.frame_by_frame({"name": "t", "repaint_bodies": "grow"})
    assert rp.frame_by_frame({"name": "t", "repaint_bodies": "lost"})
    assert rp.frame_by_frame({"name": "t", "repaint_round_plain": True})
    assert not rp.frame_by_frame({"name": "t", "repaint_bodies": False})
    assert not rp.frame_by_frame({"name": "t", "repaint_bodies": True, "repaint_round_plain": False})
    with pytest.raises(ValueError, match="repaint_bodies"):
        rp.frame_by_frame({"name": "t", "repaint_bodies": "no"})


def test_the_settings_of_the_bodies_are_known_keys_that_no_other_area_sets():
    from pixelmedia import projection

    keys = {"repaint_bodies", "repaint_round_plain"}
    assert keys <= set(projection.config_keys())  # load_config refuses a config with a key that is not listed
    setters = []
    for path in sorted([*(REPO_ROOT / "config").glob("*.json"), *(REPO_ROOT / "config" / "retired").glob("*.json")]):
        cfg = json.loads(path.read_text())
        if isinstance(cfg, dict) and "bbox_wgs84" in cfg and keys & set(cfg):
            setters.append(cfg["name"])
    assert setters in ([], ["media_borough"])  # every other area is repainted as it always was


# ---------------------------------------------------------------- a body the drawing lost
#
# The first styled drawing of Media (review of Nov. 26): the model drew a reach of a creek as paving, and with
# "repaint_bodies": false, which keeps the model's water, nothing brought the reach back. "repaint_bodies":
# "lost" repaints a body of which the drawing drew under half as water, where the render shows its water and
# in the base colour alone, and leaves every other body as false does. Two options of the command line make
# a trial of a setting without an edit of the area's config and without a byte of the finished stage
# changed: --repaint-bodies and --stage.


def _at(f, x0, y0, x1, y1):
    """A box given in a frame's own pixels, in screen px."""
    return (f.x0 + x0, f.y0 + y0, f.x0 + x1, f.y0 + y1)


def _fill(folder, frames, screen_box, color):
    """Paint a box (screen px) into the frames' files of a folder, as far as each frame shows it."""
    x0, y0, x1, y1 = screen_box
    for f in frames:
        ax, ay, bx, by = max(x0, f.x0), max(y0, f.y0), min(x1, f.x0 + SIZE), min(y1, f.y0 + SIZE)
        if ax < bx and ay < by:
            img = _rgb(folder / f"{f.name}.png").copy()
            img[ay - f.y0:by - f.y0, ax - f.x0:bx - f.x0] = color
            Image.fromarray(img).save(folder / f"{f.name}.png")


def _water_scene(bodies, river=True, color=None):
    """A scene for _step_10: water bodies as the scene build finds them. bodies(frames) gives [(box, drawn)]:
    the box (screen px) of a body as the map has it and the render shows it, and the boxes the drawing drew
    as water (DRAWN_WATER on the flat DRAWN; none for a body drawn as land). A box may reach past the frames.
    color: the render's water, the colour the build paints unless given. river=False takes _area's river out."""
    def scene(tmp_path, frames, frame, cam):
        out = tmp_path / "output" / "t"
        if not river:
            (tmp_path / "data" / "raw" / "t_water_nhd.geojson").unlink()
            Image.new("RGB", (SIZE, SIZE), LAWN).save(out / "renders" / f"{frames[0].name}.png")
        features = []
        for (x0, y0, x1, y1), drawn in bodies(frames):
            _fill(out / "renders", frames, (x0, y0, x1, y1), tuple(int(v) for v in (BASE if color is None else color)))
            for part in drawn:
                _fill(out / "redraws" / "run1", frames, part, DRAWN_WATER)
            lon, lat = frame.to_wgs84(*cam.screen_to_ground([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], 0.0))
            features.append({"type": "Feature", "properties": {"source": "lidar_void"}, "geometry": {
                "type": "Polygon", "coordinates": [[[float(a), float(b)] for a, b in zip(lon, lat)]]}})
        processed = waterpaint.water_bodies_path({"name": "t"}).parent
        processed.mkdir(parents=True, exist_ok=True)
        (processed / "t_scene.json").write_text(json.dumps({"trees": []}))
        (processed / "t_water_bodies.geojson").write_text(json.dumps({"type": "FeatureCollection",
                                                                      "features": features}))
    return scene


def _step_10_with(tmp_path, monkeypatch, scene, options, **keys):
    """_step_10 with more words on its command line. Returns (frames, the run's folder of stages, the config
    the script was handed)."""
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, **keys)
    scene(tmp_path, frames, frame, cam)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix", *options])
    rp.main()
    return frames, tmp_path / "output" / "t" / "postprocessed" / "run1", cfg


# A pond the model drew, 2 px wider than rendered, in the second kept frame, and one it drew as land in the third
TWO_PONDS = _water_scene(lambda frames: [(_at(frames[1], 30, 30, 100, 100), [_at(frames[1], 28, 28, 102, 102)]),
                                         (_at(frames[2], 30, 30, 100, 100), [])])


def test_a_body_the_drawing_lost_is_repainted_and_the_others_are_left_as_drawn(tmp_path, monkeypatch, capsys):
    frames, as_false, _ = _step_10(tmp_path / "a", monkeypatch, TWO_PONDS, water_paint=True, repaint_bodies=False)
    frames, as_true, _ = _step_10(tmp_path / "b", monkeypatch, TWO_PONDS, water_paint=True)
    capsys.readouterr()
    frames, done, report = _step_10(tmp_path / "c", monkeypatch, TWO_PONDS, water_paint=True, repaint_bodies="lost")
    river, drawn, lost = frames
    # the pond the model drew is the drawing, pixel for pixel, as with false: its water and the ring round it
    assert (_rgb(done / f"{drawn.name}.png") == _rgb(as_false / f"{drawn.name}.png")).all()
    assert int(_is(_rgb(done / f"{drawn.name}.png"), DRAWN_WATER).sum()) == 74 * 74
    # the pond it drew as land is water again, where the render shows it and where true repaints it ...
    styled = _repainted(done / f"{lost.name}.png")
    assert styled[30:100, 30:100].all() and int(styled.sum()) == 4900, "the lost pond was not repainted"
    assert (styled == _repainted(as_true / f"{lost.name}.png")).all()
    # ... in the base colour alone: the water the model draws itself is flat, and a shore band and ripple
    # dashes beside it are another water (true has both)
    assert _is(_rgb(done / f"{lost.name}.png"), waterpaint.WATER_STYLE["base"])[30:100, 30:100].all()
    assert _is(_rgb(as_true / f"{lost.name}.png"), waterpaint.WATER_STYLE["shore"])[30:34, 30:100].all()
    assert (_rgb(done / f"{lost.name}.png")[~styled] == _rgb(as_true / f"{lost.name}.png")[~styled]).all()
    assert not _repainted(as_false / f"{lost.name}.png").any()  # (with false it stayed land)
    # the river is no body: repainted as ever
    assert (_rgb(done / f"{river.name}.png") == _rgb(as_false / f"{river.name}.png")).all()
    assert _repainted(done / f"{river.name}.png")[20:108, 20:108].all()
    # the report names the body that was repainted, with what was painted of it and where, and the one left
    (dx, dy), (lx, ly) = (drawn.col * SIZE, drawn.row * SIZE), (lost.col * SIZE, lost.row * SIZE)
    # (both ponds are told by the build's paint, which this area has: "water_by"; the lost one was drawn as land,
    # without any blue tint: "drawn_in_a_tint", which only a repainted body has)
    assert report["bodies"] == {"repaint_bodies": "lost", "min_share": 0.5, "repainted": [
        {"area_px": 4900, "bbox": [lx + 30, ly + 30, lx + 100, ly + 100], "render_water_px": 4900,
         "drawn_as_water": 0.0, "water_by": "paint", "drawn_in_a_tint": 0.0, "repainted_px": 4900,
         "frames": [lost.name]}], "left_as_drawn": [
        {"area_px": 4900, "bbox": [dx + 30, dy + 30, dx + 100, dy + 100], "render_water_px": 4900,
         "drawn_as_water": 1.0, "water_by": "paint"}], "not_judged": []}
    # the lost one's model, with the threshold of a body taken by its paint alone
    assert [(b["median_rgb"], b["threshold"]) for b in report["water_bodies"]] == [(list(map(float, BASE)), 0.0)]
    river_px = int(_repainted(done / f"{river.name}.png").sum())
    assert report["water_px_repainted"] == river_px + 4900 and "command_line" not in report
    assert report["invented_water"] == {"blobs": [], "frames_rewritten": [], "min_area_px": 400}
    said = capsys.readouterr().out
    assert "bodies the drawing lost: 1 of 2 repainted" in said and str([lx + 30, ly + 30, lx + 100, ly + 100]) in said
    assert "bodies left as drawn" not in said


@pytest.mark.parametrize("columns, missing, share, lost", [(34, 0, 0.486, True), (35, 0, 0.5, False),
                                                           (35, 1, 0.5, False)])
def test_a_body_is_lost_when_under_half_of_its_water_is_drawn_blue(tmp_path, monkeypatch, columns, missing, share,
                                                                   lost):
    # The pond's left columns drawn as water, 2 px taller than rendered. 34 of 70: lost. 35: kept. 35 less a
    # pixel is 0.4998, which the report shows as 0.5: the number the report shows is the one decided on
    def scene(tmp_path, frames, frame, cam):
        _water_scene(lambda frames: [(_at(frames[2], 30, 30, 100, 100), [_at(frames[2], 30, 28, 30 + columns, 102)])])(
            tmp_path, frames, frame, cam)
        if missing:
            redraws = tmp_path / "output" / "t" / "redraws" / "run1"
            _fill(redraws, frames, _at(frames[2], 40, 50, 40 + missing, 51), DRAWN)

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    pond = frames[2]
    drawing = _rgb(tmp_path / "output" / "t" / "redraws" / "run1" / f"{pond.name}.png")
    after = _rgb(done / f"{pond.name}.png")
    judged = report["bodies"]["repainted" if lost else "left_as_drawn"]
    assert [b["drawn_as_water"] for b in judged] == [share] and len(report["bodies"]["repainted"]) == int(lost)
    if lost:
        styled = _repainted(done / f"{pond.name}.png")
        assert styled[30:100, 30:100].all() and int(styled.sum()) == 4900
        # where the render shows the pond's water, and no further: the 2 px the model drew past it stay its blue
        # (a body the drawing lost is not grown into the drawing's blues)
        assert int(_is(after, DRAWN_WATER).sum()) == 4 * columns and (after[~styled] == drawing[~styled]).all()
    else:
        assert (after == drawing).all()


def test_a_lost_body_across_a_frame_border_is_one_water(tmp_path, monkeypatch):
    across = _water_scene(lambda frames: [(_at(frames[0], 100, 30, 168, 100), [])], river=False)
    frames, done, report = _step_10(tmp_path, monkeypatch, across, water_paint=True, repaint_bodies="lost")
    a, b = frames[0], frames[1]
    assert (b.x0, b.y0) == (a.x0 + SIZE, a.y0)
    left, right = _rgb(done / f"{a.name}.png"), _rgb(done / f"{b.name}.png")
    styled_l, styled_r = _repainted(done / f"{a.name}.png"), _repainted(done / f"{b.name}.png")
    assert styled_l[30:100, 100:].all() and int(styled_l.sum()) == 70 * 28
    assert styled_r[30:100, :40].all() and int(styled_r.sum()) == 70 * 40
    # one colour on both sides of the frames' border: the base colour alone, no shore band and no dash
    base = waterpaint.WATER_STYLE["base"]
    assert _is(left, base)[30:100, 100:].all() and _is(right, base)[30:100, :40].all()
    (body,) = report["bodies"]["repainted"]
    assert body["render_water_px"] == body["repainted_px"] == 70 * 68 and body["frames"] == [a.name, b.name]
    assert report["bodies"]["left_as_drawn"] == []


@pytest.mark.parametrize("drawn_in, share, lost", [("the left frame", 0.412, True), ("the right frame", 0.588, False)])
def test_a_body_is_lost_or_kept_as_a_whole(tmp_path, monkeypatch, drawn_in, share, lost):
    # A pond over the border of two frames, 28 px of its width in the left one and 40 in the right, drawn as
    # water in one of them and as land in the other. It is judged once, whole: with 28 of 68 drawn it is lost
    # and repainted in both frames, with 40 of 68 it is kept in both, the land in the left frame with it
    part = (100, 30, 128, 100) if drawn_in == "the left frame" else (128, 30, 168, 100)
    scene = _water_scene(lambda frames: [(_at(frames[0], 100, 30, 168, 100), [_at(frames[0], *part)])], river=False)
    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    a, b = frames[0], frames[1]
    judged = report["bodies"]["repainted" if lost else "left_as_drawn"]
    assert [x["drawn_as_water"] for x in judged] == [share] and len(report["bodies"]["repainted"]) == int(lost)
    redraws = tmp_path / "output" / "t" / "redraws" / "run1"
    if lost:
        assert _repainted(done / f"{a.name}.png")[30:100, 100:].all()
        assert _repainted(done / f"{b.name}.png")[30:100, :40].all()
        assert not _is(_rgb(done / f"{a.name}.png"), DRAWN_WATER).any()
        assert judged[0]["frames"] == [a.name, b.name]
    else:
        for f in (a, b):
            assert (_rgb(done / f"{f.name}.png") == _rgb(redraws / f"{f.name}.png")).all(), f.name


def test_the_drawn_water_of_the_next_body_is_not_touched(tmp_path, monkeypatch):
    # Two ponds 6 px apart. The model drew the left one, 8 px wider than rendered, so that its water reaches
    # 2 px into the right one's polygon; the right one it drew as land. The lost pond is repainted inside its
    # own polygon; the drawn pond and all the water the model gave it stay as they are, though they lie within
    # the 24 px a grown body may take
    scene = _water_scene(lambda frames: [(_at(frames[1], 20, 30, 60, 100), [_at(frames[1], 12, 22, 68, 108)]),
                                         (_at(frames[1], 66, 30, 110, 100), [])])
    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    f = frames[1]
    drawing = _rgb(tmp_path / "output" / "t" / "redraws" / "run1" / f"{f.name}.png")
    after, styled = _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    assert [b["drawn_as_water"] for b in report["bodies"]["repainted"]] == [round(2 * 70 / (44 * 70), 3)]
    assert [b["drawn_as_water"] for b in report["bodies"]["left_as_drawn"]] == [1.0]
    assert styled[30:100, 66:110].all() and int(styled.sum()) == 44 * 70
    assert (after[:, :66] == drawing[:, :66]).all(), "the drawn pond beside the lost one was repainted"
    assert (after[~styled] == drawing[~styled]).all()


def _tanks_with(tmp_path, monkeypatch, change, **keys):
    """_tanks_after with the tank's left half drawn as `change` makes it. Returns (the tank's frame after the
    run, the pond's, the report)."""
    from pixelmedia.projection import IsoCamera

    rp = _script("10_repaint_water.py")
    cfg, frame, _, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, water_paint=True, **keys)
    cam = IsoCamera(54, 45, 0.25)
    cfg["camera"]["meters_per_pixel"] = 0.25
    monkeypatch.setattr(rp, "area_setup", lambda c: (frame, cam, frames))
    _tank_and_pond(tmp_path, frames, frame, cam)
    path = tmp_path / "output" / "t" / "redraws" / "run1" / f"{frames[1].name}.png"
    Image.fromarray(change(_rgb(path).copy())).save(path)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    return _rgb(done / f"{frames[1].name}.png"), _rgb(done / f"{frames[2].name}.png"), \
        json.loads((done / "report.json").read_text())


def test_the_lost_half_of_a_round_tank_is_repainted_and_its_other_half_is_left(tmp_path, monkeypatch):
    style = waterpaint.WATER_STYLE

    def paved(drawing):
        drawing[:, :62] = DRAWN  # the tank's left half, drawn as land; its bridge and its right half as they were
        return drawing

    as_false = _tanks_with(tmp_path / "a", monkeypatch, paved, repaint_bodies=False)
    as_true = _tanks_with(tmp_path / "b", monkeypatch, paved, repaint_round_plain=True)
    tank, pond, report = _tanks_with(tmp_path / "c", monkeypatch, paved, repaint_bodies="lost",
                                     repaint_round_plain=True)
    # the left half is water again (the map has it to x = 62.5, so to column 62), in the base colour alone as
    # a round tank is painted with this key ...
    half = _is(tank, style["base"])
    assert 1800 < int(half.sum()) < 2600 and not half[:, 63:].any()
    assert not _is(tank, style["shore"]).any() and not _is(tank, style["ripple"]).any()
    assert (tank[:, :63] == as_true[0][:, :63]).all(), "the lost half is not as true repaints it"
    assert not _is(as_false[0], style["base"]).any()  # (with false it stayed land)
    # ... and the right half, the bridge and the pond are the drawing, as with false
    assert (tank[:, 63:] == as_false[0][:, 63:]).all() and int(_is(tank, TANK_WATER).sum()) > 1800
    assert (pond == as_false[1]).all() and int(_is(pond, DRAWN_WATER).sum()) == 74 * 74
    assert len(report["bodies"]["repainted"]) == 1 and report["bodies"]["repainted"][0]["drawn_as_water"] == 0.0
    assert report["bodies"]["repainted"][0]["repainted_px"] == int(half.sum())
    # (the right half's water begins under the drawn bridge: a column of it is not drawn blue)
    assert len(report["bodies"]["left_as_drawn"]) == 2 and all(
        b["drawn_as_water"] > 0.95 for b in report["bodies"]["left_as_drawn"])
    assert report["round_plain_bodies"] == 1 and len(report["water_bodies"]) == 1
    # without "repaint_round_plain" the lost half is the same water: every lost body is painted plain
    # (true alone gives the half the shore band, which takes most of it)
    same, _, report = _tanks_with(tmp_path / "d", monkeypatch, paved, repaint_bodies="lost")
    assert (same == tank).all() and "round_plain_bodies" not in report
    banded, _, _ = _tanks_with(tmp_path / "e", monkeypatch, paved)
    assert int(_is(banded, style["shore"])[:, :63].sum()) > 500


def test_an_area_without_bodies_is_repainted_as_ever_when_the_lost_ones_are_asked_for(tmp_path, monkeypatch):
    nothing = lambda tmp_path, frames, frame, cam: None  # noqa: E731
    frames, usual, _ = _step_10(tmp_path / "a", monkeypatch, nothing)
    frames, done, report = _step_10(tmp_path / "b", monkeypatch, nothing, repaint_bodies="lost")
    for f in frames:
        assert (done / f"{f.name}.png").read_bytes() == (usual / f"{f.name}.png").read_bytes(), f.name
    assert report["bodies"] == {"repaint_bodies": "lost", "min_share": 0.5, "repainted": [], "left_as_drawn": [],
                                "not_judged": []}
    assert report["water_bodies"] == [] and 9000 <= report["water_px_repainted"] <= 10000  # the river alone


def test_a_dark_body_half_outside_the_frames_is_judged_by_what_the_frames_show(tmp_path, monkeypatch):
    # A pond at the lattice's right edge, 28 px of its width in the last frame and 32 px past it, nearly black
    # in the render (the photo's own water, not painted) and drawn as water in all the frame shows of it. Past
    # the frames the readers give black, which this pond's colour model takes for its water, and no drawing
    # drew: counted, 1,960 of 4,200 px are drawn (0.467) and a pond the model drew is repainted
    dark = (10, 12, 14)
    scene = _water_scene(lambda frames: [(_at(frames[1], 100, 30, 160, 100), [_at(frames[1], 100, 30, 128, 100)])],
                         river=False, color=dark)
    frames, done, report = _step_10(tmp_path, monkeypatch, scene, repaint_bodies="lost")
    f = frames[1]
    assert (f.col, f.row) == (3, 2) and max(g.col for g in frames) == 3  # nothing is kept to the right of it
    drawing = _rgb(tmp_path / "output" / "t" / "redraws" / "run1" / f"{f.name}.png")
    assert int(_is(drawing, DRAWN_WATER).sum()) == 28 * 70
    assert (_rgb(done / f"{f.name}.png") == drawing).all(), "a pond the model drew was repainted"
    x0, y0 = f.col * SIZE, f.row * SIZE
    assert report["bodies"]["repainted"] == [] and report["bodies"]["left_as_drawn"] == [
        {"area_px": 60 * 70, "bbox": [x0 + 100, y0 + 30, x0 + 160, y0 + 100], "render_water_px": 28 * 70,
         "drawn_as_water": 1.0, "water_by": "colour"}]
    # ... and the same pond drawn as land is lost, and repainted where the frame shows it
    land = _water_scene(lambda frames: [(_at(frames[1], 100, 30, 160, 100), [])], river=False, color=dark)
    frames, done, report = _step_10(tmp_path / "b", monkeypatch, land, repaint_bodies="lost")
    styled = _repainted(done / f"{frames[1].name}.png")
    assert styled[30:100, 100:].all() and int(styled.sum()) == 28 * 70
    assert [(b["render_water_px"], b["repainted_px"]) for b in report["bodies"]["repainted"]] == [(28 * 70, 28 * 70)]


# What the round's second review found in the setting (Nov. 26). Media's lost reach is mapped 34 px across
# (the fetched water file's polygon, with the creek's bed); the build confirmed and painted 11 px of that,
# and the body's colour model is the bed's. By that model the reach came back as a band three times as wide
# as the creek the render shows, in the shore tone, and would have been called lost even if the model had
# drawn the painted creek pixel for pixel.

BED = (85, 89, 82)  # the photo's dark creek bed beside the painted water: the colour model of Media's lost reach
PAVING, ROAD = (129, 129, 128), (112, 113, 116)  # the lost reach as the model drew it, and a road beside such paving


def _creek(drawn):
    """A reach as Media's lost one is rendered, in the third kept frame: the mapped polygon 70 px across (rows
    30..100), the build's painted water in the middle 20 px of it (rows 55..75), the photo's dark bed in the
    rest. drawn: the boxes (frame px) the drawing drew as water."""
    def scene(tmp_path, frames, frame, cam):
        f = frames[2]
        _water_scene(lambda frames: [(_at(f, 30, 30, 100, 100), [_at(f, *part) for part in drawn])], river=False)(
            tmp_path, frames, frame, cam)
        renders = tmp_path / "output" / "t" / "renders"
        _fill(renders, frames, _at(f, 30, 30, 100, 100), BED)
        _fill(renders, frames, _at(f, 30, 55, 100, 75), tuple(int(v) for v in BASE))
    return scene


def test_where_the_build_paints_its_water_a_body_is_the_painted_water_the_render_shows(tmp_path, monkeypatch):
    base = waterpaint.WATER_STYLE["base"]
    # the model drew the creek where the render shows its water, pixel for pixel: not lost, and left alone
    # (by the bed's colour model 1,400 of 4,900 px were drawn, 0.286, and the model's creek was painted over)
    frames, done, report = _step_10(tmp_path / "a", monkeypatch, _creek([(30, 55, 100, 75)]), water_paint=True,
                                    repaint_bodies="lost")
    f = frames[2]
    drawing = _rgb(tmp_path / "a" / "output" / "t" / "redraws" / "run1" / f"{f.name}.png")
    assert int(_is(drawing, DRAWN_WATER).sum()) == 1400
    assert (_rgb(done / f"{f.name}.png") == drawing).all(), "a creek drawn where the render shows it was repainted"
    assert report["bodies"]["repainted"] == [] and report["water_bodies"] == []
    assert [(b["render_water_px"], b["drawn_as_water"], b["water_by"]) for b in report["bodies"]["left_as_drawn"]] == [
        (1400, 1.0, "paint")]
    # the same creek drawn as land is lost, and comes back as wide as the render shows its water: its bed
    # stays as the model drew it
    frames, done, report = _step_10(tmp_path / "b", monkeypatch, _creek([]), water_paint=True, repaint_bodies="lost")
    after, styled = _rgb(done / f"{frames[2].name}.png"), _repainted(done / f"{frames[2].name}.png")
    assert _is(after, base)[55:75, 30:100].all() and int(styled.sum()) == 1400, "not the painted water, or more"
    assert _is(after, DRAWN)[~styled].all()
    (body,) = report["bodies"]["repainted"]
    assert (body["render_water_px"], body["repainted_px"], body["water_by"]) == (1400, 1400, "paint")
    assert [b["threshold"] for b in report["water_bodies"]] == [0.0]  # no colour is within it: the paint alone
    # an area that does not paint its water has the colour model alone, as ever: the bed's, which takes the
    # bed and not the creek in it
    frames, done, report = _step_10(tmp_path / "c", monkeypatch, _creek([]), repaint_bodies="lost")
    styled = _repainted(done / f"{frames[2].name}.png")
    (body,) = report["bodies"]["repainted"]
    assert body["water_by"] == "colour" and body["render_water_px"] == body["repainted_px"] == int(styled.sum()) == 3500
    assert styled[30:55, 30:100].all() and styled[75:100, 30:100].all() and not styled[55:75].any()
    assert [b["threshold"] for b in report["water_bodies"]] == [20.0]


def test_by_the_paint_keeps_the_model_of_a_body_the_render_shows_no_painted_water_of(tmp_path):
    rp = _script("10_repaint_water.py")
    a, b = box(0, 0, 10, 10), box(20, 0, 30, 10)
    models = [(a, np.array([1.0, 2.0, 3.0]), 25.0), (b, np.array([4.0, 5.0, 6.0]), 30.0)]
    asked = []

    def windows_of(given):
        asked.append([(g.wkb, t) for g, _, t in given])
        for g, _, _ in given:  # the render shows painted water of the second body alone
            yield g, 0, 0, 4, None, np.full((4, 4), g.equals(b))

    out = rp.by_the_paint(models, windows_of)
    assert asked == [[(a.wkb, 0.0), (b.wkb, 0.0)]] and rp.PAINT_ALONE == 0.0  # asked with the colour test off
    assert out[0] is models[0]
    assert out[1][0] is b and (out[1][1] == models[1][1]).all() and out[1][2] == 0.0


def _street_over(tmp_path, frames, frame, cam, x):
    """A local street (class 5 of the city's centre lines) down the first kept frame at x (frame px): where it
    crosses mapped water the repaint has a bridge band (pixelmedia.bridges)."""
    f = frames[0]
    lon, lat = frame.to_wgs84(*cam.screen_to_ground([f.x0 + x, f.x0 + x], [f.y0 - 20, f.y0 + SIZE + 20], 0.0))
    (tmp_path / "data" / "raw" / "t_streets.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"class": 5}, "geometry": {
            "type": "LineString", "coordinates": [[float(a), float(b)] for a, b in zip(lon, lat)]}}]}))


@pytest.mark.parametrize("x, where", [(24, "at the pond's edge: the pond beyond it is 48 px from the band and more"),
                                      (64, "through the pond's middle: no water 48 px from the band")])
def test_nothing_of_a_lost_body_is_painted_in_a_bridge_band(tmp_path, monkeypatch, x, where):
    # A pond the model drew as grey paving, crossed by a street the model drew as a grey road (the greys of
    # Media's lost reach and of the road beside it, 17 levels apart). In a bridge band the repaint keeps what
    # the drawing drew as river, by the colours the drawing has for the water round the band, and round the
    # band of a lost body the drawing has paving: the road passed for river and was painted (200 of its
    # 1,792 px). Every other test of this file has the bands off
    def scene(tmp_path, frames, frame, cam):
        # the pond is the river's rectangle of the first frame, which this area does not repaint as a river
        _water_scene(lambda frames: [(_at(frames[0], 14, 14, 114, 114), [])])(tmp_path, frames, frame, cam)
        _street_over(tmp_path, frames, frame, cam, x)
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(frames[0], 14, 14, 114, 114), PAVING)
        _fill(redraws, frames, _at(frames[0], x - 7, 0, x + 7, SIZE), ROAD)

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_river=False,
                                    repaint_bodies="lost", bridge_bands=True)
    rp = _script("10_repaint_water.py")
    f = frames[0]
    frame, cam, _ = _lattice()
    band = rp.protected(rp.bridges_for({"name": "t", "bridge_bands": True}, frame, cam, *mosaic_origin(frames)),
                        f.col * SIZE, f.row * SIZE, SIZE)
    pond = np.zeros((SIZE, SIZE), bool)
    pond[14:114, 14:114] = True
    assert band[14:114, x - 6:x + 6].all() and (pond & ~band).sum() > 2000  # the band is on the street; pond is left
    drawing = _rgb(tmp_path / "output" / "t" / "redraws" / "run1" / f"{f.name}.png")
    after, styled = _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    assert (after[band] == drawing[band]).all(), "something was painted in the bridge band"
    assert int(_is(after, ROAD).sum()) == int(_is(drawing, ROAD).sum()) == 14 * SIZE
    # the pond outside the band is water again, in the base colour alone
    assert (styled == (pond & ~band)).all() and _is(after, waterpaint.WATER_STYLE["base"])[styled].all()
    # the report counts what the frame's file shows, and the frame did not wait for a river's colours: it
    # has no river
    (body,) = report["bodies"]["repainted"]
    assert body["render_water_px"] == 100 * 100 and body["repainted_px"] == int(styled.sum())
    assert report["water_px_repainted"] == int(styled.sum())
    assert report["bridge_fallback"] == {"frames": [], "no_nearby_sample": []}


def test_a_lost_body_is_no_witness_of_the_rivers_drawn_colours(tmp_path, monkeypatch):
    # An area that repaints its river. The river of the first frame lies wholly in a bridge band, so the band
    # is settled with the river's drawn colours from the nearest frames (bridges.SampleBank). In the next
    # frame lies a pond the model drew as land: its pixels are land in the drawing, and banked as drawn river
    # they changed 384 px of the river's frame (the drawn bridge was painted where it has the land's colour)
    def scene(tmp_path, frames, frame, cam):
        _water_scene(lambda frames: [(_at(frames[1], 30, 30, 100, 100), [])])(tmp_path, frames, frame, cam)
        _street_over(tmp_path, frames, frame, cam, 64)
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(frames[0], 14, 14, 114, 114), DRAWN_WATER)  # the river, drawn as water
        _fill(redraws, frames, _at(frames[0], 57, 0, 71, SIZE), DRAWN)         # its bridge, drawn in the land's colour

    frames, as_false, _ = _step_10(tmp_path / "a", monkeypatch, scene, water_paint=True, repaint_bodies=False,
                                   bridge_bands=True)
    frames, as_lost, report = _step_10(tmp_path / "b", monkeypatch, scene, water_paint=True, repaint_bodies="lost",
                                       bridge_bands=True)
    river, pond = frames[0], frames[1]
    assert _repainted(as_lost / f"{pond.name}.png")[30:100, 30:100].all() and len(report["bodies"]["repainted"]) == 1
    assert (as_lost / f"{river.name}.png").read_bytes() == (as_false / f"{river.name}.png").read_bytes()
    assert int(_is(_rgb(as_lost / f"{river.name}.png"), DRAWN)[14:114, 57:71].sum()) == 1400  # the bridge, as drawn


# ---------------------------------------------------------------- a body without a colour model
#
# A water too narrow or too small for a colour model (nothing is left of it 5 px inside its outline) stayed as
# drawn in every setting. Media has five such of which the render shows painted water, and its first styled
# drawing lost four of them: a brook, two pools, a pair of basins (round R2, Nov. 26). Where the build paints
# its water, "lost" judges such a body by the painted water the render shows of it and repaints one the
# drawing lost, as it does a body with a model. Two rules are its own: it is judged in its polygon (by the
# water blue the drawing has there, on the render's water or beside it), and only when the render shows its
# painted water as an area, somewhere 5 px wide: the trial on Media repainted a brook of which the render has
# 243 px in the painted colours, in 29 crumbs, as a row of specks on the path the drawing drew in its place.
# (A brook, a line the render shows painted water along, is judged all the same since round P2, and given back
# where the drawing drew a line in its place: the tests from _brook_in_crumbs on.)
# What "lost" does not judge its report names, each with the reason.

NARROW = (20, 60, 110, 68)  # in a frame's own pixels: 90 x 8 px, 720 px of water and no colour model
# Why a body without a colour model is not judged when its painted water is no area, in the report's words: what
# the test asks (a square along the pixel rows), where "5 px wide" said less of a water that runs diagonally
NO_AREA = "no colour model, and no painted water in the render that a square of 5 px fits into"


def _narrow(drawn=(), mapped=NARROW, painted=None, at=1, river=True):
    """A scene for _step_10 with one water without a colour model, in the kept frame `at`: `mapped` the box of
    its polygon (frame px), `painted` the box the build painted of it (all of it unless given, nothing of it
    with (); the rest of the polygon is lawn in the render), `drawn` the boxes the drawing drew as water."""
    def scene(tmp_path, frames, frame, cam):
        f = frames[at]
        _water_scene(lambda frames: [(_at(f, *mapped), [_at(f, *part) for part in drawn])], river=river)(
            tmp_path, frames, frame, cam)
        if painted is not None:
            renders = tmp_path / "output" / "t" / "renders"
            _fill(renders, frames, _at(f, *mapped), LAWN)
            if painted:
                _fill(renders, frames, _at(f, *painted), tuple(int(v) for v in BASE))
    return scene


def _drawing(tmp_path, f):
    return _rgb(tmp_path / "output" / "t" / "redraws" / "run1" / f"{f.name}.png")


# A pond the model drew as land in the third frame, and in the second a mapped water 8 px across, painted by the
# build and drawn as land too
POND_AND_NARROW = _water_scene(lambda frames: [(_at(frames[2], 30, 30, 100, 100), []), (_at(frames[1], *NARROW), [])])


def test_a_body_without_a_colour_model_that_the_drawing_lost_is_repainted(tmp_path, monkeypatch, capsys):
    frames, done, report = _step_10(tmp_path, monkeypatch, POND_AND_NARROW, water_paint=True, repaint_bodies="lost")
    river, narrow, pond = frames
    drawing = _drawing(tmp_path, narrow)
    after, styled = _rgb(done / f"{narrow.name}.png"), _repainted(done / f"{narrow.name}.png")
    # the narrow water is water again, where the render shows it painted and in the base colour alone (a
    # shore band of 4 px on each side would be all of it)
    assert styled[60:68, 20:110].all() and int(styled.sum()) == 720, "the narrow water was not repainted"
    assert _is(after, waterpaint.WATER_STYLE["base"])[styled].all() and (after[~styled] == drawing[~styled]).all()
    # it is named and counted after the pond, which is judged and reported as it always was
    (nx, ny), (px, py) = (narrow.col * SIZE, narrow.row * SIZE), (pond.col * SIZE, pond.row * SIZE)
    assert report["bodies"] == {"repaint_bodies": "lost", "min_share": 0.5, "repainted": [
        {"area_px": 4900, "bbox": [px + 30, py + 30, px + 100, py + 100], "render_water_px": 4900,
         "drawn_as_water": 0.0, "water_by": "paint", "drawn_in_a_tint": 0.0, "repainted_px": 4900,
         "frames": [pond.name]},
        {"area_px": 720, "bbox": [nx + 20, ny + 60, nx + 110, ny + 68], "render_water_px": 720, "drawn_as_water": 0.0,
         "water_by": "paint", "colour_model": False, "drawn_in_polygon_px": 0, "drawn_in_a_tint": 0.0,
         "repainted_px": 720, "frames": [narrow.name]}], "left_as_drawn": [], "not_judged": []}
    # its colour model is the paint alone: no median, and a threshold that no colour is within
    assert report["water_bodies"] == [{"median_rgb": list(map(float, BASE)), "threshold": 0.0, "area_px": 4900},
                                      {"median_rgb": None, "threshold": 0.0, "area_px": 720}]
    assert report["water_px_repainted"] == int(_repainted(done / f"{river.name}.png").sum()) + 4900 + 720
    assert report["invented_water"] == {"blobs": [], "frames_rewritten": [], "min_area_px": 400}
    said = capsys.readouterr().out
    assert "bodies the drawing lost: 2 of 2 repainted" in said and "not judged" not in said


@pytest.mark.parametrize("value, pond_px", [(True, 4900), (False, 0), ("grow", 4900)])
def test_no_other_setting_repaints_a_body_without_a_colour_model(tmp_path, monkeypatch, value, pond_px):
    # true repaints where a colour model takes the render, "grow" grows a body that has one, false repaints
    # no body: the narrow water stays as drawn in all three, and their reports know nothing of it
    frames, done, report = _step_10(tmp_path, monkeypatch, POND_AND_NARROW, water_paint=True, repaint_bodies=value)
    narrow, pond = frames[1], frames[2]
    assert (_rgb(done / f"{narrow.name}.png") == _drawing(tmp_path, narrow)).all()
    assert int(_repainted(done / f"{pond.name}.png").sum()) == pond_px
    assert [b["area_px"] for b in report["water_bodies"]] == ([] if value is False else [4900])
    assert "not_judged" not in report.get("bodies", {}) and "colour_model" not in json.dumps(report)


def test_a_body_without_a_colour_model_that_the_drawing_drew_is_left_as_drawn(tmp_path, monkeypatch, capsys):
    frames, done, report = _step_10(tmp_path, monkeypatch, _narrow(drawn=[NARROW]), water_paint=True,
                                    repaint_bodies="lost")
    f = frames[1]
    x0, y0 = f.col * SIZE, f.row * SIZE
    drawing = _drawing(tmp_path, f)
    assert int(_is(drawing, DRAWN_WATER).sum()) == 720 and (_rgb(done / f"{f.name}.png") == drawing).all()
    assert report["bodies"]["left_as_drawn"] == [
        {"area_px": 720, "bbox": [x0 + 20, y0 + 60, x0 + 110, y0 + 68], "render_water_px": 720, "drawn_as_water": 1.0,
         "water_by": "paint", "colour_model": False, "drawn_in_polygon_px": 720}]
    assert report["bodies"]["repainted"] == [] and report["bodies"]["not_judged"] == [] and report["water_bodies"] == []
    said = capsys.readouterr().out
    assert "bodies the drawing lost" not in said and "left as drawn" not in said


# A water mapped with its bed, 11 px across, of which the build painted a creek of 5 px (450 px)
MAPPED_BED, PAINTED_CREEK = (20, 58, 110, 69), (20, 59, 110, 64)


@pytest.mark.parametrize("drawn, on_water, in_polygon, lost", [
    ((), 0.0, 0, True),                     # drawn as land
    ((20, 59, 64, 64), 0.489, 220, True),   # 44 of the creek's 90 columns drawn where the render shows them
    ((20, 59, 65, 64), 0.5, 225, False),    # 45: half is not under half
    ((20, 64, 110, 69), 0.0, 450, False),   # the whole creek drawn 5 px beside the render's, in its bed
    ((20, 64, 65, 69), 0.0, 225, False),    # half of it drawn there
    ((20, 64, 64, 69), 0.0, 220, True),     # under half of it
    ((20, 72, 110, 77), 0.0, 0, True),      # the whole creek drawn 13 px beside: outside the mapped bed
])
def test_a_body_without_a_colour_model_is_judged_in_its_polygon(tmp_path, monkeypatch, capsys, drawn, on_water,
                                                               in_polygon, lost):
    # The model does not place a thing to the pixel, and this water is 5 px across: drawn 5 px beside the
    # render's, none of it is drawn where the render shows it. Pixel for pixel it would be lost, and painted a
    # second time beside the drawing's own. It is lost when the water blue the drawing has anywhere in its
    # polygon is under half of the painted water (450 px here: under 225)
    scene = _narrow(drawn=[drawn] if drawn else [], mapped=MAPPED_BED, painted=PAINTED_CREEK)
    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    f = frames[1]
    drawing = _drawing(tmp_path, f)
    after, styled = _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    (body,) = report["bodies"]["repainted" if lost else "left_as_drawn"]
    assert (body["render_water_px"], body["drawn_as_water"], body["drawn_in_polygon_px"]) == (450, on_water, in_polygon)
    assert len(report["bodies"]["repainted"]) == int(lost) and report["bodies"]["not_judged"] == []
    said = capsys.readouterr().out
    if lost:
        # repainted where the render shows the creek's painted water, and nowhere else: its bed stays as drawn,
        # and so does water the drawing drew outside the bed
        assert styled[59:64, 20:110].all() and int(styled.sum()) == 450 and (after[~styled] == drawing[~styled]).all()
        assert _is(after, waterpaint.WATER_STYLE["base"])[styled].all() and body["repainted_px"] == 450
    else:
        assert (after == drawing).all(), "a creek the drawing drew was painted a second time"
    # a body kept by the water drawn beside its own is said to be, and not called "not water in the drawing"
    assert ("bodies without a colour model left as drawn: of 1 under 50%" in said) == (not lost and on_water < 0.5)
    assert "are not water in the drawing" not in said


@pytest.mark.parametrize("painted, px, judged", [
    ((20, 60, 25, 65), 25, True),    # a square of 5 px: the smallest area
    ((20, 60, 24, 68), 32, False),   # more pixels, 4 px wide: no square of 5 px fits
    ((20, 60, 50, 64), 120, False),  # a line 30 px long and 4 px across
    ((20, 60, 23, 68), 24, False),
    ((), 0, False),                  # a body the build did not confirm
])
def test_a_body_without_a_colour_model_is_judged_when_its_painted_water_is_an_area(tmp_path, monkeypatch, capsys,
                                                                                  painted, px, judged):
    # A mapped water of 240 px of which the render shows this much in the painted colours. Painted water is an
    # area from 5 px across (waterpaint.PAINT_MIN_WIDTH_PX, as the invented-water pass takes it); pixels in the
    # paint's colours that are nowhere that wide are no water of which one could say that the drawing lost it,
    # and none to paint into a drawing. It is the width that counts, not the number of pixels
    scene = _narrow(mapped=(20, 60, 50, 68), painted=painted)
    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    f = frames[1]
    x0, y0 = f.col * SIZE, f.row * SIZE
    styled = _repainted(done / f"{f.name}.png")
    if judged:
        assert styled[60:65, 20:25].all() and int(styled.sum()) == 25
        assert [(b["render_water_px"], b["repainted_px"]) for b in report["bodies"]["repainted"]] == [(25, 25)]
        assert report["bodies"]["not_judged"] == []
    else:
        assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all(), "painted water that is no area was repainted"
        assert not styled.any() and report["bodies"]["repainted"] == [] and report["bodies"]["left_as_drawn"] == []
        assert report["water_bodies"] == []
        entry = {"area_px": 240, "bbox": [x0 + 20, y0 + 60, x0 + 50, y0 + 68], "render_water_px": px}
        if px:
            entry["drawn_as_water"] = 0.0
        assert report["bodies"]["not_judged"] == [
            {**entry, "why": NO_AREA}]
        assert (f"mapped water not judged and left as drawn: 1 (1: {NO_AREA}). Of {int(px > 0)} of them the render "
                "shows painted water that is not water in the drawing") in capsys.readouterr().out


# Media's brook (trial of Nov. 26): mapped with its bed, some 3 px across in the render, and of its painted water
# only crumbs are in the painted colours (243 px in 29 pieces, the largest 44 px, no square of 3 px fits into
# them). The drawing has a grey path in its place. Repainted, the crumbs were a row of slate specks on that path.
# Here: four dashes of 14 x 3 px and a speck of 2 px in the bed of 90 x 11 px, 170 px of painted water, more than
# the pool of 25 px that is judged, and nowhere 5 px wide
CRUMBS = [(24, 62, 38, 65), (46, 63, 60, 66), (68, 62, 82, 65), (90, 63, 104, 66), (40, 60, 42, 61)]
PATH = (20, 60, 110, 67)  # the grey path the drawing has in the brook's place, 90 x 7 px
# Why a line is not judged, in the report's words (round P2: the notes at LINE_MAX_WIDTH_PX in the script)
NO_WATER_ALONG = "no colour model, a line, and painted water in the render along under 75% of it"
NO_LINE_DRAWN = ("no colour model, a line with painted water along it in the render, and no line in the drawing "
                 "along 75% of it")


def _brook_in_crumbs(more=lambda frames: [], path=PATH, crumbs=CRUMBS, bed=MAPPED_BED, at=1, river=True,
                     path_colour=PAVING):
    """A scene for _step_10: the bed `bed` in the kept frame `at`, `crumbs` the build's paint in it, and a grey
    path (`path`, in `path_colour`; None for none: open ground) where the drawing has the brook. more(frames):
    further bodies, as _water_scene takes them. Boxes in the frame's own pixels; they may reach into the next."""
    def scene(tmp_path, frames, frame, cam):
        f = frames[at]
        _water_scene(lambda frames: [(_at(f, *bed), [])] + more(frames), river=river)(tmp_path, frames, frame, cam)
        renders = tmp_path / "output" / "t" / "renders"
        _fill(renders, frames, _at(f, *bed), LAWN)
        for dash in crumbs:
            _fill(renders, frames, _at(f, *dash), tuple(int(v) for v in BASE))
        if path:
            _fill(tmp_path / "output" / "t" / "redraws" / "run1", frames, _at(f, *path), path_colour)
    return scene


# A brook is given back as one line (round P2, Nov. 26). The rule of the area left Media's brook a grey path, and
# its crumbs must not be painted. But the body is a line (nowhere 15 px across, 60 px long or more), the render
# shows painted water along it (three quarters of its polygon and more lie within 16 px of a crumb), and the
# drawing drew a line in its place: that line is recoloured, whole, in the base colour alone. On Media 3,714 px
# in one piece where the drawing had the path, beside 243 px of crumbs.


def test_a_brook_the_render_shows_in_crumbs_is_recoloured_whole_where_the_drawing_drew_it_and_its_crumbs_are_not_painted(
        tmp_path, monkeypatch, capsys):
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(), water_paint=True, repaint_bodies="lost")
    f = frames[1]
    x0, y0 = f.col * SIZE, f.row * SIZE
    drawing, after, styled = _drawing(tmp_path, f), _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    path = np.zeros((SIZE, SIZE), bool)
    path[60:67, 20:110] = True
    # not the crumbs (170 px in five pieces): the path the drawing has in the brook's place, all of it and
    # nothing else, in the base colour alone
    assert (styled == path).all(), "the brook is not the line the drawing drew in its place"
    assert _is(after, waterpaint.WATER_STYLE["base"])[styled].all() and (after[~styled] == drawing[~styled]).all()
    assert _is(drawing, PAVING)[path].all() and int(path.sum()) == 630
    # the report names it among the repainted, says that it was told as a line and by which shares, and has no
    # colour model for it: its water is not the painted water the render shows
    assert report["bodies"] == {"repaint_bodies": "lost", "min_share": 0.5, "repainted": [
        {"area_px": 990, "bbox": [x0 + 20, y0 + 58, x0 + 110, y0 + 69], "render_water_px": 170, "drawn_as_water": 0.0,
         "water_by": "paint", "colour_model": False, "drawn_in_polygon_px": 0,
         "line": {"painted_along": 1.0, "drawn_along": 1.0}, "drawn_in_a_tint": 0.0, "repainted_px": 630,
         "frames": [f.name]}], "left_as_drawn": [], "not_judged": []}
    assert report["water_bodies"] == []
    assert report["water_px_repainted"] == int(_repainted(done / f"{frames[0].name}.png").sum()) + 630
    assert report["invented_water"] == {"blobs": [], "frames_rewritten": [], "min_area_px": 400}
    said = capsys.readouterr().out
    assert "bodies the drawing lost: 1 of 1 repainted" in said and "not judged" not in said
    # the first line does not say of a line that it was repainted where the render shows its water: the next does
    assert ("bodies the drawing lost: 1 of 1 repainted the lines among them as the next line says, the others where "
            "the render shows their water (under 50% of it was drawn blue), mosaic px: ") in said
    assert ("bodies the drawing lost: 1 of them a line the render shows painted water along, repainted where the "
            f"drawing drew a line in its place, mosaic px: [[{x0 + 20}, {y0 + 58}, {x0 + 110}, {y0 + 69}]]") in said


def test_a_brook_in_crumbs_with_no_line_in_the_drawing_is_left_as_drawn_and_named(tmp_path, monkeypatch, capsys):
    # The same brook in a drawing that drew open ground in its place: there is nothing to recolour, the crumbs
    # are not painted, and the report says why, with the two shares
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(path=None), water_paint=True,
                                    repaint_bodies="lost")
    f = frames[1]
    x0, y0 = f.col * SIZE, f.row * SIZE
    assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all(), "the crumbs were painted into the drawing"
    assert report["bodies"]["repainted"] == [] and report["bodies"]["left_as_drawn"] == []
    assert report["water_bodies"] == []
    assert report["water_px_repainted"] == int(_repainted(done / f"{frames[0].name}.png").sum())  # the river alone
    assert report["bodies"]["not_judged"] == [
        {"area_px": 990, "bbox": [x0 + 20, y0 + 58, x0 + 110, y0 + 69], "render_water_px": 170, "drawn_as_water": 0.0,
         "why": NO_LINE_DRAWN, "line": {"painted_along": 1.0, "drawn_along": 0.0}}]
    # the line of the run names it among the waters the drawing does not show
    assert ("Of 1 of them the render shows painted water that is not water in the drawing, mosaic px: "
            f"[[{x0 + 20}, {y0 + 58}, {x0 + 110}, {y0 + 69}]]") in capsys.readouterr().out


def test_each_water_that_is_not_judged_is_named_with_its_own_reason(tmp_path, monkeypatch, capsys):
    # The brook in crumbs that the drawing drew as open ground, a mapped water of 196 px that the drawing lost,
    # and one of 196 px that it drew: three entries, two reasons, and the line of the run counts each reason and
    # names the two the drawing does not show
    more = lambda frames: [(_at(frames[2], 30, 30, 44, 44), []),  # noqa: E731
                           (_at(frames[2], 70, 30, 84, 44), [_at(frames[2], 70, 30, 84, 44)])]
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(more, path=None), water_paint=True,
                                    repaint_bodies="lost")
    (bx, by), (sx, sy) = (frames[1].col * SIZE, frames[1].row * SIZE), (frames[2].col * SIZE, frames[2].row * SIZE)
    thin, small = NO_LINE_DRAWN, "under 200 px on the map: no body for the repaint"
    assert report["bodies"]["not_judged"] == [
        {"area_px": 990, "bbox": [bx + 20, by + 58, bx + 110, by + 69], "render_water_px": 170, "drawn_as_water": 0.0,
         "why": thin, "line": {"painted_along": 1.0, "drawn_along": 0.0}},
        {"area_px": 196, "bbox": [sx + 30, sy + 30, sx + 44, sy + 44], "render_water_px": 196, "drawn_as_water": 0.0,
         "why": small},
        {"area_px": 196, "bbox": [sx + 70, sy + 30, sx + 84, sy + 44], "render_water_px": 196, "drawn_as_water": 1.0,
         "why": small}]
    assert report["bodies"]["repainted"] == [] and report["bodies"]["left_as_drawn"] == []
    for f in frames[1:]:
        assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all(), f.name
    assert (f"mapped water not judged and left as drawn: 3 (1: {thin}; 2: {small}). Of 2 of them the render shows "
            f"painted water that is not water in the drawing, mosaic px: [[{bx + 20}, {by + 58}, {bx + 110}, {by + 69}], "
            f"[{sx + 30}, {sy + 30}, {sx + 44}, {sy + 44}]]") in capsys.readouterr().out


def test_a_line_the_build_painted_nothing_of_is_named_as_it_was(tmp_path, monkeypatch):
    # A mapped brook of which the render shows no painted water at all (the build did not confirm it) is not
    # asked whether it is a line: not judged, for the reason of every body without painted water that is an area
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(crumbs=[]), water_paint=True,
                                    repaint_bodies="lost")
    f = frames[1]
    x0, y0 = f.col * SIZE, f.row * SIZE
    assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all()
    assert report["bodies"]["repainted"] == [] and report["bodies"]["not_judged"] == [
        {"area_px": 990, "bbox": [x0 + 20, y0 + 58, x0 + 110, y0 + 69], "render_water_px": 0, "why": NO_AREA}]


@pytest.mark.parametrize("value", [True, False, "grow"])
def test_no_other_setting_gives_a_brook_back(tmp_path, monkeypatch, value):
    # true, false and "grow" know no line: the brook stays the path the drawing drew, and their reports say
    # nothing of it
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(), water_paint=True, repaint_bodies=value)
    f = frames[1]
    assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all()
    assert report["water_bodies"] == [] and "line" not in json.dumps(report)


def test_an_area_that_paints_no_water_gives_no_brook_back(tmp_path, monkeypatch):
    # Without "water_paint" the crumbs are no water the build painted: the brook cannot be judged, as ever
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(), repaint_bodies="lost")
    f = frames[1]
    x0, y0 = f.col * SIZE, f.row * SIZE
    assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all()
    assert report["bodies"]["repainted"] == [] and report["bodies"]["not_judged"] == [
        {"area_px": 990, "bbox": [x0 + 20, y0 + 58, x0 + 110, y0 + 69], "render_water_px": 0,
         "why": "no colour model, and the area's build paints no water"}]
    assert "line" not in json.dumps(report)


def test_a_brook_the_drawing_drew_blue_is_left_as_drawn(tmp_path, monkeypatch, capsys):
    # Media's plain drawing drew the brook as water. A line is lost by the rule of every body without a colour
    # model: here the drawing has 90 px of water blue in the bed (a brook 1 px across), which is half of the
    # 170 px of painted water and more: kept, to the pixel, and reported among the bodies left as drawn
    def scene(tmp_path, frames, frame, cam):
        _brook_in_crumbs()(tmp_path, frames, frame, cam)
        _fill(tmp_path / "output" / "t" / "redraws" / "run1", frames, _at(frames[1], 20, 63, 110, 64), DRAWN_WATER)

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    f = frames[1]
    x0, y0 = f.col * SIZE, f.row * SIZE
    assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all(), "a brook the drawing drew was painted over"
    assert report["bodies"]["repainted"] == [] and report["bodies"]["not_judged"] == []
    assert report["bodies"]["left_as_drawn"] == [
        {"area_px": 990, "bbox": [x0 + 20, y0 + 58, x0 + 110, y0 + 69], "render_water_px": 170, "drawn_as_water": 0.329,
         "water_by": "paint", "colour_model": False, "drawn_in_polygon_px": 90, "line": {"painted_along": 1.0}}]
    assert "a line the render shows" not in capsys.readouterr().out


@pytest.mark.parametrize("crumbs, along, judged", [
    (CRUMBS[:3], 0.87, True),                  # the bed's last 12 columns are over 16 px from the third dash
    ([(24, 62, 38, 65), (46, 63, 60, 66)], 0.62, False),  # two dashes: painted water along under 75%
    ([(46, 63, 60, 66)], 0.51, False),         # one
    ([(20, 62, 26, 65), (104, 62, 110, 65)], 0.49, False),  # one at each end
])
def test_a_line_is_judged_when_the_render_shows_painted_water_along_three_quarters_of_it(tmp_path, monkeypatch,
                                                                                        crumbs, along, judged):
    # Painted water along the line: the share of its polygon that lies within 16 px of a painted pixel (here
    # to a hundredth: the bed's outline is a matter of the raster; the share to the pixel is
    # test_a_line_is_judged_from_three_quarters_of_it). A bed with a painted pool at one end has water there and
    # not along it: left as drawn, and named
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(crumbs=crumbs), water_paint=True,
                                    repaint_bodies="lost")
    f = frames[1]
    styled = _repainted(done / f"{f.name}.png")
    if judged:
        (body,) = report["bodies"]["repainted"]
        assert body["line"] == {"painted_along": pytest.approx(along, abs=0.012), "drawn_along": 1.0}
        assert int(styled.sum()) == 630 == body["repainted_px"] and styled[60:67, 20:110].all()
    else:
        assert not styled.any() and (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all()
        (entry,) = report["bodies"]["not_judged"]
        assert (entry["why"], entry["line"]) == (NO_WATER_ALONG, {"painted_along": pytest.approx(along, abs=0.012)})
        assert report["bodies"]["repainted"] == []


class _Flat:
    """A drawing for lost_without_model called by hand: a picture, shown everywhere."""

    def __init__(self, picture):
        self.picture = picture

    def shown(self, x0, y0, w, h):
        return np.ones((h, w), bool)

    def region(self, x0, y0, w, h):
        return self.picture[y0:y0 + h, x0:x0 + w]


def _judge_line(g, water, picture, keep=None, canopy=None):
    """lost_without_model for one body in a window that is the whole picture."""
    rp = _script("10_repaint_water.py")
    h, w = water.shape
    assert h == w
    keep = np.zeros((h, w), bool) if keep is None else keep
    return rp.lost_without_model([g], lambda models: [(m[0], 0, 0, w, keep, water) for m in models], _Flat(picture),
                                 lambda x0, y0, w, h: np.zeros((h, w), bool) if canopy is None else canopy)


def test_a_line_is_judged_from_three_quarters_of_it():
    # To the pixel: a bed of 100 columns as the repaint rasters it, a path the drawing drew on it, and one long
    # crumb of painted water 2 px across from the bed's left end. With 58 columns of crumb the painted water lies
    # along 74 of the bed's columns (16 px beyond its end), with 59 along 75: three quarters are enough
    g = box(10, 30, 109, 36)
    inside = waterpaint.rasterize_view(g, 0, 0, 1.0, 160, 160)
    assert int(inside.any(axis=0).sum()) == 100 and inside[30:36, 10:110].all()
    picture = np.full((160, 160, 3), GROUND, np.uint8)
    picture[inside] = PATH_GREY
    for length, share in ((58, 0.74), (59, 0.75)):
        water = _masks((10, 32, 10 + length, 34), shape=(160, 160))
        judged, few, lines = _judge_line(g, water, picture)
        if share >= 0.75:
            ((body, entry, lost),) = judged
            assert body is g and lost and few == [] and entry["line"] == {"painted_along": share, "drawn_along": 1.0}
            # the third list: the lost line with what the drawing drew in its place, as pieces_in_view takes it
            ((line, x0, y0, mask, seen),) = lines
            assert line is g and (x0, y0, seen) == (0, 0, 2 * length) and (mask == inside).all()
        else:
            assert judged == [] and lines == [] and [(e["why"], e["line"]) for e in few] == [
                (NO_WATER_ALONG, {"painted_along": share})]


def test_a_drawn_line_is_taken_from_three_quarters_of_the_brook():
    # To the pixel, the same bed with painted water along 98 of its columns, and a path the drawing drew from
    # the bed's left end only: 58 columns of path run along 74 columns of the bed (a dash: left as drawn), 59
    # along 75 (recoloured). Three of the four crumbs lie on the path, so its grey is the colour the drawing
    # has where the render shows the water
    g = box(10, 30, 109, 36)
    inside = waterpaint.rasterize_view(g, 0, 0, 1.0, 160, 160)
    water = _masks((12, 32, 26, 34), (30, 32, 44, 34), (48, 32, 62, 34), (96, 32, 108, 34), shape=(160, 160))
    for length, share in ((58, 0.74), (59, 0.75)):
        path = inside & (np.arange(160) < 10 + length)[None, :]
        picture = np.full((160, 160, 3), GROUND, np.uint8)
        picture[path] = PATH_GREY
        judged, few, lines = _judge_line(g, water, picture)
        told = {"painted_along": 0.98, "drawn_along": share}
        if share >= 0.75:
            ((_, entry, lost),) = judged
            ((_, _, _, mask, _),) = lines
            assert lost and few == [] and entry["line"] == told and (mask == path).all()
        else:
            assert judged == [] and lines == [] and [(e["why"], e["line"]) for e in few] == [(NO_LINE_DRAWN, told)]


def test_a_lost_line_is_taken_as_far_as_8_px_beyond_its_polygon():
    # The model draws a thing wider than the map has it, and a few px beside. A path that leaves the brook (here
    # at a right angle, 7 px across) is the brook's for 8 px from the polygon and a path from there on
    g = box(10, 30, 110, 36)
    inside = waterpaint.rasterize_view(g, 0, 0, 1.0, 160, 160)
    bottom = int(np.nonzero(inside.any(axis=1))[0].max())  # the polygon's last row as it is rastered
    picture = np.full((160, 160, 3), GROUND, np.uint8)
    picture[inside] = PATH_GREY
    picture[bottom + 1:100, 60:67] = PATH_GREY
    water = _masks((12, 32, 26, 34), (40, 32, 54, 34), (68, 32, 82, 34), (96, 32, 108, 34), shape=(160, 160))
    judged, few, lines = _judge_line(g, water, picture)
    ((_, _, _, mask, _),) = lines
    assert (mask[:bottom + 1] == inside[:bottom + 1]).all() and mask[bottom + 1:bottom + 9, 60:67].all()
    assert not mask[bottom + 9:].any() and int(mask.sum()) == int(inside.sum()) + 8 * 7


def test_a_dark_line_at_the_edge_of_the_frames_is_not_cut_by_what_no_frame_shows():
    # Where no frame shows anything a reader gives black. For a brook the drawing drew as a dark line that black
    # is of the line's colour and an area: taken for one, it would cost the line its last 16 px before the edge
    g = box(10, 30, 110, 36)
    inside = waterpaint.rasterize_view(g, 0, 0, 1.0, 160, 160)
    water = _masks((12, 32, 26, 34), (40, 32, 54, 34), (68, 32, 82, 34), (96, 32, 108, 34), shape=(160, 160))
    rp = _script("10_repaint_water.py")

    class Half(_Flat):
        def shown(self, x0, y0, w, h):
            out = np.zeros((h, w), bool)
            out[:, :80] = True
            return out

    picture = np.zeros((160, 160, 3), np.uint8)
    picture[:, :80] = GROUND
    picture[inside & (np.arange(160) < 80)[None, :]] = (9, 10, 12)
    judged, few, lines = rp.lost_without_model(
        [g], lambda models: [(m[0], 0, 0, 160, np.zeros((160, 160), bool), water) for m in models], Half(picture),
        lambda x0, y0, w, h: np.zeros((h, w), bool))
    ((_, _, _, mask, seen),) = lines
    shown_line = inside & (np.arange(160) < 80)[None, :]
    assert (mask == shown_line).all() and seen == int(water[:, :80].sum())
    ((_, entry, lost),) = judged
    assert lost and entry["line"] == {"painted_along": 1.0, "drawn_along": 1.0} and few == []


def test_patches_of_the_crumbs_colour_on_ground_in_two_tones_are_no_line():
    # A drawing that drew a lawn in two tones in the brook's place: the crumbs of painted water fall on patches
    # of one tone (20 x 7 px each, 6 px of the other tone between them), which are of "the colour the drawing
    # has at the painted water", are no area, hold an area each, and together lie along the whole bed. They are
    # no line: the one that runs along most runs along 52 of the bed's 100 columns. Nothing is recoloured (it
    # would be blue patches on a lawn), and the body is named. On drawing 4, the real brook's polygon and
    # crumbs laid over a lawn came out as 3,322 px of speckle in 5 pieces before this rule
    g = box(10, 30, 109, 36)
    inside = waterpaint.rasterize_view(g, 0, 0, 1.0, 160, 160)
    patches = _masks((10, 30, 30, 37), (36, 30, 56, 37), (62, 30, 82, 37), (88, 30, 108, 37), shape=(160, 160))
    water = _masks((12, 32, 26, 34), (38, 32, 52, 34), (64, 32, 78, 34), (90, 32, 104, 34), shape=(160, 160))
    light, dark = (120, 150, 90), (95, 125, 70)            # a lawn's two tones, 25 counts apart
    picture = np.full((160, 160, 3), light, np.uint8)
    picture[patches] = dark
    judged, few, lines = _judge_line(g, water, picture)
    assert judged == [] and lines == []
    assert [(e["why"], e["line"]) for e in few] == [(NO_LINE_DRAWN, {"painted_along": 1.0, "drawn_along": 0.52})]
    # The same patches with the 6 px between them in the darker tone too: one piece from end to end, a line
    picture[30:37, 10:108] = dark
    judged, few, lines = _judge_line(g, water, picture)
    ((_, entry, lost),) = judged
    ((_, _, _, mask, _),) = lines
    assert lost and few == [] and entry["line"] == {"painted_along": 1.0, "drawn_along": 1.0}
    assert (mask == _masks((10, 30, 108, 37), shape=(160, 160))).all() and inside[30:36, 10:108].all()


def test_of_what_the_drawing_drew_the_one_piece_that_runs_along_most_is_the_line_and_it_alone_is_painted():
    rp = _script("10_repaint_water.py")
    free = _masks((20, 30, 140, 36))                       # a line of 120 x 6 px
    long_thin, short_wide = _masks((20, 31, 122, 34)), _masks((128, 24, 140, 38))   # 306 px along it, 168 px at its end
    piece, share = rp.one_line(long_thin | short_wide, free)
    assert (piece == long_thin).all() and share == rp.along_line(long_thin, free) == 0.983
    # ... by the share it runs along, not by its size: a blob with more pixels at the line's end is not the line
    blob = _masks((126, 20, 140, 46))                      # 364 px
    piece, share = rp.one_line(long_thin | blob, free)
    assert int(blob.sum()) > int(long_thin.sum()) and (piece == long_thin).all() and share == 0.983
    # of two that run along the same share, the one with more pixels; nothing, of nothing
    a, b = _masks((20, 30, 60, 33)), _masks((100, 30, 140, 36))
    assert rp.along_line(a, free) == rp.along_line(b, free) and (rp.one_line(a | b, free)[0] == b).all()
    piece, share = rp.one_line(_masks(), free)
    assert not piece.any() and share == 0.0 and rp.one_line(long_thin, _masks())[1] == 0.0
    # In a brook: a path drawn along the bed's first 80 columns, and beyond 6 px of open ground a short stretch
    # of it again, each with painted water. The long one runs along three quarters and more, and it alone is
    # recoloured: the short one is left the grey it was
    g = box(10, 30, 109, 36)
    water = _masks((12, 32, 26, 34), (40, 32, 54, 34), (70, 32, 84, 34), (98, 32, 106, 34), shape=(160, 160))
    picture = np.full((160, 160, 3), GROUND, np.uint8)
    picture[_masks((10, 30, 90, 37), (96, 30, 110, 37), shape=(160, 160))] = PATH_GREY
    judged, few, lines = _judge_line(g, water, picture)
    ((_, entry, lost),) = judged
    ((_, _, _, mask, _),) = lines
    assert lost and few == [] and (mask == _masks((10, 30, 90, 37), shape=(160, 160))).all()
    assert entry["line"] == {"painted_along": 1.0, "drawn_along": 0.96}


def test_a_bent_brook_takes_what_lies_8_px_beside_it_and_not_what_lies_in_its_box():
    # A bed with a bend (an L of two arms 6 px across): the zone is the polygon grown by 8 px, not the
    # polygon's box. A path of the line's grey that leaves the first arm inside that box is the brook's for
    # 8 px, and a path from there on
    g = box(10, 30, 110, 36).union(box(104, 30, 110, 110))
    inside = waterpaint.rasterize_view(g, 0, 0, 1.0, 160, 160)
    bottom = int(np.nonzero(inside[:, 40])[0].max())       # the first arm's last row as it is rastered
    picture = np.full((160, 160, 3), GROUND, np.uint8)
    picture[inside] = PATH_GREY
    picture[bottom + 1:100, 40:47] = PATH_GREY             # the path that leaves it, inside the L's box
    water = _masks((12, 32, 26, 34), (40, 32, 54, 34), (68, 32, 82, 34), (96, 32, 108, 34), (106, 50, 108, 64),
                   (106, 80, 108, 94), shape=(160, 160))
    judged, few, lines = _judge_line(g, water, picture)
    ((_, _, _, mask, _),) = lines
    assert mask[inside].all() and mask[bottom + 1:bottom + 9, 40:47].all() and not mask[bottom + 9:, 40:47].any()
    assert int(mask.sum()) == int(inside.sum()) + 8 * 7 and few == []


def test_a_line_with_one_wide_crumb_is_a_line_and_one_painted_from_end_to_end_is_an_area(tmp_path, monkeypatch):
    # A brook of crumbs on which the build painted one pool of 5 x 5 px: its painted water holds an area. By
    # the rule of the area it was repainted at its painted water, 185 px of specks along a path left grey (the
    # look the rule of the line was built against). A line goes by the rule of the area only when the painted
    # water that is an area runs along three quarters of it by itself; this one is recoloured whole, as a line
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(crumbs=CRUMBS + [(50, 60, 55, 65)]),
                                    water_paint=True, repaint_bodies="lost")
    f = frames[1]
    styled = _repainted(done / f"{f.name}.png")
    path = np.zeros((SIZE, SIZE), bool)
    path[60:67, 20:110] = True
    assert (styled == path).all(), "the brook with a pool on it is not the line the drawing drew in its place"
    (body,) = report["bodies"]["repainted"]
    assert body["line"] == {"painted_along": 1.0, "drawn_along": 1.0} and body["repainted_px"] == 630
    assert body["render_water_px"] == 185
    # By hand, to the pixel: a bed of 100 x 6 px with a path the drawing drew on it. Painted from end to end
    # in a band 5 px across, it is an area along all of it and goes by the rule of the area: lost, no line,
    # and what is repainted is its painted water (the caller's part). With the band along 58 of its columns
    # (74 with the 16 px beyond its end) the area lies along under three quarters: a line, whose painted water
    # lies along 0.74 of it, and is not judged; with 59 columns the area runs along 0.75: the area's rule again
    g = box(10, 30, 109, 36)
    inside = waterpaint.rasterize_view(g, 0, 0, 1.0, 160, 160)
    picture = np.full((160, 160, 3), GROUND, np.uint8)
    picture[inside] = PATH_GREY
    for columns, area in ((100, True), (59, True), (58, False)):
        water = _masks((10, 31, 10 + columns, 36), shape=(160, 160))
        judged, few, lines = _judge_line(g, water, picture)
        if area:
            ((_, entry, lost),) = judged
            assert lost and lines == [] and few == [] and "line" not in entry and entry["render_water_px"] == 5 * columns
        else:
            assert judged == [] and lines == [] and [(e["why"], e["line"]) for e in few] == [
                (NO_WATER_ALONG, {"painted_along": 0.74})]


def test_a_wide_bed_with_crumbs_along_it_is_no_line():
    # 100 x 16 px without a colour model (a bed mapped with its banks that does not read as one surface): a
    # square of 15 px fits into it, so it is judged as it was, by whether its painted water is an area
    g = box(10, 30, 110, 46)
    picture = np.full((160, 160, 3), GROUND, np.uint8)
    picture[36:43, 10:110] = PATH_GREY
    crumbs = _masks((12, 38, 26, 40), (40, 38, 54, 40), (68, 38, 82, 40), (96, 38, 108, 40), shape=(160, 160))
    judged, few, lines = _judge_line(g, crumbs, picture)
    assert judged == [] and lines == [] and [e["why"] for e in few] == [NO_AREA] and "line" not in few[0]
    judged, few, lines = _judge_line(box(10, 30, 110, 44), crumbs, picture)  # 14 px across: a line
    assert [lost for _, _, lost in judged] == [True] and len(lines) == 1 and few == []


@pytest.mark.parametrize("bed, crumbs, path, line", [
    ((20, 58, 110, 69), CRUMBS, PATH, True),                                 # 90 x 11 px
    ((20, 58, 79, 69), CRUMBS[:2], (20, 60, 79, 67), True),                  # 59 x 11: its circle is 60.02 px across
    ((20, 58, 78, 69), CRUMBS[:2], (20, 60, 78, 67), False),                 # 58 x 11: 59.03, no line: too short
])
def test_a_line_is_60_px_long_or_more(tmp_path, monkeypatch, bed, crumbs, path, line):
    # What is no line stays what it was: a body whose painted water is no area, not judged (Media's right basin:
    # 224 px on the map, 27 px long, a sliver of 45 px of painted water). (How wide a line may be:
    # test_which_mapped_water_is_a_line, test_a_wide_bed_with_crumbs_along_it_is_no_line.)
    frames, done, report = _step_10(tmp_path, monkeypatch, _brook_in_crumbs(bed=bed, crumbs=crumbs, path=path),
                                    water_paint=True, repaint_bodies="lost")
    f = frames[1]
    styled = _repainted(done / f"{f.name}.png")
    if line:
        assert int(styled.sum()) == 7 * (path[2] - path[0]) and "line" in report["bodies"]["repainted"][0]
    else:
        assert not styled.any() and (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all()
        (entry,) = report["bodies"]["not_judged"]
        assert entry["why"] == NO_AREA and "line" not in entry


def test_which_mapped_water_is_a_line():
    rp = _script("10_repaint_water.py")
    assert (rp.LINE_MAX_WIDTH_PX, rp.LINE_MIN_LENGTH_PX) == (15, 60)
    assert rp.is_line(box(0, 0, 90, 11)) and rp.is_line(box(0, 0, 14, 300)) and rp.is_line(box(0.5, 0.5, 60.5, 3.5))
    assert not rp.is_line(box(0, 0, 90, 15)) and not rp.is_line(box(0, 0, 15, 300))  # 15 px across
    assert not rp.is_line(box(0, 0, 58, 11)) and not rp.is_line(box(0, 0, 21, 17))   # short: a basin
    assert not rp.is_line(box(0, 0, 40, 40))
    # a brook with a pool in it 15 px across is no line; one that winds is one, however little of its box it
    # fills, and so is one that runs diagonally 9 px across (no square of 15 px fits into it)
    assert not rp.is_line(box(0, 0, 200, 6).union(box(90, 0, 105, 15)))
    assert rp.is_line(box(0, 0, 200, 6).union(box(90, 0, 104, 14)))
    winding = Polygon([(0, 0), (100, 0), (100, 100), (0, 100), (0, 94), (94, 94), (94, 6), (0, 6)])
    assert rp.is_line(winding)
    diagonal = Polygon([(0, 0), (13, 0), (213, 200), (200, 200)])
    assert rp.is_line(diagonal)


def _masks(*boxes, shape=(80, 160)):
    m = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = True
    return m


def test_how_much_of_a_line_a_mask_runs_along():
    rp = _script("10_repaint_water.py")
    assert (rp.LINE_EVIDENCE_PX, rp.LINE_MIN_ALONG) == (16, 0.75)
    free = _masks((20, 30, 120, 36))  # a line of 100 x 6 px
    assert rp.along_line(_masks((20, 32, 23, 34)), free) == 0.19    # a crumb at its end reaches 16 px: 19 columns
    assert rp.along_line(_masks((60, 32, 63, 34)), free) == 0.35    # one in the middle, 16 px to each side
    assert rp.along_line(_masks((20, 32, 23, 34), (55, 32, 58, 34), (90, 32, 93, 34)), free) == 0.89
    assert rp.along_line(_masks((20, 51, 120, 52)), free) == 0.167  # a line 16 px below: beside its last row only
    assert rp.along_line(_masks((20, 52, 120, 53)), free) == 0.0    # 17 px below
    assert rp.along_line(_masks(), free) == 0.0 and rp.along_line(free, _masks()) == 0.0


GROUND, PATH_GREY, ROAD_GREY, SHADE = (157, 131, 106), (122, 123, 122), (129, 129, 129), (143, 127, 101)


def _line_drawing(shape=(80, 160)):
    return np.full((*shape, 3), GROUND, np.uint8)


def test_the_line_the_drawing_drew_in_a_brooks_place():
    # Media's colours: a path of grey on the open ground, the brook's painted water in crumbs on it
    rp = _script("10_repaint_water.py")
    assert (rp.LINE_TOL, rp.LINE_REACH_PX, rp.LINE_AREA_REACH_PX) == (16, 8, 16)
    water = _masks((30, 32, 40, 34), (70, 32, 80, 34), (110, 32, 120, 34))
    zone, none = _masks((12, 22, 148, 44)), _masks()  # the polygon (20..140, 30..36) grown by 8 px
    path = _masks((20, 30, 140, 37))
    drawing = _line_drawing()
    drawing[path] = PATH_GREY
    assert (rp.drawn_line(water, drawing, zone, none) == path).all()
    # the model draws a thing wider than the map has it, and a few px beside: what of the path lies outside the
    # polygon is taken with it as far as the zone reaches (8 px), and no further: a path that leaves the brook
    # stays a path from there on
    for rows in ((30, 44), (23, 37)):  # 14 px across: 7 px below the polygon, 7 above it
        wide = _masks((20, rows[0], 140, rows[1]))
        beside = _line_drawing()
        beside[wide] = PATH_GREY
        assert (rp.drawn_line(water, beside, zone, none) == wide).all(), rows
    leaving = _masks((20, 30, 140, 37), (60, 37, 67, 80))
    beside = _line_drawing()
    beside[leaving] = PATH_GREY
    got = rp.drawn_line(water, beside, zone, none)
    assert (got == (leaving & zone)).all() and got[37:44, 60:67].all() and not got[44:].any()
    # the path the model drew where the render has no painted water at all (7 px beside it) is not the brook's:
    # what the drawing has in the water's place is then the open ground
    apart = _line_drawing()
    apart[_masks((20, 37, 140, 44))] = PATH_GREY
    assert not rp.drawn_line(water, apart, zone, none).any()
    # a pixel within 16 counts of the path's colour is of the path, one 16 off is not: the path's antialiased
    # edge goes with it, the shaded ground beside it (21 off) does not
    edged = drawing.copy()
    edged[29, 20:140] = (137, 123, 122)   # 15 off
    edged[37, 20:140] = (138, 123, 122)   # 16 off
    edged[38:44, 20:140] = SHADE
    got = rp.drawn_line(water, edged, zone, none)
    assert got[29, 20:140].all() and not got[37:].any() and int(got.sum()) == 120 * 8
    # never on the never-repaint mask (a building across the path), and what lies beyond it is joined to the
    # painted water there or not at all
    wall = _masks((90, 0, 100, 80))
    got = rp.drawn_line(water, drawing, zone, wall)
    assert not got[wall].any() and (got == (path & ~wall)).all()
    got = rp.drawn_line(_masks((30, 32, 40, 34)), drawing, zone, wall)
    assert (got == _masks((20, 30, 90, 37))).all()
    # a drawing that drew the open ground in the brook's place has no line: the ground is an area everywhere
    assert not rp.drawn_line(water, _line_drawing(), zone, none).any()
    assert not rp.drawn_line(none, drawing, zone, none).any()


def test_a_road_in_the_paths_colour_is_no_brook():
    # Media's brook ends along a road that the model drew in the path's grey, 25 px across and more. Where the
    # line's colour is an area (a square of 15 px fits into it) nothing is painted, nor within 16 px of it
    rp = _script("10_repaint_water.py")
    water = _masks((30, 32, 40, 34), (70, 32, 80, 34), (110, 32, 120, 34), (150, 32, 156, 34))
    zone, none = _masks((12, 22, 160, 44)), _masks()
    drawing = _line_drawing()
    drawing[_masks((20, 30, 140, 37))] = PATH_GREY
    drawing[_masks((140, 10, 160, 70))] = ROAD_GREY  # the road, 20 px across, 7 counts off the path's grey
    got = rp.drawn_line(water, drawing, zone, none)
    assert (got == _masks((20, 30, 124, 37))).all(), "the brook runs up to 16 px from the road, and not onto it"
    # a road 14 px across is a line as the path is, and goes with it as far as the zone reaches
    narrow = _line_drawing()
    narrow[_masks((20, 30, 140, 37))] = PATH_GREY
    narrow[_masks((140, 10, 154, 70))] = ROAD_GREY
    got = rp.drawn_line(water, narrow, zone, none)
    assert (got == (_masks((20, 30, 140, 37), (140, 10, 154, 70)) & zone)).all()
    # the pool at a brook's head, 12 px across, is the brook's
    pool = _line_drawing()
    pool[_masks((20, 30, 140, 37), (20, 26, 32, 38))] = PATH_GREY
    assert (rp.drawn_line(water, pool, zone, none) == _masks((20, 30, 140, 37), (20, 26, 32, 38))).all()
    # Media's road is an area OUTSIDE the zone and reaches into it as a lobe under 15 px across: whether the
    # colour is an area is asked of the whole view, not of the zone. Here the road lies 6 px below the zone
    # (rows 50 to 80) and a lobe of it 10 px across runs up into the path. Nothing within 16 px of the road is
    # painted: not the lobe, and not the path's lower rows where they come that near
    water = _masks((30, 32, 40, 34), (70, 32, 80, 34), (110, 32, 120, 34))
    zone = _masks((12, 22, 148, 44))
    lobed = _line_drawing()
    lobed[_masks((20, 30, 140, 37))] = PATH_GREY
    road = _masks((100, 50, 160, 80))
    lobed[road | _masks((120, 37, 130, 50))] = ROAD_GREY
    got = rp.drawn_line(water, lobed, zone, none)
    near_the_road = waterpaint.spread(road, rp.LINE_AREA_REACH_PX)
    assert near_the_road[36, 100] and near_the_road[43, 125] and not near_the_road[33, 100] and not near_the_road[36, 80]
    assert not got[near_the_road].any(), "painted within 16 px of an area of the line's colour that lies outside the zone"
    assert (got == (_masks((20, 30, 140, 37)) & ~near_the_road)).all() and got[30:37, 20:80].all() and got[30:34, 84:140].all()


def test_of_a_drawn_line_only_the_pieces_that_hold_an_area_are_painted():
    # Behind a building the path goes on 4 px wide, with painted water on it: a sliver, no brook
    rp = _script("10_repaint_water.py")
    water = _masks((30, 32, 40, 34), (70, 32, 80, 34), (110, 32, 120, 34))
    zone, wall = _masks((12, 22, 148, 44)), _masks((90, 0, 100, 80))
    drawing = _line_drawing()
    drawing[_masks((20, 30, 90, 37), (100, 31, 140, 35))] = PATH_GREY
    assert (rp.drawn_line(water, drawing, zone, wall) == _masks((20, 30, 90, 37))).all()
    drawing[_masks((100, 31, 140, 36))] = PATH_GREY  # 5 px wide: an area
    assert (rp.drawn_line(water, drawing, zone, wall) == _masks((20, 30, 90, 37), (100, 31, 140, 36))).all()


def test_a_line_the_drawing_drew_along_under_three_quarters_of_the_brook_is_a_dash_and_is_left(tmp_path, monkeypatch):
    # The drawing has the path along the bed's first 45 columns only, open ground beyond: recoloured it would be
    # a dash of blue where the render shows a brook from end to end. With 58 columns the line runs along three
    # quarters of the bed and more (the path's end reaches 16 px further; the shares to a hundredth, as the
    # bed's outline is a matter of the raster)
    for columns, share, painted in ((45, 0.68, False), (58, 0.82, True)):
        scene = _brook_in_crumbs(path=(20, 60, 20 + columns, 67))
        frames, done, report = _step_10(tmp_path / str(columns), monkeypatch, scene, water_paint=True,
                                        repaint_bodies="lost")
        f = frames[1]
        styled = _repainted(done / f"{f.name}.png")
        if painted:
            assert int(styled.sum()) == 7 * columns and styled[60:67, 20:20 + columns].all()
            assert report["bodies"]["repainted"][0]["line"] == {"painted_along": 1.0,
                                                                 "drawn_along": pytest.approx(share, abs=0.012)}
        else:
            assert not styled.any() and report["bodies"]["repainted"] == []
            (entry,) = report["bodies"]["not_judged"]
            assert (entry["why"], entry["line"]) == (NO_LINE_DRAWN, {"painted_along": 1.0,
                                                                     "drawn_along": pytest.approx(share, abs=0.012)})


def test_a_brook_across_a_frame_border_is_one_line(tmp_path, monkeypatch):
    # A bed of 110 x 11 px, 68 px of its length in the first kept frame and 42 in the second, with a path the
    # drawing drew from end to end. The line is found once, whole, and each frame gets its part of it: no gap
    # and no step at the border
    crumbs = [(64, 62, 78, 65), (86, 63, 100, 66), (108, 62, 122, 65), (130, 63, 144, 66), (152, 62, 166, 65)]
    scene = _brook_in_crumbs(bed=(60, 58, 170, 69), crumbs=crumbs, path=(60, 60, 170, 67), at=0, river=False)
    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    a, b = frames[0], frames[1]
    assert (b.x0, b.y0) == (a.x0 + SIZE, a.y0)
    left, right = _repainted(done / f"{a.name}.png"), _repainted(done / f"{b.name}.png")
    assert left[60:67, 60:].all() and int(left.sum()) == 7 * 68
    assert right[60:67, :42].all() and int(right.sum()) == 7 * 42
    (body,) = report["bodies"]["repainted"]
    assert body["repainted_px"] == 7 * 110 and body["frames"] == [a.name, b.name]
    assert body["line"] == {"painted_along": 1.0, "drawn_along": 1.0} and body["render_water_px"] == 210
    mosaic = _rgb(done / "mosaic.png")
    assert _is(mosaic, waterpaint.WATER_STYLE["base"])[a.row * SIZE + 60:a.row * SIZE + 67,
                                                       a.col * SIZE + 60:a.col * SIZE + 170].all()


def _tree_at_50(frames, cam):
    """A tree of the scene whose ball covers the first kept-after frame's columns 30 to 70 round row 64:
    ([e, n, radius] for the scene file, its canopy as a mask of that frame)."""
    f = frames[1]
    e, n = cam.screen_to_ground([f.x0 + 50.0], [f.y0 + 64.0], 1.5 + 1.1 * 20.0)  # a ball of 20 m, seen at 50, 64
    tree = [float(e[0]), float(n[0]), 20.0]
    discs = waterpaint.tree_discs([tree], cam, *mosaic_origin(frames))
    return tree, waterpaint.tree_mask(discs, f.col * SIZE, f.row * SIZE, SIZE, SIZE)


def test_a_brook_is_judged_by_what_is_free_of_canopies_and_buildings_and_never_painted_on_a_building(tmp_path,
                                                                                                     monkeypatch):
    # A tree of the scene stands over the bed's first 36 columns (its ball covers columns 30 to 70) and a
    # building stands across its end (its silhouette in columns 100 to 110, grown by 2 px as the repaint always
    # grows it). The render shows no painted water under either. What is free of them, columns 71 to 97, is
    # the measure of both shares: the two dashes of painted water lie along all of it, and so does the path the
    # drawing drew between the tree as it drew it and the building. That path is recoloured as drawn, also
    # under the rendered canopy's rim (the model draws its trees where the render has them, and what it shows
    # as the path there is the path), and never on the silhouette
    def scene(tmp_path, frames, frame, cam):
        _brook_in_crumbs(bed=(34, 58, 110, 69), path=(34, 60, 110, 67), crumbs=[(72, 62, 80, 65), (84, 63, 92, 66)])(
            tmp_path, frames, frame, cam)
        f = frames[1]
        tree, _ = _tree_at_50(frames, cam)
        (waterpaint.water_bodies_path({"name": "t"}).parent / "t_scene.json").write_text(json.dumps({"trees": [tree]}))
        mask = np.zeros((SIZE, SIZE), np.uint8)
        mask[50:80, 100:110] = 255
        Image.fromarray(mask).save(tmp_path / "output" / "t" / "masks" / f"{f.name}.png")
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(f, 16, 44, 66, 84), (60, 130, 50))    # the tree as the model drew it, on the path
        _fill(redraws, frames, _at(f, 100, 50, 110, 60), (150, 60, 50))  # the building as it drew it: the path runs
        _fill(redraws, frames, _at(f, 100, 67, 110, 80), (150, 60, 50))  # through where the render has its wall

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    f = frames[1]
    drawing, after, styled = _drawing(tmp_path, f), _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    path = _is(drawing, PAVING)
    assert path[60:67, 66:110].all() and not path[60:67, :66].any()  # the path as drawn: from the tree to the bed's end
    frame, cam, _ = _lattice()
    _, canopy = _tree_at_50(frames, cam)
    assert canopy[60:67, 30:71].all() and not canopy[60:67, :28].any() and not canopy[60:67, 73:].any()
    # all that the drawing shows as the path, off the grown silhouette (columns 98 to 111): one stretch from the
    # tree as the model drew it, under the rendered ball, to the building
    expected = np.zeros((SIZE, SIZE), bool)
    expected[60:67, 66:98] = True
    assert (styled == expected).all() and path[expected].all()
    assert (expected & canopy).sum() >= 14, "nothing of the path under the rendered canopy's rim was tried"
    assert (after[~styled] == drawing[~styled]).all()
    (body,) = report["bodies"]["repainted"]
    assert body["render_water_px"] == 2 * 8 * 3 and body["repainted_px"] == int(expected.sum()) == 32 * 7
    # both shares are of the bed where it is free of the ball and the silhouette
    assert body["line"] == {"painted_along": 1.0, "drawn_along": 1.0}


def test_a_brook_that_a_tree_and_a_building_cut_into_three_short_stretches_is_no_one_line_and_is_left(tmp_path,
                                                                                                    monkeypatch):
    # The tree stands over the bed's middle and the building across it further on: what the drawing shows of the
    # path is three stretches of 12 and 13 columns, each with painted water of its own. Together they lie
    # along all that is free of the ball and the silhouette (34 columns); the one that runs along most runs
    # along 12 of them. Three dashes are no brook: nothing is recoloured, and the report says why. (Until the
    # review of round P2 all three were recoloured.)
    def scene(tmp_path, frames, frame, cam):
        _brook_in_crumbs(crumbs=[(20, 62, 28, 65), (72, 62, 80, 65), (100, 63, 110, 66)])(tmp_path, frames, frame, cam)
        f = frames[1]
        tree, _ = _tree_at_50(frames, cam)
        (waterpaint.water_bodies_path({"name": "t"}).parent / "t_scene.json").write_text(json.dumps({"trees": [tree]}))
        mask = np.zeros((SIZE, SIZE), np.uint8)
        mask[50:80, 84:96] = 255
        Image.fromarray(mask).save(tmp_path / "output" / "t" / "masks" / f"{f.name}.png")
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(f, 33, 44, 70, 84), (60, 130, 50))  # the tree as the model drew it, on the path
        _fill(redraws, frames, _at(f, 84, 50, 96, 60), (150, 60, 50))  # the building as it drew it: the path runs
        _fill(redraws, frames, _at(f, 84, 67, 96, 80), (150, 60, 50))  # through where the render has its wall

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    f = frames[1]
    drawing = _drawing(tmp_path, f)
    path = _is(drawing, PAVING)
    assert path[60:67, 20:33].all() and path[60:67, 70:110].all() and not path[60:67, 33:70].any()
    assert (_rgb(done / f"{f.name}.png") == drawing).all(), "a dash of the brook was recoloured"
    assert report["bodies"]["repainted"] == [] and report["bodies"]["left_as_drawn"] == []
    (entry,) = report["bodies"]["not_judged"]
    assert entry["why"] == NO_LINE_DRAWN and entry["render_water_px"] == 3 * 8 * 3 + 6
    assert entry["line"] == {"painted_along": 1.0, "drawn_along": pytest.approx(12 / 34, abs=0.012)}


@pytest.mark.parametrize("road, one_line", [("ROAD_GREY", True), ("ROAD", False)])
def test_nothing_of_a_lost_line_is_painted_in_a_bridge_band(tmp_path, monkeypatch, road, one_line):
    # test_nothing_of_a_lost_body_without_a_colour_model_is_painted_in_a_bridge_band, for a brook in crumbs that
    # the model drew as a grey path, under a street it drew as a grey road 14 px across.
    # The road in the path's grey family (ROAD_GREY: within the line's tolerance): path and road are one line,
    # which runs through the band; it is recoloured on both sides of the band and nowhere in it.
    # The road in another grey (ROAD, 17 counts off): the road cuts the drawn path into two stretches of 43
    # columns, neither of which runs along three quarters of the bed. No one line: nothing is recoloured, in
    # the band or beside it, and the brook is named. (Until the review of round P2 both stretches were.)
    crumbs = [(18, 63, 32, 66), (40, 62, 54, 65), (74, 63, 88, 66), (96, 62, 110, 65)]
    grey = {"ROAD_GREY": ROAD_GREY, "ROAD": ROAD}[road]

    def scene(tmp_path, frames, frame, cam):
        _fetched(_brook_in_crumbs(bed=(14, 58, 114, 69), crumbs=crumbs, path=(14, 60, 114, 67), at=0, river=False))(
            tmp_path, frames, frame, cam)
        _street_over(tmp_path, frames, frame, cam, 64)
        _fill(tmp_path / "output" / "t" / "redraws" / "run1", frames, _at(frames[0], 57, 0, 71, SIZE), grey)

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_river=False,
                                    repaint_bodies="lost", bridge_bands=True)
    rp = _script("10_repaint_water.py")
    f = frames[0]
    frame, cam, _ = _lattice()
    band = rp.protected(rp.bridges_for({"name": "t", "bridge_bands": True}, frame, cam, *mosaic_origin(frames)),
                        f.col * SIZE, f.row * SIZE, SIZE)
    assert band[60:67, 58:70].all()
    drawing, after, styled = _drawing(tmp_path, f), _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    assert (after[band] == drawing[band]).all(), "something was painted in the bridge band"
    if one_line:
        assert styled[60:67, 14:50].all() and styled[60:67, 80:114].all()
        assert not styled[:60].any() and not styled[67:].any()
        (body,) = report["bodies"]["repainted"]
        assert body["line"] == {"painted_along": 1.0, "drawn_along": 1.0}
        assert body["repainted_px"] == int(styled.sum()) == report["water_px_repainted"]
    else:
        assert not styled.any() and (after == drawing).all() and report["bodies"]["repainted"] == []
        (entry,) = report["bodies"]["not_judged"]
        assert (entry["why"], entry["line"]) == (NO_LINE_DRAWN, {"painted_along": 1.0,
                                                                 "drawn_along": pytest.approx(0.59, abs=0.012)})


def test_a_body_with_a_colour_model_is_judged_by_its_painted_water_however_narrow(tmp_path, monkeypatch):
    # The rule of the area is the bodies' without a colour model. One that has a model is taken by the painted
    # water the render shows of it as before this round (by_the_paint), whatever its width: the reach of
    # _creek with a painted creek 4 px across (280 px) in its bed, drawn as land, is lost and repainted there
    def scene(tmp_path, frames, frame, cam):
        _creek([])(tmp_path, frames, frame, cam)
        renders = tmp_path / "output" / "t" / "renders"
        _fill(renders, frames, _at(frames[2], 30, 30, 100, 100), BED)
        _fill(renders, frames, _at(frames[2], 30, 63, 100, 67), tuple(int(v) for v in BASE))

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    styled = _repainted(done / f"{frames[2].name}.png")
    assert styled[63:67, 30:100].all() and int(styled.sum()) == 280
    (body,) = report["bodies"]["repainted"]
    assert (body["render_water_px"], body["repainted_px"], body["water_by"]) == (280, 280, "paint")
    assert "colour_model" not in body and report["water_bodies"][0]["median_rgb"] == [float(v) for v in BED]
    assert report["bodies"]["left_as_drawn"] == [] and report["bodies"]["not_judged"] == []


def test_a_mapped_polygon_is_a_body_or_too_small_for_one_and_never_both():
    # From 200 px (waterpaint.BODY_MIN_SAMPLES) a polygon is a body, under it it is named as too small: each
    # polygon is one or the other, by what the river leaves of it
    rp = _script("10_repaint_water.py")
    polys = [box(0, 0, 10, 19.9), box(0, 0, 10, 20), box(0, 0, 10, 20.1), box(50, 0, 60, 2)]
    areas = lambda shapes: [round(g.area, 1) for g in shapes]  # noqa: E731
    assert areas(rp.body_shapes(polys, Polygon())) == [200.0, 201.0]
    assert areas(rp.small_shapes(polys, Polygon())) == [199.0, 20.0]
    river = box(0, 0, 5, 30)  # takes the left half of the first three
    assert areas(rp.body_shapes(polys, river)) == [] and areas(rp.small_shapes(polys, river)) == [99.5, 100.0, 100.5, 20.0]
    assert areas(rp.small_shapes(polys, box(-1, -1, 11, 21))) == [20.0]  # what the river takes whole is no water of its own


def test_painted_water_is_an_area_where_a_square_of_5_px_fits():
    rp = _script("10_repaint_water.py")
    assert waterpaint.PAINT_MIN_WIDTH_PX == 5

    def mask(*boxes):
        m = np.zeros((40, 40), bool)
        for x0, y0, x1, y1 in boxes:
            m[y0:y1, x0:x1] = True
        return m

    assert rp.shown_as_area(mask((10, 10, 15, 15)))                       # 25 px
    assert not rp.shown_as_area(mask((10, 10, 14, 30)))                   # 80 px, 4 px wide
    assert not rp.shown_as_area(mask((5, 10, 35, 14)))                    # 120 px, 4 px high
    assert not rp.shown_as_area(mask((2, 2, 6, 6), (8, 2, 12, 6), (14, 2, 18, 6), (2, 8, 6, 12)))  # crumbs of 16 px
    assert rp.shown_as_area(mask((2, 2, 6, 6), (20, 20, 25, 25)))         # crumbs, and one piece that is an area
    assert not rp.shown_as_area(mask((10, 10, 15, 14), (10, 14, 14, 15)))  # a square of 5 px less one corner
    assert not rp.shown_as_area(mask()) and not rp.shown_as_area(np.zeros((3, 3), bool))
    # at the mask's edge nothing beyond it counts: a strip of 4 px along the edge is no area, a square in the
    # corner is one
    assert not rp.shown_as_area(mask((0, 0, 40, 4))) and not rp.shown_as_area(mask((36, 0, 40, 40)))
    assert rp.shown_as_area(mask((0, 0, 5, 5))) and rp.shown_as_area(mask((35, 35, 40, 40)))
    assert rp.shown_as_area(np.ones((5, 5), bool)) and not rp.shown_as_area(np.ones((4, 9), bool))


@pytest.mark.parametrize("box_px, area, judged", [((30, 30, 44, 44), 196, False), ((30, 30, 44, 45), 210, True)])
def test_a_mapped_water_under_200_px_is_no_body_and_is_named(tmp_path, monkeypatch, box_px, area, judged):
    # The repaint takes a mapped polygon for a body from 200 px (waterpaint.BODY_MIN_SAMPLES). A smaller one
    # is not judged in any setting, painted or not, and the report of "lost" says so; from 200 px it is a body
    # without a colour model, and judged by its painted water
    frames, done, report = _step_10(tmp_path, monkeypatch, _narrow(mapped=box_px), water_paint=True,
                                    repaint_bodies="lost")
    f = frames[1]
    x0, y0, (bx0, by0, bx1, by1) = f.col * SIZE, f.row * SIZE, box_px
    styled = _repainted(done / f"{f.name}.png")
    if judged:
        assert styled[by0:by1, bx0:bx1].all() and int(styled.sum()) == area
        assert [b["repainted_px"] for b in report["bodies"]["repainted"]] == [area]
        assert report["bodies"]["not_judged"] == []
    else:
        assert not styled.any() and report["bodies"]["repainted"] == []
        assert report["bodies"]["not_judged"] == [
            {"area_px": area, "bbox": [x0 + bx0, y0 + by0, x0 + bx1, y0 + by1], "render_water_px": area,
             "drawn_as_water": 0.0, "why": "under 200 px on the map: no body for the repaint"}]


def test_an_area_that_paints_no_water_leaves_a_body_without_a_colour_model_as_drawn(tmp_path, monkeypatch, capsys):
    # Without "water_paint" nothing says that the slate pixels of the narrow water are water the build painted:
    # the body cannot be judged, stays as drawn, and is named with that reason. The pond is judged by its
    # colour model, as ever
    frames, done, report = _step_10(tmp_path, monkeypatch, POND_AND_NARROW, repaint_bodies="lost")
    narrow, pond = frames[1], frames[2]
    x0, y0 = narrow.col * SIZE, narrow.row * SIZE
    assert (_rgb(done / f"{narrow.name}.png") == _drawing(tmp_path, narrow)).all()
    assert report["bodies"]["not_judged"] == [
        {"area_px": 720, "bbox": [x0 + 20, y0 + 60, x0 + 110, y0 + 68], "render_water_px": 0,
         "why": "no colour model, and the area's build paints no water"}]
    assert [(b["water_by"], b["repainted_px"]) for b in report["bodies"]["repainted"]] == [("colour", 4900)]
    assert int(_repainted(done / f"{pond.name}.png").sum()) == 4900 and len(report["water_bodies"]) == 1
    assert "colour_model" not in json.dumps(report)
    assert ("mapped water not judged and left as drawn: 1 (1: no colour model, and the area's build paints no "
            "water). Of 0 of them") in capsys.readouterr().out


def test_nothing_of_a_lost_body_without_a_colour_model_is_painted_under_a_canopy_or_on_a_building(tmp_path,
                                                                                                 monkeypatch):
    # A tree of the scene stands over the narrow water (its ball covers columns 30 to 70 of it), and a building
    # stands across it (its silhouette in columns 80 to 99). What is under the rendered canopy and on the
    # silhouette, grown as the repaint always grows it, is not the body's water: not counted, not painted. Nor
    # is a blue the drawing has there a water the drawing drew for the body: here water drawn where the render
    # has the tree (248 px) and a slate-blue roof (160 px of it in the polygon), each more than half of the
    # water that is left
    roof = (96, 120, 150)

    def scene(tmp_path, frames, frame, cam):
        _narrow()(tmp_path, frames, frame, cam)
        f = frames[1]
        e, n = cam.screen_to_ground([f.x0 + 50.0], [f.y0 + 64.0], 1.5 + 1.1 * 20.0)  # a ball of 20 m, seen at 50, 64
        (waterpaint.water_bodies_path({"name": "t"}).parent / "t_scene.json").write_text(
            json.dumps({"trees": [[float(e[0]), float(n[0]), 20.0]]}))
        mask = np.zeros((SIZE, SIZE), np.uint8)
        mask[50:80, 80:100] = 255
        Image.fromarray(mask).save(tmp_path / "output" / "t" / "masks" / f"{f.name}.png")
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(f, 35, 60, 66, 68), DRAWN_WATER)
        _fill(redraws, frames, _at(f, 80, 50, 100, 80), roof)

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    rp = _script("10_repaint_water.py")
    f = frames[1]
    frame, cam, _ = _lattice()
    e, n = cam.screen_to_ground([f.x0 + 50.0], [f.y0 + 64.0], 1.5 + 1.1 * 20.0)
    discs = waterpaint.tree_discs([[float(e[0]), float(n[0]), 20.0]], cam, *mosaic_origin(frames))
    canopy = waterpaint.tree_mask(discs, f.col * SIZE, f.row * SIZE, SIZE, SIZE)
    assert canopy[60:68, 35:66].all() and not canopy[60:68, :28].any() and not canopy[60:68, 73:].any()
    assert rp.drawn_blue(np.array([roof], np.uint8)).all()
    water = np.zeros((SIZE, SIZE), bool)
    water[60:68, 20:110] = True
    water &= ~canopy
    water[:, 78:102] = False  # the silhouette, grown by 2 px
    drawing, styled = _drawing(tmp_path, f), _repainted(done / f"{f.name}.png")
    # (of the 720 px some 330 lie under the ball and 192 on the grown silhouette)
    assert (styled == water).all() and 190 < int(water.sum()) < 215
    assert (_rgb(done / f"{f.name}.png")[~styled] == drawing[~styled]).all()
    assert int(_is(drawing, DRAWN_WATER).sum()) == 248 and int(_is(drawing, roof)[60:68].sum()) == 160
    (body,) = report["bodies"]["repainted"]
    assert body["render_water_px"] == body["repainted_px"] == int(water.sum())
    assert body["drawn_as_water"] == 0.0 and body["drawn_in_polygon_px"] == 0


def test_nothing_of_a_lost_body_with_a_colour_model_is_painted_under_a_canopy_or_on_a_building(tmp_path, monkeypatch):
    # The twin of the test above for a lost pond that HAS a colour model (review of round R2b: with the rendered
    # canopies, or the never-repaint mask, left out of the painting of these bodies alone every test passed, and
    # on Media the creek reach then got 49 px more, under tree balls). A tree of the scene stands on the pond's
    # west half (a ball of 20 m: 1,313 px of the pond) and a building across its east (its silhouette in columns
    # 80 to 99, grown as the repaint always grows it: 1,540 px). What is under the rendered canopy and on the
    # silhouette is not the pond's water: not counted, not painted. Nor is a blue the drawing has there water the
    # drawing drew of the pond: here water drawn where the render has the tree (729 px) and a slate-blue roof
    # (1,400 px of it in the polygon), together more than the water that is left
    roof = (96, 120, 150)

    def scene(tmp_path, frames, frame, cam):
        _water_scene(lambda frames: [(_at(frames[2], 30, 30, 100, 100), [])])(tmp_path, frames, frame, cam)
        f = frames[2]
        e, n = cam.screen_to_ground([f.x0 + 50.0], [f.y0 + 64.0], 1.5 + 1.1 * 20.0)  # a ball of 20 m, seen at 50, 64
        (waterpaint.water_bodies_path({"name": "t"}).parent / "t_scene.json").write_text(
            json.dumps({"trees": [[float(e[0]), float(n[0]), 20.0]]}))
        mask = np.zeros((SIZE, SIZE), np.uint8)
        mask[20:110, 80:100] = 255
        Image.fromarray(mask).save(tmp_path / "output" / "t" / "masks" / f"{f.name}.png")
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(f, 37, 51, 64, 78), DRAWN_WATER)
        _fill(redraws, frames, _at(f, 80, 20, 100, 110), roof)

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    rp = _script("10_repaint_water.py")
    f = frames[2]
    frame, cam, _ = _lattice()
    e, n = cam.screen_to_ground([f.x0 + 50.0], [f.y0 + 64.0], 1.5 + 1.1 * 20.0)
    discs = waterpaint.tree_discs([[float(e[0]), float(n[0]), 20.0]], cam, *mosaic_origin(frames))
    canopy = waterpaint.tree_mask(discs, f.col * SIZE, f.row * SIZE, SIZE, SIZE)
    assert canopy[51:78, 37:64].all() and int(canopy[30:100, 30:100].sum()) == int(canopy.sum()) == 1313
    assert not canopy[:, 76:].any() and rp.drawn_blue(np.array([roof, DRAWN_WATER], np.uint8)).all()
    water = np.zeros((SIZE, SIZE), bool)
    water[30:100, 30:100] = True
    water &= ~canopy
    water[:, 78:102] = False  # the silhouette, grown by 2 px
    drawing, after, styled = _drawing(tmp_path, f), _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    assert int(water.sum()) == 4900 - 1313 - 1540
    assert (styled == water).all(), "a lost pond was painted under a rendered tree or on a building"
    assert _is(after, waterpaint.WATER_STYLE["base"])[styled].all() and (after[~styled] == drawing[~styled]).all()
    assert int(_is(drawing, DRAWN_WATER).sum()) == 729 and int(_is(drawing, roof)[30:100].sum()) == 1400
    # the report holds the px that are the pond's water, the same for what was judged and what was painted; the
    # pond has a colour model (no "colour_model": false), and is told by the build's paint
    (body,) = report["bodies"]["repainted"]
    assert body["render_water_px"] == body["repainted_px"] == int(water.sum()) and body["frames"] == [f.name]
    assert body["drawn_as_water"] == 0.0 and body["water_by"] == "paint" and "colour_model" not in body
    assert [b["median_rgb"] for b in report["water_bodies"]] == [list(map(float, BASE))]


# A water the drawing DID draw, in a blue the test of water blues does not take (review of round R2b): lost by the
# rule, and painted over inside its own outline, a slate core in a ring of the drawn colour. The judging stays as
# it is (a wider test turns a dark road with a blue cast into water); the report says of every repainted body
# what share of its water the drawing drew in any blue or teal tint, and the run names the bodies of which that
# is half or more, to be looked at before tiles are cut.
TINTS = [
    ((126, 143, 145), 70, 1.0, 2),    # the styled model's creek tone a little greyer: saturation 0.13
    ((70, 170, 145), 70, 1.0, 2),     # a greenish teal: hue 165
    ((150, 163, 172), 70, 1.0, 2),    # a grey blue: saturation 0.13
    ((22, 34, 60), 70, 1.0, 2),       # a navy: value 0.24
    ((227, 247, 253), 70, 1.0, 2),    # the model's glint white
    ((83, 84, 89), 70, 1.0, 2),       # a dark road with a blue cast: no water, and tinted all the same
    ((126, 143, 145), 35, 0.5, 2),    # half of the pond's columns drawn so: half is named
    ((126, 143, 145), 34, 0.486, 1),  # under half: the share stands in its entry, the line names the other water
    ((129, 129, 128), 70, 0.0, 0),    # grey paving, a road beside it, lawn and this drawing's flat land: no tint
    ((112, 113, 116), 70, 0.0, 0),
    (LAWN, 70, 0.0, 0),
    (DRAWN, 70, 0.0, 0),
]


@pytest.mark.parametrize("colour, columns, share, named", TINTS)
def test_a_repainted_body_says_how_much_of_its_water_the_drawing_drew_in_any_tint(tmp_path, monkeypatch, capsys,
                                                                                  colour, columns, share, named):
    # A pond with a colour model of which the drawing drew the left `columns` of 70 in `colour`, 2 px taller than
    # rendered, and a narrow water without a model that it drew whole in that colour
    def scene(tmp_path, frames, frame, cam):
        POND_AND_NARROW(tmp_path, frames, frame, cam)
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(frames[2], 30, 28, 30 + columns, 102), colour)
        _fill(redraws, frames, _at(frames[1], *NARROW), colour)

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    rp = _script("10_repaint_water.py")
    one = np.array([[colour]], np.uint8)
    assert not rp.drawn_blue(one).any() and bool(rp.tinted(one).all()) == (named > 0)
    narrow, pond = frames[1], frames[2]
    # both are lost by the rule, as they were, and painted where the render shows them: the pond's drawn colour
    # stays in the 2 px above and below it
    for f, at, px in ((pond, (30, 30, 100, 100), 4900), (narrow, NARROW, 720)):
        styled = _repainted(done / f"{f.name}.png")
        x0, y0, x1, y1 = at
        assert styled[y0:y1, x0:x1].all() and int(styled.sum()) == px, f.name
        assert (_rgb(done / f"{f.name}.png")[~styled] == _drawing(tmp_path, f)[~styled]).all(), f.name
    left = 4 * columns if colour != DRAWN else SIZE * SIZE - 4900  # (the flat land is this drawing's ground too)
    assert int(_is(_rgb(done / f"{pond.name}.png"), colour).sum()) == left
    of_pond, of_narrow = report["bodies"]["repainted"]
    assert (of_pond["drawn_as_water"], of_pond["drawn_in_a_tint"]) == (0.0, share)
    assert (of_narrow["drawn_as_water"], of_narrow["drawn_in_polygon_px"], of_narrow["drawn_in_a_tint"]) == (
        0.0, 0, float(named > 0))
    assert report["bodies"]["left_as_drawn"] == [] and report["bodies"]["not_judged"] == []
    said = capsys.readouterr().out
    assert "bodies the drawing lost: 2 of 2 repainted" in said
    boxes = [b["bbox"] for b in (of_pond, of_narrow) if b["drawn_in_a_tint"] >= 0.5]
    assert len(boxes) == named
    line = f"to look at before tiles are cut: {named} of 2 have 50% or more of their water in a blue or teal tint"
    assert (line in said) == (named > 0) and ("to look at" in said) == (named > 0)
    if named:
        assert f"mosaic px: {boxes}" in said.split("to look at before tiles are cut")[1]


def test_a_body_left_as_drawn_has_no_tint_in_its_entry_and_any_water_blue_is_a_tint(tmp_path, monkeypatch, capsys):
    # The tint is said of the repainted bodies alone: a body the drawing drew stands in "left_as_drawn" as ever.
    # And the tint is the wider test: every water blue is a tint (so a lost body's "drawn_in_a_tint" is never
    # under its "drawn_as_water"), on a grid of colours and for the water blues of this file
    frames, done, report = _step_10(tmp_path, monkeypatch, TWO_PONDS, water_paint=True, repaint_bodies="lost")
    (kept,), (lost,) = report["bodies"]["left_as_drawn"], report["bodies"]["repainted"]
    assert "drawn_in_a_tint" not in kept and lost["drawn_in_a_tint"] == 0.0
    assert "to look at" not in capsys.readouterr().out
    rp = _script("10_repaint_water.py")
    grid = np.array([[r, g, b] for r in range(0, 256, 15) for g in range(0, 256, 15) for b in range(0, 256, 15)],
                    np.uint8).reshape(1, -1, 3)
    blue, tint = rp.drawn_blue(grid), rp.tinted(grid)
    assert 300 < int(blue.sum()) < int(tint.sum()) < grid.shape[1] // 2 and not (blue & ~tint).any()
    assert rp.tinted(np.array([[DRAWN_WATER, TANK_WATER, POND]], np.uint8)).all()
    assert not rp.tinted(np.array([[(0, 0, 0), (128, 128, 128), (255, 255, 255), (200, 60, 60), (60, 160, 60)]],
                                  np.uint8)).any()


def _fetched(scene):
    """`scene` with its water in the fetched water file (data/raw/<area>_water.geojson) and not among the build's
    bodies: Media's brook is mapped there, and a street's bridge band lies where the street crosses that water
    (pixelmedia.bridges)."""
    def moved(tmp_path, frames, frame, cam):
        scene(tmp_path, frames, frame, cam)
        bodies = waterpaint.water_bodies_path({"name": "t"})
        (tmp_path / "data" / "raw" / "t_water.geojson").write_text(bodies.read_text())
        bodies.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    return moved


BROOK = (14, 60, 114, 68)  # 100 x 8 px across the first kept frame


@pytest.mark.parametrize("x, where", [(24, "near the brook's end: its water beyond is 48 px from the band and more"),
                                      (64, "across its middle: no water 48 px from the band")])
def test_nothing_of_a_lost_body_without_a_colour_model_is_painted_in_a_bridge_band(tmp_path, monkeypatch, x, where):
    # test_nothing_of_a_lost_body_is_painted_in_a_bridge_band, for a brook of the fetched water file that the
    # model drew as grey paving, under a street it drew as a grey road
    def scene(tmp_path, frames, frame, cam):
        _fetched(_narrow(mapped=BROOK, at=0, river=False))(tmp_path, frames, frame, cam)
        _street_over(tmp_path, frames, frame, cam, x)
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(frames[0], 0, 50, SIZE, 78), PAVING)
        _fill(redraws, frames, _at(frames[0], x - 7, 0, x + 7, SIZE), ROAD)

    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_river=False,
                                    repaint_bodies="lost", bridge_bands=True)
    rp = _script("10_repaint_water.py")
    f = frames[0]
    frame, cam, _ = _lattice()
    band = rp.protected(rp.bridges_for({"name": "t", "bridge_bands": True}, frame, cam, *mosaic_origin(frames)),
                        f.col * SIZE, f.row * SIZE, SIZE)
    brook = np.zeros((SIZE, SIZE), bool)
    brook[60:68, 14:114] = True
    assert band[60:68, x - 6:x + 6].all() and (brook & ~band).sum() > 600  # the band is on the street; brook is left
    drawing, after, styled = _drawing(tmp_path, f), _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    assert (after[band] == drawing[band]).all(), "something was painted in the bridge band"
    assert (styled == (brook & ~band)).all() and _is(after, waterpaint.WATER_STYLE["base"])[styled].all()
    (body,) = report["bodies"]["repainted"]
    assert body["render_water_px"] == 800 and body["repainted_px"] == int(styled.sum()) == report["water_px_repainted"]
    assert body["colour_model"] is False and report["bridge_fallback"] == {"frames": [], "no_nearby_sample": []}


def test_nothing_of_a_lost_body_without_a_colour_model_is_painted_in_a_members_zone(tmp_path, monkeypatch):
    # The cables and the hanger zone of a bridge modeled in 3D (bridges.structure_zones_for), here a zone laid
    # over the first 23 columns of a water of 112 x 8 px. There the repaint keeps what the drawing drew as
    # river, by the river's drawn colours beyond the zone, and of a lost body the drawing has land there
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, water_paint=True,
                                    repaint_bodies="lost")
    _narrow(mapped=(8, 60, 120, 68))(tmp_path, frames, frame, cam)
    f = frames[1]
    members = box(f.col * SIZE, f.row * SIZE + 40, f.col * SIZE + 30, f.row * SIZE + 90)
    monkeypatch.setattr(rp, "structure_zones_for", lambda *a: (Polygon(), members))
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    zone = rp.protected(members, f.col * SIZE, f.row * SIZE, SIZE)
    water = np.zeros((SIZE, SIZE), bool)
    water[60:68, 8:120] = True
    assert zone[60:68, 8:30].all() and int((water & ~zone).sum()) > 700
    drawing, after, styled = _drawing(tmp_path, f), _rgb(done / f"{f.name}.png"), _repainted(done / f"{f.name}.png")
    assert (after[zone] == drawing[zone]).all(), "something was painted in the members zone"
    assert (styled == (water & ~zone)).all()
    (body,) = json.loads((done / "report.json").read_text())["bodies"]["repainted"]
    assert body["render_water_px"] == 896 and body["repainted_px"] == int(styled.sum())


def test_a_lost_body_without_a_colour_model_is_no_witness_of_the_rivers_drawn_colours(tmp_path, monkeypatch):
    # test_a_lost_body_is_no_witness_of_the_rivers_drawn_colours, with the narrow water in the pond's place: its
    # 720 px are land in the drawing, and banked as drawn river they would settle the band of the river's frame
    def scene(tmp_path, frames, frame, cam):
        _narrow()(tmp_path, frames, frame, cam)
        _street_over(tmp_path, frames, frame, cam, 64)
        redraws = tmp_path / "output" / "t" / "redraws" / "run1"
        _fill(redraws, frames, _at(frames[0], 14, 14, 114, 114), DRAWN_WATER)  # the river, drawn as water
        _fill(redraws, frames, _at(frames[0], 57, 0, 71, SIZE), DRAWN)         # its bridge, drawn in the land's colour

    frames, as_false, _ = _step_10(tmp_path / "a", monkeypatch, scene, water_paint=True, repaint_bodies=False,
                                   bridge_bands=True)
    frames, as_lost, report = _step_10(tmp_path / "b", monkeypatch, scene, water_paint=True, repaint_bodies="lost",
                                       bridge_bands=True)
    river, narrow = frames[0], frames[1]
    assert int(_repainted(as_lost / f"{narrow.name}.png").sum()) == 720 and len(report["bodies"]["repainted"]) == 1
    assert (as_lost / f"{river.name}.png").read_bytes() == (as_false / f"{river.name}.png").read_bytes()
    assert int(_is(_rgb(as_lost / f"{river.name}.png"), DRAWN)[14:114, 57:71].sum()) == 1400  # the bridge, as drawn


@pytest.mark.parametrize("drawn_in, in_polygon, lost", [("neither frame", 0, True), ("the left frame", 224, True),
                                                        ("the right frame", 320, False)])
def test_a_body_without_a_colour_model_is_judged_and_repainted_whole(tmp_path, monkeypatch, drawn_in, in_polygon,
                                                                    lost):
    # A water of 68 x 8 px over the border of two frames, 28 px of its length in the left one and 40 in the
    # right. It is judged once, by all the frames show of it (544 px of painted water: lost under 272 px of
    # drawn blue), and a lost one is one water on both sides of the border
    part = {"neither frame": [], "the left frame": [(100, 60, 128, 68)], "the right frame": [(128, 60, 168, 68)]}
    scene = _narrow(drawn=part[drawn_in], mapped=(100, 60, 168, 68), at=0, river=False)
    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    a, b = frames[0], frames[1]
    assert (b.x0, b.y0) == (a.x0 + SIZE, a.y0)
    (body,) = report["bodies"]["repainted" if lost else "left_as_drawn"]
    assert (body["render_water_px"], body["drawn_in_polygon_px"]) == (544, in_polygon)
    if lost:
        styled_l, styled_r = _repainted(done / f"{a.name}.png"), _repainted(done / f"{b.name}.png")
        assert styled_l[60:68, 100:].all() and int(styled_l.sum()) == 8 * 28
        assert styled_r[60:68, :40].all() and int(styled_r.sum()) == 8 * 40
        base = waterpaint.WATER_STYLE["base"]
        assert _is(_rgb(done / f"{a.name}.png"), base)[60:68, 100:].all()
        assert _is(_rgb(done / f"{b.name}.png"), base)[60:68, :40].all()
        assert body["repainted_px"] == 544 and body["frames"] == [a.name, b.name]
    else:
        for f in (a, b):
            assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all(), f.name


def test_a_mapped_water_no_kept_frame_shows_is_left_out_of_the_report(tmp_path, monkeypatch):
    # In the lattice's fourth cell of row 3, which is not kept: no frame shows it, nothing is judged or named
    scene = _narrow(mapped=(20, SIZE + 60, 110, SIZE + 68))  # below the second kept frame (column 3, row 2)
    frames, done, report = _step_10(tmp_path, monkeypatch, scene, water_paint=True, repaint_bodies="lost")
    assert (frames[1].col, frames[1].row) == (3, 2) and (3, 3) not in [(f.col, f.row) for f in frames]
    assert report["bodies"] == {"repaint_bodies": "lost", "min_share": 0.5, "repainted": [], "left_as_drawn": [],
                                "not_judged": []}
    for f in frames[1:]:
        assert (_rgb(done / f"{f.name}.png") == _drawing(tmp_path, f)).all(), f.name


def test_a_body_without_a_colour_model_is_judged_by_what_the_frames_of_the_drawing_show():
    # The renders can reach further than the drawing (a region run's known band has renders and no redraw of
    # the run): painted water there is no water this drawing lost. A body of 20 x 5 px whose left half the
    # drawing shows, 30 px of that half drawn as water: 50 px of painted water are counted, not 100
    rp = _script("10_repaint_water.py")
    g = box(2, 2, 22, 7)
    water = np.zeros((24, 24), bool)
    water[2:7, 2:22] = True
    asked = []

    def windows_of(models):
        asked.extend((m[0].wkb, m[2]) for m in models)
        return [(m[0], 0, 0, 24, np.zeros((24, 24), bool), water) for m in models]

    class Drawing:
        columns = 12  # of the window: what the frames of the drawing show of it

        def shown(self, x0, y0, w, h):
            out = np.zeros((h, w), bool)
            out[:, :self.columns] = True
            return out

        def region(self, x0, y0, w, h):
            out = np.zeros((h, w, 3), np.uint8)  # black where no frame shows anything, as a reader gives it
            out[:, :self.columns] = DRAWN
            out[2:7, 2:min(8, self.columns)] = DRAWN_WATER
            return out

    judged, few, lines = rp.lost_without_model([g], windows_of, Drawing(),
                                               lambda x0, y0, w, h: np.zeros((h, w), bool))
    ((body, entry, lost),) = judged
    assert asked == [(g.wkb, rp.PAINT_ALONE)] and body is g and few == [] and not lost
    assert lines == []  # (the third list: the lost lines, each with what the drawing drew in its place; none here)
    assert entry == {"area_px": 100, "bbox": [2, 2, 22, 7], "render_water_px": 50, "drawn_as_water": 0.6,
                     "water_by": "paint", "colour_model": False, "drawn_in_polygon_px": 30}
    # and whether its water is an area is a matter of what the frames show too: with 4 of its columns in a frame
    # (20 px of painted water, 4 px wide) the body is not judged, though the render has it 5 px wide beyond
    cut = Drawing()
    cut.columns = 6
    judged, few, lines = rp.lost_without_model([g], windows_of, cut, lambda x0, y0, w, h: np.zeros((h, w), bool))
    assert judged == [] and lines == [] and few == [
        {"area_px": 100, "bbox": [2, 2, 22, 7], "render_water_px": 20, "drawn_as_water": 1.0, "why": NO_AREA}]


def test_water_the_drawing_drew_beside_a_bodys_polygon_is_not_the_bodys():
    # The water blue that keeps a body without a colour model is the blue in its polygon, to the pixel: a basin
    # of 20 x 5 px drawn as land, in a drawing that is water everywhere else (a pond drawn right round it), is
    # lost. With one row of the basin drawn as well (20 px, under half of its 100) it still is; with three it is
    # drawn
    rp = _script("10_repaint_water.py")
    g = box(10, 10, 30, 15)
    inside = waterpaint.rasterize_view(g, 0, 0, 1.0, 40, 40)  # the polygon as the repaint rasterizes it
    water = np.zeros((40, 40), bool)
    water[10:15, 10:30] = True
    assert inside[water].all() and 100 <= int(inside.sum()) <= 126

    def judge(rows_drawn):
        class Drawing:
            def shown(self, x0, y0, w, h):
                return np.ones((h, w), bool)

            def region(self, x0, y0, w, h):
                out = np.full((h, w, 3), DRAWN_WATER, np.uint8)
                out[inside] = DRAWN
                out[10:10 + rows_drawn, 10:30] = DRAWN_WATER
                return out

        judged, few, lines = rp.lost_without_model(
            [g], lambda models: [(m[0], 0, 0, 40, np.zeros((40, 40), bool), water) for m in models], Drawing(),
            lambda x0, y0, w, h: np.zeros((h, w), bool))
        ((_, entry, lost),) = judged
        assert few == [] and lines == [] and entry["render_water_px"] == 100
        return entry["drawn_in_polygon_px"], entry["drawn_as_water"], lost

    assert judge(0) == (0, 0.0, True)
    assert judge(1) == (20, 0.2, True)
    assert judge(3) == (60, 0.6, False)


def test_a_lost_round_tank_without_a_colour_model_is_counted_with_the_round_ones(tmp_path, monkeypatch):
    # At 0.25 m a pixel: a round basin 6 m across (24 x 17 px on the screen, some 360 px as it is rasterized:
    # too small for a colour model), the only mapped water, drawn as land. "round_plain_bodies" counts the
    # repainted bodies that are round tanks, also where no body has a colour model
    from shapely.affinity import scale, translate
    from shapely.geometry import Point

    rp = _script("10_repaint_water.py")
    cfg, frame, _, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, water_paint=True, repaint_bodies="lost",
                                  repaint_round_plain=True)
    cam = IsoCamera(54, 45, 0.25)
    cfg["camera"]["meters_per_pixel"] = 0.25
    monkeypatch.setattr(rp, "area_setup", lambda c: (frame, cam, frames))
    (tmp_path / "data" / "raw" / "t_water_nhd.geojson").unlink()
    f = frames[1]
    basin = scale(Point(64, 64).buffer(1.0, 64), 12, 8.5)
    render = np.full((SIZE, SIZE, 3), LAWN, np.uint8)
    seen = waterpaint.rasterize_view(basin, 0, 0, 1.0, SIZE, SIZE)
    render[seen] = BASE
    Image.fromarray(render).save(tmp_path / "output" / "t" / "renders" / f"{f.name}.png")
    xs, ys = np.asarray(translate(basin, f.x0, f.y0).exterior.coords).T
    lon, lat = frame.to_wgs84(*cam.screen_to_ground(xs, ys, 0.0))
    processed = waterpaint.water_bodies_path({"name": "t"}).parent
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "t_scene.json").write_text(json.dumps({"trees": []}))
    (processed / "t_water_bodies.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"source": "lidar_void"}, "geometry": {
            "type": "Polygon", "coordinates": [[[float(x), float(y)] for x, y in zip(lon, lat)]]}}]}))
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"])
    rp.main()
    done = tmp_path / "output" / "t" / "postprocessed" / "run1" / "water"
    report = json.loads((done / "report.json").read_text())
    base = _is(_rgb(done / f"{f.name}.png"), waterpaint.WATER_STYLE["base"])
    # the basin is water again, in the base colour (a pixel or two of its rim can lie outside the polygon as
    # the file gives it back)
    assert 340 < int(seen.sum()) < 380 and int((base & seen).sum()) >= int(seen.sum()) - 4 and not (base & ~seen).any()
    (body,) = report["bodies"]["repainted"]
    assert body["colour_model"] is False and report["water_bodies"][0]["median_rgb"] is None
    assert report["round_plain_bodies"] == 1


def test_a_reader_says_which_pixels_a_frame_shows(tmp_path):
    rp = _script("10_repaint_water.py")
    _, _, frames = _lattice()
    reader = rp.FrameReader(tmp_path / "no such folder", frames, SIZE)  # no file is opened for this
    shown = reader.shown(2 * SIZE - 10, 2 * SIZE - 10, 2 * SIZE + 20, 2 * SIZE + 20)
    kept = np.zeros((2 * SIZE + 20, 2 * SIZE + 20), bool)
    kept[10:10 + SIZE, 10:10 + 2 * SIZE] = True           # the two frames of row 2
    kept[10 + SIZE:10 + 2 * SIZE, 10:10 + SIZE] = True    # the one of row 3
    assert shown.dtype == bool and (shown == kept).all()
    # a rectangle no frame shows, also one left of and above the lattice's corner; and one inside a frame
    assert not reader.shown(0, 0, 2 * SIZE, 2 * SIZE).any() and not reader.shown(-300, -200, 100, 60).any()
    assert reader.shown(-300, -200, 100, 60).shape == (60, 100) and reader.shown(2 * SIZE + 5, 2 * SIZE + 7, 9, 4).all()
    # a reader of some of the frames (a region's): the others are not shown
    part = rp.FrameReader(None, frames, SIZE, paths={frames[0].name: tmp_path / "x.png"})
    row = part.shown(2 * SIZE, 2 * SIZE, 2 * SIZE, SIZE)
    assert row[:, :SIZE].all() and not row[:, SIZE:].any()


# ---------------------------------------------------------------- a trial from the command line


def _hashes(folder):
    import hashlib

    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_a_trial_is_written_beside_the_finished_stage_and_leaves_it_alone(tmp_path, monkeypatch):
    # Media's case: the config leaves the bodies as drawn, the finished stage is water/, and the trial of
    # "lost" must neither edit the config nor change a byte of that stage
    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, water_paint=True,
                                    repaint_bodies=False)
    TWO_PONDS(tmp_path, frames, frame, cam)
    usual = ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"]
    monkeypatch.setattr(sys, "argv", usual)
    rp.main()
    run = tmp_path / "output" / "t" / "postprocessed" / "run1"
    finished = _hashes(run / "water")
    assert sorted(finished) == sorted([f"{f.name}.png" for f in frames] + ["mosaic.png", "report.json"])
    assert "command_line" not in json.loads((run / "water" / "report.json").read_text())
    monkeypatch.setattr(sys, "argv", usual + ["--repaint-bodies", "lost", "--stage", "water_lost"])
    rp.main()
    assert sorted(p.name for p in run.iterdir()) == ["water", "water_lost"]
    assert _hashes(run / "water") == finished, "the trial changed the finished stage"
    trial = _hashes(run / "water_lost")
    assert sorted(trial) == sorted(finished)
    # the frame with the lost pond differs, the mosaic with it and the report; every other frame is the same
    # file, byte for byte
    river, drawn, lost = frames
    assert {n for n in trial if trial[n] != finished[n]} == {f"{lost.name}.png", "mosaic.png", "report.json"}
    assert _repainted(run / "water_lost" / f"{lost.name}.png")[30:100, 30:100].all()
    mosaic = _rgb(run / "water_lost" / "mosaic.png")
    for f in frames:
        cell = mosaic[f.row * SIZE:(f.row + 1) * SIZE, f.col * SIZE:(f.col + 1) * SIZE]
        assert (cell == _rgb(run / "water_lost" / f"{f.name}.png")).all(), f.name
    report = json.loads((run / "water_lost" / "report.json").read_text())
    assert report["command_line"] == {"repaint_bodies": "lost", "stage": "water_lost"}
    assert report["bodies"]["repaint_bodies"] == "lost" and len(report["bodies"]["repainted"]) == 1
    assert cfg["repaint_bodies"] is False  # the config the script was handed is as it was


@pytest.mark.parametrize("word, value, other, styled_px", [
    ("true", True, False, (4900, 4900)), ("false", False, "grow", (0, 0)),
    ("grow", "grow", "lost", (74 * 74, 4900)), ("lost", "lost", True, (0, 4900))])
def test_each_word_of_the_option_stands_for_a_setting_of_the_config(tmp_path, monkeypatch, word, value, other,
                                                                    styled_px):
    frames, by_key, key_report = _step_10(tmp_path / "a", monkeypatch, TWO_PONDS, water_paint=True,
                                          repaint_bodies=value)
    frames, run, cfg = _step_10_with(tmp_path / "b", monkeypatch, TWO_PONDS, ["--repaint-bodies", word],
                                     water_paint=True, repaint_bodies=other)
    assert sorted(p.name for p in run.iterdir()) == ["water"] and cfg["repaint_bodies"] == other
    for f in frames:
        assert (run / "water" / f"{f.name}.png").read_bytes() == (by_key / f"{f.name}.png").read_bytes(), f.name
    # (the four settings make four different things of these two ponds, so no word can pass for another)
    assert tuple(int(_repainted(run / "water" / f"{f.name}.png").sum()) for f in frames[1:]) == styled_px
    report = json.loads((run / "water" / "report.json").read_text())
    assert report.pop("command_line") == {"repaint_bodies": word} and report == key_report


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "../water", "water/", " water", "water ", "a\\b", "water_band",
                                  # in other letters: the same folders where capitals and small letters are one
                                  # (a Mac's file system: --stage Water wrote the trial into the finished stage)
                                  "Water", "WATER", "Water_Band", "WATER_BAND"])
def test_a_stage_that_is_not_one_folder_of_the_run_is_refused(tmp_path, monkeypatch, capsys, name):
    rp = _script("10_repaint_water.py")
    _area(tmp_path, monkeypatch, rp, clip_to_city=True)
    assert rp.stage_problem(name) and rp.stage_problem("water") is None and rp.stage_problem("water_lost") is None
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", f"--stage={name}"])
    with pytest.raises(SystemExit) as stopped:
        rp.main()
    assert stopped.value.code == 2 and "--stage" in capsys.readouterr().err
    assert not (tmp_path / "output" / "t" / "postprocessed").exists()  # nothing was written, anywhere


def test_a_folder_that_is_there_is_written_again_only_as_a_trial_of_the_same_name(tmp_path, monkeypatch):
    import shutil

    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, water_paint=True,
                                    repaint_bodies=False)
    TWO_PONDS(tmp_path, frames, frame, cam)
    usual = ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"]
    run = tmp_path / "output" / "t" / "postprocessed" / "run1"
    # another step's frames beside water/ (the pixelizer's px2c96): --stage px2c96 wrote over them without a word
    (run / "px2c96").mkdir(parents=True)
    for f in frames:
        Image.new("RGB", (SIZE, SIZE), (1, 2, 3)).save(run / "px2c96" / f"{f.name}.png")
    theirs = _hashes(run / "px2c96")
    monkeypatch.setattr(sys, "argv", usual + ["--repaint-bodies", "lost", "--stage", "px2c96"])
    with pytest.raises(SystemExit, match="is there already"):
        rp.main()
    assert _hashes(run / "px2c96") == theirs and sorted(p.name for p in run.iterdir()) == ["px2c96"]
    # a trial is written, and written again under its own name ...
    monkeypatch.setattr(sys, "argv", usual + ["--repaint-bodies", "lost", "--stage", "trial"])
    rp.main()
    first = _hashes(run / "trial")
    (run / "trial" / f"{frames[2].name}.png").write_bytes(b"spoilt")
    rp.main()
    assert _hashes(run / "trial") == first and "report.json" in first
    # ... but not under another: the same files in a folder of another name are not this stage's
    shutil.copytree(run / "trial", run / "copy")
    monkeypatch.setattr(sys, "argv", usual + ["--stage", "copy"])
    with pytest.raises(SystemExit, match="is there already"):
        rp.main()
    assert _hashes(run / "copy") == first
    # an empty folder is nobody's, and the finished stage is written as ever, whatever it holds
    (run / "empty").mkdir()
    (run / "water").mkdir()
    (run / "water" / "a file of something else").write_text("x")
    for stage in ("empty", "water"):
        monkeypatch.setattr(sys, "argv", usual + ["--stage", stage])
        rp.main()
        assert "report.json" in _hashes(run / stage)
    # the rule itself: a folder's own report must name the stage
    assert rp.stage_taken(run / "trial", "trial") is None and rp.stage_taken(run / "nothing here", "x") is None
    assert rp.stage_taken(run / "empty", "empty") is None  # (written a moment ago under that name)
    assert "is there already" in rp.stage_taken(run / "trial", "another")
    assert "is there already" in rp.stage_taken(run / "water", "trial")  # a report without "command_line"
    assert rp.stage_taken(run / "px2c96", "water") is None  # the default stage is asked nothing
    (run / "a_file").write_text("x")
    assert "no folder" in rp.stage_taken(run / "a_file", "a_file")


def test_a_trial_repairs_invented_water_in_its_own_folder(tmp_path, monkeypatch):
    # The pass after the repaint rewrites frames of the stage it is told. In a trial that is the trial's
    # folder: were it the finished stage's, the trial would keep the model's invented water and water/ would
    # be written by a run that promised to leave it alone
    def scene(tmp_path, frames, frame, cam):
        _water_scene(lambda frames: [(_at(frames[2], 30, 30, 100, 100), [])])(tmp_path, frames, frame, cam)
        drawing = np.full((SIZE, SIZE, 3), DRAWN, np.uint8)
        drawing[40:80, 40:60] = DRAWN_WATER  # water the model invented on the lawn of the second frame
        drawing[60:80, 60:90] = DRAWN_WATER
        Image.fromarray(drawing).save(tmp_path / "output" / "t" / "redraws" / "run1" / f"{frames[1].name}.png")

    rp = _script("10_repaint_water.py")
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, rp, clip_to_city=True, water_paint=True,
                                    repaint_bodies=False)
    scene(tmp_path, frames, frame, cam)
    usual = ["10_repaint_water.py", "--prompt", "run1", "--invented-water", "fix"]
    monkeypatch.setattr(sys, "argv", usual)
    rp.main()
    run = tmp_path / "output" / "t" / "postprocessed" / "run1"
    finished = _hashes(run / "water")
    lawn, pond = frames[1], frames[2]
    assert not _is(_rgb(run / "water" / f"{lawn.name}.png"), DRAWN_WATER).any()  # repaired in the finished stage
    # make the finished stage tell: were its frame rewritten by the trial, its bytes would be the repair's again
    (run / "water" / f"{lawn.name}.png").write_bytes(b"not to be touched")
    monkeypatch.setattr(sys, "argv", usual + ["--repaint-bodies", "lost", "--stage", "water_lost"])
    rp.main()
    assert (run / "water" / f"{lawn.name}.png").read_bytes() == b"not to be touched"
    trial = _hashes(run / "water_lost")
    report = json.loads((run / "water_lost" / "report.json").read_text())
    assert report["invented_water"]["frames_rewritten"] == [lawn.name]
    assert not _is(_rgb(run / "water_lost" / f"{lawn.name}.png"), DRAWN_WATER).any(), "the invented water was kept"
    assert trial[f"{lawn.name}.png"] == finished[f"{lawn.name}.png"]  # the same repair, byte for byte
    assert {n for n in trial if trial[n] != finished[n]} == {f"{pond.name}.png", "mosaic.png", "report.json"}


def test_a_word_that_is_no_setting_of_the_bodies_is_refused(tmp_path, monkeypatch, capsys):
    rp = _script("10_repaint_water.py")
    _area(tmp_path, monkeypatch, rp, clip_to_city=True)
    for word in ("maybe", "Lost", "1", ""):
        monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", f"--repaint-bodies={word}"])
        with pytest.raises(SystemExit) as stopped:
            rp.main()
        assert stopped.value.code == 2 and "--repaint-bodies" in capsys.readouterr().err
    assert not (tmp_path / "output" / "t" / "postprocessed").exists()


def test_a_region_run_takes_no_other_stage_than_water(tmp_path, monkeypatch):
    # A region run also repaints the known band into water_band/, which the tile builder reads: a trial of it
    # under another stage name would still write there
    rp = _script("10_repaint_water.py")
    _area(tmp_path, monkeypatch, rp, clip_to_city=True)
    monkeypatch.setattr(rp, "known_for", lambda cfg, args: [{"cfg": {"name": "south"}, "frames": [],
                                                             "prompt": "run1", "stage": "water"}])
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--stage", "trial"])
    with pytest.raises(SystemExit, match="region run"):
        rp.main()
    assert not (tmp_path / "output" / "t" / "postprocessed").exists()


@pytest.mark.filterwarnings("ignore:divide by zero encountered:RuntimeWarning")
def test_the_one_mosaic_repaint_writes_the_stage_it_is_told(tmp_path, monkeypatch):
    rp = _script("10_repaint_water.py")
    _area(tmp_path / "a", monkeypatch, rp)  # no key sends this area through the frames
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1"])
    rp.main()
    usual = tmp_path / "a" / "output" / "t" / "postprocessed" / "run1"
    rp = _script("10_repaint_water.py")
    _area(tmp_path / "b", monkeypatch, rp)
    monkeypatch.setattr(sys, "argv", ["10_repaint_water.py", "--prompt", "run1", "--stage", "trial"])
    rp.main()
    run = tmp_path / "b" / "output" / "t" / "postprocessed" / "run1"
    assert sorted(p.name for p in usual.iterdir()) == ["water"] and sorted(p.name for p in run.iterdir()) == ["trial"]
    as_usual, trial = _hashes(usual / "water"), _hashes(run / "trial")
    assert "water_mask.png" in trial and sorted(trial) == sorted(as_usual)
    assert {n for n in trial if trial[n] != as_usual[n]} == {"report.json"}
    report = json.loads((run / "trial" / "report.json").read_text())
    assert report.pop("command_line") == {"stage": "trial"} and "mode" not in report
    assert report == json.loads((usual / "water" / "report.json").read_text())
