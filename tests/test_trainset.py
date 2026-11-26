"""The training set (scripts/13_build_trainset.py, pixelmedia.trainset_views):
which views are planned, what each is told about water, what a run sends and
spends, what QA holds a target to, and what the eye is pointed at.

The script was written for Old City: its area, its training columns 0-3 and
its prompt stood in constants, every target had the river's repaint, and the
flat-share rule passed a copy of a render that is flat already. On Media's
lattice (28 frames on 10 x 7 cells) it would have rendered, sent and paid for
152 views on or over empty cells, told every view that it holds no water,
and stopped at the repaint for want of a river.

Nothing here sends anything or starts a browser. The teacher is a stand-in
that records what it is handed and answers with a picture made from it; the
renderer is a stand-in that cuts views from a made-up town; the functions a
connection would need raise, and so does any reading of a key file outside
the test's own folder.
"""

import importlib.util
import io
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageOps
from shapely.geometry import box

from pixelmedia import browser_render, gemini, sources, waterpaint
from pixelmedia import trainset_views as tv
from pixelmedia.projection import REPO_ROOT, Frame, IsoCamera, LocalFrame, area_setup, load_config

SIZE = 128
CORNER = (-3 * SIZE, -2 * SIZE)  # screen px of lattice cell (0, 0)
# As Media: the first kept frame is column 2, row 2, and the lattice has a cell without a frame inside its
# rectangle, (2, 4)
KEPT = [(2, 2), (3, 2), (4, 2), (2, 3), (3, 3), (4, 3), (3, 4), (4, 4)]
HELD = "frame_04_04"
TEMPLATE = "Redraw this render.\n\n{water_sentence}\n\nOne image.\n"
NONE = "WATER IN THIS VIEW: none. Nothing in this view is water, so nothing in it uses the water colour."
PRICE = gemini.PRICE_PER_IMAGE
# Media's 28 frames (config/media_borough.json on Nov. 26, 2026), as (column, row)
MEDIA_CELLS = [(2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4), (3, 5), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6), (5, 2),
               (5, 3), (5, 4), (5, 5), (5, 6), (6, 2), (6, 3), (6, 4), (6, 5), (7, 2), (7, 3), (7, 4), (7, 5), (8, 3),
               (8, 4), (9, 3)]
MEDIA_HELD = ["frame_04_03", "frame_07_04", "frame_02_03", "frame_05_06"]
REAL_MAKE_CLIENT = gemini.make_client


def _script():
    spec = importlib.util.spec_from_file_location("trainset13", REPO_ROOT / "scripts" / "13_build_trainset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def nothing_leaves_and_no_key_is_read(tmp_path, monkeypatch):
    """Every test: a connection raises, the real client cannot be made, a
    browser cannot be started, the key file is the test's own, and the
    environment holds no key."""
    def no_network(*args, **kwargs):
        raise AssertionError("a test tried to reach the network")

    for name in ("create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)

    import dotenv
    real_load = dotenv.load_dotenv

    def load_only_the_tests_own(path=None, *args, **kwargs):
        assert path is not None and tmp_path in Path(path).parents, f"a key file outside the test was asked for: {path}"
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(dotenv, "load_dotenv", load_only_the_tests_own)
    monkeypatch.setattr(gemini, "env_file", lambda: tmp_path / ".env")
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    from google import genai

    def no_real_client(*args, **kwargs):
        raise AssertionError("the service's real client was made")

    monkeypatch.setattr(genai, "Client", no_real_client)

    def no_browser(self):
        raise AssertionError("a test started the real renderer")

    monkeypatch.setattr(browser_render.Renderer, "__enter__", no_browser)


# --- a made-up town --------------------------------------------------------

def _frames(cells=KEPT, size=SIZE, corner=CORNER):
    return [Frame(col=c, row=r, x0=corner[0] + c * size, y0=corner[1] + r * size, size=size) for c, r in cells]


LEVELS = (32, 96, 160, 224)  # the town's colours: the middles of the four steps a 2-bit posterize knows
STREET = (160, 160, 160)


def _ground():
    """The town as one picture of its lattice rectangle (5 x 5 cells): lots
    of every size in distinct colours, laid anyhow on streets of neutral
    gray (no two views alike, so that a picture can be registered), with a
    photo's grain."""
    rng = np.random.default_rng(7)
    side = 5 * SIZE
    a = np.zeros((side, side, 3), np.float32)
    a[:] = STREET
    for _ in range(420):
        x, y, w, h = rng.integers(0, side), rng.integers(0, side), rng.integers(12, 60), rng.integers(12, 60)
        a[y:y + h, x:x + w] = rng.choice(LEVELS, 3)
    a += rng.normal(0, 4, a.shape[:2])[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _cell(ground, f):
    """A frame's own square of the town's picture."""
    return ground.crop((f.col * SIZE, f.row * SIZE, (f.col + 1) * SIZE, (f.row + 1) * SIZE))


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _redraw(img):
    """What a teacher that redraws makes of a picture: every edge where it
    was, flat fills in other tones (24 levels off the render's), no grain."""
    return Image.eval(ImageOps.posterize(img.convert("RGB"), 2), lambda v: min(255, v + 56))


def _collection(frame, cam, shapes):
    feats = []
    for g in shapes:
        x, y = (list(v) for v in g.exterior.coords.xy)
        e, n = cam.screen_to_ground(x, y, 0.0)
        lon, lat = frame.to_wgs84(e, n)
        feats.append({"type": "Feature", "properties": {}, "geometry": {
            "type": "Polygon", "coordinates": [[[float(a), float(b)] for a, b in zip(lon, lat)]]}})
    return json.dumps({"type": "FeatureCollection", "features": feats})


class Views:
    """The renderer, standing in: cuts a view from the town's picture and
    notes every view it is asked for. No browser, no web server."""

    def __init__(self, ground, mpp=1.0):
        self.ground, self.mpp, self.asked, self.entered = ground, mpp, [], 0

    def __call__(self, scene_rel, size):
        self.scene_rel = scene_rel
        return self

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        return False

    def view(self, fr, mode="color"):
        x0 = round(fr["left"] / self.mpp) - CORNER[0]
        y0 = round(-fr["top"] / self.mpp) - CORNER[1]
        span = round((fr["right"] - fr["left"]) / self.mpp)
        self.asked.append((x0, y0, span, mode))
        if mode == "mask":
            return Image.new("RGB", (SIZE, SIZE))
        return self.ground.crop((x0, y0, x0 + span, y0 + span)).resize((SIZE, SIZE), Image.NEAREST)


class Teacher:
    """The service's client, standing in. `answer(n, picture)` says what the
    n-th call (from 1) comes back with: a PIL picture, or an exception to
    raise. It records every request and can do nothing else."""

    def __init__(self, answer=None):
        self.requests, self.answer = [], answer or (lambda n, picture: _redraw(picture))
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *args, **kwargs):
        assert not args, "the request is handed over by name"
        self.requests.append(kwargs)
        sent = Image.open(io.BytesIO(kwargs["contents"][0].inline_data.data)).convert("RGB")
        back = self.answer(len(self.requests), sent)
        if isinstance(back, Exception):
            raise back
        part = SimpleNamespace(inline_data=SimpleNamespace(data=_png(back)))
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    def pictures(self):
        return [r["contents"][0].inline_data.data for r in self.requests]


def _town(tmp_path, monkeypatch, script, teacher=None, **keys):
    """A town of eight 128 px frames under tmp_path, laid out as the scene
    build and the renderer leave one. Its build painted a pond of 40 x 40
    px in frame_03_03 (9.8 % of the frame, 39 % of its lower right quarter);
    the fetched layer holds a strip in frame_02_02 instead, the land cover's
    guess, which a town that paints its water does not read. It has a
    profile in the script: prompt test_v1, frame_04_04 held out, the copy
    rule. Returns a namespace with what the tests ask about."""
    cfg = {"name": "t", "label": "Test", "camera": {"frame_px": SIZE, "meters_per_pixel": 1.0},
           "water_paint": True, "repaint_river": False}
    cfg.update(keys)
    cfg = {k: v for k, v in cfg.items() if v is not None}
    frame, cam, frames = LocalFrame([-75.40, 39.91, -75.38, 39.93]), IsoCamera(54, 45, 1.0), _frames()
    by_name = {f.name: f for f in frames}
    f33 = by_name["frame_03_03"]
    pond = box(f33.x0 + 70, f33.y0 + 70, f33.x0 + 110, f33.y0 + 110)
    raw, processed = tmp_path / "data" / "raw", tmp_path / "data" / "processed"
    renders = tmp_path / "output" / "t" / "renders"
    for d in (raw, processed, renders, tmp_path / "prompts"):
        d.mkdir(parents=True)
    (processed / "t_water_bodies.geojson").write_text(_collection(frame, cam, [pond]))
    f22 = by_name["frame_02_02"]
    strip = box(f22.x0 + 10, f22.y0 + 10, f22.x0 + 30, f22.y0 + 90)
    (raw / "t_water.geojson").write_text(_collection(frame, cam, [strip]))
    (processed / "t_scene.json").write_text(json.dumps({"trees": []}))
    ground = _ground()
    for f in frames:
        _cell(ground, f).save(renders / f"{f.name}.png")
    (tmp_path / "prompts" / "test_v1.txt").write_text(TEMPLATE)
    monkeypatch.setattr(sources, "RAW", raw)
    views = Views(ground)
    monkeypatch.setattr(script, "load_config", lambda *a: cfg)
    monkeypatch.setattr(script, "area_setup", lambda c: (frame, cam, frames))
    monkeypatch.setattr(script, "area_dir", lambda c, *parts: tmp_path.joinpath("output", c["name"], *parts))
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(script, "make_renderer", views)
    monkeypatch.setitem(script.PROFILES, "t", {"prompt": "test_v1", "held_out_frames": [HELD], "qa": tv.QA_COPY})
    teacher = teacher or Teacher()
    monkeypatch.setattr(gemini, "make_client", lambda: teacher)
    return SimpleNamespace(cfg=cfg, frame=frame, cam=cam, frames=frames, by_name=by_name, ground=ground, views=views,
                           teacher=teacher, root=tmp_path, out=tmp_path / "output" / "t" / "trainset",
                           renders=renders, run_log=tmp_path / "output" / "teacher_runs.jsonl",
                           plan=tv.plan(frames, SIZE, [HELD]))


def _run(script, *args):
    return script.main(list(args))


def _rows(town):
    path = town.out / "manifest.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _control_of(town, v):
    """The picture of a view as the stand-in renderer cuts it."""
    return town.ground.crop((v.gx, v.gy, v.gx + v.span, v.gy + v.span)).resize((SIZE, SIZE), Image.NEAREST)


def _one_plain_line(stop) -> str:
    line = str(stop.value)
    assert isinstance(stop.value.code, str) and line and "\n" not in line and "Traceback" not in line
    return line


# --- the plan ---------------------------------------------------------------

def _parents_plan_views(cfg, frames):
    """plan_views of the script as the parent project left it (commit
    7b888a2), word for word, with its two constants."""
    TRAIN_COLS, HELDOUT_X = range(0, 4), 4096
    size = cfg["camera"]["frame_px"]
    rows = max(f.row for f in frames) + 1
    views = []
    for f in frames:
        if f.col in TRAIN_COLS:
            views.append((f"lattice_{f.name}", "lattice", f.col * size, f.row * size, size))
    half = size // 2
    for gy in range(half // 2, rows * size - size + 1, half):
        for gx in range(half // 2, HELDOUT_X - size + 1, half):
            views.append((f"shift_{gx:05d}_{gy:05d}", "shift", gx, gy, size))
    for f in frames:
        if f.col not in TRAIN_COLS:
            continue
        for qy in (0, 1):
            for qx in (0, 1):
                views.append((f"zoom_{f.name}_q{qx}{qy}", "zoom",
                              f.col * size + qx * half, f.row * size + qy * half, half))
    return views


def test_old_citys_plan_is_the_one_the_parent_made():
    """A pin: the parent's own area gets the views it always got, in the
    same order (20 lattice frames, 48 shifted views, 80 quarters)."""
    script = _script()
    cfg = load_config("oldcity")
    _, _, frames = area_setup(cfg)
    views = script.plan_views(cfg, frames)
    assert views == _parents_plan_views(cfg, frames)
    assert [sum(1 for v in views if v[1] == k) for k in ("lattice", "shift", "zoom")] == [20, 48, 80]


def test_old_citys_profile_is_the_parents_prompt_columns_rule_and_repaint():
    script = _script()
    cfg = load_config("oldcity")
    _, _, frames = area_setup(cfg)
    prof = script.area_profile(cfg, frames)
    assert prof["prompt"] == "redraw_v3" and prof["qa"] == tv.QA_FLAT == "flat"
    assert sorted(prof["held_out"]) == sorted(f.name for f in frames if f.col >= 4)
    assert script.repaints_water(cfg) is True  # its targets get the river's repaint, as they always did


def _touches(view, cells, size):
    """The cells of `cells` a view's square overlaps, worked out with shapes (not as the planner does)."""
    _, _, gx, gy, span = view
    square = box(gx, gy, gx + span, gy + span)
    return {c for c in cells if box(c[0] * size, c[1] * size, (c[0] + 1) * size, (c[1] + 1) * size)
            .intersection(square).area > 0}


def test_medias_views_lie_on_drawn_frames_and_touch_no_held_out_frame():
    script = _script()
    size = 1024
    cfg = {"name": "media_borough", "camera": {"frame_px": size}}
    frames = _frames(MEDIA_CELLS, size, (-5 * size, -4 * size))
    prof = script.area_profile(cfg, frames)
    assert prof == {"prompt": "redraw_v5", "held_out": [f.name for f in frames if f.name in MEDIA_HELD],
                    "qa": "copy", "note": ""}
    assert sorted(prof["held_out"]) == sorted(MEDIA_HELD)
    views = script.plan_views(cfg, frames)
    assert [sum(1 for v in views if v[1] == k) for k in tv.KINDS] == [24, 24, 96]
    assert len({v[0] for v in views}) == len(views) == 144
    drawn = set(MEDIA_CELLS)
    every_cell = {(c, r) for c in range(10) for r in range(7)}
    held = {(int(n[6:8]), int(n[9:11])) for n in MEDIA_HELD}
    for v in views:
        assert not _touches(v, every_cell - drawn, size), f"{v[0]} lies on a cell without a frame"
        assert not _touches(v, held, size), f"{v[0]} touches a held-out frame"
    # with nothing held out: what the scoping round counted (28 + 64 + 112), and 152 positions left unplanned
    plan = tv.plan(frames, size, [])
    assert plan.counts() == {"lattice": 28, "shift": 64, "zoom": 112, "total": 204}
    assert plan.counts("off_lattice") == {"lattice": 0, "shift": 152, "zoom": 0, "total": 152}
    held_plan = tv.plan(frames, size, MEDIA_HELD)
    assert held_plan.counts("held_out") == {"lattice": 4, "shift": 40, "zoom": 16, "total": 60}
    assert {v.id for v in held_plan.views} | {v.id for v in held_plan.held_out} == {v.id for v in plan.views}
    for v in held_plan.held_out:
        assert _touches(v.as_tuple(), held, size) and not _touches(v.as_tuple(), every_cell - drawn, size)
    # the config in the repository gives these 28 frames (it needs the borough's outline, which git does not hold)
    if (REPO_ROOT / "data" / "raw" / "city_limits.geojson").exists():
        real = area_setup(load_config("media_borough"))[2]
        assert sorted((f.col, f.row) for f in real) == sorted(MEDIA_CELLS)


def test_the_held_out_frames_are_an_argument(tmp_path, monkeypatch, capsys):
    script = _script()
    town = _town(tmp_path, monkeypatch, script)
    assert [k for k in town.plan.counts().values()] == [7, 8, 28, 43]
    _run(script, "--dry-run")
    text = capsys.readouterr().out
    assert f"held out, never sent: {HELD} (9 views: lattice 1, shift 4, zoom 4)" in text
    assert "43 pairs planned: lattice 7, shift 8, zoom 28" in text
    # of the 64 shifted positions on the lattice's 5 x 5 cells, 12 lie wholly on frames
    assert "not planned: 52 positions on or over a lattice cell without a frame" in text
    _run(script, "--dry-run", "--held-out", "frame_02_02", "frame_03_04")
    text = capsys.readouterr().out
    assert "held out, never sent: frame_02_02, frame_03_04 (" in text and HELD not in text.split("\n")[3]
    _run(script, "--dry-run", "--held-out")
    assert "52 pairs planned: lattice 8, shift 12, zoom 32; 0 views held out with 0 frames" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        _run(script, "--dry-run", "--held-out", "frame_09_09")
    assert "frame_09_09" in _one_plain_line(stop) and "Nothing was sent" in str(stop.value)
    # an area without a profile is not given a set by oversight: a paid run stops, and a dry run shows the
    # parent project's plan (its prompt, the frames from column 4 on held out, its rule) and says so
    monkeypatch.delitem(script.PROFILES, "t")
    with pytest.raises(SystemExit) as stop:
        _run(script)
    assert "t has no training-set profile" in _one_plain_line(stop) and "Nothing was sent" in str(stop.value)
    assert town.teacher.requests == [] and not town.out.exists()
    (tmp_path / "prompts" / "redraw_v3.txt").write_text(TEMPLATE)
    capsys.readouterr()
    _run(script, "--dry-run")
    text = capsys.readouterr().out
    assert ("t has no training-set profile (PROFILES in scripts/13_build_trainset.py: oldcity, media_borough): shown "
            "with the parent project's (prompt redraw_v3, the frames from column 4 on held out, QA rule flat)") in text
    assert "held out, never sent: frame_04_02, frame_04_03, frame_04_04 (" in text and "prompt redraw_v3 (" in text
    assert script.plan_views(town.cfg, town.frames) == [v.as_tuple() for v in tv.plan(
        town.frames, SIZE, ["frame_04_02", "frame_04_03", "frame_04_04"]).views]
    _run(script, "--dry-run", "--prompt", "test_v1", "--held-out", HELD)
    text = capsys.readouterr().out
    # ... and with both arguments it is planned as asked, under the parent's rule unless --qa says otherwise
    assert "QA rule flat" in text and "no training-set profile" not in text


# --- the dry run ------------------------------------------------------------

def test_a_dry_run_prints_every_view_it_would_send_and_makes_nothing(tmp_path, monkeypatch, capsys):
    script = _script()
    town = _town(tmp_path, monkeypatch, script)
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))

    def no_client():
        raise AssertionError("a dry run made the client")

    monkeypatch.setattr(gemini, "make_client", no_client)
    _run(script, "--dry-run")
    text = capsys.readouterr().out
    lines = [x for x in text.splitlines() if x.startswith("call ")]
    assert len(lines) == 43 and [x.split()[2] for x in lines] == [v.id for v in town.plan.views]
    assert text.startswith("DRY RUN: nothing is sent") and text.rstrip().endswith("Nothing was sent.")
    assert f"43 calls would be made: about ${43 * PRICE:.2f} at ${PRICE:.3f} an image" in text
    assert f"at worst 86 calls, ${86 * PRICE:.2f}, under --max-calls 160" in text
    held = {v.id for v in town.plan.held_out}
    assert len(held) == 9 and not [x for x in lines if x.split()[2] in held]
    assert ("lattice_frame_02_02  lattice  box (256, 256, 128, 128) mosaic px, 1x  water 0.000 %  $0.134  "
            + NONE) in text
    # the pond: a tenth of its frame, two fifths of its quarter, and a part of each shifted view over it
    assert ("call 5: lattice_frame_03_03  lattice  box (384, 384, 128, 128) mosaic px, 1x  water 9.766 %  $0.134  "
            "WATER IN THIS VIEW: about 10% of the image is water: a pond, a pool or a stream.") in text
    assert ("zoom_frame_03_03_q11  zoom  box (448, 448, 64, 64) mosaic px, 2x  water 39.062 %  $0.134  "
            "WATER IN THIS VIEW: about 39% of the image is water") in text
    assert ("shift_00416_00352  shift  box (416, 352, 128, 128) mosaic px, 1x  water 6.348 %  $0.134  "
            "WATER IN THIS VIEW: about 6% of the image is water") in text
    assert "zoom_frame_03_03_q00  zoom  box (384, 384, 64, 64) mosaic px, 2x  water 0.000 %  $0.134  " + NONE in text
    # nothing was made: no renderer, no folder, no file, no line in the run log
    assert town.views.entered == 0 and town.views.asked == []
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before
    # --max-calls cuts the list and the total
    _run(script, "--dry-run", "--max-calls", "5")
    text = capsys.readouterr().out
    assert len([x for x in text.splitlines() if x.startswith("call ")]) == 5
    assert "stopping at --max-calls 5: 38 more views would not be sent (lattice_frame_04_03 first)" in text
    assert f"5 calls would be made: about ${5 * PRICE:.2f}" in text and "at worst 5 calls" in text


def test_a_view_that_is_mostly_water_is_left_out_and_a_frame_is_not(tmp_path, monkeypatch, capsys):
    """The parent's rule, kept: shifted and 2x views over MAX_WATER (85 %) are
    not sent, a lattice frame is whatever its share. Shown with the limit
    brought down to 5 %, where the town's pond decides."""
    script = _script()
    assert script.MAX_WATER == 0.85
    town = _town(tmp_path, monkeypatch, script)
    monkeypatch.setattr(script, "MAX_WATER", 0.05)
    _run(script, "--dry-run")
    text = capsys.readouterr().out
    calls = [x.split()[2] for x in text.splitlines() if x.startswith("call ")]
    assert "lattice_frame_03_03" in calls, "the pond's frame (9.8 % water) stays"
    assert "zoom_frame_03_03_q11" not in calls and "shift_00416_00352" not in calls  # 39 % and 6.3 %
    assert "shift_00352_00352" in calls  # 4.1 %
    assert ("41 pairs planned: lattice 7, shift 7, zoom 27; 9 views held out with 1 frames; 2 left out as more "
            "than 5% water") in text


def test_a_dry_run_needs_no_key_and_opens_no_key_file(tmp_path, monkeypatch, capsys):
    script = _script()
    town = _town(tmp_path, monkeypatch, script)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=stand-in-0123456789-not-a-real-key\n")
    opened = []
    real_open = io.open

    def watching_open(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", watching_open)
    monkeypatch.setattr("builtins.open", watching_open)
    monkeypatch.setattr(gemini, "make_client", lambda: (_ for _ in ()).throw(AssertionError("client made")))
    _run(script, "--dry-run", "--prompts")
    text = capsys.readouterr().out
    assert "43 calls would be made" in text and opened and not [p for p in opened if p.endswith(".env")]
    assert "stand-in-0123456789" not in text


def test_the_prompt_a_dry_run_prints_is_the_prompt_a_paid_run_sends(tmp_path, monkeypatch, capsys):
    script = _script()
    town = _town(tmp_path, monkeypatch, script)
    only = ["lattice_frame_03_03", "shift_00416_00352", "zoom_frame_03_03_q11", "zoom_frame_02_02_q00"]
    _run(script, "--dry-run", "--prompts", "--only", *only)
    import re
    printed = re.findall(r"\n<<<\n(.*?)\n>>>\n", capsys.readouterr().out, flags=re.S)
    assert len(printed) == 4 and len(set(printed)) == 4  # about 10 %, about 6 %, about 39 %, none
    assert all(p.count("WATER IN THIS VIEW:") == 1 and "{" not in p for p in printed)
    _run(script, "--only", *only, "--workers", "1", "--run-log", str(town.run_log))
    assert [r["contents"][1] for r in town.teacher.requests] == printed
    for req in town.teacher.requests:  # the request is the picture, the prompt and the settings, and nothing else
        assert sorted(req) == ["config", "contents", "model"] and len(req["contents"]) == 2
        words = json.dumps([req["model"], req["contents"][1], req["config"].model_dump(exclude_none=True)])
        for secret in ("frame_", "shift_", "zoom_", "lattice", str(tmp_path), ".png"):
            assert secret not in words, secret


# --- a run under a stand-in teacher -----------------------------------------

def test_a_run_builds_the_pairs_and_sends_no_held_out_view(tmp_path, monkeypatch, capsys):
    script = _script()
    town = _town(tmp_path, monkeypatch, script)
    _run(script)
    views = town.plan.views
    assert len(town.teacher.requests) == 43
    # what was sent is each view's control picture, byte for byte, and no picture of a held-out view
    controls = {v.id: (town.out / "control" / f"{v.id}.png").read_bytes() for v in views}
    assert sorted(town.teacher.pictures()) == sorted(controls.values())
    for v in views:
        expected = (Image.open(town.renders / f"{v.id.removeprefix('lattice_')}.png") if v.kind == "lattice"
                    else _control_of(town, v))
        assert np.array_equal(np.asarray(Image.open(town.out / "control" / f"{v.id}.png").convert("RGB")),
                              np.asarray(expected.convert("RGB"))), v.id
    held_pictures = {_png(_control_of(town, v)) for v in town.plan.held_out}
    held_pictures |= {(town.renders / f"{HELD}.png").read_bytes()}
    assert not held_pictures & set(town.teacher.pictures())
    # the renderer was asked for the shifted and the 2x views of the set and for nothing else
    assert town.views.entered == 1
    assert sorted(town.views.asked) == sorted((v.gx, v.gy, v.span, "color") for v in views if v.kind != "lattice")
    # the pairs, the manifest, the plan, the sheets
    rows = _rows(town)
    assert [r["status"] for r in rows] == ["ok"] * 43 and {r["id"] for r in rows} == set(controls)
    for r in rows:
        v = next(v for v in views if v.id == r["id"])
        assert r["mosaic_xywh"] == [v.gx, v.gy, v.span, v.span] and r["zoom"] == SIZE / v.span
        assert (r["prompt_version"], r["target_source"], r["qa_rule"]) == ("test_v1", gemini.MODEL, "copy")
        assert r["registration_shift"] == [0, 0] and r["copied_share"] <= 0.2 and r["attempt"] == 1
        assert r["water_source"] == "bodies" and r["water_sentence"].startswith("WATER IN THIS VIEW:")
        assert r["origin"] == f"output/t/trainset/raw/{r['id']}_try1.png" and isinstance(r["flags"], list)
        # the town does not repaint: the target is the teacher's picture as it came
        assert ((town.out / "target" / f"{r['id']}.png").read_bytes()
                == (town.out / "raw" / f"{r['id']}_try1.png").read_bytes())
    assert next(r for r in rows if r["id"] == "zoom_frame_03_03_q11")["water_share"] == 0.39062
    plan = json.loads((town.out / "plan.json").read_text())
    assert plan["held_out_frames"] == [HELD] and len(plan["held_out_views"]) == 9 and len(plan["views"]) == 43
    assert plan["pairs_planned"] == {"lattice": 7, "shift": 8, "zoom": 28, "total": 43}
    assert sorted(p.name for p in (town.out / "sheets").iterdir()) == [f"sheet_{i:02d}.jpg" for i in range(8)]
    assert list((town.out / "rejected").iterdir()) == []
    # the run's line: the calls made and the dollars by the script's figure
    (line,) = [json.loads(x) for x in town.run_log.read_text().splitlines()]
    assert (line["calls"], line["images"], line["estimated_cost_usd"]) == (43, 43, round(43 * PRICE, 2))
    assert line["run"] == "13_build_trainset t test_v1" and line["model"] == gemini.MODEL and line["stopped"] is None
    assert line["pairs_ok_total"] == 43 and line["out"] == "output/t/trainset" and line["price_per_image_usd"] == PRICE
    text = capsys.readouterr().out
    assert (f"43 Gemini calls this run, 43 images (~${43 * PRICE:.2f}); 43 pairs ok in total; 0 rejected tries; "
            "0 errors") in text
    # a rerun skips what is done: no call, no render, no new line in the run log
    _run(script)
    assert len(town.teacher.requests) == 43 and town.views.entered == 1 and len(_rows(town)) == 43
    assert len(town.run_log.read_text().splitlines()) == 1
    assert "0 Gemini calls this run" in capsys.readouterr().out


def test_a_frame_drawn_before_is_taken_from_disk_and_judged(tmp_path, monkeypatch, capsys):
    script = _script()
    town = _town(tmp_path, monkeypatch, script)
    drawn = tmp_path / "output" / "t" / "redraws" / "test_v1"
    drawn.mkdir(parents=True)
    good, copy, unread = "frame_02_02", "frame_03_02", "frame_04_02"
    _redraw(Image.open(town.renders / f"{good}.png")).save(drawn / f"{good}.png")
    Image.open(town.renders / f"{copy}.png").save(drawn / f"{copy}.png")  # the render itself: no redraw
    (drawn / f"{unread}.png").write_bytes(b"not a picture")
    before = {p.name: p.read_bytes() for p in drawn.iterdir()}
    _run(script, "--dry-run", "--kinds", "lattice")
    text = capsys.readouterr().out
    assert f"lattice_{good}: on disk (output/t/redraws/test_v1/{good}.png): no call" in text
    assert "7 pairs planned" not in text and "0 done, 3 on disk; ~4 new Gemini calls" in text
    # --max-calls 0: no key, no client, no call; the pictures on disk are taken up and judged all the same
    monkeypatch.setattr(gemini, "make_client", lambda: (_ for _ in ()).throw(AssertionError("client made")))
    _run(script, "--kinds", "lattice", "--max-calls", "0")
    rows = {r["id"]: r for r in _rows(town)}
    assert set(rows) == {f"lattice_{n}" for n in (good, copy, unread)}
    ok = rows[f"lattice_{good}"]
    assert ok["status"] == "ok" and ok["on_disk"] and ok["origin"] == f"output/t/redraws/test_v1/{good}.png"
    assert (town.out / "target" / f"lattice_{good}.png").read_bytes() == before[f"{good}.png"]
    assert rows[f"lattice_{copy}"]["status"] == "rejected" and "copied 1.0 > 0.2" in rows[f"lattice_{copy}"]["reason"]
    assert rows[f"lattice_{unread}"]["status"] == "rejected" and "cannot be read" in rows[f"lattice_{unread}"]["reason"]
    assert (town.out / "rejected" / f"lattice_{copy}_try1.png").read_bytes() == before[f"{copy}.png"]
    assert not (town.out / "target" / f"lattice_{copy}.png").exists() and not town.run_log.exists()
    assert {p.name: p.read_bytes() for p in drawn.iterdir()} == before, "the frames' own folder is only read"
    # the paid run then sends the two rejected frames once more (their second try) and the four without a picture
    monkeypatch.setattr(gemini, "make_client", lambda: town.teacher)
    _run(script, "--kinds", "lattice", "--workers", "1")
    assert len(town.teacher.requests) == 6
    rows = _rows(town)
    again = [r for r in rows if r["id"] == f"lattice_{copy}"]
    assert [(r["status"], r["attempt"]) for r in again] == [("rejected", 1), ("ok", 2)]
    assert sum(r["status"] == "ok" for r in rows) == 7
    # the picture from disk that the eye throws out is not taken from disk a second time, in this run or a later one
    _run(script, "--redo", f"lattice_{good}", "--reason", "a field lost", "--max-calls", "0")
    assert len(town.teacher.requests) == 6 and _rows(town)[-1]["status"] == "set_aside"
    _run(script, "--kinds", "lattice", "--workers", "1")
    assert len(town.teacher.requests) == 7
    last = _rows(town)[-1]
    assert (last["id"], last["status"], last.get("on_disk")) == (f"lattice_{good}", "ok", None)
    assert {q.name: q.read_bytes() for q in drawn.iterdir()} == before


def test_what_the_copy_rule_and_the_parents_rule_make_of_a_target(tmp_path):
    render = _ground().crop((256, 256, 384, 384))
    redraw = _redraw(render)
    ok = tv.judge(render, redraw, tv.QA_COPY)
    assert ok["ok"] and ok["reason"] is None and ok["registration_shift"] == [0, 0] and ok["copied_share"] == 0.0
    # the render handed back: a copy. The parent's rule passes it when the picture is flat enough already,
    # which is why a town of flat renders has the copy rule
    copy = tv.judge(render, render.copy(), tv.QA_COPY)
    assert not copy["ok"] and copy["copied_share"] == 1.0 and copy["reason"] == "copied 1.0 > 0.2"
    flat_render = _redraw(render)
    grain = np.random.default_rng(1).integers(-2, 3, (SIZE, SIZE, 1))
    grainy = Image.fromarray(np.clip(np.asarray(flat_render).astype(int) + grain, 0, 255).astype(np.uint8))
    assert tv.judge(grainy, grainy.copy(), tv.QA_FLAT)["ok"], "the parent's rule takes a copy of a flat render"
    assert not tv.judge(grainy, grainy.copy(), tv.QA_COPY)["ok"]
    # a picture that sits beside its render fails either rule
    moved = Image.fromarray(np.roll(np.asarray(redraw), (0, 9), axis=(0, 1)))
    for rule in (tv.QA_COPY, tv.QA_FLAT):
        v = tv.judge(render, moved, rule)
        assert not v["ok"] and v["registration_shift"] == [-9, 0] and v["reason"] == "shift (-9, 0)"
    near = Image.fromarray(np.roll(np.asarray(redraw), (2, -2), axis=(0, 1)))
    assert tv.judge(render, near, tv.QA_COPY)["ok"] and tv.MAX_SHIFT == 2
    # an answer that came at another size, a picture of another size, a file that is no picture
    resized = tv.judge(render, redraw, tv.QA_COPY, returned=[64, 64])
    assert not resized["ok"] and resized["reason"] == "the answer came at 64 x 64 px, not 128 x 128"
    assert tv.judge(render, redraw, tv.QA_FLAT, returned=[64, 64])["ok"], "the parent took a resized answer"
    assert tv.judge(render, redraw.resize((64, 64)), tv.QA_COPY)["reason"] == "is 64 x 64 px, not 128 x 128"
    bad = tmp_path / "bad.png"
    bad.write_bytes(_png(redraw)[:200])
    picture, why = tv.open_picture(bad)
    assert picture is None and why.startswith("cannot be read (")
    assert tv.judge(render, picture, tv.QA_COPY, why) == {"ok": False, "reason": why, "registration_shift": None,
                                                           "flat_share": None}
    assert tv.open_picture(tmp_path / "none.png")[0] is None
    # the parent's rule, as its script wrote it: shift within 2 px and a flat share of at least 0.30
    for target in (redraw, render, grainy, moved):
        v = tv.judge(render, target, tv.QA_FLAT)
        shift = tv.qa.registration_shift(render, target)
        flat = round(tv.qa.flat_share(np.asarray(target)), 3)
        assert v["ok"] == (max(abs(s) for s in shift) <= 2 and flat >= 0.30) and v["flat_share"] == flat
    assert (tv.MAX_COPIED, tv.MIN_FLAT) == (0.20, 0.30)
    with pytest.raises(ValueError):
        tv.judge(render, redraw, "eye")


def test_a_failing_target_is_redrawn_once_and_then_rejected(tmp_path, monkeypatch, capsys):
    script = _script()
    copies = Teacher(lambda n, picture: picture)  # a teacher that hands every render back
    town = _town(tmp_path, monkeypatch, script, copies)
    only = ["shift_00288_00288", "zoom_frame_02_02_q00", "lattice_frame_02_02"]
    _run(script, "--only", *only, "--workers", "1", "--stop-after-rejects", "0")
    assert len(copies.requests) == 6
    rows = _rows(town)
    assert [(r["id"], r["status"], r["attempt"]) for r in rows] == [
        (vid, "rejected", n) for vid in ("lattice_frame_02_02", "shift_00288_00288", "zoom_frame_02_02_q00")
        for n in (1, 2)]
    assert {r["reason"] for r in rows} == {"copied 1.0 > 0.2"}
    assert sorted(p.name for p in (town.out / "rejected").iterdir()) == sorted(
        f"{v}_try{n}.png" for v in only for n in (1, 2))
    assert list((town.out / "target").iterdir()) == [] and list((town.out / "sheets").glob("*")) == []
    (line,) = [json.loads(x) for x in town.run_log.read_text().splitlines()]
    assert (line["calls"], line["images"], line["pairs_ok_total"]) == (6, 6, 0)
    # two rejections end a view: the same command sends nothing more
    _run(script, "--only", *only, "--stop-after-rejects", "0")
    assert len(copies.requests) == 6
    # a second try that passes makes the pair
    second = Teacher(lambda n, picture: picture if n % 2 else _redraw(picture))
    monkeypatch.setattr(gemini, "make_client", lambda: second)
    _run(script, "--only", "zoom_frame_02_02_q10", "zoom_frame_02_02_q01", "--workers", "1")
    assert len(second.requests) == 4
    assert [(r["status"], r["attempt"]) for r in _rows(town)[6:]] == [("rejected", 1), ("ok", 2)] * 2
    assert (town.out / "target" / "zoom_frame_02_02_q10.png").exists()
    # an answer that comes at another size than the frame's fails under the copy rule, though it was a redraw
    small = Teacher(lambda n, picture: _redraw(picture).resize((64, 64)))
    monkeypatch.setattr(gemini, "make_client", lambda: small)
    _run(script, "--only", "zoom_frame_03_02_q00", "--workers", "1")
    last = _rows(town)[-2:]
    assert [(r["status"], r["returned_size"], r["reason"]) for r in last] == [
        ("rejected", [64, 64], "the answer came at 64 x 64 px, not 128 x 128")] * 2


def test_rejections_in_a_row_stop_the_run(tmp_path, monkeypatch, capsys):
    script = _script()
    copies = Teacher(lambda n, picture: picture)
    town = _town(tmp_path, monkeypatch, script, copies)
    with pytest.raises(SystemExit) as stop:
        _run(script, "--workers", "1")
    line = _one_plain_line(stop)
    assert line.startswith("Stopped: 6 tries in a row were rejected by QA (--stop-after-rejects 6)")
    assert len(copies.requests) == 6, "three views, twice each, and not the other forty"
    (logged,) = [json.loads(x) for x in town.run_log.read_text().splitlines()]
    assert (logged["calls"], logged["stopped"]) == (6, "rejects")
    # a pair made in between starts the count again: seven views, each rejected once and then made, do not stop a run
    copies.answer = lambda n, picture: picture if n % 2 else _redraw(picture)
    seven = [f"zoom_frame_0{c}_02_q{q}" for c in (2, 3) for q in ("00", "10", "01", "11")][:7]
    _run(script, "--only", *seven, "--workers", "1")
    assert len(copies.requests) == 6 + 14 and sum(r["status"] == "ok" for r in _rows(town)) == 7


@pytest.mark.parametrize("cap, sent", [(0, 0), (1, 1), (3, 3), (5, 5), (8, 8), (9, 8)])
def test_max_calls_is_counted_before_each_call_second_tries_included(tmp_path, monkeypatch, capsys, cap, sent):
    script = _script()
    # every first answer is a copy, every second a redraw: four views take eight calls
    teacher = Teacher(lambda n, picture: picture if n % 2 else _redraw(picture))
    town = _town(tmp_path, monkeypatch, script, teacher)
    if cap == 0:
        monkeypatch.setattr(gemini, "make_client", lambda: (_ for _ in ()).throw(AssertionError("client made")))
    only = ["lattice_frame_02_02", "lattice_frame_03_02", "shift_00288_00288", "zoom_frame_02_02_q00"]
    _run(script, "--only", *only, "--workers", "1", "--max-calls", str(cap))
    assert len(teacher.requests) == sent
    rows = _rows(town)
    assert len(rows) == sent and sum(r["status"] == "ok" for r in rows) == sent // 2
    text = capsys.readouterr().out
    assert f"{sent} Gemini calls this run, {sent} images (~${sent * PRICE:.2f})" in text
    assert (f"stopped at --max-calls {cap}" in text) == (cap < 8)
    if sent:
        (line,) = [json.loads(x) for x in town.run_log.read_text().splitlines()]
        assert (line["calls"], line["estimated_cost_usd"], line["max_calls"]) == (sent, round(sent * PRICE, 2), cap)
        assert line["stopped_at_max_calls"] == (cap < 8)
    else:
        assert not town.run_log.exists() and "no call, so no line in the run log" in text
    # failed calls count as well, and with several workers the cap holds
    monkeypatch.setattr(gemini, "make_client", lambda: teacher)
    teacher.answer = lambda n, picture: RuntimeError("no image in response: None")
    before = len(teacher.requests)
    _run(script, "--kinds", "zoom", "--workers", "4", "--max-calls", "7")
    assert len(teacher.requests) - before == 7
    last = json.loads(town.run_log.read_text().splitlines()[-1])
    assert (last["calls"], last["images"], last["estimated_cost_usd"]) == (7, 0, 0.0) and last["stopped_at_max_calls"]


def _quota():
    from google.genai import errors

    return errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                              "message": "You exceeded your current quota."}})


def test_a_quota_stop_in_the_middle_ends_the_run_with_one_line_and_the_rerun_goes_on(tmp_path, monkeypatch, capsys):
    script = _script()
    teacher = Teacher(lambda n, picture: _quota() if n == 4 else _redraw(picture))
    town = _town(tmp_path, monkeypatch, script, teacher)
    with pytest.raises(SystemExit) as stop:
        _run(script, "--kinds", "lattice", "shift", "--workers", "1")
    assert _one_plain_line(stop) == gemini.what_to_do("quota")
    assert len(teacher.requests) == 4, "the run stopped at the call that failed"
    rows = _rows(town)
    assert [r["status"] for r in rows] == ["ok", "ok", "ok", "error"] and "429" in rows[3]["error"]
    text = capsys.readouterr().out
    assert "4 Gemini calls this run, 3 images" in text and "STOPPED on quota error" in text
    (line,) = [json.loads(x) for x in town.run_log.read_text().splitlines()]
    assert (line["calls"], line["images"], line["estimated_cost_usd"]) == (4, 3, round(3 * PRICE, 2))
    assert line["stopped"] == "quota"
    assert len(list((town.out / "sheets").glob("sheet_*.jpg"))) == 1, "the pairs made so far are on a sheet"
    # the same command again: the three pairs are skipped, the view that failed is sent again, then the rest
    teacher.answer = lambda n, picture: _redraw(picture)
    _run(script, "--kinds", "lattice", "shift", "--workers", "1")
    assert len(teacher.requests) == 4 + 12
    rows = _rows(town)
    assert [r["id"] for r in rows[3:5]] == [rows[3]["id"]] * 2 and rows[4]["status"] == "ok"
    assert sum(r["status"] == "ok" for r in rows) == 15
    assert len(town.run_log.read_text().splitlines()) == 2


def test_an_error_of_one_view_does_not_end_the_run_and_the_manifest_holds_no_key(tmp_path, monkeypatch, capsys):
    script = _script()
    key = "stand-in-0123456789-not-a-real-key-ABCDEFG"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    teacher = Teacher(lambda n, picture: RuntimeError(f"503 UNAVAILABLE: https://host/v1?key={key} failed")
                      if n == 2 else _redraw(picture))
    town = _town(tmp_path, monkeypatch, script, teacher)
    _run(script, "--kinds", "lattice", "--workers", "1")
    assert len(teacher.requests) == 7
    rows = _rows(town)
    assert [r["status"] for r in rows].count("error") == 1 and sum(r["status"] == "ok" for r in rows) == 6
    everything = (town.out / "manifest.jsonl").read_text() + capsys.readouterr().out + town.run_log.read_text()
    assert key not in everything and gemini.KEY_REMOVED in everything and "503 UNAVAILABLE" in everything


def test_a_run_without_a_key_stops_before_anything_is_made(tmp_path, monkeypatch, capsys):
    script = _script()
    town = _town(tmp_path, monkeypatch, script)
    monkeypatch.setattr(gemini, "make_client", REAL_MAKE_CLIENT)  # the module's own; the fixture left it no key
    with pytest.raises(SystemExit) as stop:
        _run(script)
    assert _one_plain_line(stop) == gemini.NO_KEY
    assert not town.out.exists() and town.views.entered == 0 and not town.run_log.exists()


# --- an area that repaints its river ----------------------------------------

def test_an_area_that_repaints_its_river_gets_the_parents_targets(tmp_path, monkeypatch, capsys):
    """The parent's behaviour, on a made-up town with a river: lattice
    targets are the repainted frames of scripts/10 taken as they are, a new
    target has its river repainted, and QA is the flat rule."""
    script = _script()
    town = _town(tmp_path, monkeypatch, script, water_paint=None, repaint_river=None)
    monkeypatch.setitem(script.PROFILES, "t", {"prompt": "test_v1", "held_out_from_col": 4, "qa": tv.QA_FLAT})
    assert script.repaints_water(town.cfg) and not script.repaints_water({"repaint_river": False})
    f22 = town.by_name["frame_02_02"]
    river = box(f22.x0, f22.y0, f22.x0 + SIZE, f22.y0 + 48)  # the upper strip of frame_02_02
    raw = tmp_path / "data" / "raw"
    for suffix in ("water", "water_nhd"):
        (raw / f"t_{suffix}.geojson").write_text(_collection(town.frame, town.cam, [river]))
    # the river in the renders: one flat colour, as a colour model needs it
    blue = (70, 100, 150)
    ground = town.ground
    ground.paste(blue, (2 * SIZE, 2 * SIZE, 3 * SIZE, 2 * SIZE + 48))
    for f in town.frames:
        _cell(ground, f).save(town.renders / f"{f.name}.png")
    post = tmp_path / "output" / "t" / "postprocessed" / "test_v1" / "water"
    masks = tmp_path / "output" / "t" / "masks"
    post.mkdir(parents=True)
    masks.mkdir(parents=True)
    (post / "report.json").write_text(json.dumps({"render_water_median_rgb": list(blue), "color_threshold": 30.0}))
    lattice = [f for f in town.frames if f.col < 4]
    for f in lattice:
        _redraw(Image.open(town.renders / f"{f.name}.png")).save(post / f"{f.name}.png")
        Image.new("L", (SIZE, SIZE)).save(masks / f"{f.name}.png")
    only = ["zoom_frame_02_02_q00", "zoom_frame_02_02_q11", "shift_00288_00288", "lattice_frame_02_02"]
    _run(script, "--only", *only, "--workers", "1")
    assert len(town.teacher.requests) == 3, "the lattice frame is taken from the repaint's folder: no call"
    rows = {r["id"]: r for r in _rows(town)}
    assert {r["status"] for r in rows.values()} == {"ok"} and {r["qa_rule"] for r in rows.values()} == {"flat"}
    assert (town.out / "target" / "lattice_frame_02_02.png").exists()
    assert rows["lattice_frame_02_02"]["origin"] == "output/t/redraws/test_v1/frame_02_02.png"
    wet = rows["zoom_frame_02_02_q00"]
    assert wet["water_px_repainted"] > 0.5 * SIZE * 96 and wet["water_share_pwd"] == 0.75
    assert wet["water_source"] == "river"
    assert "about 75% of the image is river" in wet["water_sentence"] and "copied_share" not in wet
    assert rows["zoom_frame_02_02_q11"]["water_px_repainted"] == 0
    target = np.asarray(Image.open(town.out / "target" / "zoom_frame_02_02_q00.png").convert("RGB"))
    style = {tuple(waterpaint.WATER_STYLE[k]) for k in ("base", "ripple", "shore")}
    assert {tuple(int(c) for c in px) for px in target[:80].reshape(-1, 3)} <= style, "the river is the repaint's water"
    raw_picture = np.asarray(Image.open(town.out / "raw" / "zoom_frame_02_02_q00_try1.png").convert("RGB"))
    assert np.array_equal(target[110:], raw_picture[110:]), "and the land is the teacher's"
    # the renderer was asked for each view's building mask as well, as the repaint needs it
    assert sorted(m for *_, m in town.views.asked) == ["color"] * 3 + ["mask"] * 3
    # a repaint without a colour model for the river stops the run with a line, before a folder is made
    (post / "report.json").write_text(json.dumps({"render_water_median_rgb": None, "color_threshold": 30.0}))
    with pytest.raises(SystemExit) as stop:
        _run(script, "--kinds", "shift", "--out", str(tmp_path / "elsewhere"))
    assert "has no river colour model" in _one_plain_line(stop) and not (tmp_path / "elsewhere").exists()
    (post / "report.json").write_text(json.dumps({"render_water_median_rgb": list(blue), "color_threshold": 30.0}))
    # a frame without a repainted redraw stops the run before anything is sent; a dry run says so and goes on,
    # and never lists a lattice frame as a call
    (post / "frame_03_02.png").unlink()
    with pytest.raises(SystemExit) as stop:
        _run(script, "--kinds", "lattice")
    assert "have no repainted redraw" in _one_plain_line(stop) and len(town.teacher.requests) == 3
    capsys.readouterr()
    _run(script, "--dry-run")
    text = capsys.readouterr().out
    assert ("1 lattice frames of t have no repainted redraw in output/t/postprocessed/test_v1/water (first: "
            "lattice_frame_03_02)") in text
    calls = [x.split()[2] for x in text.splitlines() if x.startswith("call ")]
    assert len(calls) == 21 and not [c for c in calls if c.startswith("lattice")]  # 4 shifted + 20 quarters - 3 done


# --- flags for the eye ------------------------------------------------------

def _scene(size=256):
    """A render of a street (neutral gray), a lawn, a pale roof, a dirt
    infield and a pond, each a rectangle, with grain; and its clean redraw."""
    rng = np.random.default_rng(3)
    a = np.zeros((size, size, 3), np.float32)
    a[:] = (110, 135, 95)  # lawn
    parts = {"street": ((0, 0, 256, 64), (128, 128, 128)), "roof": ((16, 96, 112, 160), (215, 212, 205)),
             "infield": ((144, 96, 240, 160), (165, 140, 110)), "pond": ((32, 192, 96, 240), (88, 124, 140))}
    for (x0, y0, x1, y1), colour in parts.values():
        a[y0:y1, x0:x1] = colour
    a += rng.normal(0, 3, a.shape[:2])[..., None]
    render = np.clip(a, 0, 255).astype(np.uint8)
    redraw = np.zeros_like(render)
    redraw[:] = (108, 145, 88)
    drawn = {"street": (150, 150, 150), "roof": (230, 228, 220), "infield": (190, 160, 120), "pond": (90, 150, 190)}
    for name, ((x0, y0, x1, y1), _) in parts.items():
        redraw[y0:y1, x0:x1] = drawn[name]
    told = np.zeros((size, size), bool)
    told[192:240, 32:96] = True
    return render, redraw, told, {k: v[0] for k, v in parts.items()}


def test_the_flags_point_at_what_the_rules_cannot_see():
    render, redraw, told, at = _scene()
    share = float(told.mean())
    clean = tv.pair_flags(render, redraw, share, told)
    assert clean["flags"] == [] and clean["measures"]["water_drawn_in_told"] == 1.0
    assert clean["measures"]["pavement_drawn_green"] == 0.0 and clean["measures"]["pale_drawn_dark"] == 0.0

    def flags(change, **kw):
        t = redraw.copy()
        change(t)
        return tv.pair_flags(render, t, kw.get("share", share), kw.get("told", told))["flags"]

    lawn = (108, 145, 88)
    x0, y0, x1, y1 = at["infield"]
    (flag,) = flags(lambda t: t.__setitem__((slice(y0, y1), slice(x0, x1)), lawn))  # the infield drawn as lawn
    assert flag == ("earth or red ground drawn green (a dirt infield, a clay court, a path): "
                    f"6,144 px at ({x0}, {y0}, {x1}, {y1})")
    x0, y0, x1, y1 = at["street"]
    (flag,) = flags(lambda t: t.__setitem__((slice(y0, y1), slice(x0, x1)), lawn))  # the street drawn as lawn
    assert flag == "pavement drawn green: 100.0 % of the render's neutral gray, largest patch at (0, 0, 256, 64)"
    x0, y0, x1, y1 = at["roof"]
    (flag,) = flags(lambda t: t.__setitem__((slice(y0, y1), slice(x0, x1)), (60, 60, 66)))  # the pale roof dark
    assert flag == ("pale drawn dark: 100.0 % of the render's pale roofs and concrete, largest patch at "
                    "(16, 96, 112, 160)")
    x0, y0, x1, y1 = at["pond"]
    (flag,) = flags(lambda t: t.__setitem__((slice(y0, y1), slice(x0, x1)), lawn))  # the pond drawn as lawn
    assert flag.startswith("told water not drawn as water: 4.69 % of the view is told as water, and 0 % of that place")
    # a pool painted on the infield
    (flag,) = flags(lambda t: t.__setitem__((slice(100, 150), slice(170, 220)), (90, 150, 190)))
    assert flag == "water colour drawn where no water is told or shown: 2,304 px at (176, 96, 224, 144)"
    # water the render shows is no invented water, told or not
    assert flags(lambda t: None, share=0.0, told=np.zeros_like(told)) == []
    # a thing or two under the limits is no flag: one block of lawn on the street
    assert flags(lambda t: t.__setitem__((slice(16, 32), slice(16, 32)), lawn)) == []
    assert tv.patches(np.zeros((64, 64), bool)) == []
    m = np.zeros((64, 64), bool)
    m[0:16, 0:16] = m[16:32, 16:32] = m[48:64, 0:16] = True
    assert tv.patches(m) == [(2, [0, 0, 32, 32]), (1, [0, 48, 16, 64])]
    with pytest.raises(ValueError):
        tv.pair_flags(render, redraw[:128], share, told)


def test_flags_fail_nothing_and_stand_under_each_pair_on_the_sheets(tmp_path, monkeypatch, capsys):
    script = _script()
    lawn = (108, 145, 88)

    def paints_a_lot_green(n, picture):
        back = _redraw(picture)
        if n == 2:  # the second view: the teacher turns every gray street into lawn
            a, r = np.asarray(back).copy(), np.asarray(picture).astype(int)
            a[(np.abs(r - np.array(STREET)).max(2) < 25)] = lawn
            back = Image.fromarray(a)
        return back

    town = _town(tmp_path, monkeypatch, script, Teacher(paints_a_lot_green))
    only = ["lattice_frame_02_02", "lattice_frame_03_02", "lattice_frame_04_02"]
    _run(script, "--only", *only, "--workers", "1")
    rows = {r["id"]: r for r in _rows(town)}
    assert {r["status"] for r in rows.values()} == {"ok"}, "a flag fails nothing"
    flagged = rows["lattice_frame_03_02"]
    assert any(f.startswith("pavement drawn green:") for f in flagged["flags"])
    assert rows["lattice_frame_02_02"]["flags"] == [] and flagged["measures"]["pavement_drawn_green"] > 0.5
    # the sheet: two pairs a row, render beside target, the most-flagged pair first
    (sheet,) = sorted((town.out / "sheets").iterdir())
    picture = Image.open(sheet).convert("RGB")
    tile, gap, head = tv.SHEET_TILE_PX, 16, 26
    assert picture.size == (gap + 2 * (2 * tile + gap), gap + 2 * (head + tile + tv.SHEET_LINES * 19 + gap))

    def cell(i, k):  # the k-th picture (0 render, 1 target) of the i-th pair on the sheet
        x = gap + (i % 2) * (2 * tile + gap) + k * tile
        y = gap + (i // 2) * (head + tile + tv.SHEET_LINES * 19 + gap) + head
        return np.asarray(picture.crop((x, y, x + tile, y + tile))).astype(int)

    def near(a, path):
        b = np.asarray(Image.open(path).convert("RGB").resize((tile, tile), Image.LANCZOS)).astype(int)
        return np.abs(a - b).mean() < 6  # the sheet is a JPEG

    order = ["lattice_frame_03_02", "lattice_frame_02_02", "lattice_frame_04_02"]
    for i, vid in enumerate(order):
        assert near(cell(i, 0), town.out / "control" / f"{vid}.png"), f"pair {i} is not {vid}'s render"
        assert near(cell(i, 1), town.out / "target" / f"{vid}.png"), f"pair {i} is not {vid}'s target"
    under = np.asarray(picture.crop((gap, gap + head + tile, gap + 2 * tile, gap + head + tile + 40))).astype(int)
    assert (np.abs(under - np.array(tv._FLAG_INK)).sum(2) < 120).sum() > 200, "the flags are printed under the pair"
    # a fault in the measuring of flags fails no pair either
    monkeypatch.setattr(tv, "pair_flags", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no measure today")))
    _run(script, "--only", "lattice_frame_02_03", "--workers", "1")
    row = _rows(town)[-1]
    assert row["status"] == "ok" and row["flags"] is None and "no measure today" in row["flags_error"]
    # --sheets builds the sheets again and sends nothing
    before = len(town.teacher.requests)
    _run(script, "--sheets")
    assert len(town.teacher.requests) == before and "nothing was sent" in capsys.readouterr().out


def test_a_pair_the_eye_throws_out_is_dropped_or_sent_again(tmp_path, monkeypatch, capsys):
    script = _script()
    town = _town(tmp_path, monkeypatch, script)
    a, b, c = "lattice_frame_02_02", "lattice_frame_03_02", "lattice_frame_04_02"
    _run(script, "--only", a, b, c, "--workers", "1")
    first = (town.out / "target" / f"{a}.png").read_bytes()
    _run(script, "--strike", a, "--reason", "an invented pond")
    assert len(town.teacher.requests) == 3, "a strike sends nothing"
    assert not (town.out / "target" / f"{a}.png").exists()
    assert (town.out / "rejected" / f"{a}_struck1.png").read_bytes() == first
    row = _rows(town)[-1]
    assert (row["id"], row["status"], row["reason"]) == (a, "struck", "an invented pond")
    assert script.is_done(script.pair_states(_rows(town))[a])
    _run(script, "--kinds", "lattice", "--only", a, b, c)
    assert len(town.teacher.requests) == 3, "a struck pair is not sent again"
    _run(script, "--redo", b, "--reason", "a field lost", "--workers", "1")
    assert len(town.teacher.requests) == 4, "--redo sends that view once more and no other"
    rows = _rows(town)
    assert [(r["id"], r["status"]) for r in rows[-2:]] == [(b, "set_aside"), (b, "ok")]
    assert (town.out / "rejected" / f"{b}_set_aside1.png").exists() and (town.out / "target" / f"{b}.png").exists()
    ok = [s for s in script.pair_states(rows).values() if s["ok"]]
    assert len(ok) == 2
    for args in (("--strike", "lattice_" + HELD), ("--redo", "lattice_frame_09_09"),
                 ("--only", "zoom_" + HELD + "_q00")):
        with pytest.raises(SystemExit) as stop:
            _run(script, *args)
        assert "Nothing was sent" in _one_plain_line(stop)
    with pytest.raises(SystemExit) as stop:
        _run(script, "--strike", "zoom_frame_02_02_q00")
    assert "has no passing target" in _one_plain_line(stop)
    assert len(town.teacher.requests) == 4
    # a view that was rejected twice: --redo gives it two more tries, --strike has nothing to strike
    copies = Teacher(lambda n, picture: picture)
    monkeypatch.setattr(gemini, "make_client", lambda: copies)
    d = "lattice_frame_02_03"
    _run(script, "--only", d, "--workers", "1")
    assert len(copies.requests) == 2 and script.is_done(script.pair_states(_rows(town))[d])
    with pytest.raises(SystemExit):
        _run(script, "--strike", d)
    copies.answer = lambda n, picture: _redraw(picture)
    _run(script, "--redo", d, "--reason", "the service was off that day", "--workers", "1")
    assert len(copies.requests) == 3 and script.pair_states(_rows(town))[d]["ok"]["attempt"] == 1


# --- the renderer's web server ---------------------------------------------

def test_the_renderers_web_server_hands_out_the_scene_and_nothing_else(tmp_path, monkeypatch):
    root = tmp_path
    for served in ("render/index.html", "render/render.js", "render/vendor/three.module.min.js",
                   "data/processed/t_scene.json", "data/processed/t_ground.jpg"):
        assert tv.web_path_served(root / served, root), served
    for kept in (".env", "config/local/x.json", "data/raw/t_water.geojson", "output/teacher_runs.jsonl",
                 "render/../.env", "data/processed/../../.env", "render", "data/processed"):
        assert not tv.web_path_served(root / kept, root), kept
    assert not tv.web_path_served(REPO_ROOT / ".env") and tv.web_path_served(REPO_ROOT / "render" / "index.html")
    # the renderer the script uses is built with the narrow handler, and the module is left as it was
    seen = []
    monkeypatch.setattr(browser_render.Renderer, "__enter__",
                        lambda self: seen.append(browser_render._QuietHandler) or self)
    real = browser_render._QuietHandler
    assert _script().make_renderer("data/processed/t_scene.json", SIZE).__enter__() is not None
    assert seen == [tv._SceneFilesOnly] and browser_render._QuietHandler is real
    assert issubclass(tv._SceneFilesOnly, real)
