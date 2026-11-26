"""The teacher's prompt (scripts/07_redraw.py, pixelmedia.teacher_prompt,
pixelmedia.gemini): what its water sentence says, what a call sends, and how
a run that cannot go on ends.

Bug (scoping of Nov. 25, 2026): the water sentence of every frame was built
from the fetched water layer. For Media that layer is the land cover's
guess and puts every frame under 1 %, so all 28 prompts would have said
"WATER IN THIS VIEW: none" while six renders show water: the teacher would
have been told that the pond is not water. An area whose build paints its
water ("water_paint") now reads the bodies the build painted, less the tree
crowns the scene draws over them; every other area reads what it always
read.

Nothing here sends anything. The service's client is a stand-in that
records what it is handed; the functions a connection would need raise, and
so does any reading of a key file outside the test's own folder.
"""

import importlib
import importlib.util
import io
import json
import os
import re
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from shapely.geometry import box

from pixelmedia import gemini, sources, water
from pixelmedia.projection import REPO_ROOT, Frame, IsoCamera, LocalFrame, area_setup, load_config

SIZE = 128
CORNER = (-3 * SIZE, -2 * SIZE)  # screen px of lattice cell (0, 0)
KEPT = [(2, 2), (3, 2), (2, 3)]  # as Media: the first kept frame is column 2, row 2
TEMPLATE = "Redraw this render.\n\n{water_sentence}\n\nOne image.\n"
NONE = "WATER IN THIS VIEW: none. Nothing in this view is water, so nothing in it uses the water colour."
STAND_IN_KEY = "stand-in-0123456789-not-a-real-key-ABCDEFG"  # made up here; no key is read anywhere in this file


def _tp():
    """pixelmedia.teacher_prompt, imported when a test asks for it: the
    module is new, and a test of the script or of gemini.py should fail for
    its own reason on a tree without it."""
    return importlib.import_module("pixelmedia.teacher_prompt")


def _script():
    spec = importlib.util.spec_from_file_location("redraw07", REPO_ROOT / "scripts" / "07_redraw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def nothing_leaves_and_no_key_is_read(tmp_path, monkeypatch):
    """Every test: a connection raises, the real client cannot be made, the
    key file is the test's own (absent unless a test writes it), a key file
    anywhere else is never opened, and the environment holds no key."""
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
    if hasattr(gemini, "env_file"):
        monkeypatch.setattr(gemini, "env_file", lambda: tmp_path / ".env")
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        # set, then taken away: so the name is put back as it was after the test, whatever a test's own
        # key file put under it in between
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    from google import genai

    def no_real_client(*args, **kwargs):
        raise AssertionError("the service's real client was made")

    monkeypatch.setattr(genai, "Client", no_real_client)


# --- a small town laid out as the scene build and the renderer leave one ----

def _lattice():
    frame = LocalFrame([-75.40, 39.91, -75.38, 39.93])
    cam = IsoCamera(54, 45, 1.0)
    frames = [Frame(col=c, row=r, x0=CORNER[0] + c * SIZE, y0=CORNER[1] + r * SIZE, size=SIZE) for c, r in KEPT]
    return frame, cam, frames


def _collection(frame, cam, shapes):
    """Screen-px polygons as a file of lon/lat polygons, like the fetched and the built ones."""
    feats = []
    for g in shapes:
        x, y = (list(v) for v in g.exterior.coords.xy)
        e, n = cam.screen_to_ground(x, y, 0.0)
        lon, lat = frame.to_wgs84(e, n)
        feats.append({"type": "Feature", "properties": {}, "geometry": {
            "type": "Polygon", "coordinates": [[[float(a), float(b)] for a, b in zip(lon, lat)]]}})
    return json.dumps({"type": "FeatureCollection", "features": feats})


def _crown(cam, x, y, r):
    """A scene tree [east, north, radius] whose crown the renderer draws as a
    disc of r px round screen (x, y): the ball's middle is 1.5 + 1.1 r m up."""
    e, n = cam.screen_to_ground(x, y, 1.5 + 1.1 * r)
    return [float(e), float(n), float(r)]


def _png(color=(90, 140, 60), size=SIZE, text=None) -> bytes:
    buf = io.BytesIO()
    info = None
    if text:
        info = PngInfo()
        info.add_text("Comment", text)
    Image.new("RGB", (size, size), color).save(buf, "PNG", pnginfo=info)
    return buf.getvalue()


def _town(tmp_path, monkeypatch, script=None, trees=(), **keys):
    """A town of three 128 px frames under tmp_path. Its build painted a pond
    (40 x 40 px, 9.8 % of frame_02_02), a pool (8 x 8 px, 0.39 % of
    frame_03_02) and a sliver (1 px of frame_02_03, 0.006 % of it: under the
    floor of 0.01 %); the fetched layer
    holds one strip of 2 x 20 px in frame_02_02, the land cover's guess,
    0.24 % of the frame. With "water_paint" (the default here) the town is
    one of bodies; _town(..., water_paint=None) is a town of the fetched
    layer. Returns (cfg, frame, cam, frames, {name: screen box})."""
    cfg = {"name": "t", "label": "Test", "camera": {"frame_px": SIZE, "meters_per_pixel": 1.0}, "water_paint": True}
    cfg.update(keys)
    cfg = {k: v for k, v in cfg.items() if v is not None}
    frame, cam, frames = _lattice()
    a, b, c = frames
    shapes = {"pond": box(a.x0 + 20, a.y0 + 30, a.x0 + 60, a.y0 + 70),
              "pool": box(b.x0 + 50, b.y0 + 50, b.x0 + 58, b.y0 + 58),
              "sliver": box(c.x0, c.y0 + 10, c.x0 + 1, c.y0 + 11),
              "strip": box(a.x0 + 100, a.y0 + 100, a.x0 + 102, a.y0 + 120)}
    raw, processed = tmp_path / "data" / "raw", tmp_path / "data" / "processed"
    renders = tmp_path / "output" / "t" / "renders"
    for d in (raw, processed, renders, tmp_path / "prompts"):
        d.mkdir(parents=True)
    (raw / "t_water.geojson").write_text(_collection(frame, cam, [shapes["strip"]]))
    (processed / "t_water_bodies.geojson").write_text(
        _collection(frame, cam, [shapes["pond"], shapes["pool"], shapes["sliver"]]))
    (processed / "t_scene.json").write_text(json.dumps({"trees": [_crown(cam, *t) for t in trees]}))
    for i, f in enumerate(frames):
        (renders / f"{f.name}.png").write_bytes(_png((90 + i, 140, 60)))
    (tmp_path / "prompts" / "test_v1.txt").write_text(TEMPLATE)
    monkeypatch.setattr(sources, "RAW", raw)
    if script is not None:
        monkeypatch.setattr(script, "load_config", lambda *a: cfg)
        monkeypatch.setattr(script, "area_setup", lambda c: (frame, cam, frames))
        monkeypatch.setattr(script, "area_dir", lambda c, *parts: tmp_path.joinpath("output", c["name"], *parts))
        monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    return cfg, frame, cam, frames, shapes


def _run(script, monkeypatch, *args):
    """The script as a command line runs it."""
    monkeypatch.setattr(sys, "argv", ["07_redraw.py", "--prompt", "test_v1", *args])
    return script.main()


def _answer(size=64):
    """What the service answers with: one candidate whose content holds a picture."""
    part = SimpleNamespace(inline_data=SimpleNamespace(data=_png((200, 180, 150), size)))
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])


class StandIn:
    """The service's client, standing in: records what generate_content is
    handed and answers with a picture, or raises `fail`. It can do nothing
    else, and it is never told a key."""

    def __init__(self, fail=None):
        self.requests, self.fail = [], fail
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *args, **kwargs):
        assert not args, "the request is handed over by name"
        self.requests.append(kwargs)
        if self.fail is not None:
            raise self.fail
        return _answer()


def _service_error(code, status, message):
    """An error as the service's client raises it for an HTTP answer of `code` (made here, not received)."""
    from google.genai import errors

    return errors.ClientError(code, {"error": {"code": code, "message": message, "status": status}})


NO_QUOTA = (429, "RESOURCE_EXHAUSTED", "You exceeded your current quota. Quota exceeded for metric: "
            "generate_content_free_tier_requests, limit: 0, model: gemini-3-pro-image")
NO_MODEL = (404, "NOT_FOUND", "models/gemini-3-pro-image is not found for API version v1beta, or is not "
            "supported for generateContent.")
BAD_KEY = (400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.")


def _prompt_of(cfg, frame, cam, f, template=TEMPLATE):
    """The prompt of a frame, built from the module's own functions."""
    tp = _tp()
    shapes, kind = tp.water_shapes(cfg, frame, cam)
    return template.replace("{water_sentence}", tp.water_sentence(tp.water_share(shapes, f.x0, f.y0, SIZE), kind))


# --- which water the sentence counts ----------------------------------------

def test_a_town_that_paints_its_water_is_told_of_the_bodies_the_render_shows(tmp_path, monkeypatch):
    tp = _tp()
    cfg, frame, cam, frames, at = _town(tmp_path, monkeypatch)
    shapes, kind = tp.water_shapes(cfg, frame, cam)
    assert kind == tp.BODIES
    shares = [tp.water_share(shapes, f.x0, f.y0, SIZE) for f in frames]
    assert shares[0] == pytest.approx(1600 / SIZE ** 2, abs=2e-5)  # the pond, and not the fetched strip beside it
    assert shares[1] == pytest.approx(64 / SIZE ** 2, abs=2e-5)  # the pool
    assert shares[2] == pytest.approx(1 / SIZE ** 2, abs=2e-5)  # the sliver
    # what the fetched layer alone made of the same town: under 1 % everywhere, "none" three times
    fetched = water.water_screen_geometry(cfg, frame, cam)
    assert [water.water_sentence(water.water_share(fetched, f.x0, f.y0, SIZE)) for f in frames] == [NONE] * 3
    said = [tp.water_sentence(s, kind) for s in shares]
    assert said[0].startswith("WATER IN THIS VIEW: about 10% of the image is water: a pond, a pool or a stream.")
    assert said[1].startswith("WATER IN THIS VIEW: less than 1% of the image is water: a small pond, pool or stream.")
    assert said[2] == NONE


def test_water_under_a_crown_is_not_water_one_can_see(tmp_path, monkeypatch):
    tp = _tp()
    _, _, frames = _lattice()
    a, b = frames[0], frames[1]
    trees = [(a.x0 + 40, a.y0 + 50, 10),  # a crown in the middle of the pond
             (b.x0 + 54, b.y0 + 54, 12),  # a crown over the whole pool
             (a.x0 + 100, a.y0 + 20, 8)]  # a crown over lawn
    cfg, frame, cam, frames, at = _town(tmp_path, monkeypatch, trees=trees)
    shapes, _ = tp.water_shapes(cfg, frame, cam)
    disc = 3.14159265 * 10 ** 2
    assert tp.water_share(shapes, a.x0, a.y0, SIZE) * SIZE ** 2 == pytest.approx(1600 - disc, abs=2.0)
    assert tp.water_share(shapes, b.x0, b.y0, SIZE) == 0.0
    assert tp.water_sentence(0.0, tp.BODIES) == NONE
    # the crowns themselves, where the repaint puts them
    crowns = tp.scene_crowns(cfg, cam)
    assert crowns.shape == (3, 3)
    assert crowns[0] == pytest.approx([a.x0 + 40, a.y0 + 50, 10], abs=1e-6)


def test_a_town_of_bodies_whose_build_wrote_none_is_not_taken_for_dry(tmp_path, monkeypatch):
    tp = _tp()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch)
    (tmp_path / "data" / "processed" / "t_water_bodies.geojson").unlink()
    with pytest.raises(FileNotFoundError, match="t_water_bodies.geojson"):
        tp.water_shapes(cfg, frame, cam)
    script = _script()
    _town(tmp_path / "again", monkeypatch, script)
    (tmp_path / "again" / "data" / "processed" / "t_scene.json").unlink()
    with pytest.raises(SystemExit) as stop:
        _run(script, monkeypatch, "--dry-run")
    assert "t_scene.json" in str(stop.value) and "\n" not in str(stop.value)


def test_a_town_without_water_paint_reads_the_fetched_layer_as_before(tmp_path, monkeypatch):
    tp = _tp()
    # the bodies file and the scene are there all the same: neither is read
    cfg, frame, cam, frames, at = _town(tmp_path, monkeypatch, water_paint=None, trees=[(0, 0, 50)])
    shapes, kind = tp.water_shapes(cfg, frame, cam)
    assert kind == tp.RIVER
    assert shapes.equals(water.water_screen_geometry(cfg, frame, cam))
    assert tp.water_share(shapes, frames[0].x0, frames[0].y0, SIZE) == pytest.approx(40 / SIZE ** 2, abs=2e-5)
    assert tp.water_kind({"name": "t", "water_paint": False}) == tp.RIVER
    assert tp.water_kind({"name": "t", "water_paint": {"texture": 0.2}}) == tp.BODIES


def test_the_parents_own_area_gets_the_sentence_it_always_got(tmp_path, monkeypatch, capsys):
    """Old City's config as the repository holds it, with a river standing
    in for the PWD layer (the parent's water files are not on this machine):
    the prompt of each of its 30 frames is, to the character, what
    pixelmedia.water's three functions made of it before."""
    tp = _tp()
    cfg = load_config("oldcity")
    assert "water_paint" not in cfg
    frame, cam, frames = area_setup(cfg)
    size = cfg["camera"]["frame_px"]
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    west, south, east, north = cfg["bbox_wgs84"]
    river = [[east - 0.0035, south - 0.01], [east + 0.02, south - 0.01], [east + 0.02, north + 0.01],
             [east - 0.0015, north + 0.01], [east - 0.0035, south - 0.01]]
    (raw / "oldcity_water.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [river]}}]}))
    monkeypatch.setattr(sources, "RAW", raw)
    template = (REPO_ROOT / "prompts" / "redraw_v3.txt").read_text()

    before_geom = water.water_screen_geometry(cfg, frame, cam)
    before = {f.name: template.replace("{water_sentence}",
                                       water.water_sentence(water.water_share(before_geom, f.x0, f.y0, size)))
              for f in frames}
    said = {re.search(r"WATER IN THIS VIEW: (none|about \d+% of the image is river)", p).group(1)
            for p in before.values()}
    assert "none" in said and len(said) >= 4, "the stand-in river must give both sentences and several shares"

    shapes, kind = tp.water_shapes(cfg, frame, cam)
    assert kind == tp.RIVER
    for f in frames:
        share = tp.water_share(shapes, f.x0, f.y0, size)
        assert template.replace("{water_sentence}", tp.water_sentence(share, kind)) == before[f.name], f.name

    # and through the script itself, every frame, as a dry run prints it
    script = _script()
    renders = tmp_path / "output" / "oldcity" / "renders"
    renders.mkdir(parents=True)
    for f in frames:
        (renders / f"{f.name}.png").write_bytes(_png(size=8))
    monkeypatch.setattr(script, "area_dir", lambda c, *parts: tmp_path.joinpath("output", c["name"], *parts))
    monkeypatch.setattr(script, "load_config", lambda *a: cfg)
    monkeypatch.setattr(sys, "argv", ["07_redraw.py", "--prompt", "redraw_v3", "--max-calls", "99", "--dry-run"])
    script.main()
    printed = {name: prompt for name, (_, prompt) in _dry_blocks(capsys.readouterr().out).items()}
    assert printed == before


def test_the_steps_of_the_sentence():
    tp = _tp()
    floor = tp.SMALL_WATER_FLOOR
    assert floor == 0.0001 and water.WATER_THRESHOLD == 0.01  # 0.01 % of the view; 1 %
    # a town of bodies: none, then "less than 1%", then the parent's "about N%"
    assert tp.water_sentence(0.0, tp.BODIES) == water.water_sentence(0.0) == NONE
    assert tp.water_sentence(floor * 0.99, tp.BODIES) == NONE
    small = tp.water_sentence(floor, tp.BODIES)
    assert small == tp.water_sentence(0.0099, tp.BODIES)
    assert small == ("WATER IN THIS VIEW: less than 1% of the image is water: a small pond, pool or stream. "
                     "Draw it as calm water in one consistent water colour, exactly where the render shows it. "
                     "Put nothing on the water that the render does not show there. "
                     "Nothing else in this view is water, so nothing else uses the water colour.")
    for share, amount in ((0.01, "about 1%"), (0.0119, "about 1%"), (0.016, "about 2%"), (0.0605, "about 6%"),
                          (0.37, "about 37%")):
        said = tp.water_sentence(share, tp.BODIES)
        assert said.startswith(f"WATER IN THIS VIEW: {amount} of the image is water: a pond, a pool or a stream. ")
        # the parent's two instructions, word for word, and its "none" turned to the rest of the view
        river = water.water_sentence(share)
        assert river.startswith(f"WATER IN THIS VIEW: {amount} of the image is river. ")
        assert said.split(". ", 1)[1].startswith(river.split(". ", 1)[1])
        assert said.endswith(" Nothing else in this view is water, so nothing else uses the water colour.")
    assert tp.water_sentence(0.0119, tp.BODIES) == (
        "WATER IN THIS VIEW: about 1% of the image is water: a pond, a pool or a stream. "
        "Draw it as calm water in one consistent water colour, exactly where the render shows it. "
        "Put nothing on the water that the render does not show there. "
        "Nothing else in this view is water, so nothing else uses the water colour.")
    # Media's frames as measured on Nov. 25: 0.018 % (frame_02_03: a pool half under a crown, which the render
    # shows in blue) is told as water since the floor came down from 0.02 % to 0.01 %; half of that is not
    assert tp.water_sentence(0.00018, tp.BODIES) == small and tp.water_sentence(0.00047, tp.BODIES) == small
    assert tp.water_sentence(0.00009, tp.BODIES) == NONE
    for share in (floor, 0.005, 0.01, 0.06, 0.5):
        assert "river" not in tp.water_sentence(share, tp.BODIES) and "\n" not in tp.water_sentence(share, tp.BODIES)
    # a town with a river: the parent's function, at every share
    for share in (0.0, 0.0001, floor, 0.005, 0.0099, 0.01, 0.015, 0.025, 0.37, 0.99, 1.0):
        assert tp.water_sentence(share, tp.RIVER) == tp.water_sentence(share) == water.water_sentence(share)
    with pytest.raises(ValueError, match="pond"):
        tp.water_sentence(0.1, "pond")


# --- what a call sends ------------------------------------------------------

def test_the_request_is_the_picture_the_prompt_and_the_settings_of_the_answer():
    png = _png()
    req = gemini.request(png, "the prompt")
    assert sorted(req) == ["config", "contents", "model"]
    assert req["model"] == gemini.MODEL == "gemini-3-pro-image"
    picture, prompt = req["contents"]  # exactly two things
    assert prompt == "the prompt"
    assert picture.model_dump(exclude_none=True) == {"inline_data": {"data": png, "mime_type": "image/png"}}
    assert req["config"].model_dump(exclude_none=True) == {
        "response_modalities": ["IMAGE"], "image_config": {"aspect_ratio": "1:1", "image_size": "1K"}}
    assert (gemini.ASPECT_RATIO, gemini.IMAGE_SIZE) == ("1:1", "1K")


def test_a_paid_run_hands_the_service_the_render_and_the_prompt_and_nothing_else(tmp_path, monkeypatch):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    client = StandIn()
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    _run(script, monkeypatch)
    assert len(client.requests) == len(frames) == 3
    for f, req in zip(frames, client.requests):
        render = tmp_path / "output" / "t" / "renders" / f"{f.name}.png"
        prompt = _prompt_of(cfg, frame, cam, f)
        assert sorted(req) == ["config", "contents", "model"]
        assert req["model"] == gemini.MODEL
        assert len(req["contents"]) == 2 and req["contents"][1] == prompt
        assert req["contents"][0].model_dump(exclude_none=True) == {
            "inline_data": {"data": render.read_bytes(), "mime_type": "image/png"}}
        assert req["config"].model_dump(exclude_none=True) == {
            "response_modalities": ["IMAGE"], "image_config": {"aspect_ratio": "1:1", "image_size": "1K"}}
        # no frame name, no path, no place in the lattice: the words are the prompt's and no others
        words = json.dumps([req["model"], req["contents"][1], req["config"].model_dump(exclude_none=True)])
        for secret in (f.name, "frame_", str(tmp_path), "renders", ".png"):
            assert secret not in words, secret
    # the three prompts differ only in their water sentence
    assert [r["contents"][1].count("WATER IN THIS VIEW:") for r in client.requests] == [1, 1, 1]
    # each answer was saved at the frame's size, and its own size noted
    out = tmp_path / "output" / "t" / "redraws" / "test_v1"
    assert sorted(p.name for p in out.glob("*.png")) == sorted(f"{f.name}.png" for f in frames)
    assert Image.open(out / f"{frames[0].name}.png").size == (SIZE, SIZE)


def test_a_render_whose_file_holds_more_than_a_picture_is_not_sent(tmp_path, monkeypatch, capsys):
    assert gemini.png_extra_chunks(_png()) == []
    assert gemini.png_extra_chunks(_png(text="frame_02_02, a note left in the file")) == ["tEXt"]
    assert gemini.png_extra_chunks(_png() + b"frame_02_02") == ["bytes after IEND"]
    assert gemini.png_size(_png(size=40)) == (40, 40)
    with pytest.raises(ValueError):
        gemini.png_extra_chunks(b"GIF89a" + bytes(40))
    with pytest.raises(ValueError):
        gemini.png_extra_chunks(_png()[:-20])
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    (tmp_path / "output" / "t" / "renders" / f"{frames[1].name}.png").write_bytes(_png(text="a note left in the file"))
    client = StandIn()
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    for args in ((), ("--dry-run",)):
        with pytest.raises(SystemExit) as stop:
            _run(script, monkeypatch, *args)
        assert frames[1].name in str(stop.value) and "tEXt" in str(stop.value) and "Nothing was sent" in str(stop.value)
        assert "a note" not in str(stop.value) + capsys.readouterr().out
    assert client.requests == [], "the frames before the one with text in its file were not sent either"
    assert not (tmp_path / "output" / "t" / "redraws").exists(), "and no folder was made for results"
    # a frame the run would not reach (--max-calls 1) does not stop it
    _run(script, monkeypatch, "--max-calls", "1")
    assert len(client.requests) == 1


def test_a_missing_render_or_prompt_file_stops_the_run_before_any_call(tmp_path, monkeypatch):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    client = StandIn()
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    with pytest.raises(SystemExit) as stop:
        monkeypatch.setattr(sys, "argv", ["07_redraw.py", "--prompt", "no_such_prompt"])
        script.main()
    assert "no prompt file prompts/no_such_prompt.txt" in str(stop.value) and "\n" not in str(stop.value)
    (tmp_path / "output" / "t" / "renders" / f"{frames[2].name}.png").unlink()
    with pytest.raises(SystemExit) as stop:
        _run(script, monkeypatch)
    assert f"{frames[2].name} has no render" in str(stop.value) and "Nothing was sent" in str(stop.value)
    assert "\n" not in str(stop.value)
    assert client.requests == [] and not (tmp_path / "output" / "t" / "redraws").exists()


def test_a_name_that_is_no_frame_of_the_area_stops_the_run(tmp_path, monkeypatch):
    script = _script()
    _town(tmp_path, monkeypatch, script)
    client = StandIn()
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    for args in (("--frames", "frame_02_02", "frame_2_3"), ("--frames", "frame_02_02", "frame_2_3", "--dry-run"),
                 ("--redo", "frame_09_09")):
        with pytest.raises(SystemExit) as stop:
            _run(script, monkeypatch, *args)
        assert "not frames of t" in str(stop.value) and "\n" not in str(stop.value)
    assert client.requests == []


# --- the dry run ------------------------------------------------------------

def _dry_blocks(text):
    """{frame name: (the lines printed about the call, the prompt between its marks)} of a dry run's output."""
    return {name: (head, prompt) for name, head, prompt in
            re.findall(r"=== (frame_\d\d_\d\d) \(call \d+\) ===\n(.*?)\n<<<\n(.*?)\n>>>\n", text, flags=re.S)}


def test_a_dry_run_prints_every_call_and_makes_no_client(tmp_path, monkeypatch, capsys):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))

    def no_client():
        raise AssertionError("a dry run made the client")

    monkeypatch.setattr(gemini, "make_client", no_client)
    _run(script, monkeypatch, "--dry-run")
    text = capsys.readouterr().out
    blocks = _dry_blocks(text)
    assert list(blocks) == [f.name for f in frames]
    tp = _tp()
    shapes, kind = tp.water_shapes(cfg, frame, cam)
    for f in frames:
        head, prompt = blocks[f.name]
        assert prompt == _prompt_of(cfg, frame, cam, f)  # the full prompt, to the character
        share = tp.water_share(shapes, f.x0, f.y0, SIZE)
        assert f"water share: {share * 100:.3f} % of the view" in head
        assert f"model: {gemini.MODEL}" in head and "aspect 1:1, size 1K" in head
        assert f"cost: ${gemini.PRICE_PER_IMAGE:.3f}" in head
        assert f"output/t/renders/{f.name}.png" in head and f"PNG {SIZE} x {SIZE}" in head
    assert "about 10% of the image is water" in blocks[frames[0].name][1]
    assert f"3 calls would be made: about ${3 * gemini.PRICE_PER_IMAGE:.2f}" in text
    assert text.startswith("DRY RUN: nothing is sent") and text.rstrip().endswith("Nothing was sent.")
    # nothing was written: no folder for the results, no log, no file anywhere
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before
    assert not (tmp_path / "output" / "t" / "redraws").exists()


def test_a_dry_run_needs_no_key_and_opens_no_key_file(tmp_path, monkeypatch, capsys):
    script = _script()
    _town(tmp_path, monkeypatch, script)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=" + STAND_IN_KEY + "\n")  # the test's own, and never to be opened
    opened = []
    real_open = io.open

    def watching_open(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", watching_open)
    monkeypatch.setattr("builtins.open", watching_open)
    _run(script, monkeypatch, "--dry-run", "--frames", "frame_02_02")
    text = capsys.readouterr().out
    assert "1 call would be made" in text
    assert opened and not [p for p in opened if p.endswith(".env")]
    assert "GEMINI_API_KEY" not in os.environ and STAND_IN_KEY not in text
    # a paid run of the same command does read it, and hands it to the client it makes
    made = []
    from google import genai
    monkeypatch.setattr(genai, "Client", lambda **kw: made.append(kw) or StandIn())
    _run(script, monkeypatch, "--frames", "frame_02_02")
    assert made == [{"api_key": STAND_IN_KEY}]
    assert [p for p in opened if p.endswith(".env")] == [str(tmp_path / ".env")]
    assert STAND_IN_KEY not in capsys.readouterr().out


def test_the_prompt_a_dry_run_prints_is_the_prompt_a_paid_run_sends(tmp_path, monkeypatch, capsys):
    script = _script()
    _town(tmp_path, monkeypatch, script, trees=[(CORNER[0] + 2 * SIZE + 40, CORNER[1] + 2 * SIZE + 50, 10)])
    _run(script, monkeypatch, "--dry-run")
    printed = {name: prompt for name, (_, prompt) in _dry_blocks(capsys.readouterr().out).items()}
    client = StandIn()
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    _run(script, monkeypatch)
    assert [r["contents"][1] for r in client.requests] == list(printed.values())
    assert len(set(printed.values())) == 3  # about 8 %, less than 1 %, none


def test_a_dry_run_says_what_max_calls_and_finished_frames_leave_out(tmp_path, monkeypatch, capsys):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    done = tmp_path / "output" / "t" / "redraws" / "test_v1"
    done.mkdir(parents=True)
    (done / f"{frames[0].name}.png").write_bytes(_png())
    _run(script, monkeypatch, "--dry-run", "--max-calls", "1")
    text = capsys.readouterr().out
    assert list(_dry_blocks(text)) == [frames[1].name]
    assert f"{frames[0].name}: has a redraw" in text and "would be skipped" in text
    assert "stopping at --max-calls 1: 1 more frame would not be sent" in text and "1 call would be made" in text
    # --redo in a dry run: the old picture stays where it is, and the frame is listed as one to send
    _run(script, monkeypatch, "--dry-run", "--redo", frames[0].name)
    text = capsys.readouterr().out
    assert list(_dry_blocks(text)) == [frames[0].name]
    assert f"rejected/{frames[0].name}_try1.png" in text
    assert sorted(p.name for p in done.iterdir()) == [f"{frames[0].name}.png"]


# --- where the results go ---------------------------------------------------

def test_out_names_another_folder_and_the_default_stays(tmp_path, monkeypatch):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    client = StandIn()
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    tryout = tmp_path / "scratch" / "tryout"
    default = tmp_path / "output" / "t" / "redraws" / "test_v1"
    _run(script, monkeypatch, "--out", str(tryout), "--frames", frames[0].name)
    assert sorted(p.name for p in tryout.iterdir()) == [f"{frames[0].name}.png", "log.jsonl"]
    assert not default.exists() and not (tmp_path / "output" / "t" / "redraws").exists()
    # a second run to the same folder skips what is there
    _run(script, monkeypatch, "--out", str(tryout), "--frames", frames[0].name)
    assert len(client.requests) == 1
    # without --out the results go where they always went
    _run(script, monkeypatch, "--frames", frames[0].name)
    assert sorted(p.name for p in default.iterdir()) == [f"{frames[0].name}.png", "log.jsonl"]
    assert len(client.requests) == 2


def test_redo_sets_the_old_picture_aside_and_sends_the_frame_again(tmp_path, monkeypatch):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    client = StandIn()
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    out = tmp_path / "output" / "t" / "redraws" / "test_v1"
    name = frames[0].name
    _run(script, monkeypatch, "--frames", name)
    first = (out / f"{name}.png").read_bytes()
    _run(script, monkeypatch, "--redo", name, "--reason", "invented a pond")
    assert len(client.requests) == 2
    assert (out / "rejected" / f"{name}_try1.png").read_bytes() == first and (out / f"{name}.png").exists()
    lines = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert [e["status"] for e in lines] == ["ok", "rejected", "ok"]
    assert lines[1] == {"frame": name, "status": "rejected", "rejected_file": f"rejected/{name}_try1.png",
                        "reason": "invented a pond", "at": lines[1]["at"]}
    # a render that cannot be sent stops the run before the old picture is moved
    (tmp_path / "output" / "t" / "renders" / f"{name}.png").write_bytes(_png(text="a note left in the file"))
    with pytest.raises(SystemExit):
        _run(script, monkeypatch, "--redo", name)
    assert (out / f"{name}.png").exists() and [q.name for q in (out / "rejected").iterdir()] == [f"{name}_try1.png"]
    assert len(client.requests) == 2


# --- the log ----------------------------------------------------------------

def test_the_log_line_of_a_call_holds_no_key_and_no_part_of_one(tmp_path, monkeypatch, capsys):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    monkeypatch.setenv("GEMINI_API_KEY", STAND_IN_KEY)
    part = STAND_IN_KEY[9:19]
    quoting = RuntimeError(f"503 UNAVAILABLE: request to https://host/v1/models?key={STAND_IN_KEY}&alt=json failed; "
                           f"key ending in {part}; header x-goog-api-key: {STAND_IN_KEY}; "
                           "other key AIzaSyA-0123456789abcdefghij")
    client = StandIn(fail=quoting)
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    _run(script, monkeypatch)
    out = tmp_path / "output" / "t" / "redraws" / "test_v1"
    log_text = (out / "log.jsonl").read_text()
    lines = [json.loads(line) for line in log_text.splitlines()]
    assert len(lines) == 3 and {e["status"] for e in lines} == {"error"}
    everything = log_text + capsys.readouterr().out
    assert STAND_IN_KEY not in everything and "AIzaSyA" not in everything
    assert part not in everything and len(part) == 10 and gemini.KEY_PART_MIN == 6
    for n in range(gemini.KEY_PART_MIN, len(STAND_IN_KEY) + 1):
        for i in range(len(STAND_IN_KEY) - n + 1):
            assert STAND_IN_KEY[i:i + n] not in everything, "a part of the key is in the log or on the screen"
    assert "503 UNAVAILABLE" in lines[0]["error"] and gemini.KEY_REMOVED in lines[0]["error"]
    # the line says what was sent, by name: nothing in it is a secret
    tp = _tp()
    shapes, kind = tp.water_shapes(cfg, frame, cam)
    for f, e in zip(frames, lines):
        share = tp.water_share(shapes, f.x0, f.y0, SIZE)
        assert sorted(e) == ["error", "frame", "model", "prompt_version", "seconds", "started_at", "status",
                             "water_sentence", "water_share", "water_source"]
        assert (e["frame"], e["model"], e["prompt_version"]) == (f.name, gemini.MODEL, "test_v1")
        assert e["water_source"] == "bodies"
        assert e["water_share"] == round(share, 5) and e["water_sentence"] == tp.water_sentence(share, kind)
    assert lines[1]["water_share"] == 0.00391  # the pool: three decimals would have said 0.004, the sliver's 0.0
    # redact on its own: an error that quotes nothing is left as it is, and without a key in the environment
    # the shapes of a key still go
    assert gemini.redact("429 RESOURCE_EXHAUSTED. API key not valid (API_KEY_INVALID)") == \
        "429 RESOURCE_EXHAUSTED. API key not valid (API_KEY_INVALID)"
    monkeypatch.delenv("GEMINI_API_KEY")
    assert gemini.redact("GET /v1?key=abc123&x=1 api_key: zzz999") == \
        f"GET /v1?key={gemini.KEY_REMOVED}&x=1 api_key: {gemini.KEY_REMOVED}"


def test_the_log_line_of_a_picture_that_came_back(tmp_path, monkeypatch):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    monkeypatch.setattr(gemini, "make_client", lambda: StandIn())
    _run(script, monkeypatch, "--frames", frames[0].name)
    (line,) = (tmp_path / "output" / "t" / "redraws" / "test_v1" / "log.jsonl").read_text().splitlines()
    entry = json.loads(line)
    assert sorted(entry) == ["frame", "model", "prompt_version", "returned_size", "seconds", "started_at", "status",
                             "water_sentence", "water_share", "water_source"]
    assert entry["status"] == "ok" and entry["returned_size"] == [64, 64]
    assert entry["water_sentence"].startswith("WATER IN THIS VIEW: about 10% of the image is water")


# --- runs that cannot go on -------------------------------------------------

def _one_plain_line(stop) -> str:
    line = str(stop.value)
    assert isinstance(stop.value.code, str) and line and "\n" not in line and "Traceback" not in line
    return line


def test_no_key_ends_in_one_plain_line_before_anything_is_made(tmp_path, monkeypatch, capsys):
    script = _script()
    _town(tmp_path, monkeypatch, script)
    for env in (None, "GEMINI_API_KEY=\n", "GEMINI_API_KEY=   \n"):
        if env is not None:
            (tmp_path / ".env").write_text(env)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(SystemExit) as stop:
            _run(script, monkeypatch)
        line = _one_plain_line(stop)
        assert line == gemini.NO_KEY
        assert "GEMINI_API_KEY is not set" in line and ".env" in line and "aistudio.google.com/apikey" in line
        assert "billing" in line and "Nothing was sent" in line
    assert not (tmp_path / "output" / "t" / "redraws").exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("error, kind, words", [
    (NO_QUOTA, "quota", ("429 RESOURCE_EXHAUSTED", "billing", "free key", "run the same command again")),
    (NO_MODEL, "model", ("404 NOT_FOUND", "'gemini-3-pro-image'", "MODEL", "src/pixelmedia/gemini.py")),
    (BAD_KEY, "key", ("refused the key", "GEMINI_API_KEY", ".env", "aistudio.google.com/apikey")),
])
def test_a_failure_that_would_fail_every_call_stops_the_run_with_one_plain_line(tmp_path, monkeypatch, capsys,
                                                                             error, kind, words):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    client = StandIn(fail=_service_error(*error))
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    with pytest.raises(SystemExit) as stop:
        _run(script, monkeypatch)
    line = _one_plain_line(stop)
    assert line == gemini.what_to_do(kind)
    for word in words:
        assert word in line, word
    assert len(client.requests) == 1, "the run stopped at the first call that failed this way"
    text = capsys.readouterr().out
    assert "Traceback" not in text
    assert text.splitlines()[-1] == "1 calls this run, 0 images (~$0.00 at standard pricing)"
    out = tmp_path / "output" / "t" / "redraws" / "test_v1"
    (entry,) = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert entry["status"] == "error" and str(error[0]) in entry["error"] and entry["frame"] == frames[0].name
    assert list(out.glob("*.png")) == []
    # the same command again, once the cause is mended, goes through all three
    client.fail = None
    _run(script, monkeypatch)
    assert len(client.requests) == 4 and len(list(out.glob("*.png"))) == 3


def test_which_failures_end_a_run():
    from google.genai import errors

    assert gemini.failure_kind(_service_error(*NO_QUOTA)) == gemini.QUOTA == "quota"
    assert gemini.failure_kind(_service_error(*NO_MODEL)) == gemini.UNKNOWN_MODEL == "model"
    assert gemini.failure_kind(_service_error(*BAD_KEY)) == gemini.KEY_REFUSED == "key"
    assert gemini.failure_kind(_service_error(403, "PERMISSION_DENIED", "unregistered callers")) == "key"
    assert gemini.failure_kind(RuntimeError("429 RESOURCE_EXHAUSTED")) == "quota"  # by its words alone
    # these may pass on the next frame: the run goes on
    busy = errors.ServerError(500, {"error": {"code": 500, "message": "x", "status": "INTERNAL"}})
    assert gemini.failure_kind(busy) is None
    assert gemini.failure_kind(_service_error(400, "INVALID_ARGUMENT", "Unable to process input image")) is None
    assert gemini.failure_kind(RuntimeError("no image in response: None")) is None
    assert gemini.failure_kind(TimeoutError("timed out")) is None
    # the quota test the training-set script calls is the one it was
    assert gemini.is_quota_error(_service_error(*NO_QUOTA)) and not gemini.is_quota_error(_service_error(*NO_MODEL))
    for kind in ("quota", "model", "key"):
        assert "\n" not in gemini.what_to_do(kind) and gemini.what_to_do(kind).startswith("Stopped: ")
    with pytest.raises(ValueError):
        gemini.what_to_do("weather")


def test_an_error_of_one_frame_does_not_end_the_run(tmp_path, monkeypatch, capsys):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    client = StandIn(fail=RuntimeError("no image in response: None"))
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    _run(script, monkeypatch)  # no SystemExit
    assert len(client.requests) == 3
    text = capsys.readouterr().out
    assert text.splitlines()[-1] == "3 calls this run, 0 images (~$0.00 at standard pricing)"
    assert f"{frames[0].name}: error (" in text and "no image in response" in text


def test_an_answer_that_was_held_back_is_an_error_with_words():
    no_content = SimpleNamespace(content=None, finish_reason="IMAGE_SAFETY")
    for held_back in (SimpleNamespace(candidates=[no_content], text=None),
                      SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=None))], text=None),
                      SimpleNamespace(candidates=[], text="no")):
        client = StandIn()
        client.models.generate_content = lambda held_back=held_back, **kw: held_back
        with pytest.raises(RuntimeError, match="no image in response"):
            gemini.redraw(client, _png(), "p", SIZE)
    img, returned = gemini.redraw(StandIn(), _png(), "p", SIZE)
    assert img.size == (SIZE, SIZE) and returned == [64, 64]


@pytest.mark.parametrize("cap, sent", [(0, 0), (1, 1), (2, 2), (3, 3), (4, 3)])
def test_max_calls_stops_the_run_before_the_call_that_would_exceed_it(tmp_path, monkeypatch, capsys, cap, sent):
    script = _script()
    cfg, frame, cam, frames, _ = _town(tmp_path, monkeypatch, script)
    client = StandIn()
    monkeypatch.setattr(gemini, "make_client", lambda: client)
    _run(script, monkeypatch, "--max-calls", str(cap))
    assert len(client.requests) == sent
    out = tmp_path / "output" / "t" / "redraws" / "test_v1"
    assert sorted(p.name for p in out.glob("*.png")) == sorted(f"{f.name}.png" for f in frames[:sent])
    text = capsys.readouterr().out
    assert ("stopping at --max-calls" in text) == (cap < 3)
    cost = f"~${sent * gemini.PRICE_PER_IMAGE:.2f}"
    assert text.splitlines()[-1] == f"{sent} calls this run, {sent} images ({cost} at standard pricing)"
    # failed calls count as well: a cap of 2 is two calls, whatever comes back
    client.fail = RuntimeError("no image in response: None")
    before = len(client.requests)
    _run(script, monkeypatch, "--max-calls", "2")
    assert len(client.requests) - before == min(2, 3 - sent)
