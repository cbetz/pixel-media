"""The trolley's rails continued along its street on the finished frames
(pixelmedia.railrepaint, scripts/10c_repaint_rails.py).

The case (round S1, Nov. 26, 2026): drawing 4 of Media drew State Street's
two rails along the eastern part and stopped in mid-street. The repaint
paints a rail only where the rail paint lays one in a roadway, the render
shows it, the drawing shows roadway there and does not show the rail
already; what it paints is a row of dark dots on each rail and a lighter
strip between them, laid out along the route so that it lines up across
frame borders.

Two made-up areas. The first is a street that runs east on a map with
north up, 0.3 m a pixel, judged and painted in one window. The second is
laid out as the render step leaves an area, a 4 x 4 lattice of 128 px
frames of which three are kept, the first at column 2, row 2 (as Media's
is), and the script is run on it.
"""

import importlib.util
import json
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import LineString

from pixelmedia import railpaint, sources, waterpaint
from pixelmedia import railrepaint as rr
from pixelmedia.projection import REPO_ROOT, Frame, IsoCamera, LocalFrame
from pixelmedia.regions import mosaic_origin

MPP = 0.3
ASPHALT, PAVED, RAIL = (135, 135, 133), (140, 138, 134), (54, 52, 46)  # the drawing's street; the render's, and its rails
W, H = 470, 130


def _to_px(e, n):
    """Local meters -> pixels of the first area's window: east to the right, north up."""
    return np.asarray(e, float) / MPP + 30.0, 80.5 - np.asarray(n, float) / MPP


def _tram(*points, railway="tram"):
    return {"line": LineString(points), "railway": railway, "bridge": False}


def _road(*points, highway="residential"):
    return {"line": LineString(points), "highway": highway, "bridge": False}


# A tram along the middle of a street, eastwards from x = 30 px: its left rail (the northern one) has its centre
# line at y = 77.67, its right rail at y = 83.33
TRACKS, ROADS = [_tram((0, 0), (120, 0))], [_road((-10, 0), (130, 0))]
LEFT, RIGHT = 80.5 - 0.85 / MPP, 80.5 + 0.85 / MPP


def _street():
    (stretch,) = rr.street_rails(TRACKS, ROADS, _to_px)
    return stretch


def _pictures(rails=(slice(0, W), slice(0, W))):
    """(render, drawing, keep_out): the street as the render shows it, with the two rails (2 px each) over the
    columns given for each, and the drawing's plain street."""
    render = np.zeros((H, W, 3), np.uint8)
    render[:] = PAVED
    render[77:79, rails[0]] = RAIL
    render[82:84, rails[1]] = RAIL
    drawing = np.zeros((H, W, 3), np.uint8)
    drawing[:] = ASPHALT
    return render, drawing, np.zeros((H, W), bool)


def _changed(before, after):
    return (np.asarray(before) != np.asarray(after)).any(axis=2)


# ---------------------------------------------------------------- where the rails are planned


def test_the_rails_lie_half_the_gauge_beside_the_route_one_pixel_apart_along_it():
    stretch = _street()
    assert stretch["route"] == 0 and stretch["x"].shape == stretch["y"].shape == stretch["road"].shape
    assert stretch["road"].all()
    # one sample a pixel, counted from the route's start: s = 0.5 lies at x = 30.5
    assert np.allclose(np.diff(stretch["s"]), 1.0) and np.allclose(stretch["x"], stretch["s"] + 30.0, atol=1e-6)
    assert np.allclose(stretch["m"], stretch["s"] * MPP, atol=1e-6)
    # the rail to the left of the route's direction first: east-bound, that is the northern one, higher up
    assert np.allclose(stretch["y"][0], LEFT, atol=1e-6) and np.allclose(stretch["y"][1], RIGHT, atol=1e-6)
    assert RIGHT - LEFT == pytest.approx(railpaint.TRAM_GAUGE_M / MPP)


def test_only_a_tram_in_a_roadway_is_planned_not_its_own_bed_and_not_a_railways_crossing():
    # the tram leaves the street at its east end (x = 430 px) and runs on on its own bed; a railway crosses
    # the street at a level crossing: the rail paint lays rails without a bed there too, but they are no tram's
    tracks = [_tram((0, 0), (120, 0)), _tram((120, 0), (200, 0)), _tram((60, -40), (60, 40), railway="rail")]
    roads = [_road((-10, 0), (120, 0))]
    stretches = rr.street_rails(tracks, roads, _to_px)
    assert len(stretches) == 1
    (stretch,) = stretches
    assert stretch["x"].min() == pytest.approx(30.5, abs=1.0) and stretch["x"].max() == pytest.approx(429.5, abs=1.5)
    # asked for, the railway's crossing is planned too: at its own gauge, across the street at x = 230 px (in
    # pieces: the rail paint leaves a later track's rails out where they meet the tram's ladder)
    both = rr.street_rails(tracks, roads, _to_px, kinds=("tram", "rail"))
    crossing = [s for s in both if s["route"] == 1]
    assert [s["route"] for s in both].count(0) == 1 and crossing
    for piece in crossing:
        assert np.allclose(np.abs(piece["x"][0] - piece["x"][1]), railpaint.GAUGE_M / MPP, atol=1e-6)
        assert abs(float(np.median(piece["x"])) - 230.0) < 1e-6 and 40 < piece["y"].min() and piece["y"].max() < 121
    # a tram that runs beside the street and not in it has no rail to continue
    assert rr.street_rails([_tram((0, 20), (120, 20))], roads, _to_px) == []
    assert rr.street_rails([], roads, _to_px) == []


def test_under_a_roads_bridge_no_rail_is_planned():
    # the rail paint lays no rail under a deck (a street way tagged bridge): a gap in the plan
    roads = [_road((-10, 0), (130, 0)), {**_road((60, -30), (60, 30)), "bridge": True}]
    stretches = rr.street_rails(TRACKS, roads, _to_px)
    assert len(stretches) == 2
    deck = 60 / MPP + 30
    assert stretches[0]["x"].max() < deck - 20 and stretches[1]["x"].min() > deck + 20


# ---------------------------------------------------------------- what is painted


def test_the_rails_are_painted_as_rows_of_dots_on_the_planned_lines_with_a_strip_between():
    render, drawing, keep_out = _pictures()
    after, states, report = rr.repaint(_street(), render, drawing, keep_out)
    assert (states == rr.PAINT).all()
    changed = _changed(drawing, after)
    # a dot every 4 px along the route, 2 px across, its middle on the rail's line: at x = 30 + 4 k the two
    # columns left and right of it are the dots' colour on the row the line lies in
    row = {0: 77, 1: 83}
    for rail in (0, 1):
        dots = np.flatnonzero((after[row[rail]] == rr.DOT_RGB).all(axis=1))
        assert set(dots) == {x for k in range(1, 100) for x in (29 + 4 * k, 30 + 4 * k)}, rail
        # between two dots the street is a little darker than it was, and is no dot
        gaps = after[row[rail], 32:428:4]
        assert (gaps < drawing[row[rail], 32:428:4]).all() and (gaps.min(axis=1) > 90).all()
    # no changed pixel further than 1.5 px from a rail's line but the strip between the two rails
    ys = np.arange(H)[:, None] + 0.5
    near = (np.abs(ys - LEFT) <= 1.5) | (np.abs(ys - RIGHT) <= 1.5)
    between = (ys > LEFT) & (ys < RIGHT)
    assert not (changed & ~(near | between)).any()
    assert (after[79:82, 34:426] == rr.BAND_RGB).all()  # the strip, from a pixel inside one rail to the other
    assert not changed[:76].any() and not changed[85:].any()
    assert report["pixels"] == int(changed.sum()) == report["dot_px"] + report["line_px"] + report["band_px"]
    assert [(p["rail"], p["from"], p["to"], p["dots"]) for p in report["painted"]] == [(0, 0, 400, 99), (1, 0, 400, 99)]


@pytest.mark.parametrize("way, strip, line", [("dots", False, False), ("line", False, True), ("band", True, True)])
def test_the_three_ways_lay_down_the_dots_the_line_and_the_strip(way, strip, line):
    render, drawing, keep_out = _pictures()
    after, _, report = rr.repaint(_street(), render, drawing, keep_out, way=way)
    assert (after[77, 33:35] == rr.DOT_RGB).all()                       # the dots in every way
    assert (after[80, 100] == rr.BAND_RGB).all() == strip               # the strip between the rails
    assert (after[77, 36] != drawing[77, 36]).any() == line             # the pixel between two dots
    assert (report["band_px"] > 0) == strip and (report["line_px"] > 0) == line
    with pytest.raises(ValueError, match="way must be one of"):
        rr.repaint(_street(), render, drawing, keep_out, way="stripes")


def test_nothing_is_painted_where_the_render_shows_no_rail():
    # a roof stands in front of the street from x = 200 to 300: the render shows its colour there and no rail
    render, drawing, keep_out = _pictures()
    render[60:100, 200:300] = (200, 198, 190)
    after, states, _ = rr.repaint(_street(), render, drawing, keep_out)
    changed = _changed(drawing, after)
    assert not changed[:, 200:300].any()
    assert (states[:, 180:260] == rr.HIDDEN).all()  # samples 170.. lie at x = 200..: hidden, from a few px before
    assert changed[:, 100:190].any() and changed[:, 310:400].any()
    # one rail alone behind a roof's edge: the other one is still painted there
    render, drawing, keep_out = _pictures()
    render[60:80, 200:300] = (200, 198, 190)  # over the upper rail only
    after, states, _ = rr.repaint(_street(), render, drawing, keep_out)
    changed = _changed(drawing, after)
    assert not changed[:80, 204:296].any() and changed[82:85, 204:296].any()
    assert not (after[80, 204:296] == rr.BAND_RGB).all(axis=-1).any()  # and no strip beside a single rail


def test_a_building_mask_and_a_canopy_keep_the_paint_off_whatever_the_pictures_show():
    # the render shows the rails and the drawing a plain street, but the scene has a building there
    render, drawing, keep_out = _pictures()
    keep_out[70:90, 200:300] = True
    after, states, _ = rr.repaint(_street(), render, drawing, keep_out)
    changed = _changed(drawing, after)
    assert not (changed & keep_out).any()
    assert (states[:, 171:269] == rr.HIDDEN).all()
    assert changed[:, 100:198].any() and changed[:, 302:400].any()
    # a mask over the strip alone keeps the strip off and leaves the rails
    render, drawing, keep_out = _pictures()
    keep_out[80:82, 200:300] = True
    after, _, _ = rr.repaint(_street(), render, drawing, keep_out)
    assert not (_changed(drawing, after) & keep_out).any() and (after[77, 233:235] == rr.DOT_RGB).all()


THINGS = {"an outline": (12, 10, 8), "a white marking": (236, 236, 230), "a kerb": (205, 196, 176),
          "a red car": (170, 52, 44), "a tree": (58, 132, 52), "a dark roof": (74, 76, 80)}


@pytest.mark.parametrize("thing", list(THINGS))
def test_nothing_drawn_is_painted_over(thing):
    # the render shows the rails all the way; the drawing has something drawn across the street
    render, drawing, keep_out = _pictures()
    drawing[60:100, 200:260] = THINGS[thing]
    after, states, _ = rr.repaint(_street(), render, drawing, keep_out)
    changed = _changed(drawing, after)
    assert not changed[:, 200:260].any(), f"{thing} was painted over"
    assert (states[:, 172:228] == rr.NOT_ROAD).all()
    assert changed[:, 100:196].any() and changed[:, 264:400].any()  # the street on both sides of it is painted
    # ... and a thing no wider than a line (2 px across the street) keeps its pixels too
    render, drawing, keep_out = _pictures()
    drawing[60:100, 230:232] = THINGS[thing]
    after, _, _ = rr.repaint(_street(), render, drawing, keep_out)
    assert (after[:, 230:232] == drawing[:, 230:232]).all()


def test_the_soft_edge_of_something_drawn_is_no_roadway():
    # a grey between the street's and an outline's, as the pixels beside an outline are: in the street's range
    # of levels, but not flat
    drawing = np.zeros((40, 40, 3), np.uint8)
    drawing[:] = ASPHALT
    drawing[:, 20] = (112, 112, 110)
    drawing[:, 21:] = (20, 18, 16)
    road = rr.roadway(drawing)
    assert road[:, :18].all() and not road[:, 20:].any()
    # a tinted street is roadway up to a chroma of 14 and a level of 105 to 165
    for colour, yes in (((135, 135, 133), True), ((150, 143, 136), True), ((152, 140, 130), False),
                        ((100, 100, 100), False), ((170, 170, 170), False), ((160, 160, 158), True)):
        assert rr.roadway(np.full((9, 9, 3), colour, np.uint8)).all() == yes, colour


def _drawn_rails(drawing, columns, off=1):
    """The model's rails over some columns: dark dots 2 px across every 4 px, `off` px outside each planned
    line, on a street a little lighter between them."""
    for x in range(columns.start, columns.stop, 4):
        drawing[77 - off:79 - off, x:x + 2] = (28, 27, 20)
        drawing[83 + off:85 + off, x:x + 2] = (28, 27, 20)
    drawing[79 - off:83 + off, columns] = (151, 147, 139)


def test_where_the_drawing_shows_the_rails_already_nothing_changes():
    # the model drew its rails from x = 30 to 250, a pixel wider apart than the plan has them, and stopped
    render, drawing, keep_out = _pictures()
    _drawn_rails(drawing, slice(30, 250))
    after, states, report = rr.repaint(_street(), render, drawing, keep_out)
    changed = _changed(drawing, after)
    assert not changed[:, :250].any(), "the model's own rails were painted over"
    assert (states[:, 4:214] == rr.DRAWN).all()
    # ... and the paint takes over where they stop, within two dots' distance
    first = int(np.flatnonzero(changed.any(axis=0))[0])
    assert 250 <= first <= 258
    assert (after[77, 261:263] == rr.DOT_RGB).all() and (after[83, 261:263] == rr.DOT_RGB).all()
    assert [p["from"] for p in report["painted"]] == [int(np.flatnonzero(states[r] == rr.PAINT)[0]) for r in (0, 1)]
    # one rail drawn and the other not: the missing one is painted beside it, the drawn one is left
    render, drawing, keep_out = _pictures()
    for x in range(30, 440, 4):
        drawing[76:78, x:x + 2] = (28, 27, 20)
    after, states, _ = rr.repaint(_street(), render, drawing, keep_out)
    changed = _changed(drawing, after)
    assert (states[0] == rr.DRAWN).all() and (states[1] == rr.PAINT).all()
    assert not changed[:81].any() and changed[82:85].any()


def test_a_stretch_too_short_to_read_as_a_rail_is_left_out():
    # the render shows the rails through a gap of 10 px between two roofs, and through one of 30 px
    render, drawing, keep_out = _pictures()
    for a, b in ((100, 200), (210, 300), (330, 430)):
        keep_out[60:100, a:b] = True
    after, states, _ = rr.repaint(_street(), render, drawing, keep_out)
    changed = _changed(drawing, after)
    assert not changed[:, 200:210].any() and (states[:, 170:180] == rr.SHORT).all()
    assert changed[:, 300:330].any() and (states[:, 270:300] == rr.PAINT).all()
    assert rr.MIN_RUN_PX == 12


def test_a_dot_beside_a_kerb_keeps_to_the_roadway_and_a_sliver_of_a_dot_is_not_painted():
    # a kerb runs along the street one pixel above the upper rail's line: the dots lose the rim they would
    # have on it, the kerb keeps every pixel
    render, drawing, keep_out = _pictures()
    drawing[:77] = (205, 196, 176)
    after, states, _ = rr.repaint(_street(), render, drawing, keep_out)
    assert (states == rr.PAINT).all() and (after[:77] == drawing[:77]).all()
    assert (after[77, 33:35] == rr.DOT_RGB).all()
    # the kerb on the line itself: no roadway there, no rail; the other rail is painted
    render, drawing, keep_out = _pictures()
    drawing[:78] = (205, 196, 176)
    after, states, _ = rr.repaint(_street(), render, drawing, keep_out)
    assert (states[0] == rr.NOT_ROAD).all() and (states[1] == rr.PAINT).all()
    assert (after[:79] == drawing[:79]).all() and (after[83, 33:35] == rr.DOT_RGB).all()


def test_any_window_that_holds_a_pixel_and_its_surroundings_paints_it_the_same():
    # the left and the right half of the street, each as a window of its own with what lies round it, give
    # the pixels the whole street gives: the rows of dots go on across a border as if there were none
    render, drawing, keep_out = _pictures()
    drawing[60:100, 150:156] = THINGS["an outline"]
    _drawn_rails(drawing, slice(340, 470))
    whole, _, _ = rr.repaint(_street(), render, drawing, keep_out)
    assert _changed(drawing, whole).any()
    for x0, x1, core in ((0, 280, slice(0, 235)), (190, W, slice(235, W))):
        part, _, _ = rr.repaint(_street(), render[:, x0:x1], drawing[:, x0:x1], keep_out[:, x0:x1], origin=(x0, 0))
        assert (part[:, core.start - x0:core.stop - x0] == whole[:, core]).all(), (x0, x1)
    # pixels outside the frames that are kept are neither judged nor painted
    shown = np.zeros((H, W), bool)
    shown[:, :200] = True
    part, states, _ = rr.repaint(_street(), render, drawing, keep_out, shown=shown)
    assert not _changed(drawing, part)[:, 200:].any() and (states[:, 171:] == rr.OFF).all()
    assert (part[:, :190] == whole[:, :190]).all()


def test_a_street_without_a_rail_to_paint_comes_back_as_it_is():
    render, drawing, keep_out = _pictures(rails=(slice(0, 0), slice(0, 0)))  # the render shows no rail at all
    after, states, report = rr.repaint(_street(), render, drawing, keep_out)
    assert after is drawing and (states == rr.HIDDEN).all()
    assert report == {"painted": [], "pixels": 0, "band_px": 0, "line_px": 0, "dot_px": 0}


# ---------------------------------------------------------------- the script, on an area laid out as the render step leaves it

SIZE = 128
CORNER = (-3 * SIZE, -2 * SIZE)  # screen px of lattice cell (0, 0)
KEPT = [(2, 2), (3, 2), (2, 3)]
BBOX = [-75.40, 39.91, -75.38, 39.93]
LINE_Y = 2 * SIZE + 64.5         # the tram's line in mosaic px: across the first two kept frames
RUN = "run1"


def _script():
    spec = importlib.util.spec_from_file_location("repaint_rails", REPO_ROOT / "scripts" / "10c_repaint_rails.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lattice():
    frame = LocalFrame(BBOX)
    cam = IsoCamera(54, 45, MPP)
    frames = [Frame(col=c, row=r, x0=CORNER[0] + c * SIZE, y0=CORNER[1] + r * SIZE, size=SIZE) for c, r in KEPT]
    return frame, cam, frames


def _ground(cam, points, height=0.0):
    """Mosaic px -> local meters at a height."""
    xs, ys = np.asarray(points, float).T
    e, n = cam.screen_to_ground(xs + CORNER[0], ys + CORNER[1], height)
    return np.column_stack([e, n])


def _lines(path, frame, cam, lines):
    """A GeoJSON file of lines given in mosaic px, as the fetch scripts write them: [(properties, points)]."""
    features = []
    for props, points in lines:
        lon, lat = frame.to_wgs84(*_ground(cam, points).T)
        features.append({"type": "Feature", "properties": props,
                         "geometry": {"type": "LineString", "coordinates": [[float(a), float(b)] for a, b in zip(lon, lat)]}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def _rails_px(cam, a, b, gauge=railpaint.TRAM_GAUGE_M):
    """The two rails of a straight track from a to b (mosaic px), each as its two ends in mosaic px: half the
    gauge to each side of the line on the ground. Worked out here from the camera alone."""
    ga, gb = _ground(cam, [a, b])
    along = (gb - ga) / np.hypot(*(gb - ga))
    left = np.array([-along[1], along[0]])
    out = []
    for side in (1.0, -1.0):
        e, n = (np.array([ga, gb]) + side * gauge / 2.0 * left).T
        sx, sy = cam.world_to_screen(e, n, 0.0)
        out.append(np.column_stack([sx - CORNER[0], sy - CORNER[1]]))
    return out


def _area(tmp_path, monkeypatch, script, *, trees=(), buildings=(), drawn=None, **keys):
    """Lay the area out under tmp_path and point the script at it: a tram in a street from x = 276 to 440 of
    the mosaic's row 320.5 (frames 02_02 and 03_02), then on its own bed to x = 500; a railway that crosses
    the street at x = 300; the renders with every rail dark, the masks, the scene's trees, and the finished
    frames of the stage water: a plain street everywhere. Returns (cfg, frame, cam, frames)."""
    cfg = {"name": "t", "label": "Test", "bbox_wgs84": BBOX, "camera": {"frame_px": SIZE, "meters_per_pixel": MPP},
           "rail_paint": True, **keys}
    frame, cam, frames = _lattice()
    out = tmp_path / "output" / "t"
    raw, processed = tmp_path / "data" / "raw", tmp_path / "data" / "processed"
    stage = out / "postprocessed" / RUN / "water"
    for d in (out / "renders", out / "masks", stage, raw, processed):
        d.mkdir(parents=True)
    _lines(raw / "t_rail.geojson", frame, cam, [
        ({"railway": "tram", "osm_id": 1}, [(276, LINE_Y), (440, LINE_Y)]),
        ({"railway": "tram", "osm_id": 2}, [(440, LINE_Y), (500, LINE_Y)]),
        ({"railway": "rail", "osm_id": 3}, [(300, 270), (300, 370)])])
    _lines(raw / "t_streets.geojson", frame, cam, [({"highway": "residential", "osm_id": 9}, [(240, LINE_Y), (440, LINE_Y)])])
    (processed / "t_scene.json").write_text(json.dumps({"trees": [list(map(float, t)) for t in trees]}))
    cols, rows = max(f.col for f in frames) + 1, max(f.row for f in frames) + 1
    render = Image.new("RGB", (cols * SIZE, rows * SIZE), PAVED)
    pen = ImageDraw.Draw(render)
    for rail in _rails_px(cam, (276, LINE_Y), (500, LINE_Y)) + _rails_px(cam, (300, 270), (300, 370), railpaint.GAUGE_M):
        pen.line([tuple(p) for p in rail - 0.5], fill=RAIL, width=2)
    mask = Image.new("L", render.size)
    for box in buildings:
        ImageDraw.Draw(mask).rectangle(box, fill=255)
    drawing = np.zeros((rows * SIZE, cols * SIZE, 3), np.uint8)
    drawing[:] = ASPHALT
    if drawn is not None:
        drawn(drawing)
    for f in frames:
        box = (f.col * SIZE, f.row * SIZE, (f.col + 1) * SIZE, (f.row + 1) * SIZE)
        render.crop(box).save(out / "renders" / f"{f.name}.png")
        mask.crop(box).save(out / "masks" / f"{f.name}.png")
        Image.fromarray(drawing).crop(box).save(stage / f"{f.name}.png")
    monkeypatch.setattr(script, "load_config", lambda *a: cfg)
    monkeypatch.setattr(script, "area_setup", lambda c: (frame, cam, frames))
    monkeypatch.setattr(script, "area_dir", lambda c, *parts: tmp_path.joinpath("output", c["name"], *parts))
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sources, "RAW", raw)
    return cfg, frame, cam, frames


def _run(script, monkeypatch, *more):
    monkeypatch.setattr(sys, "argv", ["10c_repaint_rails.py", "--prompt", RUN, *more])
    script.main()


def _mosaic(folder, frames):
    """The frames of a stage folder pasted as one array (kept cells only; the others black)."""
    cols, rows = max(f.col for f in frames) + 1, max(f.row for f in frames) + 1
    out = np.zeros((rows * SIZE, cols * SIZE, 3), np.uint8)
    for f in frames:
        out[f.row * SIZE:(f.row + 1) * SIZE, f.col * SIZE:(f.col + 1) * SIZE] = np.asarray(
            Image.open(folder / f"{f.name}.png").convert("RGB"))
    return out


def test_the_lattice_of_this_test_starts_at_column_2_row_2():
    _, _, frames = _lattice()
    assert (frames[0].col, frames[0].row) == (2, 2) and mosaic_origin(frames) == CORNER


def test_the_script_paints_the_trams_rails_in_the_street_across_the_frame_border(tmp_path, monkeypatch):
    script = _script()
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, script)
    _run(script, monkeypatch)
    stages = tmp_path / "output" / "t" / "postprocessed" / RUN
    before, after = _mosaic(stages / "water", frames), _mosaic(stages / "rails", frames)
    changed = _changed(before, after)
    assert changed.any()
    # the two rails where the camera puts them: 4 px apart up the screen, on the rows 318 and 322
    (ax, ay), (bx, by) = (rail[0] for rail in _rails_px(cam, (276, LINE_Y), (440, LINE_Y)))
    assert ay == pytest.approx(318.5, abs=0.01) and by == pytest.approx(322.5, abs=0.01)
    dots = (after == rr.DOT_RGB).all(axis=2)
    assert set(np.flatnonzero(dots.any(axis=1))) == {318, 322}
    # ... a dot every 4 px from the route's start (x = 276), through the border between the frames at x = 384
    for row in (318, 322):
        assert set(np.flatnonzero(dots[row])) == {x for k in range(1, 41) for x in (275 + 4 * k, 276 + 4 * k)}, row
    assert dots[318, 383] and dots[318, 384]  # one dot, half of it in each frame
    assert (after[320, 290:430] == rr.BAND_RGB).all()
    # nothing but the street's stretch changes: not the tram's own bed east of x = 440, not the railway's
    # crossing at x = 300 (its rails are in the roadway too, and the render shows them), no other row
    ys, xs = np.nonzero(changed)
    assert 316 <= ys.min() and ys.max() <= 324 and 274 <= xs.min() and xs.max() <= 441
    assert not changed[:316].any() and not changed[325:].any()
    # the frame without a stretch is the file that was read, byte for byte; the two others are new
    assert (stages / "rails" / "frame_02_03.png").read_bytes() == (stages / "water" / "frame_02_03.png").read_bytes()
    report = json.loads((stages / "rails" / "report.json").read_text())
    assert sorted(report["frames_changed"]) == ["frame_02_02", "frame_03_02"] and report["frames_unchanged"] == 1
    assert report["pixels_changed"] == int(changed.sum()) == sum(report["frames_changed"].values())
    assert report["frames_changed"]["frame_02_02"] == int(changed[256:384, 256:384].sum())
    # the mosaic is pasted from the stage's frames, as the water step pastes it
    assert (np.asarray(Image.open(stages / "rails" / "mosaic.png").convert("RGB")) == after).all()
    # what was painted where, stretch by stretch: each rail from its first sample to its last
    assert [(s["route"], s["rail"], s["from"], s["to"], s["px"], s["dots"]) for s in report["stretches"]] == [
        (0, "left", "frame_02_02 (20,62)", "frame_03_02 (55,62)", 164, 40),
        (0, "right", "frame_02_02 (20,66)", "frame_03_02 (55,66)", 164, 40)]
    assert report["stretches"][0]["m"] == pytest.approx(163 * MPP, abs=0.1)
    assert report["rail_px"] == {"planned": 328, "hidden in the render": 0, "drawn already": 0,
                                 "no roadway in the drawing": 0, "too short a stretch": 0, "painted": 328}
    assert report["step"] == "10c_repaint_rails" and report["stage"] == "rails" and report["from_stage"] == "water"
    assert report["rule"]["DOT_PITCH_PX"] == rr.DOT_PITCH_PX and report["way"] == rr.WAY


def test_the_script_keeps_the_paint_off_the_scenes_buildings_and_canopies(tmp_path, monkeypatch):
    script = _script()
    _, cam, _ = _lattice()
    # a building's silhouette over the street from x = 300 to 329, and a tree of 3 m whose ball the camera
    # sees round (400, 325): 10 px in radius. The render shows the rails under both, the drawing a plain street
    (e, n), = _ground(cam, [(400, 325)], height=1.5 + 1.1 * 3.0)
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, script, trees=[(e, n, 3.0)], buildings=[(300, 300, 329, 340)])
    _run(script, monkeypatch)
    stages = tmp_path / "output" / "t" / "postprocessed" / RUN
    changed = _changed(_mosaic(stages / "water", frames), _mosaic(stages / "rails", frames))
    ys, xs = np.mgrid[0:changed.shape[0], 0:changed.shape[1]]
    assert not changed[:, 298:332].any()  # the mask, grown by 2 px as the water step grows it
    # the whole disc, to its rim: the water step's raster of it (waterpaint.tree_mask) leaves the pixel
    # (392, 318) of this one out, on the upper rail's row, where a dot would lie
    disc = np.hypot(xs + 0.5 - 400, ys + 0.5 - 325) < 10.0
    assert disc[318, 392] and not waterpaint.tree_mask([(400.0, 325.0, 10.0)], 0, 0, *changed.shape[::-1])[318, 392]
    assert not (changed & disc).any()
    for a, b in ((280, 296), (334, 388), (412, 438)):  # and the street between them is painted
        assert changed[316:325, a:b].any(), (a, b)
    report = json.loads((stages / "rails" / "report.json").read_text())
    assert report["rail_px"]["hidden in the render"] >= 2 * (30 + 18) and report["rail_px"]["painted"] > 150


def test_the_script_leaves_the_rails_the_drawing_has_and_what_is_drawn_on_the_street(tmp_path, monkeypatch):
    script = _script()

    def drawn(drawing):
        for x in range(276, 340, 4):                      # the model's rails, a pixel outside the planned rows
            drawing[317:319, x:x + 2] = (28, 27, 20)
            drawing[322:324, x:x + 2] = (28, 27, 20)
        drawing[300:340, 400:420] = THINGS["a red car"]   # and a car on the street

    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, script, drawn=drawn)
    _run(script, monkeypatch)
    stages = tmp_path / "output" / "t" / "postprocessed" / RUN
    changed = _changed(_mosaic(stages / "water", frames), _mosaic(stages / "rails", frames))
    assert not changed[:, :340].any() and not changed[:, 400:420].any()
    assert changed[316:325, 346:398].any() and changed[316:325, 422:438].any()
    report = json.loads((stages / "rails" / "report.json").read_text())
    assert report["rail_px"]["drawn already"] >= 120 and report["rail_px"]["no roadway in the drawing"] >= 40
    assert [s["from"] for s in report["stretches"]][0].startswith("frame_02_02 (")


def test_a_stage_is_written_beside_the_one_read_and_never_over_another_steps(tmp_path, monkeypatch, capsys):
    script = _script()
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, script)
    stages = tmp_path / "output" / "t" / "postprocessed" / RUN
    water = {p.name: p.read_bytes() for p in (stages / "water").iterdir()}
    # the stage read, and the water step's folders in any letters: refused before anything is written
    for name in ("water", "Water", "water_band", "WATER_BAND", "a/b", ""):
        with pytest.raises(SystemExit):
            _run(script, monkeypatch, "--stage", name)
    with pytest.raises(SystemExit):
        _run(script, monkeypatch, "--from-stage", "rails_trial", "--stage", "rails_trial")
    assert sorted(p.name for p in stages.iterdir()) == ["water"]
    # another step's folder that is there already is not written over
    (stages / "px2c96").mkdir()
    (stages / "px2c96" / "frame_02_02.png").write_bytes(b"another step's frame")
    with pytest.raises(SystemExit, match="is there already and is not an earlier run of this step"):
        _run(script, monkeypatch, "--stage", "px2c96")
    assert (stages / "px2c96" / "frame_02_02.png").read_bytes() == b"another step's frame"
    # a trial under a name of its own, written again by a second run; the stage read is as it was
    for way in ("dots", "band"):
        _run(script, monkeypatch, "--stage", "rails_trial_a", "--way", way)
        report = json.loads((stages / "rails_trial_a" / "report.json").read_text())
        assert report["stage"] == "rails_trial_a" and report["way"] == way
    assert {p.name: p.read_bytes() for p in (stages / "water").iterdir()} == water
    assert not (stages / "rails").exists()
    # ... and a stage this script wrote is not read and written in one run either
    trial = {p.name: p.read_bytes() for p in (stages / "rails_trial_a").iterdir()}
    capsys.readouterr()
    with pytest.raises(SystemExit):
        _run(script, monkeypatch, "--from-stage", "rails_trial_a", "--stage", "rails_trial_a")
    assert "it is the stage that is read" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in (stages / "rails_trial_a").iterdir()} == trial
    # a stage can be read that is not the water step's: the rails stage itself, in which nothing is left to paint
    _run(script, monkeypatch)
    _run(script, monkeypatch, "--from-stage", "rails", "--stage", "rails_again")
    again = json.loads((stages / "rails_again" / "report.json").read_text())
    assert again["frames_changed"] == {} and again["rail_px"]["painted"] == 0
    assert again["rail_px"]["drawn already"] == again["rail_px"]["planned"] == 328
    for f in frames:
        assert (stages / "rails_again" / f"{f.name}.png").read_bytes() == (stages / "rails" / f"{f.name}.png").read_bytes()


def test_an_area_whose_build_paints_no_rails_and_a_stage_that_is_not_there_are_refused(tmp_path, monkeypatch):
    script = _script()
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, script)
    with pytest.raises(SystemExit, match="nothing to repaint"):
        _run(script, monkeypatch, "--from-stage", "no_such_stage")
    cfg.pop("rail_paint")
    with pytest.raises(SystemExit, match="paints no rails"):
        _run(script, monkeypatch)
    assert not (tmp_path / "output" / "t" / "postprocessed" / RUN / "rails").exists()
    assert script.layout_sizes({"name": "t", "rail_paint": True}) == {}
    sizes = script.layout_sizes({"name": "t", "rail_paint": {"tram_gauge_m": 1.9, "rail": [30, 30, 30]}})
    assert sizes["tram_gauge_m"] == 1.9 and sizes["gauge_m"] == railpaint.GAUGE_M and "rail" not in sizes


def test_the_rails_follow_the_sizes_the_areas_build_gave_the_rail_paint(tmp_path, monkeypatch):
    # a build that painted the tram's rails 2.3 m apart: the render shows them there, and there they are painted
    script = _script()
    cfg, frame, cam, frames = _area(tmp_path, monkeypatch, script, rail_paint={"tram_gauge_m": 2.3})
    out = tmp_path / "output" / "t"
    render = Image.new("RGB", (4 * SIZE, 4 * SIZE), PAVED)
    for rail in _rails_px(cam, (276, LINE_Y), (500, LINE_Y), 2.3):
        ImageDraw.Draw(render).line([tuple(p) for p in rail - 0.5], fill=RAIL, width=2)
    for f in frames:
        render.crop((f.col * SIZE, f.row * SIZE, (f.col + 1) * SIZE, (f.row + 1) * SIZE)).save(out / "renders" / f"{f.name}.png")
    _run(script, monkeypatch)
    stages = out / "postprocessed" / RUN
    after = _mosaic(stages / "rails", frames)
    wide = 2.3 / MPP * np.sin(np.radians(45))  # the gauge up the screen: 5.4 px
    rows = np.flatnonzero((after == rr.DOT_RGB).all(axis=2).any(axis=1))
    assert rows.min() == int(LINE_Y - wide / 2) and rows.max() == int(LINE_Y + wide / 2)
    assert json.loads((stages / "rails" / "report.json").read_text())["layout_sizes"]["tram_gauge_m"] == 2.3
