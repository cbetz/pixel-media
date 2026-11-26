"""The rail paint as scripts/05_build_scene.py wires it into the ground photo's chain ("rail_paint": the last
photo step, pixelmedia.railpaint, round R1 of Nov. 26, 2026): off without its key (the chain imports nothing of
it, reads nothing, no key changes), on it paints the tracks of the area's rail file on the photo the steps before
it left, its key follows its files and options and no other step's does, a setting that cannot act stops the
build before any step runs, its photo is not kept, and the texture a whole build writes holds the tracks.

The other photo modules are the stand-ins of tests/test_scene.py (fixture photo_chain: area_photo alone) and
of tests/test_scene_glue.py (fixture site: a whole build); the rail paint itself is the real module, which
tests/test_railpaint.py holds to what it paints.
"""

import json
import sys

import numpy as np
import pytest
import shapely
from shapely import affinity

import scene_stand_ins as stand
from pixelmedia import railpaint
from test_scene import _all_on, _rect, _the_package_as_it_is_now, build_scene, photo_chain  # noqa: F401
from test_scene_glue import CFG, _texture_bytes, site  # noqa: F401
from test_scene_ground import CHAIN, _everything, _go, _plans

WITH_RAIL = [*CHAIN, "rail_paint"]


def _lonlat(grid, points):
    """[lon, lat] of points given in the photo's pixels."""
    e, n = grid.px_to_local([p[0] for p in points], [p[1] for p in points])
    lon, lat = grid.frame.to_wgs84(e, n)
    return [[float(a), float(b)] for a, b in zip(lon, lat)]


def _lines_file(path, grid, lines, key, kind):
    """A GeoJSON file of lines given in the photo's pixels: [(osm id, [(col, row), ...]), ...]."""
    features = [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": _lonlat(grid, points)},
                 "properties": {key: kind, "name": None, "osm_id": osm_id}} for osm_id, points in lines]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def _rails(folder, name, grid, lines):
    _lines_file(folder / f"{name}_rail.geojson", grid, lines, "railway", "rail")


def _on_rail(grid, a, b, at=0.5, side=1):
    """(row, col) of the photo pixel on a track's rail: `at` of the way from pixel a to pixel b, half a gauge
    to the side."""
    e, n = grid.px_to_local([a[0], b[0]], [a[1], b[1]])
    along = np.array([e[1] - e[0], n[1] - n[0]])
    along /= np.hypot(*along)
    across = np.array([-along[1], along[0]])
    point = np.array([e[0], n[0]]) + at * np.array([e[1] - e[0], n[1] - n[0]]) + side * railpaint.GAUGE_M / 2 * across
    x, y = grid.local_to_px(point[0], point[1])
    return int(np.floor(y)), int(np.floor(x))


TRACK = ((30, 480), (740, 430))  # across the chain's photo, clear of its buildings, its pond and its ground fill


def test_the_rail_paint_is_the_chains_last_step_and_follows_its_switch():
    assert build_scene.PHOTO_STEPS == tuple(WITH_RAIL)
    # the step's own functions: the chain's, the step's, and the check of its options that the chain asks for
    # before any work (being the rail paint's own, its code and the painter's are in no other step's key)
    assert build_scene.STEP_FUNCTIONS["rail_paint"] == ("area_photo", "_rail_paint_step", "rail_paint_options")
    assert "rail_paint" not in build_scene.PHOTO_STEPS_CACHED, "two seconds of paint are not worth 390 MB"
    on = build_scene.photo_steps_on
    base = _all_on()
    assert on(base) == ["true_ortho", "shadows", "tone", "lawns"]
    for off in (None, False):
        assert on({**base, "rail_paint": off}) == on(base)
    for value in (True, {"gauge_m": 2.4}, {}):  # an object of options, also an empty one, is on
        assert on({**base, "rail_paint": value}) == [*on(base), "rail_paint"]
    for value in (0, 0.0, 1, "", [], "off"):  # no switch at all: the step counts as on, and the chain refuses the value
        assert on({**base, "rail_paint": value}) == [*on(base), "rail_paint"], value
        with pytest.raises(ValueError, match="rail_paint.*true or an object"):
            build_scene.step_options({"rail_paint": value}, "rail_paint", build_scene.RAIL_PAINT_OPTIONS)
    assert on({"rail_paint": True}) == ["rail_paint"], "it needs none of the other steps"
    # every option is a keyword of the painter
    import inspect

    keywords = inspect.signature(railpaint.paint_area).parameters
    assert all(keywords[name].kind is inspect.Parameter.KEYWORD_ONLY for name in build_scene.RAIL_PAINT_OPTIONS)
    assert set(keywords) - set(build_scene.RAIL_PAINT_OPTIONS) == {"cfg", "rgb", "grid", "plans", "valid", "raw", "in_place"}
    assert tuple(railpaint.OPTIONS) == build_scene.RAIL_PAINT_OPTIONS, "the names the script allows are the painter's"
    # the painter and the check of its options are the rail paint's alone: a change of the module, or a new option's
    # name, asks no other step again (each of the others is minutes of work)
    for step in CHAIN:
        code = build_scene.step_code(step)
        assert "railpaint" not in code["modules"], step
        assert not {"RAIL_PAINT_OPTIONS", "rail_paint_options", "_rail_paint_step"} & set(code["script"]), step
    code = build_scene.step_code("rail_paint")
    assert "railpaint" in code["modules"] and {"RAIL_PAINT_OPTIONS", "rail_paint_options", "_rail_paint_step"} <= set(code["script"])
    from pixelmedia import projection

    assert "rail_paint" in projection.config_keys()


def test_off_the_rail_paint_is_not_imported_by_the_chain_reads_nothing_and_is_in_no_key(photo_chain, monkeypatch, tmp_path):
    # by the chain (area_photo): a build of cached steps reads every step's code for its keys before it starts,
    # on or off, and imports the modules to read what runs (build_scene.code_snapshot); it reads no data for that
    cfg, _ = _everything(monkeypatch, photo_chain)
    _rails(tmp_path, cfg["name"], photo_chain.grid, [(1, TRACK)])
    _, with_it, _ = _go(photo_chain, {**cfg, "rail_paint": True})
    del photo_chain[:]
    # now without the key: the module cannot be imported and the area has no rail file, and nothing minds
    (tmp_path / f"{cfg['name']}_rail.geojson").unlink()
    monkeypatch.setitem(sys.modules, "pixelmedia.railpaint", None)
    monkeypatch.setattr(build_scene, "_rail_paint_step", lambda *a, **k: pytest.fail("the step is off"))
    rgb, qa, _ = _go(photo_chain, cfg)
    assert qa["photo_steps"]["on"] == CHAIN and "rail_paint" not in qa and "rail_paint" not in qa["photo_keys"]
    assert photo_chain == [], "the steps before it were not asked again: their keys are the ones of the build with it"
    assert {s: qa["photo_keys"][s] for s in CHAIN} == {s: with_it["photo_keys"][s] for s in CHAIN}
    assert qa["photo_key"] == qa["photo_keys"]["water_paint"] != with_it["photo_key"] == with_it["photo_keys"]["rail_paint"]
    # false is absent
    again, qa_false, _ = _go(photo_chain, {**cfg, "rail_paint": False})
    assert qa_false["photo_keys"] == qa["photo_keys"] and np.array_equal(again, rgb) and photo_chain == []
    # and no file of its own: the photos kept are those of the four slow steps
    assert sorted(p.name for p in (tmp_path / "processed").iterdir()) == [
        "t_photo_chain_cache_landcover_px.npz", "t_photo_chain_cache_photo_lawns.npz",
        "t_photo_chain_cache_photo_shadows.npz", "t_photo_chain_cache_photo_true_ortho.npz",
        "t_photo_chain_cache_photo_water_paint.npz"]


def test_the_tracks_are_painted_last_on_the_photo_the_other_steps_left(photo_chain, monkeypatch, tmp_path):
    grid = photo_chain.grid
    cfg, _ = _everything(monkeypatch, photo_chain)
    before, _, _ = _go(photo_chain, cfg)
    del photo_chain[:]
    _rails(tmp_path, cfg["name"], grid, [(1, TRACK)])
    said = []
    rgb, qa, made = _go(photo_chain, {**cfg, "rail_paint": True}, log=said.append)
    assert photo_chain == [] and qa["photo_steps"]["on"] == WITH_RAIL and qa["photo_steps"]["from_cache"] == CHAIN
    assert list(qa["photo_steps"]["seconds"]) == ["rail_paint"] and any("rail paint" in line for line in said)
    report = qa["rail_paint"]
    assert report["tracks"] == {"rail": 1} and report["pixels"] == int((rgb != before).any(axis=2).sum()) > 5000
    assert report["bridge_tags"] == {"rail": False, "streets": False} and report["gauge_m"] == railpaint.GAUGE_M
    assert report["length_m"]["bed"] == pytest.approx(shapely.LineString(np.column_stack(grid.px_to_local(
        [TRACK[0][0], TRACK[1][0]], [TRACK[0][1], TRACK[1][1]]))).length, abs=0.1)
    # the rails are where the file's line is, on both sides of it, and the sleepers between them
    for side in (-1, 1):
        for at in (0.2, 0.5, 0.8):
            assert tuple(rgb[_on_rail(grid, *TRACK, at=at, side=side)]) == railpaint.RAIL_RGB, (side, at)
    middle = [tuple(rgb[_on_rail(grid, *TRACK, at=at, side=0)]) for at in np.linspace(0.3, 0.7, 400)]
    assert set(middle) == {railpaint.SLEEPER_RGB, railpaint.BED_RGB}
    # everything else is the other steps' photo, the water paint's mark among it
    far = np.ones(grid.shape, bool)
    far[railpaint_reach(grid, TRACK)] = False
    assert np.array_equal(rgb[far], before[far]) and (rgb[4:12, 4:12] == stand.PAINT_RGB).all()
    # what the chain made beside the photo is what it made without the tracks
    assert set(made) == {"filled", "unseen_roof", "surface", "strips", "model", "suns", "water", "water_bodies"}
    # the same again: the tracks are painted anew on the water paint's photo (it is the last one kept), the same
    del photo_chain[:]
    again, again_qa, _ = _go(photo_chain, {**cfg, "rail_paint": True})
    assert np.array_equal(again, rgb) and photo_chain == [] and again_qa["photo_keys"] == qa["photo_keys"]
    assert again_qa["rail_paint"] == report


def railpaint_reach(grid, track):
    """The photo's pixels within the bed's reach of a track given in pixels: a boolean raster."""
    e, n = grid.px_to_local([track[0][0], track[1][0]], [track[0][1], track[1][1]])
    line = shapely.LineString(np.column_stack([e, n]))
    pe, pn = grid.centers_local()
    return shapely.dwithin(shapely.points(pe, pn), line, railpaint.BED_HALF_M + 0.3)


def test_no_track_is_painted_on_a_buildings_plan(photo_chain, monkeypatch, tmp_path):
    grid = photo_chain.grid
    cfg, _ = _everything(monkeypatch, photo_chain)
    before, _, _ = _go(photo_chain, cfg)
    # through the first of the chain's plans (pixels [100, 300) x [100, 200)); the second ([400, 500) x [60, 140))
    # lies in the bed's reach
    across = ((80, 150), (700, 150))
    _rails(tmp_path, cfg["name"], grid, [(1, across)])
    rgb, qa, _ = _go(photo_chain, {**cfg, "rail_paint": True})
    assert qa["rail_paint"]["plans"] == 2
    assert np.array_equal(rgb[100:200, 100:300], before[100:200, 100:300])
    assert np.array_equal(rgb[60:140, 400:500], before[60:140, 400:500])
    assert not np.array_equal(rgb[100:200, 310:390], before[100:200, 310:390]), "between the two the track is painted"
    assert tuple(rgb[_on_rail(grid, *across, at=0.9)]) == railpaint.RAIL_RGB  # at column 638, beyond both
    assert tuple(rgb[_on_rail(grid, *across, at=0.1)]) != railpaint.RAIL_RGB  # at column 142, on the plan
    # the plans are the ones the chain was handed: other plans, another key and another picture
    moved = [affinity.translate(p, 60.0, 0.0) for p in _plans(grid)]
    other, other_qa, _ = _go(photo_chain, {**cfg, "rail_paint": True}, plans=moved)
    assert other_qa["photo_keys"]["rail_paint"] != qa["photo_keys"]["rail_paint"]
    assert tuple(other[_on_rail(grid, *across, at=0.1)]) == railpaint.RAIL_RGB  # column 142: no plan here now


def test_no_track_is_painted_where_the_photo_holds_no_picture(photo_chain, monkeypatch, tmp_path):
    from pixelmedia import phototone

    grid = photo_chain.grid
    cfg, _ = _everything(monkeypatch, photo_chain)
    before, _, _ = _go(photo_chain, cfg)
    _rails(tmp_path, cfg["name"], grid, [(1, TRACK)])
    whole, _, _ = _go(photo_chain, {**cfg, "rail_paint": True})
    assert not np.array_equal(whole[:, :256], before[:, :256])

    def tile_mask(of):  # the photo's westernmost tiles were never fetched
        mask = np.ones(of.shape, bool)
        mask[:, :256] = False
        return mask

    monkeypatch.setattr(phototone, "tile_mask", tile_mask)
    del photo_chain[:]
    rgb, qa, _ = _go(photo_chain, {**cfg, "rail_paint": True})  # the rail paint alone runs again: its photo is not kept
    assert photo_chain == [] and np.array_equal(rgb[:, :256], before[:, :256])
    assert np.array_equal(rgb[:, 256:], whole[:, 256:]) and qa["rail_paint"]["pixels"] < int((whole != before).any(axis=2).sum())
    assert tuple(rgb[_on_rail(grid, *TRACK, at=0.6)]) == railpaint.RAIL_RGB
    assert tuple(rgb[_on_rail(grid, *TRACK, at=0.2)]) != railpaint.RAIL_RGB  # at column 172: no picture there


@pytest.mark.parametrize("change", ["another track", "streets", "rail tags", "street tags", "an option", "the offset"])
def test_the_rail_paints_key_follows_what_it_reads_and_no_other_steps_key_does(photo_chain, monkeypatch, tmp_path, change):
    grid = photo_chain.grid
    cfg, _ = _everything(monkeypatch, photo_chain)
    cfg = {**cfg, "rail_paint": True}
    if change == "streets":
        # the lawn step reads the streets file too (it always did, and its key and those after it follow): without
        # the lawns the rail paint is the file's one reader in the chain
        cfg = {**cfg, "lawn_correct": None}
    steps = build_scene.photo_steps_on(cfg)
    name = cfg["name"]
    _rails(tmp_path, name, grid, [(1, TRACK)])
    first, before, _ = _go(photo_chain, cfg)
    del photo_chain[:]
    road = (11, [(400, 20), (400, 500)])
    if change == "another track":
        _rails(tmp_path, name, grid, [(1, TRACK), (2, ((30, 60), (740, 60)))])
    elif change == "streets":  # a road across the track: a level crossing
        _lines_file(tmp_path / f"{name}_streets.geojson", grid, [road], "highway", "residential")
    elif change == "rail tags":  # the reply says nothing new of the way (no bridge, no tunnel): the key follows the file
        (tmp_path / f"{name}_rail_overpass.json").write_text(json.dumps({"elements": [{"type": "way", "id": 1, "tags": {}}]}))
    elif change == "street tags":
        (tmp_path / f"{name}_streets_overpass.json").write_text(json.dumps({"elements": []}))
    elif change == "an option":
        cfg = {**cfg, "rail_paint": {"bed": [150, 140, 130]}}
    rgb, after, _ = _go(photo_chain, cfg) if change != "the offset" else (None, None, None)
    if change == "the offset":
        # where the lines lie is the area's doing (AREA_KEYS): every step asks again, the rail paint among them
        rgb, after, _ = _go(photo_chain, {**cfg, "wgs84_to_nad83_m": [0.4, -1.02]})
        assert [s for s in WITH_RAIL if after["photo_keys"][s] != before["photo_keys"][s]] == WITH_RAIL
        assert tuple(rgb[_on_rail(grid, *TRACK)]) != tuple(first[_on_rail(grid, *TRACK)]) or not np.array_equal(rgb, first)
        return
    changed = [s for s in steps if after["photo_keys"][s] != before["photo_keys"][s]]
    assert after["photo_key"] == after["photo_keys"]["rail_paint"]
    assert changed == ["rail_paint"], change
    assert photo_chain == [], "no other step ran again"
    assert after["photo_steps"]["from_cache"] == steps[:-1]
    same_picture = change in ("rail tags", "street tags")
    assert np.array_equal(rgb, first) == same_picture, change
    if change == "streets":  # 10 m of roadway, crossed at 86 degrees: the rails alone in it
        assert 10.0 <= after["rail_paint"]["length_m"]["roadway"] < 10.2 and before["rail_paint"]["length_m"]["roadway"] == 0.0
        assert after["rail_paint"]["bridge_tags"] == {"rail": False, "streets": False}
    if change == "an option":
        assert after["rail_paint"]["bed"] == [150, 140, 130]


@pytest.mark.parametrize("value, error, said", [
    (True, FileNotFoundError, "rail_paint.*t_photo_chain_rail.geojson"),
    ({"gauge": 2.0}, ValueError, "rail_paint.*gauge"),
    (3, ValueError, "rail_paint.*true or an object"),
    ("on", ValueError, "rail_paint.*true or an object"),
    (0, ValueError, "rail_paint.*true or an object"),  # 0 is no false here: a switch is absent, false, true or an object
    # a wrong value, by the option's name
    ({"gauge_m": "wide"}, ValueError, 'rail_paint.*"gauge_m" must be a number'),
    ({"pitch_m": None}, ValueError, 'rail_paint.*"pitch_m" must be a number'),
    ({"bed": "grey"}, ValueError, 'rail_paint.*"bed" must be a colour'),
    ({"gauge_m": 0.2}, ValueError, 'rail_paint.*"gauge_m".*must be more than "rail_m"'),
])
def test_a_rail_paint_that_cannot_act_stops_the_build_before_any_step_runs(photo_chain, monkeypatch, tmp_path, value,
                                                                           error, said):
    cfg, _ = _everything(monkeypatch, photo_chain)
    if error is not FileNotFoundError:
        _rails(tmp_path, cfg["name"], photo_chain.grid, [(1, TRACK)])
    with pytest.raises(error, match=said):
        _go(photo_chain, {**cfg, "rail_paint": value})
    assert photo_chain == [], "before the minutes of work, not after them"


@pytest.mark.parametrize("name", ["rail.geojson", "streets.geojson", "rail_overpass.json", "streets_overpass.json"])
def test_a_file_of_the_rail_paint_that_cannot_be_read_stops_the_build_before_any_step_runs(photo_chain, monkeypatch,
                                                                                           tmp_path, name):
    cfg, _ = _everything(monkeypatch, photo_chain)
    _rails(tmp_path, cfg["name"], photo_chain.grid, [(1, TRACK)])
    (tmp_path / f"{cfg['name']}_{name}").write_text("<html>not what was fetched</html>")
    with pytest.raises(ValueError, match=f"{cfg['name']}_{name}"):
        _go(photo_chain, {**cfg, "rail_paint": True})
    assert photo_chain == [], "before the minutes of work, not after them"


def test_sizes_the_grounds_median_filter_would_take_out_stop_the_build_before_any_step_runs(photo_chain, monkeypatch,
                                                                                           tmp_path):
    """The ground's median filter follows the last photo step. Rails and
    sleepers are as wide as three pixels of Media's photo because its
    filter of 5 px takes out what is narrower; with a wider filter the
    same sizes would be painted, counted in the report, and gone from the
    texture."""
    grid = photo_chain.grid
    cfg, _ = _everything(monkeypatch, photo_chain)
    _rails(tmp_path, cfg["name"], grid, [(1, TRACK)])
    least = 5 * grid.pixel_m  # what a filter of 9 px leaves
    assert railpaint.RAIL_M < least
    with pytest.raises(ValueError, match='"rail_paint": "rail_m" is 0.7 m, and the ground\'s median filter of 9 px'):
        _go(photo_chain, {**cfg, "rail_paint": True, "ground_filter": {"median_px": 9}})
    assert photo_chain == [], "before the minutes of work, not after them"
    # sizes that pass that filter are painted
    wide = {"rail_m": least + 0.01, "sleeper_m": least + 0.01, "gauge_m": 2 * least + 0.1, "tram_gauge_m": 2 * least + 0.1,
            "pitch_m": 2 * least + 0.1}
    rgb, qa, _ = _go(photo_chain, {**cfg, "rail_paint": wide, "ground_filter": {"median_px": 9}})
    assert qa["rail_paint"]["rail_m"] == pytest.approx(least + 0.01) and qa["rail_paint"]["pixels"] > 5000
    # and without a filter any size is
    del photo_chain[:]
    rgb, qa, _ = _go(photo_chain, {**cfg, "rail_paint": {"rail_m": 0.3, "sleeper_m": 0.3}})
    assert qa["rail_paint"]["rail_m"] == 0.3 and photo_chain == []


# ------------------------------------------------------------ a whole build


def test_a_whole_build_writes_the_tracks_into_the_texture_and_keeps_them_off_the_roofs(site):
    bs, grid = site.bs, site.grid
    # a track across the photo, through the shed's block (pixels [350, 450) x [300, 400)) and the tan one. The
    # file is there from the start: the roofs and the trees read it too (no building, no tree on a track), so a
    # build with another rail file shapes the roofs again, with or without the paint
    track = ((10, 340), (500, 370))
    _rails(site.raw, "t_glue", grid, [(1, track)])
    plain, plain_scene = site.build()
    texture = site.processed / "t_glue_ground.jpg"
    without = texture.read_bytes()
    files = sorted(p.name for p in site.processed.iterdir())
    del site.calls[:]
    qa, scene = site.build({**CFG, "rail_paint": True})
    assert site.calls == [], "the other steps' photos are the cached ones"
    assert qa["photo_steps"]["on"][-1] == "rail_paint" and qa["rail_paint"]["tracks"] == {"rail": 1}
    assert sorted(p.name for p in site.processed.iterdir()) == files, "the rail paint keeps no photo of its own"
    # the texture is the photo of the steps before with the tracks painted in, off the plans the chain was handed
    plans = [shapely.from_wkb(bytes.fromhex(p)) for p in site.seen["true_ortho"][0]]
    painted, report = railpaint.paint_area({**CFG, "rail_paint": True}, site.final(), grid, plans=plans,
                                           valid=np.ones(grid.shape, bool), raw=site.raw)
    assert report["pixels"] == qa["rail_paint"]["pixels"] > 5000 and qa["rail_paint"]["plans"] >= 1
    assert texture.read_bytes() == _texture_bytes(bs, painted) != without
    # the rails are in the file, after the median filter and the JPEG: dark where the line's rail is
    from PIL import Image

    import io

    drawn = np.asarray(Image.open(texture).convert("RGB")).astype(int)
    was = np.asarray(Image.open(io.BytesIO(without)).convert("RGB")).astype(int)
    row, col = _on_rail(grid, *track, at=0.5)
    assert np.abs(drawn[row, col] - railpaint.RAIL_RGB).max() <= 12 < np.abs(was[row, col] - railpaint.RAIL_RGB).max()
    # the buildings wear their own photo: no colour of the scene changed, and no plan's pixels
    assert scene["buildings"] == plain_scene["buildings"] and scene["trees"] == plain_scene["trees"]
    assert np.array_equal(painted[300:400, 350:450], site.final()[300:400, 350:450])
    # the same again: nothing is computed but the paint, and the texture file is kept
    written = texture.stat().st_mtime_ns
    again, _ = site.build({**CFG, "rail_paint": True})
    assert site.calls == [] and texture.stat().st_mtime_ns == written and again["ground_key"] == qa["ground_key"]
    # another colour for the bed: the texture is written again, and no other step runs
    other, _ = site.build({**CFG, "rail_paint": {"bed": [150, 140, 130]}})
    assert site.calls == [] and other["ground_key"] != qa["ground_key"] and texture.stat().st_mtime_ns != written
    assert {k: v for k, v in other["photo_keys"].items() if k != "rail_paint"} == {
        k: v for k, v in qa["photo_keys"].items() if k != "rail_paint"}
    assert other["rail_paint"]["bed"] == [150, 140, 130] and other["roofs_key"] == qa["roofs_key"]
    # without the key the build is the one of before, to the byte
    back, back_scene = site.build()
    assert texture.read_bytes() == without and back_scene == plain_scene and "rail_paint" not in back
    assert back["photo_keys"] == plain["photo_keys"] and back["ground_key"] == plain["ground_key"]


def test_render_tiles_cut_their_textures_from_the_photo_with_the_tracks(site, monkeypatch):
    # the layout with render tiles has one whole-area photo too: every tile's texture is cut from it, tracks and all.
    # Where the renderer will look for a point of the rail (the scene's own map from local meters to the texture)
    # the tile's texture is rail-dark, and it was not before
    from PIL import Image

    grid = site.grid
    track = ((10, 340), (500, 370))
    _rails(site.raw, "t_glue", grid, [(1, track)])
    monkeypatch.setattr(site.bs, "TILE_REACH_M", 20.0)  # small textures, as in the tests of the tiled layout
    row, col = _on_rail(grid, *track, at=0.45)
    e, n = grid.px_to_local(col + 0.5, row + 0.5)

    def at_the_rail(cfg):
        site.build(cfg, tiled=True)
        found = []
        for entry in json.loads((site.processed / "t_glue_tiles.json").read_text()):
            scene = json.loads((site.processed.parent / entry["scene"].replace("data/processed", "processed")).read_text())
            e0, n0, e1, n1 = scene["ground"]["extent_m"]
            if not (e0 < e < e1 and n0 < n < n1):
                continue
            terms = np.array([e, n, 1.0, e * e, e * n, n * n])
            u, v = float(terms @ scene["ground"]["uv_poly"]["u"]), float(terms @ scene["ground"]["uv_poly"]["v"])
            with Image.open(site.processed / "t_glue" / "tiles" / f"{entry['tile']}_ground.jpg") as im:
                found.append(np.asarray(im.convert("RGB")).astype(int)[int((1.0 - v) * im.height), int(u * im.width)])
        return found

    tiled = {**CFG, "render_tile_frames": 1}
    plain = at_the_rail(tiled)
    painted = at_the_rail({**tiled, "rail_paint": True})
    assert len(painted) == len(plain) >= 1
    assert all(np.abs(px - railpaint.RAIL_RGB).max() <= 12 for px in painted)
    assert all(np.abs(px - railpaint.RAIL_RGB).max() > 40 for px in plain)
