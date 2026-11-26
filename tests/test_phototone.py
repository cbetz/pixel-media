"""The aerial photo's tone (pixelmedia.phototone): a dark, bluish winter
photo becomes neutral and mid-bright, with parameters measured on the image
handed in through the land cover. Synthetic photos; the last tests read
Media's real data and skip without it."""

import json

import numpy as np
import pytest

from pixelmedia import landcover as lc
from pixelmedia import phototone as pt

# What the camera did to the scene in the synthetic photo: a floor per
# channel (haze: most in blue) and a gain per channel (a green cast).
# Media's photo has floors of about 21 / 27 / 40.
FLOOR = np.array([20.0, 26.0, 40.0])
GAIN = np.array([0.80, 0.84, 0.78])
ASPHALT = 125.0  # sunlit asphalt, on the scene's own neutral scale
SHADE = 0.33  # what is left of the light in a building's shadow


def _camera(scene):
    return np.clip(np.rint(FLOOR + GAIN * scene), 0, 255).astype(np.uint8)


def _photo(shadow_share=0.5, seed=0, white_roofs=True, concrete=False):
    """(rgb, classes, scene): a 300 x 800 px photo. Bands, left to right:
    road (asphalt, the top `shadow_share` of it in shade), drives, roofs
    (dark shingles to white membranes), lawn, woods. `scene` is the true
    picture on a neutral scale, before the camera's floor and gains."""
    rng = np.random.default_rng(seed)
    h, w = 300, 800
    classes = np.empty((h, w), np.uint8)
    scene = np.empty((h, w, 3))
    light = np.ones((h, w))
    light[: int(h * shadow_share)] = SHADE

    def grey(level, spread):
        return np.repeat((level + rng.normal(0, spread, (h, 160)))[..., None], 3, axis=2)

    # roads: asphalt; with `concrete`, a warm bright sidewalk strip as well
    classes[:, :160] = lc.ROADS
    scene[:, :160] = grey(ASPHALT, 9.0)
    if concrete:
        scene[:, 120:160] = np.array([205.0, 198.0, 180.0]) + rng.normal(0, 4.0, (h, 40, 1))
    classes[:, 160:320] = lc.OTHER_IMPERVIOUS
    scene[:, 160:320] = grey(110.0, 14.0)
    classes[:, 320:480] = lc.STRUCTURES
    roofs = np.linspace(45.0, 250.0 if white_roofs else 170.0, 160)[None, :] + rng.normal(0, 3.0, (h, 160))
    scene[:, 320:480] = np.repeat(roofs[..., None], 3, axis=2)
    classes[:, 480:640] = lc.LOW_VEGETATION
    scene[:, 480:640] = np.array([128.0, 118.0, 92.0]) + rng.normal(0, 7.0, (h, 160, 1))
    classes[:, 640:] = lc.TREE_CANOPY
    scene[:, 640:] = np.array([98.0, 84.0, 70.0]) + rng.normal(0, 10.0, (h, 160, 1))
    scene = np.clip(scene, 0, 255)
    lit = scene * light[..., None]
    lit[:, 320:480] = scene[:, 320:480]  # roofs stand in the sun
    return _camera(lit), classes, lit


def _toned(rgb, classes, **kw):
    params = pt.fit(pt.measure(rgb, classes, step=1), **kw)
    return pt.apply(rgb, params), params


def _median(rgb, mask):
    return np.median(rgb[mask].astype(float), axis=0)


def test_pavement_and_roofs_come_out_grey_at_every_brightness():
    rgb, classes, _ = _photo()
    before = _median(rgb, classes == lc.ROADS)
    assert before[2] - before[0] > 8, "the synthetic photo is blue to begin with"
    out, _ = _toned(rgb, classes)
    shade = np.zeros(classes.shape, bool)
    shade[:150] = True
    for name, mask in (("sunlit road", (classes == lc.ROADS) & ~shade), ("road in shade", (classes == lc.ROADS) & shade),
                       ("drives", classes == lc.OTHER_IMPERVIOUS), ("roofs", classes == lc.STRUCTURES)):
        m = _median(out, mask)
        assert np.ptp(m) <= 2.5, (name, m)


def test_sunlit_pavement_reaches_the_target_with_or_without_shadows():
    # The same street, half in shade or with the shadows lifted by an earlier
    # step: the exposure must come out the same, although the road class's
    # median moves by a third
    results = {}
    for share in (0.5, 0.0):
        rgb, classes, _ = _photo(shadow_share=share)
        out, params = _toned(rgb, classes)
        sunlit = classes == lc.ROADS
        sunlit[: int(300 * share)] = False
        results[share] = (params["pavement_level"], _median(out, sunlit), np.median(rgb[classes == lc.ROADS]))
    (level_a, tone_a, raw_a), (level_b, tone_b, raw_b) = results[0.5], results[0.0]
    assert raw_b > raw_a * 1.25, "the class median does depend on the shadows"
    assert abs(level_a - level_b) <= 0.02 * level_b, (level_a, level_b)
    target = pt.TONE_DEFAULTS["pavement"]
    assert np.all(np.abs(tone_a - target) <= 3) and np.all(np.abs(tone_b - target) <= 3), (tone_a, tone_b)


def test_upper_mode_is_the_sunlit_mode_not_the_median():
    v = np.arange(256)
    sun = np.exp(-0.5 * ((v - 125) / 9.0) ** 2)
    shade = np.exp(-0.5 * ((v - 55) / 5.0) ** 2)
    concrete = np.exp(-0.5 * ((v - 200) / 9.0) ** 2)
    for weight in (0.0, 0.5, 1.5):  # no shade, half as much shade as sun, more shade than sun
        hist = np.rint(10000 * (sun + weight * shade * 9.0 / 5.0)).astype(np.int64)
        assert abs(pt.upper_mode(hist) - 125) < 2, weight
    # a third as much sunlit concrete as asphalt is not the pavement level
    hist = np.rint(10000 * (sun + 0.33 * concrete + shade)).astype(np.int64)
    assert abs(pt.upper_mode(hist) - 125) < 2
    found = pt.modes(hist)
    assert [round(value / 5) * 5 for value, _ in found] == [55, 125, 200]
    assert sum(share for _, share in found) == pytest.approx(1.0)
    assert np.isnan(pt.upper_mode(np.zeros(256, np.int64))) and pt.modes(np.zeros(256, np.int64)) == []


def test_white_roofs_keep_their_detail():
    rgb, classes, _ = _photo()
    out, params = _toned(rgb, classes)
    lut = np.array(params["lut"])
    assert (np.diff(lut.astype(int), axis=1) >= 0).all(), "each channel's table rises"
    assert (out == 255).mean() <= (rgb == 255).mean() + 1e-4, "nothing new is clipped"
    roofs = out[:, 320:480].astype(float).mean(axis=(0, 2))  # dark to white, left to right
    assert roofs[-1] < 252
    assert (np.diff(roofs[80:]) > 0).mean() > 0.9, "bright roofs still differ from one another"
    assert params["white_level"] <= 255 and params["targets"]["white"] == pt.TONE_DEFAULTS["white"]


def test_the_brightest_channel_sets_the_white_level():
    # No channel may clip. The white level is the brightest 0.01 % of whichever channel is brightest after
    # neutralising, not of one fixed channel: here nothing is brighter than a mid-grey roof in red, and a
    # strip of pale blue-green (a pool cover, a painted court) is far brighter in green and blue
    rgb, classes, _ = _photo(white_roofs=False)
    strip = np.zeros(classes.shape, bool)
    strip[100:200, 500:620] = True
    ramp = np.linspace(190.0, 250.0, 120)[None, :].repeat(100, axis=0)  # darker to lighter, left to right
    rgb[strip] = _camera(np.stack([np.full_like(ramp, 100.0), ramp, ramp], axis=2)).reshape(-1, 3)
    assert rgb[..., 0].max() < 175 and rgb[strip][:, 1].max() > 230 and rgb[strip][:, 2].max() > 230
    out, params = _toned(rgb, classes)
    assert params["levels_from"]["white_level"] == "measured" and params["white_level"] >= 225, params["white_level"]
    assert (out == 255).mean() <= (rgb == 255).mean() + 1e-4, "nothing new is clipped"
    after = out[100:200, 500:620].astype(float).mean(axis=0)  # the strip's columns, per channel
    for c in (1, 2):
        assert after[-1, c] < 252, "the lightest end stays under white"
        assert after[-1, c] - after[0, c] > 30, "the strip keeps its ramp (60 levels wide in the scene)"
        assert (np.diff(after[:, c]) >= 0).mean() > 0.9
    # a level fixed by the config is used as it is
    fixed = pt.fit(pt.measure(rgb, classes, step=1), white_level=200.0)
    assert fixed["white_level"] == 200.0 and fixed["levels_from"]["white_level"] == "config"


def test_warm_concrete_does_not_tint_white_roofs():
    # Pavement brighter than asphalt is concrete, which is warm. Taking it
    # for grey made Media's white roofs lavender: above the asphalt level
    # only roofs are the grey reference
    rgb, classes, _ = _photo(concrete=True)
    out, params = _toned(rgb, classes)
    white = (classes == lc.STRUCTURES) & (rgb.astype(int).sum(axis=2) > 3 * 150)
    assert np.ptp(_median(out, white)) <= 2.5
    concrete = np.zeros(classes.shape, bool)
    concrete[150:, 120:160] = True
    m = _median(out, concrete)
    assert m[0] - m[2] > 10, "the concrete stays warm"
    assert params["neutral"]["pavement_and_roofs_up_to"] == params["pavement_level"]
    assert abs(params["pavement_level"] - (FLOOR + GAIN * ASPHALT) @ np.array(pt.LUMA)) < 4, "asphalt, not concrete"
    sunlit_asphalt = np.zeros(classes.shape, bool)
    sunlit_asphalt[150:, :120] = True
    assert np.all(np.abs(_median(out, sunlit_asphalt) - pt.TONE_DEFAULTS["pavement"]) <= 3)


def test_shadows_are_lifted_and_the_floor_and_ceiling_are_met():
    rgb, classes, _ = _photo()
    measured = pt.measure(rgb, classes, step=1)
    flat = pt.fit(measured, shadow_gamma=1.0)
    lifted = pt.fit(measured, shadow_gamma=0.6)
    dark = int(round((flat["black_level"] + flat["pavement_level"]) / 2))
    assert np.array(lifted["lut"])[1][dark] > np.array(flat["lut"])[1][dark] + 5
    curve = pt.tone_curve(24.0, 130.0, 232.0, black=22.0, pavement=138.0, white=245.0, shadow_gamma=0.7)
    assert curve[24] == pytest.approx(22.0, abs=0.5) and curve[130] == pytest.approx(138.0, abs=0.5)
    assert curve[232] == pytest.approx(245.0, abs=0.5) and curve[255] == pytest.approx(255.0, abs=0.5)
    assert (np.diff(curve) >= 0).all()
    with pytest.raises(ValueError):
        pt.tone_curve(130.0, 24.0, 232.0, black=22.0, pavement=138.0, white=245.0, shadow_gamma=0.7)


def test_a_window_gets_the_whole_photos_values():
    rgb, classes, _ = _photo()
    params = pt.fit(pt.measure(rgb, classes, step=1), saturation=1.2)
    whole = pt.apply(rgb, params)
    for rows, cols in ((slice(0, 40), slice(0, 50)), (slice(123, 300), slice(317, 641)), (slice(299, 300), slice(799, 800))):
        assert np.array_equal(pt.apply(np.ascontiguousarray(rgb[rows, cols]), params), whole[rows, cols])
    assert np.array_equal(pt.apply(rgb, params), whole), "deterministic"
    assert np.array_equal(pt.apply(rgb, json.loads(json.dumps(params))), whole), "the parameters survive JSON"


def test_saturation_scales_color_and_leaves_grey_alone():
    px = np.array([[[120, 120, 120], [150, 100, 80], [60, 90, 70]]], np.uint8)
    identity = {"lut": [list(range(256))] * 3, "saturation": 1.0}
    assert np.array_equal(pt.apply(px, identity), px)
    more = pt.apply(px, {**identity, "saturation": 1.5})
    assert np.array_equal(more[0, 0], px[0, 0])
    assert np.ptp(more[0, 1].astype(int)) > np.ptp(px[0, 1].astype(int))
    assert abs(float(pt.luma(more[0, 1])) - float(pt.luma(px[0, 1]))) <= 1.0, "brightness is kept"
    less = pt.apply(px, {**identity, "saturation": 0.0})
    assert np.ptp(less[0, 1].astype(int)) == 0


def test_mask_and_in_place():
    rgb, classes, _ = _photo()
    params = pt.fit(pt.measure(rgb, classes, step=1))
    mask = np.zeros(classes.shape, bool)
    mask[:, :400] = True
    out = pt.apply(rgb, params, mask=mask)
    assert np.array_equal(out[:, 400:], rgb[:, 400:]) and not np.array_equal(out[:, :400], rgb[:, :400])
    work = rgb.copy()
    assert pt.apply(work, params, out=work) is work
    assert np.array_equal(work, pt.apply(rgb, params))
    with pytest.raises(ValueError):
        pt.apply(rgb.astype(np.float32), params)


def test_pixels_without_a_picture_are_not_measured():
    rgb, classes, _ = _photo()
    grey = rgb.copy()
    valid = np.ones(classes.shape, bool)
    valid[200:] = False
    grey[200:] = 128  # a clipped mosaic's fill, over every class
    a = pt.measure(grey, classes, valid, step=1)
    b = pt.measure(np.ascontiguousarray(rgb[:200]), np.ascontiguousarray(classes[:200]), step=1)
    assert a["n"] == b["n"] and np.array_equal(a["class_rgb"], b["class_rgb"])
    assert pt.class_medians(a) == pt.class_medians(b)
    with pytest.raises(ValueError):
        pt.measure(rgb, classes[:10])


def test_levels_can_be_fixed_by_config():
    rgb, classes, _ = _photo()
    measured = pt.measure(rgb, classes, step=1)
    free = pt.fit(measured)
    fixed = pt.fit(measured, pavement_level=100.0, black_level=30.0, white_level=240.0, pavement=150.0)
    assert free["levels_from"] == {"pavement_level": "measured", "black_level": "measured", "white_level": "measured"}
    assert fixed["levels_from"] == {"pavement_level": "config", "black_level": "config", "white_level": "config"}
    assert (fixed["pavement_level"], fixed["black_level"], fixed["white_level"]) == (100.0, 30.0, 240.0)
    assert fixed["targets"]["pavement"] == 150.0


def test_tone_config_is_off_unless_set():
    assert pt.tone_config({}) is None and pt.tone_config({"photo_tone": False}) is None
    assert pt.tone_config({"photo_tone": {"enabled": False, "pavement": 150}}) is None
    assert pt.tone_config({"photo_tone": True}) == pt.TONE_DEFAULTS
    assert pt.tone_config({"photo_tone": "landcover"}) == pt.TONE_DEFAULTS
    got = pt.tone_config({"photo_tone": {"pavement": 150, "pavement_level": 120}})
    assert got["pavement"] == 150 and got["pavement_level"] == 120 and got["black"] == pt.TONE_DEFAULTS["black"]
    with pytest.raises(ValueError, match="gamma"):
        pt.tone_config({"photo_tone": {"gamma": 0.7}})
    rgb, classes, _ = _photo()
    same, qa = pt.tone_photo({"name": "nowhere"}, rgb, None, classes)
    assert same is rgb and qa == {}


def test_tone_photo_reports_what_it_measured():
    rgb, classes, _ = _photo()
    valid = np.ones(classes.shape, bool)
    out, qa = pt.tone_photo({"name": "nowhere", "photo_tone": {"step": 1, "saturation": 1.1}}, rgb, None, classes,
                            valid=valid)
    assert out is not rgb and out.shape == rgb.shape
    assert "lut" not in qa["photo_tone"] and qa["photo_tone"]["saturation"] == 1.1
    after = qa["photo_tone_class_medians"]["after"][lc.STRUCTURES]["rgb"]
    assert np.ptp(after) <= 2.5
    json.dumps(qa)  # the QA goes into the scene's QA file


def test_a_window_toned_with_the_whole_photos_parameters_matches_it():
    rgb, classes, _ = _photo()
    cfg = {"name": "nowhere", "photo_tone": {"step": 1}}
    valid = np.ones(classes.shape, bool)
    assert pt.tone_params({"name": "nowhere"}, rgb, None, classes, valid) is None
    params = pt.tone_params(cfg, rgb, None, classes, valid)
    assert np.array(params["lut"]).shape == (3, 256)
    whole, _ = pt.tone_photo(cfg, rgb, None, classes, valid=valid)
    rows, cols = slice(0, 150), slice(0, 330)  # the shaded half: its own measurement would differ
    part, qa = pt.tone_photo(cfg, np.ascontiguousarray(rgb[rows, cols]), None, np.ascontiguousarray(classes[rows, cols]),
                             valid=valid[rows, cols], params=params)
    assert np.array_equal(part, whole[rows, cols])
    assert qa["photo_tone"]["pavement_level"] == params["pavement_level"]
    own, _ = pt.tone_photo(cfg, np.ascontiguousarray(rgb[rows, cols]), None, np.ascontiguousarray(classes[rows, cols]),
                           valid=valid[rows, cols])
    assert not np.array_equal(own, whole[rows, cols]), "which is why the parameters are handed over"


def test_too_little_pavement_is_an_error_not_a_guess():
    rgb, classes, _ = _photo()
    woods = np.full(classes.shape, lc.TREE_CANOPY, np.uint8)
    with pytest.raises(ValueError):
        pt.fit(pt.measure(rgb, woods, step=1))


def test_percentile_and_pchip():
    hist = np.zeros(256, np.int64)
    hist[100] = 10
    assert pt._percentile(hist, 50) == pytest.approx(100.0, abs=0.5)
    hist[200] = 10
    assert pt._percentile(hist, 25) == pytest.approx(100.0, abs=0.5) and pt._percentile(hist, 75) == pytest.approx(200.0, abs=0.5)
    x, y = [0.0, 10.0, 20.0, 60.0, 255.0], [0.0, 30.0, 35.0, 200.0, 255.0]
    xi = np.linspace(0, 255, 1000)
    yi = pt.pchip(x, y, xi)
    assert np.allclose(pt.pchip(x, y, x), y) and (np.diff(yi) >= -1e-9).all()
    assert yi.min() >= 0 and yi.max() <= 255
    with pytest.raises(ValueError):
        pt.pchip([0, 0, 1], [0, 1, 2], [0.5])


def test_tile_mask_marks_missing_tiles(tmp_path):
    from PIL import Image

    from pixelmedia.photogrid import MosaicGrid
    from pixelmedia.projection import LocalFrame

    frame = LocalFrame([-75.40, 39.91, -75.38, 39.93])
    grid = MosaicGrid(19, 256 * 1000, 256 * 2000, 512, 512, frame, tiles_dir=tmp_path)
    for ty, tx in ((2000, 1000), (2001, 1001)):
        Image.new("RGB", (256, 256), (90, 90, 90)).save(tmp_path / f"{ty}_{tx}.jpg")
    mask = pt.tile_mask(grid)
    assert mask[:256, :256].all() and mask[256:, 256:].all()
    assert not mask[:256, 256:].any() and not mask[256:, :256].any()
    window = grid.window(200, 200, 100, 100)
    assert np.array_equal(pt.tile_mask(window), mask[200:300, 200:300])
    assert pt.tile_mask(MosaicGrid(19, 0, 0, 8, 8, frame)).all(), "a grid without tiles describes an array"


# ---------------------------------------------------------------- flight strips

EAST_OVER_WEST = (1.16, 1.15, 1.14)  # Media's two strips on sunlit pavement, per channel
NARROW = 20.0  # a blend the 165 m test photo has room for (the default is 80 m)
PLAIN = dict(step=1, blend_m=NARROW, white_level=None)  # the strips of _strips() differ by a plain gain


def _seam(n):
    """The easting of the seam between the two strips at northing n: a slanted line."""
    return 4.0 + 0.1 * n


def _strips(ratio=EAST_OVER_WEST, ramp_m=0.0, seed=0, shade=0.0, east_roads=True, white=None):
    """(rgb, grid, label, origin, classes, scene, east of the seam in meters): a 165 x 110 m photo of two streets, a row
    of drives, roofs and lawn, cut by a north-south seam. West of the seam the photo shows the scene as it is, east of
    it `ratio` times brighter (per channel), with a hard line at the seam or a ramp `ramp_m` wide. `label` is the strip
    of every cell of a 0.5 m lattice around the photo (0 west, 1 east). shade: that share of the west's street pixels
    is left in shade (0.4 of the light). east_roads False: the east has no street. white: the two strips share that
    white level, as Media's do: the east is `ratio` brighter up to the asphalt's level (118) and less and less
    above it, and nothing at `white`; every fourth roof is then a white one (225)."""
    from pixelmedia.photogrid import MosaicGrid, merc_px
    from pixelmedia.projection import LocalFrame

    frame = LocalFrame([-75.40, 39.91, -75.38, 39.93], origin=(-75.3889, 39.9208))
    cx, cy = merc_px(-75.3889, 39.9208, 19)
    width, height = 720, 480
    grid = MosaicGrid(19, int(cx) - width // 2, int(cy) - height // 2, width, height, frame)
    e, n = grid.centers_local()
    off = e - _seam(n)
    rng = np.random.default_rng(seed)
    classes = np.full((height, width), lc.LOW_VEGETATION, np.uint8)
    scene = np.array([112.0, 122.0, 92.0]) + rng.normal(0, 5.0, (height, width, 1))
    streets = (np.abs(n - 25) < 6) | (np.abs(n + 30) < 6)
    if not east_roads:
        streets &= off < 0
    classes[streets] = lc.ROADS
    scene[streets] = (118.0 + rng.normal(0, 7.0, (height, width, 1)))[streets]
    drives = np.abs(n + 5) < 4
    classes[drives] = lc.OTHER_IMPERVIOUS
    scene[drives] = (100.0 + rng.normal(0, 9.0, (height, width, 1)))[drives]
    roofs = (n > 38) & (np.floor(e / 12.0) % 2 == 0)
    classes[roofs] = lc.STRUCTURES
    kind = np.floor(e / 12.0) % 8  # 0, 2, 4, 6 on the roofs
    scene[roofs] = (60.0 + 25.0 * (kind % 5))[roofs][:, None] + rng.normal(0, 3.0, (int(roofs.sum()), 1))
    if white:
        scene[roofs & (kind == 6)] = 225.0
    if shade:
        dark = streets & (off < 0) & (rng.random((height, width)) < shade)
        scene[dark] *= 0.4
    east = np.clip(off / ramp_m + 0.5, 0.0, 1.0) if ramp_m else (off > 0).astype(float)
    bright = scene * np.asarray(ratio)
    if white:  # above the asphalt's level the east's curve is a straight line to the shared white
        r = np.asarray(ratio)
        bright = np.where(scene <= 118.0, bright, np.where(scene < white, 118.0 * r + (scene - 118.0) * (white - 118.0 * r)
                                                           / (white - 118.0), scene))
    rgb = np.clip(np.rint(scene + (bright - scene) * east[..., None]), 0, 255).astype(np.uint8)
    origin, shape = (-100.0, 70.0), (280, 400)
    ce = origin[0] + (np.arange(shape[1]) + 0.5) * 0.5
    cn = origin[1] - (np.arange(shape[0]) + 0.5) * 0.5
    label = (ce[None, :] > _seam(cn)[:, None]).astype(np.uint8)
    return rgb, grid, label, origin, classes, scene, off


def _east_over_west(rgb, scene, mask, off, clear_m=15.0):
    """Per channel: how much brighter than the scene the photo is east of the seam, over the same west of it,
    on the pixels of `mask` at least clear_m from the seam."""
    shown = rgb.astype(float) / np.maximum(scene, 1.0)
    return np.median(shown[mask & (off > clear_m)], axis=0) / np.median(shown[mask & (off < -clear_m)], axis=0)


def _gain(value):
    return pt.strip_curve([value] * 3)


def test_two_strips_15_percent_apart_come_out_within_2_percent():
    rgb, grid, label, origin, classes, scene, off = _strips()
    everything = np.ones(classes.shape, bool)
    before = _east_over_west(rgb, scene, classes == lc.ROADS, off)
    assert (before > 1.12).all(), "the east strip is a seventh brighter to begin with"
    out, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, **PLAIN)
    assert out is not rgb and out.shape == rgb.shape and out.dtype == np.uint8
    for name, mask in (("streets", classes == lc.ROADS), ("drives", classes == lc.OTHER_IMPERVIOUS),
                       ("roofs", classes == lc.STRUCTURES), ("lawn", classes == lc.LOW_VEGETATION), ("all", everything)):
        after = _east_over_west(out, scene, mask, off)
        assert (np.abs(after - 1.0) < 0.02).all(), (name, after)
    # one gain per strip and channel, measured on the streets: the darker strip is raised, the brighter one stays
    assert report["changed"] and report["reference"] == "brightest" and report["levels_from"] == "measured"
    west, east = report["strips"]
    assert east["gain_rgb"] == [1.0, 1.0, 1.0] and np.allclose(west["gain_rgb"], EAST_OVER_WEST, atol=0.012)
    assert np.allclose(west["level_rgb"], 118.0, atol=1.5) and np.allclose(east["level_rgb"], 118.0 * np.array(EAST_OVER_WEST),
                                                                         atol=1.5)
    assert report["spread_before"] == pytest.approx(1.15, abs=0.012) and report["white_level"] is None
    assert np.array_equal(out[off > 15], rgb[off > 15]), "beyond the blend the brighter strip is not touched"
    far_west = off < -15
    curve = report["curves"][0]  # the report's own numbers make the curve that was applied
    assert curve == pt.strip_curve(west["gain_rgb"]) and curve["knee"] is None
    table, px = pt.curve_table(curve), rgb[far_west]
    assert np.array_equal(out[far_west], np.stack([table[c][px.max(axis=1), px[:, c]] for c in range(3)], axis=1))
    assert np.array_equal(out[far_west], np.clip(np.rint(px * np.array(west["gain_rgb"])), 0, 255)), "a plain gain"
    assert report["curves"][1] == pt.strip_curve([1.0, 1.0, 1.0])
    assert len(json.dumps(report)) < 2000  # it goes into the scene's QA file, curves and all


def test_strips_that_share_their_white_level_keep_it():
    # Media's strips: 1.15 apart on asphalt, nothing apart on the brightest roofs
    rgb, grid, label, origin, classes, scene, off = _strips(white=226.0)
    streets, roofs = classes == lc.ROADS, classes == lc.STRUCTURES
    white_roofs = roofs & (scene.mean(axis=2) > 220)
    assert white_roofs[:, :300].any() and white_roofs[:, 420:].any()
    out, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, step=1, blend_m=NARROW)
    assert 222.0 <= report["white_level"] <= 228.0, "measured: the brightest 0.1 % of the photo"
    for name, mask in (("streets", streets), ("drives", classes == lc.OTHER_IMPERVIOUS), ("roofs", roofs),
                       ("white roofs", white_roofs), ("lawn", classes == lc.LOW_VEGETATION)):
        after = _east_over_west(out, scene, mask, off)
        assert (np.abs(after - 1.0) < 0.02).all(), (name, after)
    assert np.abs(out[white_roofs & (off < -15)].astype(int) - 225).max() <= 1 and report["pixels_clipped"] == 0
    # the curve of the raised strip: the gain up to its asphalt level, then a straight line to the white level
    west = report["strips"][0]
    assert report["curves"][0] == pt.strip_curve(west["gain_rgb"], west["level_rgb"], report["white_level"])
    assert report["curves"][0]["knee"] == max(west["level_rgb"]) and report["curves"][0]["white"] == report["white_level"]
    curve = pt.curve_table(report["curves"][0])[:, np.arange(256), np.arange(256)].astype(int)  # of a grey pixel
    assert (np.diff(curve, axis=1) >= 0).all() and (curve[:, 230:] == np.arange(230, 256)).all()
    assert np.allclose(curve[:, 100], 100 * np.array(west["gain_rgb"]), atol=0.6)
    assert (curve[:, 180] < 180 * np.array(west["gain_rgb"]) - 8).all() and (curve[:, 180] > 183).all()
    # a plain gain at every brightness pushes the darker strip's white roofs past the other strip's, to 255
    plain, plain_report = pt.balance_strips(rgb, grid, label, origin, classes=classes, **PLAIN)
    assert (plain[white_roofs & (off < -15)] == 255).all() and plain_report["pixels_clipped"] > 1000
    assert (_east_over_west(plain, scene, white_roofs, off) < 0.9).all()
    # a few glints (one pixel in 2,000 at 255) do not move it: the white level is the brightest 0.1 %, not 0.01 %
    glints = rgb.copy()
    glints[np.random.default_rng(7).random(classes.shape) < 0.0005] = 255
    _, glint_report = pt.balance_strips(glints, grid, label, origin, classes=classes, step=1, blend_m=NARROW)
    assert 222.0 <= glint_report["white_level"] <= 229.0
    # the white level can be handed over (the build has the photo's own from before the shadow step)
    given, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, step=1, blend_m=NARROW, white_level=226.0)
    assert report["white_level"] == 226.0 and (np.abs(_east_over_west(given, scene, roofs, off) - 1.0) < 0.02).all()
    with pytest.raises(ValueError, match="white_level"):
        pt.balance_strips(rgb, grid, label, origin, classes=classes, white_level="auto")


def _saturation(px):
    px = np.asarray(px, float)
    return (px.max(axis=-1) - px.min(axis=-1)) / np.maximum(px.max(axis=-1), 1.0)


def test_a_strips_gain_keeps_the_hue_of_bright_coloured_roofs():
    # on a photo: two bright roofs of the darker strip, a copper-green one (the courthouse block's, frame_04_04
    # (862, 519): a curve per channel took a quarter of its saturation) and a brick one, keep their saturation
    rgb, grid, label, origin, classes, scene, off = _strips(white=226.0)
    e, n = grid.centers_local()
    roofs = (classes == lc.STRUCTURES) & (off < -30)
    copper, brick = roofs & (n > 50), roofs & (n <= 50) & (n > 44)
    assert copper.sum() > 500 and brick.sum() > 500
    rgb[copper], rgb[brick] = (116, 148, 157), (163, 103, 100)
    out, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, step=1, blend_m=NARROW)
    for name, mask in (("copper", copper), ("brick", brick)):
        kept = np.median(_saturation(out[mask])) / np.median(_saturation(rgb[mask]))
        assert abs(kept - 1.0) < 0.03, (name, kept, np.median(out[mask], axis=0))
        assert (out[mask].astype(int) >= rgb[mask]).all()
        assert (np.median(out[mask], axis=0) > np.median(rgb[mask], axis=0) + 4).all()
    assert report["pixels_clipped"] == 0 and report["curves"][0]["knee"] == max(report["strips"][0]["level_rgb"])
    # the curve's own arithmetic, on Media's west strip: gains 1.157 / 1.144 / 1.123 up to its asphalt (117.6 /
    # 123.3 / 121.6), nothing at white (228.5)
    curve = pt.strip_curve([1.1567, 1.1443, 1.1233], [117.55, 123.27, 121.58], 228.54)
    assert curve == {"gain_rgb": [1.1567, 1.1443, 1.1233], "knee": 123.27, "white": 228.54} and json.dumps(curve)
    table = pt.curve_table(curve)
    assert table.shape == (3, 256, 256) and table.dtype == np.uint8

    def through(px):
        top = max(px)  # the roll-off is taken once, from the pixel's brightest channel
        return [int(table[c, top, v]) for c, v in enumerate(px)]

    # the copper roof, brick, a blue tarp, a yellow line, an orange awning, a tan roof
    for px in ((116, 148, 157), (163, 103, 100), (90, 130, 200), (210, 190, 90), (200, 120, 80), (190, 170, 140)):
        got = through(px)
        gains = [o / v for o, v in zip(got, px)]
        # one factor for the pixel: what is left between the channels is the rest of the strips' own difference
        # in color (3 % between these gains at the knee, a third of that halfway to white) and the rounding
        assert max(gains) / min(gains) < 1.03 and min(gains) >= 1.0 and max(got) < 229, (px, got)
        assert abs(_saturation(got) / _saturation(px) - 1.0) < 0.05, (px, got)
    # grey surfaces come out as they did: asphalt at the brighter strip's level, white roofs where they were
    assert through((118, 123, 122)) == [136, 141, 137]
    assert through((225, 225, 225)) == [226, 226, 226] and through((230, 232, 231)) == [230, 232, 231]
    assert pt.STRIP_COLOR_FADE == 2.0 and through((150, 150, 150)) == [164, 163, 162], "grey stays within a count or two"
    assert through((250, 120, 60)) == [250, 120, 60], "a channel at the white level: nothing changes"
    assert through((60, 70, 80)) == [round(60 * 1.1567), round(70 * 1.1443), round(80 * 1.1233)]
    grey = table[:, np.arange(256), np.arange(256)]  # what a grey pixel of each value becomes
    assert (np.diff(grey.astype(int), axis=1) >= 0).all() and (grey[:, 229:] == np.arange(229, 256)).all()
    # without a white level (or a pavement level) the curve is the plain gain, cut at 255
    plain = pt.strip_curve([1.2, 1.1, 1.0])
    assert plain == {"gain_rgb": [1.2, 1.1, 1.0], "knee": None, "white": None}
    t = pt.curve_table(plain)
    assert [int(t[c, 200, 200]) for c in range(3)] == [240, 220, 200] and int(t[0, 250, 250]) == 255


def test_the_curve_turns_from_one_strip_to_the_next_over_the_blend():
    _, grid, label, origin, _, _, off = _strips()
    flat = np.full((grid.height, grid.width, 3), 100, np.uint8)
    curves = [_gain(1.2), _gain(1.0)]
    assert pt.STRIP_BLEND_M == 80.0
    for blend, kw in ((80.0, {}), (20.0, {"blend_m": 20.0}), (40.0, {"blend_m": 40.0})):
        out, report = pt.balance_strips(flat, grid, label, origin, curves=curves, **kw)
        assert report["levels_from"] == "curves given" and report["blend_m"] == blend
        clear = blend / 2 + 2.5
        assert (out[off < -clear] == 120).all() and (out[off > clear] == 100).all()
        row = out[240, :, 0].astype(int)  # west to east across the seam
        assert (np.diff(row) <= 0).all() and np.abs(np.diff(row)).max() <= 1, "a ramp, no step"
        at_seam = row[np.argmin(np.abs(off[240]))]
        assert 108 <= at_seam <= 112
        width_m = np.ptp(off[240][(row < 120) & (row > 100)])
        assert 0.75 * blend < width_m < blend + 3.0, (blend, width_m)
    # without a blend the curve changes within the share field's own cell (2 m)
    hard, _ = pt.balance_strips(flat, grid, label, origin, curves=curves, blend_m=0.0)
    assert (hard[off < -3] == 120).all() and (hard[off > 3] == 100).all()
    with pytest.raises(ValueError, match="curves"):
        pt.balance_strips(flat, grid, label, origin, curves=[_gain(1.2)])


def test_a_soft_seam_comes_out_flat_and_a_hard_one_softened():
    # the photo's own change of exposure is 20 m wide (the mosaic was feathered): nothing of it is left
    rgb, grid, label, origin, classes, scene, off = _strips(ramp_m=20.0)
    out, _ = pt.balance_strips(rgb, grid, label, origin, classes=classes, **PLAIN)
    street = classes == lc.ROADS
    shown = out.astype(float) / scene

    def level(lo, hi):
        return np.median(shown[street & (off > lo) & (off <= hi)], axis=0)

    far = level(-80, -15)
    for lo in range(-14, 14, 4):
        assert (np.abs(level(lo, lo + 4) / far - 1.0) < 0.03).all(), lo
    # a hard line in the photo stays a line, but neither side of it is off by more than half the step
    rgb, grid, label, origin, classes, scene, off = _strips(ramp_m=0.0)
    out, _ = pt.balance_strips(rgb, grid, label, origin, classes=classes, **PLAIN)
    shown = out.astype(float) / scene
    far = level(-80, -15)
    worst = max(np.abs(level(lo, lo + 2) / far - 1.0).max() for lo in range(-12, 12, 2))
    assert 0.03 < worst < 0.09


def test_shade_left_in_one_strip_does_not_move_its_level():
    # three fifths of the west's streets are still in shade, so the median street pixel is a shaded one: the level
    # is the sunlit asphalt's all the same (the upper mode)
    rgb, grid, label, origin, classes, scene, off = _strips(shade=0.6)
    west_streets = (classes == lc.ROADS) & (off < 0)
    assert np.median(rgb[west_streets].astype(float) @ np.array(pt.LUMA)) < 60
    out, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, **PLAIN)
    assert np.allclose(report["strips"][0]["level_rgb"], 118.0, atol=2.0)
    sunlit = (classes == lc.ROADS) & (scene.mean(axis=2) > 80)
    assert (np.abs(_east_over_west(out, scene, sunlit, off) - 1.0) < 0.02).all()


def test_levels_or_curves_can_be_given_and_a_window_gets_the_whole_photos_values(monkeypatch):
    from pixelmedia import photogrid

    rgb, grid, label, origin, classes, scene, off = _strips()
    with pytest.raises(ValueError, match="classes"):
        pt.balance_strips(rgb, grid, label, origin)
    # levels from elsewhere (the shadow step measures each strip's sunlit pavement): nothing is measured here
    out, report = pt.balance_strips(rgb, grid, label, origin, levels=[[100, 100, 100], [120, 115, 110]], blend_m=NARROW,
                                    white_level=None)
    assert report["levels_from"] == "given" and report["strips"][0]["gain_rgb"] == [1.2, 1.15, 1.1]
    assert report["strips"][1]["gain_rgb"] == [1.0, 1.0, 1.0] and report["strips"][0]["pixels"] is None
    assert np.array_equal(out[off < -15], np.clip(np.rint(rgb[off < -15] * np.array([1.2, 1.15, 1.1])), 0, 255))
    with pytest.raises(ValueError, match="2 strips"):
        pt.balance_strips(rgb, grid, label, origin, levels=[[100, 100, 100]])
    # a window of the photo with the whole photo's curves: the same pixels, bit for bit
    whole, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, step=1, blend_m=NARROW)
    assert report["white_level"] is not None
    win = grid.window(300, 100, 200, 250)  # across the seam
    sl = win.slices_in(grid)
    part, _ = pt.balance_strips(np.ascontiguousarray(rgb[sl]), win, label, origin, curves=report["curves"], blend_m=NARROW)
    assert np.array_equal(part, whole[sl])
    # ... and whatever the blocks it is worked in: a block that lies in one strip is a table lookup, a block on
    # the seam is worked pixel by pixel, and both give the same values
    worked = []
    resample = photogrid.lidar_to_mosaic
    monkeypatch.setattr(photogrid, "lidar_to_mosaic", lambda *a, **k: worked.append(1) or resample(*a, **k))
    small, _ = pt.balance_strips(rgb, grid, label, origin, curves=report["curves"], block_px=97, blend_m=NARROW)
    assert np.array_equal(small, whole)
    assert 5 <= len(worked) <= 20, "of the 40 blocks only those on the seam are worked pixel by pixel"
    monkeypatch.setattr(photogrid, "lidar_to_mosaic", resample)
    # in place
    work = rgb.copy()
    same, _ = pt.balance_strips(work, grid, label, origin, curves=report["curves"], in_place=True, blend_m=NARROW)
    assert same is work and np.array_equal(work, whole)
    # a block beside the blend reads the cells beyond its own rim: with a gain of 2 on a flat photo a hundredth of
    # a share is two counts, and blocks of any size still give the one picture
    flat = np.full(rgb.shape, 100, np.uint8)
    strong = [_gain(2.0), _gain(1.0)]
    one, _ = pt.balance_strips(flat, grid, label, origin, curves=strong, blend_m=NARROW)
    for size in (29, 61, 97):
        blocks, _ = pt.balance_strips(flat, grid, label, origin, curves=strong, blend_m=NARROW, block_px=size)
        assert np.array_equal(blocks, one), size
    # the same when both strips have a curve of their own (brought to their mean)
    both, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, step=1, blend_m=NARROW, reference="mean")
    west, east = (pt.curve_table(c) for c in report["curves"])
    assert (west[:, 100, 100] > 103).all() and (east[:, 100, 100] < 97).all()
    # per-channel tables, the form before the hue was kept, are no curves
    with pytest.raises(ValueError, match="curves"):
        pt.balance_strips(rgb, grid, label, origin, curves=np.tile(np.arange(256, dtype=np.uint8), (2, 3, 1)))
    assert np.array_equal(pt.balance_strips(rgb, grid, label, origin, curves=report["curves"], block_px=97, blend_m=NARROW)[0],
                          both)


def test_given_levels_that_rank_the_strips_the_other_way_are_refused():
    """Levels are taken by the strip raster's index. A list in another
    order (Media's shadow report names its east strip first, the raster's
    strip 0 is the west one) would raise the brighter strip and double the
    difference: with the land cover at hand the photo's own roads are
    measured quickly and say so."""
    rgb, grid, label, origin, classes, scene, off = _strips()
    west, east = [118.0, 118.0, 118.0], [136.9, 135.7, 134.5]
    streets = classes == lc.ROADS
    with pytest.raises(ValueError, match="rank the strips the other way"):
        pt.balance_strips(rgb, grid, label, origin, classes=classes, levels=[east, west], **PLAIN)
    out, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, levels=[west, east], **PLAIN)
    agrees = "a quick measure of the photo's roads does not rank the strips the other way"
    assert report["levels_from"] == "given" and report["levels_check"] == agrees
    assert (np.abs(_east_over_west(out, scene, streets, off) - 1.0) < 0.02).all()
    # nothing was changed on the way to the refusal
    work = rgb.copy()
    with pytest.raises(ValueError, match="strip raster's index"):
        pt.balance_strips(work, grid, label, origin, classes=classes, levels=[east, west], in_place=True, **PLAIN)
    assert np.array_equal(work, rgb)
    # without the land cover nothing can be measured: the levels are taken on trust, and the report says so
    doubled, report = pt.balance_strips(rgb, grid, label, origin, levels=[east, west], **PLAIN)
    assert report["levels_check"] == "not checked: no land cover to measure the strips with"
    assert (_east_over_west(doubled, scene, streets, off) > 1.28).all(), "the difference doubled"
    # strips the photo shows less than STRIP_RANK_MARGIN apart are not ranked: levels a hair the other way pass
    level, _, _, _, flat_classes, _, _ = _strips(ratio=(1.02, 1.02, 1.02))
    assert pt.STRIP_RANK_MARGIN == 1.05
    _, report = pt.balance_strips(level, grid, label, origin, classes=flat_classes, levels=[[120.0] * 3, [119.0] * 3], **PLAIN)
    assert report["levels_check"] == agrees
    # a strip without a street cannot be ranked either
    lone, _, _, _, lone_classes, _, _ = _strips(east_roads=False)
    _, report = pt.balance_strips(lone, grid, label, origin, classes=lone_classes, levels=[east, west], **PLAIN)
    assert report["levels_check"] == "not checked: too little pavement to measure the strips with"


def test_reference_says_which_strip_keeps_its_values():
    rgb, grid, label, origin, classes, scene, off = _strips()
    kw = dict(classes=classes, **PLAIN)
    west, east = off < -15, off > 15
    dark, report = pt.balance_strips(rgb, grid, label, origin, reference="darkest", **kw)
    assert np.array_equal(dark[west], rgb[west]) and not np.array_equal(dark[east], rgb[east])
    assert np.allclose(report["strips"][1]["gain_rgb"], 1.0 / np.array(EAST_OVER_WEST), atol=0.012)
    assert np.array_equal(pt.balance_strips(rgb, grid, label, origin, reference=0, **kw)[0], dark)
    same, by_index = pt.balance_strips(rgb, grid, label, origin, reference=np.int64(0), **kw)
    assert np.array_equal(same, dark) and by_index["reference"] == 0 and json.dumps(by_index)
    mean, report = pt.balance_strips(rgb, grid, label, origin, reference="mean", **kw)
    g = np.array([s["gain_rgb"] for s in report["strips"]])
    assert (g[0] > 1.03).all() and (g[1] < 0.97).all() and np.allclose(g[0] / g[1], EAST_OVER_WEST, atol=0.015)
    # ... weighted: with the east's streets measured only within 12 m of the seam, the mean lies near the west's
    little = np.ones(classes.shape, bool)
    little[off > 12] = False
    _, weighted = pt.balance_strips(rgb, grid, label, origin, reference="mean", valid=little, **kw)
    counts = [s["pixels"] for s in weighted["strips"]]
    assert counts[1] >= pt.STRIP_MIN_PIXELS and counts[0] > 4 * counts[1]
    assert 118.5 < weighted["target_rgb"][0] < 123.0 < report["target_rgb"][0], (weighted["target_rgb"], report["target_rgb"])
    fixed, report = pt.balance_strips(rgb, grid, label, origin, reference=(130.0, 130.0, 130.0), **kw)
    assert np.allclose(np.median(fixed[(classes == lc.ROADS) & west], axis=0), 130.0, atol=1.5)
    assert np.allclose(np.median(fixed[(classes == lc.ROADS) & east], axis=0), 130.0, atol=1.5)
    for name, out in (("darkest", dark), ("mean", mean), ("fixed", fixed)):
        assert (np.abs(_east_over_west(out, scene, classes == lc.ROADS, off) - 1.0) < 0.02).all(), name
    with pytest.raises(ValueError, match="reference"):
        pt.balance_strips(rgb, grid, label, origin, reference="nearest", **kw)
    # with a shared white level a lowered strip keeps its white roofs too
    rgb, grid, label, origin, classes, scene, off = _strips(white=226.0)
    dark, _ = pt.balance_strips(rgb, grid, label, origin, classes=classes, step=1, blend_m=NARROW, reference="darkest")
    for mask in (classes == lc.ROADS, classes == lc.STRUCTURES):
        assert (np.abs(_east_over_west(dark, scene, mask, off) - 1.0) < 0.02).all()


def test_one_strip_or_a_strip_that_cannot_be_measured_is_left_alone():
    rgb, grid, label, origin, classes, scene, off = _strips()
    # one strip: nothing to even out, and nothing is copied
    same, report = pt.balance_strips(rgb, grid, np.zeros_like(label), origin, classes=classes, **PLAIN)
    assert same is rgb and not report["changed"] and len(report["strips"]) == 1
    # a strip without a street cannot be measured: the photo stays as it is, and the report says why
    rgb, grid, label, origin, classes, scene, off = _strips(east_roads=False)
    same, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, **PLAIN)
    assert same is rgb and not report["changed"]
    assert report["strips"][1]["level_rgb"] is None and "pavement" in report["strips"][1]["note"]
    # ... and so does a strip with too few measured street pixels: at every 16th pixel each strip has 150 of them
    rgb, grid, label, origin, classes, scene, off = _strips()
    same, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, step=16, blend_m=NARROW, white_level=None)
    assert same is rgb and all(0 < s["pixels"] < pt.STRIP_MIN_PIXELS and s["level_rgb"] is None for s in report["strips"])
    assert pt.balance_strips(rgb, grid, label, origin, classes=classes, step=16, blend_m=NARROW, white_level=None,
                             min_pixels=100)[1]["changed"]
    # two "strips" 1.8 apart are not two exposures of one flight: refused, not applied
    rgb, grid, label, origin, classes, scene, off = _strips(ratio=(1.8, 1.8, 1.8))
    same, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, **PLAIN)
    assert same is rgb and not report["changed"] and "refused" in report["strips"][0]["note"]
    assert pt.balance_strips(rgb, grid, label, origin, classes=classes, max_gain=2.0, **PLAIN)[1]["changed"]
    # ... and no more is the brighter strip lowered by that much
    same, report = pt.balance_strips(rgb, grid, label, origin, classes=classes, reference="darkest", **PLAIN)
    assert same is rgb and not report["changed"] and "refused" in report["strips"][1]["note"]
    assert report["strips"][0]["note"] is None


def test_pixels_without_a_picture_are_neither_measured_nor_changed():
    rgb, grid, label, origin, classes, scene, off = _strips()
    valid = np.ones(classes.shape, bool)
    valid[:, :120] = False  # no tile there: the clipped mosaic's grey
    grey = rgb.copy()
    grey[:, :120] = 128
    out, report = pt.balance_strips(grey, grid, label, origin, classes=classes, valid=valid, **PLAIN)
    assert (out[:, :120] == 128).all() and report["changed"]
    plain, plain_report = pt.balance_strips(rgb, grid, label, origin, classes=classes, **PLAIN)
    assert np.allclose(report["strips"][0]["level_rgb"], plain_report["strips"][0]["level_rgb"], atol=0.5)
    assert report["strips"][0]["pixels"] < plain_report["strips"][0]["pixels"]
    # the white level is not read there either: a blank of 255 where no tile was fetched is no white roof
    blank = rgb.copy()
    blank[:, :120] = 255
    seen = pt.balance_strips(rgb, grid, label, origin, classes=classes, step=1, blend_m=NARROW)[1]["white_level"]
    assert seen < 215 and pt.balance_strips(blank, grid, label, origin, classes=classes, valid=valid, step=1,
                                            blend_m=NARROW)[1]["white_level"] == pytest.approx(seen, abs=3.0)
    # cells of unknown strip (a negative label) are not measured, and count as the known ground nearest to them
    unknown = label.astype(np.int8)
    e_cell = origin[0] + (np.arange(label.shape[1]) + 0.5) * 0.5
    n_cell = origin[1] - (np.arange(label.shape[0]) + 0.5) * 0.5
    band = np.abs(e_cell[None, :] - _seam(n_cell)[:, None]) < 20.0  # 20 m either side of the seam
    unknown[band] = -1
    out, report = pt.balance_strips(rgb, grid, unknown, origin, classes=classes, **PLAIN)
    assert (np.abs(_east_over_west(out, scene, classes == lc.ROADS, off, clear_m=25.0) - 1.0) < 0.02).all()
    assert report["strips"][0]["pixels"] < plain_report["strips"][0]["pixels"]
    # the seam then runs down the middle of the unknown band: on a flat photo, the same picture as with the label whole
    flat = np.full(rgb.shape, 100, np.uint8)
    curves = [_gain(1.2), _gain(1.0)]
    whole, _ = pt.balance_strips(flat, grid, label, origin, curves=curves, blend_m=NARROW)
    holed, _ = pt.balance_strips(flat, grid, unknown, origin, curves=curves, blend_m=NARROW)
    assert np.abs(holed.astype(int) - whole).max() <= 2
    assert (holed[off < -14] == 120).all() and (holed[off > 14] == 100).all()
    # nothing known at all: nothing changes
    same, _ = pt.balance_strips(flat, grid, np.full(label.shape, -1, np.int8), origin, curves=[])
    assert same is flat
    # a photo wholly out of the strip map's reach (400 m off it) is claimed by no strip: it stays as it is
    far_off = (origin[0] - 600.0, origin[1])
    away, _ = pt.balance_strips(rgb, grid, label, far_off, curves=plain_report["curves"], blend_m=NARROW)
    assert np.array_equal(away, rgb)
    # a photo that reaches past the strip map takes the map's edge there
    short = label[:, :300]  # the map ends 50 m east of the seam; the photo goes on for 30 m
    out, _ = pt.balance_strips(rgb, grid, short, origin, curves=plain_report["curves"], blend_m=NARROW)
    assert np.array_equal(out, plain)


# ---------------------------------------------------------------- Media's data


def _media():
    from pixelmedia import imagery, sources
    from pixelmedia.photogrid import MosaicGrid
    from pixelmedia.projection import load_config

    try:
        cfg = load_config("media_borough")
        if not lc.path(cfg).exists():
            pytest.skip("Media's land cover is not on disk")
        manifest = json.loads((sources.RAW / "MANIFEST.json").read_text())
        if imagery.manifest_key(cfg) not in manifest:
            pytest.skip("Media's imagery is not in the manifest")
        grid = MosaicGrid.for_area(cfg)
    except (FileNotFoundError, KeyError):
        pytest.skip("Media's data is not on disk")
    win = grid.window_around(-75.3889, 39.9180, 420.0)  # State Street
    if not pt.tile_mask(win).all():
        pytest.skip("Media's imagery tiles are not on disk")
    return cfg, grid, win


def test_media_state_street_comes_out_neutral_and_mid_grey():
    cfg, _, win = _media()
    rgb = win.read()
    classes = pt.landcover_on_grid(cfg, win)
    measured = pt.measure(rgb, classes, step=2)
    before = pt.class_medians(measured)[lc.ROADS]["rgb"]
    assert before[2] - before[0] > 4, "the photo as fetched is blue"
    out = pt.apply(rgb, pt.fit(measured))
    after = pt.class_medians(pt.measure(out, classes, step=2))
    for code in (lc.ROADS, lc.OTHER_IMPERVIOUS, lc.STRUCTURES):
        assert np.ptp(after[code]["rgb"]) <= 4.0, (code, after[code])
    assert 95 <= after[lc.ROADS]["luma"] <= 150
    assert (out == 255).mean() < 1e-3


def test_media_land_cover_on_a_window_is_the_whole_areas():
    cfg, _, win = _media()
    whole = pt.landcover_on_grid(cfg, win)
    part = win.window(301, 207, 400, 333)
    assert np.array_equal(pt.landcover_on_grid(cfg, part), whole[part.slices_in(win)])
    assert set(np.unique(whole)) <= set(lc.CLASSES) | {lc.NODATA}


def test_media_strips_come_out_at_one_level():
    """The whole photo as fetched at an eighth of its scale (every tile decoded at 32 px: zoom 16), through both
    flight strips: the east strip's sunlit asphalt is a seventh brighter than the west's, and after balance_strips
    the two are level, on roads and on drives. The strips are told apart by easting alone here (the seam wanders
    between 40 and 416 m east of the origin: unknown in between)."""
    from PIL import Image

    from pixelmedia.photogrid import MosaicGrid

    cfg, grid, _ = _media()
    quarter = MosaicGrid(16, grid.x0 // 8, grid.y0 // 8, grid.width // 8, grid.height // 8, grid.frame)
    rgb = np.full((quarter.height, quarter.width, 3), 128, np.uint8)
    valid = np.zeros(quarter.shape, bool)
    for ty in range(grid.y0 // 256, (grid.y0 + grid.height) // 256):
        for tx in range(grid.x0 // 256, (grid.x0 + grid.width) // 256):
            path = grid.tiles_dir / f"{ty}_{tx}.jpg"
            if path.exists():
                with Image.open(path) as tile:
                    tile.draft("RGB", (32, 32))
                    px = np.asarray(tile.convert("RGB"))
                r, c = ty * 32 - quarter.y0, tx * 32 - quarter.x0
                rgb[r:r + 32, c:c + 32], valid[r:r + 32, c:c + 32] = px, True
    if valid.mean() < 0.3:
        pytest.skip("Media's imagery tiles are not on disk")
    classes = pt.landcover_on_grid(cfg, quarter)
    e0, n0, e1, n1 = quarter.bounds_local()
    res = 2.0
    origin = (e0 - 10.0, n1 + 10.0)
    east = origin[0] + (np.arange(int((e1 - e0 + 20.0) / res) + 1) + 0.5) * res
    label = np.tile(np.where(east < 40.0, 0, np.where(east > 416.0, 1, -1)).astype(np.int8),
                    (int((n1 - n0 + 20.0) / res) + 1, 1))
    before = pt.strip_levels(rgb, quarter, label, origin, classes, valid, res=res, step=1)
    assert all(s["pixels"] > 20_000 for s in before)
    assert 1.10 < before[1]["level_luma"] / before[0]["level_luma"] < 1.20
    out, report = pt.balance_strips(rgb, quarter, label, origin, classes=classes, valid=valid, res=res, step=1)
    assert report["changed"] and report["strips"][1]["gain_rgb"] == [1.0, 1.0, 1.0]
    assert all(1.08 < g < 1.22 for g in report["strips"][0]["gain_rgb"]) and 200 < report["white_level"] < 250
    # the sunlit asphalt and drives of each side (pixels above the shade: three quarters of the strip's road level)
    e, _ = quarter.px_to_local(np.arange(quarter.width) + 0.5, np.full(quarter.width, quarter.height / 2.0))
    west, east = e < 40.0, e > 416.0

    def sunlit(img, code, side, level):
        px = img[:, side][((classes == code) & valid)[:, side]]
        return np.median(px[pt.luma(px) > 0.75 * level], axis=0)

    for code in (lc.ROADS, lc.OTHER_IMPERVIOUS):
        was = sunlit(rgb, code, east, before[1]["level_luma"]) / sunlit(rgb, code, west, before[0]["level_luma"])
        now = sunlit(out, code, east, before[1]["level_luma"]) / sunlit(out, code, west, before[1]["level_luma"])
        assert (was > 1.08).all() and (np.abs(now - 1.0) < 0.03).all(), (code, was, now)
    assert report["pixels_clipped"] == 0 and (out[~valid] == rgb[~valid]).all()
    assert np.array_equal(out[:, e > 500.0], rgb[:, e > 500.0]), "the brighter strip keeps its values"
