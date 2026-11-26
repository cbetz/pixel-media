"""Mapped water bodies the river color model misses (waterpaint.body_models,
body_water). The Manayunk Canal is in the City (PWD) water layer, not in
NHD, and its olive-green water doesn't match the brown river, so it was drawn
as grass (Nov. 4). Each PWD-only polygon gets its own color model.

Media's still water (a pond, a pool, the sewage plant's tanks) is in no
fetched file: the scene build finds it and writes it to
data/processed/<area>_water_bodies.geojson, which the repaint reads through
waterpaint.water_bodies_geometry (review of Nov. 24, D-03)."""

import json

import numpy as np
from shapely.geometry import Polygon, box

from pixelmedia import sources, waterpaint

RIVER = (110, 95, 70)
CANAL = (95, 105, 60)
LAWN = (90, 140, 60)
PAVING = (170, 168, 160)
BOAT = (230, 230, 235)


def _scene():
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = LAWN
    img[:60, :] = RIVER  # river, in NHD
    img[100:130, :] = CANAL  # canal, PWD only
    img[110:118, 140:160] = BOAT  # a boat in the canal
    rng = np.random.default_rng(0)
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    nhd = box(0, 0, 300, 60)
    canal = box(0, 100, 300, 130)
    mixed = box(0, 160, 300, 200)  # a "water" polygon over lawn and paving (a dry basin)
    img[160:200, 150:] = PAVING
    return img, nhd, [canal, mixed]


def _reader(img):
    def region(gx, gy, w, h):
        out = np.zeros((h, w, 3), np.uint8)
        x0, y0 = max(gx, 0), max(gy, 0)
        x1, y1 = min(gx + w, img.shape[1]), min(gy + h, img.shape[0])
        if x0 < x1 and y0 < y1:
            out[y0 - gy:y1 - gy, x0 - gx:x1 - gx] = img[y0:y1, x0:x1]
        return out
    return region


def test_canal_gets_its_own_color_model_and_dry_basin_is_skipped():
    img, nhd, pwd = _scene()
    views = [(0, 0, img[:, :150], None), (150, 0, img[:, 150:], None)]  # two "frames"
    models = waterpaint.body_models(pwd, nhd, views)
    assert len(models) == 1, "the mixed lawn/paving polygon isn't a water surface"
    poly, median, threshold = models[0]
    assert np.abs(np.asarray(median) - CANAL).max() < 8
    water = waterpaint.body_water(models, img, np.zeros(img.shape[:2], bool), 0, 0)
    assert water[105:125, 20:120].mean() > 0.95  # the canal
    assert not water[112:116, 145:155].any()  # the boat stays drawn
    assert not water[60:100].any() and not water[135:].any()  # lawn, the dry basin
    assert not water[:60].any()  # the river is left to the NHD model


def test_no_bodies_no_water():
    img, nhd, _ = _scene()
    assert waterpaint.body_models([], nhd, [(0, 0, img, None)]) == []
    assert not waterpaint.body_water([], img, np.zeros(img.shape[:2], bool), 0, 0).any()


def test_polygon_inside_nhd_is_left_to_the_river_model():
    img, nhd, _ = _scene()
    assert waterpaint.body_models([Polygon([(10, 10), (100, 10), (100, 50), (10, 50)])], nhd, [(0, 0, img, None)]) == []


def test_tree_discs_mask_rendered_canopies():
    # A creek polygon under tree canopies (roxborough woods_trees) must not
    # learn canopy green as its water color, nor repaint canopies as water
    from pixelmedia.projection import IsoCamera

    cam = IsoCamera(54, 45, 0.293)
    trees = [[0.0, 0.0, 4.0], [100.0, 0.0, 2.0]]
    discs = waterpaint.tree_discs(trees, cam, 0.0, 0.0)
    assert len(discs) == 2 and abs(discs[0][2] - 4.0 / 0.293) < 1e-6
    sx, sy, r = discs[0]
    m = waterpaint.tree_mask(discs, int(sx) - 40, int(sy) - 40, 80, 80)
    assert m[40, 40] and not m[0, 0]
    assert abs(m.sum() - np.pi * r * r) / (np.pi * r * r) < 0.1


# ---------------------------------------------------------------- the scene build's water bodies


def _lonlat_ring(frame, corners):
    lon, lat = frame.to_wgs84([c[0] for c in corners], [c[1] for c in corners])
    return [[float(a), float(b)] for a, b in zip(lon, lat)]


def test_the_scene_builds_water_bodies_are_read_where_the_build_writes_them(tmp_path, monkeypatch):
    from pixelmedia.projection import IsoCamera, LocalFrame

    monkeypatch.setattr(sources, "RAW", tmp_path / "data" / "raw")
    cfg = {"name": "t"}
    frame, cam = LocalFrame([-75.40, 39.91, -75.38, 39.93]), IsoCamera(54, 45, 0.293)
    path = waterpaint.water_bodies_path(cfg)
    assert path == tmp_path / "data" / "processed" / "t_water_bodies.geojson"
    # no file (an area whose build wrote none, every area before Nov. 24): no bodies, no error
    assert waterpaint.water_bodies_geometry(cfg, frame, cam, 0.0, 0.0).is_empty
    pond = [(0, 0), (40, 0), (40, 30), (0, 30), (0, 0)]            # local metres
    pool = [(100, 100), (125, 100), (125, 112), (100, 112), (100, 100)]
    island = [(15, 10), (25, 10), (25, 20), (15, 20), (15, 10)]    # a hole in the pond
    features = [
        {"type": "Feature", "properties": {"source": "lidar_void", "area_m2": 1100.0, "nir_median": 31.0},
         "geometry": {"type": "Polygon", "coordinates": [_lonlat_ring(frame, pond), _lonlat_ring(frame, island)]}},
        {"type": "Feature", "properties": {"source": "landcover", "area_m2": 300.0, "nir_median": 44.0},
         "geometry": {"type": "MultiPolygon", "coordinates": [[_lonlat_ring(frame, pool)]]}},
        {"type": "Feature", "properties": {"source": "lidar_void"}, "geometry": None},  # nothing to place
    ]
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    x_origin, y_origin = -5120.0, -4096.0
    geom = waterpaint.water_bodies_geometry(cfg, frame, cam, x_origin, y_origin)

    def on_mosaic(corners):
        sx, sy = cam.world_to_screen([c[0] for c in corners], [c[1] for c in corners], 0.0)
        return Polygon(list(zip(sx - x_origin, sy - y_origin)))

    expected = on_mosaic(pond).difference(on_mosaic(island)).union(on_mosaic(pool))
    assert geom.symmetric_difference(expected).area < 1e-3 * expected.area
    assert len(geom.geoms) == 2 and not geom.contains(on_mosaic(island).centroid)
    # placed by the same rule as a fetched water file: the same polygons under data/raw land in the same place
    (tmp_path / "data" / "raw").mkdir()
    (tmp_path / "data" / "raw" / "t_water.geojson").write_text(json.dumps({"type": "FeatureCollection",
                                                                           "features": features[:2]}))
    fetched = waterpaint.water_geometry(cfg, frame, cam, x_origin, y_origin, "water")
    assert geom.equals(fetched)


# ---------------------------------------------------------------- the colours the scene build paints water with
#
# The build paints a confirmed body in the repaint's base colour, a little lighter or darker as the photo is
# there (groundpaint.paint_water: the colour times 0.75 to 1.25 with the default texture): 66 to 110 in red,
# 93 to 155 in green, 105 to 175 in blue. An area that sets "water_paint" has that water in its renders, and
# the repaint and the invented-water scan take every colour of the range for water (painted_water).

BASE = waterpaint.WATER_STYLE["base"]


def _times(factor, color=BASE):
    return np.clip(np.rint(np.asarray(color, float) * factor), 0, 255).astype(np.uint8)


def test_every_colour_the_build_paints_water_with_is_painted_water():
    factors = [round(0.75 + 0.01 * k, 2) for k in range(51)]
    colours = np.array([_times(f) for f in factors])
    assert colours[0].tolist() == [66, 93, 105] and colours[-1].tolist() == [110, 155, 175]
    assert waterpaint.painted_water(colours).all()
    # ... also after what a JPEG and a renderer do to a pixel (a few counts on each channel)
    rng = np.random.default_rng(3)
    noisy = np.clip(np.repeat(colours, 40, axis=0).astype(int) + rng.integers(-4, 5, (51 * 40, 3)), 0, 255)
    assert waterpaint.painted_water(noisy.astype(np.uint8)).all()
    # an image keeps its shape
    assert waterpaint.painted_water(colours.reshape(17, 3, 3)).shape == (17, 3)


def test_colours_off_the_painted_range_are_not_painted_water():
    # darker and lighter than the build paints, and what else a render and a drawing hold
    others = {"0.65 of the colour": _times(0.65), "1.35 of the colour": _times(1.35), "lawn": LAWN,
              "the river": RIVER, "the canal": CANAL, "paving": PAVING, "a boat": BOAT, "black water": (24, 32, 45),
              "pavement in shade": (80, 90, 100), "a blue roof": (70, 110, 170), "grey": (124, 124, 124),
              "the repaint's ripple": waterpaint.WATER_STYLE["ripple"]}
    wrong = [name for name, colour in others.items() if waterpaint.painted_water(np.array([colour], np.uint8))[0]]
    assert wrong == []
    # the range is the texture's: a build that paints flat paints one colour
    flat = [bool(waterpaint.painted_water(np.array([_times(f)]), texture=0.0)[0]) for f in (0.9, 0.97, 1.0, 1.03, 1.1)]
    assert flat == [False, True, True, True, False]
    # and the colour is the build's: another water colour, its own range
    green = (60, 110, 90)
    assert waterpaint.painted_water(np.array([_times(0.8, green), _times(1.2, green)]), color=green).all()
    assert not waterpaint.painted_water(np.array([_times(1.0)]), color=green).any()


def test_only_an_area_that_paints_its_water_gets_the_test():
    assert waterpaint.painted_test({"name": "t"}) is None
    assert waterpaint.painted_test({"name": "t", "water_paint": False}) is None
    test = waterpaint.painted_test({"name": "t", "water_paint": True})
    assert test(np.array([_times(0.75), _times(1.25), _times(1.4)])).tolist() == [True, True, False]
    # the options the build paints with: its colour, its texture
    test = waterpaint.painted_test({"name": "t", "water_paint": {"color": [60, 110, 90], "texture": 0.1, "edge_m": 2}})
    assert test(np.array([_times(0.9, (60, 110, 90)), _times(0.8, (60, 110, 90)), _times(1.0)])).tolist() == [
        True, False, False]
    for odd in ("yes", 1, [88, 124, 140], {"texture": 1.5}, {"texture": "0.25"}, {"color": [88, 124]},
                {"color": [88, 124, 300]}):
        try:
            waterpaint.painted_test({"name": "t", "water_paint": odd})
        except ValueError as exc:
            assert "water_paint" in str(exc)
        else:
            raise AssertionError(f"water_paint {odd!r} was not refused")


def _painted_pond(factors):
    """A 200 x 200 px view of lawn with a 70 x 70 px pond painted in the build's colours."""
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = LAWN
    img[60:130, 60:130] = np.clip(np.rint(np.asarray(BASE, float) * factors[..., None]), 0, 255)
    return img, box(60, 60, 130, 130)


def test_a_painted_body_is_water_whatever_its_spread():
    ys, xs = np.mgrid[0:70, 0:70]
    none = np.zeros((200, 200), bool)
    painted = waterpaint.painted_test({"water_paint": True})
    # flat water with a float line and ripples at the ends of the range: the body's own model is narrow
    # (threshold 20), and the streaks stayed as drawn
    streaks = np.ones((70, 70))
    streaks[ys % 14 == 0], streaks[ys % 14 == 7] = 0.75, 1.25
    img, pond = _painted_pond(streaks)
    views = [(0, 0, img, none)]
    (model,) = waterpaint.body_models([pond], Polygon(), views)
    assert model[2] == 20.0
    plain = waterpaint.body_water([model], img, none, 0, 0)
    assert plain[60:130, 60:130].mean() == 60 / 70  # ten of the seventy rows are streaks
    whole = waterpaint.body_water(waterpaint.body_models([pond], Polygon(), views, painted=painted), img, none, 0, 0,
                                  painted=painted)
    assert whole[60:130, 60:130].all() and not whole[:60].any() and not whole[:, 130:].any()
    # half of the pond dark, half light: no single colour fits six tenths of it, and it got no model at all
    img, pond = _painted_pond(np.where(xs < 32, 0.75, 1.25))
    views = [(0, 0, img, none)]
    assert waterpaint.body_models([pond], Polygon(), views) == []
    models = waterpaint.body_models([pond], Polygon(), views, painted=painted)
    assert len(models) == 1
    assert waterpaint.body_water(models, img, none, 0, 0, painted=painted)[60:130, 60:130].all()
    # the test adds nothing outside a body, on a building, or to a body that is not painted
    img[20:40, 20:40] = BASE  # painted colour on open ground beside the pond: no body there
    roof = none.copy()
    roof[80:90, 80:90] = True
    water = waterpaint.body_water(models, img, roof, 0, 0, painted=painted)
    assert not water[20:40, 20:40].any() and not water[80:90, 80:90].any()
    canal_img, nhd, pwd = _scene()
    canal_views = [(0, 0, canal_img, None)]
    assert len(waterpaint.body_models(pwd, nhd, canal_views, painted=painted)) == 1  # the dry basin is still skipped
    same = waterpaint.body_water(waterpaint.body_models(pwd, nhd, canal_views, painted=painted), canal_img,
                                 np.zeros(canal_img.shape[:2], bool), 0, 0, painted=painted)
    assert (same == waterpaint.body_water(waterpaint.body_models(pwd, nhd, canal_views), canal_img,
                                          np.zeros(canal_img.shape[:2], bool), 0, 0)).all()


def test_painted_water_counts_as_an_area_only_where_it_is_one():
    from PIL import Image, ImageFilter

    painted = waterpaint.painted_test({"water_paint": True})
    img = np.zeros((120, 160, 3), np.uint8)
    img[:] = LAWN
    img[20:60, 20:70] = BASE          # a pond
    img[80:83, 20:60] = BASE          # a strip three pixels wide: a kerb, a car's roof
    img[90, 100] = BASE               # one pixel
    img[20:60, 100:140] = BASE        # a flat roof of the same colour
    roofs = np.zeros((120, 160), bool)
    roofs[18:62, 98:142] = True
    areas = waterpaint.painted_areas(img, painted, roofs)
    assert areas[20:60, 20:70].all() and int(areas.sum()) == 40 * 50
    assert waterpaint.painted_areas(img, painted)[20:60, 100:140].all()  # without the building mask it is water
    assert not waterpaint.painted_areas(np.full((50, 50, 3), LAWN, np.uint8), painted).any()
    # spread grows a mask by so many pixels, as a maximum filter of 2 px + 1 does
    for px in (1, 4, 24):
        wide = np.asarray(Image.fromarray(areas.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * px + 1))) > 127
        assert (waterpaint.spread(areas, px) == wide).all(), px
    assert (waterpaint.spread(areas, 0) == areas).all() and not waterpaint.spread(np.zeros((9, 9), bool), 5).any()


# ---------------------------------------------------------------- water painted plain: the round tanks
#
# The water style is a river's: a darker band along the shore, ripple dashes. In Media's clarifier tanks,
# 21 m across and halved by a bridge, the band took a third of each half and the dashes read as things in the
# tank (review of Nov. 25, R-meas-05, R-art2-19). The repaint's paint_water(plain=...) paints such water in
# the base colour alone, and its round_bodies says which bodies are such tanks.


def _repaint():
    """scripts/10_repaint_water.py as a module: the rules of the bodies' settings stand there (the scene
    build holds waterpaint's code in its cache keys)."""
    import importlib.util

    from pixelmedia.projection import REPO_ROOT

    spec = importlib.util.spec_from_file_location("repaint", REPO_ROOT / "scripts" / "10_repaint_water.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RP = _repaint()


def test_plain_water_gets_the_base_colour_alone():
    rp = RP
    style = waterpaint.WATER_STYLE
    redraw = np.full((120, 300, 3), LAWN, np.uint8)
    water = np.zeros((120, 300), bool)
    water[20:100, 20:120] = True     # a pond
    water[20:100, 180:280] = True    # a tank
    plain = np.zeros_like(water)
    plain[:, 150:] = True
    none = np.zeros_like(water)      # no bridge members in view
    as_before = waterpaint.apply(redraw, water)
    assert (rp.paint_water(redraw, water, none, 0, 0) == as_before).all()
    out = rp.paint_water(redraw, water, none, 0, 0, plain)
    # the tank: no band, no dash (dashes would fall in it, and it had its band)
    dashes = waterpaint.ripple_mask(300, 120) & water
    assert dashes[24:96, 184:276].any() and (as_before[20:24, 180:280] == style["shore"]).all()
    assert (out[20:100, 180:280] == style["base"]).all()
    # the pond beside it: painted as ever, band and dashes
    assert (out[:, :150] == as_before[:, :150]).all()
    assert (out[20:24, 20:120] == style["shore"]).all()
    assert (out[24:96, 24:116][dashes[24:96, 24:116]] == style["ripple"]).all()
    assert dashes[24:96, 24:116].any()
    # and land stays land, with or without plain water
    assert (out[~water] == LAWN).all()
    # no plain water, nothing changed for anybody; and the drawing handed in is not written on
    assert (rp.paint_water(redraw, water, none, 0, 0, np.zeros_like(water)) == as_before).all()
    assert (rp.paint_water(redraw, water, none, 0, 0, None) == as_before).all() and (redraw == LAWN).all()


def _on_screen(ground, cam, at=(5000.0, 7000.0)):
    """A shape in ground metres as the camera puts it on the screen, in px: the ground squeezed along the
    screen's y by the sine of the elevation."""
    import math

    from shapely.affinity import affine_transform

    return affine_transform(ground, [1 / cam.meters_per_pixel, 0, 0,
                                     math.sin(math.radians(cam.elevation_deg)) / cam.meters_per_pixel, *at])


def test_a_small_round_tank_is_found_whole_or_in_its_halves():
    import math

    from shapely.geometry import Point

    from pixelmedia.projection import IsoCamera

    cam = IsoCamera(54, 45, 0.293)
    disc = Point(0, 0).buffer(10.5, 64)                             # a clarifier tank, 21 m across
    left, right = disc.intersection(box(-20, -20, -0.3, 20)), disc.intersection(box(0.3, -20, 20, 20))  # its bridge
    assert RP.round_bodies([_on_screen(disc, cam)], cam) == [True]
    # Media's tanks are mapped as their two halves, 0.5 to 0.7 m apart: each is part of a round tank
    assert RP.round_bodies([_on_screen(left, cam), _on_screen(right, cam)], cam) == [True, True]
    # ... which a half alone is not (it fills under half of its circle)
    assert RP.round_bodies([_on_screen(left, cam)], cam) == [False]
    # a regular hexagon fills 0.83 of its circle
    corners = [math.radians(60 * k) for k in range(6)]
    hexagon = Polygon([(10.0 * math.cos(a), 10.0 * math.sin(a)) for a in corners])
    assert RP.round_bodies([_on_screen(hexagon, cam)], cam) == [True]


def test_bodies_that_are_no_small_round_tank():
    from shapely.geometry import Point

    from pixelmedia.projection import IsoCamera

    cam = IsoCamera(54, 45, 0.293)
    square = box(-10, -10, 10, 10)                                   # fills 0.64 of its circle
    long_pool = box(-10, -5, 10, 5)                                  # 0.51
    l_pool = box(0, 0, 30, 10).union(box(0, 0, 10, 22))              # an L, as Media's pool
    creek = box(0, 0, 120, 4)
    reservoir = Point(0, 0).buffer(20.0, 64)                         # round, and 40 m across
    others = [square, long_pool, l_pool, creek, reservoir]
    assert RP.round_bodies([_on_screen(g, cam, (i * 2000.0, 0.0)) for i, g in enumerate(others)], cam) == [False] * 5
    assert RP.round_bodies([], cam) == []
    # the limits are the module's: just under and just over each
    assert 0.6 < RP.ROUND_MIN_FILL < 0.8 and 21.5 < RP.ROUND_MAX_ACROSS_M < 40
    at_most = Point(0, 0).buffer(RP.ROUND_MAX_ACROSS_M / 2 - 0.1, 64)
    too_wide = Point(0, 0).buffer(RP.ROUND_MAX_ACROSS_M / 2 + 0.1, 64)
    assert RP.round_bodies([_on_screen(at_most, cam), _on_screen(too_wide, cam, (9000.0, 0.0))], cam) == [True, False]


def test_a_tank_is_judged_with_its_own_neighbour_and_on_the_ground():
    from shapely.affinity import translate
    from shapely.geometry import Point

    from pixelmedia.projection import IsoCamera

    cam = IsoCamera(54, 45, 0.293)
    disc = Point(0, 0).buffer(10.5, 64)
    halves = [disc.intersection(box(-20, -20, -0.3, 20)), disc.intersection(box(0.3, -20, 20, 20))]
    # two tanks side by side, 2 m between their walls, each in two halves: all four are tanks (a half is
    # tried with one neighbour at a time, so the other tank's near half does not spoil it)
    four = halves + [translate(h, 23.0, 0.0) for h in halves]
    assert four[1].distance(four[2]) < RP.ROUND_GAP_M
    assert RP.round_bodies([_on_screen(g, cam) for g in four], cam) == [True] * 4
    # a creek that passes a tank within the gap leaves it a tank, and is none itself
    creek = box(-60, 11.5, 60, 14.5)
    assert RP.round_bodies([_on_screen(disc, cam), _on_screen(creek, cam)], cam) == [True, False]
    # two tanks 10 m apart are two tanks; two ponds that are not round do not make one together
    assert RP.round_bodies([_on_screen(disc, cam), _on_screen(translate(disc, 31.0, 0.0), cam)], cam) == [True, True]
    ponds = [_on_screen(box(0, 0, 9, 9), cam), _on_screen(box(10, 0, 19, 9), cam)]
    assert RP.round_bodies(ponds, cam) == [False, False]
    # the screen squeezes the ground by the sine of the camera's elevation, and that is undone first: a disc
    # seen at 20 degrees is a flat ellipse on the screen and a tank; the same ellipse under a camera at 45
    # degrees would be a pond a third as wide as long, and none
    low = IsoCamera(54, 20, 0.293)
    assert RP.round_bodies([_on_screen(disc, low)], low) == [True]
    assert RP.round_bodies([_on_screen(disc, low)], cam) == [False]
    # and a metre is a metre at any scale of the map: the same tank at 1 m a pixel
    coarse = IsoCamera(54, 45, 1.0)
    assert RP.round_bodies([_on_screen(disc, coarse)], coarse) == [True]
    assert RP.round_bodies([_on_screen(disc, coarse)], cam) == [True]  # 6 m across read at 0.293 m: still small


# ---------------------------------------------------------------- body_water, a body at a time


def test_body_pieces_are_body_water_a_body_at_a_time():
    img, nhd, pwd = _scene()
    pond = box(200, 62, 280, 96)
    img[62:96, 200:280] = (70, 110, 128)
    none = np.zeros(img.shape[:2], bool)
    models = waterpaint.body_models(pwd + [pond], nhd, [(0, 0, img, None)])
    assert len(models) == 2
    pieces = RP.body_pieces(models, img, none, 0, 0)
    assert [g.equals(m[0]) for (g, _), m in zip(pieces, models)] == [True, True]
    together = pieces[0][1] | pieces[1][1]
    assert (together == waterpaint.body_water(models, img, none, 0, 0)).all()
    assert not (pieces[0][1] & pieces[1][1]).any()
    assert pieces[1][1][66:92, 204:276].all() and not pieces[1][1][:60].any()
    # a view that shows only one of them gives only that one, at the view's place
    part = RP.body_pieces(models, img[:, 180:], none[:, 180:], 180, 0)
    assert (part[-1][1] == pieces[1][1][:, 180:]).all()
    assert RP.body_pieces(models, img[150:], none[150:], 0, 150) == []
    assert RP.body_pieces([], img, none, 0, 0) == []


def test_body_shapes_are_the_polygons_body_models_looks_at():
    img, nhd, pwd = _scene()
    speck = box(10, 70, 20, 80)                                    # 100 px: under BODY_MIN_SAMPLES
    in_river = Polygon([(10, 10), (100, 10), (100, 50), (10, 50)])
    across = box(100, 40, 160, 90)                                 # half in the river: the half outside is a body
    shapes = RP.body_shapes(pwd + [speck, in_river, across], nhd)
    assert len(shapes) == 3 and shapes[0] is not None
    assert shapes[0].equals(pwd[0]) and shapes[1].equals(pwd[1]) and shapes[2].equals(box(100, 60, 160, 90))
    # without a river the polygons are the bodies themselves
    assert RP.body_shapes(pwd, Polygon()) == pwd
    # body_models gives a model to those of them that read as one surface (the canal; the polygon across the
    # bank, which lies on plain lawn; not the dry basin), and to no other polygon
    models = waterpaint.body_models(pwd + [speck, in_river, across], nhd, [(0, 0, img, None)])
    assert [any(m[0].equals(s) for m in models) for s in shapes] == [True, False, True] and len(models) == 2


# ---------------------------------------------------------------- the water the drawing drew
#
# The repaint paints where the render shows water; the model draws a body its own size and its own blue.
# Media's pool and pond came out 2 to 8 px wider than the render's water, in 92/164/211 and 48/129/181, and
# the repaint left a slate body in a bright blue ring (review of Nov. 25, R-meas-05, R-prod-02). The
# repaint's grow_into_drawn takes the drawn water with the body.

POOL_BLUE = (92, 164, 211)       # Media's pool as the model drew it
TANK_BLUE = (70, 112, 129)       # ... and its tanks
PAVING_BLUE = (98, 117, 129)     # the blue-grey the model gives shaded paving: a blue too
CREAM = (216, 200, 170)
GLINT = (227, 247, 253)


def _pond_drawn(drawn=(55, 135), render=(60, 130), blue=POOL_BLUE):
    """A 200 x 200 view of lawn: the drawing's pond (a square from drawn[0] to drawn[1]) and where the render
    shows its water (seed) and its polygon (inside), with the zone the polygon may grow into."""
    drawing = np.full((200, 200, 3), LAWN, np.uint8)
    drawing[drawn[0]:drawn[1], drawn[0]:drawn[1]] = blue
    seed = np.zeros((200, 200), bool)
    seed[render[0]:render[1], render[0]:render[1]] = True
    return drawing, seed, seed.copy(), waterpaint.spread(seed, RP.GROW_REACH_PX)


def _box_mask(y0, y1, x0, x1):
    m = np.zeros((200, 200), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_which_colours_a_drawing_may_use_for_water():
    blues = {"the pool": POOL_BLUE, "the pond": (48, 129, 181), "a tank": TANK_BLUE, "a creek": (90, 121, 131),
             "the repaint's own base": waterpaint.WATER_STYLE["base"], "shaded paving": PAVING_BLUE}
    others = {"lawn": LAWN, "cream": CREAM, "brick": (150, 62, 45), "grey paving": (150, 153, 154), "a glint": GLINT,
              "black": (10, 12, 14), "white": (245, 245, 245), "a red roof": (170, 60, 50), "olive water": CANAL}
    assert [n for n, c in blues.items() if not RP.drawn_blue(np.array([c], np.uint8))[0]] == []
    assert [n for n, c in others.items() if RP.drawn_blue(np.array([c], np.uint8))[0]] == []
    # a blue tint: an antialiased edge and a glint have one, cream and grey have none
    tinted = RP.drawn_blue(np.array([GLINT, (154, 182, 190), CREAM, (150, 153, 154)], np.uint8), RP.FRINGE_S_MIN)
    assert tinted.tolist() == [True, True, False, False]
    assert RP.drawn_blue(np.zeros((7, 5, 3), np.uint8)).shape == (7, 5)


def test_a_body_grows_into_the_water_the_drawing_drew_round_it():
    drawing, seed, inside, zone = _pond_drawn()
    body = RP.grow_into_drawn(seed, drawing, inside, zone)
    assert (body == _box_mask(55, 135, 55, 135)).all()  # the ring of 5 px is taken, and not a pixel of lawn
    # painted, the drawing has no blue left: one water colour
    out = waterpaint.apply(drawing, body)
    assert not (out == POOL_BLUE).all(-1).any() and (out[~body] == LAWN).all()
    # a body the model drew as lawn (or the render's water alone, where nothing was drawn): no growth
    lawn = np.full((200, 200, 3), LAWN, np.uint8)
    assert (RP.grow_into_drawn(seed, lawn, inside, zone) == seed).all()
    # a body drawn exactly as rendered stays as it is
    exact, seed2, inside2, zone2 = _pond_drawn(drawn=(60, 130))
    assert (RP.grow_into_drawn(seed2, exact, inside2, zone2) == seed2).all()
    # the render's water is never given up: a body the model drew smaller keeps the render's extent
    small, seed3, inside3, zone3 = _pond_drawn(drawn=(70, 120))
    assert (RP.grow_into_drawn(seed3, small, inside3, zone3) == seed3).all()


def test_the_growth_stops_at_the_reach_at_buildings_and_at_other_blues():
    reach = RP.GROW_REACH_PX
    # an arm of drawn water that runs 65 px past the polygon: taken as far as the zone, no further
    drawing, seed, inside, zone = _pond_drawn()
    drawing[90:100, 135:195] = POOL_BLUE
    body = RP.grow_into_drawn(seed, drawing, inside, zone)
    assert body[90:100, 135:130 + reach].all() and not body[:, 130 + reach:].any()
    # a building's grown silhouette over the ring: never repainted
    drawing, seed, inside, zone = _pond_drawn()
    roof = _box_mask(55, 135, 55, 58)
    body = RP.grow_into_drawn(seed, drawing, inside, zone, keep_out=roof)
    assert not (body & roof).any() and body[55:135, 58:135].all()
    # shaded paving beside the pool, a blue of its own: it is not the pool's water. (One pixel of it goes
    # with the body's edge, as any blue tint does.)
    drawing, seed, inside, zone = _pond_drawn()
    drawing[55:135, 135:160] = PAVING_BLUE
    body = RP.grow_into_drawn(seed, drawing, inside, zone)
    assert body[55:135, 55:135].all() and not body[:, 136:].any()
    # ... nor a tank's, though the two blues are near each other (off by 28 on one channel)
    drawing, seed, inside, zone = _pond_drawn(blue=TANK_BLUE)
    drawing[55:135, 135:160] = PAVING_BLUE
    body = RP.grow_into_drawn(seed, drawing, inside, zone)
    assert body[55:135, 55:135].all() and not body[:, 136:].any()
    # a puddle of the pool's own blue that does not touch the pond is not the pond
    drawing, seed, inside, zone = _pond_drawn()
    drawing[142:150, 60:80] = POOL_BLUE
    assert not RP.grow_into_drawn(seed, drawing, inside, zone)[138:].any()


def test_drawn_water_in_the_bodys_polygon_is_the_bodys_wherever_it_lies():
    # A tree stands in the pond's polygon: the render shows water on its left only (the canopy hides the
    # rest), the model drew water on both sides. The far side does not touch the render's water and is taken
    drawing, _, inside, zone = _pond_drawn(drawn=(60, 130))
    drawing[60:130, 90:98] = (40, 110, 40)
    seed = _box_mask(60, 130, 60, 90)
    body = RP.grow_into_drawn(seed, drawing, inside, zone)
    assert body[60:130, 98:130].all() and body[60:130, 60:90].all() and not body[60:130, 90:98].any()


def test_the_colours_are_sampled_inside_the_renders_water():
    # A tank: the render's water is a disc of 30 px, the model drew water to 33 px with a darker tone along
    # the render's edge, then the tank's wall as a dark ring. With the edge's tone among the body's colours
    # the ring was within reach of it, and the tank grew through its own wall
    ys, xs = np.mgrid[0:200, 0:200]
    r = np.hypot(xs - 100, ys - 100)
    drawing = np.full((200, 200, 3), (150, 140, 130), np.uint8)
    drawing[r < 37.5] = (40, 74, 92)        # the wall's ring
    drawing[r < 33.5] = TANK_BLUE
    drawing[(r > 29) & (r < 31.5)] = (59, 95, 112)
    seed = r < 30.5
    edge_share = ((r > 29) & seed).sum() / seed.sum()
    assert edge_share > RP.GROW_MIN_SHARE  # the edge's tone would be one of the main colours
    body = RP.grow_into_drawn(seed, drawing, seed.copy(), waterpaint.spread(seed, RP.GROW_REACH_PX))
    assert body[r < 33].all()                      # the drawn water
    assert not body[r > 35].any()                  # not the ring (its first pixel goes with the edge)


def test_glints_and_the_antialiased_edge_go_with_the_body():
    drawing, _, inside, zone = _pond_drawn()
    seed = _box_mask(70, 120, 70, 120)
    drawing[58:66, 80:100] = GLINT                 # a glint in the ring: water all round it
    drawing[55:63, 110:125] = GLINT                # a glint at the pond's edge: lawn above it
    drawing[135:160, 55:135] = (240, 240, 235)     # a white deck along the south side
    drawing[127:135, 52:55] = (240, 240, 235)      # a ladder at the west edge, its long side on land
    drawing[90:94, 55:135] = (150, 153, 154)       # a grey footbridge across
    seed[90:94] = False                            # (the render shows the bridge, not water)
    drawing[55:135, 135] = (154, 182, 190)         # the east edge, antialiased: half pool, half cream
    drawing[55:135, 136:140] = CREAM
    drawing[100:103, 58:61] = (120, 90, 60)        # a stray speck of 9 px in the ring
    drawing[110:116, 58:64] = (120, 90, 60)        # a thing of 36 px in the ring
    body = RP.grow_into_drawn(seed, drawing, inside, zone)
    assert body[58:66, 80:100].all() and body[55:63, 110:125].all(), "the glints stand in the water as white boxes"
    assert not body[135:160].any(), "the deck was taken for a glint"
    assert not body[127:135, 52:55].any(), "the ladder was taken for a glint"
    assert not body[90:94, 56:134].any(), "the bridge was taken"
    # (at the bridge's end the edge has no water beside it, and stays)
    assert body[55:90, 135].all() and body[94:135, 135].all() and not body[:, 136:].any(), "the antialiased edge"
    assert body[100:103, 58:61].all() and not body[110:116, 58:64].any(), "holes: a speck is filled, a thing is kept"
    assert (body & seed == seed).all()


def test_growing_never_gives_up_the_renders_water_nor_leaves_the_zone():
    rng = np.random.default_rng(11)
    for _ in range(20):
        drawing = rng.integers(0, 256, (120, 120, 3), dtype=np.uint8)
        drawing[30:90, 30:90] = np.clip(np.array(POOL_BLUE) + rng.integers(-10, 11, (60, 60, 3)), 0, 255)
        seed = np.zeros((120, 120), bool)
        seed[40:80, 40:80] = rng.random((40, 40)) < 0.9
        inside = _box_mask(40, 80, 40, 80)[:120, :120]
        zone = waterpaint.spread(inside, 12)
        keep_out = rng.random((120, 120)) < 0.02
        keep_out &= ~seed
        body = RP.grow_into_drawn(seed, drawing, inside, zone, keep_out)
        assert (body & seed == seed).all() and not (body & ~zone).any() and not (body & keep_out).any()
