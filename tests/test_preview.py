"""pixelmedia.preview: one frame around a place through the real renderer,
baseline prisms from the LiDAR, and the contact sheet.

The render tests drive headless Chromium on a synthetic ground image (no
tiles, no LiDAR); one test renders a real place of Media and skips when its
data is not on this machine."""

import json
import shutil
import uuid

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import MultiPolygon, Polygon, box

from pixelmedia import footprints, imagery, lidar, photogrid, preview, sources
from pixelmedia.photogrid import MosaicGrid
from pixelmedia.projection import REPO_ROOT, Frame, IsoCamera, load_config, local_frame

SIZE = 256
BASE, RED, BLUE = (90, 120, 60), (250, 40, 40), (40, 40, 250)
RES = 0.5


@pytest.fixture(scope="module")
def cfg():
    """Media's camera and origin under an area name of this run's own, so everything a render
    stages or writes lands in output/<that name>/ and is removed at the end."""
    cfg = {"name": f"_test_preview_{uuid.uuid4().hex[:10]}", "bbox_wgs84": [-75.3920, 39.9190, -75.3860, 39.9225],
           "projection_origin": [-75.3889, 39.9208], "max_height_m": 20, "camera_distance_m": 20000.0,
           "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024},
           "imagery_zoom": 19, "default_building_height_m": 7.0, "footprints": {}}
    yield cfg
    shutil.rmtree(REPO_ROOT / "output" / cfg["name"], ignore_errors=True)


@pytest.fixture(scope="module")
def ground(cfg):
    """(rgb, grid): 206 m of flat green around the origin with a red and a blue square painted on it."""
    frame = local_frame(cfg)
    cx, cy = photogrid.merc_px(frame.lon0, frame.lat0, 19)
    grid = MosaicGrid(19, int(cx) - 450, int(cy) - 450, 900, 900, frame)
    rgb = np.empty((900, 900, 3), np.uint8)
    rgb[:] = BASE
    rgb[400:440, 520:560] = RED
    rgb[520:560, 330:370] = BLUE
    return rgb, grid


HOUSE = {"id": np.int64(17), "h": np.float32(9.0), "color": [200, 200, 200],
         "polys": [[[[-21.0, 4.0], [-9.0, 4.0], [-9.0, 16.0], [-21.0, 16.0]]]]}
FAR_HOUSE = {"id": 18, "h": 9.0, "color": [200, 200, 200],
             "polys": [[[[500.0, 500.0], [510.0, 500.0], [510.0, 510.0]]]]}
TREE = [20.0, -12.0, 4.0]
CENTER = (-75.3889, 39.9208)  # the projection origin: local (0, 0)


def _screen(cfg, fr, e, n, h=0.0):
    """Where a local point lands in the picture of frame `fr`."""
    x, y = IsoCamera.from_config(cfg).world_to_screen(e, n, h)
    return float(x) - fr["x0"], float(y) - fr["y0"]


def _silhouette(cfg, fr, building, size):
    """The prism's outline in the picture, projected by Python: base ring, top ring and the wall quads."""
    from PIL import ImageDraw

    img = Image.new("L", (size, size))
    d = ImageDraw.Draw(img)
    ring = building["polys"][0][0]
    base = [_screen(cfg, fr, e, n, 0.0) for e, n in ring]
    top = [_screen(cfg, fr, e, n, float(building["h"])) for e, n in ring]
    d.polygon(base, fill=255)
    d.polygon(top, fill=255)
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        d.polygon([base[i], base[j], top[j], top[i]], fill=255)
    return np.asarray(img) > 127


def _grow(mask, r=1):
    for _ in range(r):
        p = np.pad(mask, 1)
        mask = np.zeros_like(mask)
        for dy in range(3):
            for dx in range(3):
                mask |= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return mask


# ------------------------------------------------------------------ frames and windows


def test_places_are_the_five_of_the_spec():
    assert list(preview.PLACES) == ["state_street", "courthouse", "east_state_twins", "lemon_street_nw",
                                    "glen_providence_edge"]
    assert preview.PLACES["state_street"] == (-75.38890, 39.91800)
    assert preview.PLACES["courthouse"] == (-75.39170, 39.91965)
    assert preview.PLACES["east_state_twins"] == (-75.38210, 39.91670)
    assert preview.PLACES["glen_providence_edge"] == (-75.3975, 39.9195)
    # the one picked here lies in the borough's north-west
    lon, lat = preview.PLACES["lemon_street_nw"]
    assert -75.3997 < lon < -75.3889 and 39.9208 < lat < 39.9296
    assert preview.place_lonlat("courthouse") == preview.PLACES["courthouse"]
    assert preview.place_lonlat((-75.39, 39.92)) == (-75.39, 39.92)
    with pytest.raises(KeyError, match="known: state_street"):
        preview.place_lonlat("city_hall")


def test_frame_is_centred_on_the_place_and_sits_on_whole_screen_pixels(cfg):
    cam = IsoCamera.from_config(cfg)
    for place, size in (("courthouse", 1024), ("east_state_twins", 640), ((-75.3901, 39.9213), 256)):
        fr = preview.frame_at(cfg, place, size)
        assert isinstance(fr["x0"], int) and isinstance(fr["y0"], int)
        lon, lat = preview.place_lonlat(place)
        x, y = _screen(cfg, fr, *local_frame(cfg).to_local(lon, lat))
        assert abs(x - size / 2) <= 0.5 and abs(y - size / 2) <= 0.5
        # the frustum of a lattice frame with that corner
        want = Frame(0, 0, fr["x0"], fr["y0"], size).frustum(cam.meters_per_pixel)
        assert {k: fr[k] for k in want} == pytest.approx(want)
    # north is to the upper left with Media's camera
    x0, y0 = _screen(cfg, fr, 0.0, 0.0)
    x1, y1 = _screen(cfg, fr, 0.0, 10.0)
    assert x1 < x0 and y1 < y0


def test_view_bounds_hold_the_frames_ground_and_what_reaches_into_it(cfg):
    cam = IsoCamera.from_config(cfg)
    fr = preview.frame_at(cfg, "courthouse", 1024)
    x0, y0 = fr["x0"], fr["y0"]
    e, n = cam.screen_to_ground([x0, x0 + 1024, x0 + 1024, x0], [y0, y0, y0 + 1024, y0 + 1024], 0.0)
    e0, n0, e1, n1 = preview.view_bounds(cfg, "courthouse")
    assert (e0, n0, e1, n1) == pytest.approx((e.min() - 20, n.min() - 20, e.max() + 20, n.max() + 20))  # max_height_m
    tight = preview.view_bounds(cfg, "courthouse", reach_m=0.0)
    assert tight == pytest.approx((e.min(), n.min(), e.max(), n.max()))
    assert 500 < tight[2] - tight[0] < 540 and 470 < tight[3] - tight[1] < 510  # 300 m across, 424 m deep, turned
    small = preview.view_bounds(cfg, "courthouse", 256, reach_m=0.0)
    assert (small[2] - small[0]) == pytest.approx((tight[2] - tight[0]) / 4, rel=0.01)


def test_scene_holds_only_what_the_view_can_show(cfg, ground):
    rgb, grid = ground
    trees = [TREE, [400.0, 400.0, 5.0], np.array([-140.0, 0.0, 6.0])]
    scene = preview.build_scene(cfg, CENTER, [HOUSE, FAR_HOUSE], trees, "output/x/ground.png", grid, SIZE)
    assert [b["id"] for b in scene["buildings"]] == [17] and scene["trees"] == [TREE]
    assert scene["frame_px"] == SIZE and len(scene["frames"]) == 1 and scene["meters_per_pixel"] == 0.293
    assert scene["camera"] == IsoCamera.from_config(cfg).three_js_params(20000.0)
    g = scene["ground"]
    assert g["image"] == "output/x/ground.png" and g["extent_m"] == pytest.approx(list(grid.bounds_local()))
    assert g["uv_poly"]["u"] == pytest.approx(grid.uv_poly()[0])
    json.dumps(scene, default=preview._jsonable)  # numpy ids and heights do not stop the scene being written
    # the tint of the tree balls: as the area's scenes have it. A preview holds the trees of one view, so by
    # the list's order a ball would not have the tint it has in the map's frames; with the config's
    # "tree_tint": "position" the preview's scene says so, as the build's does (R-facades-trees-11)
    assert "tree_tint" not in scene
    by_place = preview.build_scene({**cfg, "tree_tint": "position"}, CENTER, [HOUSE], trees, "output/x/ground.png", grid, SIZE)
    assert by_place["tree_tint"] == "position" and {k: v for k, v in by_place.items() if k != "tree_tint"} == scene
    assert "tree_tint" not in preview.build_scene({**cfg, "tree_tint": "order"}, CENTER, [HOUSE], trees, "x.png", grid, SIZE)
    # a building that straddles the edge of the view is in; one a metre outside is not; a tree is in
    # as far as its crown reaches
    e0, n0, e1, n1 = preview.view_bounds(cfg, CENTER, SIZE)

    def block(west, east):
        return {"id": f"{west - e0:+.0f}", "h": 5.0, "color": [1, 2, 3], "polys": [[[[west, 0.0], [east, 0.0], [east, 4.0]]]]}

    edge = [block(e0 - 6, e0 + 1), block(e0 - 6, e0 - 1), block(e1 - 1, e1 + 6), block(e1 + 1, e1 + 6)]
    crowns = [[e0 - 3.0, 0.0, 4.0], [e0 - 5.0, 0.0, 4.0], [0.0, n1 + 3.0, 4.0], [0.0, n1 + 5.0, 4.0]]
    scene = preview.build_scene(cfg, CENTER, edge, crowns, "x.png", grid, SIZE)
    assert [b["id"] for b in scene["buildings"]] == ["-6", f"{e1 - 1 - e0:+.0f}"]
    assert scene["trees"] == [crowns[0], crowns[2]]
    # the UV fit puts a known pixel of the image where render.js will look for it
    e, n = grid.px_to_local(540.0, 420.0)
    terms = np.array([e, n, 1.0, e * e, e * n, n * n])
    assert terms @ g["uv_poly"]["u"] * 900 == pytest.approx(540.0, abs=1e-3)
    assert (1 - terms @ g["uv_poly"]["v"]) * 900 == pytest.approx(420.0, abs=1e-3)


def test_a_building_the_renderer_cannot_draw_is_refused_before_the_browser_starts(cfg, ground):
    rgb, grid = ground
    good = {"id": 5, "h": 6.0, "color": [10, 20, 30], "polys": HOUSE["polys"]}
    facade = {"s": 1, "w": [150, 80, 60], "g": [40, 50, 60], "f": 3.0, "p": 2.0, "b": 4}
    with_facade = {"id": 6, "h": 6.0, "polys": HOUSE["polys"], "facade": facade}
    preview.check_items([good, {**good, "z0": 2.0, "roof_rgb": (90, 90, 90)}, with_facade], [TREE])
    for bad, message in (({**good, "h": 0.0}, "above its base"), ({**good, "h": 3.0, "z0": 3.0}, "above its base"),
                         ({**good, "h": float("nan")}, "above its base"), ({**good, "color": None}, "color must be"),
                         ({**good, "color": [1, 2]}, "color must be"), ({**good, "polys": []}, "polys must be"),
                         ({**good, "polys": [[[[0, 0], [1, 1]]]]}, "polys must be"),
                         ({**good, "roof_rgb": [300, 0, 0]}, "roof_rgb must be"),
                         ({**with_facade, "facade": {"s": 1, "w": [1, 2, 3]}}, "facades.compact")):
        with pytest.raises(ValueError, match=f"building .*{message}"):
            preview.check_items([bad], [])
    with pytest.raises(ValueError, match="positive radius"):
        preview.check_items([], [[0.0, 0.0, 0.0]])
    # an outline that crosses itself (a roof tier's contour, rounded to a centimetre) can be drawn, so it passes
    # unless the caller asks for valid polygons: a consumer that overlays scene polygons cannot use it
    bow_tie = {**good, "id": 7, "polys": [[[[0, 0], [4, 4], [4, 0], [0, 4]]]]}
    hole_outside = {**good, "id": 8, "polys": [[[[0, 0], [4, 0], [4, 4], [0, 4]], [[6, 6], [7, 6], [7, 7]]]]}
    repeated_corner = {**good, "id": 9, "polys": [[[[0, 0], [4, 0], [4, 0], [4, 4], [0, 4]]]]}
    preview.check_items([good, bow_tie, hole_outside, repeated_corner], [TREE])
    preview.check_items([good, with_facade, repeated_corner], [TREE], valid=True)
    with pytest.raises(ValueError, match=r"building 7.*not a valid polygon.*[Ss]elf-intersection"):
        preview.check_items([good, bow_tie], [], valid=True)
    with pytest.raises(ValueError, match=r"building 8.*not a valid polygon"):
        preview.check_items([hole_outside], [], valid=True)
    # render() checks what is in view, and only that
    with pytest.raises(ValueError, match="building 5.*above its base"):
        preview.render(cfg, "unit3", center=CENTER, buildings=[{**good, "h": -1.0}], ground=ground, size_px=64)
    far = {**good, "h": -1.0, "polys": FAR_HOUSE["polys"]}
    assert preview.build_scene(cfg, CENTER, [far], [], "x.png", grid, 64)["buildings"] == []


# ------------------------------------------------------------------ rendering


@pytest.fixture(scope="module")
def shots(cfg, ground):
    color = preview.render(cfg, "unit", center=CENTER, buildings=[HOUSE, FAR_HOUSE], trees=[TREE], ground=ground,
                           size_px=SIZE, label="spot")
    mask = preview.render(cfg, "unit", center=CENTER, buildings=[HOUSE, FAR_HOUSE], trees=[TREE], ground=ground,
                          size_px=SIZE, mode="mask", label="spot")
    return color, mask


def test_render_writes_into_the_experiments_own_folder_and_leaves_no_staging(cfg, shots):
    color, mask = shots
    folder = REPO_ROOT / "output" / cfg["name"] / "preview" / "unit"
    assert color == folder / "spot_color.png" and mask == folder / "spot_mask.png"
    assert sorted(p.name for p in folder.iterdir()) == ["spot_color.png", "spot_mask.png"]
    assert Image.open(color).size == (SIZE, SIZE) and Image.open(mask).size == (SIZE, SIZE)
    stage = REPO_ROOT / "output" / cfg["name"] / "preview" / "_stage"
    assert stage.is_dir() and list(stage.iterdir()) == [], "each call's scene and ground image are removed"


def test_buildings_stand_where_the_projection_puts_them(cfg, shots):
    fr = preview.frame_at(cfg, CENTER, SIZE)
    rendered = np.asarray(Image.open(shots[1]).convert("L")) > 127
    expected = _silhouette(cfg, fr, HOUSE, SIZE)
    assert 2000 < expected.sum() < 6000
    union = np.count_nonzero(rendered | expected)
    assert np.count_nonzero(rendered & expected) / union > 0.93
    # no pixel of either is more than one pixel from the other: nothing shifted, nothing missing, no far house
    assert not (rendered & ~_grow(expected)).any() and not (expected & ~_grow(rendered)).any()


def test_the_ground_is_the_image_passed_in_and_lies_where_its_grid_says(cfg, ground, shots):
    rgb, grid = ground
    fr = preview.frame_at(cfg, CENTER, SIZE)
    got = np.asarray(Image.open(shots[0]).convert("RGB")).astype(int)
    # every pixel's ground point, looked up in the image by Python
    cam = IsoCamera.from_config(cfg)
    xs, ys = np.meshgrid(fr["x0"] + np.arange(SIZE) + 0.5, fr["y0"] + np.arange(SIZE) + 0.5)
    e, n = cam.screen_to_ground(xs, ys, 0.0)
    want = photogrid.sample(rgb, *grid.local_to_px(e, n))
    # away from the house and the tree (a 4 m ball, its top 9.5 m up)
    tx, ty = _screen(cfg, fr, TREE[0], TREE[1], 1.5 + 1.1 * TREE[2])
    covered = _grow(_silhouette(cfg, fr, HOUSE, SIZE), 2) | (np.hypot(xs - fr["x0"] - tx, ys - fr["y0"] - ty) < 22)
    # and away from the squares' own edges, where a pixel is a blend of two colours
    flat = np.ones((SIZE, SIZE), bool)
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            flat &= (np.roll(want, (dy, dx), (0, 1)) == want).all(axis=2)
    check = flat & ~covered
    assert check.mean() > 0.7
    assert np.abs(got - want)[check].max() <= 3, "the ground shows the image, colour for colour"
    seen = {tuple(c) for c in want[check]}
    assert seen == {BASE, RED, BLUE}, "both painted squares are in view, so their places are checked"
    # the squares are where the grid says, not mirrored: the red one is north-east of the blue one
    rx, ry = _screen(cfg, fr, *grid.px_to_local(540.0, 420.0))
    bx, by = _screen(cfg, fr, *grid.px_to_local(350.0, 540.0))
    assert tuple(got[round(ry), round(rx)]) == pytest.approx(RED, abs=3)
    assert tuple(got[round(by), round(bx)]) == pytest.approx(BLUE, abs=3)
    assert ry < by


def test_roofs_wear_the_ground_image_and_walls_and_trees_are_drawn(cfg, shots):
    fr = preview.frame_at(cfg, CENTER, SIZE)
    got = np.asarray(Image.open(shots[0]).convert("RGB")).astype(int)
    # the roof's centre shows the ground image at its plan position (flat green), lifted 9 m
    x, y = _screen(cfg, fr, -15.0, 10.0, 9.0)
    assert tuple(got[round(y), round(x)]) == pytest.approx(BASE, abs=3)
    # the walls are the building's lit colour, not the ground's
    house = _silhouette(cfg, fr, HOUSE, SIZE)
    walls = house & (np.abs(got - np.array(BASE)).max(axis=2) > 40)
    assert 500 < walls.sum() < house.sum()
    grey = got[walls]
    assert np.abs(grey[:, 0] - grey[:, 2]).mean() < 40 and grey.mean() > 110
    # the tree is a green ball where its crown should be
    tx, ty = _screen(cfg, fr, TREE[0], TREE[1], 1.5 + 1.1 * TREE[2])
    r, g, b = got[round(ty), round(tx)]
    assert g > r and g > b and tuple(got[round(ty), round(tx)]) != BASE


def test_render_by_place_name_default_label_and_custom_folder(cfg, ground, tmp_path, monkeypatch):
    rgb, grid = ground
    monkeypatch.setitem(preview.PLACES, "test_origin", CENTER)
    out = preview.render(cfg, "unit2", "test_origin", ground=ground, size_px=64, out_dir=tmp_path)
    assert out == tmp_path / "test_origin_color.png" and Image.open(out).size == (64, 64)
    assert np.abs(np.asarray(Image.open(out).convert("RGB")).astype(int) - BASE).max() <= 3  # bare ground
    named = preview.render(cfg, "unit2", center=CENTER, ground=ground, size_px=64, out_dir=tmp_path)
    assert named.name == "-75.38890_39.92080_color.png"
    with pytest.raises(ValueError, match="one of the two"):
        preview.render(cfg, "unit2", "test_origin", center=CENTER, ground=ground)
    with pytest.raises(ValueError, match="one of the two"):
        preview.render(cfg, "unit2", ground=ground)
    with pytest.raises(ValueError, match="mode"):
        preview.render(cfg, "unit2", "test_origin", ground=ground, mode="depth")
    with pytest.raises(ValueError, match="uint8 RGB array"):
        preview.render(cfg, "unit2", "test_origin", ground=(rgb[:, :, 0], grid))
    with pytest.raises(ValueError, match="does not reach"):
        preview.render(cfg, "unit2", "courthouse", ground=ground, size_px=64)


def test_a_media_place_renders_with_the_photo_as_fetched():
    media = load_config("media_borough")
    manifest = sources.RAW / "MANIFEST.json"
    if not manifest.exists() or imagery.manifest_key(media) not in json.loads(manifest.read_text()):
        pytest.skip("Media's imagery is not on this machine")
    if not lidar.grid_cache_path(media).exists() or not footprints.buildings_path(media).exists():
        pytest.skip("Media's LiDAR grid or footprints are not on this machine")
    win = MosaicGrid.for_area(media).window_of_bounds(preview.view_bounds(media, "state_street", SIZE))
    if not (imagery.tiles_dir(media) / f"{win.y0 // 256}_{win.x0 // 256}.jpg").exists():
        pytest.skip("Media's imagery tiles are not on this machine")
    name = f"_test_{uuid.uuid4().hex[:10]}"
    try:
        buildings = preview.baseline_buildings(media, preview.view_bounds(media, "state_street", SIZE))
        assert 20 < len(buildings) < 200 and all(set(b) == {"id", "h", "color", "polys"} for b in buildings)
        out = preview.render(media, name, "state_street", buildings=buildings, size_px=SIZE)
        got = np.asarray(Image.open(out).convert("RGB")).astype(float)
        assert out == REPO_ROOT / "output" / "media_borough" / "preview" / name / "state_street_color.png"
        # the photo, projected by Python, is what the frame shows between the buildings
        fr = preview.frame_at(media, "state_street", SIZE)
        cam = IsoCamera.from_config(media)
        xs, ys = np.meshgrid(fr["x0"] + np.arange(SIZE) + 0.5, fr["y0"] + np.arange(SIZE) + 0.5)
        e, n = cam.screen_to_ground(xs, ys, 0.0)
        want = photogrid.sample(win.read(), *win.local_to_px(e, n), "bilinear")
        mask = np.asarray(Image.open(preview.render(media, name, "state_street", buildings=buildings, size_px=SIZE,
                                                    mode="mask")).convert("L")) > 127
        open_ground = ~_grow(mask, 2)
        a, b = got.mean(axis=2)[open_ground], want.mean(axis=2)[open_ground]
        assert open_ground.mean() > 0.2 and np.corrcoef(a, b)[0, 1] > 0.99
    finally:
        shutil.rmtree(REPO_ROOT / "output" / "media_borough" / "preview" / name, ignore_errors=True)


# ------------------------------------------------------------------ baseline buildings


SHADED = box(-40.0, 20.0, -30.0, 28.0)  # a house wholly under a crown
THICKET = box(-40.0, -30.0, -30.0, -22.0)  # a footprint with branches over it and nothing on it


def _lidar(shape=(240, 260), level=60.0):
    """(dsm, ground, origin, house, low): flat ground with a 10 x 8 m house 8 m high and a crown
    over a third of its roof, a second house wholly under a crown, a footprint with only branches
    over it, and an empty lot. `low` is the lowest class-1 return: the roof under the branches."""
    origin = (-65.0, 60.0)
    ground = np.full(shape, level, np.float32)
    dsm = ground.copy()
    low = np.full(shape, np.nan, np.float32)

    def cells(geom):
        e0, n0, e1, n1 = geom.bounds
        return (slice(int((origin[1] - n1) / RES), int((origin[1] - n0) / RES)),
                slice(int((e0 - origin[0]) / RES), int((e1 - origin[0]) / RES)))

    house = box(-10.0, -4.0, 0.0, 4.0)
    for roofed in (house, SHADED):
        dsm[cells(roofed)] = low[cells(roofed)] = level + 8.0
        ground[cells(roofed)] = np.nan
    dsm[cells(box(-10.0, 1.5, 0.0, 4.0))] = level + 15.0  # bare branches over the north third
    dsm[cells(SHADED)] = level + 15.0  # and over all of the second house
    dsm[cells(THICKET)] = level + 12.0
    low[cells(THICKET)] = level + 0.4  # twigs near the ground: no roof under these branches
    return dsm, ground, origin, house, low


def test_roof_height_is_the_median_surface_above_the_footprints_base():
    dsm, ground, origin, house, low = _lidar()
    assert preview.roof_height(house, dsm, ground, origin, RES) == pytest.approx(8.0, abs=0.01)
    assert preview.roof_height(box(20, 20, 30, 28), dsm, ground, origin, RES) == pytest.approx(0.0, abs=0.01)
    assert preview.roof_height(box(900, 900, 910, 908), dsm, ground, origin, RES) is None  # off the grid
    walled_in = np.full_like(ground, np.nan)  # no ground return in the ring around it: no base
    assert preview.roof_height(house, dsm, walled_in, origin, RES) is None


def test_roof_height_looks_under_bare_branches_when_given_the_lowest_returns():
    dsm, ground, origin, house, low = _lidar()
    # the highest return alone draws the shaded house as high as its tree
    assert preview.roof_height(SHADED, dsm, ground, origin, RES) == pytest.approx(15.0, abs=0.01)
    assert preview.roof_height(SHADED, dsm, ground, origin, RES, low) == pytest.approx(8.0, abs=0.01)
    # a roof seen from above is the same either way, and so is one with a crown over a third of it
    assert preview.roof_height(house, dsm, ground, origin, RES, low) == pytest.approx(8.0, abs=0.01)
    # branches over nothing: under a metre, which prisms() treats as no building
    assert preview.roof_height(THICKET, dsm, ground, origin, RES, low) == pytest.approx(0.4, abs=0.01)
    assert preview.roof_height(THICKET, dsm, ground, origin, RES) == pytest.approx(12.0, abs=0.01)
    # a gap smaller than CROWN_GAP_M is a roof's own relief: the highest return stands
    close = np.where(np.isfinite(low), low, dsm) - 1.5
    assert preview.roof_height(house, dsm, ground, origin, RES, close) == pytest.approx(8.0, abs=0.01)
    got = preview.prisms([(1, SHADED), (2, THICKET)], dsm, ground, origin, RES, 7.0, low=low)
    assert [b["h"] for b in got] == [8.0, 7.0]


def test_prisms_are_scene_buildings_with_lidar_heights_or_the_default():
    dsm, ground, origin, house, _ = _lidar()
    courtyard = Polygon([(20, -30), (40, -30), (40, -10), (20, -10)], [[(26, -24), (34, -24), (34, -16), (26, -16)]])
    two = MultiPolygon([box(-50, -40, -44, -34), box(-40, -40, -34, -34)])
    fps = [(101, house), (102, box(20, 20, 30, 28)), (103, box(900, 900, 910, 908)), (104, courtyard), (105, two)]
    got = preview.prisms(fps, dsm, ground, origin, RES, 7.0)
    assert [b["id"] for b in got] == [101, 102, 103, 104, 105]
    assert all(set(b) == {"id", "h", "color", "polys"} and b["color"] == list(preview.NEUTRAL_WALL) for b in got)
    assert got[0]["h"] == 8.0, "the house: its roof, not the crown over a third of it"
    assert got[1]["h"] == 7.0, "an empty lot (nothing 1 m above its base) gets the default, like the scene build"
    assert got[2]["h"] == 7.0, "off the grid: the default"
    assert got[0]["polys"] == [[[[0.0, -4.0], [0.0, 4.0], [-10.0, 4.0], [-10.0, -4.0]]]], "one unclosed ring"
    assert len(got[3]["polys"]) == 1 and len(got[3]["polys"][0]) == 2 and len(got[3]["polys"][0][1]) == 4
    assert len(got[4]["polys"]) == 2
    assert preview.prisms(fps[:1], dsm, ground, origin, RES, 7.0, color=(1, 2, 3))[0]["color"] == [1, 2, 3]
    json.dumps(got)


def test_baseline_buildings_reads_the_composite_and_the_cached_grid(cfg, tmp_path, monkeypatch):
    dsm, ground, origin, house, low = _lidar()
    frame = local_frame(cfg)

    def feature(objectid, geom):
        lon, lat = frame.to_wgs84(*np.asarray(geom.exterior.coords).T)
        return {"type": "Feature", "properties": {"objectid": objectid},
                "geometry": {"type": "Polygon", "coordinates": [list(map(list, zip(lon, lat)))]}}

    monkeypatch.setattr(footprints, "PROCESSED", tmp_path)
    footprints.buildings_path(cfg).write_text(json.dumps({"type": "FeatureCollection", "features": [
        feature(700000001, house), feature(700000002, box(20, 20, 30, 28)), feature(700000003, SHADED)]}))
    calls = []

    def layers(c, members):
        calls.append(tuple(members))
        return {"dsm": dsm, "ground": ground, "low": low, "origin": origin, "res": RES}

    monkeypatch.setattr(lidar, "load_layers", layers)
    monkeypatch.setattr(preview, "_BASELINE", {})
    got = preview.baseline_buildings(cfg)
    assert [(b["id"], b["h"]) for b in got] == [(700000001, 8.0), (700000002, 7.0), (700000003, 8.0)]
    assert np.allclose(got[0]["polys"][0][0], [[0, -4], [0, 4], [-10, 4], [-10, -4]], atol=0.011)
    # a window keeps the footprints that touch it; the grids are read once
    assert [b["id"] for b in preview.baseline_buildings(cfg, (-30, -10, -5, 10))] == [700000001]
    assert [b["id"] for b in preview.baseline_buildings(cfg, (15, 15, 100, 100))] == [700000002]
    assert preview.baseline_buildings(cfg, (200, 200, 300, 300)) == []
    assert calls == [("dsm", "ground", "low")]
    # the dicts are the caller's to change: the next call is not affected
    got[0]["h"], got[0]["facade"] = 99.0, {"s": 1}
    assert preview.baseline_buildings(cfg)[0] == {"id": 700000001, "h": 8.0, "color": list(preview.NEUTRAL_WALL),
                                                  "polys": got[0]["polys"]}


# ------------------------------------------------------------------ contact sheet


def test_sheet_lays_out_labelled_images(tmp_path):
    red = Image.new("RGB", (100, 100), (200, 0, 0))
    green = np.full((50, 100, 3), (0, 200, 0), np.uint8)
    Image.new("RGB", (100, 100), (0, 0, 200)).save(tmp_path / "blue.png")
    out = preview.sheet([red, green, tmp_path / "blue.png"], ["before", "after", "a third one"],
                        tmp_path / "s" / "sheet.png", cols=2)
    assert out == tmp_path / "s" / "sheet.png"
    sheet = np.asarray(Image.open(out).convert("RGB")).astype(int)
    pad, strip = 4, 14 + 8
    assert sheet.shape == (2 * (100 + strip + pad) + pad, 2 * (100 + pad) + pad, 3)
    background = sheet[0, 0]
    assert tuple(sheet[pad + strip + 50, pad + 50]) == (200, 0, 0)
    assert tuple(sheet[pad + strip + 25, pad + 104 + 50]) == (0, 200, 0)
    assert tuple(sheet[pad + strip + 80, pad + 104 + 50]) == tuple(background), "the half-height image keeps its shape"
    assert tuple(sheet[pad + 126 + strip + 50, pad + 50]) == (0, 0, 200)
    # each image has its label above it
    for x, y in ((pad, pad), (pad + 104, pad), (pad, pad + 126)):
        assert (sheet[y:y + strip, x:x + 100] != background).any()
    assert (sheet[pad + 126:pad + 126 + strip, pad + 104:] == background).all(), "no fourth label"


def test_sheet_fits_long_labels_and_scales_down_to_the_cell(tmp_path):
    big = Image.new("RGB", (400, 200), (10, 200, 10))
    out = preview.sheet([big, big], ["x" * 200, "short"], tmp_path / "sheet.png", cell_px=100)
    sheet = np.asarray(Image.open(out).convert("RGB")).astype(int)
    assert sheet.shape[1] == 2 * 104 + 4, "two cells of 100 px in one row"
    background = sheet[0, 0]
    assert (sheet[:, 100 + 4:100 + 8] == background).all(), "the long label stops at its own cell"
    assert tuple(sheet[4 + 22 + 25, 4 + 50]) == (10, 200, 10) and tuple(sheet[4 + 22 + 60, 4 + 50]) == tuple(background)
    with pytest.raises(ValueError, match="2 images but 1 labels"):
        preview.sheet([big, big], ["only one"], tmp_path / "x.png")
