"""pixelmedia.photogrid: the mosaic's pixel lattice, its mapping to local
meters, and resampling to and from the LiDAR lattice.

Everything here runs on synthetic tiles and rasters. The scene build's own
functions (scripts/05_build_scene.py, loaded by path) are the reference for
the pixels and for the coordinates."""

import importlib.util
import json
import math

import numpy as np
import pytest
from PIL import Image

from pixelmedia import imagery, photogrid, sources
from pixelmedia.photogrid import MosaicGrid, lidar_to_mosaic, mosaic_to_lidar, sample
from pixelmedia.projection import REPO_ROOT, load_config, local_frame

Z = 19
# Three by two tiles at the north-east corner of Media's mosaic: 1.2 km east
# of the projection origin, where the two lattices are visibly not parallel
TX, TY = (152370, 152372), (198614, 198615)
CLIPPED = {"name": "t_photo", "bbox_wgs84": [-75.399685, 39.911963, -75.378087, 39.929568],
           "projection_origin": [-75.3889, 39.9208], "imagery_zoom": Z, "imagery": {"service": "TEST_2021"},
           "clip_frames_to_area": True}
UNCLIPPED = {**CLIPPED, "name": "t_photo_whole", "clip_frames_to_area": False}
RES = 0.5


def _script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def build_scene():
    return _script("05_build_scene.py")


@pytest.fixture
def raw(tmp_path, monkeypatch, build_scene):
    """A data/raw with noise tiles for TX x TY and a manifest entry for both configs."""
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    rng = np.random.default_rng(7)
    tiles = imagery.tiles_dir(CLIPPED)
    tiles.mkdir(parents=True)
    for ty in range(TY[0], TY[1] + 1):
        for tx in range(TX[0], TX[1] + 1):
            Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(tiles / f"{ty}_{tx}.jpg",
                                                                                     quality=90)
    entry = {"tile_x_range": list(TX), "tile_y_range": list(TY)}
    (tmp_path / "MANIFEST.json").write_text(json.dumps({imagery.manifest_key(c): entry for c in (CLIPPED, UNCLIPPED)}))
    return tmp_path


def _grid(width=768, height=512):
    """The grid of TX x TY without any tiles: geometry only."""
    return MosaicGrid(Z, TX[0] * 256, TY[0] * 256, width, height, local_frame(CLIPPED), tiles_dir=None)


def _lattice(grid, margin_m=6.0):
    """(origin, shape) of a 0.5 m lattice that covers `grid` with a margin, off the pixel lattice."""
    e0, n0, e1, n1 = grid.bounds_local()
    origin = (math.floor(e0 - margin_m) + 0.13, math.ceil(n1 + margin_m) - 0.21)
    shape = (int((origin[1] - n0 + margin_m) / RES), int((e1 + margin_m - origin[0]) / RES))
    return origin, shape


def _centres(origin, shape):
    e = origin[0] + (np.arange(shape[1]) + 0.5) * RES
    n = origin[1] - (np.arange(shape[0]) + 0.5) * RES
    return np.meshgrid(e, n)


# ------------------------------------------------------------------ the pixels


def test_read_is_the_scene_builds_mosaic_pixel_for_pixel(raw, build_scene):
    grid = MosaicGrid.for_area(CLIPPED)
    mosaic, origin_px, z = build_scene.build_mosaic(CLIPPED)
    assert (grid.width, grid.height) == mosaic.size == (768, 512)
    assert grid.origin_px == origin_px and grid.zoom == z and grid.shape == (512, 768)
    photo = grid.read()
    assert photo.dtype == np.uint8 and np.array_equal(photo, np.asarray(mosaic))
    assert photo.std() > 50, "the tiles are noise, so equal arrays mean equal placement"

    # an explicit tile range, as the tiled scene build asks for
    part = (TX[0] + 1, TX[1], TY[1], TY[1])
    assert np.array_equal(MosaicGrid.for_area(CLIPPED, part).read(),
                          np.asarray(build_scene.build_mosaic(CLIPPED, part)[0]))

    # a tile outside the fetched ground does not exist: grey in both
    (imagery.tiles_dir(CLIPPED) / f"{TY[0]}_{TX[1]}.jpg").unlink()
    photo = MosaicGrid.for_area(CLIPPED).read()
    assert np.array_equal(photo, np.asarray(build_scene.build_mosaic(CLIPPED)[0]))
    assert (photo[:256, 512:] == 128).all()

    # an unclipped area must have every tile: both refuse
    with pytest.raises(FileNotFoundError):
        build_scene.build_mosaic(UNCLIPPED)
    with pytest.raises(FileNotFoundError):
        MosaicGrid.for_area(UNCLIPPED).read()


def test_unclipped_area_reads_the_same_tiles(raw, build_scene):
    grid = MosaicGrid.for_area(UNCLIPPED)
    assert not grid.missing_ok and grid.fill == (0, 0, 0)
    assert np.array_equal(grid.read(), np.asarray(build_scene.build_mosaic(UNCLIPPED)[0]))


def test_a_window_reads_a_crop_and_opens_only_its_own_tiles(raw):
    grid = MosaicGrid.for_area(UNCLIPPED)
    whole = grid.read()
    win = grid.window(200, 130, 400, 300)  # straddles four tiles
    assert win.origin_px == (grid.x0 + 200, grid.y0 + 130) and win.shape == (300, 400)
    assert np.array_equal(win.read(), whole[130:430, 200:600])
    assert np.array_equal(whole[win.slices_in(grid)], win.read())
    # inside one tile: the other five may be gone, even for an area that must be complete
    one = grid.window(256 + 10, 256 + 20, 100, 50)
    for path in imagery.tiles_dir(UNCLIPPED).glob("*.jpg"):
        if path.name != f"{TY[1]}_{TX[0] + 1}.jpg":
            path.unlink()
    assert np.array_equal(one.read(), whole[276:326, 266:366])


def test_no_manifest_entry_is_named(raw):
    with pytest.raises(KeyError, match="03_fetch_imagery"):
        MosaicGrid.for_area({**CLIPPED, "name": "elsewhere"})
    with pytest.raises(ValueError, match="no tiles_dir"):
        _grid().read()


def test_media_mosaic_on_disk_matches_the_scene_build(build_scene):
    cfg = load_config("media_borough")
    manifest = sources.RAW / "MANIFEST.json"
    if not manifest.exists() or imagery.manifest_key(cfg) not in json.loads(manifest.read_text()):
        pytest.skip("Media's imagery manifest entry is not on this machine")
    grid = MosaicGrid.for_area(cfg)
    part = (grid.x0 // 256 + 20, grid.x0 // 256 + 21, grid.y0 // 256 + 22, grid.y0 // 256 + 22)
    if not all((imagery.tiles_dir(cfg) / f"{part[2]}_{x}.jpg").exists() for x in part[:2]):
        pytest.skip("Media's imagery tiles are not on this machine")
    assert grid.shape == (11264, 11264)
    mosaic, origin_px, _ = build_scene.build_mosaic(cfg, part)
    sub = MosaicGrid.for_area(cfg, part)
    assert sub.origin_px == origin_px and np.array_equal(sub.read(), np.asarray(mosaic))
    win = grid.window(20 * 256 + 100, 22 * 256 + 30, 300, 200)
    assert np.array_equal(win.read(), np.asarray(mosaic)[30:230, 100:400])


# ------------------------------------------------------------------ coordinates


def test_conversions_agree_with_the_scene_build(build_scene):
    grid = _grid()
    frame = local_frame(CLIPPED)
    scalar, vector = build_scene.mosaic_px_funcs(frame, grid.origin_px, Z)
    rng = np.random.default_rng(3)
    e, n = rng.uniform(-1400, 1400, 5000), rng.uniform(-1400, 1400, 5000)
    x, y = grid.local_to_px(e, n)
    vx, vy = vector(e, n)
    assert np.abs(x - vx).max() < 1e-6 and np.abs(y - vy).max() < 1e-6  # "well under a hundredth of a pixel"
    assert scalar(e[0], n[0]) == pytest.approx((x[0], y[0]), abs=1e-6)
    lon, lat = frame.to_wgs84(e, n)
    mx, my = build_scene.merc_px(lon, lat, Z)
    lx, ly = grid.lonlat_to_px(lon, lat)
    assert np.abs(lx - (mx - grid.x0)).max() < 1e-6 and np.abs(ly - (my - grid.y0)).max() < 1e-6
    # and back
    e2, n2 = grid.px_to_local(x, y)
    assert np.abs(e2 - e).max() < 1e-6 and np.abs(n2 - n).max() < 1e-6
    lon2, lat2 = grid.px_to_lonlat(x, y)
    assert np.abs(lon2 - lon).max() < 1e-10 and np.abs(lat2 - lat).max() < 1e-10
    # a window measures from its own corner
    win = grid.window(100, 40, 50, 60)
    wx, wy = win.local_to_px(e, n)
    assert np.allclose(wx, x - 100, atol=1e-7) and np.allclose(wy, y - 40, atol=1e-7)


def test_pixel_centres_and_the_pixel_a_point_falls_in():
    grid = _grid(40, 30)
    e, n = grid.centers_local()
    assert e.shape == n.shape == (30, 40)
    x, y = grid.local_to_px(e, n)
    cols, rows = np.meshgrid(np.arange(40), np.arange(30))
    assert np.abs(x - (cols + 0.5)).max() < 1e-6 and np.abs(y - (rows + 0.5)).max() < 1e-6
    assert np.array_equal(np.floor(x).astype(int), cols) and np.array_equal(np.floor(y).astype(int), rows)
    # x grows east, y grows south
    assert e[0, -1] > e[0, 0] and n[-1, 0] < n[0, 0]
    ce, cn = grid.px_to_local(0.5, 0.5)
    assert (float(ce), float(cn)) == pytest.approx((e[0, 0], n[0, 0]), abs=1e-9)


def test_pixels_are_not_square_and_the_lattices_are_not_parallel():
    grid = _grid()
    dx, dy = grid.pixel_size_m
    # zoom 19 at 39.93 N: Web Mercator stretches east-west and north-south differently on the ellipsoid
    assert dx == pytest.approx(0.22927, abs=2e-5) and dy == pytest.approx(0.22837, abs=2e-5)
    assert dx / dy == pytest.approx(1.00396, abs=2e-5)
    assert grid.pixel_m == pytest.approx(math.sqrt(dx * dy))
    lat = math.radians(39.93)
    ellipsoid = math.sqrt(1 - 0.00669438 * math.sin(lat) ** 2)  # WGS84's first eccentricity squared
    assert dx == pytest.approx(imagery.tile_pixel_size(Z) * math.cos(lat) / ellipsoid, rel=2e-4)
    # 1.2 km east of the origin the mosaic's rows climb to the north-east of local east by
    # (difference in longitude) x sin(latitude): the convergence of the meridians
    e, _ = grid.px_to_local(grid.width / 2, grid.height / 2)
    expected = math.degrees(float(e) / (6378137.0 * math.cos(lat)) * math.sin(lat))
    assert grid.rotation_deg == pytest.approx(expected, rel=0.02) and 0.008 < grid.rotation_deg < 0.011
    # west of the origin it turns the other way, and on the origin's meridian not at all
    west = MosaicGrid(Z, grid.x0 - 10496, grid.y0, 768, 512, grid.frame)
    assert west.rotation_deg == pytest.approx(-grid.rotation_deg, rel=0.1)
    # so a row of the whole mosaic is bent: its middle lies a decimetre south of its ends in local
    # metres (half a pixel), which an axis-aligned shortcut would get wrong
    area = MosaicGrid(Z, 152329 * 256, 198613 * 256, 11264, 11264, grid.frame)
    for row in (0, 11264):
        e, n = area.px_to_local([0, 5632, 11264], [row, row, row])
        assert 0.09 < n[0] - n[1] < 0.13 and 0.09 < n[2] - n[1] < 0.13
    assert area.pixel_size_m == pytest.approx((0.22931, 0.22840), abs=2e-5)


def test_bounds_and_uv_fit_match_the_scene_build(build_scene):
    grid = _grid()
    e0, n0, e1, n1 = grid.bounds_local()
    e, n = grid.px_to_local([0, 768, 768, 0], [0, 0, 512, 512])
    assert (e0, n0, e1, n1) == pytest.approx((e.min(), n.min(), e.max(), n.max()))
    cu, cv, residual = grid.uv_poly()
    ru, rv, _ = build_scene.fit_uv_poly(grid.frame, grid.origin_px, Z, (768, 512), (e0, n0, e1, n1))
    assert np.allclose(cu, ru, rtol=1e-6, atol=1e-12) and np.allclose(cv, rv, rtol=1e-6, atol=1e-12)
    assert residual < 1e-4
    # what render.js computes with it is the pixel, to a thousandth
    rng = np.random.default_rng(5)
    pe, pn = rng.uniform(e0, e1, 500), rng.uniform(n0, n1, 500)
    terms = np.column_stack([pe, pn, np.ones(500), pe * pe, pe * pn, pn * pn])
    x, y = grid.local_to_px(pe, pn)
    assert np.abs(terms @ cu * 768 - x).max() < 1e-3 and np.abs((1 - terms @ cv) * 512 - y).max() < 1e-3


# ------------------------------------------------------------------ windows


def test_window_around_a_place_holds_the_asked_ground():
    grid = _grid()
    lon, lat = grid.px_to_lonlat(400.3, 250.6)
    win = grid.window_around(float(lon), float(lat), 40.0)
    e, n = grid.frame.to_local(float(lon), float(lat))
    x, y = win.local_to_px([e - 20, e + 20, e + 20, e - 20], [n - 20, n - 20, n + 20, n + 20])
    assert x.min() >= 0 and y.min() >= 0 and x.max() <= win.width and y.max() <= win.height
    # and no more than the pixels that touch it
    assert x.min() < 1 and y.min() < 1 and win.width - x.max() < 1 and win.height - y.max() < 1
    assert win.width in (175, 176) and win.height in (176, 177)  # 40 m / 0.2293 and / 0.2284
    wide = grid.window_around(float(lon), float(lat), (40.0, 10.0))
    assert wide.width == win.width and wide.height in (44, 45)
    # near the edge the window is cut at the grid, unless asked not to
    lon, lat = grid.px_to_lonlat(5.0, 5.0)
    cut = grid.window_around(float(lon), float(lat), 40.0)
    assert cut.origin_px == grid.origin_px and cut.width < 100
    free = grid.window_around(float(lon), float(lat), 40.0, clip=False)
    assert free.x0 < grid.x0 and free.y0 < grid.y0 and free.width in (175, 176) and free.height in (176, 177)
    with pytest.raises(ValueError):
        grid.window(900, 0, 10, 10)


def test_window_of_a_local_box_is_the_smallest_that_holds_it():
    grid = _grid()
    e0, n0, e1, n1 = grid.bounds_local()
    box = (e0 + 31.3, n0 + 22.2, e0 + 77.7, n0 + 60.1)
    win = grid.window_of_bounds(box)
    t = np.linspace(0, 1, 50)
    edge_e = np.concatenate([box[0] + (box[2] - box[0]) * t, box[0] + (box[2] - box[0]) * t, np.full(50, box[0]),
                             np.full(50, box[2])])
    edge_n = np.concatenate([np.full(50, box[1]), np.full(50, box[3]), box[1] + (box[3] - box[1]) * t,
                             box[1] + (box[3] - box[1]) * t])
    x, y = win.local_to_px(edge_e, edge_n)
    assert x.min() >= 0 and y.min() >= 0 and x.max() <= win.width and y.max() <= win.height
    assert x.min() < 1 and y.min() < 1 and win.width - x.max() < 1 and win.height - y.max() < 1
    padded = grid.window_of_bounds(box, pad_m=5.0)
    assert padded.width - win.width in (43, 44, 45) and padded.height - win.height in (43, 44, 45)
    assert padded.x0 < win.x0 and padded.y0 < win.y0
    with pytest.raises(ValueError):
        win.slices_in(win.window(1, 1, 5, 5))
    assert padded.window(3, 4, 5, 6).slices_in(padded) == (slice(4, 10), slice(3, 8))


def test_window_of_a_box_as_wide_as_the_area_follows_its_bent_edge():
    """Across Media's 2.6 km an east-west line in local meters is bent on the mosaic: its middle lies half a
    pixel north of its ends. A window taken from the box's corners alone is a row short for half of all boxes."""
    grid = MosaicGrid(Z, 152328 * 256, 198572 * 256, 11264, 11264, local_frame(CLIPPED), tiles_dir=None)
    e0, n0, e1, n1 = grid.bounds_local()
    t = np.linspace(0, 1, 201)
    beyond_corners = 0
    for k in range(40):  # the box's north edge at every phase of a pixel row
        box = (e0 + 20, n0 + 1000 + 0.057 * k, e1 - 20, n0 + 1050 + 0.057 * k)
        win = grid.window_of_bounds(box)
        edge_e = np.concatenate([box[0] + (box[2] - box[0]) * t] * 2)
        edge_n = np.concatenate([np.full(201, box[1]), np.full(201, box[3])])
        x, y = win.local_to_px(edge_e, edge_n)
        assert x.min() >= 0 and y.min() >= 0 and x.max() <= win.width and y.max() <= win.height
        assert y.min() < 1 and win.height - y.max() < 1  # and no row more than that
        _, cy = win.local_to_px([box[0], box[2], box[2], box[0]], [box[1], box[1], box[3], box[3]])
        beyond_corners += math.floor(cy.min()) > 0
    assert beyond_corners >= 10  # the middle of the north edge is in a row above the corners' row


def test_blocks_tile_the_grid_once():
    grid = _grid(700, 450)
    seen = np.zeros(grid.shape, int)
    blocks = list(grid.blocks(256))
    assert len(blocks) == 6 and blocks[0].origin_px == grid.origin_px
    for b in blocks:
        assert b.width <= 256 and b.height <= 256
        seen[b.slices_in(grid)] += 1
    assert (seen == 1).all()
    # with a margin: (window, core); the core's part of the window is what to keep
    seen[:] = 0
    for window, core in grid.blocks(256, margin=16):
        rows, cols = core.slices_in(window)
        assert rows.start in (0, 16) and cols.start in (0, 16)
        assert window.width <= 256 + 32 and window.slices_in(grid)
        seen[core.slices_in(grid)] += 1
        # the margin is on all four sides of the core, cut at the grid's edge only
        assert window.x0 == max(core.x0 - 16, grid.x0) and window.y0 == max(core.y0 - 16, grid.y0)
        assert window.x0 + window.width == min(core.x0 + core.width + 16, grid.x0 + grid.width)
        assert window.y0 + window.height == min(core.y0 + core.height + 16, grid.y0 + grid.height)
    assert (seen == 1).all()


def test_grids_compare_by_the_pixels_they_describe():
    a, b = _grid(), _grid()
    assert a == b and hash(a) == hash(b) and a != a.window(1, 0, 10, 10)
    assert a.window(0, 0, 768, 512) == a
    with pytest.raises(ValueError):
        MosaicGrid(Z, 0.5, 0, 10, 10, a.frame)
    with pytest.raises(ValueError):
        MosaicGrid(Z, 0, 0, 0, 10, a.frame)


# ------------------------------------------------------------------ resampling


def test_a_lidar_raster_that_encodes_position_arrives_in_place():
    grid = _grid(300, 200)
    origin, shape = _lattice(grid)
    ce, cn = _centres(origin, shape)  # float64: each cell holds its own centre
    pe, pn = grid.centers_local()
    # bilinear interpolation reproduces a linear ramp, so every pixel must get its own coordinates
    east = lidar_to_mosaic(ce, origin, grid, method="bilinear")
    north = lidar_to_mosaic(cn, origin, grid, method="bilinear")
    assert east.shape == north.shape == grid.shape and east.dtype == np.float64
    assert np.abs(east - pe).max() < 1e-6 and np.abs(north - pn).max() < 1e-6
    # (half a cell or half a pixel off would be 0.25 m or 0.11 m; parallel axes 0.03 m across this window)
    # nearest: the cell each pixel centre falls in, dtype kept
    index = np.arange(shape[0] * shape[1], dtype=np.int32).reshape(shape)
    got = lidar_to_mosaic(index, origin, grid)
    col = np.floor((pe - origin[0]) / RES).astype(int)
    row = np.floor((origin[1] - pn) / RES).astype(int)
    assert got.dtype == np.int32 and np.array_equal(got, row * shape[1] + col)
    # float32 heights stay float32
    assert lidar_to_mosaic(ce.astype(np.float32), origin, grid, method="bilinear").dtype == np.float32


def test_a_mosaic_array_that_encodes_position_arrives_in_place():
    grid = _grid(300, 200)
    origin, shape = _lattice(grid)
    cols, rows = np.meshgrid(np.arange(300) + 0.5, np.arange(200) + 0.5)
    image = np.dstack([cols, rows])  # each pixel holds its own centre
    ce, cn = _centres(origin, shape)
    x, y = grid.local_to_px(ce, cn)
    got = mosaic_to_lidar(image, grid, origin, shape, method="bilinear")
    assert got.shape == shape + (2,) and got.dtype == np.float64
    inside = (x >= 0) & (x < 300) & (y >= 0) & (y < 200)
    assert 0.5 < inside.mean() < 0.95, "the lattice reaches past the mosaic on every side"
    assert np.isnan(got[~inside]).all() and np.isfinite(got[inside]).all()
    core = (x >= 0.5) & (x <= 299.5) & (y >= 0.5) & (y <= 199.5)  # between pixel centres: a pure ramp
    assert np.abs(got[core, 0] - x[core]).max() < 1e-6 and np.abs(got[core, 1] - y[core]).max() < 1e-6
    # in the outer half pixel the edge pixel is repeated, so values stay within the image's own
    assert got[inside, 0].min() >= 0.5 and got[inside, 0].max() <= 299.5
    assert got[inside, 1].min() >= 0.5 and got[inside, 1].max() <= 199.5
    # nearest: the pixel each cell centre falls in
    index = np.arange(200 * 300, dtype=np.int32).reshape(200, 300)
    near = mosaic_to_lidar(index, grid, origin, shape, fill=-1)
    want = np.where(inside, np.floor(y).astype(int) * 300 + np.floor(x).astype(int), -1)
    assert near.dtype == np.int32 and np.array_equal(near, want)
    with pytest.raises(ValueError, match="the grid is"):
        mosaic_to_lidar(index[:10], grid, origin, shape)


def test_a_window_gets_the_values_of_the_whole():
    grid = _grid(300, 200)
    origin, shape = _lattice(grid)
    rng = np.random.default_rng(11)
    heights = rng.uniform(60, 90, shape).astype(np.float32)
    heights[rng.random(shape) < 0.2] = np.nan
    win = grid.window(37, 21, 150, 90)
    for method in ("nearest", "bilinear"):
        whole = lidar_to_mosaic(heights, origin, grid, method=method)
        assert np.array_equal(lidar_to_mosaic(heights, origin, win, method=method), whole[win.slices_in(grid)],
                              equal_nan=True)
    # the other way: a window of the LiDAR lattice (its own origin and shape) and a window of the photo
    photo = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    whole = mosaic_to_lidar(photo, grid, origin, shape, method="bilinear")
    r0, c0 = 40, 60
    part = mosaic_to_lidar(photo, grid, (origin[0] + c0 * RES, origin[1] - r0 * RES), (50, 70), method="bilinear")
    assert np.allclose(part, whole[r0:r0 + 50, c0:c0 + 70], atol=1e-3, equal_nan=True)
    cropped = mosaic_to_lidar(photo[win.slices_in(grid)], win, origin, shape, method="bilinear")
    x, y = win.local_to_px(*_centres(origin, shape))
    deep = (x >= 0.5) & (x <= win.width - 0.5) & (y >= 0.5) & (y <= win.height - 0.5)
    assert deep.sum() > 1000 and np.allclose(cropped[deep], whole[deep], atol=1e-3)


def test_chunked_passes_give_one_seamless_result(monkeypatch):
    grid = _grid(300, 200)
    origin, shape = _lattice(grid)
    ce, _ = _centres(origin, shape)
    once = lidar_to_mosaic(ce, origin, grid, method="bilinear")
    back = mosaic_to_lidar(once, grid, origin, shape, method="bilinear")
    monkeypatch.setattr(photogrid, "CHUNK_POINTS", 7 * 300 + 1)  # a few rows per pass
    assert np.array_equal(lidar_to_mosaic(ce, origin, grid, method="bilinear"), once)
    assert np.array_equal(mosaic_to_lidar(once, grid, origin, shape, method="bilinear"), back, equal_nan=True)


def test_bilinear_is_nan_aware_and_keeps_the_outline_of_the_gaps():
    grid = _grid(300, 200)
    origin, shape = _lattice(grid)
    flat = np.full(shape, 7.0, np.float32)
    flat[20:40, 30:90] = np.nan
    flat[::7, ::5] = np.nan
    near = lidar_to_mosaic(flat, origin, grid, method="nearest")
    bil = lidar_to_mosaic(flat, origin, grid, method="bilinear")
    assert 0.05 < np.isnan(near).mean() < 0.5
    assert np.array_equal(np.isnan(bil), np.isnan(near)), "a pixel is empty exactly when its own cell is empty"
    assert np.abs(bil[np.isfinite(bil)] - 7.0).max() < 1e-5, "NaN neighbours take no part: nothing is dragged down"
    # a ramp with gaps stays within its neighbours' values
    ce, _ = _centres(origin, shape)
    ramp = np.where(np.isnan(flat), np.nan, ce)
    got = lidar_to_mosaic(ramp, origin, grid, method="bilinear")
    pe, _ = grid.centers_local()
    ok = np.isfinite(got)
    assert np.abs(got[ok] - pe[ok]).max() <= RES + 1e-9


def test_sample_fill_and_dtypes():
    mask = np.zeros((4, 5), bool)
    mask[1, 2] = True
    x = np.array([2.5, 2.99, 3.0, -0.1, 5.0, 2.5])
    y = np.array([1.5, 1.0, 1.5, 1.5, 1.5, 4.0])
    got = sample(mask, x, y)
    assert got.dtype == bool and got.tolist() == [True, True, False, False, False, False]
    codes = np.arange(20, dtype=np.uint8).reshape(4, 5)
    assert sample(codes, x, y).tolist() == [7, 7, 8, 0, 0, 0]
    assert sample(codes, x, y, fill=15).tolist() == [7, 7, 8, 15, 15, 15]
    bil = sample(codes, x, y, "bilinear")
    assert bil.dtype == np.float32 and bil[0] == 7.0 and np.isnan(bil[3:]).all()
    assert bil[1] == pytest.approx(0.5 * (0.51 * 7 + 0.49 * 8) + 0.5 * (0.51 * 2 + 0.49 * 3), abs=1e-5)
    # in the outer half cell there is no centre beyond: the edge cell is repeated
    assert sample(codes, np.array([0.2, 4.9, 2.5]), np.array([1.5, 1.5, 0.1]), "bilinear").tolist() == [5.0, 9.0, 2.0]
    rgb = np.dstack([codes, codes + 100, codes + 200])
    assert sample(rgb, x[:1], y[:1]).tolist() == [[7, 107, 207]]
    assert sample(rgb, x[:1], y[:1], "bilinear").shape == (1, 3)
    heights = codes.astype(np.float32)
    assert np.isnan(sample(heights, x, y)[3:]).all() and sample(heights, x, y, fill=-1.0)[3] == -1.0
    assert sample(heights, np.zeros((2, 3)) + 0.5, np.zeros((2, 3)) + 0.5).shape == (2, 3)
    with pytest.raises(ValueError):
        sample(codes, x, y, "cubic")
    with pytest.raises(ValueError):
        sample(np.zeros(5), x, y)


def test_a_coordinate_that_is_no_number_is_a_point_outside():
    """RP-20: NaN or infinity as a coordinate (a position displaced by a height that is NaN) is no point of
    the array and gets the fill. Cast to an integer it is cell 0 on one processor and the most negative
    integer on another, and "nearest" read cell [1, 0]'s value for it."""
    import warnings

    heights = np.arange(12, dtype=np.float32).reshape(3, 4) + 100.0
    codes = np.arange(12, dtype=np.uint8).reshape(3, 4) + 1
    x = np.array([np.nan, 1.5, np.inf, -np.inf, 2.5, np.nan])
    y = np.array([1.5, np.nan, 1.5, 1.5, 1.5, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # and no "invalid value encountered in cast" on the way
        near = sample(heights, x, y)
        assert np.isnan(near[[0, 1, 2, 3, 5]]).all() and near[4] == 106.0
        assert sample(heights, x, y, fill=-1.0).tolist() == [-1.0, -1.0, -1.0, -1.0, 106.0, -1.0]
        assert sample(codes, x, y).tolist() == [0, 0, 0, 0, 7, 0]
        assert sample(codes, x, y, fill=255).tolist() == [255, 255, 255, 255, 7, 255]
        assert sample(codes > 6, x, y).tolist() == [False, False, False, False, True, False]
        bil = sample(heights, x, y, "bilinear")
        assert np.isnan(bil[[0, 1, 2, 3, 5]]).all() and bil[4] == 106.0
        assert sample(codes, x, y, "bilinear", fill=-1.0).tolist() == [-1.0, -1.0, -1.0, -1.0, 7.0, -1.0]
        rgb = np.dstack([codes, codes, codes])
        assert sample(rgb, x, y).tolist()[0] == [0, 0, 0] and sample(rgb, x, y, "bilinear").shape == (6, 3)
        assert sample(heights, np.full((2, 2), np.nan), np.full((2, 2), 0.5)).shape == (2, 2)
