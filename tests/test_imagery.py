"""Where imagery tiles live and which ones an area needs (pixelmedia.imagery),
and that every reader of the tiles follows the area's configured service.

The Philadelphia numbers are the tile ranges and counts recorded in the
original pipeline's MANIFEST.json, so the helpers are checked against what
scripts/03_fetch_imagery.py actually downloaded.

The second half covers cutting Media's tiles from the PEMA source files
(the same module, and scripts/03_fetch_imagery.py end to end). No network and
no real imagery: the sources are synthetic textures, and the stand-in PEMA
files are sparse GeoTIFFs of the real size."""

import importlib.util
import json
import math
import shutil
import stat
import warnings
import zipfile

import numpy as np
import pytest
from PIL import Image

from pixelmedia import datum, imagery, nodata, projection, sources
from pixelmedia import region_runner as rr
from pixelmedia.projection import REPO_ROOT, load_config

MEDIA = {"name": "t", "imagery_zoom": 19, "imagery": {"service": "PEMA_2021"}}
PHILLY = {"name": "t", "imagery_zoom": 19}


def _script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------ service and paths


def test_service_comes_from_the_config_or_the_default():
    assert imagery.DEFAULT_SERVICE == "CityImagery_2024_3in"
    assert imagery.service(MEDIA) == "PEMA_2021"
    assert imagery.service(PHILLY) == "CityImagery_2024_3in"
    assert imagery.service({"name": "t", "imagery": {}}) == "CityImagery_2024_3in"


def test_tiles_dir_and_manifest_key():
    assert imagery.tiles_dir(MEDIA) == sources.RAW / "imagery" / "PEMA_2021" / "19"
    assert imagery.manifest_key(MEDIA) == "imagery/t/PEMA_2021/19"
    assert imagery.tiles_dir(PHILLY) == REPO_ROOT / "data" / "raw" / "imagery" / "CityImagery_2024_3in" / "19"
    assert imagery.manifest_key(PHILLY) == "imagery/t/CityImagery_2024_3in/19"
    assert imagery.manifest_key({**MEDIA, "imagery_zoom": 20}) == "imagery/t/PEMA_2021/20"
    assert imagery.tiles_dir({**MEDIA, "imagery_zoom": 20}).name == "20"


def test_tiles_dir_follows_a_redirected_raw_folder(tmp_path, monkeypatch):
    # like sources.record: resolved when called, so a test or a dry run can point RAW elsewhere
    monkeypatch.setattr(sources, "RAW", tmp_path)
    assert imagery.tiles_dir(MEDIA) == tmp_path / "imagery" / "PEMA_2021" / "19"


def test_media_config_names_the_pema_service():
    cfg = load_config("media_borough")
    assert imagery.service(cfg) == "PEMA_2021"
    assert imagery.manifest_key(cfg) == "imagery/media_borough/PEMA_2021/19"
    assert imagery.tiles_dir(cfg) == REPO_ROOT / "data" / "raw" / "imagery" / "PEMA_2021" / "19"


def test_configs_without_the_key_behave_exactly_as_before():
    # Every Philadelphia area config: same folder, same manifest key as the
    # constants that used to be hard-coded in five files
    seen = 0
    for path in sorted((REPO_ROOT / "config").glob("*.json")):
        cfg = json.loads(path.read_text())
        if not isinstance(cfg, dict) or "bbox_wgs84" not in cfg or "imagery" in cfg:
            continue
        seen += 1
        z = cfg["imagery_zoom"]
        assert imagery.service(cfg) == "CityImagery_2024_3in"
        assert imagery.manifest_key(cfg) == f"imagery/{cfg['name']}/CityImagery_2024_3in/{z}"
        assert imagery.tiles_dir(cfg) == sources.RAW / "imagery" / "CityImagery_2024_3in" / str(z)
    assert seen, "no area config without an imagery key: this test checked nothing"


# ------------------------------------------------------------ tile maths


def test_tile_coordinates():
    assert imagery.lon_to_tile_x(-180.0, 0) == 0.0 and imagery.lon_to_tile_x(0.0, 1) == 1.0
    assert imagery.lat_to_tile_y(0.0, 0) == pytest.approx(0.5)
    # Media's courthouse at zoom 19 (the tile PASDA's own cache calls 19/198637/152346)
    assert int(imagery.lon_to_tile_x(-75.39171, 19)) == 152346
    assert int(imagery.lat_to_tile_y(39.91965, 19)) == 198637
    # y grows southward
    assert imagery.lat_to_tile_y(39.0, 19) > imagery.lat_to_tile_y(40.0, 19)


def test_tile_bounds_inverts_the_tile_coordinates():
    x, y, z = 152346, 198637, 19
    west, south, east, north = imagery.tile_bounds(x, y, z)
    assert west < -75.39171 < east and south < 39.91965 < north
    assert imagery.lon_to_tile_x(west, z) == pytest.approx(x, abs=1e-6)
    assert imagery.lon_to_tile_x(east, z) == pytest.approx(x + 1, abs=1e-6)
    assert imagery.lat_to_tile_y(north, z) == pytest.approx(y, abs=1e-6)
    assert imagery.lat_to_tile_y(south, z) == pytest.approx(y + 1, abs=1e-6)
    # neighbours share edges exactly
    assert imagery.tile_bounds(x + 1, y, z)[0] == east and imagery.tile_bounds(x, y + 1, z)[3] == south
    # a z19 tile here is about 59 m wide and tall on the ground
    assert (east - west) * 111_320 * math.cos(math.radians(north)) == pytest.approx(58.6, abs=0.5)
    # the same box pixelmedia.nodata projects for a missing tile
    assert nodata._tile_box(x, y, z).bounds == pytest.approx((west, south, east, north), abs=1e-12)


# ------------------------------------------------------------ which tiles


def test_unclipped_area_takes_its_whole_range():
    # data/raw/MANIFEST.json of the original pipeline, "imagery/oldcity/CityImagery_2024_3in/19":
    # tile_x_range [152683, 152732], tile_y_range [198551, 198599], tile_count 2450
    cfg = load_config("oldcity")
    assert imagery.tile_range(cfg) == (152683, 152732, 198551, 198599)
    tiles = imagery.area_tiles(cfg)
    assert len(tiles) == 2450 == 50 * 49 and len(set(tiles)) == 2450
    assert tiles[0] == (152683, 198551) and tiles[1] == (152684, 198551) and tiles[-1] == (152732, 198599)  # row by row


def test_clipped_area_takes_only_tiles_its_frames_see():
    # "imagery/atlas_airport_fac/...": x [152550, 152578], y [198712, 198739], tile_count 508
    cfg = load_config("atlas_airport_fac")
    assert projection.is_clipped(cfg)
    x0, x1, y0, y1 = imagery.tile_range(cfg)
    assert (x0, x1, y0, y1) == (152550, 152578, 198712, 198739)
    tiles = imagery.area_tiles(cfg)
    assert len(tiles) == 508 < (x1 - x0 + 1) * (y1 - y0 + 1) == 812
    assert all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in tiles)
    # the corners of the range lie outside the rotated view; each kept tile touches the ground polygon
    from shapely.geometry import box

    ground = projection.render_ground_polygon(cfg)
    assert all(ground.intersects(box(*imagery.tile_bounds(x, y, 19))) for x, y in tiles)
    assert (x0, y0) not in tiles and not ground.intersects(box(*imagery.tile_bounds(x0, y0, 19)))


def test_large_clipped_area_matches_the_original_download():
    # "imagery/downtown/...": x [152610, 152749], y [198519, 198617], tile_count 12151
    cfg = load_config("downtown")
    assert imagery.tile_range(cfg) == (152610, 152749, 198519, 198617)
    assert len(imagery.area_tiles(cfg)) == 12151


@pytest.mark.skipif(not projection.CITY_LIMITS.exists(), reason="the borough boundary is not on this machine (04l)")
def test_media_borough_tiles():
    cfg = load_config("media_borough")
    _, _, frames = projection.area_setup(cfg)
    assert len(frames) == 28
    x0, x1, y0, y1 = imagery.tile_range(cfg)
    assert (x0, x1, y0, y1) == (152329, 152372, 198613, 198656)
    tiles = imagery.area_tiles(cfg)
    assert len(tiles) == 1279 < 44 * 44
    # the mosaic of the whole range stays under the 16384 px texture limit
    assert max(x1 - x0 + 1, y1 - y0 + 1) * 256 == 11264


# ------------------------------------------------------------ the readers


def _tile(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (256, 256), color).save(path, quality=95)


def _write_manifest(raw, cfg, x_range, y_range):
    (raw / "MANIFEST.json").write_text(json.dumps({
        imagery.manifest_key(cfg): {"tile_x_range": x_range, "tile_y_range": y_range, "zoom": 19}}))


def test_nodata_reads_the_configured_service(tmp_path, monkeypatch):
    monkeypatch.setattr(nodata, "RAW", tmp_path)
    monkeypatch.setattr(sources, "RAW", tmp_path)
    _write_manifest(tmp_path, MEDIA, [10, 11], [20, 20])
    _tile(imagery.tiles_dir(MEDIA) / "20_10.jpg", (90, 90, 90))  # where 03 writes it
    missing = nodata.missing_tile_boxes(MEDIA)
    assert len(missing) == 1
    assert missing[0].bounds == pytest.approx(imagery.tile_bounds(11, 20, 19), abs=1e-12)
    # a tile of another service does not count
    _tile(tmp_path / "imagery" / "CityImagery_2024_3in" / "19" / "20_11.jpg", (90, 90, 90))
    assert len(nodata.missing_tile_boxes(MEDIA)) == 1
    _tile(imagery.tiles_dir(MEDIA) / "20_11.jpg", (90, 90, 90))
    assert nodata.missing_tile_boxes(MEDIA) == []


def test_nodata_default_service_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(nodata, "RAW", tmp_path)
    (tmp_path / "MANIFEST.json").write_text(json.dumps({
        "imagery/t/CityImagery_2024_3in/19": {"tile_x_range": [10, 10], "tile_y_range": [20, 21]}}))
    _tile(tmp_path / "imagery" / "CityImagery_2024_3in" / "19" / "20_10.jpg", (90, 90, 90))
    assert len(nodata.missing_tile_boxes(PHILLY)) == 1
    # an area on another service has no manifest entry here
    with pytest.raises(KeyError):
        nodata.missing_tile_boxes(MEDIA)


def test_scene_build_reads_the_configured_service(tmp_path, monkeypatch):
    build_scene = _script("05_build_scene.py")
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    monkeypatch.setattr(sources, "RAW", tmp_path)
    _write_manifest(tmp_path, MEDIA, [10, 11], [20, 20])
    _tile(imagery.tiles_dir(MEDIA) / "20_10.jpg", (200, 40, 40))
    _tile(imagery.tiles_dir(MEDIA) / "20_11.jpg", (40, 40, 200))
    mosaic, origin, z = build_scene.build_mosaic(MEDIA)  # range from the manifest entry
    assert mosaic.size == (512, 256) and origin == (10 * 256, 20 * 256) and z == 19
    px = np.asarray(mosaic)
    assert px[128, 128, 0] > 150 > px[128, 128, 2] and px[128, 384, 2] > 150 > px[128, 384, 0]
    # an explicit range (per-tile scenes) reads the same folder
    one, origin, _ = build_scene.build_mosaic(MEDIA, tile_range=(11, 11, 20, 20))
    assert one.size == (256, 256) and origin == (11 * 256, 20 * 256) and np.asarray(one)[128, 128, 2] > 150
    # the default service's folder is empty: its tiles are not found
    (tmp_path / "MANIFEST.json").write_text(json.dumps({
        "imagery/t/CityImagery_2024_3in/19": {"tile_x_range": [10, 11], "tile_y_range": [20, 20]}}))
    with pytest.raises(FileNotFoundError):
        build_scene.build_mosaic(PHILLY)
    _tile(tmp_path / "imagery" / "CityImagery_2024_3in" / "19" / "20_10.jpg", (40, 200, 40))
    _tile(tmp_path / "imagery" / "CityImagery_2024_3in" / "19" / "20_11.jpg", (40, 200, 40))
    assert np.asarray(build_scene.build_mosaic(PHILLY)[0])[128, 128, 1] > 150


def test_runner_checks_the_configured_service(tmp_path):
    manifest = tmp_path / "data" / "raw" / "MANIFEST.json"
    manifest.parent.mkdir(parents=True)

    def done(cfg):
        return {s.name: s for s in rr.fetch_steps(cfg, tmp_path)}["03"].done()

    manifest.write_text(json.dumps({"imagery/t/CityImagery_2024_3in/19": {}}))
    assert done(PHILLY) and not done(MEDIA)  # another service's entry is not this area's imagery
    manifest.write_text(json.dumps({"imagery/t/PEMA_2021/19": {}}))
    assert done(MEDIA) and not done(PHILLY)
    assert not hasattr(rr, "IMAGERY_SERVICE")


def test_vessel_tracer_reads_the_given_service(tmp_path, monkeypatch):
    trace = _script("29_trace_vessels.py")
    monkeypatch.setattr(trace, "RAW", tmp_path)
    x, y = 152700, 198600
    west, south, east, north = imagery.tile_bounds(x, y, 19)
    dx, dy = (east - west) * 0.25, (north - south) * 0.25
    box = (west + dx, south + dy, east - dx, north - dy)  # the middle half of one tile
    _tile(tmp_path / "imagery" / "PEMA_2021" / "19" / f"{y}_{x}.jpg", (30, 200, 30))
    rgb, origin = trace.aerial(*box, "PEMA_2021")
    assert 126 <= rgb.shape[0] <= 130 and 126 <= rgb.shape[1] <= 130 and rgb[..., 1].min() > 150
    assert x * 256 <= origin[0] < (x + 1) * 256 and y * 256 <= origin[1] < (y + 1) * 256
    # without a service: the default one, whose folder has no tile here (black)
    assert trace.aerial(*box)[0].max() == 0
    _tile(tmp_path / "imagery" / imagery.DEFAULT_SERVICE / "19" / f"{y}_{x}.jpg", (200, 30, 30))
    assert trace.aerial(*box)[0][..., 0].min() > 150


# ============================================================ cutting tiles from source files

Z = 19
COURTHOUSE = (152346, 198637)  # Media's courthouse tile: inside PEMA file 23002620PAS, 30 m from its east edge
SEAM = (152347, 198637)  # its east neighbour, cut from 23002620PAS and 23002630PAS
WEST, EAST = "23002620PAS", "23002630PAS"
GRID_W = (0.5, 0.0, 2620000.0, 0.0, -0.5, 230000.0)  # the pixel grid of 23002620PAS
PX_M = 0.5 * 1200 / 3937  # one source pixel in metres


def _texture(height, width, col0=0, row0=0, seed=0):
    """A smooth random RGB texture, (3, height, width) uint8. It is a function
    of the absolute pixel position, so two windows of one grid agree where
    they overlap. Its finest detail is 20 source pixels across, so every
    resampling filter reproduces it to a count or so."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[row0:row0 + height, col0:col0 + width].astype(float)
    out = np.zeros((3, height, width))
    for band in range(3):
        for _ in range(12):
            fx, fy = rng.uniform(-0.05, 0.05, 2) * 2 * np.pi
            out[band] += rng.uniform(0.3, 1.0) * np.cos(fx * cols + fy * rows + rng.uniform(0, 2 * np.pi))
    return np.clip(128 + 18 * out, 0, 255).round().astype(np.uint8)


def _window(tile, margin=imagery.SOURCE_MARGIN_PX, seed=0):
    """(texture, its grid) for the source window of a map tile on GRID_W."""
    col, row, width, height = imagery.tile_source_window(*tile, Z, GRID_W, margin_px=margin)
    return _texture(height, width, col, row, seed), imagery.window_transform(GRID_W, col, row)


# ------------------------------------------------------------ the tile pixel grid


def test_tile_affine_is_the_tile_bounds_in_web_mercator():
    x, y = COURTHOUSE
    a, b, c, d, e, f = imagery.tile_affine(x, y, Z)
    assert (b, d) == (0.0, 0.0) and a == -e == imagery.tile_pixel_size(Z) == pytest.approx(0.298582, abs=1e-6)
    west, south, east, north = imagery.tile_bounds(x, y, Z)
    lon, lat = imagery.tile_pixel_lonlat(x, y, Z, [0, 256], [0, 256])
    assert lon == pytest.approx([west, east], abs=1e-12) and lat == pytest.approx([north, south], abs=1e-12)
    # EPSG:3857 easting of the west edge, by the textbook formula
    assert c == pytest.approx(imagery.MERCATOR_RADIUS_M * math.radians(west), abs=1e-6)
    assert f == pytest.approx(imagery.MERCATOR_RADIUS_M * math.asinh(math.tan(math.radians(north))), abs=1e-6)
    # on the ground a pixel is 0.229 m here
    assert a * math.cos(math.radians(north)) == pytest.approx(0.229, abs=0.0005)


def test_pixel_coordinates_are_the_ones_the_scene_build_uses():
    # 05_build_scene.merc_px: lon/lat -> global pixel coordinates, edges at whole numbers
    build_scene = _script("05_build_scene.py")
    x, y = COURTHOUSE
    lon, lat = imagery.tile_pixel_lonlat(x, y, Z, [0.0, 100.5, 255.5], [0.0, 7.5, 255.5])
    px, py = build_scene.merc_px(lon, lat, Z)
    assert px - x * 256 == pytest.approx([0.0, 100.5, 255.5], abs=1e-6)
    assert py - y * 256 == pytest.approx([0.0, 7.5, 255.5], abs=1e-6)
    assert imagery.lon_to_tile_x(float(lon[1]), Z) == pytest.approx(x + 100.5 / 256, abs=1e-9)
    assert imagery.lat_to_tile_y(float(lat[1]), Z) == pytest.approx(y + 7.5 / 256, abs=1e-9)


def test_the_warp_is_a_change_of_projection_and_nothing_else():
    # GDAL's own answer for the declared CRS pair against datum.to_lonlat and the Mercator formula
    from rasterio.warp import transform

    src, dst = imagery._warp_crs(imagery.PEMA_CRS)
    xs, ys = [2620000.0, 2629902.0, 2640000.0], [230000.0, 222416.0, 210000.0]
    gx, gy = transform(src, dst, xs, ys)
    lon, lat = datum.to_lonlat(xs, ys, imagery.PEMA_CRS)
    assert gx == pytest.approx(imagery.MERCATOR_RADIUS_M * np.radians(lon), abs=1e-5)
    assert gy == pytest.approx(imagery.MERCATOR_RADIUS_M * np.arcsinh(np.tan(np.radians(lat))), abs=1e-5)
    # both ends are on the WGS84 datum (the source keeps "HARN" in its name only)
    assert dst.to_epsg() == 3857 and 'DATUM["WGS_1984"' in src.to_wkt() and "North_American" not in src.to_wkt()


# ------------------------------------------------------------ PEMA file names and the index


def test_pema_tile_names():
    assert imagery.pema_tile_bounds(WEST) == (2620000, 220000, 2630000, 230000)
    assert imagery.pema_tile_bounds("22002630PAS") == (2630000, 210000, 2640000, 220000)
    assert imagery.pema_tile_id(2620000, 230000) == WEST and imagery.pema_tile_id(2630000, 220000) == "22002630PAS"
    assert imagery.pema_stem(WEST) == "23002620PAS_PEMA_2021"
    for bad in ("23002620PAN", "2300262PAS", "23002620pas", "23002620PAS.zip", "", "23052620PAS", "23002625PAS"):
        with pytest.raises(ValueError):
            imagery.pema_tile_bounds(bad)
    for west, north in ((2625000, 230000), (2620000, 0), (-10000, 230000), (2620000.5, 230000)):
        with pytest.raises(ValueError):
            imagery.pema_tile_id(west, north)


def test_which_pema_files_a_map_tile_needs():
    assert imagery.pema_tiles_needed([COURTHOUSE], Z) == [WEST]
    assert imagery.pema_tiles_needed([SEAM], Z) == [WEST, EAST]
    # the map tile over the point where four files meet needs all four
    lon, lat = datum.to_lonlat(2630000.0, 220000.0, imagery.PEMA_CRS)
    corner = (int(imagery.lon_to_tile_x(lon, Z)), int(imagery.lat_to_tile_y(lat, Z)))
    assert imagery.pema_tiles_needed([corner], Z) == ["22002620PAS", "22002630PAS", WEST, EAST]
    assert imagery.pema_tiles_needed([COURTHOUSE, SEAM, corner], Z) == ["22002620PAS", "22002630PAS", WEST, EAST]
    assert imagery.pema_tiles_needed([], Z) == []
    # the source window is the footprint (about 385 source pixels across) and its margin
    col, row, width, height = imagery.tile_source_window(*COURTHOUSE, Z, GRID_W)
    assert (col, row) == (19453, 15076) and (width, height) == (429, 427)
    bare = imagery.tile_source_window(*COURTHOUSE, Z, GRID_W, margin_px=0)
    assert bare == (col + 16, row + 16, width - 32, height - 32)


@pytest.mark.skipif(not projection.CITY_LIMITS.exists(), reason="the borough boundary is not on this machine (04l)")
def test_media_needs_four_pema_files():
    cfg = load_config("media_borough")
    assert imagery.pema_tiles_needed(imagery.area_tiles(cfg), Z) == ["22002620PAS", "22002630PAS", WEST, EAST]


def _url(tile_id):
    return ("https://www.pasda.psu.edu/download/pema/pema_imagery/cycle2/JP2/South/2021/Survey_Feet/20000000/"
            f"{tile_id}_PEMA_2021.zip")


def _index_feature(tile_id, url=..., shift_ft=0.0, name=None):
    """A tile index row as sources.fetch_features(out_sr=3365) stores it:
    the tile's square in lon/lat, rounded to 8 decimals."""
    west, south, east, north = imagery.pema_tile_bounds(tile_id)
    xs = np.array([west, east, east, west, west], float) + shift_ft
    ys = np.array([south, south, north, north, south], float)
    lon, lat = datum.to_lonlat(xs, ys, imagery.PEMA_CRS)
    ring = [[round(float(a), 8), round(float(b), 8)] for a, b in zip(lon, lat)]
    return {"type": "Feature", "id": 1, "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"OBJECTID_1": 1, "TILEID": name or tile_id, "JP2_URL": _url(tile_id) if url is ... else url}}


def test_index_and_naming_rule_must_agree():
    index = [_index_feature(WEST), _index_feature(EAST), _index_feature("22002620PAS")]
    assert imagery.pema_sources(index, [WEST, EAST]) == {WEST: _url(WEST), EAST: _url(EAST)}
    assert imagery.pema_sources(index, []) == {}
    # a needed file the index does not list
    with pytest.raises(ValueError, match="no entry for"):
        imagery.pema_sources(index, [WEST, "22002630PAS"])
    # a file drawn somewhere else than its name says (here 2 ft east: four source pixels)
    with pytest.raises(ValueError, match="its name says"):
        imagery.pema_sources([_index_feature(WEST, shift_ft=2.0)], [WEST])
    assert imagery.pema_sources([_index_feature(WEST, shift_ft=0.2)], [WEST]) == {WEST: _url(WEST)}  # under a pixel
    with pytest.raises(ValueError, match="listed twice"):
        imagery.pema_sources([_index_feature(WEST), _index_feature(WEST)], [WEST])
    # rows of the other zone are ignored, wherever they are drawn
    north_zone = _index_feature(WEST, name="23002620PAN")
    assert imagery.pema_sources([north_zone, _index_feature(WEST)], [WEST]) == {WEST: _url(WEST)}
    # field names are matched whatever their case
    lower = _index_feature(WEST)
    lower["properties"] = {k.lower(): v for k, v in lower["properties"].items()}
    assert imagery.pema_sources([lower], [WEST]) == {WEST: _url(WEST)}


@pytest.mark.parametrize("url", [
    "http://www.pasda.psu.edu/download/pema/pema_imagery/cycle2/JP2/South/23002620PAS_PEMA_2021.zip",  # not https
    "https://example.test/download/pema/pema_imagery/cycle2/JP2/South/23002620PAS_PEMA_2021.zip",
    "https://www.pasda.psu.edu.example.test/download/pema/pema_imagery/cycle2/JP2/23002620PAS_PEMA_2021.zip",
    "https://www.pasda.psu.edu/download/pema/pema_imagery/cycle2/JP2/../../../x/23002620PAS_PEMA_2021.zip",
    "https://www.pasda.psu.edu/download/other/23002620PAS_PEMA_2021.zip",
    "https://www.pasda.psu.edu/download/pema/pema_imagery/cycle2/JP2/South/23002630PAS_PEMA_2021.zip",  # another tile
    "https://www.pasda.psu.edu/download/pema/pema_imagery/cycle2/JP2/South/23002620PAS_PEMA_2021.zip?x=1",
    "https://www.pasda.psu.edu/download/pema/pema_imagery/cycle2/JP2/South/23002620PAS_PEMA_2021.zip#frag",
    "https://user@www.pasda.psu.edu/download/pema/pema_imagery/cycle2/JP2/South/23002620PAS_PEMA_2021.zip",
    "https://www.pasda.psu.edu/download/pema/pema_imagery/cycle2/JP2/So%2Futh/23002620PAS_PEMA_2021.zip",
    "", None,
])
def test_a_download_address_from_the_index_is_checked_before_use(url):
    assert imagery.check_pema_url(_url(WEST), WEST) == _url(WEST)
    with pytest.raises(ValueError, match="unexpected download address"):
        imagery.check_pema_url(url, WEST)
    with pytest.raises(ValueError):
        imagery.pema_sources([_index_feature(WEST, url=url)], [WEST])


# ------------------------------------------------------------ taking files out of a zip


def _zip(path, members):
    """members: [(name or ZipInfo, bytes)]"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns about a duplicate name; one test wants one
        with zipfile.ZipFile(path, "w") as z:
            for name, data in members:
                z.writestr(name, data)
    return path


def test_extract_takes_the_named_files_into_a_new_folder(tmp_path):
    archive = _zip(tmp_path / "a.zip", [("t.jp2", b"J" * 5000), ("t.j2w", b"0.5\n"), ("readme.txt", b"hello"),
                                        ("folder/", b""), ("folder/extra.bin", b"x" * 10)])
    extracted, left = imagery.extract_members(archive, tmp_path / "out", {"t.jp2": 10_000, "t.j2w": 100, "t.xml": 100},
                                              required=["t.jp2"])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["t.j2w", "t.jp2"]
    assert (tmp_path / "out" / "t.jp2").read_bytes() == b"J" * 5000
    assert extracted["t.jp2"] == {"bytes": 5000, "sha256": sources.sha256_file(tmp_path / "out" / "t.jp2")}
    assert extracted["t.j2w"]["bytes"] == 4 and "t.xml" not in extracted  # an optional file that is not there
    assert left == ["readme.txt", "folder/extra.bin"]
    assert not (tmp_path / "out.extracting").exists()
    # into a new directory only
    with pytest.raises(FileExistsError):
        imagery.extract_members(archive, tmp_path / "out", {"t.jp2": 10_000})


def test_extract_finds_a_file_inside_a_folder_and_writes_it_flat(tmp_path):
    archive = _zip(tmp_path / "a.zip", [("delivery/t.jp2", b"J" * 10)])
    extracted, left = imagery.extract_members(archive, tmp_path / "out", {"t.jp2": 100}, required=["t.jp2"])
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["t.jp2"] and left == []
    assert extracted["t.jp2"]["bytes"] == 10


def _link(name, target):
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    return info, target


@pytest.mark.parametrize("members, message", [
    ([("t.jp2", b"J"), ("../escape.txt", b"x")], "absolute or parent path"),
    ([("t.jp2", b"J"), ("a/../../escape.txt", b"x")], "absolute or parent path"),
    ([("t.jp2", b"J"), ("/etc/passwd", b"x")], "absolute or parent path"),
    ([("t.jp2", b"J"), ("C:\\Windows\\x.dll", b"x")], "absolute or parent path"),
    ([("t.jp2", b"J"), ("..\\escape.txt", b"x")], "absolute or parent path"),
    ([("../t.jp2", b"J")], "absolute or parent path"),
    ([_link("t.jp2", b"/etc/passwd")], "is a link"),
    ([("t.jp2", b"J" * 101)], "over the 100 allowed"),
    ([("t.jp2", b"J"), ("sub/t.jp2", b"K")], "appears twice"),
    ([("t.j2w", b"0.5")], "no \\['t.jp2'\\] inside"),
])
def test_extract_refuses_an_archive_that_is_not_what_it_should_be(tmp_path, members, message):
    archive = _zip(tmp_path / "a.zip", members)
    with pytest.raises(ValueError, match=message):
        imagery.extract_members(archive, tmp_path / "out", {"t.jp2": 100, "t.j2w": 100}, required=["t.jp2"])
    # nothing kept, nothing written anywhere else
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.zip"]


def test_extract_clears_the_staging_folder_of_an_interrupted_run(tmp_path):
    (tmp_path / "out.extracting").mkdir()
    (tmp_path / "out.extracting" / "half.jp2").write_bytes(b"half")
    archive = _zip(tmp_path / "a.zip", [("t.jp2", b"J")])
    imagery.extract_members(archive, tmp_path / "out", {"t.jp2": 100})
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["t.jp2"] and not (tmp_path / "out.extracting").exists()


# ------------------------------------------------------------ several files as one grid


def _part(name, array, col, row):
    return imagery.SourcePart(name, col, row, array.shape[2], array.shape[1],
                              lambda c, r, w, h, a=array: a[:, r:r + h, c:c + w])


def test_source_mosaic_reads_across_its_parts():
    whole = _texture(60, 80)
    mosaic = imagery.SourceMosaic((0.5, 0, 100.0, 0, -0.5, 200.0), [
        _part("nw", whole[:, :25, :30], 0, 0), _part("ne", whole[:, :25, 30:], 30, 0),
        _part("sw", whole[:, 25:, :30], 0, 25), _part("se", whole[:, 25:, 30:], 30, 25)])
    assert np.array_equal(mosaic.read(0, 0, 80, 60), whole)
    assert np.array_equal(mosaic.read(20, 15, 25, 30), whole[:, 15:45, 20:45])  # across both boundaries
    assert np.array_equal(mosaic.read(31, 2, 5, 5), whole[:, 2:7, 31:36])  # inside one part
    assert mosaic.touching(20, 15, 25, 30) == ["ne", "nw", "se", "sw"] and mosaic.touching(31, 2, 5, 5) == ["ne"]
    assert mosaic.touching(0, 30, 30, 5) == ["sw"] and mosaic.touching(29, 30, 2, 5) == ["se", "sw"]
    assert mosaic.covers(0, 0, 80, 60) and mosaic.covers(20, 15, 25, 30)
    assert not mosaic.covers(-1, 0, 10, 10) and not mosaic.covers(75, 55, 10, 10) and not mosaic.covers(500, 500, 4, 4)
    # outside the parts: zeros, and the caller was told so by covers()
    out = mosaic.read(75, 55, 10, 10)
    assert np.array_equal(out[:, :5, :5], whole[:, 55:, 75:]) and not out[:, 5:, :].any() and not out[:, :, 5:].any()
    assert mosaic.transform == (0.5, 0.0, 100.0, 0.0, -0.5, 200.0)


def test_source_mosaic_refuses_overlapping_or_rotated_parts():
    a = _texture(10, 10)
    with pytest.raises(ValueError, match="overlap"):
        imagery.SourceMosaic(GRID_W, [_part("a", a, 0, 0), _part("b", a, 9, 9)])
    imagery.SourceMosaic(GRID_W, [_part("a", a, 0, 0), _part("b", a, 10, 0), _part("c", a, 0, 10)])  # touching is fine
    with pytest.raises(ValueError, match="north-up"):
        imagery.SourceMosaic((0.5, 0.01, 0, 0, -0.5, 0), [])


def _pema_file(path, tile_id, crs="EPSG:3365", shift_ft=0.0, size=imagery.PEMA_TILE_PX, count=4, pixel_ft=0.5):
    """A stand-in for a PEMA file: a sparse GeoTIFF of the real size on the
    real grid (unwritten blocks read as zero, so it is a few hundred kB).
    Returns the dataset open for writing."""
    import rasterio
    from rasterio.transform import Affine

    west, _, _, north = imagery.pema_tile_bounds(tile_id)
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        return rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=count, dtype="uint8", crs=crs,
                             transform=Affine(pixel_ft, 0, west + shift_ft, 0, -pixel_ft, north), tiled=True,
                             blockxsize=512, blockysize=512, SPARSE_OK=True)


def test_a_pema_file_must_be_where_its_name_says(tmp_path):
    _pema_file(tmp_path / "ok.jp2", WEST).close()
    with imagery.open_pema_jp2(tmp_path / "ok.jp2", WEST) as ds:
        assert tuple(ds.transform)[:6] == GRID_W and (ds.width, ds.height, ds.count) == (20000, 20000, 4)
    # the same projection under another NAD83 label is the same grid (EPSG:2272 is NAD83(1986), EPSG:6565 NAD83(2011))
    for code in ("EPSG:2272", "EPSG:6565"):
        _pema_file(tmp_path / "label.jp2", WEST, crs=code).close()
        imagery.open_pema_jp2(tmp_path / "label.jp2", WEST).close()
    # the file of one tile under the name of another
    with pytest.raises(ValueError, match="its name says"):
        imagery.open_pema_jp2(tmp_path / "ok.jp2", EAST)
    cases = {
        "half a pixel off": dict(shift_ft=0.25),
        "another pixel size": dict(pixel_ft=1.0, size=10000),
        "another size": dict(size=10000),
        "the north zone's projection": dict(crs="EPSG:3363"),
        "metres": dict(crs="EPSG:3364"),
        "two bands": dict(count=2),
    }
    for what, kw in cases.items():
        _pema_file(tmp_path / "bad.jp2", WEST, **kw).close()
        with pytest.raises(ValueError):
            imagery.open_pema_jp2(tmp_path / "bad.jp2", WEST)
    with pytest.raises(ValueError, match="not a PEMA South-zone tile id"):
        imagery.open_pema_jp2(tmp_path / "ok.jp2", "nonsense")


def test_a_sidecar_file_does_not_move_a_pema_file(tmp_path):
    # GDAL would take a ".aux.xml" next to the file over the file's own georeference; open_pema_jp2 must not
    _pema_file(tmp_path / "t.jp2", WEST).close()
    (tmp_path / "t.jp2.aux.xml").write_text(
        "<PAMDataset><GeoTransform>2620010.0, 0.5, 0, 230000.0, 0, -0.5</GeoTransform></PAMDataset>")
    (tmp_path / "t.j2w").write_text("0.5\n0\n0\n-0.5\n2620010.25\n229999.75\n")
    with imagery.open_pema_jp2(tmp_path / "t.jp2", WEST) as ds:
        assert tuple(ds.transform)[:6] == GRID_W
        assert [p for p in ds.files if p.endswith(".aux.xml")] == []


def test_pema_files_are_placed_by_their_names(tmp_path):
    from rasterio.windows import Window

    marks = {WEST: 10, EAST: 20, "22002620PAS": 30, "22002630PAS": 40}
    datasets = {}
    for tile_id, value in marks.items():
        with _pema_file(tmp_path / f"{tile_id}.jp2", tile_id) as ds:
            # a mark in the corner nearest the point where the four files meet
            col = 19990 if tile_id.endswith("2620PAS") else 0
            row = 19990 if tile_id.startswith("2300") else 0
            ds.write(np.full((3, 10, 10), value, np.uint8), indexes=[1, 2, 3], window=Window(col, row, 10, 10))
        datasets[tile_id] = imagery.open_pema_jp2(tmp_path / f"{tile_id}.jp2", tile_id)
    try:
        mosaic = imagery.pema_mosaic(datasets)
        assert mosaic.transform == GRID_W  # starts at the north-west file's corner
        assert {(p.name, p.col, p.row) for p in mosaic.parts} == {
            (WEST, 0, 0), (EAST, 20000, 0), ("22002620PAS", 0, 20000), ("22002630PAS", 20000, 20000)}
        block = mosaic.read(19990, 19990, 20, 20)
        assert block.shape == (3, 20, 20)
        assert (block[:, :10, :10] == 10).all() and (block[:, :10, 10:] == 20).all()
        assert (block[:, 10:, :10] == 30).all() and (block[:, 10:, 10:] == 40).all()
        assert mosaic.covers(0, 0, 40000, 40000) and not mosaic.covers(39999, 39999, 2, 2)
        # two files only: the grid starts at the first, and the other half is not covered
        pair = imagery.pema_mosaic({k: datasets[k] for k in (EAST, "22002630PAS")})
        assert pair.transform == (0.5, 0.0, 2630000.0, 0.0, -0.5, 230000.0)
        assert np.array_equal(pair.read(0, 19990, 10, 20), block[:, :, 10:])
    finally:
        for ds in datasets.values():
            ds.close()


# ------------------------------------------------------------ cutting one tile


def test_a_cut_tile_matches_the_direct_computation():
    src, grid = _window(COURTHOUSE)
    tile = imagery.cut_tile(src, grid, *COURTHOUSE, Z)
    assert tile.shape == (256, 256, 3) and tile.dtype == np.uint8
    direct = imagery.sample_tile_direct(src, grid, *COURTHOUSE, Z)
    assert direct.shape == (256, 256, 3)
    assert np.sqrt(np.mean((tile - direct) ** 2)) < 1.0  # 8-bit counts: rounding and the filters' small difference
    found = imagery.registration_shift(tile, src, grid, *COURTHOUSE, Z)
    assert found["shift_m"] < 0.002 and found["rms_dn"] < 0.6
    # sampling at the pixel centres only (no averaging over the pixel) gives the same picture of a smooth source
    centres = imagery.sample_tile_direct(src, grid, *COURTHOUSE, Z, supersample=1)
    assert np.sqrt(np.mean((tile - centres) ** 2)) < 1.0


@pytest.mark.parametrize("resampling", ["bilinear", "cubic", "lanczos", "average"])
def test_no_filter_moves_the_picture(resampling):
    src, grid = _window(COURTHOUSE)
    tile = imagery.cut_tile(src, grid, *COURTHOUSE, Z, resampling=resampling)
    assert imagery.registration_shift(tile, src, grid, *COURTHOUSE, Z)["shift_m"] < 0.003


def test_a_feature_lands_on_the_pixel_the_scene_build_expects():
    build_scene = _script("05_build_scene.py")
    x, y = COURTHOUSE
    col, row, width, height = imagery.tile_source_window(x, y, Z, GRID_W)
    grid = imagery.window_transform(GRID_W, col, row)
    # one bright blob at a known spot of the source, off the pixel lattice
    spot_col, spot_row = width / 2 + 13.3, height / 2 - 21.7
    rows, cols = np.mgrid[0:height, 0:width] + 0.5
    blob = 250 * np.exp(-((cols - spot_col) ** 2 + (rows - spot_row) ** 2) / (2 * 3.0**2))
    src = np.repeat(blob.round().astype(np.uint8)[None], 3, axis=0)
    tile = imagery.cut_tile(src, grid, x, y, Z)[..., 0].astype(float)
    jj, ii = np.mgrid[0:256, 0:256] + 0.5
    found = (np.sum(tile * ii) / tile.sum(), np.sum(tile * jj) / tile.sum())
    # where the scene build looks for that spot: its lon/lat through merc_px, from the tile's corner
    lon, lat = datum.to_lonlat(grid[2] + grid[0] * spot_col, grid[5] + grid[4] * spot_row, imagery.PEMA_CRS)
    px, py = build_scene.merc_px(lon, lat, Z)
    assert found == pytest.approx((float(px) - x * 256, float(py) - y * 256), abs=0.02)  # 0.02 px is 5 mm


@pytest.mark.parametrize("cols, rows", [(1.0, 0.0), (0.0, -1.0), (0.4, 0.3), (-0.13, 0.47), (0.05, -0.05), (-5.9, 0.9)])
def test_registration_shift_measures_a_source_declared_in_the_wrong_place(cols, rows):
    src, grid = _window(COURTHOUSE, margin=40)
    # the grid is declared `cols` pixels east and `rows` pixels south of where it is,
    # so the tile's content appears that far east and south
    moved = imagery.cut_tile(src, imagery.window_transform(grid, cols, rows), *COURTHOUSE, Z)
    found = imagery.registration_shift(moved, src, grid, *COURTHOUSE, Z)
    assert found["east_m"] == pytest.approx(cols * PX_M, abs=0.002)
    assert found["north_m"] == pytest.approx(-rows * PX_M, abs=0.002)
    assert found["shift_m"] == pytest.approx(math.hypot(cols, rows) * PX_M, abs=0.002)
    assert found["rms_dn_at_best"] < 0.6 and (found["rms_dn"] > found["rms_dn_at_best"] or abs(cols) < 0.1)


def test_a_tile_from_somewhere_else_is_not_mistaken_for_a_match():
    src, grid = _window(COURTHOUSE, margin=40)
    good = imagery.registration_shift(imagery.cut_tile(src, grid, *COURTHOUSE, Z), src, grid, *COURTHOUSE, Z)
    assert good["correlation"] > 0.999
    # another picture altogether: there is still a "best" offset, but nothing matches there
    other, _ = _window(COURTHOUSE, margin=40, seed=5)
    try:
        found = imagery.registration_shift(imagery.cut_tile(other, grid, *COURTHOUSE, Z), src, grid, *COURTHOUSE, Z,
                                           supersample=1)
    except ValueError as exc:  # or the search walks off the pixels it was given
        assert "outside the source array" in str(exc)
    else:
        assert found["correlation"] < 0.9 and found["rms_dn_at_best"] > 10
    # an error far larger than the margin read around the tile: reported, never a quiet small number
    wide, wide_grid = _window(COURTHOUSE, margin=120)
    far = imagery.cut_tile(wide, imagery.window_transform(wide_grid, 100.0, 0.0), *COURTHOUSE, Z)
    try:
        found = imagery.registration_shift(far, src, grid, *COURTHOUSE, Z, supersample=1)
    except ValueError as exc:
        assert "outside the source array" in str(exc)
    else:
        assert found["correlation"] < 0.9


def test_cut_tile_needs_the_whole_window_and_three_8_bit_bands():
    src, grid = _window(COURTHOUSE)
    with pytest.raises(ValueError, match="does not cover"):
        imagery.cut_tile(src[:, :-1, :], grid, *COURTHOUSE, Z)
    with pytest.raises(ValueError, match="does not cover"):
        imagery.cut_tile(src, imagery.window_transform(grid, 1, 0), *COURTHOUSE, Z)
    with pytest.raises(ValueError, match="uint8"):
        imagery.cut_tile(src.astype(np.float32), grid, *COURTHOUSE, Z)
    with pytest.raises(ValueError, match="uint8"):
        imagery.cut_tile(src[:2], grid, *COURTHOUSE, Z)
    # a larger array around the same window gives the same tile, to the byte
    big, big_grid = _window(COURTHOUSE, margin=50)
    assert np.array_equal(imagery.cut_tile(big, big_grid, *COURTHOUSE, Z), imagery.cut_tile(src, grid, *COURTHOUSE, Z))


def test_cutting_changes_no_tone():
    # a flat source stays exactly flat, and a texture keeps its mean
    col, row, width, height = imagery.tile_source_window(*COURTHOUSE, Z, GRID_W)
    grid = imagery.window_transform(GRID_W, col, row)
    flat = np.empty((3, height, width), np.uint8)
    flat[0], flat[1], flat[2] = 17, 128, 250
    tile = imagery.cut_tile(flat, grid, *COURTHOUSE, Z)
    assert (tile[..., 0] == 17).all() and (tile[..., 1] == 128).all() and (tile[..., 2] == 250).all()
    src, grid = _window(COURTHOUSE)
    tile = imagery.cut_tile(src, grid, *COURTHOUSE, Z)
    inner = src[:, 16:-16, 16:-16]
    assert tile.mean(axis=(0, 1)) == pytest.approx(inner.mean(axis=(1, 2)), abs=0.5)


# ------------------------------------------------------------ cutting many tiles


def _seam_mosaic(tile, margin=20):
    """A texture around `tile`'s source window, as one array and as a mosaic
    of four parts that meet inside the window."""
    col, row, width, height = imagery.tile_source_window(*tile, Z, GRID_W)
    whole = _texture(height + 2 * margin, width + 2 * margin, col - margin, row - margin)
    grid = imagery.window_transform(GRID_W, col - margin, row - margin)
    k, m = whole.shape[2] // 2 + 7, whole.shape[1] // 2 - 11
    parts = [_part("nw", whole[:, :m, :k], 0, 0), _part("ne", whole[:, :m, k:], k, 0),
             _part("sw", whole[:, m:, :k], 0, m), _part("se", whole[:, m:, k:], k, m)]
    return whole, grid, imagery.SourceMosaic(grid, parts)


def test_a_tile_across_file_boundaries_has_no_seam(tmp_path):
    whole, grid, mosaic = _seam_mosaic(SEAM)
    assert mosaic.touching(*imagery.tile_source_window(*SEAM, Z, grid)) == ["ne", "nw", "se", "sw"]
    counts = imagery.cut_tiles(mosaic, [SEAM], Z, tmp_path / "tiles")
    assert counts == {"written": 1, "existing": 0, "without_coverage": 0}
    # the same tile cut from the texture in one piece: the same file, byte for byte
    imagery.save_tile(tmp_path / "one_piece.jpg", imagery.cut_tile(whole, grid, *SEAM, Z))
    x, y = SEAM
    assert (tmp_path / "tiles" / f"{y}_{x}.jpg").read_bytes() == (tmp_path / "one_piece.jpg").read_bytes()


def test_tiles_are_written_once_as_rgb_jpeg(tmp_path):
    whole, grid, mosaic = _seam_mosaic(COURTHOUSE)
    out = tmp_path / "19"
    x, y = COURTHOUSE
    assert imagery.cut_tiles(mosaic, [COURTHOUSE], Z, out) == {"written": 1, "existing": 0, "without_coverage": 0}
    path = out / f"{y}_{x}.jpg"
    with Image.open(path) as image:
        assert image.format == "JPEG" and image.mode == "RGB" and image.size == (256, 256)
        assert image.info.get("progressive") in (None, 0, False)
        stored = np.asarray(image)
    # quality 95 without chroma subsampling: within a few counts of what was cut
    cut = imagery.cut_tile(whole, grid, x, y, Z)
    assert np.abs(stored.astype(int) - cut).max() <= 12 and np.sqrt(np.mean((stored.astype(float) - cut) ** 2)) < 2.5
    assert sorted(p.name for p in out.iterdir()) == [path.name]  # no ".part" left behind
    # a second run leaves the file alone
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    assert imagery.cut_tiles(mosaic, [COURTHOUSE], Z, out) == {"written": 0, "existing": 1, "without_coverage": 0}
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    # ... even if what is there is something else entirely: raw files are not rewritten
    path.write_bytes(b"kept as it is")
    assert imagery.cut_tiles(mosaic, [COURTHOUSE], Z, out)["written"] == 0 and path.read_bytes() == b"kept as it is"


def test_a_tile_the_source_does_not_cover_gets_a_marker_and_no_image(tmp_path):
    _, _, mosaic = _seam_mosaic(COURTHOUSE)  # covers the courthouse tile's window, not all of its neighbours'
    out = tmp_path / "19"
    x, y = COURTHOUSE
    tiles = [COURTHOUSE, (x + 1, y), (x + 40, y)]  # the second half covered, the third not at all
    assert imagery.cut_tiles(mosaic, tiles, Z, out) == {"written": 1, "existing": 0, "without_coverage": 2}
    assert sorted(p.name for p in out.iterdir()) == [f"{y}_{x}.jpg", f"{y}_{x + 1}.none", f"{y}_{x + 40}.none"]
    assert (out / f"{y}_{x + 1}.none").stat().st_size == 0
    assert imagery.cut_tiles(mosaic, tiles, Z, out) == {"written": 0, "existing": 1, "without_coverage": 2}


def test_how_the_work_is_batched_does_not_change_a_tile(tmp_path):
    x, y = COURTHOUSE
    tiles = [(x, y), (x - 1, y), (x, y - 1), (x - 1, y - 1)]
    windows = [imagery.tile_source_window(tx, ty, Z, GRID_W) for tx, ty in tiles]
    col0, row0 = min(w[0] for w in windows), min(w[1] for w in windows)
    col1, row1 = max(w[0] + w[2] for w in windows), max(w[1] + w[3] for w in windows)
    whole = _texture(row1 - row0, col1 - col0, col0, row0)
    mosaic = imagery.SourceMosaic(imagery.window_transform(GRID_W, col0, row0), [_part("all", whole, 0, 0)])
    seen = []
    imagery.cut_tiles(mosaic, tiles, Z, tmp_path / "blocks", block=8, report=lambda c: seen.append(dict(c)))
    imagery.cut_tiles(mosaic, tiles, Z, tmp_path / "single", block=1)
    for tx, ty in tiles:
        name = f"{ty}_{tx}.jpg"
        assert (tmp_path / "blocks" / name).read_bytes() == (tmp_path / "single" / name).read_bytes()
        # and each equals the tile cut on its own from its own window
        imagery.save_tile(tmp_path / "alone.jpg", imagery.cut_tile(*_window((tx, ty)), tx, ty, Z))
        assert (tmp_path / "blocks" / name).read_bytes() == (tmp_path / "alone.jpg").read_bytes()
    assert seen and seen[-1] == {"written": 4, "existing": 0, "without_coverage": 0}


# ------------------------------------------------------------ looking at the tiles


def _save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, quality=100, subsampling=0)


def test_scan_finds_blank_tiles_and_counts_every_pixel(tmp_path):
    flat = np.full((256, 256, 3), (40, 120, 200), np.uint8)
    black = np.zeros((256, 256, 3), np.uint8)
    half_white = np.full((256, 256, 3), 90, np.uint8)
    half_white[:, :140] = 255
    photo = np.ascontiguousarray(_texture(256, 256).transpose(1, 2, 0))
    stripes = np.full((256, 256, 3), 90, np.uint8)
    stripes[:, ::16] = 200  # edges in one direction only
    tiles = {"flat": flat, "black": black, "half_white": half_white, "photo": photo, "stripes": stripes}
    for name, array in tiles.items():
        _save(tmp_path / f"{name}.jpg", array)
    figures, histograms = imagery.scan_tiles(sorted(tmp_path.glob("*.jpg")))
    assert {n for n, f in figures.items() if imagery.is_blank(f)} == {"flat.jpg", "black.jpg", "half_white.jpg"}
    assert figures["flat.jpg"]["luma_mean"] == pytest.approx(105, abs=1) and figures["flat.jpg"]["luma_std"] < 1
    assert figures["black.jpg"]["dark_fraction"] == 1.0 and figures["half_white.jpg"]["bright_fraction"] > 0.5
    assert figures["photo.jpg"]["luma_std"] > 5 and figures["photo.jpg"]["dark_fraction"] == 0
    # texture: only a tile with edges in two directions scores (that is what pins a shift down)
    assert figures["photo.jpg"]["texture"] > 1 > figures["stripes.jpg"]["texture"]
    assert figures["flat.jpg"]["texture"] < 0.01
    assert histograms.shape == (4, 256) and (histograms.sum(axis=1) == 5 * 65536).all()
    # the flat tile's 65,536 pixels, within a count of its colour (JPEG rounds)
    assert histograms[0, 39:42].sum() >= 65536 and histograms[1, 119:122].sum() >= 65536
    assert histograms[2, 199:202].sum() >= 65536
    assert histograms[3, 0] >= 65536  # luminance of the black tile
    with pytest.raises(ValueError, match="not a 256 px tile"):
        _save(tmp_path / "small" / "s.jpg", np.zeros((100, 256, 3), np.uint8))
        imagery.scan_tiles([tmp_path / "small" / "s.jpg"])


def test_tone_statistics_are_plain_counts():
    histograms = np.zeros((4, 256), np.int64)
    histograms[0, [10, 20]] = [300, 100]  # red: three quarters at 10, one quarter at 20
    histograms[1, 100] = 400
    histograms[2, [0, 255]] = [200, 200]
    histograms[3, [50, 60, 70, 80]] = 100
    tone = imagery.tone_statistics(histograms)
    assert tone["pixel_count"] == 400
    assert tone["mean_rgb"] == [12.5, 100.0, 127.5] and tone["median_rgb"] == [10, 100, 0]
    assert tone["luminance_mean"] == 65.0 and tone["luminance_median"] == 60
    assert tone["percentiles"]["luminance"] == {"1": 50, "5": 50, "25": 50, "50": 60, "75": 70, "95": 80, "99": 80}
    assert tone["percentiles"]["red"]["75"] == 10 and tone["percentiles"]["red"]["95"] == 20
    assert tone["luminance_histogram"][50] == 100 and sum(tone["luminance_histogram"]) == 400
    assert tone["rgb_histograms"]["blue"][255] == 200 and len(tone["rgb_histograms"]["green"]) == 256
    json.dumps(tone)  # plain numbers all the way down


def test_mosaic_thumbnail_pastes_tiles_where_they_belong(tmp_path):
    colors = {(10, 20): (200, 40, 40), (11, 20): (40, 200, 40), (10, 21): (40, 40, 200)}  # (11, 21) is missing
    for (x, y), color in colors.items():
        _save(tmp_path / f"{y}_{x}.jpg", np.full((256, 256, 3), color, np.uint8))
    thumb = imagery.mosaic_thumbnail(tmp_path, (10, 11, 20, 21), width=128)
    assert thumb.size == (128, 128) and thumb.mode == "RGB"
    px = np.asarray(thumb).astype(int)
    for (x, y), color in colors.items():
        assert np.abs(px[(y - 20) * 64 + 32, (x - 10) * 64 + 32] - color).max() <= 3
    assert np.abs(px[96, 96] - 128).max() <= 1  # the missing tile: the scene build's grey
    wide = imagery.mosaic_thumbnail(tmp_path, (10, 11, 20, 20), width=100)
    assert wide.size == (100, 50)


# ------------------------------------------------------------ scripts/03_fetch_imagery.py, end to end

FGDC = """<metadata><idinfo>
<timeperd><timeinfo><rngdates><begdate>20210124</begdate><enddate>20210319</enddate></rngdates></timeinfo></timeperd>
<accconst>{access}</accconst>
<useconst>None. However, users should be aware that temporal changes
   may have occurred. Acknowledgement would be appreciated.</useconst>
</idinfo></metadata>"""


class _Site:
    """A temporary data/raw, stand-in zips for the two PEMA files the two
    test tiles need, a fake index and a fake download, and the script."""

    tiles = [COURTHOUSE, SEAM]

    def __init__(self, tmp_path, monkeypatch, access="No restrictions apply to these data.", shift_ft=0.0):
        from rasterio.windows import Window

        self.raw, self.out = tmp_path / "raw", tmp_path / "output"
        self.raw.mkdir()
        self.script = _script("03_fetch_imagery.py")
        # a texture where the two tiles are (with room for the check's margin), split between the files
        windows = [imagery.tile_source_window(x, y, Z, GRID_W, margin_px=90) for x, y in self.tiles]
        col0, row0 = min(w[0] for w in windows), min(w[1] for w in windows)
        col1, row1 = max(w[0] + w[2] for w in windows), max(w[1] + w[3] for w in windows)
        texture = _texture(row1 - row0, col1 - col0, col0, row0)
        split = 20000 - col0  # the boundary between the two files, in texture columns
        self.remote = {}
        for tile_id, block, col in ((WEST, texture[:, :, :split], col0), (EAST, texture[:, :, split:], 0)):
            stem = imagery.pema_stem(tile_id)
            with _pema_file(tmp_path / f"{stem}.jp2", tile_id, shift_ft=shift_ft) as ds:
                ds.write(block, indexes=[1, 2, 3], window=Window(col, row0, block.shape[2], block.shape[1]))
                west, north = ds.transform.c, ds.transform.f
            _zip(tmp_path / f"{stem}.zip", [
                (f"{stem}.jp2", (tmp_path / f"{stem}.jp2").read_bytes()),
                (f"{stem}.j2w", f"0.5\n0.0\n0.0\n-0.5\n{west + 0.25}\n{north - 0.25}\n"),
                (f"{stem}.jp2.aux.xml",
                 f"<PAMDataset><GeoTransform> {west}, 0.5, 0, {north}, 0, -0.5</GeoTransform></PAMDataset>"),
                (f"{stem}.xml", FGDC.format(access=access)),
                ("readme.txt", "not wanted"),
            ])
            (tmp_path / f"{stem}.jp2").unlink()
            self.remote[_url(tile_id)] = tmp_path / f"{stem}.zip"
        self.downloads = []

        def download(url, dest, **kw):
            assert kw.get("expect_content_type")
            if dest.exists():
                return False
            self.downloads.append(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(self.remote[url], dest)
            return True

        x0, x1, y = COURTHOUSE[0], SEAM[0], COURTHOUSE[1]
        west, south, _, north = imagery.tile_bounds(x0, y, Z)
        east = imagery.tile_bounds(x1, y, Z)[2]
        self.cfg = {"name": "t", "imagery_zoom": Z, "imagery": {"service": "PEMA_2021"},
                    "bbox_wgs84": [west, south, east, north]}
        monkeypatch.setattr(sources, "RAW", self.raw)
        monkeypatch.setattr(sources, "MANIFEST", self.raw / "MANIFEST.json")
        monkeypatch.setattr(nodata, "RAW", self.raw)
        monkeypatch.setattr(sources, "download", download)
        monkeypatch.setattr(imagery, "area_tiles", lambda cfg: list(self.tiles))
        monkeypatch.setattr(imagery, "tile_range", lambda cfg: (x0, x1, y, y))
        monkeypatch.setattr(self.script, "load_config", lambda: self.cfg)
        monkeypatch.setattr(self.script, "render_extent_wgs84", lambda cfg: [west, south, east, north])
        monkeypatch.setattr(self.script, "area_dir", lambda cfg, *parts: self.out.joinpath(cfg["name"], *parts))
        monkeypatch.setattr(self.script, "fetch_index", lambda cfg, z: (
            "imagery_src/PEMA_2021/t_tile_index.geojson", [_index_feature(WEST), _index_feature(EAST)]))

    def manifest(self):
        return json.loads((self.raw / "MANIFEST.json").read_text())


@pytest.fixture
def site(tmp_path, monkeypatch):
    return _Site(tmp_path, monkeypatch)


def test_fetch_script_end_to_end(site, capsys):
    site.script.main()
    src, tiles_dir = site.raw / "imagery_src" / "PEMA_2021", site.raw / "imagery" / "PEMA_2021" / "19"
    (x0, y), x1 = COURTHOUSE, SEAM[0]

    # downloaded once each, extracted into a folder of their own, the unwanted member left in the zip
    assert sorted(site.downloads) == sorted([_url(WEST), _url(EAST)])
    assert sorted(p.name for p in src.iterdir()) == [
        "23002620PAS_PEMA_2021", "23002620PAS_PEMA_2021.zip", "23002630PAS_PEMA_2021", "23002630PAS_PEMA_2021.zip"]
    assert sorted(p.name for p in (src / "23002620PAS_PEMA_2021").iterdir()) == [
        "23002620PAS_PEMA_2021.j2w", "23002620PAS_PEMA_2021.jp2", "23002620PAS_PEMA_2021.jp2.aux.xml",
        "23002620PAS_PEMA_2021.xml"]

    # the tiles, and nothing else, in the layout the scene build reads
    assert sorted(p.name for p in tiles_dir.iterdir()) == [f"{y}_{x0}.jpg", f"{y}_{x1}.jpg"]

    manifest = site.manifest()
    source = manifest["imagery_src/PEMA_2021/23002620PAS_PEMA_2021.zip"]
    zip_path = src / "23002620PAS_PEMA_2021.zip"
    assert source["url"] == _url(WEST) and source["bytes"] == zip_path.stat().st_size
    assert source["sha256"] == sources.sha256_file(zip_path)
    assert source["license"].startswith("No named licence.")
    assert "No restrictions apply to these data." in source["license"]
    assert "Acknowledgement would be appreciated." in source["license"]  # the text that came in the zip
    assert source["credit"] == ("Aerial imagery: Pennsylvania Emergency Management Agency (PEMA) orthoimagery, "
                                "2021, via PASDA")
    assert source["flight_date"] == "2021-01-24"
    assert source["delivery_acquisition_range"] == ["2021-01-24", "2021-03-19"]
    assert source["left_in_zip"] == ["readme.txt"] and set(source["extracted"]) == {
        p.name for p in (src / "23002620PAS_PEMA_2021").iterdir()}
    jp2 = source["extracted"]["23002620PAS_PEMA_2021.jp2"]
    assert jp2["sha256"] == sources.sha256_file(src / "23002620PAS_PEMA_2021" / "23002620PAS_PEMA_2021.jp2")
    geo = source["georeference"]
    assert geo["crs"] == "EPSG:3365" and geo["transform"] == list(GRID_W)
    assert geo["bounds_ft"] == [2620000, 220000, 2630000, 230000]
    assert (geo["width"], geo["height"], geo["bands"], geo["dtype"]) == (20000, 20000, 4, "uint8")
    assert geo["agrees_with"] == ["the tile name", "aux xml", "world file"]

    area = manifest["imagery/t/PEMA_2021/19"]
    assert (area["zoom"], area["tile_x_range"], area["tile_y_range"]) == (19, [x0, x1], [y, y])
    assert (area["tile_count"], area["tiles_without_coverage"]) == (2, 0)
    assert area["source_tiles"] == ["imagery_src/PEMA_2021/23002620PAS_PEMA_2021.zip",
                                    "imagery_src/PEMA_2021/23002630PAS_PEMA_2021.zip"]
    assert area["flight_date"] == "2021-01-24"
    assert area["credit"] == source["credit"] and area["license"] == source["license"]
    assert area["resampling"].startswith("lanczos") and area["cut"]["jpeg_quality"] == 95
    assert "cut" in area["tile_url_template"] and "{y}_{x}.jpg" in area["tile_url_template"]
    assert "no datum transformation" in area["coordinates"] and area["description"]
    assert area["software"]["gdal"] and area["bbox_wgs84"] == [round(v, 7) for v in site.cfg["bbox_wgs84"]]

    # the readers: no missing tile, and the scene build's mosaic is the two tiles side by side
    assert nodata.missing_tile_boxes(site.cfg) == []
    build_scene = _script("05_build_scene.py")
    build_scene.RAW = site.raw
    mosaic, origin, z = build_scene.build_mosaic(site.cfg)
    assert mosaic.size == (512, 256) and origin == (x0 * 256, y * 256) and z == 19
    with Image.open(tiles_dir / f"{y}_{x1}.jpg") as tile:
        assert np.array_equal(np.asarray(mosaic)[:, 256:], np.asarray(tile))

    # the audit files
    audit = site.out / "t" / "audit"
    check = json.loads((audit / "imagery_check.json").read_text())
    assert check["passed"]
    assert check["tiles"]["needed"] == check["tiles"]["on_disk"] == check["tiles"]["cut_this_run"] == 2
    assert check["tiles"]["missing"] == [] and check["tiles"]["blank"] == [] and check["tiles"]["without_coverage"] == 0
    registration = check["registration"]
    assert registration["passed"] and registration["limit_m"] == 0.05 and registration["max_shift_m"] < 0.005
    assert [(r["tile"], r["cut_from"]) for r in registration["tiles"]] == [
        ([x0, y], [WEST]), ([x1, y], [WEST, EAST])]  # one inside a file, one across the boundary
    control = registration["control"]
    assert control["passed"] and control["expected_east_m"] == control["expected_north_m"] == 0.1006
    assert control["measured_east_m"] == pytest.approx(0.1006, abs=0.003)
    assert control["measured_north_m"] == pytest.approx(0.1006, abs=0.003)
    assert set(check["source_tiles"]) == {WEST, EAST} and check["source_tiles"][WEST]["transform"] == list(GRID_W)
    with Image.open(audit / "imagery_mosaic.jpg") as thumb:
        assert thumb.size == (2000, 1000)
    tone = json.loads((audit / "imagery_tone.json").read_text())
    assert tone["pixel_count"] == 2 * 65536 and tone["tile_count"] == 2 and len(tone["luminance_histogram"]) == 256
    assert 100 < tone["luminance_mean"] < 150 and len(tone["mean_rgb"]) == len(tone["median_rgb"]) == 3
    assert "check passed" in capsys.readouterr().out

    # a second run downloads nothing, cuts nothing and leaves the manifest and the tiles as they are
    def state():
        return (site.raw / "MANIFEST.json").read_text(), {p.name: p.stat().st_mtime_ns for p in tiles_dir.iterdir()}

    before = state()
    site.downloads.clear()
    site.script.main()
    assert site.downloads == []
    assert state() == before
    assert json.loads((audit / "imagery_check.json").read_text())["tiles"]["cut_this_run"] == 0
    assert "0 cut, 2 already on disk" in capsys.readouterr().out


def test_fetch_script_refuses_tiles_cut_with_other_settings(site):
    site.script.main()
    manifest = site.manifest()
    other = {**manifest["imagery/t/PEMA_2021/19"]["cut"], "resampling": "bilinear"}
    manifest["imagery/other_area/PEMA_2021/19"] = {"cut": other}
    (site.raw / "MANIFEST.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="other settings"):
        site.script.main()


def test_fetch_script_notices_a_changed_download(site):
    site.script.main()
    zip_path = site.raw / "imagery_src" / "PEMA_2021" / "23002620PAS_PEMA_2021.zip"
    zip_path.write_bytes(zip_path.read_bytes() + b"\0")
    with pytest.raises(SystemExit, match="not the file data/raw/MANIFEST.json records"):
        site.script.main()


def test_fetch_script_stops_at_terms_it_was_not_written_for(tmp_path, monkeypatch):
    site = _Site(tmp_path, monkeypatch, access="For internal use only.")
    with pytest.raises(SystemExit, match="terms this script was not written for"):
        site.script.main()
    assert not (site.raw / "imagery").exists() and not (site.raw / "MANIFEST.json").exists()


def test_fetch_script_stops_at_a_file_that_is_not_where_its_name_says(tmp_path, monkeypatch):
    # both files two pixels east of their names (sidecars and all): nothing is cut
    site = _Site(tmp_path, monkeypatch, shift_ft=1.0)
    with pytest.raises(ValueError, match="its name says"):
        site.script.main()
    assert not (site.raw / "imagery").exists()


def test_fetch_script_fails_the_check_when_tiles_are_in_the_wrong_place(site, monkeypatch):
    # cut with the source declared one pixel (0.15 m) east of where it is: the check must catch it
    real = imagery.cut_tiles

    def displaced(mosaic, tiles, z, out_dir, **kw):
        moved = imagery.SourceMosaic(imagery.window_transform(mosaic.transform, 1.0, 0.0), mosaic.parts)
        return real(moved, tiles, z, out_dir, **kw)

    monkeypatch.setattr(imagery, "cut_tiles", displaced)
    with pytest.raises(SystemExit, match="imagery check FAILED"):
        site.script.main()
    check = json.loads((site.out / "t" / "audit" / "imagery_check.json").read_text())
    assert not check["passed"] and not check["registration"]["passed"] and check["registration"]["control"]["passed"]
    assert [r["east_m"] for r in check["registration"]["tiles"]] == pytest.approx([PX_M, PX_M], abs=0.003)
    assert [r["north_m"] for r in check["registration"]["tiles"]] == pytest.approx([0.0, 0.0], abs=0.003)
    assert "imagery/t/PEMA_2021/19" not in site.manifest()  # the area is not reported as fetched


def test_fetch_script_is_for_the_pema_service_only(site):
    site.cfg["imagery"] = {"service": "CityImagery_2024_3in"}
    with pytest.raises(SystemExit, match="PEMA_2021"):
        site.script.main()


def test_fetch_script_helpers(tmp_path, monkeypatch):
    script = _script("03_fetch_imagery.py")
    # the sidecar grids, as the corner-based (a, b, c, d, e, f)
    (tmp_path / "t.j2w").write_text("0.5\n0.0\n0.0\n-0.5\n2620000.25\n229999.75\n")
    (tmp_path / "t.jp2.aux.xml").write_text(
        "<PAMDataset><SRS>x</SRS>\n<GeoTransform> 2.62e+006, 5.0e-001, 0.0e+000, 2.3e+005, 0.0e+000,-5.0e-001"
        "</GeoTransform></PAMDataset>")
    assert script.sidecar_grids(tmp_path, "t") == {"world_file": list(GRID_W), "aux_xml": list(GRID_W)}
    assert script.sidecar_grids(tmp_path, "absent") == {}
    (tmp_path / "t.j2w").write_text("not numbers")
    (tmp_path / "t.jp2.aux.xml").write_text("<PAMDataset/>")
    assert script.sidecar_grids(tmp_path, "t") == {"world_file": None, "aux_xml": None}
    # the terms and dates in the shipped metadata
    (tmp_path / "t.xml").write_text(FGDC.format(access="No restrictions apply to these data."))
    terms = script.shipped_terms(tmp_path, "t")
    assert terms["access"] == "No restrictions apply to these data."
    assert (terms["begin"], terms["end"]) == ("2021-01-24", "2021-03-19")
    assert terms["use"] == ("None. However, users should be aware that temporal changes may have occurred. "
                            "Acknowledgement would be appreciated.")  # line breaks and runs of spaces folded
    assert script.shipped_terms(tmp_path, "absent") == {"access": None, "use": None, "begin": None, "end": None}
    # a manifest entry is written when it changes, and only then
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(sources, "MANIFEST", tmp_path / "MANIFEST.json")
    assert script.record_if_changed("k", {"a": 1, "b": [1.5, 2]}) is True
    first = (tmp_path / "MANIFEST.json").read_text()
    assert script.record_if_changed("k", {"a": 1, "b": [1.5, 2]}) is False
    assert (tmp_path / "MANIFEST.json").read_text() == first
    assert script.record_if_changed("k", {"a": 2, "b": [1.5, 2]}) is True
    assert json.loads((tmp_path / "MANIFEST.json").read_text())["k"]["a"] == 2
