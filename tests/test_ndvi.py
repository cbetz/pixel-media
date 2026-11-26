"""Red and near-infrared of the aerial photo on the LiDAR lattice
(pixelmedia.ndvi): every cell is the mean of the source pixels in it, the
arrays lie on the lattice of the area's LiDAR grid, and the cache follows
the source files, the lattice and the code. Synthetic four-band files; the
last tests read Media's real data and skip without it."""

import hashlib
import json

import numpy as np
import pytest

from pixelmedia import datum, imagery, lidar, ndvi, projection, sources
from pixelmedia.projection import LocalFrame, load_config

rasterio = pytest.importorskip("rasterio")

CRS = imagery.PEMA_CRS
# Where four PEMA files meet, in EPSG:3365 feet: the files of the stand-in
# area lie around it, as Media's four do around (2,630,000, 220,000)
SEAM_FT = (2_630_000.0, 224_000.0)
LON0, LAT0 = datum.to_lonlat(*SEAM_FT, CRS)
BBOX = [LON0 - 0.01, LAT0 - 0.01, LON0 + 0.01, LAT0 + 0.01]
FRAME = LocalFrame(BBOX, origin=(LON0, LAT0))
RES = 0.5


def _write(path, bands, west_ft, north_ft, pixel_ft=0.5, crs=CRS, block=None):
    """A four-band (or other) uint8 GeoTIFF with its top-left corner at
    (west_ft, north_ft). bands is (count, rows, cols); block: stored in
    square tiles of that many pixels (default: in strips)."""
    from rasterio.transform import Affine

    bands = np.asarray(bands, np.uint8)
    layout = dict(tiled=True, blockxsize=block, blockysize=block) if block else {}
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(path, "w", driver="GTiff", width=bands.shape[2], height=bands.shape[1],
                           count=bands.shape[0], dtype="uint8", crs=crs,
                           transform=Affine(pixel_ft, 0, west_ft, 0, -pixel_ft, north_ft), **layout) as ds:
            ds.write(bands)
    return {"name": path.stem, "path": path}


def _plain(path, name):
    return rasterio.open(path)


def _noise(rows, cols, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 256, (4, rows, cols), dtype=np.uint8)


def _exact_cells(west_ft, north_ft, rows, cols, origin, pixel_ft=0.5, frame=FRAME):
    """(col, row) of the lattice cell every source pixel center falls in, as
    floats, by projecting each pixel on its own (the definition, with no
    shortcut): source grid -> lon/lat -> local meters -> lattice."""
    x = west_ft + (np.arange(cols) + 0.5) * pixel_ft
    y = north_ft - (np.arange(rows) + 0.5) * pixel_ft
    xx, yy = np.meshgrid(x, y)
    lon, lat = datum.to_lonlat(xx, yy, CRS)
    e, n = frame.to_local(lon, lat)
    return (np.asarray(e) - origin[0]) / RES, (origin[1] - np.asarray(n)) / RES


def _reference(bands, fx, fy, shape):
    """Per lattice cell: (rounded mean of band 1, of band 4, pixel count,
    cells beside a pixel center that lies within 1e-5 cell of a cell edge)."""
    col, row = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    idx = row[ok] * shape[1] + col[ok]
    n = np.bincount(idx, minlength=shape[0] * shape[1]).reshape(shape)
    out = []
    for band in (bands[0], bands[3]):
        s = np.bincount(idx, weights=band[ok].astype(float), minlength=shape[0] * shape[1]).reshape(shape)
        out.append(np.where(n > 0, np.floor(s / np.maximum(n, 1) + 0.5), 0).astype(np.uint8))
    near = (np.abs(fx - np.rint(fx)) < 1e-5) | (np.abs(fy - np.rint(fy)) < 1e-5)
    unsure = np.zeros(shape, bool)
    for dc in (-1, 0):
        for dr in (-1, 0):
            c, r = np.rint(fx[near]).astype(int) + dc, np.rint(fy[near]).astype(int) + dr
            keep = (c >= 0) & (c < shape[1]) & (r >= 0) & (r < shape[0])
            unsure[r[keep], c[keep]] = True
    return out[0], out[1], n, unsure


# ------------------------------------------------------------ the binning


def test_every_cell_is_the_mean_of_the_source_pixels_in_it(tmp_path):
    bands = _noise(420, 460)
    west, north = SEAM_FT[0] - 120.0, SEAM_FT[1] + 100.0
    src = _write(tmp_path / "a.tif", bands, west, north)
    origin, shape = (-30.0, 24.0), (80, 104)  # 52 x 40 m, inside the 70 x 64 m file
    got = ndvi.read_bands([src], FRAME, origin, shape, RES, opener=_plain)
    red, nir, n, unsure = _reference(bands, *_exact_cells(west, north, 420, 460, origin), shape)
    assert got.red.dtype == np.uint8 and got.nir.dtype == np.uint8 and got.valid.dtype == bool
    assert got.red.shape == got.nir.shape == got.valid.shape == shape
    assert unsure.sum() < 60, "the test's own tolerance touches only a few cells"
    sure = ~unsure
    assert np.array_equal(got.count[sure], n[sure])
    assert np.array_equal(got.red[sure], red[sure]) and np.array_equal(got.nir[sure], nir[sure])
    assert got.valid.all() and n.min() >= 8 and n.max() <= 16  # 0.5 m cells of 0.1524 m pixels: 10.8 each
    assert got.origin == origin and got.res == RES


def test_rows_run_from_the_north_and_columns_from_the_west(tmp_path):
    # a bright block of known ground: 6 to 14 m east and 3 to 9 m north of the frame's origin
    rows, cols = 400, 400
    west, north = SEAM_FT[0] - 80.0, SEAM_FT[1] + 90.0
    origin, shape = (-10.0, 20.0), (70, 80)
    fx, fy = _exact_cells(west, north, rows, cols, origin)
    e, n = origin[0] + fx * RES, origin[1] - fy * RES
    block = (e > 6) & (e < 14) & (n > 3) & (n < 9)
    bands = np.zeros((4, rows, cols), np.uint8)
    bands[0] = np.where(block, 200, 40)
    bands[3] = np.where(block, 90, 150)
    got = ndvi.read_bands([_write(tmp_path / "a.tif", bands, west, north)], FRAME, origin, shape, RES, opener=_plain)
    ce = origin[0] + (np.arange(shape[1]) + 0.5) * RES
    cn = origin[1] - (np.arange(shape[0]) + 0.5) * RES
    inside = ((ce > 6.5) & (ce < 13.5))[None, :] & ((cn > 3.5) & (cn < 8.5))[:, None]
    outside = ~(((ce > 5.5) & (ce < 14.5))[None, :] & ((cn > 2.5) & (cn < 9.5))[:, None])
    assert (got.red[inside] == 200).all() and (got.nir[inside] == 90).all()
    assert (got.red[outside] == 40).all() and (got.nir[outside] == 150).all()
    # the block's cells are rows 23..32 (3.5 to 8.5 m north of the origin: row 0 is the north edge), columns 33..46
    assert inside[23:33, 33:47].all() and inside.sum() == 10 * 14


def test_files_side_by_side_read_as_one(tmp_path):
    bands = _noise(300, 500, seed=3)
    west, north = SEAM_FT[0] - 125.0, SEAM_FT[1] + 75.0
    origin, shape = (-30.0, 18.0), (70, 130)
    whole = ndvi.read_bands([_write(tmp_path / "whole.tif", bands, west, north)], FRAME, origin, shape, RES,
                            opener=_plain)
    left = _write(tmp_path / "left.tif", bands[:, :, :250], west, north)
    right = _write(tmp_path / "right.tif", bands[:, :, 250:], west + 125.0, north)
    both = ndvi.read_bands([right, left], FRAME, origin, shape, RES, opener=_plain)
    assert both.valid.all()
    for name in ("red", "nir", "count"):
        assert np.array_equal(getattr(both, name), getattr(whole, name)), name
    # a cell on the boundary holds pixels of both files: one file alone gives it fewer
    alone = ndvi.read_bands([left], FRAME, origin, shape, RES, opener=_plain)
    straddling = alone.valid & (alone.count < whole.count)
    assert straddling.sum() >= shape[0] // 2


def test_cells_the_files_do_not_cover_are_not_valid(tmp_path):
    bands = _noise(200, 200, seed=5)
    west, north = SEAM_FT[0], SEAM_FT[1]  # the file lies south-east of the frame's origin
    got = ndvi.read_bands([_write(tmp_path / "a.tif", bands, west, north)], FRAME, (-20.0, 20.0), (80, 80), RES,
                          opener=_plain)
    assert not got.valid[:38, :].any() and not got.valid[:, :38].any()
    assert got.valid[42:, 42:].all()
    assert (got.red[~got.valid] == 0).all() and (got.nir[~got.valid] == 0).all() and (got.count[~got.valid] == 0).all()
    assert np.isnan(got.ndvi[~got.valid]).all() and np.isfinite(got.ndvi[got.valid]).all()


def test_ndvi_is_the_normalised_difference_of_the_two_bands(tmp_path):
    bands = np.zeros((4, 200, 200), np.uint8)
    bands[0], bands[3] = 60, 180  # grass in the sun
    bands[0, :, 100:], bands[3, :, 100:] = 100, 104  # asphalt
    got = ndvi.read_bands([_write(tmp_path / "a.tif", bands, SEAM_FT[0] - 50.0, SEAM_FT[1] + 50.0)], FRAME,
                          (-12.0, 12.0), (48, 48), RES, opener=_plain)
    assert got.ndvi.dtype == np.float32 and got.ndvi.shape == (48, 48)
    assert np.allclose(got.ndvi[:, :20], 0.5) and np.allclose(got.ndvi[:, 28:], 4.0 / 204.0, atol=1e-6)
    red, nir = got.red.astype(np.float32), got.nir.astype(np.float32)
    assert np.array_equal(got.ndvi, (nir - red) / (nir + red))
    # the helper for plain arrays: NaN where not valid and where both bands are zero
    out = ndvi.index(np.array([[0, 10, 30]], np.uint8), np.array([[0, 30, 10]], np.uint8),
                     np.array([[True, True, False]]))
    assert np.isnan(out[0, 0]) and out[0, 1] == np.float32(0.5) and np.isnan(out[0, 2])


def test_how_the_file_is_stored_and_read_changes_nothing(tmp_path, monkeypatch):
    bands = _noise(700, 300, seed=7)
    where = (SEAM_FT[0] - 75.0, SEAM_FT[1] + 175.0)
    lattice = (FRAME, (-20.0, 50.0), (200, 80), RES)
    whole = ndvi.read_bands([_write(tmp_path / "strips.tif", bands, *where)], *lattice, opener=_plain)
    # the same pixels in 64 px tiles, read two rows of tiles and one column of tiles at a time, binned 40 rows at a time
    tiles = _write(tmp_path / "tiles.tif", bands, *where, block=64)
    monkeypatch.setattr(ndvi, "READ_ROWS", 130)
    monkeypatch.setattr(ndvi, "READ_COLS", 70)
    monkeypatch.setattr(ndvi, "CHUNK_ROWS", 40)
    assert list(ndvi._read_windows((10, 100, 200, 400), (64, 64)))[:4] == [
        (100, 128, 10, 64), (100, 128, 64, 128), (100, 128, 128, 192), (100, 128, 192, 200)]
    opened = []

    def opener(path, name):
        opened.append(name)
        return rasterio.open(path)

    pieces = ndvi.read_bands([tiles], *lattice, opener=opener)
    for name in ("red", "nir", "count"):
        assert np.array_equal(getattr(pieces, name), getattr(whole, name)), name
    assert len(opened) > 1, "a new row of blocks is read through a fresh dataset"


def test_source_pixels_without_data_are_left_out(tmp_path):
    # a file that declares a no-data value: its empty corner takes no part in any cell's mean
    from rasterio.transform import Affine

    bands = _noise(200, 200, seed=11)
    bands[:, :80, :80] = 0
    path = tmp_path / "holes.tif"
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(path, "w", driver="GTiff", width=200, height=200, count=4, dtype="uint8", crs=CRS, nodata=0,
                           transform=Affine(0.5, 0, SEAM_FT[0] - 50.0, 0, -0.5, SEAM_FT[1] + 50.0)) as ds:
            ds.write(bands)
    got = ndvi.read_bands([{"name": "holes", "path": path}], FRAME, (-14.0, 14.0), (56, 56), RES, opener=_plain)
    inside, outside = got.valid[:18, :18], got.valid[30:, 30:]
    assert not inside.any() and outside.all()
    assert (got.count[:18, :18] == 0).all() and (got.red[:18, :18] == 0).all() and np.isnan(got.ndvi[:18, :18]).all()
    # a cell on the corner's edge is the mean of the pixels that have data: none of the zeros pulls it down
    edge = got.valid & (got.count < 8)
    assert edge.any() and got.red[edge].min() > 0


def test_a_source_without_a_fourth_band_is_refused(tmp_path):
    src = _write(tmp_path / "rgb.tif", _noise(100, 100)[:3], SEAM_FT[0], SEAM_FT[1])
    with pytest.raises(ValueError, match="four"):
        ndvi.read_bands([src], FRAME, (0.0, 0.0), (10, 10), RES, opener=_plain)
    # ... and so is one whose bands are not 8-bit: its counts are on another scale
    from rasterio.transform import Affine

    deep = tmp_path / "deep.tif"
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(deep, "w", driver="GTiff", width=100, height=100, count=4, dtype="uint16", crs=CRS,
                           transform=Affine(0.5, 0, SEAM_FT[0], 0, -0.5, SEAM_FT[1])) as ds:
            ds.write(np.full((4, 100, 100), 300, np.uint16))
    with pytest.raises(ValueError, match="8-bit"):
        ndvi.read_bands([{"name": "deep", "path": deep}], FRAME, (0.0, 0.0), (10, 10), RES, opener=_plain)


# ------------------------------------------------------------ an area: manifest, lattice, cache

IDS = ("23002620PAS", "23002630PAS")  # west and east of the seam, north of it


class _Area:
    """A temporary data/raw and data/processed: two stand-in PEMA files (of
    the real size, sparse) either side of the seam, their manifest entries,
    and a LiDAR grid cache that fixes the lattice."""

    cfg = {"name": "t", "bbox_wgs84": BBOX, "projection_origin": [LON0, LAT0], "imagery_zoom": 19,
           "imagery": {"service": "PEMA_2021"}}
    origin, shape = (-24.0, 21.0), (60, 96)  # 48 x 30 m across the seam, north of it

    def __init__(self, tmp_path, monkeypatch):
        self.raw, self.processed = tmp_path / "raw", tmp_path / "processed"
        self.raw.mkdir()
        self.processed.mkdir()
        monkeypatch.setattr(sources, "RAW", self.raw)
        monkeypatch.setattr(sources, "MANIFEST", self.raw / "MANIFEST.json")
        self.manifest = {imagery.manifest_key(self.cfg): {"zoom": 19, "source_tiles": []}}
        for i, tile_id in enumerate(IDS):
            self.write_file(tile_id, seed=i)
        self.write_manifest()
        self.write_grid(self.origin, self.shape)

    def paths(self, tile_id):
        stem = imagery.pema_stem(tile_id)
        return stem, self.raw / "imagery_src" / "PEMA_2021" / stem / f"{stem}.jp2"

    def write_file(self, tile_id, seed=0, count=4):
        from rasterio.transform import Affine
        from rasterio.windows import Window

        stem, path = self.paths(tile_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        west, _, _, north = imagery.pema_tile_bounds(tile_id)
        # 400 x 600 px of noise at the file's edge on the seam; the rest of the 20,000 px stays unwritten
        col = 19_600 if tile_id == IDS[0] else 0
        row = int((north - SEAM_FT[1]) / 0.5) - 300
        with rasterio.Env(GDAL_PAM_ENABLED="NO"):
            with rasterio.open(path, "w", driver="GTiff", width=20_000, height=20_000, count=count, dtype="uint8",
                               crs=CRS, transform=Affine(0.5, 0, west, 0, -0.5, north), tiled=True, blockxsize=512,
                               blockysize=512, SPARSE_OK=True) as ds:
                ds.write(_noise(600, 400, seed)[:count], window=Window(col, row, 400, 600))
        data = path.read_bytes()
        key = f"imagery_src/PEMA_2021/{stem}.zip"
        self.manifest[key] = {
            "extracted_to": f"imagery_src/PEMA_2021/{stem}/",
            "extracted": {f"{stem}.jp2": {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()},
                          f"{stem}.xml": {"bytes": 10, "sha256": "0" * 64}},
            "georeference": {"crs": CRS, "transform": [0.5, 0.0, float(west), 0.0, -0.5, float(north)],
                             "width": 20_000, "height": 20_000, "bands": count, "dtype": "uint8"},
        }
        tiles = self.manifest[imagery.manifest_key(self.cfg)]["source_tiles"]
        if key not in tiles:
            tiles.append(key)

    def write_manifest(self):
        (self.raw / "MANIFEST.json").write_text(json.dumps(self.manifest))

    def write_grid(self, origin, shape):
        np.savez_compressed(lidar.grid_cache_path(self.cfg, self.processed), dsm=np.zeros(shape, np.float32),
                            ground=np.zeros(shape, np.float32), struct=np.zeros(shape, np.float32),
                            origin=np.array(origin))

    def bands(self, **kw):
        return ndvi.for_area(self.cfg, processed=self.processed, **kw)


@pytest.fixture
def area(tmp_path, monkeypatch):
    return _Area(tmp_path, monkeypatch)


def test_an_area_without_a_four_band_source_has_no_bands(area, tmp_path):
    # Philadelphia's tiles came from a tile server: nothing in the manifest names a source file
    assert ndvi.source_files(load_config("oldcity")) is None
    assert ndvi.for_area(load_config("oldcity"), processed=area.processed) is None
    assert not list(area.processed.glob("oldcity*"))
    key = imagery.manifest_key(area.cfg)
    # the area's tiles are recorded, but without the files they were cut from
    area.manifest[key] = {"zoom": 19}
    area.write_manifest()
    assert ndvi.source_files(area.cfg) is None and area.bands() is None
    # ... or from three-band files
    area.manifest[key] = {"zoom": 19, "source_tiles": []}
    for tile_id in IDS:
        area.write_file(tile_id, count=3)
    area.write_manifest()
    assert ndvi.source_files(area.cfg) is None and area.bands() is None
    assert ndvi.cache_key(area.cfg, processed=area.processed) is None
    # no manifest at all
    (area.raw / "MANIFEST.json").unlink()
    assert area.bands() is None
    assert not ndvi.cache_path(area.cfg, area.processed).exists()


def test_the_bands_lie_on_the_lidar_lattice(area):
    files = ndvi.source_files(area.cfg)
    assert [f["name"] for f in files] == list(IDS) and all(f["path"].exists() and len(f["sha256"]) == 64 for f in files)
    assert ndvi.lattice(area.cfg, area.processed) == (area.origin, area.shape, lidar.RES_M)
    b = area.bands()
    assert b.red.shape == b.nir.shape == b.valid.shape == b.ndvi.shape == area.shape
    assert b.origin == area.origin and b.res == lidar.RES_M
    assert b.valid.all(), "the lattice lies inside the written parts of the two files"
    # the same numbers as reading the two files directly, and both files took part
    direct = ndvi.read_bands(files, projection.local_frame(area.cfg), area.origin, area.shape, lidar.RES_M)
    assert np.array_equal(b.red, direct.red) and np.array_equal(b.nir, direct.nir)
    assert sorted(b.meta["sources"]) == sorted(IDS) and all(v["pixels"] > 0 for v in b.meta["sources"].values())
    assert b.meta["mapping_error_cells"] < 1e-3


def test_the_second_call_reads_the_cache(area, monkeypatch):
    first = area.bands()
    path = ndvi.cache_path(area.cfg, area.processed)
    assert path == area.processed / "t_bands.npz" and path.exists()
    assert not [p for p in area.processed.iterdir() if p.name not in ("t_bands.npz", "t_lidar_grid.npz")]
    stamp = path.stat().st_mtime_ns

    def no_reading(*a, **k):
        raise AssertionError("the source files were opened although the cache is current")

    monkeypatch.setattr(imagery, "open_pema_jp2", no_reading)
    again = area.bands()
    assert path.stat().st_mtime_ns == stamp
    for name in ("red", "nir", "valid", "count"):
        assert np.array_equal(getattr(again, name), getattr(first, name)), name
    assert np.array_equal(again.ndvi, first.ndvi, equal_nan=True)
    assert again.origin == first.origin and again.res == first.res and again.meta == first.meta
    assert ndvi.load_cached(area.cfg, processed=area.processed) is not None
    # the cache is enough: the source files may be deleted to save room
    for tile_id in IDS:
        area.paths(tile_id)[1].unlink()
    assert np.array_equal(area.bands().red, first.red)


def test_the_cache_follows_the_source_files_the_lattice_and_the_code(area, monkeypatch):
    first = area.bands()
    key = ndvi.cache_key(area.cfg, processed=area.processed)
    assert key == ndvi.cache_key(area.cfg, processed=area.processed) and len(key) == 64
    # another source file under the same name
    area.write_file(IDS[1], seed=9)
    area.write_manifest()
    assert ndvi.cache_key(area.cfg, processed=area.processed) != key
    assert ndvi.load_cached(area.cfg, processed=area.processed) is None
    second = area.bands()
    east = second.valid & (second.count == first.count)
    assert not np.array_equal(second.red, first.red) and east.any()
    assert np.array_equal(second.red[:, :40], first.red[:, :40]), "the west file is the same"
    key = ndvi.cache_key(area.cfg, processed=area.processed)
    # another lattice
    area.write_grid((area.origin[0] + 2.0, area.origin[1]), (50, 80))
    assert ndvi.cache_key(area.cfg, processed=area.processed) != key
    third = area.bands()
    assert third.red.shape == (50, 80) and third.origin == (area.origin[0] + 2.0, area.origin[1])
    assert np.array_equal(third.red[:, :40], second.red[:50, 4:44])
    key = ndvi.cache_key(area.cfg, processed=area.processed)
    # the same corner, more cells
    area.write_grid((area.origin[0] + 2.0, area.origin[1]), (56, 84))
    assert ndvi.cache_key(area.cfg, processed=area.processed) != key
    wider = area.bands()
    assert wider.red.shape == (56, 84) and np.array_equal(wider.red[:50, :80], third.red)
    key = ndvi.cache_key(area.cfg, processed=area.processed)
    # another version of the code
    monkeypatch.setattr(ndvi, "VERSION", ndvi.VERSION + 1)
    assert ndvi.cache_key(area.cfg, processed=area.processed) != key
    assert ndvi.load_cached(area.cfg, processed=area.processed) is None


def test_the_cache_follows_the_frame(area):
    """The lattice is laid out in the area's local meters, so the same
    lattice under another projection origin covers other ground: the key
    must say so, and the bands be read again."""
    first = area.bands()
    key = ndvi.cache_key(area.cfg, processed=area.processed)
    path = ndvi.cache_path(area.cfg, area.processed)
    moved = {**area.cfg, "projection_origin": [LON0 + 1.2e-5, LAT0]}  # a meter east
    assert projection.local_frame(moved).to_local(LON0, LAT0)[0] == pytest.approx(-1.0, abs=0.05)
    assert ndvi.lattice(moved, area.processed) == ndvi.lattice(area.cfg, area.processed), "the lattice file is the same"
    assert ndvi.cache_key(moved, processed=area.processed) != key
    assert ndvi.load_cached(moved, processed=area.processed) is None, "the cached bands are those of the other frame"
    second = ndvi.for_area(moved, processed=area.processed)
    with np.load(path) as z:
        assert str(z["key"]) == ndvi.cache_key(moved, processed=area.processed), "read again and written under the new key"
    assert ndvi.load_cached(moved, processed=area.processed) is not None
    assert not np.array_equal(second.red, first.red)
    # the bands of the moved frame: what a direct read under that frame gives
    direct = ndvi.read_bands(ndvi.source_files(moved), projection.local_frame(moved), area.origin, area.shape, lidar.RES_M)
    assert np.array_equal(second.red, direct.red) and np.array_equal(second.nir, direct.nir)
    assert ndvi.load_cached(area.cfg, processed=area.processed) is None, "and no longer those of the first frame"
    # a meter north as well, and back: the first key again
    assert ndvi.cache_key({**area.cfg, "projection_origin": [LON0, LAT0 + 9e-6]}, processed=area.processed) not in (
        key, ndvi.cache_key(moved, processed=area.processed))
    assert ndvi.cache_key(dict(area.cfg), processed=area.processed) == key
    # what does not move a cell does not move the key: the camera, the bounding box, the datum shift
    same = {**area.cfg, "camera": {"view_bearing_deg": 10}, "bbox_wgs84": [v + 0.001 for v in BBOX],
            "wgs84_to_nad83_m": [0.4, -1.0]}
    assert ndvi.cache_key(same, processed=area.processed) == key


def _variant_of(function, tmp_path, name, old=None, new=None, docstring=None):
    """`function` of pixelmedia.ndvi from a file of its own, with one piece
    of its source replaced or another docstring: as if the module had been
    edited."""
    import importlib.util
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(function))
    if old is not None:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    if docstring is not None:
        start = source.index('"""')
        end = source.index('"""', start + 3) + 3
        source = source[:start] + '"""' + docstring + '"""' + source[end:]
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update({k: v for k, v in vars(ndvi).items() if not k.startswith("__")})  # the module's own names
    spec.loader.exec_module(module)
    return getattr(module, function.__name__)


def test_the_cache_follows_the_code_that_makes_the_numbers(area, tmp_path, monkeypatch):
    """Not only the number raised by hand (VERSION): the code of the
    functions that read and bin is part of the key, statement by statement;
    its docstrings and comments are not."""
    first = area.bands()
    key = ndvi.cache_key(area.cfg, processed=area.processed)
    mean = ndvi._mean
    try:
        # another wording of a docstring, and a comment: the same code, the same key
        reworded = _variant_of(ndvi._mean, tmp_path, "reworded", old="        n = count[r0:r0 + 512].astype(np.uint32)\n",
                               new="        n = count[r0:r0 + 512].astype(np.uint32)  # the cells' pixel counts\n",
                               docstring="The mean of each cell, said otherwise.")
        monkeypatch.setattr(ndvi, "_mean", reworded)
        ndvi._code.cache_clear()
        assert ndvi.cache_key(area.cfg, processed=area.processed) == key
        assert ndvi.load_cached(area.cfg, processed=area.processed) is not None
        # another statement (the mean rounded down instead of half up): another key, and the cache is not served
        changed = _variant_of(ndvi._mean, tmp_path, "changed", old="(2 * total[r0:r0 + 512] + n) // np.maximum(2 * n, 1)",
                              new="total[r0:r0 + 512] // np.maximum(n, 1)")
        monkeypatch.setattr(ndvi, "_mean", changed)
        ndvi._code.cache_clear()
        other = ndvi.cache_key(area.cfg, processed=area.processed)
        assert other != key and len(other) == 64
        assert ndvi.load_cached(area.cfg, processed=area.processed) is None
        again = area.bands()
        assert (again.red <= first.red).all() and (again.red < first.red).any(), "computed anew, by the changed code"
        # every one of the reading functions counts
        monkeypatch.setattr(ndvi, "_mean", reworded)
        for function, old, new in ((ndvi._read_windows, "max(ra, r0)", "max(ra, r0 + 0)"),
                                   (ndvi.read_bands, "taken += int(idx.size)", "taken += int(idx.size) + 0")):
            other_code = _variant_of(function, tmp_path, f"other_{function.__name__}", old=old, new=new)
            monkeypatch.setattr(ndvi, function.__name__, other_code)
            ndvi._code.cache_clear()
            assert ndvi.cache_key(area.cfg, processed=area.processed) not in (key, other), function.__name__
            monkeypatch.setattr(ndvi, function.__name__, function)
    finally:
        monkeypatch.setattr(ndvi, "_mean", mean)
        ndvi._code.cache_clear()
    assert ndvi.cache_key(area.cfg, processed=area.processed) == key


def test_a_damaged_cache_is_recomputed_and_a_changed_file_is_refused(area):
    first = area.bands()
    path = ndvi.cache_path(area.cfg, area.processed)
    path.write_bytes(path.read_bytes()[:2000])  # cut off while it was written
    assert ndvi.load_cached(area.cfg, processed=area.processed) is None
    assert np.array_equal(area.bands().red, first.red)
    # a file that is not the one the manifest records stops the work
    path.unlink()
    stem, jp2 = area.paths(IDS[0])
    area.manifest[f"imagery_src/PEMA_2021/{stem}.zip"]["extracted"][f"{stem}.jp2"]["sha256"] = "1" * 64
    area.write_manifest()
    with pytest.raises(ValueError, match="manifest"):
        area.bands()
    # ... or of another size than recorded (the hash is not even taken then)
    entry = area.manifest[f"imagery_src/PEMA_2021/{stem}.zip"]["extracted"][f"{stem}.jp2"]
    entry["sha256"] = hashlib.sha256(jp2.read_bytes()).hexdigest()
    entry["bytes"] += 1
    area.write_manifest()
    with pytest.raises(ValueError, match="bytes"):
        area.bands()
    jp2.unlink()
    with pytest.raises(FileNotFoundError):
        area.bands()
    assert not path.exists() and not list(area.processed.glob(".*"))


# ------------------------------------------------------------ Media's real data


def _media():
    cfg = load_config("media_borough")
    if not lidar.grid_cache_path(cfg).exists():
        pytest.skip("Media's LiDAR grid is not on disk")
    bands = ndvi.load_cached(cfg)
    if bands is None:
        pytest.skip("data/processed/media_borough_bands.npz is absent or not current (ndvi.for_area builds it)")
    return cfg, bands


def test_media_bands_are_on_the_lidar_lattice():
    cfg, bands = _media()
    layers = lidar.load_layers(cfg, ("ground",))
    assert bands.red.shape == bands.nir.shape == bands.valid.shape == layers["ground"].shape == (5108, 5063)
    assert bands.origin == layers["origin"] and bands.res == layers["res"]
    assert bands.valid.all()
    assert 8 <= bands.count.min() and bands.count.max() <= 16  # 3 or 4 source pixels a side


def test_media_red_band_registers_with_the_photo():
    """The band's red against the red of the photo as fetched (the tiles the
    scene drapes), on 300 x 300 m of downtown: best at zero shift, and
    clearly worse one cell away in every direction."""
    from pixelmedia.photogrid import MosaicGrid, mosaic_to_lidar

    cfg, bands = _media()
    r0, c0, n = 2300, 2200, 600
    origin = (bands.origin[0] + c0 * bands.res, bands.origin[1] - r0 * bands.res)
    grid = MosaicGrid.for_area(cfg)
    win = grid.window_of_bounds((origin[0] - 2, origin[1] - n * bands.res - 2, origin[0] + n * bands.res + 2,
                                 origin[1] + 2))
    photo = mosaic_to_lidar(win.read()[..., 0].astype(np.float32), win, origin, (n, n), method="bilinear")
    band = bands.red[r0:r0 + n, c0:c0 + n].astype(np.float32)

    def corr(dr, dc):
        a = band[2 + dr:n - 2 + dr, 2 + dc:n - 2 + dc]
        return float(np.corrcoef(a.ravel(), photo[2:n - 2, 2:n - 2].ravel())[0, 1])

    at_zero = corr(0, 0)
    assert at_zero > 0.95
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        assert corr(dr, dc) < at_zero - 0.03, (dr, dc)


def test_media_ndvi_tells_pavement_from_vegetation():
    """The class medians the review measured (RP-05: roads 0.04, low
    vegetation 0.32), on 500 x 500 m around the courthouse."""
    from pixelmedia import landcover

    cfg, bands = _media()
    r0, c0, n = 2100, 2000, 1000
    e0, n1 = bands.origin[0] + c0 * bands.res, bands.origin[1] - r0 * bands.res
    codes = landcover.class_grid_local(cfg, bands.res, (e0, n1 - n * bands.res, e0 + n * bands.res, n1))
    v = bands.ndvi[r0:r0 + n, c0:c0 + n]
    roads, lawns = np.median(v[codes == landcover.ROADS]), np.median(v[codes == landcover.LOW_VEGETATION])
    assert -0.03 < roads < 0.10 and 0.22 < lawns < 0.45, (roads, lawns)
