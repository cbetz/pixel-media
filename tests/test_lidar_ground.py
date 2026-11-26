"""lidar.filled_ground (the ground grid with its gaps filled) and
lidar.load_layers (the cached grids by name). Synthetic grids only; one
test reads Media's cache and skips without it."""

import json
import math

import numpy as np
import pytest

from pixelmedia import lidar
from pixelmedia.lidar import filled_ground, load_layers
from pixelmedia.projection import load_config

BBOX = [-75.3920, 39.9170, -75.3880, 39.9200]
PLAIN = {"name": "t_layers", "bbox_wgs84": BBOX}


def _plane(shape, slope_e=0.0, slope_n=0.0, base=60.0, res=0.5):
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    return (base + slope_e * (cols + 0.5) * res - slope_n * (rows + 0.5) * res).astype(np.float32)


def _reference_fill(ground):
    """The same pyramid fill written out cell by cell (slow, for small grids)."""
    levels = [np.asarray(ground, dtype=np.float64)]
    while np.isnan(levels[-1]).any() and max(levels[-1].shape) > 1:
        a = levels[-1]
        out = np.full(((a.shape[0] + 1) // 2, (a.shape[1] + 1) // 2), np.nan)
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                block = a[2 * i:2 * i + 2, 2 * j:2 * j + 2]
                if np.isfinite(block).any():
                    out[i, j] = block[np.isfinite(block)].mean()
        levels.append(out)
    filled = levels[-1]
    for a in levels[-2::-1]:
        hc, wc = filled.shape
        up = np.empty(a.shape)
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                y, x = (i + 0.5) / 2 - 0.5, (j + 0.5) / 2 - 0.5
                y0, x0 = min(max(math.floor(y), 0), hc - 1), min(max(math.floor(x), 0), wc - 1)
                y1, x1 = min(y0 + 1, hc - 1), min(x0 + 1, wc - 1)
                fy, fx = min(max(y - y0, 0.0), 1.0), min(max(x - x0, 0.0), 1.0)
                up[i, j] = ((1 - fy) * (1 - fx) * filled[y0, x0] + (1 - fy) * fx * filled[y0, x1]
                            + fy * (1 - fx) * filled[y1, x0] + fy * fx * filled[y1, x1])
        filled = np.where(np.isnan(a), up, a)
    return filled


# ------------------------------------------------------------------ filled_ground


def test_cells_with_a_ground_return_keep_it_and_no_gap_is_left():
    rng = np.random.default_rng(1)
    ground = rng.uniform(40, 100, (61, 87)).astype(np.float32)
    ground[rng.random(ground.shape) < 0.35] = np.nan
    ground[10:30, 20:50] = np.nan  # a roof
    before = ground.copy()
    filled = filled_ground(ground, 0.5)
    assert filled.dtype == np.float32 and filled.shape == ground.shape and not np.isnan(filled).any()
    kept = np.isfinite(ground)
    assert np.array_equal(filled[kept], ground[kept]), "bit for bit"
    assert np.array_equal(ground, before, equal_nan=True), "the input is not touched"
    # deterministic
    assert np.array_equal(filled_ground(ground, 0.5), filled)
    # means of means of ground returns: never outside their range
    assert filled.min() >= np.nanmin(ground) and filled.max() <= np.nanmax(ground)


def test_matches_the_fill_written_out_cell_by_cell():
    rng = np.random.default_rng(2)
    for shape, share in (((23, 31), 0.6), ((16, 16), 0.9), ((7, 40), 0.5), ((33, 5), 0.8)):
        ground = rng.uniform(50, 60, shape).astype(np.float32)
        ground[rng.random(shape) < share] = np.nan
        ground[0, 0] = 55.0  # at least one return
        assert np.allclose(filled_ground(ground, 0.5), _reference_fill(ground), atol=1e-4), shape


def test_flat_ground_stays_flat_under_any_gap():
    ground = np.full((90, 70), 61.5, np.float32)
    ground[20:60, 10:50] = np.nan
    ground[::3, ::4] = np.nan
    assert np.all(filled_ground(ground, 0.5) == np.float32(61.5))


def test_under_a_house_on_a_slope_the_fill_follows_the_slope():
    # a 10 x 8 m roof on ground falling 10 % to the east, on the 0.5 m lattice
    truth = _plane((120, 140), slope_e=-0.10)
    ground = truth.copy()
    ground[50:66, 60:80] = np.nan
    err = np.abs(filled_ground(ground, 0.5) - truth)[50:66, 60:80]
    assert err.max() < 0.35 and np.median(err) < 0.12
    # the fill runs downhill across the roof like the ground around it
    filled = filled_ground(ground, 0.5)
    assert filled[58, 61] - filled[58, 78] > 0.6  # truth: 0.85 m over 8.5 m


def test_under_a_large_building_the_fill_is_a_blend_of_the_surroundings():
    # 60 x 60 m of roof on a 10 % slope: the truth spans 6 m; the fill stays inside the range of the
    # ground around the building and is right on average, but not cell by cell
    truth = _plane((300, 300), slope_n=0.10)
    ground = truth.copy()
    ground[90:210, 90:210] = np.nan
    filled = filled_ground(ground, 0.5)
    hole = filled[90:210, 90:210]
    ring = truth[80:220, 80:220]
    assert ring.min() <= hole.min() and hole.max() <= ring.max()
    err = hole - truth[90:210, 90:210]
    assert abs(float(err.mean())) < 0.5 and np.abs(err).max() < 3.0
    assert filled[100, 150] > filled[200, 150] + 2.0, "higher under the uphill side than under the downhill side"


def test_one_ground_return_fills_everything_and_none_is_refused():
    ground = np.full((9, 13), np.nan, np.float32)
    ground[4, 7] = 71.25
    assert np.all(filled_ground(ground, 0.5) == np.float32(71.25))
    full = _plane((5, 5))
    assert np.array_equal(filled_ground(full, 1.0), full), "nothing to fill"
    with pytest.raises(ValueError, match="no ground return"):
        filled_ground(np.full((4, 4), np.nan, np.float32), 0.5)
    with pytest.raises(ValueError, match="2-D"):
        filled_ground(np.zeros((2, 2, 2), np.float32), 0.5)
    with pytest.raises(ValueError, match="positive"):
        filled_ground(full, 0.0)


def test_resolution_does_not_change_the_fill():
    rng = np.random.default_rng(4)
    ground = rng.uniform(50, 60, (40, 44)).astype(np.float32)
    ground[rng.random(ground.shape) < 0.5] = np.nan
    assert np.array_equal(filled_ground(ground, 0.5), filled_ground(ground, 2.0))
    assert np.array_equal(filled_ground(ground), filled_ground(ground, 0.5))


# ------------------------------------------------------------------ load_layers


def _write_cache(processed, cfg, members=lidar.GRID_MEMBERS, shape=(12, 9)):
    """A cache as load_grid writes it, on the region the config asks for unless a shape is forced."""
    _, region = lidar.lidar_region_local(cfg)
    e0, n0, e1, n1 = region.bounds
    if shape is None:
        shape = (int(np.ceil((n1 - n0) / lidar.RES_M)), int(np.ceil((e1 - e0) / lidar.RES_M)))
    rng = np.random.default_rng(9)
    grids = {m: rng.uniform(60, 90, shape).astype(np.float32) for m in members}
    path = lidar.grid_cache_path(cfg, processed)
    np.savez_compressed(path, origin=np.array((e0, n1)), meta=np.array(json.dumps({"area": cfg["name"]})), **grids)
    return grids, (e0, n1)


def test_load_layers_returns_the_cached_grids_by_name(tmp_path, capsys):
    grids, origin = _write_cache(tmp_path, PLAIN, shape=None)
    layers = load_layers(PLAIN, processed=tmp_path)
    assert set(layers) == {"dsm", "ground", "struct", "low", "origin", "res"}
    for name in lidar.GRID_MEMBERS:
        assert layers[name].dtype == np.float32 and np.array_equal(layers[name], grids[name])
    assert layers["origin"] == origin and all(type(v) is float for v in layers["origin"])
    assert layers["res"] == lidar.RES_M == 0.5
    assert capsys.readouterr().out == "", "the cache fits the config: nothing to say"
    # the same grids load_grid hands out
    dsm, ground, grid_origin, struct = lidar.load_grid(PLAIN, processed=tmp_path)
    assert np.array_equal(dsm, layers["dsm"]) and np.array_equal(ground, layers["ground"])
    assert np.array_equal(struct, layers["struct"]) and tuple(grid_origin) == layers["origin"]
    # only what is asked for
    some = load_layers(PLAIN, ("low", "ground"), processed=tmp_path)
    assert set(some) == {"low", "ground", "origin", "res"} and np.array_equal(some["low"], grids["low"])
    with pytest.raises(ValueError, match="unknown grid member"):
        load_layers(PLAIN, ("dsm", "roof"), processed=tmp_path)


def test_load_layers_warns_like_load_grid_when_the_cache_is_for_another_region(tmp_path, capsys):
    _write_cache(tmp_path, PLAIN, shape=(12, 9))  # far smaller than the config's region
    layers = load_layers(PLAIN, ("low",), processed=tmp_path)
    assert layers["low"].shape == (12, 9)
    assert "was gridded for another region" in capsys.readouterr().out


def test_a_cache_from_before_low_was_stored_is_refused_only_when_low_is_asked_for(tmp_path):
    _write_cache(tmp_path, PLAIN, members=("dsm", "ground", "struct"), shape=None)
    assert set(load_layers(PLAIN, ("dsm", "ground"), processed=tmp_path)) == {"dsm", "ground", "origin", "res"}
    with pytest.raises(ValueError, match="no low grid.*delete the file"):
        load_layers(PLAIN, processed=tmp_path)


def test_load_layers_builds_a_missing_cache_through_load_grid(tmp_path, monkeypatch, capsys):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    (raw / "lidar").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="04c_fetch_lidar"):
        load_layers(PLAIN, raw=raw, processed=processed)
    (raw / "lidar" / "t_layers_tiles.txt").write_text("tile_a.laz\n")
    (raw / "lidar" / "tile_a.laz").write_bytes(b"")
    calls = []

    def fake_grid_las(paths, frame, bounds, res, members, log=print):
        calls.append([p.name for p in paths])
        e0, n0, e1, n1 = bounds
        shape = (int(np.ceil((n1 - n0) / res)), int(np.ceil((e1 - e0) / res)))
        grids = {m: np.full(shape, 60.0 + i, np.float32) for i, m in enumerate(members)}
        return grids, (e0, n1), {"tiles": [], "points_read": 0}

    monkeypatch.setattr(lidar, "grid_las", fake_grid_las)
    layers = load_layers(PLAIN, raw=raw, processed=processed)
    assert calls == [["tile_a.laz"]] and lidar.grid_cache_path(PLAIN, processed).exists()
    assert [float(layers[m][0, 0]) for m in lidar.GRID_MEMBERS] == [60.0, 61.0, 62.0, 63.0]
    # the second call reads the cache
    again = load_layers(PLAIN, ("low",), raw=raw, processed=processed)
    assert calls == [["tile_a.laz"]] and float(again["low"][0, 0]) == 63.0


def test_media_cache_has_all_four_layers():
    cfg = load_config("media_borough")
    if not lidar.grid_cache_path(cfg).exists():
        pytest.skip("Media's LiDAR grid cache is not on this machine")
    layers = load_layers(cfg, ("low", "ground"))
    assert layers["low"].shape == layers["ground"].shape == (5108, 5063)
    assert layers["origin"] == pytest.approx((-1256.136, 1276.960), abs=0.01) and layers["res"] == 0.5
    assert 0.6 < np.isfinite(layers["low"]).mean() < 1.0
