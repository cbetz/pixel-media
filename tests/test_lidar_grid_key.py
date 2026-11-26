"""The key of the cached LiDAR grid (pixelmedia.lidar.grid_key_parts, grid_key, grid_status).

The grid (data/processed/<area>_lidar_grid.npz) is the root of every cached step of the scene build, and it
carried nothing that said what it was made from: it was used as it was, whatever had changed since. load_grid
now records in the grid's meta the question the grid answers (the config's LiDAR block, the region, the tile
list, the code that turns points into cells) and grid_status compares that with today's. A grid made before
the record existed has none and cannot be judged. The scene build's side (a keyed grid that is no longer
current stops a roofs build) is tested in tests/test_scene_glue.py.
"""

import json
import shutil

import numpy as np
import pytest

from pixelmedia import datum, lidar
from pixelmedia.projection import LocalFrame

BBOX = [-75.3920, 39.9190, -75.3860, 39.9226]
CFG = {"name": "t_gridkey", "bbox_wgs84": BBOX, "lidar": {"collection": "pa17_2024_south"},
       "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024},
       "max_height_m": 60}
TILE = "23002630PAS_SW_SW.las"


def _write_tile(path, seed=5, n=5000):
    """A small uncompressed LAS tile of class 1 and 2 points around the area, in PA State Plane South (ftUS)."""
    import laspy
    from pyproj import CRS

    rng = np.random.default_rng(seed)
    frame = LocalFrame(BBOX)
    lon, lat = frame.to_wgs84(rng.uniform(-200, 200, n), rng.uniform(-200, 200, n))
    x, y = datum.from_lonlat(lon, lat, "EPSG:6565")
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = [float(np.floor(x.min())), float(np.floor(y.min())), 0.0]
    header.add_crs(CRS.from_user_input("EPSG:6565+6360"))
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, rng.uniform(200, 300, n)
    las.classification = rng.choice([1, 2], n).astype(np.uint8)
    las.write(str(path))
    return path


@pytest.fixture
def tree(tmp_path):
    """data/raw with one small tile listed for CFG, and an empty data/processed."""
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    (raw / "lidar").mkdir(parents=True)
    processed.mkdir()
    _write_tile(raw / "lidar" / TILE)
    (raw / "lidar" / "t_gridkey_tiles.txt").write_text(TILE + "\n")
    return raw, processed


def test_a_new_grid_records_the_question_it_answers(tree, capsys):
    raw, processed = tree
    assert lidar.grid_status(CFG, raw=raw, processed=processed) == {"exists": False}
    lidar.load_grid(CFG, raw=raw, processed=processed)
    capsys.readouterr()
    cache = lidar.grid_cache_path(CFG, processed)
    meta = lidar.grid_meta(cache)
    parts = meta["key_parts"]
    assert set(parts) == {"lidar", "frame", "region", "res_m", "members", "keep_classes", "ground_class", "tiles", "code"}
    assert parts["lidar"] == {"collection": "pa17_2024_south"} and parts["tiles"] == [TILE]
    assert parts["res_m"] == 0.5 and parts["members"] == list(lidar.GRID_MEMBERS) and parts["keep_classes"] == [1, 2, 9, 17]
    _, region = lidar.lidar_region_local(CFG)
    assert parts["region"] == pytest.approx(list(region.bounds), abs=1e-3)
    # the code: the functions that turn a tile's points into the grid's cells, here and in datum and projection
    assert {"lidar.grid_las", "lidar._reduce_sorted", "lidar.las_georef", "lidar.open_las", "datum.to_lonlat",
            "projection.LocalFrame"} <= set(parts["code"])
    assert all(len(v) == 64 for v in parts["code"].values())
    assert meta["key"] == lidar.grid_key(parts) == lidar.grid_key(lidar.grid_key_parts(CFG, raw=raw)) and len(meta["key"]) == 64
    assert meta["tile_bytes"] == {TILE: (raw / "lidar" / TILE).stat().st_size}
    assert set(meta["libraries"]) == {"numpy", "laspy", "pyproj"}
    # ... and is the grid of today's question
    status = lidar.grid_status(CFG, raw=raw, processed=processed)
    assert status == {"exists": True, "keyed": True, "key": meta["key"], "current": True, "differs": []}
    assert capsys.readouterr().out == ""  # asking prints nothing


def test_grid_status_names_what_has_changed_since_the_grid_was_made(tree, monkeypatch):
    raw, processed = tree
    lidar.load_grid(CFG, raw=raw, processed=processed)

    def differs(cfg=CFG):
        status = lidar.grid_status(cfg, raw=raw, processed=processed)
        assert status["keyed"] and status["current"] == (not status["differs"])
        return status["differs"]

    assert differs() == []
    # the config: another region, another LiDAR block; a key that has nothing to do with the grid changes nothing
    moved = {**CFG, "bbox_wgs84": [BBOX[0] - 0.002, BBOX[1], BBOX[2] + 0.002, BBOX[3]]}
    assert [d.split(":")[0] for d in differs(moved)] == ["region"]
    assert [d.split(":")[0] for d in differs({**CFG, "lidar": {"collection": "phl_2022"}})] == ["lidar"]
    assert differs({**CFG, "qa": {"needle_min_h_m": 18}, "facades": "attributes", "label": "x"}) == []
    # the tiles: another list; the same name with other bytes
    listing = raw / "lidar" / "t_gridkey_tiles.txt"
    listing.write_text(TILE + "\n23002630PAS_SW_SE.las\n")
    assert [d.split(":")[0] for d in differs()] == ["tiles"]
    listing.write_text(TILE + "\n")
    tile = raw / "lidar" / TILE
    saved = tile.read_bytes()
    _write_tile(tile, seed=6, n=4000)
    assert differs() == [f"tiles: {TILE} is {tile.stat().st_size:,} bytes now, {len(saved):,} when the grid was made"]
    tile.write_bytes(saved)
    assert differs() == []
    # the code that grids: one function reads otherwise
    real = lidar._grid_code
    monkeypatch.setattr(lidar, "_grid_code", lambda: {**real(), "lidar.grid_las": "0" * 64})
    assert differs() == ["code: lidar.grid_las"]
    monkeypatch.undo()
    # the tiles pruned from disk (the list with them): nothing to compare them with, the rest still counts
    shutil.rmtree(raw / "lidar")
    assert differs() == [] and [d.split(":")[0] for d in differs(moved)] == ["region"]


def test_a_grid_made_before_the_record_existed_cannot_be_judged(tree, capsys):
    raw, processed = tree
    _, region = lidar.lidar_region_local(CFG)
    e0, n0, e1, n1 = region.bounds
    shape = (int(np.ceil((n1 - n0) / 0.5)), int(np.ceil((e1 - e0) / 0.5)))
    cache = lidar.grid_cache_path(CFG, processed)
    grids = {m: np.zeros(shape, np.float32) for m in lidar.GRID_MEMBERS}
    # no meta at all (the oldest grids, and what tests write), and a meta without a key (Media's grid of Nov. 24)
    np.savez_compressed(cache, origin=np.array([e0, n1]), **grids)
    assert lidar.grid_status(CFG, raw=raw, processed=processed) == {"exists": True, "keyed": False, "key": None,
                                                                     "current": None, "differs": []}
    np.savez_compressed(cache, origin=np.array([e0, n1]), meta=np.array(json.dumps({"area": "t_gridkey"})), **grids)
    assert lidar.grid_status(CFG, raw=raw, processed=processed)["keyed"] is False
    # it is used as it always was: no word, no error
    assert lidar.load_grid(CFG, raw=raw, processed=processed)[0].shape == shape
    assert lidar.load_layers(CFG, ("low",), raw=raw, processed=processed)["low"].shape == shape
    assert capsys.readouterr().out == ""


def test_a_keyed_grid_is_still_loaded_as_it_is_by_the_readers(tree, capsys):
    # load_grid and load_layers keep their contract (the grid is used as it is; a warning for another region):
    # refusing a grid that is no longer current is the scene build's decision, on grid_status
    raw, processed = tree
    dsm = lidar.load_grid(CFG, raw=raw, processed=processed)[0]
    capsys.readouterr()
    other = {**CFG, "lidar": {"collection": "phl_2022"}}
    assert lidar.grid_status(other, raw=raw, processed=processed)["current"] is False
    assert np.array_equal(lidar.load_grid(other, raw=raw, processed=processed)[0], dsm, equal_nan=True)
    assert np.array_equal(lidar.load_layers(other, ("dsm",), raw=raw, processed=processed)["dsm"], dsm, equal_nan=True)
    assert capsys.readouterr().out == ""


def _as_written():
    def total(a, b):
        """Adds."""
        return a + b  # the sum

    return total


def _with_other_words():
    def total(a, b):
        # another comment, another docstring, another line break
        """Adds two numbers."""
        return (a +
                b)

    return total


def _with_other_code():
    def total(a, b):
        """Adds."""
        return a - b  # the sum

    return total


def test_the_code_hash_reads_code_not_comments():
    assert lidar._code_hash(_as_written()) == lidar._code_hash(_with_other_words())
    assert lidar._code_hash(_as_written()) != lidar._code_hash(_with_other_code())


SAMPLE = (
    "def total(values, start=0, *, scale=1.0):\n"
    '    """Adds."""\n'
    "    out = start  # a comment\n"
    "    for i, value in enumerate(values):\n"
    "        if value is None or not value > -1e9:\n"
    "            continue\n"
    '        out += scale * value ** 2 if i % 2 else abs(value)\n'
    '    return {"sum": out, "n": len(values), "label": f"{out:.2f} of {len(values)!r}"}\n')
# sha256 of SAMPLE's code as lidar._source_hash reads it. The same under Python 3.12.11, 3.13.7 and 3.14.5
# (output/media_borough/audit/phaseB2d/repair-build/scripts/a05_code_hash_versions.py)
SAMPLE_HASH = "47af00285dcfe6a7bc7794f5bdf00d57afbfac7255143efacfb7d279998589ef"


def test_the_code_hash_is_the_same_under_every_python(monkeypatch):
    # R-build-07. The hash was taken of ast.dump's text, which Python 3.13 writes otherwise than 3.12: a grid
    # keyed under one was refused under the other (14 lines of "code: ..."), until it was gridded again. The
    # code is now written out as code (ast.unparse), which reads the same under all three
    import ast
    import inspect
    import shutil
    import subprocess
    import sys

    assert lidar._source_hash(SAMPLE) == SAMPLE_HASH
    # the text of the tree's dump has no part in it
    monkeypatch.setattr(ast, "dump", lambda *args, **more: f"another interpreter's words {sys.version}")
    assert lidar._source_hash(SAMPLE) == SAMPLE_HASH
    assert lidar._code_hash(_as_written()) == lidar._code_hash(_with_other_words()) != lidar._code_hash(_with_other_code())
    monkeypatch.undo()
    # the hashes of the gridding code itself, by every Python of 3.12 to 3.14 on this machine (standard library
    # only: the function's own source runs there)
    from pixelmedia.projection import LocalFrame as frame_class

    objects = {"lidar.grid_las": lidar.grid_las, "lidar._reduce_sorted": lidar._reduce_sorted,
               "datum.to_lonlat": datum.to_lonlat, "projection.LocalFrame": frame_class}
    sources = {name: inspect.getsource(obj) for name, obj in objects.items()}
    mine = {name: lidar._source_hash(source) for name, source in sources.items()}
    assert all(lidar._grid_code()[name] == value for name, value in mine.items())
    program = (inspect.getsource(lidar._source_hash) + "\nimport json, sys\n"
               "print(json.dumps({name: _source_hash(source) for name, source in json.load(sys.stdin).items()}))\n")
    tried = []
    for name in ("python3.12", "python3.13", "python3.14"):
        python = shutil.which(name)
        if python is None:
            continue
        ran = subprocess.run([python, "-I", "-c", program], input=json.dumps({**sources, "sample": SAMPLE}),
                             capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr[-2000:]
        assert json.loads(ran.stdout) == {**mine, "sample": SAMPLE_HASH}, name
        tried.append(name)
    print("code hashes compared under", tried or "this Python alone")


def test_every_function_the_gridding_calls_is_part_of_the_key():
    # _grid_code names its functions by hand: this holds the list to what grid_las and its helpers really call
    import ast
    import inspect
    import textwrap

    listed = set(lidar._grid_code())
    own = {name for name, value in vars(lidar).items() if inspect.isfunction(value) and value.__module__ == lidar.__name__}
    todo, seen = ["grid_las"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(lidar, name))))
        todo += [n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in own]
    assert {f"lidar.{name}" for name in seen} <= listed, sorted({f"lidar.{n}" for n in seen} - listed)
    # the same for what datum.to_lonlat calls in its module
    own = {name for name, value in vars(datum).items() if callable(value) and getattr(value, "__module__", "") == datum.__name__}
    todo, seen = ["to_lonlat"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(datum, name))))
        todo += [n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in own]
    assert {f"datum.{name}" for name in seen} <= listed, sorted({f"datum.{n}" for n in seen} - listed)
