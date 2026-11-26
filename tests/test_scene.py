"""05_build_scene.py must refuse a ground texture larger than the GPU limit
rather than silently downsampling it (bug found Oct. 20 during the city-scale
review: the README promised a refusal, the code quietly resized)."""

import importlib.util

import pytest
from PIL import Image

from pixelmedia.projection import REPO_ROOT

spec = importlib.util.spec_from_file_location("build_scene", REPO_ROOT / "scripts" / "05_build_scene.py")
build_scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_scene)


@pytest.fixture(scope="module", autouse=True)
def _the_package_as_it_is_now(tmp_path_factory):
    """The cache keys hold the source of the package's modules (build_scene.SRC). For the tests of this file
    the script reads a copy made once, so that a key cannot change between two builds of one test because
    someone saved a module meanwhile."""
    import shutil

    real = build_scene.SRC
    copy = tmp_path_factory.mktemp("package") / "pixelmedia"
    shutil.copytree(real, copy, ignore=shutil.ignore_patterns("__pycache__"))
    build_scene.SRC = copy
    yield
    build_scene.SRC = real


def test_oversize_ground_texture_is_refused():
    limit = build_scene.MAX_TEXTURE_PX
    with pytest.raises(ValueError):
        build_scene.ground_texture(Image.new("RGB", (limit + 1, 16)))


def test_texture_within_limit_is_kept_unchanged():
    img = Image.new("RGB", (64, 32), (10, 20, 30))
    assert build_scene.ground_texture(img) is img


def test_downtown_tiles_fit_gpu_and_cover_each_frame_once():
    import json

    from pixelmedia.projection import area_setup, load_config

    index_path = REPO_ROOT / "data" / "processed" / "downtown_tiles.json"
    if not index_path.exists():
        return  # scenes not built on this machine
    index = json.loads(index_path.read_text())
    assert all(max(t["texture_px"]) <= build_scene.MAX_TEXTURE_PX for t in index)
    names = [n for t in index for n in t["frames"]]
    assert len(names) == len(set(names)), "a frame appears in two tiles"
    _, _, frames = area_setup(load_config("downtown"))
    assert set(names) == {f.name for f in frames}


def test_terrace_parts_skip_the_brick_wall_tint():
    # Seat risers take the seats' own aerial color, so stands don't draw as
    # brick façades; ordinary low walls still get the tint
    tint = {"max_height_m": 20, "color": [150, 82, 62], "mix": 0.55}
    assert build_scene.wall_color([120, 130, 140], 16.0, tint) != [120, 130, 140]
    assert build_scene.wall_color([120, 130, 140], 16.0, tint, terrace=True) == [120, 130, 140]


def test_structures_skip_the_brick_tint_and_are_shaded():
    # Ships, cranes and containers aren't brick buildings; their walls take
    # their own aerial color, darkened for shading
    tint = {"max_height_m": 20, "color": [150, 82, 62], "mix": 0.55}
    assert build_scene.wall_color([200, 200, 200], 4.0, tint, structure=True) == [170, 170, 170]


def test_rail_mask_buffers_the_el_and_surface_track(tmp_path, monkeypatch):
    # The Market-Frankford El (SEPTA route L) and the City's surface track
    # (fcode 1700) are masked out of LiDAR structures like expressways: the
    # El's deck over Front St and Kensington Ave would otherwise come through
    # as a long "structure"
    import json

    from shapely.geometry import Point

    from pixelmedia.projection import LocalFrame

    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    line = {"type": "LineString", "coordinates": [[-75.1342, 39.9753], [-75.1330, 39.9800]]}
    for suffix, props in (("rail_el", {"Route": "L"}), ("rail", {"fcode": 1700})):
        (tmp_path / f"t_{suffix}.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": line, "properties": props}]}))
    frame = LocalFrame([-75.14, 39.97, -75.13, 39.98])
    mask = build_scene.rail_mask({"name": "t"}, frame)
    assert len(mask) == 2
    e, n = frame.to_local([-75.1336], [39.97765])  # on the line
    assert all(m.contains(Point(e[0], n[0])) for m in mask)
    assert build_scene.rail_mask({"name": "none"}, frame) is None


def test_vectorized_mosaic_px_equals_the_scalar_mapping():
    # The lawn mask projects whole rings at once (South Philly: ~116k
    # footprints per tile, point by point, took hours); results must match
    import numpy as np

    from pixelmedia.projection import LocalFrame

    frame = LocalFrame([-75.20, 39.88, -75.12, 39.98])
    scalar, vector = build_scene.mosaic_px_funcs(frame, (37_000_000.0, 50_000_000.0), 19)
    rng = np.random.default_rng(0)
    e, n = rng.uniform(-3000, 3000, 200), rng.uniform(-3000, 3000, 200)
    vx, vy = vector(e, n)
    for i in range(200):
        assert (vx[i], vy[i]) == scalar(e[i], n[i])


# ---------------------------------------------------------------- Media: roofs, facades from attributes, LiDAR
# trees and the photo steps (Nov. 24). Synthetic buildings, photos and files only, except the last test, which
# reads the scene the build left on this machine and skips when there is none.

Z = 19
GRID_CFG = {"name": "t_scene", "bbox_wgs84": [-75.399685, 39.911963, -75.378087, 39.929568],
            "projection_origin": [-75.3889, 39.9208], "imagery_zoom": Z, "clip_frames_to_area": True}


def _grid(width=600, height=400):
    """A piece of Media's z19 lattice, geometry only (no tiles)."""
    from pixelmedia.photogrid import MosaicGrid
    from pixelmedia.projection import local_frame

    return MosaicGrid(Z, 152370 * 256, 198614 * 256, width, height, local_frame(GRID_CFG), tiles_dir=None)


def _rect(grid, c0, r0, c1, r1):
    """An unclosed [east, north] ring around the pixels [c0, c1) x [r0, r1) of a grid."""
    e, n = grid.px_to_local([c0, c1, c1, c0], [r0, r0, r1, r1])
    return [[float(a), float(b)] for a, b in zip(e, n)]


def _photo(grid):
    """Grey ground with a red block, a blue patch inside it and a green block."""
    import numpy as np

    rgb = np.full((grid.height, grid.width, 3), 100, np.uint8)
    rgb[100:200, 100:300] = (200, 40, 40)
    rgb[130:170, 150:250] = (40, 40, 220)
    rgb[250:350, 400:500] = (30, 180, 60)
    return rgb


def test_step_key_follows_settings_files_code_and_upstream(tmp_path):
    f = tmp_path / "input.bin"
    f.write_bytes(b"one")
    key = build_scene.step_key("roofs", {"tier_m": 0.5}, [f], ["up"])
    assert key == build_scene.step_key("roofs", {"tier_m": 0.5}, [f], ["up"])  # the same question, the same key
    assert key != build_scene.step_key("roofs", {"tier_m": 1.0}, [f], ["up"])  # another setting
    assert key != build_scene.step_key("roofs", {"tier_m": 0.5}, [f], ["other"])  # another result before it
    assert key != build_scene.step_key("trees", {"tier_m": 0.5}, [f], ["up"])  # another step (and other modules)
    assert key != build_scene.step_key("roofs", {"tier_m": 0.5}, [tmp_path / "absent.bin"], ["up"])
    f.write_bytes(b"three")  # the file changed (its size here; its modification time otherwise)
    assert key != build_scene.step_key("roofs", {"tier_m": 0.5}, [f], ["up"])


def test_step_key_follows_a_files_content_not_its_time(tmp_path):
    import os

    f = tmp_path / "input.bin"
    f.write_bytes(b"one two")
    first = f.stat()
    key = build_scene.step_key("roofs", {}, [f])
    # the same bytes written again later (scripts/01b_merge_footprints.py rewrites the footprint file on every
    # run, and an edit of the area config makes it run): the same question, the same key
    f.write_bytes(b"one two")
    os.utime(f, ns=(first.st_atime_ns, first.st_mtime_ns + 3_000_000_000))
    assert build_scene.step_key("roofs", {}, [f]) == key
    # other bytes of the same size with the same time: another key
    f.write_bytes(b"one TWO")
    os.utime(f, ns=(first.st_atime_ns, first.st_mtime_ns))
    assert f.stat().st_size == first.st_size and f.stat().st_mtime_ns == first.st_mtime_ns
    assert build_scene.step_key("roofs", {}, [f]) != key
    # the file's folder is not part of the question
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "input.bin").write_bytes(b"one two")
    assert build_scene.step_key("roofs", {}, [other / "input.bin"]) == key


def test_step_key_holds_the_versions_of_the_libraries(monkeypatch):
    import numpy as np

    versions = build_scene.library_versions()
    assert set(versions) == {"numpy", "scipy", "shapely", "rasterio", "Pillow"} and versions["numpy"] == np.__version__
    assert all(v is None or isinstance(v, str) for v in versions.values())  # None: not installed
    before = build_scene.step_key("lawns", {})
    monkeypatch.setattr(build_scene, "library_versions", lambda: {**versions, "shapely": "0.0.1"})
    assert build_scene.step_key("lawns", {}) != before


def _package_copy(tmp_path):
    """The package's source copied to tmp_path: the files a key test reads stay as they are for the length of
    the test, whoever edits the checkout meanwhile."""
    import shutil

    src = tmp_path / "pixelmedia"
    if not src.exists():
        shutil.copytree(build_scene.SRC, src, ignore=shutil.ignore_patterns("__pycache__"))
    return src


def _script_copy(tmp_path, name, more=""):
    """scripts/05_build_scene.py copied to tmp_path with `more` code appended, loaded as a module that reads
    the package from _package_copy. Nothing of the script's text is searched for: a function or constant
    defined once more at the end is, for the keys, that function or constant with other code."""
    text_path = tmp_path / "05_build_scene.as_read.py"
    if not text_path.exists():  # one reading of the script for all copies of a test
        text_path.write_text((REPO_ROOT / "scripts" / "05_build_scene.py").read_text())
    path = tmp_path / f"{name}.py"
    path.write_text(text_path.read_text() + "\n\n" + more)
    copy_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(copy_spec)
    copy_spec.loader.exec_module(module)
    module.SRC = _package_copy(tmp_path)
    return module


def _again(name):
    """Code that defines the script's function `name` once more (as a wrapper of itself)."""
    return f"_before_{name} = {name}\n\n\ndef {name}(*args, **kwargs):\n    return _before_{name}(*args, **kwargs)\n"


def test_step_key_follows_the_scripts_own_step_code(tmp_path):
    steps = sorted(build_scene.STEP_FUNCTIONS)
    assert {"roofs", "buildings", "trees", "photo", "true_ortho", "shadows", "tone", "lawns", "landcover_px",
            "ground"} <= set(steps)

    read = {}

    def keys(module):
        module._CODE["modules"] = read  # every copy of the script reads the same copy of the package: once
        return {s: module.step_key(s, {}) for s in steps}

    base = keys(_script_copy(tmp_path, "as_it_is"))
    # the same code in another file: the same keys (where the script lies is not part of the question)
    assert keys(_script_copy(tmp_path, "same")) == base
    # a comment more changes none
    assert keys(_script_copy(tmp_path, "comment", "# a remark at the end\n")) == base

    def changed(name, more):
        after = keys(_script_copy(tmp_path, name, more))
        return sorted(s for s in steps if after[s] != base[s])

    # every step's key follows the functions STEP_FUNCTIONS names for it: a function of one step alone changes
    # that step's key and no other's; one that several steps share (area_photo runs every photo step) changes theirs
    users = {}
    for step, names in build_scene.STEP_FUNCTIONS.items():
        for function in names:
            users.setdefault(function, []).append(step)
    for k, (function, of_steps) in enumerate(sorted(users.items())):
        assert changed(f"function_{k}", _again(function)) == sorted(of_steps), function
    assert sorted(users["area_photo"]) == ["ground_fills", "lawns", "photo", "rail_paint", "shadows", "strip_balance",
                                           "tone", "true_ortho", "water_paint"]
    # ... and everything those functions use in the script, through one another: a constant read by a helper the
    # shadow step calls is part of the shadow step's key
    helper = ("_NEW_CONSTANT = {value}\n\n\ndef _new_helper():\n    return _NEW_CONSTANT\n\n\n"
              "_before_shadows = _shadows_step\n\n\ndef _shadows_step(*args, **kwargs):\n    _new_helper()\n"
              "    return _before_shadows(*args, **kwargs)\n")
    one, two = _script_copy(tmp_path, "helper_1", helper.format(value=1)), _script_copy(tmp_path, "helper_2",
                                                                                        helper.format(value=2))
    assert [s for s in steps if keys(one)[s] != keys(two)[s]] == ["shadows"]
    assert {"_new_helper", "_NEW_CONSTANT", "_shadows_step"} <= set(one.step_code("shadows")["script"])
    assert "_new_helper" not in one.step_code("lawns")["script"]
    # R-build-03: the code is hashed as the interpreter reads it. The same statements with other comments,
    # docstrings, blank lines and line breaks are the same code (a comment cost a rebuild of minutes)
    written_otherwise = ("_NEW_CONSTANT = 1  # a remark\n\n\ndef _new_helper():\n    \"\"\"What it is for.\n\n"
                         "    At some length.\"\"\"\n    # and how\n\n    return (\n        _NEW_CONSTANT\n    )\n\n\n"
                         "_before_shadows = _shadows_step\n\n\ndef _shadows_step(*args, **kwargs):\n"
                         "    \"\"\"Another docstring.\"\"\"\n    _new_helper()  # called first\n"
                         "    return _before_shadows(*args, **kwargs)\n")
    assert keys(_script_copy(tmp_path, "helper_1_written_otherwise", written_otherwise)) == keys(one)
    # ... and another statement is other code
    assert keys(_script_copy(tmp_path, "helper_1_other", helper.format(value=1).replace("return _NEW_CONSTANT",
                                                                                      "return -_NEW_CONSTANT"))) != keys(one)
    # the texture's key holds every function that touches the texture before it is saved (R-build-02): the
    # step that makes it, the mosaic, the median filter and the paints that follow them
    for k, function in enumerate(("scene_ground", "prepare_ground", "photo_mosaic", "ground_texture",
                                  "lawn_correct_ground", "bridge_shadow_ground", "bridge_deck_ground",
                                  "paint_deck_ground", "save_ground_texture")):
        assert changed(f"texture_{k}", _again(function)) == ["ground"], function
    # code no cached step runs (the camera) changes none
    assert changed("camera", _again("camera_params")) == []
    # R-build-03: a key does not change when no result can. What only stores, sweeps, logs or checks is in no
    # key (a changed log text in cache_read used to recompute the whole build: 23 minutes) ...
    for k, function in enumerate(("cache_file", "cache_has", "cache_read", "cache_write", "written_beside",
                                  "written_together", "sweep_temporaries", "_process_runs", "peak_memory_mb")):
        assert changed(f"stores_{k}", _again(function)) == [], function
    assert changed("pattern", _again("_temporary")) == []
    for k, constant in enumerate(("PROCESSED", "JOB_NAMES")):
        assert changed(f"constant_{k}", f"{constant} = {constant}\n") == [], constant
    # ... and so is what makes the keys: what it does shows in the key it returns. Raising one step's number
    # changes that step's key alone
    for k, function in enumerate(("step_key", "step_code", "digest", "_area_settings", "_area_files", "_file_key",
                                  "photo_manifest", "photo_tiles", "library_versions")):
        assert changed(f"keys_{k}", _again(function)) == [], function
    assert changed("area_keys", "AREA_KEYS = AREA_KEYS\n") == []
    # what shapes a stored result stays in: the packing of the roofs, the numbers as JSON writes them
    assert "roofs" in changed("packing", _again("pack_geometries")) and "roofs" in changed("json", _again("_jsonable"))
    numbered = _script_copy(tmp_path, "number")
    numbered.STEP_VERSIONS["lawns"] += 1
    assert [s for s in steps if keys(numbered)[s] != base[s]] == ["lawns"]
    # what a key holds can be asked for, and no step's key holds another step's own function
    script = _script_copy(tmp_path, "asked")
    for step in steps:
        code = script.step_code(step)
        assert set(script.STEP_FUNCTIONS[step]) <= set(code["script"]) and "step_key" not in code["script"]
        assert not {f for f, of_steps in users.items() if step not in of_steps} & set(code["script"])
        assert set(script.STEP_MODULES[step]) == set(code["modules"]) and "__init__" in code["modules"]
    assert "main_single" not in {name for step in steps for name in script.step_code(step)["script"]}


def test_a_key_holds_the_script_as_it_was_loaded_not_as_it_lies_on_disk(tmp_path):
    # R-build-01. The code that runs is the script as the interpreter loaded it. Saved again while a build runs
    # (the photo steps' keys are made minutes into a build, the texture's at its end), the file on disk is other
    # code: a result of the loaded code stored under the saved code's key is taken for the saved code's result by
    # the next build
    steps = sorted(build_scene.STEP_FUNCTIONS)
    script = _script_copy(tmp_path, "running")
    before = {s: script.step_key(s, {}) for s in steps}
    path = tmp_path / "running.py"
    path.write_text(path.read_text() + "\n\nLIDAR_WATER_RIM_CELLS = 5\n")  # how far the shadow step keeps off water
    assert script.LIDAR_WATER_RIM_CELLS == 2  # what runs
    assert {s: script.step_key(s, {}) for s in steps} == before  # ... and what the keys hold
    # the build says at its end which files are no longer the code it ran
    assert script.code_changes() == ["running.py"]
    # the next build is another process: it loads the saved file, and the steps that run that line have other keys
    spec_again = importlib.util.spec_from_file_location("running_again", path)
    again = importlib.util.module_from_spec(spec_again)
    spec_again.loader.exec_module(again)
    again.SRC = script.SRC
    assert again.LIDAR_WATER_RIM_CELLS == 5 and again.code_changes() == []
    assert sorted(s for s in steps if again.step_key(s, {}) != before[s]) == ["shadows"]
    # ... also when the first key is made only after the file was saved (the text is kept from the loading on)
    late = _script_copy(tmp_path, "late")
    (tmp_path / "late.py").write_text((tmp_path / "late.py").read_text() + "\n\nLIDAR_WATER_RIM_CELLS = 5\n")
    assert {s: late.step_key(s, {}) for s in steps} == before and late.code_changes() == ["late.py"]


def test_the_snapshot_loads_the_modules_it_reads():
    # R-build-01: a module is read after it has been imported, so that what is read is what runs: a module
    # imported only later (inside a step, minutes on) could have been saved in between. In a process of its
    # own, with the package as it is installed: none of the photo modules is loaded when the script is, all
    # are after the snapshot, and the keys are those of the files as they lie
    import json
    import subprocess
    import sys

    program = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('bs', {str(REPO_ROOT / 'scripts' / '05_build_scene.py')!r})\n"
        "bs = importlib.util.module_from_spec(spec); spec.loader.exec_module(bs)\n"
        "late = ['pixelmedia.' + m for m in ('trueortho', 'shadows', 'phototone', 'lawns', 'roofs', 'trees')]\n"
        "before = [m for m in late if m in sys.modules]\n"
        "code = bs.code_snapshot()\n"
        "print(json.dumps({'before': before, 'after': [m for m in late if m in sys.modules],\n"
        "                  'modules': sorted({m for c in code.values() for m in c['modules']}),\n"
        "                  'files': len(bs._CODE['files']), 'changes': bs.code_changes()}))\n")
    for attempt in range(3):  # a module saved by someone in these moments stops the snapshot, rightly: once more
        ran = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
        if ran.returncode == 0 or "was saved after this build started" not in ran.stderr:
            break
    assert ran.returncode == 0, ran.stderr[-2000:]
    said = json.loads(ran.stdout.strip().splitlines()[-1])
    assert said["before"] == [] and len(said["after"]) == 6
    assert {"trueortho", "shadows", "phototone", "lawns", "roofs", "trees", "__init__"} <= set(said["modules"])
    assert said["files"] == len(said["modules"]) + 1  # every module's file and the script


def test_a_key_holds_the_modules_as_they_were_when_the_build_started(tmp_path):
    # R-build-01 for the package: photogrid.py is loaded by the tree step and is not in the roofs' key; saved
    # while the roofs are shaped, it used to be read anew when the photo steps' keys were made
    script = _script_copy(tmp_path, "started")
    steps = sorted(script.STEP_FUNCTIONS)
    holding = sorted(s for s in steps if "photogrid" in script.step_code(s)["modules"])
    assert {"trees", "photo", "shadows", "lawns"} <= set(holding) and "roofs" not in holding
    taken = script.code_snapshot()  # the start of a build: every step's code, read once
    assert sorted(taken) == steps and taken["shadows"] == script.step_code("shadows")
    before = {s: script.step_key(s, {}) for s in steps}
    module = script.SRC / "photogrid.py"
    text = module.read_text()
    module.write_text(text + "\n\nFILL_SAVED_MEANWHILE = (60, 60, 60)\n")
    try:
        assert {s: script.step_key(s, {}) for s in steps} == before
        assert script.step_code("shadows") == taken["shadows"]
        assert script.code_changes() == ["pixelmedia/photogrid.py"]
        # read again (another process): the steps that run the module, and no other, have other keys
        script.forget_code()
        assert sorted(s for s in steps if script.step_key(s, {}) != before[s]) == holding
        assert script.code_changes() == []
    finally:
        module.write_text(text)
    # a file that is gone when the build ends is named too
    script.forget_code()
    script.code_snapshot()
    (script.SRC / "photogrid.py").rename(script.SRC / "photogrid.aside")
    try:
        assert script.code_changes() == ["pixelmedia/photogrid.py"]
    finally:
        (script.SRC / "photogrid.aside").rename(script.SRC / "photogrid.py")


def test_a_loaded_module_saved_before_its_code_was_read_stops_the_key(tmp_path, monkeypatch):
    # R-build-01, what is left of the window: a module that is already loaded and whose own file was saved
    # after this script was loaded. Which of the two runs cannot be told from the file: no key is made from it
    import os
    import sys
    import time
    import types

    src = _package_copy(tmp_path)
    live = src / "ri01_live.py"
    live.write_text("VALUE = 1\n")
    loaded = types.ModuleType("pixelmedia.ri01_live")
    loaded.__file__ = str(live)
    monkeypatch.setitem(sys.modules, "pixelmedia.ri01_live", loaded)
    script = _script_copy(tmp_path, "with_a_loaded_module",
                          "_before_lawns = _lawns_step\n\n\ndef _lawns_step(*args, **kwargs):\n"
                          "    from pixelmedia import ri01_live\n\n    return _before_lawns(*args, **kwargs)\n")
    past = time.time_ns() - 60_000_000_000
    os.utime(live, ns=(past, past))
    script._CODE["since"] = time.time_ns()  # the file was last saved before the script was loaded: its code runs
    assert "ri01_live" in script.step_code("lawns")["modules"]
    # saved after that, and read only now (a key made without the build's snapshot at its start)
    script.forget_code()
    script._CODE["since"] = time.time_ns() - 1_000_000_000
    live.write_text("VALUE = 2\n")
    with pytest.raises(RuntimeError, match="ri01_live.py was saved after this build started"):
        script.step_key("lawns", {})
    assert script.step_key("shadows", {})  # a step that does not run the module is not held up
    # a copy of the package that no loaded module comes from (as in these tests) is read as it lies
    monkeypatch.delitem(sys.modules, "pixelmedia.ri01_live")
    script.forget_code()
    script._CODE["since"] = time.time_ns() - 1_000_000_000
    live.write_text("VALUE = 3\n")
    assert script.step_key("lawns", {})


def test_a_key_without_the_packages_code_is_refused(tmp_path):
    # R-build-09. The keys read the package's code from SRC as files. Where that folder does not hold the
    # modules (the package installed as a copy, not as a link to the checkout), every key was made without any
    # module code and nothing said so
    src = _package_copy(tmp_path)
    script = _script_copy(tmp_path, "elsewhere")
    assert len(script.step_code("roofs")["modules"]) > 5
    script.SRC = tmp_path / "site-packages" / "src" / "pixelmedia"  # where the folder lands for a copied install
    for ask in (lambda: script.step_code("roofs"), lambda: script.step_key("lawns", {}), script.code_snapshot):
        with pytest.raises(FileNotFoundError, match="__init__.py.*no module code"):
            ask()
    # a folder that holds the package but not a module a step imports by name
    script.SRC = src
    (src / "roofs.py").rename(src / "roofs.aside")
    script.forget_code()
    try:
        with pytest.raises(FileNotFoundError, match="roofs.py"):
            script.step_code("roofs")
        assert "roofs" not in script.step_code("landcover_px")["modules"]  # a step that does not run it is not held up
    finally:
        (src / "roofs.aside").rename(src / "roofs.py")
    # ... nor one that a module of the closure imports
    lidar = (src / "lidar.py").read_text()
    (src / "lidar.py").write_text(lidar + "\n\ndef _r09():\n    from . import r09_not_there\n")
    script.forget_code()
    try:
        with pytest.raises(FileNotFoundError, match="r09_not_there"):
            script.step_code("roofs")
    finally:
        (src / "lidar.py").write_text(lidar)
    # what the package itself defines (in its __init__.py) is no module, and no error
    init = (src / "__init__.py").read_text()
    (src / "__init__.py").write_text(init + "\nR09_VERSION = '1'\n\n\ndef r09_helper():\n    return 1\n")
    (src / "lidar.py").write_text(lidar + "\n\ndef _r09():\n    from . import R09_VERSION, r09_helper\n")
    script.forget_code()
    try:
        assert "lidar" in script.step_code("roofs")["modules"]
    finally:
        (src / "lidar.py").write_text(lidar)
        (src / "__init__.py").write_text(init)


def test_step_key_changes_when_the_wiring_version_is_raised(monkeypatch):
    before = build_scene.step_key("tone", {})
    monkeypatch.setitem(build_scene.STEP_VERSIONS, "tone", build_scene.STEP_VERSIONS["tone"] + 1)
    assert build_scene.step_key("tone", {}) != before


def test_cache_returns_a_result_only_for_its_own_key(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    cfg = {"name": "t"}
    assert not build_scene.cache_has(cfg, "trees", "k1") and build_scene.cache_read(cfg, "trees", "k1") is None
    build_scene.cache_write(cfg, "trees", "k1", trees=np.arange(6.0).reshape(2, 3), meta=np.array('{"n": 2}'))
    assert [p.name for p in tmp_path.iterdir()] == ["t_cache_trees.npz"]  # no half-written file left beside it
    assert build_scene.cache_has(cfg, "trees", "k1") and not build_scene.cache_has(cfg, "trees", "k2")
    hit = build_scene.cache_read(cfg, "trees", "k1")
    assert sorted(hit) == ["meta", "trees"] and hit["trees"].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert str(hit["meta"]) == '{"n": 2}'
    assert sorted(build_scene.cache_read(cfg, "trees", "k1", ["meta"])) == ["meta"]
    assert build_scene.cache_read(cfg, "trees", "k2") is None  # another question: recompute
    assert not build_scene.cache_has(cfg, "roofs", "k1")  # another step's file
    monkeypatch.setenv("PM_NO_CACHE", "1")
    assert not build_scene.cache_has(cfg, "trees", "k1")
    monkeypatch.delenv("PM_NO_CACHE")
    (tmp_path / "t_cache_trees.npz").write_bytes(b"not an archive")  # a broken file is no cache, and no crash
    assert not build_scene.cache_has(cfg, "trees", "k1")


def test_step_key_follows_a_package_inside_the_package(tmp_path):
    # The package is flat today. Should a step come to import a folder of modules (pixelmedia/water_kit/...),
    # every file of that folder is part of its key, not none of them
    src = _package_copy(tmp_path)
    (src / "water_kit").mkdir()
    (src / "water_kit" / "__init__.py").write_text("from .paint import colour\n")
    (src / "water_kit" / "paint.py").write_text("from .. import datum\n\ndef colour():\n    return (60, 90, 110)\n")
    script = _script_copy(tmp_path, "with_a_package",
                          "_before_lawns = _lawns_step\n\n\ndef _lawns_step(*args, **kwargs):\n"
                          "    from pixelmedia import water_kit\n\n    return _before_lawns(*args, **kwargs)\n")
    code = script.step_code("lawns")["modules"]
    assert {"water_kit", "datum"} <= set(code) and "water_kit" not in script.step_code("shadows")["modules"]
    before = script.step_key("lawns", {})
    (src / "water_kit" / "paint.py").write_text("from .. import datum\n\ndef colour():\n    return (61, 90, 110)\n")
    script.forget_code()  # as the next build (another process) reads it
    assert script.step_key("lawns", {}) != before and script.step_code("lawns")["modules"]["water_kit"] != code["water_kit"]


def test_an_interrupted_cache_write_leaves_the_result_before_it(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    cfg = {"name": "t"}
    build_scene.cache_write(cfg, "trees", "k1", trees=np.arange(6.0))

    def cut_short(file, *args, **arrays):
        # what a build killed half way through the write leaves: the start of an archive, then nothing
        if hasattr(file, "write"):
            file.write(b"PK\x03\x04 half an archive")
        else:
            name = str(file)
            with open(name if name.endswith(".npz") else name + ".npz", "wb") as f:
                f.write(b"PK\x03\x04 half an archive")
        raise RuntimeError("killed")

    monkeypatch.setattr(np, "savez", cut_short)
    with pytest.raises(RuntimeError, match="killed"):
        build_scene.cache_write(cfg, "trees", "k2", trees=np.arange(9.0))
    monkeypatch.undo()
    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    # the file under the real name is still the whole result of the write before, and nothing lies beside it
    assert [p.name for p in tmp_path.iterdir()] == ["t_cache_trees.npz"]
    assert build_scene.cache_has(cfg, "trees", "k1") and not build_scene.cache_has(cfg, "trees", "k2")
    assert build_scene.cache_read(cfg, "trees", "k1")["trees"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


# A process id no process has: above the largest id macOS (99,999) and Linux (4,194,304) hand out
NO_SUCH_PROCESS = 4_198_625


def test_temporary_files_of_a_build_that_died_are_removed_by_the_next_write(tmp_path, monkeypatch):
    import os

    import numpy as np

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    cfg = {"name": "t"}
    dead, alive = NO_SUCH_PROCESS, os.getpid()
    # what a build killed between writing and renaming leaves (380 to 397 MB for one of Media's photos): under
    # the name this script writes beside, under the name it used before, for a cache, the texture, the scene,
    # the QA file or the tile index
    orphans = [tmp_path / f".t_cache_photo_lawns.npz.{dead}.part", tmp_path / f".t_cache_photo_lawns.{dead}.npz",
               tmp_path / f".t_cache_roofs.npz.{dead}.part", tmp_path / f".t_cache_landcover_px.{dead}.npz",
               tmp_path / f".t_ground.jpg.{dead}.part", tmp_path / f".t_scene.json.{dead}.part",
               tmp_path / f".t_tiles.json.{dead}.part",
               tmp_path / ".t_qa.json.99999999999999999999.part"]  # no process id is that large
    # what must stay: the same names from a process that still runs (another build at work), and other files
    stay = [tmp_path / f".t_cache_photo_shadows.npz.{alive}.part", tmp_path / ".DS_Store", tmp_path / "t_notes.part",
            tmp_path / f"t_cache_photo_lawns.{dead}.npz", tmp_path / ".gitkeep.part"]
    # R-build-04: ... and every hidden file that is not a temporary of THIS area's build, though it ends in a
    # dot, digits and .part or .npz (the sweep took all such files: 5 wrong of the review's 11)
    stay += [tmp_path / f".other_area_scene.json.{dead}.part",       # another area's build, in the shared folder
             tmp_path / f".t_glue_cache_roofs.npz.{dead}.part",      # ... also one whose name starts like this one's
             tmp_path / ".t_lidar_grid.20261124.npz",                # the owner's hidden copy of the grid, dated
             tmp_path / ".t_scene.v2.2026.part",                     # an owner's file ending in a year and .part
             tmp_path / ".before_fix_round.1124.npz",                # an owner's hidden backup, numbered
             tmp_path / f".t_bands.{dead}.npz",                      # another module's temporary (pixelmedia.ndvi)
             tmp_path / f".t_cache_notes.npz.{dead}.part",           # no step of the build is called "notes"
             tmp_path / f".t_scene.json.{dead}.npz",                 # the name before this round was a cache's alone
             tmp_path / f".t_01_02.json.{dead}.part",                # a render tile's name, outside a tiles folder
             tmp_path / ".t_qa.json.1.part"]                         # process 1 always runs, and is not ours
    for path in orphans + stay:
        path.write_bytes(b"x" * 100)
    build_scene.cache_write(cfg, "trees", "k1", trees=np.arange(3.0))
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == sorted([p.name for p in stay] + ["t_cache_trees.npz"])
    # asked for directly (the start of a build): the names removed; a folder that is not there has none
    (tmp_path / f".t_scene.json.{dead}.part").write_bytes(b"x")
    assert build_scene.sweep_temporaries(tmp_path, "t") == [f".t_scene.json.{dead}.part"]
    assert build_scene.sweep_temporaries(tmp_path, "t") == [] and build_scene.sweep_temporaries(tmp_path / "absent", "t") == []
    # another area sweeps its own and nothing of this one's
    (tmp_path / f".t_scene.json.{dead}.part").write_bytes(b"x")
    assert build_scene.sweep_temporaries(tmp_path, "other_area") == [f".other_area_scene.json.{dead}.part"]
    assert (tmp_path / f".t_scene.json.{dead}.part").exists()
    # a folder and a link under a temporary's name: the folder stays, the link goes and its target stays
    (tmp_path / f".t_ground.jpg.{dead}.part").unlink(missing_ok=True)
    (tmp_path / f".t_qa.json.{dead}.part").mkdir()
    target = tmp_path / "linked_to.bin"
    target.write_bytes(b"kept")
    (tmp_path / f".t_cache_trees.npz.{dead}.part").symlink_to(target)
    assert sorted(build_scene.sweep_temporaries(tmp_path, "t")) == [f".t_cache_trees.npz.{dead}.part",
                                                                    f".t_scene.json.{dead}.part"]
    assert (tmp_path / f".t_qa.json.{dead}.part").is_dir() and target.read_bytes() == b"kept"
    # a render tile's folder (data/processed/<area>/tiles) holds the tiles' scenes and textures: swept without
    # an area, by the tiles' own names
    tiles = tmp_path / "t" / "tiles"
    tiles.mkdir(parents=True)
    gone = [tiles / f".t_01_02.json.{dead}.part", tiles / f".t_00_11_ground.jpg.{dead}.part"]
    kept = [tiles / f".t_01_02.json.{alive}.part", tiles / f".t_scene.json.{dead}.part", tiles / f".notes.{dead}.part",
            tiles / "t_01_02.json"]
    for path in gone + kept:
        path.write_bytes(b"x")
    assert sorted(build_scene.sweep_temporaries(tiles)) == sorted(p.name for p in gone)
    assert sorted(p.name for p in tiles.iterdir()) == sorted(p.name for p in kept)


def _damage(path, member):
    """Flip eight bytes in the middle of one stored array of an .npz: the archive's index stays whole."""
    raw = bytearray(path.read_bytes())
    start = raw.find(member.encode() + b".npy") + len(member) + 4
    ends = [at for at in (raw.find(b"PK\x03\x04", start), raw.find(b"PK\x01\x02", start)) if at > 0]
    middle = (start + min(ends)) // 2
    raw[middle:middle + 8] = bytes(b ^ 0xFF for b in raw[middle:middle + 8])
    path.write_bytes(bytes(raw))


def test_a_cache_whose_data_is_damaged_is_no_cache(tmp_path, monkeypatch, capsys):
    import numpy as np

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    cfg = {"name": "t"}
    build_scene.cache_write(cfg, "trees", "k", trees=np.arange(3000.0).reshape(-1, 3), meta=np.array("{}"))
    _damage(tmp_path / "t_cache_trees.npz", "trees")
    # the key can still be read, the array cannot: the result is None (compute again), not an exception
    assert build_scene.cache_has(cfg, "trees", "k")
    assert build_scene.cache_read(cfg, "trees", "k") is None
    assert "t_cache_trees.npz cannot be read" in capsys.readouterr().out
    assert build_scene.cache_read(cfg, "trees", "k", ["meta"]) is not None  # what is whole can still be read


def test_step_key_follows_the_source_of_the_modules_a_step_runs(tmp_path):
    # A copy of the package with three modules of this test's own: the lawn step imports "alpha", alpha imports
    # "beta" inside a function, nothing imports "gamma". (The package's real imports are other owners' to
    # change, so the test does not lean on them beyond the two the script itself makes.)
    src = _package_copy(tmp_path)
    (src / "ri03_alpha.py").write_text("def work():\n    from . import ri03_beta\n\n    return ri03_beta.VALUE\n")
    (src / "ri03_beta.py").write_text("VALUE = 1\n")
    (src / "ri03_gamma.py").write_text("VALUE = 1\n")
    script = _script_copy(tmp_path, "with_modules",
                          "_before_lawns = _lawns_step\n\n\ndef _lawns_step(*args, **kwargs):\n"
                          "    from pixelmedia import ri03_alpha\n\n    return _before_lawns(*args, **kwargs)\n")
    steps = sorted(script.STEP_FUNCTIONS)

    def keys():
        return {s: script.step_key(s, {}) for s in steps}

    base = keys()
    assert keys() == base

    def changed(module, more="\nONE_MORE_STATEMENT = 1\n"):
        """The steps whose key changes with one statement more in a module (or with `more` added to it), for a
        build that starts after the change (the modules are read once in a process: forget_code stands for the
        next process)."""
        path = src / f"{module}.py"
        text = path.read_text()
        path.write_text(text + more)
        script.forget_code()
        after = keys()
        path.write_text(text)
        script.forget_code()
        return sorted(s for s in steps if after[s] != base[s])

    # the module a step imports, and the module that one imports (inside a function): that step's key, no other's
    assert changed("ri03_alpha") == ["lawns"] and changed("ri03_beta") == ["lawns"]
    assert {"ri03_alpha", "ri03_beta"} <= set(script.step_code("lawns")["modules"])
    # a module nothing imports changes none; the package's __init__ is part of every key
    assert changed("ri03_gamma") == [] and changed("__init__") == steps
    # the script's own imports, as they are today: the roofs step runs the roofs module, the buildings after
    # review run the reviewed lists (the review found reviewed.py in no key)
    assert "roofs" in changed("roofs") and "buildings" in changed("reviewed")
    assert keys() == base
    # R-build-03: sources.py is in nearly every step's key (most modules reach it). A comment or a blank line
    # more in it is the same code and changes no key; a statement more changes every key that holds it
    holding = changed("sources")
    assert {"roofs", "trees", "shadows", "lawns"} <= set(holding)
    assert holding == sorted(s for s in steps if "sources" in script.step_code(s)["modules"])
    assert changed("sources", "\n\n# a remark at the end\n\n") == []
    # the same statements with a docstring, comments and blank lines between them are the same code
    path = src / "sources.py"
    text = path.read_text()
    written = {}
    for how, more in (("plain", "\n\ndef _ri03_documented():\n    return 1\n"),
                      ("documented", '\n\n# what follows is documented\ndef _ri03_documented():\n'
                                     '    """What it returns."""\n    # one\n\n    return 1\n')):
        path.write_text(text + more)
        script.forget_code()
        written[how] = keys()
    path.write_text(text)
    script.forget_code()
    assert written["plain"] == written["documented"]
    assert sorted(s for s in steps if written["plain"][s] != base[s]) == holding
    assert keys() == base


def test_a_photo_tile_the_manifest_lists_and_the_disk_lacks_stops_the_build(tmp_path, monkeypatch):
    import json

    import numpy as np

    from pixelmedia import imagery, sources

    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    cfg = {**GRID_CFG, "name": "t_tiles", "imagery": {"service": "TEST_2021"}}  # a clipped area, like Media
    tiles = imagery.tiles_dir(cfg)
    tiles.mkdir(parents=True)
    names = [f"{198614 + j}_{152370 + i}.jpg" for j in range(2) for i in range(2)]
    for k, name in enumerate(names):
        Image.new("RGB", (256, 256), (40 * k + 30, 90, 60)).save(tiles / name, quality=90)

    def manifest(**more):
        (tmp_path / "MANIFEST.json").write_text(json.dumps({imagery.manifest_key(cfg): {
            "tile_x_range": [152370, 152371], "tile_y_range": [198614, 198615], **more}}))

    manifest(tile_count=4)
    count, listing = build_scene.photo_tiles(cfg)
    assert count == 4 and len(listing) == 64
    mosaic, _, _ = build_scene.build_mosaic(cfg)
    assert mosaic.size == (512, 512) and np.asarray(mosaic)[300, 300].tolist() != [128, 128, 128]
    (tiles / names[3]).unlink()
    # a tile that was fetched and is gone: not grey ground, an error that says how many and where
    for read in (build_scene.build_mosaic, build_scene.photo_tiles):
        with pytest.raises(FileNotFoundError, match="1 of the 4 photo tiles.*03_fetch_imagery"):
            read(cfg)
    # an explicit tile range (a render tile, a window) is read as before: it cannot know what the area needs
    part, _, _ = build_scene.build_mosaic(cfg, (152371, 152371, 198615, 198615))
    assert (np.asarray(part) == 128).all()
    # a tile the source has no picture for is marked, and a marked tile is not missing
    (tiles / names[3].replace(".jpg", ".none")).touch()
    assert build_scene.photo_tiles(cfg)[0] == 4
    assert (np.asarray(build_scene.build_mosaic(cfg)[0])[256:, 256:] == 128).all()
    (tiles / names[3].replace(".jpg", ".none")).unlink()
    # a manifest entry without a count (written before the count existed) cannot be checked: grey, as before
    manifest()
    count, fewer = build_scene.photo_tiles(cfg)
    assert count == 3 and fewer != listing
    assert (np.asarray(build_scene.build_mosaic(cfg)[0])[256:, 256:] == 128).all()
    # tiles of the same service outside the area's range (another area's) do not stand in for its own
    manifest(tile_count=4)
    Image.new("RGB", (256, 256)).save(tiles / "198700_152370.jpg")
    with pytest.raises(FileNotFoundError, match="1 of the 4"):
        build_scene.photo_tiles(cfg)
    # the listing is a fingerprint of the tiles: the same tiles, the same; a tile cut again, another
    Image.new("RGB", (256, 256), (150, 90, 60)).save(tiles / names[3], quality=90)
    assert build_scene.photo_tiles(cfg) == (4, listing)
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(tiles / names[3])
    assert build_scene.photo_tiles(cfg)[1] != listing
    # an area without a manifest entry has nothing to compare
    assert build_scene.photo_tiles({**cfg, "name": "elsewhere"}) == (None, None)


def test_a_tile_of_another_area_inside_the_range_does_not_stand_in_for_a_missing_tile(tmp_path, monkeypatch):
    # R-build-05. The tiles folder is shared by every area of a service, and the count took every tile inside
    # the area's range: with one tile of this area gone and one of a neighbour's there, the count was whole and
    # the missing tile became grey ground. The tiles the area needs are now looked for by name
    import io
    import json

    from pixelmedia import imagery, sources

    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    cfg = {"name": "t_set", "bbox_wgs84": [-75.38955688476562, 39.92026933763398, -75.38818359375, 39.921322558846626],
           "projection_origin": [-75.3889, 39.9208], "imagery_zoom": Z, "imagery": {"service": "TEST_2021"},
           "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024},
           "max_height_m": 60, "clip_frames_to_area": True}
    needed = imagery.area_tiles(cfg)
    x0, x1, y0, y1 = imagery.tile_range(cfg)
    spare = next((x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if (x, y) not in set(needed))
    assert 100 < len(needed) < (x1 - x0 + 1) * (y1 - y0 + 1)  # a clipped area: its range holds tiles it does not need
    tiles = imagery.tiles_dir(cfg)
    tiles.mkdir(parents=True)
    picture = io.BytesIO()
    Image.new("RGB", (256, 256), (90, 120, 80)).save(picture, format="JPEG", quality=60)
    for x, y in needed:
        (tiles / f"{y}_{x}.jpg").write_bytes(picture.getvalue())

    def manifest(count):
        (tmp_path / "MANIFEST.json").write_text(json.dumps({imagery.manifest_key(cfg): {
            "tile_x_range": [x0, x1], "tile_y_range": [y0, y1], "tile_count": count}}))

    manifest(len(needed))
    assert build_scene.photo_tiles(cfg)[0] == len(needed)
    gone_x, gone_y = needed[len(needed) // 2]
    gone = tiles / f"{gone_y}_{gone_x}.jpg"
    gone.unlink()
    with pytest.raises(FileNotFoundError, match=f"1 of the {len(needed)} photo tiles.*{gone.name}"):
        build_scene.photo_tiles(cfg)
    # a neighbour's tile inside the range: as many files as the manifest counts, and this area's tile still gone
    foreign = tiles / f"{spare[1]}_{spare[0]}.jpg"
    foreign.write_bytes(picture.getvalue())
    with pytest.raises(FileNotFoundError, match=f"{gone.name}.*03_fetch_imagery") as stopped:
        build_scene.photo_tiles(cfg)
    assert "1 of the" in str(stopped.value) and "another area" in str(stopped.value)
    with pytest.raises(FileNotFoundError, match=gone.name):
        build_scene.build_mosaic(cfg)
    # the tile back (the neighbour's stays, and is part of the fingerprint as before), or marked as a tile the
    # source has no picture for: nothing is missing
    gone.write_bytes(picture.getvalue())
    count, with_foreign = build_scene.photo_tiles(cfg)
    assert count == len(needed) + 1
    gone.unlink()
    gone.with_suffix(".none").touch()
    assert build_scene.photo_tiles(cfg)[0] == len(needed) + 1
    foreign.unlink()
    assert build_scene.photo_tiles(cfg)[1] != with_foreign
    # a config that asks for other tiles than the fetch made (changed since): which tiles are missing cannot be
    # read off it, and the count alone is judged, as before
    gone.with_suffix(".none").unlink()
    foreign.write_bytes(picture.getvalue())
    whole = {**cfg, "clip_frames_to_area": False}  # every tile of the range, where the fetch made the clipped ones
    assert len(imagery.area_tiles(whole)) > len(needed)
    assert build_scene.photo_tiles(whole)[0] == len(needed)
    # ... and a manifest that counts other tiles than the config asks for
    manifest(len(needed) - 1)
    assert build_scene.photo_tiles(cfg)[0] == len(needed)


def test_photo_steps_follow_their_four_switches():
    on = build_scene.photo_steps_on
    assert on({}) == []
    # park-polygon lawns (true) are not a photo step, nor is a tone block switched off
    assert on({"lawn_correct": True, "photo_tone": {"enabled": False}, "true_ortho": False}) == []
    assert on({"lawn_correct": "landcover"}) == ["lawns"]
    assert on({"photo_tone": True, "true_ortho": True}) == ["true_ortho", "tone"]
    assert on({"lawn_correct": "landcover", "photo_tone": {"pavement": 138}, "shadow_correct": True,
               "true_ortho": True}) == ["true_ortho", "shadows", "tone", "lawns"]


def test_no_photo_step_costs_nothing(tmp_path, monkeypatch):
    # With every switch off nothing is read: no manifest, no tile, no LiDAR grid (none exists here)
    monkeypatch.setattr(build_scene, "RAW", tmp_path / "no_such_folder")
    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path / "no_such_folder_either")
    assert build_scene.area_photo({"name": "t", "lawn_correct": True}, plans=[]) is None
    assert not list(tmp_path.iterdir())


def test_landcover_lawns_are_left_to_the_photo_steps():
    # "landcover" must not run the park-polygon correction (it would read park files and repaint the texture)
    assert build_scene.lawn_correct_ground({"name": "t", "lawn_correct": "landcover"}, None, None, []) == {}
    assert build_scene.lawn_correct_ground({"name": "t"}, None, None, []) == {}


def test_footprints_file_is_the_composite_only_for_a_footprints_config(tmp_path, monkeypatch):
    from pixelmedia import footprints

    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    assert build_scene.footprints_file({"name": "philly"}) == tmp_path / "philly_buildings.geojson"
    assert build_scene.footprints_file({"name": "philly", "footprints": None}) == tmp_path / "philly_buildings.geojson"
    cfg = {"name": "town", "footprints": {"sources": ["microsoft"]}}
    assert build_scene.footprints_file(cfg) == footprints.buildings_path(cfg)
    assert build_scene.footprints_file(cfg).parent.name == "processed"


def test_attribute_facades_need_the_roofs_shapes():
    with pytest.raises(ValueError, match="roofs"):
        build_scene.attach_facades({"name": "t", "facades": "attributes"}, None, [])
    with pytest.raises(ValueError, match="roofs"):
        build_scene.attach_facades({"name": "t", "facades": "attributes", "building_shapes": "lidar"}, None, [])
    assert build_scene.attach_facades({"name": "t"}, None, []) == {}


def test_polygon_means_take_each_polygon_minus_its_holes():
    grid = _grid()
    rgb = _photo(grid)
    red_with_blue = [[_rect(grid, 100, 100, 300, 200)]]
    red_only = [[_rect(grid, 100, 100, 300, 200), _rect(grid, 150, 130, 250, 170)]]  # the blue patch is a hole
    green = [[_rect(grid, 400, 250, 500, 350)]]
    two = [[_rect(grid, 105, 105, 140, 125)], [_rect(grid, 410, 260, 440, 290)]]  # a part in two pieces
    speck = [[_rect(grid, 420.2, 300.2, 420.6, 300.6)]]  # smaller than a pixel: the pixel under it
    off = [[_rect(grid, 2000, 2000, 2100, 2100)]]
    got = build_scene.polygon_means(rgb, grid, [red_with_blue, red_only, green, two, speck, off, []])

    def close(a, b, tol=3):  # the fill takes the pixels its outline touches too: a row and a column of neighbours
        return all(abs(x - y) <= tol for x, y in zip(a, b))

    assert close(got[1], [200, 40, 40]) and close(got[2], [30, 180, 60]) and got[4] == [30, 180, 60]
    assert got[5] is None and got[6] is None
    assert close(got[0], [168, 40, 76])  # 20 % of the block is the blue patch
    assert close(got[3], [104, 119, 51], 6)  # the two pieces: 700 red and 900 green pixels
    assert build_scene.polygon_means(rgb, grid, []) == []


def _state(grid, recs=None):
    """Two buildings as pixelmedia.roofs describes them: a footprint house on the red block (body, block, two
    roof tiers, a gable slab) and a building the LiDAR found on the green block."""
    from shapely.geometry import Polygon

    house, shed = _rect(grid, 100, 100, 300, 200), _rect(grid, 400, 250, 500, 350)
    tier1, tier2 = _rect(grid, 110, 110, 290, 190), _rect(grid, 150, 130, 250, 170)
    buildings = [
        {"id": 291770230, "source": "microsoft", "geom": Polygon(house), "eave_m": 6.0, "top_m": 7.0,
         "flags": {"new_since_photo": False},
         "parts": [{"polys": [[house]], "h": 6.0, "z0": 0.0, "kind": "body"},
                   {"polys": [[tier1]], "h": 6.5, "z0": 6.0, "kind": "roof"},
                   {"polys": [[tier2]], "h": 7.0, "z0": 6.5, "kind": "roof"},
                   {"polys": [[_rect(grid, 100, 100, 104, 200)]], "h": 6.5, "z0": 6.0, "kind": "gable"},
                   {"polys": [[_rect(grid, 280, 180, 300, 200)]], "h": 9.0, "z0": 0.0, "kind": "block"}]},
        {"id": 448949774, "source": "lidar", "geom": Polygon(shed), "eave_m": 3.0, "top_m": 3.5,
         "flags": {"new_since_photo": False},
         "parts": [{"polys": [[shed]], "h": 3.0, "z0": 0.0, "kind": "body"},
                   {"polys": [[_rect(grid, 420, 270, 480, 330)]], "h": 3.5, "z0": 3.0, "kind": "roof"}]},
    ]
    return {"built": {"buildings": buildings}, "recs": recs}


def test_roof_parts_are_one_scene_building_each_with_fixed_colors():
    from pixelmedia import roofs

    grid = _grid()
    rgb = _photo(grid)
    tint = {"max_height_m": 20, "color": [150, 82, 62], "mix": 0.55}
    parts, qa = build_scene.roof_parts({"wall_tint": tint}, _state(grid), rgb, grid)
    ids = [p["id"] for p in parts]
    # every prism its own id: "<objectid>-<k>", and "s<id>-<k>" for a building with no footprint
    assert ids == ["291770230-0", "291770230-1", "291770230-2", "291770230-3", "291770230-4", "s448949774-0",
                   "s448949774-1"]
    assert all(len(p["polys"]) == 1 for p in parts)
    body, tier1, tier2, gable, block, shed, shed_roof = parts
    # a raised base is written only when there is one
    assert "z0" not in body and "z0" not in block and tier1["z0"] == 6.0 and gable["z0"] == 6.0
    # no facade records: walls are the building's mean roof color blended toward brick, the same on every wall part
    state = _state(grid)
    plan, shed_mean = build_scene.polygon_means(rgb, grid, [roofs.rings(b["geom"]) for b in
                                                            state["built"]["buildings"]])
    wall = build_scene.wall_color(plan, 7.0, tint)
    assert body["fixed_color"] == wall and gable["fixed_color"] == wall and block["fixed_color"] == wall
    assert all("facade" not in p for p in parts)
    # a roof tier: the photo's mean inside its own outline, lifted for the renderer's wall light, never tinted
    mean1, mean2 = build_scene.polygon_means(rgb, grid, [[[_rect(grid, 110, 110, 290, 190)]],
                                                         [[_rect(grid, 150, 130, 250, 170)]]])
    assert mean2[2] > 200 > mean1[0] > 150  # the upper tier lies on the blue patch, the lower on red and blue
    assert tier2["fixed_color"] == roofs.riser_color(mean2)
    assert tier1["fixed_color"] == roofs.riser_color(mean1) != tier2["fixed_color"]
    # the photo wears every roof it shows: the footprint building's, and that of the building the LiDAR found
    # alone, which is not flagged as newer than the photo (it used to get the photo's mean as one flat color)
    assert all("roof_rgb" not in p for p in parts)
    shed_tier, = build_scene.polygon_means(rgb, grid, [[[_rect(grid, 420, 270, 480, 330)]]])
    assert shed_roof["fixed_color"] == roofs.riser_color(shed_tier) and shed_mean[1] > 170
    assert shed["fixed_color"] == build_scene.wall_color(shed_mean, 3.5, tint)
    assert qa["roofs_flat_roofs"] == 0 and qa["roofs_flat_roofs_typical_color"] == 0
    # colored() passes the fixed colors and the raised base through unchanged, and writes no kind
    scene = build_scene.colored(parts, ground=None, cfg={})
    assert [b["color"] for b in scene] == [p["fixed_color"] for p in parts]
    assert scene[1]["z0"] == 6.0 and "fixed_color" not in scene[0] and all("kind" not in b for b in scene)


def test_a_building_newer_than_the_photo_takes_the_typical_roof_color():
    grid = _grid()
    rgb = _photo(grid)
    state = _state(grid)
    state["built"]["buildings"][1]["flags"]["new_since_photo"] = True
    parts, qa = build_scene.roof_parts({}, state, rgb, grid)
    # the photo under it shows what stood there before (here: green): not a roof color. The typical roof is
    # the median of the footprint buildings' mean colors, here the one house
    from pixelmedia import roofs

    typical = build_scene.polygon_means(rgb, grid, [roofs.rings(state["built"]["buildings"][0]["geom"])])[0]
    assert qa["roofs_typical_roof_rgb"] == typical
    # a flat color on every part and none on the buildings the photo shows. Its roof is built of a tier: the
    # typical color, toned by height (the prism under the tier at the eave's tone, the tier at the ridge's), as
    # far apart as a roof that rises half a meter from its eaves to its ridge shows it
    eave, ridge = _toned(typical, -1, rise=0.5), _toned(typical, +1, rise=0.5)
    assert parts[5]["roof_rgb"] == eave and parts[6]["roof_rgb"] == ridge and eave != typical != ridge
    assert parts[6]["fixed_color"] == roofs.riser_color(ridge) and all("roof_rgb" not in p for p in parts[:5])
    assert qa["roofs_flat_roofs"] == 1 and qa["roofs_flat_roofs_typical_color"] == 1 and qa["roofs_toned_roofs"] == 1
    # colored() passes the flat roof through
    assert build_scene.colored(parts, ground=None, cfg={})[5]["roof_rgb"] == eave
    # A footprint building can be newer than the photo too (a reviewed photo override: what is left of a
    # demolished building's footprint under a newer roof): a flat color on every part, the tiers' by height.
    # With no footprint building left that the photo shows, the typical roof is the fallback color
    state = _state(grid)
    state["built"]["buildings"][0]["flags"]["new_since_photo"] = True
    parts, qa = build_scene.roof_parts({}, state, rgb, grid)
    fallback = build_scene.ROOF_FALLBACK_RGB
    assert qa["roofs_typical_roof_rgb"] == fallback and qa["roofs_flat_roofs"] == 1
    assert all("roof_rgb" in p for p in parts[:5]) and all("roof_rgb" not in p for p in parts[5:])
    body, tier1, tier2, gable, block = parts[:5]
    # eaves at 6.0 m, ridge at 7.0 m: the body under the tiers, the first tier (and the gable slab cut off it)
    # half way up, the second tier at the ridge; the block beside them is no part of the pitched roof
    assert body["roof_rgb"] == _toned(fallback, -1, rise=1.0) and tier2["roof_rgb"] == _toned(fallback, +1, rise=1.0)
    assert tier1["roof_rgb"] == fallback == gable["roof_rgb"] and block["roof_rgb"] == fallback
    assert tier1["fixed_color"] == roofs.riser_color(fallback) and tier2["fixed_color"] == roofs.riser_color(tier2["roof_rgb"])


def _toned(rgb, t, rise=None):
    """A flat roof color at a height between the eaves (t = -1) and the ridge (t = +1) of a tiered roof that
    rises `rise` meters from its eaves to its ridge (None: the full rise or more, so the whole share)."""
    share = build_scene.ROOF_TONE_SHARE
    if rise is not None:
        share = share * min(1.0, rise / build_scene.ROOF_TONE_FULL_RISE_M)
    return [int(v * (1.0 + share * t) + 0.5) for v in rgb]


NEW_HOUSE, NEW_SHOP = 577999463, 610891727


def _new_buildings(grid):
    """_state's two buildings, which the photo shows, and two that are newer than the photo: a house whose roofs
    are built of tiers (a main roof of five tiers with two gable slabs on a body, eaves at 6 m and ridge at
    8.5 m; a flat wing; a porch roof of two tiers on a block, eaves at 2.5 m and ridge at 3.5 m) and a shop
    with a flat roof and a block."""
    from shapely.geometry import Polygon

    state = _state(grid)
    plan = _rect(grid, 20, 220, 220, 380)
    tiers = [_rect(grid, 30 + 16 * k, 230 + 12 * k, 210 - 16 * k, 370 - 12 * k) for k in range(5)]
    house = {"id": NEW_HOUSE, "source": "lidar", "geom": Polygon(plan), "eave_m": 6.0, "top_m": 8.5,
             "flags": {"new_since_photo": True},
             "parts": [{"polys": [[_rect(grid, 20, 220, 180, 380)]], "h": 6.0, "z0": 0.0, "kind": "body", "segment": 1},
                       *({"polys": [[ring]], "h": 6.5 + 0.5 * k, "z0": 6.0 + 0.5 * k, "kind": "roof", "segment": 1}
                         for k, ring in enumerate(tiers)),
                       {"polys": [[_rect(grid, 20, 230, 24, 370)]], "h": 6.5, "z0": 6.0, "kind": "gable", "segment": 1},
                       {"polys": [[_rect(grid, 20, 260, 24, 340)]], "h": 7.5, "z0": 7.0, "kind": "gable", "segment": 1},
                       {"polys": [[_rect(grid, 180, 220, 220, 300)]], "h": 4.0, "z0": 0.0, "kind": "block", "segment": 2},
                       {"polys": [[_rect(grid, 180, 300, 220, 380)]], "h": 2.5, "z0": 0.0, "kind": "block", "segment": 3},
                       {"polys": [[_rect(grid, 184, 304, 216, 376)]], "h": 3.0, "z0": 2.5, "kind": "roof", "segment": 3},
                       {"polys": [[_rect(grid, 190, 320, 210, 360)]], "h": 3.5, "z0": 3.0, "kind": "roof", "segment": 3}]}
    shop_plan = _rect(grid, 520, 40, 590, 90)
    shop = {"id": NEW_SHOP, "source": "lidar", "geom": Polygon(shop_plan), "eave_m": 5.0, "top_m": 7.0,
            "flags": {"new_since_photo": True},
            "parts": [{"polys": [[shop_plan]], "h": 5.0, "z0": 0.0, "kind": "body", "segment": 1},
                      {"polys": [[_rect(grid, 540, 50, 560, 70)]], "h": 7.0, "z0": 0.0, "kind": "block", "segment": 2}]}
    state["built"]["buildings"] += [house, shop]
    return state


def test_a_tiered_roof_newer_than_the_photo_takes_a_tone_per_tier_by_its_height():
    # One grey over the whole roof of a building newer than the photo left a pitched roof without ridge and
    # shading: a flat slab with a gabled outline (33 of Media's 48 such buildings, six of them side by side).
    # Each tier takes a tone by the height it lies at: the typical color darker at the eaves, rising evenly to
    # as much lighter at the ridge, and the more so the more the roof rises: a sixth either way on a roof that
    # rises 2.5 m or more (a house), a part of that on a lower one (a porch, a lean-to)
    from pixelmedia import roofs

    grid = _grid()
    rgb = _photo(grid)
    state = _new_buildings(grid)
    parts, qa = build_scene.roof_parts({"roof_tier_sides": "photo"}, state, rgb, grid)
    typical = qa["roofs_typical_roof_rgb"]
    share, full = build_scene.ROOF_TONE_SHARE, build_scene.ROOF_TONE_FULL_RISE_M
    assert typical == build_scene.polygon_means(rgb, grid, [roofs.rings(state["built"]["buildings"][0]["geom"])])[0]
    by = {p["id"]: p for p in parts}
    house = [by[f"s{NEW_HOUSE}-{k}"] for k in range(12)]
    body, tiers, gables, wing, porch, porch_tiers = house[0], house[1:6], house[6:8], house[8], house[9], house[10:12]
    # the bound, as decided after the first drawing-ready frames were reviewed: a sixth (a tenth read weakly beside
    # the roofs that wear the photo), in full on a roof that rises between 2 and 3 m or more; no part beyond it
    assert share == 1 / 6 and 2.0 <= full <= 3.0
    low, high = [v * (1 - share) - 0.5 for v in typical], [v * (1 + share) + 0.5 for v in typical]
    assert all(lo <= v <= hi for p in house for v, lo, hi in zip(p["roof_rgb"], low, high))
    # the tones rise with height, evenly: the prism the tiers stand on shows at the eaves and wears the eaves'
    # tone, the top tier the ridge's, the tiers between them in equal steps (to the rounding of a level)
    tones = [body["roof_rgb"], *(t["roof_rgb"] for t in tiers)]
    assert tones[0] == _toned(typical, -1) and tones[-1] == _toned(typical, +1)
    assert tones == [_toned(typical, 2.0 * ((top - 6.0) / 2.5) - 1.0) for top in (6.0, 6.5, 7.0, 7.5, 8.0, 8.5)]
    # the main roof rises 2.5 m from its eaves to its ridge: the whole share, a sixth darker and a sixth lighter
    assert tones[0] == [int(v * (1 - 1 / 6) + 0.5) for v in typical]
    assert tones[-1] == [int(v * (1 + 1 / 6) + 0.5) for v in typical]
    assert all(a[c] <= b[c] for a, b in zip(tones, tones[1:]) for c in range(3))
    sums = [sum(t) for t in tones]
    assert all(a < b for a, b in zip(sums, sums[1:]))
    steps = [b - a for a, b in zip(sums, sums[1:])]
    assert max(steps) - min(steps) <= 3
    # ... so the mean over the bands of the roof stays at the typical color
    assert abs(sum(sums) / len(sums) - sum(typical)) <= 1.5
    # a gable slab was cut off its tier: its top wears the tier's tone, its wall stays wall
    assert gables[0]["roof_rgb"] == tiers[0]["roof_rgb"] and gables[1]["roof_rgb"] == tiers[2]["roof_rgb"]
    assert gables[0]["fixed_color"] == body["fixed_color"] == wing["fixed_color"] and "sides" not in gables[0]
    # a tier's sides wear the tier's tone: they are drawn as roof, in the tier's own flat color (render.js); the
    # color they would be lit in ("roof_tier_sides": "lit") is the riser color of that tone
    assert all(t["sides"] == "roof" and t["fixed_color"] == roofs.riser_color(t["roof_rgb"]) for t in tiers + porch_tiers)
    lit, _ = build_scene.roof_parts({}, _new_buildings(grid), rgb, grid)
    assert [{k: v for k, v in p.items() if k != "sides"} for p in parts] == lit
    # every pitched roof of the building has its own eaves and ridge, and swings by its own rise: the porch's two
    # tiers, three meters under the main roof's eaves, rise 1.0 m and run from the eaves' tone to the ridge's
    # with 0.4 of the share (a fifteenth either way), about the typical color half way up
    assert porch["roof_rgb"] == _toned(typical, -1, rise=1.0) and porch_tiers[1]["roof_rgb"] == _toned(typical, +1, rise=1.0)
    assert porch["roof_rgb"] == [int(v * (1 - 1 / 6 * 0.4) + 0.5) for v in typical]
    assert porch_tiers[1]["roof_rgb"] == [int(v * (1 + 1 / 6 * 0.4) + 0.5) for v in typical]
    assert porch_tiers[0]["roof_rgb"] == typical
    assert sum(porch["roof_rgb"]) > sum(body["roof_rgb"]) and sum(porch_tiers[1]["roof_rgb"]) < sum(tiers[-1]["roof_rgb"])
    # the flat wing between them is no pitched roof: the typical color as it is
    assert wing["roof_rgb"] == typical
    assert qa["roofs_flat_roofs"] == 2 and qa["roofs_toned_roofs"] == 1
    # the QA says the rule's two numbers
    assert qa["roofs_tone_share"] == share and qa["roofs_tone_full_rise_m"] == full
    # the scene carries the tones: what render.js paints a top and a roof side with
    scene = {b["id"]: b for b in build_scene.colored(parts, ground=None, cfg={})}
    assert [scene[p["id"]]["roof_rgb"] for p in house] == [p["roof_rgb"] for p in house]
    from pixelmedia import preview

    preview.check_items(list(scene.values()), [])


def _tiered(rise, tiers=5, foot=6.0, segment=1):
    """The parts of one pitched roof: a body `foot` meters high under `tiers` equal tiers that rise `rise`
    meters together, from the eaves at the body's top to the ridge."""
    step = rise / tiers
    return [{"kind": "body", "z0": 0.0, "h": foot, "segment": segment},
            *({"kind": "roof", "z0": foot + step * k, "h": foot + step * (k + 1), "segment": segment}
              for k in range(tiers))]


def test_the_swing_of_a_roofs_tones_follows_its_rise():
    # A tenth on every tiered roof, whatever its rise, gave a lean-to that rises half a meter the same swing
    # from eaves to ridge as a house roof that rises five, so the low roofs banded hardest and the houses were
    # held at a weak cue for their sake. The swing follows the rise: the whole share (a sixth of the color
    # darker at the eaves, a sixth lighter at the ridge) on a roof that rises 2.5 m or more, and of a lower
    # roof the part of the share that its rise is of 2.5 m
    tones = build_scene.roof_tones
    assert build_scene.ROOF_TONE_SHARE == 1 / 6 and build_scene.ROOF_TONE_FULL_RISE_M == 2.5
    grey = [100, 100, 100]
    for rise, eaves, ridge in ((2.5, 83, 117),   # a house roof: the whole share
                               (5.0, 83, 117),   # ... and no more than that however high it rises
                               (30.0, 83, 117),
                               (2.0, 87, 113),   # four fifths of it
                               (1.0, 93, 107),   # a porch roof that rises one meter: 0.4 of it
                               (0.5, 97, 103),   # a lean-to that rises half a meter: a fifth of it
                               (1.14, 92, 108),  # a rise between the round ones: the rise itself, not a step of it
                               (0.3, 98, 102)):  # a very low roof still swings, by 0.12 of the share
        got = tones(_tiered(rise), grey)
        assert (got[0], got[5]) == ([eaves] * 3, [ridge] * 3), rise
        # between the two the tones rise evenly, tier by tier
        steps = [b[0] - a[0] for a, b in zip([got[k] for k in range(6)], [got[k] for k in range(1, 6)])]
        assert min(steps) >= 0 and max(steps) - min(steps) <= 1, rise
        # ... and lie evenly about the flat color whatever the rise: the mean over the bands stays that color
        assert abs(sum(got[k][0] for k in range(6)) / 6 - 100) <= 0.5, rise
    # the number of tiers does not matter, the rise does: one tier that rises a meter, ten that rise a meter
    assert tones(_tiered(1.0, tiers=1), grey) == {0: [93] * 3, 1: [107] * 3}
    assert [tones(_tiered(1.0, tiers=10), grey)[k] for k in (0, 10)] == [[93] * 3, [107] * 3]
    # nor does the height the roof stands at: the rise is the ridge's height above the eaves, not above the ground
    assert [tones(_tiered(1.0, foot=20.0), grey)[k] for k in (0, 5)] == [[93] * 3, [107] * 3]
    # every roof segment of a building by its own rise: a house roof and the porch roof beside it
    house = [*_tiered(2.5), *_tiered(1.0, tiers=2, foot=2.5, segment=2)]
    got = tones(house, grey)
    assert (got[0], got[5]) == ([83] * 3, [117] * 3) and (got[6], got[7], got[8]) == ([93] * 3, grey, [107] * 3)
    # ... in whatever order the roofs module lists them
    got = tones([*_tiered(1.0, tiers=2, foot=2.5, segment=2), *_tiered(2.5)], grey)
    assert (got[0], got[1], got[2]) == ([93] * 3, grey, [107] * 3) and (got[3], got[8]) == ([83] * 3, [117] * 3)
    # each channel by itself, rounded half up to a whole level
    assert tones(_tiered(2.5), [104, 104, 103])[0] == [87, 87, 86]
    assert tones(_tiered(2.5), [104, 104, 103])[5] == [121, 121, 120]


def test_roof_tones_stay_within_the_bound_whatever_the_parts(monkeypatch):
    grey = [100, 100, 100]
    low, high = [97] * 3, [103] * 3      # the eaves and the ridge of a roof that rises half a meter
    eaves, ridge = [93] * 3, [107] * 3   # ... and of one that rises one meter
    tones = build_scene.roof_tones
    # no tier, no tone: a flat roof, a roof without parts
    assert tones([{"kind": "body", "z0": 0.0, "h": 5.0}, {"kind": "block", "z0": 0.0, "h": 7.0}], grey) == {}
    assert tones([], grey) == {}
    # parts as the roofs module's older results and the stand-ins write them: no segment, no foot on a body
    assert tones([{"kind": "body", "h": 3.0}, {"kind": "roof", "z0": 3.0, "h": 3.5}], grey) == {0: low, 1: high}
    # a slab that ends above the highest tier, or under the lowest tier's foot, wears the ridge's tone or the
    # eaves': nothing lies beyond the bound (the rise is the tiers' own, from 6.0 to 7.0 m)
    parts = [{"kind": "body", "z0": 0.0, "h": 6.0, "segment": 1}, {"kind": "roof", "z0": 6.0, "h": 6.5, "segment": 1},
             {"kind": "roof", "z0": 6.5, "h": 7.0, "segment": 1}, {"kind": "gable", "z0": 6.5, "h": 9.0, "segment": 1},
             {"kind": "gable", "z0": 5.0, "h": 5.5, "segment": 1}]
    assert tones(parts, grey) == {0: eaves, 1: grey, 2: ridge, 3: ridge, 4: eaves}
    # a body or block of the roof's segment that rises above the eaves, be it by a hand's breadth, is no band of
    # the roof: left as it is, like every part of another segment
    parts = [{"kind": "block", "z0": 0.0, "h": 6.0, "segment": 1}, {"kind": "roof", "z0": 6.0, "h": 7.0, "segment": 1},
             {"kind": "block", "z0": 0.0, "h": 6.4, "segment": 1}, {"kind": "body", "z0": 0.0, "h": 6.0, "segment": 2},
             {"kind": "spire", "z0": 7.0, "h": 9.0, "segment": 1}, {"kind": "block", "z0": 0.0, "h": 6.1, "segment": 1}]
    assert tones(parts, grey) == {0: eaves, 1: ridge}
    # a body or block of the roof's segment that ends UNDER the eaves (a lower wing) wears the eaves' tone too
    assert tones([{"kind": "body", "z0": 0.0, "h": 6.0, "segment": 1}, {"kind": "block", "z0": 0.0, "h": 4.0, "segment": 1},
                  {"kind": "roof", "z0": 6.0, "h": 7.0, "segment": 1}], grey) == {0: eaves, 1: eaves, 2: ridge}
    # a tier that does not rise (the renderer would refuse it) divides by nothing: no tone
    assert tones([{"kind": "body", "z0": 0.0, "h": 3.0}, {"kind": "roof", "z0": 3.0, "h": 3.0}], grey) == {}
    # a color cannot leave the 8 bits, however far the share would carry it; the color handed in is not changed
    white = [250, 252, 255]
    assert tones([{"kind": "body", "h": 3.0}, {"kind": "roof", "z0": 3.0, "h": 3.5}], white)[1] == [255, 255, 255]
    assert tones(_tiered(2.5), white)[5] == [255, 255, 255] and tones(_tiered(2.5), [0, 1, 2])[0] == [0, 1, 2]
    assert white == [250, 252, 255] and all(isinstance(v, int) for v in tones(parts, grey)[0])
    # a tone that falls half way between two levels goes up, at the ridge and at the eaves alike (with a share of
    # a half the tones are exact: one and a half times the color at the ridge, half of it at the eaves)
    monkeypatch.setattr(build_scene, "ROOF_TONE_SHARE", 0.5)
    assert tones(_tiered(2.5), [3, 5, 7])[5] == [5, 8, 11] and tones(_tiered(2.5), [3, 5, 7])[0] == [2, 3, 4]


def test_a_flat_roof_newer_than_the_photo_keeps_one_color(monkeypatch):
    # ... and a building without tiers stays exactly as it was: the typical color on every part
    grid = _grid()
    rgb = _photo(grid)
    tint = {"max_height_m": 20, "color": [150, 82, 62], "mix": 0.55}
    state = _new_buildings(grid)
    # a reviewed spire on it: its prisms are no tiers of a pitched roof
    state["built"]["buildings"][3]["parts"].append(
        {"polys": [[_rect(grid, 545, 55, 555, 65)]], "h": 9.0, "z0": 7.0, "kind": "spire", "segment": 2})
    parts, qa = build_scene.roof_parts({"wall_tint": tint, "roof_tier_sides": "photo"}, state, rgb, grid)
    typical = qa["roofs_typical_roof_rgb"]
    shop = [p for p in parts if p["id"].startswith(f"s{NEW_SHOP}-")]
    wall = build_scene.wall_color(typical, 7.0, tint)
    assert shop == [
        {"id": f"s{NEW_SHOP}-0", "h": 5.0, "polys": state["built"]["buildings"][3]["parts"][0]["polys"],
         "fixed_color": wall, "roof_rgb": typical},
        {"id": f"s{NEW_SHOP}-1", "h": 7.0, "polys": state["built"]["buildings"][3]["parts"][1]["polys"],
         "fixed_color": wall, "roof_rgb": typical},
        {"id": f"s{NEW_SHOP}-2", "h": 9.0, "polys": state["built"]["buildings"][3]["parts"][2]["polys"], "z0": 7.0,
         "fixed_color": wall, "kind": "spire", "roof_rgb": typical}]
    # it is counted among the flat colors, not among the toned roofs
    assert qa["roofs_flat_roofs"] == 2 and qa["roofs_toned_roofs"] == 1
    # whatever the share of the tones and the rise it takes in full: nothing of it reaches a roof without tiers,
    # and the QA says the two numbers the build used
    for share, full in ((0.0, 2.5), (0.1, 2.5), (0.5, 2.5), (1 / 6, 1.0), (1 / 6, 4.0)):
        monkeypatch.setattr(build_scene, "ROOF_TONE_SHARE", share)
        monkeypatch.setattr(build_scene, "ROOF_TONE_FULL_RISE_M", full)
        again, qa = build_scene.roof_parts({"wall_tint": tint, "roof_tier_sides": "photo"}, state, rgb, grid)
        assert [p for p in again if p["id"].startswith(f"s{NEW_SHOP}-")] == shop
        assert qa["roofs_tone_share"] == share and qa["roofs_tone_full_rise_m"] == full
        # ... while the house beside it follows both: its porch roof rises one meter
        porch_ridge = next(p for p in again if p["id"] == f"s{NEW_HOUSE}-11")["roof_rgb"]
        assert porch_ridge == [min(int(v * (1.0 + share * min(1.0, 1.0 / full)) + 0.5), 255) for v in typical]


def test_buildings_that_wear_the_photo_are_what_they_were_whatever_new_roofs_wear(monkeypatch):
    # A building the photo shows has no part in the tones: its scene items are the same to the byte beside new
    # buildings, beside none, and whatever the share of the tones is
    import json

    grid = _grid()
    rgb = _photo(grid)
    cfg = {"wall_tint": {"max_height_m": 20, "color": [150, 82, 62], "mix": 0.55}, "roof_tier_sides": "photo"}

    def worn(state):
        parts, _ = build_scene.roof_parts(cfg, state, rgb, grid)
        return json.dumps([p for p in build_scene.colored(parts, ground=None, cfg=cfg)
                           if p["id"].rsplit("-", 1)[0] in ("291770230", "s448949774")], sort_keys=True)

    alone = worn(_state(grid))
    assert len(json.loads(alone)) == 7 and "roof_rgb" not in alone
    assert worn(_new_buildings(grid)) == alone
    for share in (0.0, 0.125, 0.5):
        monkeypatch.setattr(build_scene, "ROOF_TONE_SHARE", share)
        assert worn(_new_buildings(grid)) == alone
    # with facade records as well (the walls then come from the records, the tiers from the photo as before)
    state, new = _state(grid, _records()), _new_buildings(grid)
    new["recs"] = [*_records(), _records()[0], _records()[1]]
    parts_alone, _ = build_scene.roof_parts(cfg, state, rgb, grid)
    parts_beside, _ = build_scene.roof_parts(cfg, new, rgb, grid)
    assert json.dumps(parts_beside[:7], sort_keys=True) == json.dumps(parts_alone, sort_keys=True)
    # a new building with records: walls from its record, tops and roof sides in the tones
    house = parts_beside[7:19]
    typical = house[8]["roof_rgb"]  # what its flat wing wears
    assert house[0]["facade"]["w"] == [150, 60, 50] and house[0]["roof_rgb"] == _toned(typical, -1)
    assert house[5]["roof_rgb"] == _toned(typical, +1) and "facade" not in house[5]


FACADE = {"s": 5, "w": [150, 60, 50], "g": [52, 60, 70], "f": 3.0, "p": 2.6, "b": 6, "d": [1.0, 0.0, 0.0, 0.0]}


def _records():
    """Facade records for _state's two buildings, with what pixelmedia.facade_attrs fits a building's parts by:
    a two-story house with a porch whose wall stands 6 m, and a plain shed."""
    house = {"facade": dict(FACADE), "color": [150, 60, 50], "wall_m": 6.0, "stories": 2, "stories_kind": "house",
             "stories_source": "height", "style": "detached", "use": "house"}
    shed = {"facade": {**FACADE, "s": 0, "b": 0}, "color": [90, 90, 90], "wall_m": 3.0, "stories": 1,
            "stories_kind": "outbuilding", "stories_source": "height", "style": "plain", "use": "outbuilding"}
    return [house, shed]


def test_roof_parts_carry_the_facade_on_walls_and_none_on_roof_tiers():
    grid = _grid()
    rgb = _photo(grid)
    facade = dict(FACADE)
    parts, _ = build_scene.roof_parts({"wall_tint": {"max_height_m": 20, "color": [150, 82, 62], "mix": 0.55}},
                                      _state(grid, _records()), rgb, grid)
    body, tier1, tier2, gable, block, shed, shed_roof = parts
    assert body["facade"] == facade and block["facade"] == facade and body["fixed_color"] == [150, 60, 50]
    # the gable slab: the wall color without the window grid and the bands
    assert gable["facade"]["w"] == [150, 60, 50] and gable["facade"]["s"] == 0 and gable["facade"]["b"] == 0
    assert "d" not in gable["facade"] and gable["fixed_color"] == [150, 60, 50]
    assert "facade" not in tier1 and "facade" not in tier2 and "facade" not in shed_roof
    assert shed["facade"]["s"] == 0 and shed["fixed_color"] == [90, 90, 90]
    # the renderer could draw every one of them
    from pixelmedia import preview

    preview.check_items(build_scene.colored(parts, ground=None, cfg={}), [])


def test_a_buildings_parts_are_fitted_to_its_record_in_one_call_with_the_areas_parameters(monkeypatch):
    # C4: facade_attrs.building_fields(rec, parts, params(cfg)) once per building, in place of scene_fields(rec,
    # kind) per part: only that call knows a part's size, its place among the building's parts and the area's
    # settings, so only through it do the low-wall rows, the plain small blocks and the two floor heights act
    from pixelmedia import facade_attrs

    grid = _grid()
    rgb = _photo(grid)
    recs = _records()
    state = _state(grid, recs)
    cfg = {"facade_attrs": {"eave_offset_m": 0.5, "house_window_wall_m": 1.9}}
    asked = []
    real = facade_attrs.building_fields

    def building_fields(rec, parts, p):
        asked.append((rec, parts, p))
        return real(rec, parts, p)

    def scene_fields(rec, kind="body", **size):  # building_fields itself fits each part through it
        assert size and "p" in size, "no part is fitted without its size and the area's parameters"
        return fit(rec, kind, **size)

    fit = facade_attrs.scene_fields
    monkeypatch.setattr(facade_attrs, "building_fields", building_fields)
    monkeypatch.setattr(facade_attrs, "scene_fields", scene_fields)
    build_scene.roof_parts(cfg, state, rgb, grid)
    buildings = state["built"]["buildings"]
    assert len(asked) == 2 and [a[0] for a in asked] == recs and [a[1] for a in asked] == [b["parts"] for b in buildings]
    assert all(a[2] == facade_attrs.params(cfg) for a in asked) and asked[0][2]["house_window_wall_m"] == 1.9
    # What the parameters do reaches the scene. A low wing of the house, 2.1 m at the wall the camera sees: with
    # the area's "house_window_wall_m" it carries one row of windows on a floor as high as itself and no porch
    # band; with the defaults it is a blank wall (as every part was while the fields were asked part by part)
    wing = {"polys": [[_rect(grid, 300, 100, 330, 140)]], "h": 2.1, "z0": 0.0, "kind": "body", "segment": 2}
    state = _state(grid, recs)
    state["built"]["buildings"][0]["parts"].append(wing)
    low = build_scene.roof_parts(cfg, state, rgb, grid)[0][5]
    assert low["id"] == "291770230-5" and low["facade"]["s"] == 5 and low["facade"]["f"] == 2.1
    assert low["facade"]["b"] == 4 and "d" not in low["facade"]
    plain = build_scene.roof_parts({}, state, rgb, grid)[0][5]
    assert plain["facade"]["s"] == 0 and plain["facade"]["b"] == 0
    # a block under the size of a room that is not its building's largest part is plain (a stair head, a
    # steeple's stem); the same block was a windowed tower while each part was given the record as it is
    small = {"polys": [[_rect(grid, 200, 120, 210, 130)]], "h": 9.0, "z0": 0.0, "kind": "block", "segment": 3}
    state = _state(grid, recs)
    state["built"]["buildings"][0]["parts"].append(small)
    assert build_scene.roof_parts(cfg, state, rgb, grid)[0][5]["facade"]["s"] == 0


def test_the_prisms_of_a_spire_say_their_kind_in_the_scene_and_its_tower_wears_the_facade():
    # C3, C4: a reviewed spire's tapering prisms are parts of kind "spire": plain walls, and the scene item says
    # "kind": "spire" (pixelmedia.qa_scan stacks a steeple by it). The tower under it is a block from the
    # ground like any tower and wears the church's facade. No other part says its kind: scenes without a
    # reviewed spire hold the keys they always held
    from pixelmedia import preview, qa_scan

    grid = _grid()
    rgb = _photo(grid)
    state = _state(grid, _records())
    church = state["built"]["buildings"][0]
    tower = {"polys": [[_rect(grid, 120, 120, 160, 160)]], "h": 20.0, "z0": 0.0, "kind": "block", "segment": 0}
    spire = [{"polys": [[_rect(grid, 130 + 3 * k, 130 + 3 * k, 150 - 3 * k, 150 - 3 * k)]], "h": 24.0 + 4.0 * k,
              "z0": 20.0 + 4.0 * k, "kind": "spire", "segment": 0} for k in range(3)]  # 21, 10 and 3 m2
    church["parts"] += [tower, *spire]
    church["top_m"] = 32.0
    parts, _ = build_scene.roof_parts({}, state, rgb, grid)
    assert [p.get("kind") for p in parts] == [None] * 6 + ["spire"] * 3 + [None] * 2
    assert parts[5]["facade"]["s"] == 5 and "kind" not in parts[5]  # the tower: 84 m2 from the ground, windows
    assert all(p["facade"]["s"] == 0 and p["facade"]["b"] == 0 and "d" not in p["facade"] for p in parts[6:9])
    assert [p["id"] for p in parts[5:9]] == [f"291770230-{k}" for k in range(5, 9)]  # their building's own ids
    scene = build_scene.colored(parts, ground=None, cfg={})
    assert [b.get("kind") for b in scene] == [p.get("kind") for p in parts]
    assert set(scene[6]) == {"id", "h", "color", "polys", "facade", "z0", "kind"}
    assert set(scene[0]) == {"id", "h", "color", "polys", "facade"}
    preview.check_items(scene, [])
    # the scan takes the three prisms for one steeple, whatever the tower under it measures
    (needle,) = qa_scan.find_needles(scene, min_h_m=10, min_jump_m=5, max_m2=40, min_ratio=1)
    assert needle["id"] == "291770230-8" and needle["h_m"] == 32.0 and needle["neighbor_max_m"] == 20.0


def test_photo_mosaic_is_the_whole_photo_or_tiles_cut_from_it():
    import numpy as np

    grid = _grid(768, 512)  # three by two tiles
    rgb = np.random.default_rng(3).integers(0, 256, (512, 768, 3), dtype=np.uint8)
    image, origin, zoom = build_scene.photo_mosaic((rgb, grid))
    assert origin == (grid.x0, grid.y0) and zoom == Z and np.array_equal(np.asarray(image), rgb)
    tx, ty = grid.x0 // 256, grid.y0 // 256
    image, origin, _ = build_scene.photo_mosaic((rgb, grid), (tx + 1, tx + 2, ty, ty))
    assert origin == ((tx + 1) * 256, ty * 256) and np.array_equal(np.asarray(image), rgb[:256, 256:768])
    # tiles the photo does not reach are the fill color, as tiles never fetched are in build_mosaic
    image, origin, _ = build_scene.photo_mosaic((rgb, grid), (tx - 1, tx, ty + 1, ty + 2))
    out = np.asarray(image)
    assert out.shape == (512, 512, 3) and origin == ((tx - 1) * 256, (ty + 1) * 256)
    assert np.array_equal(out[:256, 256:], rgb[256:512, :256])
    assert (out[:, :256] == 128).all() and (out[256:] == 128).all()


def test_reviewed_points_drop_a_lidar_building_and_cap_a_part(tmp_path, monkeypatch):
    import json

    from pixelmedia import reviewed
    from pixelmedia.projection import local_frame

    grid = _grid()
    frame = local_frame(GRID_CFG)
    state = _state(grid)
    buildings = state["built"]["buildings"]
    excl, caps = tmp_path / "structure_exclusions.json", tmp_path / "part_caps.json"
    monkeypatch.setattr(reviewed, "STRUCTURE_EXCLUSIONS", excl)
    monkeypatch.setattr(reviewed, "PART_CAPS", caps)
    monkeypatch.setattr(reviewed, "HEIGHT_OVERRIDES", tmp_path / "height_overrides.json")
    monkeypatch.setattr(reviewed, "STADIUM_EXCLUSIONS", tmp_path / "stadium_exclusions.json")
    monkeypatch.setattr(reviewed, "PHOTO_OVERRIDES", tmp_path / "photo_overrides.json")
    cfg = {"name": "t_scene"}
    # no lists, or empty lists: the buildings as they are
    assert build_scene.reviewed_roofs(cfg, frame, buildings, log=lambda *_: None) == (buildings, {})
    excl.write_text(json.dumps({"entries": []}))
    caps.write_text(json.dumps({"entries": []}))
    assert build_scene.reviewed_roofs(cfg, frame, buildings, log=lambda *_: None) == (buildings, {})

    def lonlat(c, r):
        e, n = grid.px_to_local(c, r)
        lon, lat = frame.to_wgs84(float(e), float(n))
        return [float(lon), float(lat)]

    # a point on the building without a footprint, and one on the footprint house (which an exclusion never drops)
    excl.write_text(json.dumps({"entries": [{"id": "hedge", "lonlat": lonlat(450, 300)},
                                            {"id": "house", "lonlat": lonlat(200, 150)}]}))
    kept, qa = build_scene.reviewed_roofs(cfg, frame, buildings, log=lambda *_: None)
    assert [b["id"] for b in kept] == [291770230] and qa == {"roofs_dropped_reviewed": {"hedge": [448949774]}}
    # a cap at the house's tower: the 9 m block is cut down to 6.2 m, a tier that starts above the cap goes,
    # a tier that starts under it is cut, parts under the cap and parts out of reach stay
    excl.write_text(json.dumps({"entries": []}))
    caps.write_text(json.dumps({"entries": [
        {"id": "tower", "area": "t_scene", "lonlat": lonlat(290, 190), "radius_m": 3.0, "max_m": 6.2},
        {"id": "elsewhere", "area": "another_map", "lonlat": lonlat(450, 300), "radius_m": 50.0, "max_m": 1.0}]}))
    kept, qa = build_scene.reviewed_roofs(cfg, frame, buildings, log=lambda *_: None)
    house, shed = kept
    assert shed is buildings[1]  # another map's entry does nothing here
    kinds = [(p["kind"], p["h"]) for p in house["parts"]]
    # tier1 reaches to pixel (290, 190), within 3 m of the point: cut to 6.2; tier2 and the gable are out of reach
    assert kinds == [("body", 6.0), ("roof", 6.2), ("roof", 7.0), ("gable", 6.5), ("block", 6.2)]
    assert house["top_m"] == 7.0 and qa == {"roofs_parts_capped_reviewed": {"tower": 2}}
    assert buildings[0]["parts"][4]["h"] == 9.0  # the input is not changed


def test_a_height_override_caps_a_roofs_building_and_a_stadium_exclusion_is_refused(tmp_path, monkeypatch):
    # The two older lists were read only by the footprint loader, which the roofs path never calls: an entry did
    # nothing and said nothing. A height override in meters is now a cap on that footprint's parts
    import json

    from pixelmedia import reviewed
    from pixelmedia.projection import local_frame

    grid = _grid()
    frame = local_frame(GRID_CFG)
    buildings = _state(grid)["built"]["buildings"]
    lists = {}
    for name in ("STRUCTURE_EXCLUSIONS", "PART_CAPS", "HEIGHT_OVERRIDES", "STADIUM_EXCLUSIONS", "PHOTO_OVERRIDES"):
        lists[name] = tmp_path / f"{name.lower()}.json"
        monkeypatch.setattr(reviewed, name, lists[name])
    cfg = {"name": "t_scene"}
    said = []

    def entries(name, *rows):
        lists[name].write_text(json.dumps({"entries": [{"reason": "t", "source": "t", "reviewed": "2026-11-24", **row}
                                                       for row in rows]}))

    entries("HEIGHT_OVERRIDES", {"id": 291770230, "mode": "meters", "meters": 6.2})
    kept, qa = build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    house, shed = kept
    # the body (6 m) stays; the first tier and the gable slab (6.0 to 6.5) and the block (0 to 9) are cut down
    # to 6.2; the second tier starts above it (6.5) and is left out
    assert [(p["kind"], p["h"]) for p in house["parts"]] == [("body", 6.0), ("roof", 6.2), ("gable", 6.2), ("block", 6.2)]
    assert house["top_m"] == 6.2 and house["eave_m"] == 6.0 and shed is buildings[1]
    assert qa == {"roofs_height_capped_reviewed": {"291770230": {"from_m": 7.0, "to_m": 6.2, "parts_cut": 3,
                                                                  "parts_left_out": 1}}}
    assert any("291770230" in line and "6.2" in line for line in said)
    assert buildings[0]["top_m"] == 7.0 and len(buildings[0]["parts"]) == 5  # the input is not changed
    # a cap under the eaves lowers them too (storeys are counted on the eaves)
    entries("HEIGHT_OVERRIDES", {"id": 291770230, "mode": "meters", "meters": 4.0})
    house = build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)[0][0]
    assert [(p["kind"], p["h"]) for p in house["parts"]] == [("body", 4.0), ("block", 4.0)]
    assert house["top_m"] == 4.0 and house["eave_m"] == 4.0
    # a part that starts exactly at the cap is left out, not kept as a prism without height (R-build-11, the
    # review's mutant R03): the second tier starts at 6.5 m
    entries("HEIGHT_OVERRIDES", {"id": 291770230, "mode": "meters", "meters": 6.5})
    (house, _), qa = build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    assert [(p["kind"], p["h"], p.get("z0")) for p in house["parts"]] == [
        ("body", 6.0, 0.0), ("roof", 6.5, 6.0), ("gable", 6.5, 6.0), ("block", 6.5, 0.0)]
    assert all(p["h"] > (p.get("z0") or 0.0) for p in house["parts"])
    assert qa["roofs_height_capped_reviewed"]["291770230"] == {"from_m": 7.0, "to_m": 6.5, "parts_cut": 1,
                                                                "parts_left_out": 1}
    # a cap above the building changes nothing; an entry for a footprint that is no building here says so
    del said[:]
    entries("HEIGHT_OVERRIDES", {"id": 291770230, "mode": "meters", "meters": 30.0},
            {"id": 838489897, "mode": "meters", "meters": 5.0})
    kept, qa = build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    assert kept == buildings and qa == {"roofs_height_overrides_unused": ["838489897"]}
    assert any("838489897" in line for line in said)
    # an override never touches a building the LiDAR found alone, whatever its id
    entries("HEIGHT_OVERRIDES", {"id": 448949774, "mode": "meters", "meters": 1.0})
    kept, qa = build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    assert kept == buildings and qa == {"roofs_height_overrides_unused": ["448949774"]}
    # what cannot be honoured stops the build: a neighbour's height (the roofs module measures every building),
    # a height that is none, and any stadium exclusion (no stand terraces are drawn here)
    entries("HEIGHT_OVERRIDES", {"id": 291770230, "mode": "neighbor"})
    with pytest.raises(ValueError, match="291770230.*neighbor.*meters"):
        build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    entries("HEIGHT_OVERRIDES", {"id": 291770230, "mode": "meters", "meters": 0})
    with pytest.raises(ValueError, match="291770230.*meters"):
        build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    entries("HEIGHT_OVERRIDES")
    entries("STADIUM_EXCLUSIONS", {"id": 291770230})
    with pytest.raises(ValueError, match="stadium_exclusions.*291770230"):
        build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    # every list reviewed_roofs reads is part of the buildings' key: these four and the photo overrides
    assert set(build_scene.reviewed_roofs_files()) == set(lists.values())


def test_woods_canopies_keep_clear_of_the_roofs_buildings_without_lidar_trees(monkeypatch):
    # "building_shapes": "roofs" without "trees": "lidar": the build hands over the buildings' plans and no
    # scene buildings, and the woods canopies were placed as if no building stood
    from shapely.geometry import MultiPolygon, Polygon

    seen = {}
    monkeypatch.setattr(build_scene, "load_trees", lambda cfg, frame: [[1.0, 2.0, 2.5]])

    def woods(cfg, frame, buildings, trees):
        seen["buildings"] = buildings
        return trees

    monkeypatch.setattr(build_scene, "woods_trees", woods)
    house = Polygon([(0, 0), (10, 0), (10, 8), (0, 8)], [[(2, 2), (4, 2), (4, 4), (2, 4)]])
    pair = MultiPolygon([Polygon([(20, 0), (25, 0), (25, 4)]), Polygon([(30, 0), (35, 0), (35, 4)])])
    trees, qa = build_scene.scene_trees({"name": "t", "woods_trees": True}, None, [], plans=[house, pair], upstream="k")
    assert trees == [[1.0, 2.0, 2.5]] and qa == {}
    polys = [b["polys"] for b in seen["buildings"]]
    assert len(polys) == 2 and len(polys[0]) == 1 and len(polys[0][0]) == 2 and len(polys[1]) == 2
    assert Polygon(polys[0][0][0], polys[0][0][1:]).equals(house)
    assert Polygon(polys[1][1][0]).equals(pair.geoms[1])
    # scene buildings, when there are any, are what the canopies keep clear of, as before
    build_scene.scene_trees({"name": "t"}, None, ["b"], plans=[house])
    assert seen["buildings"] == ["b"]


def test_trees_without_the_lidar_key_are_the_inventory_and_the_woods(monkeypatch):
    seen = {}
    monkeypatch.setattr(build_scene, "load_trees", lambda cfg, frame: [[1.0, 2.0, 2.5]])

    def woods(cfg, frame, buildings, trees):
        seen["args"] = (buildings, trees)
        return trees + [[5.0, 6.0, 4.0]]

    monkeypatch.setattr(build_scene, "woods_trees", woods)
    trees, qa = build_scene.scene_trees({"name": "t"}, None, ["b"])
    assert trees == [[1.0, 2.0, 2.5], [5.0, 6.0, 4.0]] and qa == {} and seen["args"] == (["b"], [[1.0, 2.0, 2.5]])


def test_lidar_trees_are_computed_once_and_then_read_from_the_cache(tmp_path, monkeypatch):
    from pixelmedia import trees as lidar_trees

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    calls = []

    def area_trees(cfg, buildings=None):
        calls.append(buildings)
        return [[1.5, -2.25, 3.0], [4.0, 5.0, 6.5]], {"trees": 2, "confirmed": 1}

    monkeypatch.setattr(lidar_trees, "area_trees", area_trees)
    cfg = {"name": "t", "trees": "lidar"}
    first, qa = build_scene.scene_trees(cfg, None, [], plans=["plan"], upstream="k1", log=lambda *_: None)
    again, qa2 = build_scene.scene_trees(cfg, None, [], plans=["plan"], upstream="k1", log=lambda *_: None)
    assert first == again == [[1.5, -2.25, 3.0], [4.0, 5.0, 6.5]] and calls == [["plan"]]
    assert qa["trees_lidar"]["trees"] == 2 and qa2["trees_lidar"]["confirmed"] == 1 and qa["trees"] == "lidar"
    # other buildings, or other settings: found again
    build_scene.scene_trees(cfg, None, [], plans=["plan"], upstream="k2", log=lambda *_: None)
    build_scene.scene_trees({**cfg, "trees_lidar": {"fill_radius_m": 3.0}}, None, [], plans=["plan"], upstream="k2",
                            log=lambda *_: None)
    assert len(calls) == 3


def test_media_scene_parts_are_single_polygons_with_their_own_ids():
    # The scene the build left on this machine (data/processed is not in git): every prism its own building
    import json
    import re

    scene_path = REPO_ROOT / "data" / "processed" / "media_borough_scene.json"
    qa_path = REPO_ROOT / "data" / "processed" / "media_borough_qa.json"
    if not scene_path.exists() or not qa_path.exists():
        pytest.skip("Media's scene is not built on this machine")
    qa = json.loads(qa_path.read_text())
    if qa.get("building_shapes") != "roofs":
        pytest.skip("Media's scene was not shaped by pixelmedia.roofs")
    if "roofs_base_from" not in qa:
        pytest.skip("Media's scene was built before the reviewed shapes and the facades per building were wired")
    scene = json.loads(scene_path.read_text())
    buildings = scene["buildings"]
    ids = [b["id"] for b in buildings]
    assert len(set(ids)) == len(ids) > 10_000
    assert all(re.fullmatch(r"s?\d{9}-\d+", str(i)) for i in ids)
    assert all(len(b["polys"]) == 1 and b["h"] > b.get("z0", 0.0) for b in buildings)
    # a building flagged as newer than the photo wears a flat roof color on every part, any other the photo
    flat = {str(b["id"]).rsplit("-", 1)[0] for b in buildings if "roof_rgb" in b}
    assert all(("roof_rgb" in b) == (str(b["id"]).rsplit("-", 1)[0] in flat) for b in buildings)
    assert len(flat) == qa["roofs_flat_roofs"] == qa["roofs_new_since_photo"]
    # only the prisms of a reviewed spire say what kind of part they are, and they carry plain walls
    spires = [b for b in buildings if "kind" in b]
    assert all(b["kind"] == "spire" and b["facade"]["s"] == 0 for b in spires)
    assert len(spires) == qa["roofs_parts_by_kind"].get("spire", 0)
    # roof tiers alone may have their sides drawn as roof: no part with a facade has
    assert all(b.get("sides") in (None, "roof") for b in buildings)
    assert not any("sides" in b and "facade" in b for b in buildings)
    # the prisms are counted as "scene_parts" (a scene built before Nov. 24's fix round: as "buildings_in_scene")
    assert qa.get("scene_parts", qa["buildings_in_scene"]) == len(buildings) and qa["frames"] == len(scene["frames"])
    if "scene_parts" in qa:
        assert qa["buildings_in_scene"] == len({str(b["id"]).rsplit("-", 1)[0] for b in buildings})
    assert qa["trees_in_scene"] == len(scene["trees"])
    if qa.get("trees") == "lidar":
        assert len(scene["trees"]) > 10_000  # every tree from the canopy: street and yard trees, not only woods


def _medias_scene(folder):
    """(scene, QA) of a build of Media in `folder`, or None when one of the two files is not there."""
    import json

    scene_path, qa_path = folder / "media_borough_scene.json", folder / "media_borough_qa.json"
    if not scene_path.exists() or not qa_path.exists():
        return None
    return json.loads(scene_path.read_text()), json.loads(qa_path.read_text())


def test_medias_new_roofs_wear_tones_by_height_and_its_flat_ones_one_color():
    # The scene the build left on this machine: of the buildings newer than the photo, those whose roof is
    # built of tiers wear the typical color in tones that swing by the roof's rise, the others that color alone
    from pixelmedia import roofs

    built = _medias_scene(REPO_ROOT / "data" / "processed")
    if built is None:
        pytest.skip("Media's scene is not built on this machine")
    scene, qa = built
    if "roofs_tone_full_rise_m" not in qa:
        pytest.skip("Media's scene was built before the tones of the roofs newer than the photo followed the roof's rise")
    typical, share, full = qa["roofs_typical_roof_rgb"], qa["roofs_tone_share"], qa["roofs_tone_full_rise_m"]
    assert (share, full) == (build_scene.ROOF_TONE_SHARE, build_scene.ROOF_TONE_FULL_RISE_M)
    new = {}
    for b in scene["buildings"]:
        if "roof_rgb" in b:
            new.setdefault(str(b["id"]).rsplit("-", 1)[0], []).append(b)
    assert len(new) == qa["roofs_flat_roofs"]
    toned, lightest, darkest = 0, [], []
    for items in new.values():
        tiers = [b for b in items if b.get("sides") == "roof"]
        if not tiers:  # a flat roof: one color, the typical one
            assert all(b["roof_rgb"] == typical for b in items)
            continue
        toned += 1
        # No roof swings further than its rise allows. The scene does not say which tiers make one roof, but none
        # of a building's roofs rises more than its tiers span together, from the lowest foot to the highest top
        span = max(b["h"] for b in tiers) - min(b.get("z0", 0.0) for b in tiers)
        low, high = _toned(typical, -1, rise=span), _toned(typical, +1, rise=span)
        assert all(lo <= v <= hi for b in items for v, lo, hi in zip(b["roof_rgb"], low, high))
        # the highest tier lies at its roof's ridge: at least as light as a roof that rises no more than that one
        # tier, and something of the roof lies darker than the typical color
        top = max(tiers, key=lambda b: b["h"])
        assert all(v >= lo for v, lo in zip(top["roof_rgb"], _toned(typical, +1, rise=top["h"] - top.get("z0", 0.0))))
        assert min(sum(b["roof_rgb"]) for b in items) < sum(typical) < sum(top["roof_rgb"])
        lightest.append(max(sum(b["roof_rgb"]) for b in items))
        darkest.append(min(sum(b["roof_rgb"]) for b in items))
        # a tier's own color is the riser color of the tone its top and sides wear
        assert all(b["color"] == roofs.riser_color(b["roof_rgb"]) for b in tiers)
    assert toned == qa["roofs_toned_roofs"] > 0
    # Media has house roofs that rise the full rise or more: they wear the whole share, eaves to ridge ...
    assert max(lightest) == sum(_toned(typical, +1)) and min(darkest) == sum(_toned(typical, -1))
    # ... and low roofs (lean-tos, porches) that wear less of it
    assert min(lightest) < max(lightest) and max(darkest) > min(darkest)


def test_medias_scene_and_qa_files_are_kept_out_of_git():
    # The scene is the footprint file's outlines (OpenStreetMap, Microsoft, DVRPC), moved and trimmed, with facade
    # fields worked out from OpenStreetMap tags among others: it stays out of git for the reason the footprint
    # file does. One command rebuilds both files, and the QA file differs from build to build
    import shutil
    import subprocess

    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    # ... and so does the file of the open water the build confirmed (derived data, written anew by every build)
    paths = ["data/processed/media_borough_scene.json", "data/processed/media_borough_qa.json",
             "data/processed/media_borough_water_bodies.geojson"]
    asked = subprocess.run(["git", "check-ignore", *paths], cwd=REPO_ROOT, capture_output=True, text=True)
    assert asked.stdout.split() == paths
    # the scenes of the map this pipeline was first built for stay tracked, as they were
    other = subprocess.run(["git", "check-ignore", "data/processed/oldcity_scene.json"], cwd=REPO_ROOT,
                           capture_output=True, text=True)
    assert other.stdout.strip() == ""
    # R-build-08: what a killed build leaves beside its outputs (.<name>.<pid>.part: written_beside) is those
    # very files under another name: the scene kept out of git for its licence, a photo cache of 380 MB
    left = [f"data/processed/.media_borough_{name}.123.part" for name in (
        "scene.json", "qa.json", "ground.jpg", "cache_photo_lawns.npz", "tiles.json")]
    left += ["data/processed/.oldcity_scene.json.123.part", "data/processed/media_borough/tiles/.t_00_01.json.123.part",
             "data/processed/media_borough/tiles/.t_00_01_ground.jpg.123.part"]
    asked = subprocess.run(["git", "check-ignore", *left], cwd=REPO_ROOT, capture_output=True, text=True)
    assert asked.stdout.split() == left


def test_the_ground_texture_is_kept_only_for_the_photo_it_was_written_for(tmp_path, monkeypatch):
    import json

    import numpy as np

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    cfg = {"name": "t", "ground_filter": {"median_px": 5}, "lawn_correct": "landcover"}
    key = build_scene.ground_key(cfg, "photo-1")
    assert key is not None and key == build_scene.ground_key(cfg, "photo-1")
    assert key != build_scene.ground_key(cfg, "photo-2")  # another photo
    # ... by its name (the key of the last photo step) and by its pixels as they are handed over (R-build-02):
    # a photo changed between the photo steps and the texture (a paint wired there) is another photo
    grid = _grid()
    rgb = _photo(grid)
    handed = build_scene.ground_key(cfg, "photo-1", (rgb, grid))
    assert handed is not None and handed != key and handed == build_scene.ground_key(cfg, "photo-1", (rgb.copy(), grid))
    painted = rgb.copy()
    painted[10, 10] = (1, 2, 3)
    assert build_scene.ground_key(cfg, "photo-1", (painted, grid)) != handed
    assert key != build_scene.ground_key({**cfg, "ground_filter": {"median_px": 3}}, "photo-1")  # another filter
    # no photo steps, or something that repaints the texture after them: never kept
    assert build_scene.ground_key(cfg, None) is None
    assert build_scene.ground_key({**cfg, "lawn_correct": True}, "photo-1") is None
    assert build_scene.ground_key({**cfg, "bridge_shadows": True}, "photo-1") is None
    assert build_scene.ground_key({**cfg, "bridge_structures": True}, "photo-1") is None

    path = tmp_path / "t_ground.jpg"
    assert not build_scene.ground_is_current(cfg, key, path)  # no file yet
    path.write_bytes(b"texture")
    assert not build_scene.ground_is_current(cfg, key, path)  # a file nobody recorded
    build_scene.cache_write(cfg, "ground", key, texture=np.array(json.dumps(build_scene._file_key(path))))
    assert build_scene.ground_is_current(cfg, key, path)
    assert not build_scene.ground_is_current(cfg, build_scene.ground_key(cfg, "photo-2"), path)
    assert not build_scene.ground_is_current(cfg, None, path)
    path.write_bytes(b"another texture")  # replaced by hand: no longer the file of the record
    assert not build_scene.ground_is_current(cfg, key, path)
    path.write_bytes(b"TEXTURE")  # also with the size it had
    assert not build_scene.ground_is_current(cfg, key, path)
    path.write_bytes(b"texture")  # the same bytes again, written later (a copy put back): the file of the record
    assert build_scene.ground_is_current(cfg, key, path)
    # a record that cannot be read is no record
    (tmp_path / "t_cache_ground.npz").write_bytes(b"not an archive")
    assert not build_scene.ground_is_current(cfg, key, path)


def test_roof_tier_sides_are_marked_on_every_roof_tier_when_the_config_asks():
    grid = _grid()
    rgb = _photo(grid)
    # default: nothing new in the scene (render.js lights the sides as it always did)
    lit, _ = build_scene.roof_parts({}, _state(grid), rgb, grid)
    assert all("sides" not in p for p in lit)
    assert build_scene.roof_parts({"roof_tier_sides": "lit"}, _state(grid), rgb, grid)[0] == lit
    photo, _ = build_scene.roof_parts({"roof_tier_sides": "photo"}, _state(grid), rgb, grid)
    body, tier1, tier2, gable, block, shed, shed_roof = photo
    # the tiers of the footprint house, whose roof the photo shows: sides as roof; walls and gable slabs never
    assert tier1["sides"] == "roof" and tier2["sides"] == "roof"
    assert all("sides" not in p for p in (body, gable, block, shed))
    assert shed_roof["sides"] == "roof" and "roof_rgb" not in shed_roof  # in the photo: it wears the photo too
    # nothing else differs between the two settings
    assert [{k: v for k, v in p.items() if k != "sides"} for p in photo] == lit
    # a tier with a flat roof color (a building newer than the photo) too: its sides are drawn unlit in that
    # color, like its top. Lit like walls, every such roof was striped tier by tier (518 prisms on 122
    # buildings of Media, when every building the LiDAR found alone had a flat color)
    newer = _state(grid)
    newer["built"]["buildings"][1]["flags"]["new_since_photo"] = True
    flat_tier = build_scene.roof_parts({"roof_tier_sides": "photo"}, newer, rgb, grid)[0][6]
    assert flat_tier["sides"] == "roof" and "roof_rgb" in flat_tier
    scene = build_scene.colored(photo, ground=None, cfg={})
    assert [b.get("sides") for b in scene] == [None, "roof", "roof", None, None, None, "roof"]
    assert all("sides" not in b for b in build_scene.colored(lit, ground=None, cfg={}))
    with pytest.raises(ValueError, match="roof_tier_sides"):
        build_scene.roof_parts({"roof_tier_sides": "textured"}, _state(grid), rgb, grid)


def test_lidar_voids_are_ponds_not_roofs_wall_strips_or_specks(monkeypatch):
    import numpy as np
    from shapely.geometry import Point, box

    from pixelmedia import lidar

    res, origin = 0.5, (-50.0, 40.0)  # 160 x 200 cells: 100 m east-west, 80 m north-south
    dsm = np.full((160, 200), 61.0, np.float32)

    def cells(e0, n0, e1, n1):
        return (slice(int((origin[1] - n1) / res), int((origin[1] - n0) / res)),
                slice(int((e0 - origin[0]) / res), int((e1 - origin[0]) / res)))

    dsm[cells(-40, 10, -28, 20)] = np.nan       # a pond, 12 x 10 m
    dsm[cells(-35, 14, -34.5, 14.5)] = 62.0     # one return from the middle of it (a leaf)
    dsm[cells(-10, -30, 20, -29)] = np.nan      # the blind strip along a wall: 30 m long, 1 m wide
    dsm[cells(10, 10, 22, 22)] = np.nan         # a dark roof that swallowed the pulse...
    roof = box(10, 10, 22, 22)                  # ...under a building's plan
    dsm[cells(30, -10, 33, -7)] = np.nan        # 9 m2: a trampoline, a car's glass
    dsm[cells(-45, -35, -39, -30)] = np.nan     # a garden pool, 6 x 5 m
    monkeypatch.setattr(lidar, "load_layers", lambda cfg, members=None: {"dsm": dsm, "origin": origin, "res": res})
    mask, polygons = build_scene.lidar_voids({"name": "t"}, [roof], min_m2=20.0)
    assert mask.shape == dsm.shape and mask.dtype == bool
    assert sorted(round(p.area) for p in polygons) == [30, 120]
    pond = max(polygons, key=lambda p: p.area)
    assert pond.contains(Point(-34.75, 14.25)), "the single return inside the pond is closed over"
    assert pond.bounds == pytest.approx((-40, 10, -28, 20))
    assert not any(p.intersects(roof) for p in polygons) and not mask[cells(10, 10, 22, 22)].any()
    assert not mask[cells(-10, -30, 20, -29)].any() and not mask[cells(30, -10, 33, -7)].any()
    assert mask[cells(-45, -35, -39, -30)].all() and int(mask.sum()) == (120 + 30) * 4
    # a larger minimum drops the garden pool; with no minimum width the wall's strip would count as water
    assert [round(p.area) for p in build_scene.lidar_voids({"name": "t"}, [roof], min_m2=50.0)[1]] == [120]
    assert sorted(round(p.area) for p in build_scene.lidar_voids({"name": "t"}, [roof], 20.0, min_width_m=0.0)[1]) == \
        [30, 30, 120]
    # without the buildings the dark roof would be a pond
    assert sorted(round(p.area) for p in build_scene.lidar_voids({"name": "t"}, [], 20.0)[1]) == [30, 120, 144]


# ---------------------------------------------------------------- the photo steps as a chain (area_photo)

PHOTO_CFG = {**GRID_CFG, "name": "t_photo_chain", "imagery": {"service": "TEST_2021"}}


class _Calls(list):
    """The stand-ins' calls, in order. seen: what each call was handed, by the call's name (the last time it
    was made); grid: the area's photo grid; fills: the reviewed list of ground fills the build reads."""

    seen, grid, fills = None, None, None


@pytest.fixture
def photo_chain(tmp_path, monkeypatch):
    """area_photo on a three-by-two-tile area with the photo modules replaced by cheap stand-ins that record
    their calls and leave a mark of their own on the photo. Returns the list of calls (a _Calls): its .seen
    holds what the stand-ins were handed. The stand-ins take exactly what the build passes: another argument
    fails until its stand-in is told what it must be. What the chain calls beside the photo modules (the LiDAR
    lattice, the water test, the strip balance, the ground fill, the water paint) is in tests/scene_stand_ins.py."""
    import json
    from types import SimpleNamespace

    import numpy as np

    import scene_stand_ins as stand
    from pixelmedia import imagery, lawns, phototone, shadows, sources
    from pixelmedia.photogrid import MosaicGrid
    from pixelmedia.projection import local_frame

    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path / "processed")
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    entry = {"tile_x_range": [152370, 152372], "tile_y_range": [198614, 198615]}
    (tmp_path / "MANIFEST.json").write_text(json.dumps({imagery.manifest_key(PHOTO_CFG): entry}))
    calls = _Calls()
    calls.seen = seen = {}
    calls.grid = area = MosaicGrid(Z, 152370 * 256, 198614 * 256, 768, 512, local_frame(PHOTO_CFG), tiles_dir=None)
    origin, res, lattice = stand.lattice(area)

    def true_ortho(cfg, rgb, grid, job):
        plans, new = job["plans"], job["new"]
        assert callable(job["log"]) and job["made"] == {}, "the first step: nothing has been made yet"
        calls.append(("true_ortho", len(plans), sum(new)))
        seen["true_ortho"] = {"eaves": job.get("eaves"), "tops": job.get("tops")}
        out = rgb.copy()
        out[..., 0] = (np.arange(rgb.shape[1]) % 200 + 20).astype(np.uint8)[None, :]  # 20..219 across: a picture
        made = stand.made_by_true_ortho(area)
        job["made"].update(made)  # what the real step makes for the steps after it
        return out, {"true_ortho": build_scene._brief_lean_model({"model": made["model"], "roofs_measured": 3})}

    def plan_labels(plans, at, shape, cell):  # the plans of this fixture are names, not shapes
        assert (tuple(at), cell, tuple(shape)) == (origin, res, lattice)
        return np.full(lattice, len(plans), np.int32)

    def correct(rgb, grid, cfg, *, lean, leave, log, suns, roofs, strips, relight_roofs, ndvi):
        assert callable(log) and isinstance(lean, float)
        calls.append(("shadows", lean, None if leave is None else int(np.asarray(leave).sum())))
        # the plans as labels on the LiDAR lattice, always; roofs are relit only when their pictures lie on them
        assert roofs.dtype == np.int32 and roofs.shape == lattice and relight_roofs is (lean == 0.0)
        assert strips is None or (strips.dtype == np.uint8 and strips.shape == lattice)
        assert ndvi is None or (ndvi.dtype == np.float32 and ndvi.shape == lattice)
        seen["shadows"] = {"suns": suns, "roofs": roofs.copy(), "strips": None if strips is None else strips.copy(),
                           "relight_roofs": relight_roofs, "ndvi": ndvi, "photo": rgb.copy(),
                           "leave": None if leave is None else np.asarray(leave).copy()}
        # the photo's own white before relighting, as the module measures it: the tone step's white point
        white = float(np.percentile(rgb[::4, ::4].max(axis=2), 99.99))
        used = stand.SUNS if suns is None else suns
        out = rgb.copy()
        out[0, 0] = 255  # relighting pushes something to white
        out[..., 1] = 60
        report = {"lean": lean, "white_level": white,
                  "suns": [{"azimuth": float(a), "elevation": float(e)} for a, e in used]}
        return SimpleNamespace(rgb=out, mask=np.zeros(grid.shape, np.uint8), report=report, model=None)

    def tone_photo(cfg, rgb, grid, classes, *, valid, in_place):
        white = cfg["photo_tone"].get("white_level") if isinstance(cfg["photo_tone"], dict) else None
        calls.append(("tone", white, classes.shape, bool(valid.all()), in_place))
        seen["tone"] = {"photo": rgb.copy()}
        rgb[..., 2] = 7
        return rgb, {"photo_tone": {"white_level": white}}

    def lawn_photo(cfg, rgb, grid, classes, *, buildings, water, valid, in_place, **over):
        assert in_place is True and classes.shape == grid.shape and bool(valid.all())
        # what the band brings, when the area has one: taken out of `over`, which is then the lawn settings alone
        given = {name: over.pop(name) for name in ("ndvi", "open_ground", "canopy_h", "lattice_origin", "lattice_res",
                                                    "filled", "keep") if name in over}
        seen["lawns"] = {**given, "water": list(water), "photo": rgb.copy()}
        calls.append(("lawns", len(buildings), len(list(water)), over))  # over: the lawn settings (asserted by tests)
        rgb[::2, ::2, 1] = 200
        return rgb, {"lawn_corrected_px": 5}

    def strip_suns(cfg, rgb, grid, job, roofs):  # the suns of the strips, found on the photo before it is relit
        calls.append(("suns",))
        seen["suns"] = {"photo": rgb.copy(), "roofs": None if roofs is None else roofs.copy()}
        return list(stand.SUNS)

    monkeypatch.setattr(build_scene, "_true_ortho_step", true_ortho)
    monkeypatch.setattr(build_scene, "strip_suns", strip_suns, raising=False)
    monkeypatch.setattr(shadows, "correct", correct)
    monkeypatch.setattr(shadows, "plan_labels", plan_labels)
    monkeypatch.setattr(phototone, "tone_photo", tone_photo)
    monkeypatch.setattr(phototone, "landcover_on_grid", lambda cfg, grid: np.zeros(grid.shape, np.uint8))
    monkeypatch.setattr(phototone, "tile_mask", lambda grid: np.ones(grid.shape, bool))
    monkeypatch.setattr(lawns, "lawn_photo", lawn_photo)
    calls.fills = stand.install(monkeypatch, area, seen, lambda name: calls.append((name,)), tmp_path / "lists")
    return calls


def _all_on(**more):
    return {**PHOTO_CFG, "true_ortho": True, "shadow_correct": True, "photo_tone": {"pavement": 138},
            "lawn_correct": "landcover", "lawn_landcover": {}, **more}


def _run(cfg, plans=("a", "b", "c"), new=(False, True, False), upstream="buildings-1", **more):
    return build_scene.area_photo(cfg, list(plans), list(new), upstream, log=lambda *_: None, **more)


def test_photo_steps_run_in_order_and_each_gets_what_the_one_before_made(photo_chain):
    rgb, grid, qa = _run(_all_on())
    assert [c[0] for c in photo_chain] == ["true_ortho", "shadows", "tone", "lawns"]
    assert photo_chain[0] == ("true_ortho", 3, 1)
    # after the true-ortho step a roof's picture lies on its roof: the shadow step is told so
    assert photo_chain[1] == ("shadows", 0.0, None)
    # the tone step's white point is the photo's own from before relighting (216: the brightest of every
    # fourth pixel of a picture that runs from 20 to 219), not the 255 that relighting left behind
    assert photo_chain[2][1] == pytest.approx(216.0) and photo_chain[2][2:] == ((512, 768), True, True)
    assert photo_chain[3] == ("lawns", 3, 0, {})
    assert rgb.shape == (grid.height, grid.width, 3) == (512, 768, 3)
    # every step's mark is on the photo
    assert rgb[5, 7, 0] == 27 and rgb[5, 7, 1] == 60 and rgb[4, 6, 1] == 200 and (rgb[..., 2] == 7).all()
    assert qa["true_ortho"]["model"] == {"strips": [{"a": 1.0}], "anchors": 2, "neighbours": None}  # long lists left out
    assert qa["shadows"]["lean"] == 0.0 and qa["lawn_corrected_px"] == 5 and qa["photo_tone"]["white_level"] == 216.0
    # ... which is the shadow step's own measure, on record with it
    assert qa["shadows_white_level_before"] == 216.0 == qa["shadows"]["white_level"]
    # nothing but the four steps ran: no fill, no balance, no paint without their switches
    assert not {"ground_fills", "strip_balance", "water_paint"} & {c[0] for c in photo_chain}
    assert qa["photo_steps"]["on"] == ["true_ortho", "shadows", "tone", "lawns"] and qa["photo_steps"]["from_cache"] == []
    assert set(qa["photo_steps"]["seconds"]) == {"true_ortho", "shadows", "tone", "lawns"}


def test_a_second_build_loads_the_last_photo_and_runs_nothing(photo_chain, tmp_path):
    import numpy as np

    first, _, qa1 = _run(_all_on())
    del photo_chain[:]
    again, _, qa2 = _run(_all_on())
    assert photo_chain == [] and np.array_equal(again, first)
    assert qa2["photo_steps"] == {"on": ["true_ortho", "shadows", "tone", "lawns"],
                                  "from_cache": ["true_ortho", "shadows", "tone", "lawns"], "seconds": {}}
    for key in ("true_ortho", "shadows", "photo_tone", "lawn_corrected_px", "photo_key"):
        assert qa2[key] == qa1[key]  # the last cache carries the record of every step before it
    cached = sorted(p.name for p in (tmp_path / "processed").iterdir())
    # the slow steps' photos are kept; the tone step's is not (it is recomputed in seconds)
    assert cached == ["t_photo_chain_cache_landcover_px.npz", "t_photo_chain_cache_photo_lawns.npz",
                      "t_photo_chain_cache_photo_shadows.npz", "t_photo_chain_cache_photo_true_ortho.npz"]
    # the earlier photos may be deleted: the second build needs only the last
    (tmp_path / "processed" / "t_photo_chain_cache_photo_true_ortho.npz").unlink()
    (tmp_path / "processed" / "t_photo_chain_cache_photo_shadows.npz").unlink()
    once_more, _, qa3 = _run(_all_on())
    assert photo_chain == [] and np.array_equal(once_more, first) and qa3["shadows"] == qa1["shadows"]


def test_a_changed_step_redoes_only_itself_and_what_follows(photo_chain, monkeypatch):
    import numpy as np

    first, _, _ = _run(_all_on())
    del photo_chain[:]
    _run(_all_on(lawn_landcover={"under_trees": False}))  # a lawn setting: the shadows' photo is the start
    assert [c[0] for c in photo_chain] == ["tone", "lawns"] and photo_chain[1][3] == {"under_trees": False}
    del photo_chain[:]
    _run(_all_on(photo_tone={"pavement": 150}))
    assert [c[0] for c in photo_chain] == ["tone", "lawns"]
    del photo_chain[:]
    _run(_all_on(shadows={"strength": 0.5}))
    assert [c[0] for c in photo_chain] == ["shadows", "tone", "lawns"]
    del photo_chain[:]
    _run(_all_on(), upstream="buildings-2")  # other buildings: roofs' pictures move elsewhere, everything follows
    assert [c[0] for c in photo_chain] == ["true_ortho", "shadows", "tone", "lawns"]
    del photo_chain[:]
    monkeypatch.setenv("PM_NO_CACHE", "1")
    again, _, _ = _run(_all_on(), upstream="buildings-2")
    assert [c[0] for c in photo_chain] == ["true_ortho", "shadows", "tone", "lawns"] and np.array_equal(again, first)


FROM_TRUE_ORTHO, FROM_SHADOWS, FROM_TONE = (["true_ortho", "shadows", "tone", "lawns"], ["shadows", "tone", "lawns"],
                                            ["tone", "lawns"])


@pytest.mark.parametrize("setting, value, again", [
    # the true-ortho step's settings
    ("true_ortho_options", {"block_px": 512}, FROM_TRUE_ORTHO),
    ("true_ortho_confirm", ["buildings"], FROM_TRUE_ORTHO),
    # the shadow step's: its own block, the lean it is told, the water the LiDAR shows
    ("shadows", {"strength": 0.5}, FROM_SHADOWS),
    ("shadows", {"lean": 0.2}, FROM_SHADOWS),
    ("lidar_water_min_m2", 20, FROM_SHADOWS),
    # the tone step's
    ("photo_tone", {"pavement": 150}, FROM_TONE),
    ("photo_tone", {"pavement": 138, "white_level": 240}, FROM_TONE),
    # the lawn step's
    ("lawn_landcover", {"under_trees": False}, ["lawns"]),
    ("lawn_building_margin_m", 3.0, ["lawns"]),
    # the texture's settings are not the photo's: no step again
    ("ground_filter", {"median_px": 5}, []),
    ("roof_tier_sides", "photo", []),
])
def test_every_setting_of_a_photo_step_is_part_of_its_key(photo_chain, monkeypatch, setting, value, again):
    # R-build-11: a setting dropped from where a step's key is made left every test green (the review's mutants
    # K11, K12, K13). Each setting, changed alone, runs its own step and the later ones again, no earlier one
    import numpy as np

    monkeypatch.setattr(build_scene, "lidar_voids", lambda cfg, plans, min_m2: (np.zeros((4, 4), bool), []))
    _, _, before = _run(_all_on())
    del photo_chain[:]
    _, _, after = _run(_all_on(**{setting: value}))
    steps = ["true_ortho", "shadows", "tone", "lawns"]
    if again in (FROM_TONE, ["lawns"]) and again:  # the tone step is not cached: it runs with whatever follows it
        assert [c[0] for c in photo_chain] == FROM_TONE
    else:
        assert [c[0] for c in photo_chain] == again
    assert [s for s in steps if after["photo_keys"][s] != before["photo_keys"][s]] == again
    del photo_chain[:]
    _run(_all_on(**{setting: value}))  # the same again: nothing
    assert photo_chain == []


@pytest.mark.parametrize("config, setting, value", [
    ({"lawn_correct": "landcover", "lawn_landcover": {}}, "lidar_water_min_m2", 20),  # the lawns keep off the water
    ({"lawn_correct": "landcover", "lawn_landcover": {}, "lidar_water_min_m2": 20}, "lidar_water_min_m2", 30),
    ({"lawn_correct": "landcover", "lawn_landcover": {}}, "lawn_building_margin_m", 1.5),
    ({"shadow_correct": True}, "lidar_water_min_m2", 20),
    # from one size to another: switching the water on also hands the shadow step the buildings, which alone
    # would change its key (the review's mutant K12 lived on behind that)
    ({"shadow_correct": True, "lidar_water_min_m2": 20}, "lidar_water_min_m2", 30),
    ({"true_ortho": True}, "true_ortho_confirm", ["landcover"]),
    ({"photo_tone": {"pavement": 138}}, "photo_tone", {"pavement": 139}),
])
def test_a_step_alone_follows_its_own_settings(photo_chain, monkeypatch, config, setting, value):
    # ... also where no earlier step would have carried the change along
    import numpy as np

    monkeypatch.setattr(build_scene, "lidar_voids", lambda cfg, plans, min_m2: (np.zeros((4, 4), bool), []))
    _run({**PHOTO_CFG, **config})
    assert len(photo_chain) == 1
    _run({**PHOTO_CFG, **config, setting: value})
    assert len(photo_chain) == 2 and photo_chain[1][0] == photo_chain[0][0]


def test_the_land_cover_is_upstream_of_the_lawns_without_the_tone_step(photo_chain, monkeypatch):
    # R-build-11 (mutant K10): with the tone step on, the lawns follow the land cover through it; without it
    # they must follow it by themselves
    cfg = {**PHOTO_CFG, "shadow_correct": True, "lawn_correct": "landcover", "lawn_landcover": {}}
    _run(cfg)
    assert [c[0] for c in photo_chain] == ["shadows", "lawns"]
    del photo_chain[:]
    monkeypatch.setitem(build_scene.STEP_VERSIONS, "landcover_px", build_scene.STEP_VERSIONS["landcover_px"] + 1)
    _run(cfg)
    assert [c[0] for c in photo_chain] == ["lawns"]


AREA_SETTINGS = {"bbox_wgs84": [-75.40, 39.91, -75.37, 39.93], "projection_origin": [-75.39, 39.92],
                 "camera": {"view_bearing_deg": 55}, "max_height_m": 61, "clip_frames_to_area": False,
                 "clip_to_city": "media", "imagery_zoom": 20, "imagery": {"service": "ANOTHER"},
                 "lidar": {"collection": "another"}, "wgs84_to_nad83_m": [0.5, -1.0], "footprints": {"sources": ["osm"]}}


@pytest.mark.parametrize("setting", [*AREA_SETTINGS, "roofs", "default_building_height_m", "trees_lidar"])
def test_every_setting_of_the_roofs_and_the_trees_is_part_of_their_keys(tmp_path, monkeypatch, setting):
    # R-build-11: the settings named where the roofs' and the trees' keys are made, each changed alone. What
    # says where things are (AREA_KEYS) is part of both; "roofs" and the default height are the roofs' own,
    # "trees_lidar" the trees'
    from shapely.geometry import Polygon

    from pixelmedia import roofs
    from pixelmedia import trees as lidar_trees

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    assert set(AREA_SETTINGS) | {"name"} == set(build_scene.AREA_KEYS)
    calls = []
    monkeypatch.setattr(roofs, "for_area", lambda cfg: calls.append("roofs") or {
        "buildings": [{"id": 7, "geom": Polygon([(0, 0), (4, 0), (4, 3)]), "parts": []}], "dropped": [], "added": [],
        "snap": [], "rejected": [], "options": {}})
    monkeypatch.setattr(lidar_trees, "area_trees", lambda cfg, buildings=None: calls.append("trees") or ([[1.0, 2.0, 3.0]], {}))
    cfg = {"name": "t", "building_shapes": "roofs", "roofs": {}, "trees": "lidar", "default_building_height_m": 7.0}

    def build(config):
        build_scene.shaped_roofs(config, log=lambda *_: None)
        build_scene.lidar_trees(config, ["plan"], "buildings-1", log=lambda *_: None)

    build(cfg)
    build(cfg)
    assert calls == ["roofs", "trees"]
    other = {"roofs": {"tier_m": 1.0}, "default_building_height_m": 8.0, "trees_lidar": {"rail_visible_m": 2.0},
             **AREA_SETTINGS}[setting]
    del calls[:]
    build({**cfg, setting: other})
    assert calls == {"roofs": ["roofs"], "default_building_height_m": ["roofs"], "trees_lidar": ["trees"]}.get(
        setting, ["roofs", "trees"])


def test_the_trees_key_follows_the_replies_the_trolleys_option_reads_and_only_with_it(tmp_path, monkeypatch):
    # Round R2: "trees_lidar": {"tram_visible_m": ...} asks the rail paint where a tram track runs on ground of
    # its own (trees.kept_in_sight, railpaint.own_ground), and that reads the Overpass replies beside the rail
    # and the streets file: which ways are bridges and tunnels. A reply fetched again must place the trees
    # again; without the option the trees read neither, and a new reply asks nothing of them
    import json

    from pixelmedia import trees as lidar_trees

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    calls = []
    monkeypatch.setattr(lidar_trees, "area_trees", lambda cfg, buildings=None: calls.append(1) or ([[1.0, 2.0, 3.0]], {}))
    base = {"name": "t", "trees": "lidar"}
    configs = {"absent": base, "null": {**base, "trees_lidar": {"tram_visible_m": None}},
               "railway": {**base, "trees_lidar": {"rail_visible_m": 2.0}},
               "trolley": {**base, "trees_lidar": {"tram_visible_m": 2.5}},
               "both": {**base, "trees_lidar": {"rail_visible_m": 2.0, "tram_visible_m": 2.5}}}

    def keys():
        return {name: build_scene.lidar_trees(config, ["plan"], "buildings-1", log=lambda *_: None)[1]["trees_key"]
                for name, config in configs.items()}

    before = keys()
    assert len(set(before.values())) == len(configs), "the option's value is a setting of the key"
    for k, name in enumerate(("rail_overpass.json", "streets_overpass.json")):
        (tmp_path / f"t_{name}").write_text(json.dumps({"elements": [{"type": "way", "id": k, "tags": {"bridge": "yes"}}]}))
        after = keys()
        assert sorted(n for n in configs if after[n] != before[n]) == ["both", "trolley"], name
        before = after
    # the files the trees always read are files of every one of these keys
    for name in ("rail.geojson", "streets.geojson", "water.geojson"):
        (tmp_path / f"t_{name}").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
        after = keys()
        assert all(after[n] != before[n] for n in configs), name
        before = after
    # and the rail paint's code is code of the trees' key (the key holds every module the trees' code can
    # import), and of no step's that has nothing to do with tracks
    assert "railpaint" in build_scene.step_code("trees")["modules"]
    assert [step for step in build_scene.STEP_FUNCTIONS if "railpaint" in build_scene.step_code(step)["modules"]] == [
        "trees", "rail_paint"]


def test_the_land_cover_on_the_photos_pixels_is_upstream_of_the_steps_that_read_it(photo_chain, monkeypatch):
    _run(_all_on())
    del photo_chain[:]
    # the classes are a result of their own (40 s for Media, cached apart): when their key changes, the tone and
    # lawn steps, which read them, run again; the steps before do not
    monkeypatch.setitem(build_scene.STEP_VERSIONS, "landcover_px", build_scene.STEP_VERSIONS["landcover_px"] + 1)
    _run(_all_on())
    assert [c[0] for c in photo_chain] == ["tone", "lawns"]
    del photo_chain[:]
    _run(_all_on())
    assert photo_chain == []


def test_each_photo_step_is_switched_on_its_own(photo_chain):
    rgb, _, qa = _run({**PHOTO_CFG, "shadow_correct": True})
    # alone, on the photo as fetched: roofs' pictures lean, and the shadow step is told by how much
    assert photo_chain == [("shadows", 0.45, None)] and qa["photo_steps"]["on"] == ["shadows"]
    del photo_chain[:]
    _run({**PHOTO_CFG, "shadow_correct": True, "shadows": {"lean": 0.2}})
    assert photo_chain == [("shadows", 0.2, None)]
    del photo_chain[:]
    rgb, _, qa = _run({**PHOTO_CFG, "photo_tone": True})
    # no shadow step before it: the tone step measures its own white point
    assert [c[:2] for c in photo_chain] == [("tone", None)] and "photo_tone_white_level_from" not in qa
    del photo_chain[:]
    _run({**PHOTO_CFG, "photo_tone": {"white_level": 240}, "shadow_correct": True, "true_ortho": True})
    assert [c[:2] for c in photo_chain] == [("true_ortho", 3), ("shadows", 0.0), ("tone", 240)]  # the config's own
    del photo_chain[:]
    _run({**PHOTO_CFG, "lawn_correct": "landcover", "lawn_building_margin_m": 3.0, "lawn_landcover": {"shade": 0.2}})
    assert photo_chain == [("lawns", 3, 0, {"building_margin_m": 3.0, "shade": 0.2})]
    with pytest.raises(ValueError, match="lawn_landcover"):
        _run({**PHOTO_CFG, "lawn_correct": "landcover", "lawn_landcover": {"no_such_setting": 1}})


def test_water_the_lidar_shows_is_handed_to_the_shadow_and_lawn_steps(photo_chain, monkeypatch):
    import numpy as np
    from shapely.geometry import box

    seen = []

    def voids(cfg, plans, min_m2):
        seen.append((len(plans), min_m2))
        mask = np.zeros((40, 60), bool)
        mask[10:20, 10:30] = True
        return mask, [box(0, 0, 10, 5), box(20, 20, 26, 26)]

    monkeypatch.setattr(build_scene, "lidar_voids", voids)
    _, _, qa = _run(_all_on(lidar_water_min_m2=20))
    # found once, for both steps; the shadow step's mask is grown by the rim (2 cells all round: 24 x 14 cells)
    assert seen == [(3, 20.0)]
    assert photo_chain[1] == ("shadows", 0.0, 24 * 14) and photo_chain[3] == ("lawns", 3, 2, {})
    assert qa["lidar_water"] == {"min_m2": 20.0, "min_width_m": build_scene.LIDAR_WATER_MIN_WIDTH_M, "pieces": 2,
                                 "m2": 86.0}
    del photo_chain[:], seen[:]
    _, _, again = _run(_all_on(lidar_water_min_m2=20))
    assert photo_chain == [] and seen == [] and again["lidar_water"] == qa["lidar_water"]
    # without the key the LiDAR is not asked, and switching it on redoes the shadow step and what follows
    del photo_chain[:]
    _run(_all_on())
    assert [c[0] for c in photo_chain] == ["shadows", "tone", "lawns"] and seen == [] and photo_chain[0][2] is None


def test_only_what_places_and_dates_the_photo_is_taken_from_the_manifest(photo_chain, tmp_path):
    # R-build-03: the photo's whole manifest entry was part of every photo step's key: the time of the fetch,
    # the versions of the software that cut the tiles, the licence text. A fetch that changes no tile wrote a
    # new time, and every photo step ran again
    import json

    from pixelmedia import imagery

    def entry(**more):
        (tmp_path / "MANIFEST.json").write_text(json.dumps({imagery.manifest_key(PHOTO_CFG): {
            "tile_x_range": [152370, 152372], "tile_y_range": [198614, 198615], "zoom": 19, "flight_date": "2021-01-24",
            "fetched_at": "2026-11-24T08:51:02+00:00", "software": {"gdal": "3.12.2"}, "license": "none named",
            "credit": "PEMA", "description": "cut from the JPEG 2000 files", **more}}))

    entry()
    _, _, qa = _run(_all_on())
    del photo_chain[:]
    entry(fetched_at="2026-12-01T10:00:00+00:00", software={"gdal": "3.13.0"}, license="another text", credit="x",
          description="said otherwise", license_evidence_url="https://example.org", flight_date_source="a layer",
          source_index="an index", a_field_of_some_later_fetch_script=1)
    _, _, same = _run(_all_on())
    assert photo_chain == [] and same["photo_keys"] == qa["photo_keys"]
    # what dates the photo (the shadow step reads the sun's place off it), what places it and how it was cut
    for field, value in (("flight_date", "2021-03-01"), ("tile_x_range", [152370, 152373]), ("zoom", 20),
                         ("tile_count", 0), ("tiles_without_coverage", 1), ("bbox_wgs84", [0, 0, 1, 1]),
                         ("source_tiles", ["another.zip"]), ("resampling", "bilinear"), ("coordinates", "another warp"),
                         ("cut", {"jpeg_quality": 90}), ("tile_url_template", "https://example.org/{z}/{y}/{x}")):
        entry(**{field: value})
        keys = _run(_all_on())[2]["photo_keys"]
        assert all(keys[step] != qa["photo_keys"][step] for step in keys), field
    assert set(build_scene.PHOTO_MANIFEST_KEYS) == {
        "zoom", "tile_x_range", "tile_y_range", "tile_count", "tiles_without_coverage", "bbox_wgs84", "tile_url_template",
        "source_tiles", "flight_date", "resampling", "coordinates", "cut"}


def test_what_the_photo_steps_are_handed_is_part_of_their_keys(photo_chain, monkeypatch):
    # R-build-02. The keys held only the name the buildings go by (upstream), not the plans and flags handed
    # over: the same name with other flags (a reviewed photo override applied after the buildings' key was
    # made, a filter in a function between the steps) was served the photo of the first flags
    import numpy as np

    first, _, _ = _run(_all_on())
    del photo_chain[:]
    second, _, qa = _run(_all_on(), plans=("a", "b"), new=(True, False))
    assert [c[0] for c in photo_chain] == ["true_ortho", "shadows", "tone", "lawns"] and photo_chain[0] == ("true_ortho", 2, 1)
    assert qa["photo_steps"]["from_cache"] == []
    del photo_chain[:]
    _run(_all_on(), plans=("a", "b"), new=(False, True))  # the same plans, the flag on the other building
    assert [c[0] for c in photo_chain] == ["true_ortho", "shadows", "tone", "lawns"]
    del photo_chain[:]
    _run(_all_on(), plans=("a", "b"), new=(False, True))  # the same again: nothing
    assert photo_chain == []
    # every step is handed the buildings (they travel in `job`), so every step's key holds them: also the
    # shadow step alone, which reads them only with the LiDAR's water, and the tone step, which reads none.
    # (A step that came to read job["plans"] would otherwise do so behind its key's back.)
    monkeypatch.setattr(build_scene, "lidar_voids", lambda cfg, plans, min_m2: (np.zeros((4, 4), bool), []))
    for alone in ({**PHOTO_CFG, "shadow_correct": True}, {**PHOTO_CFG, "shadow_correct": True, "lidar_water_min_m2": 20}):
        _run(alone)
        del photo_chain[:]
        _run(alone, plans=("a",), new=(True,))  # the same key of the buildings, other plans and flags
        assert len(photo_chain) == 1
        _run(alone, plans=("a",), new=(True,), upstream="buildings-2")  # the same plans under another key
        assert len(photo_chain) == 2
        _run(alone, plans=("a",), new=(True,), upstream="buildings-2")
        assert len(photo_chain) == 2
        del photo_chain[:]
    toned = {**PHOTO_CFG, "photo_tone": {"pavement": 138}}  # its photo is not kept: by its key
    keys = [_run(toned, **how)[2]["photo_keys"]["tone"] for how in (
        {}, {"plans": ("a",), "new": (True,)}, {"plans": ("a",), "new": (True,), "upstream": "buildings-2"}, {})]
    assert len(set(keys)) == 3 and keys[0] == keys[3]


def test_a_raster_handed_to_the_photo_steps_reaches_them_and_their_keys(photo_chain, monkeypatch):
    # The one way to hand a step something made outside the chain (a raster, a list of shapes): `handed`.
    # Every entry reaches the step functions as job[name], and its content is part of every photo step's key
    import numpy as np
    from shapely.geometry import box

    seen = []
    real = build_scene._lawns_step

    def lawns_step(cfg, rgb, grid, job):
        seen.append({name: job.get(name) for name in ("strips", "fills")})
        return real(cfg, rgb, grid, job)

    monkeypatch.setattr(build_scene, "_lawns_step", lawns_step)
    strips = np.zeros((6, 8), np.int32)
    strips[:, 4:] = 1
    fills = [box(0, 0, 4, 3)]
    _run(_all_on(), handed={"strips": strips, "fills": fills})
    assert [c[0] for c in photo_chain] == ["true_ortho", "shadows", "tone", "lawns"]
    assert seen[-1]["strips"] is strips and seen[-1]["fills"] is fills
    del photo_chain[:]
    # the same content in other objects: the same question
    _run(_all_on(), handed={"strips": strips.copy(), "fills": [box(0, 0, 4, 3)]})
    assert photo_chain == []
    # another raster (one cell), another list, another dtype or shape of the same numbers: every step again
    other = strips.copy()
    other[0, 0] = 1
    for handed in ({"strips": other, "fills": fills}, {"strips": strips, "fills": [box(0, 0, 4, 3.5)]},
                   {"strips": strips.astype(np.int64), "fills": fills}, {"strips": strips.reshape(8, 6), "fills": fills},
                   {"strips": strips, "fills": fills, "more": 1}):
        del photo_chain[:]
        _run(_all_on(), handed=handed)
        assert [c[0] for c in photo_chain] == ["true_ortho", "shadows", "tone", "lawns"], sorted(handed)
    # nothing handed is the chain as it was: no entry, and the keys of a call without the argument
    del photo_chain[:]
    _, _, with_none = _run(_all_on(), handed=None)
    _, _, without = _run(_all_on())
    assert with_none["photo_keys"] == without["photo_keys"] and seen[-1] == {"strips": None, "fills": None}
    # a name the chain uses itself cannot be handed, and what no key can hold is refused
    with pytest.raises(ValueError, match="plans"):
        _run(_all_on(), handed={"plans": []})
    with pytest.raises(TypeError, match="digest"):
        _run(_all_on(), handed={"thing": object()})


def test_digest_tells_apart_what_a_step_can_be_handed():
    import numpy as np
    from shapely.geometry import Point, box

    d = build_scene.digest
    assert len(d([1, 2])) == 64 and d([1, 2]) == d([1, 2]) == d((1, 2))  # a tuple is the list it becomes in JSON
    plain = [None, True, False, 0, 1, 1.0, "1", "", [], {}, [1], [[1]], {"a": 1}, {"a": [1]}, {"b": 1}, [1, 2], [2, 1],
             [12], [1, [2]], ["a", "b"], ["ab"], 0.1, -0.1, float("inf")]
    assert len({d(v) for v in plain}) == len(plain)
    assert d({"a": 1, "b": 2}) == d({"b": 2, "a": 1})  # a dict's order is not part of it
    assert d(1, 2) == d(1, 2) != d(2, 1) and d(1, 2) != d([1, 2]) and d() != d(None)
    # geometries: to the last bit, with their type
    assert d(box(0, 0, 1, 1)) == d(box(0, 0, 1, 1)) != d(box(0, 0, 1, 1.0000000001))
    assert d(Point(1, 2)) != d(Point(2, 1)) and d([box(0, 0, 1, 1)]) != d(box(0, 0, 1, 1))
    # arrays: content, type and shape; numpy numbers as the plain numbers they are
    a = np.arange(12, dtype=np.uint8).reshape(3, 4)
    assert d(a) == d(a.copy()) == d(np.asfortranarray(a)) and d(a[:, ::2]) == d(a[:, ::2].copy())
    assert len({d(a), d(a.astype(np.int16)), d(a.reshape(4, 3)), d(a + 1), d(a.tolist())}) == 5
    assert d(np.float64(1.5)) == d(1.5) and d(np.int32(3)) == d(3) and d(np.bool_(True)) == d(True)
    for bad in (object(), {1, 2}, np.array([object()]), b"bytes are not JSON"):
        with pytest.raises(TypeError, match="digest"):
            d(bad)


def test_the_buildings_handed_to_the_tree_search_are_part_of_its_key(tmp_path, monkeypatch):
    # R-build-02 for the trees: one search for two different building lists under the same name
    from shapely.geometry import box

    from pixelmedia import trees as lidar_trees

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    calls = []

    def area_trees(cfg, buildings=None):
        calls.append(len(buildings))
        return [[1.0, 2.0, float(len(buildings))]], {"trees": 1}

    monkeypatch.setattr(lidar_trees, "area_trees", area_trees)
    cfg = {"name": "t", "trees": "lidar"}
    house, barn, shed = box(0, 0, 8, 6), box(20, 0, 30, 8), box(40, 0, 43, 3)
    quiet = {"log": lambda *_: None}
    first, _ = build_scene.lidar_trees(cfg, [house, barn, shed], "buildings-1", **quiet)
    second, _ = build_scene.lidar_trees(cfg, [house], "buildings-1", **quiet)
    assert calls == [3, 1] and first == [[1.0, 2.0, 3.0]] and second == [[1.0, 2.0, 1.0]]
    build_scene.lidar_trees(cfg, [box(0, 0, 8, 6)], "buildings-1", **quiet)  # the same plan in another object
    assert calls == [3, 1]
    build_scene.lidar_trees(cfg, [box(0, 0, 8, 6.5)], "buildings-1", **quiet)  # the house grown by half a metre
    assert calls == [3, 1, 1]
    # scene buildings (the path without the roofs module) are handed as dicts: the same rule
    as_dicts = [{"id": 7, "h": 6.0, "polys": [[[[0.0, 0.0], [8.0, 0.0], [8.0, 6.0], [0.0, 6.0]]]]}]
    build_scene.lidar_trees(cfg, as_dicts, "buildings-1", **quiet)
    build_scene.lidar_trees(cfg, [dict(as_dicts[0])], "buildings-1", **quiet)
    moved = [{**as_dicts[0], "polys": [[[[0.0, 0.0], [8.0, 0.0], [8.0, 7.0], [0.0, 7.0]]]]}]
    build_scene.lidar_trees(cfg, moved, "buildings-1", **quiet)
    assert calls == [3, 1, 1, 1, 1]


def test_what_is_handed_to_the_roofs_and_the_trees_reaches_them_and_their_keys(tmp_path, monkeypatch):
    # The same one way in as for the photo steps (`handed`): keyword arguments for pixelmedia.roofs.for_area
    # and pixelmedia.trees.area_trees made outside the step (a list of reviewed shapes, a raster), part of the
    # step's key by their content
    import numpy as np
    from shapely.geometry import Point, Polygon

    from pixelmedia import roofs
    from pixelmedia import trees as lidar_trees

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    seen = []

    def for_area(cfg, **more):
        seen.append(("roofs", more))
        return {"buildings": [{"id": 7, "geom": Polygon([(0, 0), (4, 0), (4, 3)]), "parts": []}], "dropped": [],
                "added": [], "snap": [], "rejected": [], "options": {}}

    def area_trees(cfg, buildings=None, **more):
        seen.append(("trees", more))
        return [[1.0, 2.0, 3.0]], {}

    monkeypatch.setattr(roofs, "for_area", for_area)
    monkeypatch.setattr(lidar_trees, "area_trees", area_trees)
    cfg = {"name": "t", "building_shapes": "roofs", "roofs": {}, "trees": "lidar"}
    quiet = {"log": lambda *_: None}
    _, plain, _ = build_scene.shaped_roofs(cfg, **quiet)
    shapes = [{"kind": "round", "at": Point(3.0, 4.0), "diameter_m": 12.0}]
    _, with_shapes, _ = build_scene.shaped_roofs(cfg, handed={"shapes": shapes}, **quiet)
    assert seen == [("roofs", {}), ("roofs", {"shapes": shapes})] and with_shapes != plain
    build_scene.shaped_roofs(cfg, handed={"shapes": [dict(shapes[0])]}, **quiet)  # the same content: from the cache
    build_scene.shaped_roofs(cfg, handed={"shapes": [{**shapes[0], "diameter_m": 12.5}]}, **quiet)
    assert [s[0] for s in seen] == ["roofs", "roofs", "roofs"] and seen[-1][1]["shapes"][0]["diameter_m"] == 12.5
    assert build_scene.shaped_roofs(cfg, handed={}, **quiet)[1] == plain == build_scene.shaped_roofs(cfg, handed=None, **quiet)[1]
    del seen[:]
    crowns = np.zeros((4, 6), np.float32)
    build_scene.lidar_trees(cfg, ["plan"], "buildings-1", handed={"roof": crowns}, **quiet)
    build_scene.lidar_trees(cfg, ["plan"], "buildings-1", handed={"roof": crowns.copy()}, **quiet)
    assert len(seen) == 1 and seen[0][1]["roof"] is crowns
    build_scene.lidar_trees(cfg, ["plan"], "buildings-1", handed={"roof": crowns + 1}, **quiet)
    build_scene.lidar_trees(cfg, ["plan"], "buildings-1", **quiet)
    assert [s[1].keys() for s in seen] == [{"roof": 0}.keys(), {"roof": 0}.keys(), {}.keys()]
    # scene_trees hands it on to the LiDAR trees
    build_scene.scene_trees(cfg, None, [], plans=["plan"], upstream="buildings-1", handed={"roof": crowns + 2}, **quiet)
    assert len(seen) == 4 and float(seen[-1][1]["roof"][0, 0]) == 2.0


def test_geometries_survive_the_roofs_cache_bit_for_bit():
    from shapely.geometry import MultiPolygon, Polygon

    plan = Polygon([(0.1, 0.2), (10.123456789012345, 0.2), (10.1, 7.3), (0.1, 7.3)], [[(2, 2), (3, 2), (3, 3), (2, 3)]])
    pieces = MultiPolygon([plan, Polygon([(20, 0), (25, 0), (25, 4)])])
    built = {"buildings": [{"id": 291770230, "geom": plan, "eave_m": 6.63, "top_m": None, "flags": {"partial": True},
                            "parts": [{"polys": [[[[0.1, 0.2], [10.12, 0.2], [10.1, 7.3]]]], "h": 6.63, "z0": 0.0,
                                       "kind": "body"}]},
                           {"id": 448949774, "geom": pieces, "parts": []}],
             "dropped": [{"id": 1, "geom": plan, "why": "no roof evidence"}], "options": {"tier_m": 0.5, "snap": True}}
    text = build_scene.pack_geometries(built)
    assert isinstance(text, str) and "__wkb__" in text
    back = build_scene.unpack_geometries(text)
    assert back["buildings"][0]["geom"].wkb == plan.wkb and back["buildings"][1]["geom"].wkb == pieces.wkb
    assert back["dropped"][0]["geom"].equals_exact(plan, 0.0) and len(back["buildings"][0]["geom"].interiors) == 1
    strip = lambda b: {k: v for k, v in b.items() if k != "geom"}  # noqa: E731
    assert [strip(b) for b in back["buildings"]] == [strip(b) for b in built["buildings"]]
    assert back["options"] == built["options"] and back["dropped"][0]["why"] == "no roof evidence"
    # numpy numbers a module may hand over are written as plain numbers
    import numpy as np

    assert build_scene.unpack_geometries(build_scene.pack_geometries({"a": np.float32(1.5), "b": np.arange(3)})) == \
        {"a": 1.5, "b": [0, 1, 2]}


def test_roofs_are_shaped_once_and_then_read_from_the_cache(tmp_path, monkeypatch):
    from shapely.geometry import Polygon

    from pixelmedia import roofs

    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path)
    monkeypatch.setattr(build_scene, "RAW", tmp_path)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    calls = []

    def for_area(cfg):
        calls.append(cfg.get("roofs"))
        return {"buildings": [{"id": 7, "geom": Polygon([(0, 0), (4, 0), (4, 3)]), "parts": []}], "dropped": [],
                "added": [], "snap": [], "rejected": [], "options": {}}

    monkeypatch.setattr(roofs, "for_area", for_area)
    cfg = {"name": "t", "building_shapes": "roofs", "roofs": {}}
    first, key, seconds = build_scene.shaped_roofs(cfg, log=lambda *_: None)
    again, key2, cached = build_scene.shaped_roofs(cfg, log=lambda *_: None)
    assert calls == [{}] and seconds is not None and cached is None and key2 == key
    assert again["buildings"][0]["geom"].wkb == first["buildings"][0]["geom"].wkb and again["buildings"][0]["id"] == 7
    # another roofs setting is another question
    build_scene.shaped_roofs({**cfg, "roofs": {"tier_m": 1.0}}, log=lambda *_: None)
    assert calls == [{}, {"tier_m": 1.0}]
    # a cache laid out differently under the same key (an earlier version of the script) is not read: shaped again
    import numpy as np

    build_scene.cache_write({**cfg, "roofs": {"tier_m": 1.0}}, "roofs",
                            build_scene.shaped_roofs({**cfg, "roofs": {"tier_m": 1.0}}, log=lambda *_: None)[1],
                            blob=np.zeros(3, np.uint8))
    build_scene.shaped_roofs({**cfg, "roofs": {"tier_m": 1.0}}, log=lambda *_: None)
    assert len(calls) == 3
