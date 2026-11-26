"""The region runner (scripts/22_run_region.py, pixelmedia.region_runner):
step planning, resumability, the stop gates before GPU spend and the run
loop. No network, no GPU, no subprocess: steps run through a fake executor.

The fetch plan is pinned to Media's file contract (MEDIA_FETCH below: one
row per fetch script, with the files it must leave behind), both for the
real config/media_borough.json and for a synthetic area.

Data checks. Two tests here judge the files on this machine, not the code:
is Media's footprint file the merge the config asks for, are its imagery
tiles all on disk. They are named test_data_check_* and say what they find
through data_check below: a state the runner would simply repair (a merge
or a fetch that is due) is reported as xfailed with the reason, apart from
the failures, and does not turn the suite red. Run them by themselves with
  .venv/bin/python -m pytest tests/test_region_runner.py -k data_check -rxs"""

import hashlib
import importlib.util
import json
import os
import sys
import time
import types

import pytest

from pixelmedia import imagery
from pixelmedia import region_runner as rr
from pixelmedia.projection import CITY_LIMITS, REPO_ROOT, area_setup, load_config

# A synthetic area with every switch the runner looks at turned on: LiDAR
# shapes (plans 04c), facades (arms the facade gate), render tiles, and
# Media's imagery service
CFG = {"name": "testarea", "building_shapes": "lidar", "facades": "attributes", "render_tile_frames": 4,
       "clip_to_city": True, "imagery_zoom": 19, "imagery": {"service": "PEMA_2021"}}
FRAMES = ["frame_00_00", "frame_01_00", "frame_00_01"]

# Media's data steps in running order: step -> (script, files it leaves
# behind). 03 and 04c have no file list: they are judged by the manifest and
# by the LiDAR grid or tile list.
MEDIA_FETCH = {
    "04l": ("scripts/04l_fetch_city_limits.py", ["data/raw/city_limits.geojson"]),
    "01": ("scripts/01_fetch_buildings.py", ["data/raw/media_borough_buildings_microsoft.geojson",
                                              "data/raw/media_borough_buildings_dvrpc.geojson",
                                              "data/raw/media_borough_buildings_osm.json"]),
    "01b": ("scripts/01b_merge_footprints.py", ["data/processed/media_borough_buildings.geojson"]),
    "02": ("scripts/02_fetch_trees.py", ["data/raw/media_borough_trees.geojson"]),
    "03": ("scripts/03_fetch_imagery.py", []),
    "04s": ("scripts/04s_fetch_landcover.py", ["data/raw/media_borough_landcover.tif"]),
    "04": ("scripts/04_fetch_water.py", ["data/raw/media_borough_water.geojson"]),
    "04b": ("scripts/04b_fetch_water_nhd.py", ["data/raw/media_borough_water_nhd.geojson"]),
    "04c": ("scripts/04c_fetch_lidar.py", []),
    "04d": ("scripts/04d_fetch_highways.py", ["data/raw/media_borough_highways.geojson"]),
    "04e": ("scripts/04e_fetch_rail.py", ["data/raw/media_borough_rail.geojson"]),
    "04f": ("scripts/04f_fetch_property.py", ["data/raw/media_borough_landuse.geojson",
                                              "data/raw/media_borough_zoning.geojson",
                                              "data/raw/media_borough_nsi.geojson",
                                              "data/raw/media_borough_structures_usa.geojson"]),
    "04g": ("scripts/04g_fetch_osm.py", ["data/raw/media_borough_osm.json"]),
    "04h": ("scripts/04h_fetch_streets.py", ["data/raw/media_borough_streets.geojson"]),
    "04i": ("scripts/04i_fetch_pools.py", ["data/raw/media_borough_pools.geojson"]),
    "04j": ("scripts/04j_fetch_parks.py", ["data/raw/media_borough_parks.geojson",
                                           "data/raw/media_borough_parks_osm.geojson"]),
    "04k": ("scripts/04k_fetch_wetlands.py", ["data/raw/media_borough_wetlands.geojson"]),
}
AFTER_FETCH = ["05", "06_color", "06_mask", "09", "18", "15_launch", "15_collect", "10", "10b"]
# Two of the 2,500 ft tiles of the 2024 LiDAR over Media (named by TILEID)
TILES = ["23002630PAS_SW_SW.laz", "23002630PAS_SW_SE.laz"]


def data_check(ok, why):
    """The verdict of a test that judges this machine's data: pass when the
    data is as expected, else xfail with what was found (and skip, by the
    test itself, when the data is not on this machine at all). An
    assertion would say that the code is wrong; it is not."""
    if not ok:
        pytest.xfail(f"data check, not a test of the code: {why}")


def test_a_data_check_reports_stale_data_apart_from_failures():
    # Both checks used to assert: the suite went red as soon as the config asked for another merge and 01b
    # had not run yet, or a tile was missing (review of the fix round, R-infra-09)
    assert data_check(True, "footprint file matches its 3 inputs") is None
    with pytest.raises(pytest.xfail.Exception, match="data check, not a test of the code: datum shift changed"):
        data_check(False, "datum shift changed: merged with [0.4, -1.02], the config has [0.5, -1.0]")
    with pytest.raises(pytest.xfail.Exception):
        data_check(rr.Status(False, "1278 of 1279 imagery tiles on disk"), "1278 of 1279 imagery tiles on disk")
    # the two checks are named so that they can be run, or left out, by name
    checks = [name for name in globals() if name.startswith("test_data_check_")]
    assert sorted(checks) == ["test_data_check_medias_footprint_file_is_current",
                              "test_data_check_medias_imagery_is_complete"]


def _opts(**kw):
    # "known" areas are regions already drawn next to this one; Media has
    # none yet, so these stand for neighbouring townships drawn later
    base = dict(run_name="run1", known=["upper_providence", "nether_providence"], known_run=None,
                style="/runs/lora/x.safetensors", prompt_text="Redraw this render as isometric pixel art.",
                lightning="8", budget_usd=15.0, stop_before_gpu=False, no_wait=False, poll_s=0.0, max_wait_s=10.0)
    base.update(kw)
    return rr.Options(**base)


def _touch(path, t=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    if t is not None:
        os.utime(path, (t, t))


def _names(steps):
    return [s.name for s in steps]


# Every config key that makes the scene build read the LiDAR grid (lidar_tiles.uses_lidar)
LIDAR_KEYS = ("building_shapes", "trees", "woods_trees", "lawn_skip_woods", "true_ortho", "shadow_correct",
              "lidar_water_min_m2")


def _media(lidar=True):
    """config/media_borough.json with LiDAR shapes switched on, or with none
    of the keys that make the scene read the LiDAR (LIDAR_KEYS). The real
    config gains those keys as the scene build comes to use the LiDAR; the
    runner must plan either way."""
    cfg = {k: v for k, v in load_config("media_borough").items() if k not in LIDAR_KEYS}
    return {**cfg, "building_shapes": "lidar"} if lidar else cfg


def _rel(paths, root):
    return [p.relative_to(root).as_posix() for p in paths]


# ---------------------------------------------------------------- planning


def test_step_order_and_scripts(tmp_path):
    steps = rr.plan(CFG, tmp_path, FRAMES, _opts())
    names = _names(steps)
    fetch = list(MEDIA_FETCH)
    assert names[:len(fetch)] == fetch
    assert names[len(fetch):] == AFTER_FETCH
    # The boundary first: clipping needs it before any area extent is known
    by = {s.name: s for s in steps}
    assert by["04l"].cmd == ["scripts/04l_fetch_city_limits.py"] and by["04l"].area_env is False
    assert all(s.area_env for s in steps if s.name != "04l")
    # the USGS NHD server stalls for minutes at a time: twelve more tries, a minute apart
    assert (by["04b"].retries, by["04b"].retry_wait_s) == (12, 60.0)
    assert all((s.retries, s.retry_wait_s) == (3, 30.0) for s in steps if s.phase == "fetch" and s.name != "04b")
    assert by["06_mask"].cmd == ["scripts/06_render.py", "--mode", "mask"]
    assert by["09"].ok_codes == (0, 1)  # FAILED exits 1; the gate reads the report
    assert [s.phase for s in steps].index("gpu") > _names(steps).index("18")


def test_media_fetch_plan_is_the_file_contract(tmp_path):
    steps = rr.fetch_steps(_media(), tmp_path)
    assert _names(steps) == list(MEDIA_FETCH)
    for s in steps:
        script, files = MEDIA_FETCH[s.name]
        assert s.cmd == [script], s.name
        assert _rel(s.outputs, tmp_path) == files, s.name
    # no file is written by two steps
    outputs = [p for s in steps for p in s.outputs]
    assert len(set(outputs)) == len(outputs)


def test_a_synthetic_area_gets_the_same_plan_under_its_own_name(tmp_path):
    steps = rr.fetch_steps(CFG, tmp_path)
    assert _names(steps) == list(MEDIA_FETCH)
    for s in steps:
        script, files = MEDIA_FETCH[s.name]
        assert s.cmd == [script]
        assert _rel(s.outputs, tmp_path) == [f.replace("media_borough", "testarea") for f in files]


def test_lidar_fetch_is_planned_only_for_lidar_configs(tmp_path):
    without = rr.plan(_media(lidar=False), tmp_path, FRAMES, _opts())
    assert _names(without) == [n for n in MEDIA_FETCH if n != "04c"] + AFTER_FETCH
    assert not any(p.name.endswith("_lidar_grid.npz") for s in without for p in s.inputs)
    with_lidar = rr.plan(_media(), tmp_path, FRAMES, _opts())
    names = _names(with_lidar)
    assert names.index("04c") == names.index("04b") + 1
    # ...and then the cached grid feeds the scene
    scene = {s.name: s for s in with_lidar}["05"]
    assert "data/processed/media_borough_lidar_grid.npz" in _rel(scene.inputs, tmp_path)


@pytest.mark.parametrize("keys", [{"trees": "lidar"}, {"building_shapes": "lidar"},
                                  {"trees": "lidar", "building_shapes": "lidar"},
                                  {"trees": "lidar", "building_shapes": "footprints"}])
def test_trees_from_lidar_need_the_lidar_as_much_as_building_shapes_do(tmp_path, keys):
    # Media has no tree inventory: every tree is found in the LiDAR canopy. A
    # config that sets only "trees": "lidar" used to get no 04c step, so a
    # fresh machine had no tiles, and a new grid did not make the scene stale
    cfg = {**_media(lidar=False), **keys}
    assert rr.uses_lidar(cfg)
    steps = rr.plan(cfg, tmp_path, FRAMES, _opts())
    assert _names(steps) == list(MEDIA_FETCH) + AFTER_FETCH
    by = {s.name: s for s in steps}
    assert by["04c"].cmd == ["scripts/04c_fetch_lidar.py"] and by["04c"].done is not None
    assert "data/processed/media_borough_lidar_grid.npz" in _rel(by["05"].inputs, tmp_path)
    # done by the same rule either way: the cached grid, or every listed tile
    assert rr.fresh(by["04c"]) == (False, "no LiDAR grid and no tile list (data/raw/lidar/media_borough_tiles.txt)")


@pytest.mark.parametrize("keys", [{}, {"trees": "inventory"}, {"trees": None}, {"building_shapes": "footprints"},
                                  {"trees": "LiDAR"}, {"trees": True}])
def test_other_tree_and_shape_settings_plan_no_lidar_fetch(tmp_path, keys):
    cfg = {**_media(lidar=False), **keys}
    assert not rr.uses_lidar(cfg)
    steps = rr.plan(cfg, tmp_path, FRAMES, _opts())
    assert "04c" not in _names(steps)
    assert not any(p.name.endswith("_lidar_grid.npz") for s in steps for p in s.inputs)


@pytest.mark.parametrize("keys", [{"building_shapes": "roofs"}, {"true_ortho": True}, {"shadow_correct": True},
                                  {"lidar_water_min_m2": 20}, {"woods_trees": True}, {"woods_trees": "lidar"},
                                  {"lawn_skip_woods": True}])
def test_every_step_that_reads_the_grid_plans_the_lidar_fetch(tmp_path, keys):
    # Media passed the old test only because it also sets "trees": "lidar":
    # with another tree mode the fetch would not have been planned and the
    # grid not watched, although its roofs, the photo steps and its water all
    # read the grid (review of Nov. 24, RI-14)
    cfg = {**_media(lidar=False), **keys}
    assert rr.uses_lidar(cfg)
    steps = rr.plan(cfg, tmp_path, FRAMES, _opts())
    assert "04c" in _names(steps)
    assert "data/processed/media_borough_lidar_grid.npz" in _rel({s.name: s for s in steps}["05"].inputs, tmp_path)


def test_one_rule_says_whether_a_config_reads_the_lidar():
    from pixelmedia import lidar_tiles

    assert rr.uses_lidar is lidar_tiles.uses_lidar
    real = load_config("media_borough")
    assert rr.uses_lidar(real) and rr.uses_lidar({**real, "trees": "inventory"})
    assert not rr.uses_lidar(_media(lidar=False))
    # settings that read no grid: a "lidar" block (where the tiles come from), the tone, lawns from the land cover
    for keys in ({"lidar": {"collection": "pa17_2024_south"}}, {"photo_tone": {"pavement": 138}},
                 {"lawn_correct": "landcover"}, {"true_ortho": False}, {"lidar_water_min_m2": None},
                 {"woods_trees": False}, {"building_shapes": "footprints"}):
        assert not rr.uses_lidar({"name": "t", **keys}), keys


def test_steps_come_after_what_they_read(tmp_path):
    names = _names(rr.plan(_media(), tmp_path, FRAMES, _opts()))
    assert names[0] == "04l"  # every extent depends on the boundary
    assert names.index("01") < names.index("01b") < names.index("05")  # merge needs the three building files
    assert names.index("04s") < names.index("04") < names.index("05")  # water is traced from the land cover


def test_no_philadelphia_fetches_are_planned(tmp_path):
    # The options that planned Philadelphia's golf, pier and property-record
    # fetches plan nothing here
    cfg = {**CFG, "golf_correct": True, "vessels": True, "facades": "opa"}
    steps = rr.plan(cfg, tmp_path, FRAMES, _opts())
    assert _names(steps) == list(MEDIA_FETCH) + AFTER_FETCH
    scripts = {s.cmd[0] for s in steps}
    assert not scripts & {"scripts/04n_fetch_golf.py", "scripts/04o_fetch_piers.py", "scripts/04f_fetch_opa.py"}
    files = {p.name for s in steps for p in s.outputs}
    assert not files & {"testarea_opa.geojson", "testarea_pwd_parcels.json", "testarea_rail_el.geojson",
                        "testarea_nps_parks.geojson", "testarea_golf.json", "testarea_piers.json"}
    # the footprint file is the merged one in data/processed, not a raw download
    outputs = [p for s in steps for p in s.outputs]
    assert tmp_path / "data" / "raw" / "testarea_buildings.geojson" not in outputs
    assert tmp_path / "data" / "processed" / "testarea_buildings.geojson" in outputs


def test_the_merge_writes_the_file_the_scene_build_reads():
    # The runner names 01b's output itself (it plans under any root); the
    # scene build finds the file through footprints.buildings_path
    from pixelmedia import footprints

    cfg = load_config("media_borough")
    merge = {s.name: s for s in rr.fetch_steps(cfg, REPO_ROOT)}["01b"]
    assert REPO_ROOT / footprints.buildings_path(cfg) == merge.outputs[0]


def test_every_planned_script_is_in_the_repository(tmp_path):
    # The runner calls scripts by file name; a renamed or missing one would
    # only show when that step runs
    steps = rr.plan(_media(), tmp_path, FRAMES, _opts())
    missing = sorted({s.cmd[0] for s in steps if not (REPO_ROOT / s.cmd[0]).is_file()})
    assert not missing, f"planned but not in scripts/: {missing}"


def test_regions_are_media_borough():
    assert rr.CITY_REGIONS == ["media_borough"]
    for name in rr.CITY_REGIONS:
        assert load_config(name)["name"] == name


def test_gpu_command_carries_known_areas_style_and_prompt(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    cmd = by["15_launch"].cmd
    assert cmd[:5] == ["scripts/15_joint_sample.py", "--full", "--volume", "--detach", "--name"]
    assert cmd[5] == "run1"
    assert cmd[cmd.index("--known-area") + 1] == "upper_providence,nether_providence"
    assert cmd[cmd.index("--known-name") + 1] == "run1"  # known_run defaults to the run name
    assert cmd[cmd.index("--style") + 1] == "/runs/lora/x.safetensors"
    assert cmd[cmd.index("--prompt-text") + 1] == "Redraw this render as isometric pixel art."
    assert cmd[cmd.index("--lightning") + 1] == "8"
    assert by["15_collect"].cmd == ["scripts/15_joint_sample.py", "--collect", "--name", "run1"]
    ten = by["10"].cmd
    assert ten[:3] == ["scripts/10_repaint_water.py", "--prompt", "run1"]
    assert ten[ten.index("--invented-water") + 1] == "fix"
    assert ten[ten.index("--known-area") + 1] == "upper_providence,nether_providence"
    b = by["10b"].cmd
    assert b[b.index("--areas") + 1] == "testarea" and b[b.index("--prompt") + 1] == "run1"


def test_no_style_and_no_known_leave_flags_out(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts(known=[], style=None, known_run="other"))}
    for name in ("15_launch", "10"):
        assert "--known-area" not in by[name].cmd and "--style" not in by[name].cmd


def test_known_run_can_differ(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts(known_run="earlier_run"))}
    cmd = by["15_launch"].cmd
    assert cmd[cmd.index("--known-name") + 1] == "earlier_run"
    assert by["10"].cmd[by["10"].cmd.index("--known-prompt") + 1] == "earlier_run"


def test_untiled_area_outputs_one_scene(tmp_path):
    by = {s.name: s for s in rr.plan({**CFG, "render_tile_frames": None}, tmp_path, FRAMES, _opts())}
    outs = {p.name for p in by["05"].outputs}
    assert "testarea_scene.json" in outs and "testarea_qa.json" in outs


def test_scene_reads_the_merged_footprints_and_the_land_cover(tmp_path):
    steps = rr.plan(CFG, tmp_path, FRAMES, _opts())
    by = {s.name: s for s in steps}
    inputs = _rel(by["05"].inputs, tmp_path)
    assert "data/processed/testarea_buildings.geojson" in inputs  # the composite from 01b
    assert "data/raw/testarea_landcover.tif" in inputs
    assert "config/testarea.json" in inputs
    # ...and everything else the data steps leave behind. The boundary too, for an area clipped to it
    # (CFG is): the frames and every extent follow from it
    fetched = [p for s in steps if s.phase in ("fetch", "build") and s.name in MEDIA_FETCH for p in s.outputs]
    assert set(_rel(fetched, tmp_path)) - set(inputs) == set()
    unclipped = {s.name: s for s in rr.plan({**CFG, "clip_to_city": False}, tmp_path, FRAMES, _opts())}
    left_out = set(_rel(fetched, tmp_path)) - set(_rel(unclipped["05"].inputs, tmp_path))
    assert left_out == {"data/raw/city_limits.geojson"}


# ---------------------------------------------------------------- resumability


def test_fetch_step_is_done_when_its_raw_files_exist(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    raw = tmp_path / "data" / "raw"
    assert not rr.fresh(by["02"])[0]
    _touch(raw / "testarea_trees.geojson")
    assert rr.fresh(by["02"])[0]
    # A step that writes several files needs all of them: three building
    # sources, two park layers, four property layers
    for name, files in (("01", ["buildings_microsoft.geojson", "buildings_dvrpc.geojson", "buildings_osm.json"]),
                        ("04j", ["parks.geojson", "parks_osm.geojson"]),
                        ("04f", ["landuse.geojson", "zoning.geojson", "nsi.geojson", "structures_usa.geojson"])):
        for f in files[:-1]:
            _touch(raw / f"testarea_{f}")
        ok, why = rr.fresh(by[name])
        assert not ok and "1 output(s) missing" in why and files[-1] in why
        _touch(raw / f"testarea_{files[-1]}")
        assert rr.fresh(by[name])[0]


def test_raw_files_are_never_refetched_because_another_file_is_newer(tmp_path):
    # Raw files are immutable: once the water file exists the step is done,
    # even if the land cover it was traced from is newer (the fetcher would
    # refuse to overwrite it anyway)
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    now = time.time()
    _touch(by["04"].outputs[0], now - 100)
    _touch(by["04s"].outputs[0], now)
    assert rr.fresh(by["04"])[0] and rr.fresh(by["04s"])[0]
    assert all(not s.inputs for s in by.values() if s.phase == "fetch")


def test_footprint_merge_without_a_footprints_block_follows_the_build_rule(tmp_path):
    # A config with no "footprints" block has nothing the merge could be
    # checked against: 01b keeps the rule of every derived file (redone when a
    # source file or the config is newer). It is not retried either way
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    merge = by["01b"]
    assert merge.cmd == ["scripts/01b_merge_footprints.py"] and merge.phase == "build"
    assert merge.retries == 0 and merge.done is None  # not a download: a failure won't go away by waiting
    now = time.time()
    for p in by["01"].outputs:
        _touch(p, now - 100)
    assert not rr.fresh(merge)[0]  # no composite yet
    _touch(merge.outputs[0], now - 50)
    assert rr.fresh(merge)[0]
    _touch(by["01"].outputs[-1], now - 10)  # the OSM buildings were fetched again
    ok, why = rr.fresh(merge)
    assert not ok and "newer" in why and "buildings_osm.json" in why
    _touch(merge.outputs[0], now - 5)
    assert rr.fresh(merge)[0]
    _touch(tmp_path / "config" / "testarea.json", now)
    ok, why = rr.fresh(merge)
    assert not ok and "newer" in why and "testarea.json" in why


# A config that merges its footprints, as Media's does
MERGED = {**CFG, "footprints": {"sources": ["microsoft", "dvrpc"], "split_with_osm": True},
          "wgs84_to_nad83_m": [0.4, -1.02]}


def _merged_area(root, cfg=MERGED, t=None, ground=False):
    """The three building downloads and the footprint file 01b makes of them,
    with the metadata it records: each input's checksum, the merge
    parameters and the datum shift, and with ground=True the checksum of the
    ground the merge was cut to (files merged before that record have
    none). Returns the planned 01b step."""
    from pixelmedia import footprints, sources
    from pixelmedia.projection import render_ground_polygon

    a = cfg["name"]
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    inputs = []
    for name, role in ((f"{a}_buildings_microsoft.geojson", "base outlines"),
                       (f"{a}_buildings_dvrpc.geojson", "fill-in outlines"),
                       (f"{a}_buildings_osm.json", "cut lines and tags")):
        (raw / name).write_text(f"the bytes of {name}")
        inputs.append({"file": f"data/raw/{name}", "role": role, "features": 3,
                       "sha256": hashlib.sha256((raw / name).read_bytes()).hexdigest()})
    out = root / "data" / "processed" / f"{a}_buildings.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    cut_to = {"ground_sha256": sources.ground_sha256(render_ground_polygon(cfg))} if ground else {}
    out.write_text(json.dumps({"type": "FeatureCollection", "metadata": {
        "area": a, "wgs84_to_nad83_m": cfg.get("wgs84_to_nad83_m"), **cut_to, "inputs": inputs,
        "parameters": footprints.parameters(cfg), "counts": {"footprints": 0}}, "features": []}))
    if t is not None:
        os.utime(out, (t, t))
    return {s.name: s for s in rr.fetch_steps(cfg, root)}["01b"]


def test_footprint_merge_is_done_when_the_file_matches_its_inputs_whatever_the_times(tmp_path):
    # An edit of the area config used to make 01b due (the config was newer);
    # 01b then wrote the same bytes under a new time, and every cached step of
    # the scene build started over (review of Nov. 24, RI-01)
    now = time.time()
    merge = _merged_area(tmp_path, t=now - 1000)
    assert merge.done is not None and merge.retries == 0 and merge.phase == "build"
    assert rr.fresh(merge) == (True, "footprint file matches its 3 inputs, the merge parameters and the datum shift")
    # the config is edited (a photo setting, say): newer than the footprint file, and nothing to redo
    _touch(tmp_path / "config" / "testarea.json", now)
    assert rr.fresh(merge)[0]
    # a download is written again with the same bytes: newer, and nothing to redo
    raw = tmp_path / "data" / "raw" / "testarea_buildings_dvrpc.geojson"
    raw.write_bytes(raw.read_bytes())
    os.utime(raw, (now + 50, now + 50))
    assert rr.fresh(merge)[0]


def test_footprint_merge_is_redone_when_an_input_has_other_bytes(tmp_path):
    merge = _merged_area(tmp_path)
    raw = tmp_path / "data" / "raw" / "testarea_buildings_osm.json"
    old = raw.stat()
    raw.write_text("the bytes of another OSM reply, the same length and time!"[:raw.stat().st_size].ljust(old.st_size))
    os.utime(raw, (old.st_atime, old.st_mtime))  # same size, same time: only the content says so
    ok, why = rr.fresh(merge)
    assert not ok and "testarea_buildings_osm.json" in why and "changed" in why
    raw.unlink()
    ok, why = rr.fresh(merge)
    assert not ok and "testarea_buildings_osm.json" in why and "missing" in why


@pytest.mark.parametrize("change, said", [
    ({"footprints": {"sources": ["microsoft", "dvrpc"], "split_with_osm": True, "params": {"min_area_m2": 20}}},
     "merge parameters changed: min_area_m2"),
    ({"wgs84_to_nad83_m": [0.4, -1.0]}, "datum shift"),
    ({"wgs84_to_nad83_m": None}, "datum shift"),
    ({"footprints": {"sources": ["microsoft"], "split_with_osm": True}}, "merged from"),      # a source dropped
    ({"footprints": {"sources": ["dvrpc", "microsoft"], "split_with_osm": True}}, "merged from"),  # another base
    ({"footprints": {"sources": ["microsoft", "dvrpc"], "split_with_osm": False}}, "merged from"),  # no cuts wanted
    ({"footprints": {"sources": ["microsoft", "dvrpc"], "split_with_osm": True, "params": {"min_m2": 20}}},
     "unknown footprints params"),
])
def test_footprint_merge_is_redone_when_the_config_asks_for_another_merge(tmp_path, change, said):
    _merged_area(tmp_path)  # merged under MERGED's settings
    merge = {s.name: s for s in rr.fetch_steps({**MERGED, **change}, tmp_path)}["01b"]
    ok, why = rr.fresh(merge)
    assert not ok and said in why, why


@pytest.mark.parametrize("change", [
    {"photo_tone": {"pavement": 140}}, {"lawn_landcover": {"texture": 3.0}}, {"qa": {"needle_min_h_m": 10}},
    {"label": "Another label"}, {"footprints": {"sources": ["microsoft", "dvrpc"], "split_with_osm": True,
                                                "params": {"min_area_m2": 12.0}}},  # the default, spelled out
])
def test_footprint_merge_stays_done_when_the_config_changes_elsewhere(tmp_path, change):
    _merged_area(tmp_path)
    merge = {s.name: s for s in rr.fetch_steps({**MERGED, **change}, tmp_path)}["01b"]
    assert rr.fresh(merge)[0]


def test_a_footprint_file_that_records_nothing_is_merged_again(tmp_path):
    merge = _merged_area(tmp_path)
    out = merge.outputs[0]
    out.unlink()
    ok, why = rr.fresh(merge)
    assert not ok and "no footprint file" in why
    for text in ("x", json.dumps({"type": "FeatureCollection", "features": []}),
                 json.dumps({"type": "FeatureCollection", "metadata": {"inputs": "three"}, "features": []})):
        out.write_text(text)
        ok, why = rr.fresh(merge)
        assert not ok and "records no inputs" in why, text


# ---------------------------------------------------------------- the ground the data was cut to
#
# The merge keeps the outlines that touch the ground the kept frames show, and the downloads are cut to the
# box of that ground. An edit that moves the frames (the camera, the frame size, a higher max_height_m, the
# clip switches, projection_origin) left a footprint file cut to other ground, with the fetch and the merge
# both called done (review of the fix round, R-infra-06: 8 of 14 edits tried).

# An area whose frames follow from its config alone (no boundary file)
FRAMED = {**MERGED, "clip_to_city": False, "bbox_wgs84": [-75.3920, 39.9190, -75.3860, 39.9226], "max_height_m": 60,
          "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024}}
MOVED = [
    {"camera": {**FRAMED["camera"], "view_bearing_deg": 45}}, {"camera": {**FRAMED["camera"], "elevation_deg": 35}},
    {"camera": {**FRAMED["camera"], "meters_per_pixel": 0.35}}, {"camera": {**FRAMED["camera"], "frame_px": 512}},
    {"max_height_m": 400}, {"bbox_wgs84": [-75.3920, 39.9190, -75.3860, 39.9256]},
    {"projection_origin": [-75.3880, 39.9208]},
]


@pytest.mark.parametrize("change", MOVED)
def test_footprint_merge_is_redone_when_the_frames_show_other_ground(tmp_path, change):
    merge = _merged_area(tmp_path, FRAMED, ground=True)
    assert rr.fresh(merge) == (True, "footprint file matches its 3 inputs, the merge parameters, the datum shift "
                                     "and the ground of the frames")
    moved = {s.name: s for s in rr.fetch_steps({**FRAMED, **change}, tmp_path)}["01b"]
    ok, why = rr.fresh(moved)
    assert not ok and why == "the footprint file was cut to other ground than the frames show now"


@pytest.mark.parametrize("change", [{"photo_tone": {"pavement": 140}}, {"qa": {"needle_min_h_m": 10}},
                                    {"max_height_m": 60.0}, {"label": "Another label"}])
def test_footprint_merge_stays_done_while_the_frames_show_the_same_ground(tmp_path, change):
    _merged_area(tmp_path, FRAMED, ground=True)
    merge = {s.name: s for s in rr.fetch_steps({**FRAMED, **change}, tmp_path)}["01b"]
    assert rr.fresh(merge)[0]


@pytest.mark.parametrize("change", MOVED[:3])
def test_a_footprint_file_that_does_not_record_its_ground_is_judged_as_before(tmp_path, change):
    # Files merged before the record existed (Media's, until 01b runs again): nothing to compare
    _merged_area(tmp_path, FRAMED)
    merge = {s.name: s for s in rr.fetch_steps({**FRAMED, **change}, tmp_path)}["01b"]
    assert rr.fresh(merge) == (True, "footprint file matches its 3 inputs, the merge parameters and the datum shift")


def test_a_ground_that_cannot_be_computed_yet_leaves_the_merge_to_do(tmp_path):
    # An area clipped to a boundary that is not fetched yet (04l comes first in a run; --plan asks before it)
    _merged_area(tmp_path, FRAMED, ground=True)
    merge = {s.name: s for s in rr.fetch_steps({**FRAMED, "camera": {}}, tmp_path)}["01b"]
    ok, why = rr.fresh(merge)
    assert not ok and why.startswith("the ground of the frames cannot be computed")


def _fetched(root, cfg, step, bbox="same"):
    """The files a fetch step leaves, and their manifest entries with the extent they were fetched for."""
    from pixelmedia.projection import render_extent_wgs84

    manifest = root / "data" / "raw" / "MANIFEST.json"
    entries = json.loads(manifest.read_text()) if manifest.exists() else {}
    for p in step.outputs:
        _touch(p)
        entries[p.name] = {} if bbox is None else {"bbox_wgs84": render_extent_wgs84(cfg) if bbox == "same" else bbox}
    manifest.write_text(json.dumps(entries))


def test_a_download_made_for_another_extent_stops_the_run(tmp_path):
    by = {s.name: s for s in rr.fetch_steps(FRAMED, tmp_path)}
    for name in ("01", "02", "04f"):
        _fetched(tmp_path, FRAMED, by[name])
        assert rr.fresh(by[name]) == (True, "outputs exist, fetched for the extent of today's frames")
    # the frames move: the files on disk were fetched for another box. The fetch script would refuse them
    # (sources.already_fetched) but was never run, because its files exist
    turned = {**FRAMED, "camera": {**FRAMED["camera"], "view_bearing_deg": 45}}
    by = {s.name: s for s in rr.fetch_steps(turned, tmp_path)}
    for name, file in (("01", "testarea_buildings_microsoft.geojson"), ("02", "testarea_trees.geojson"),
                       ("04f", "testarea_landuse.geojson")):
        ok, why = rr.fresh(by[name])
        assert not ok and why.startswith(f"{file} was fetched for bbox [-75.") and "Delete" in why
    # running the script cannot repair that (raw files are never overwritten): the run stops, at once and
    # without the retries of a network failure
    ex, waits = FakeExec(tmp_path), []
    with pytest.raises(rr.StepFailed, match="step 02.*testarea_trees.geojson was fetched for bbox"):
        rr.run_steps([by["02"]], ex, sleep=waits.append)
    assert ex.calls == [] and waits == []
    # the file deleted: the step is a fetch to do like any other, and the script records the new extent
    by["02"].outputs[0].unlink()
    assert rr.fresh(by["02"]) == (False, f"1 output(s) missing, e.g. {by['02'].outputs[0]}")
    ran = []
    rr.run_steps([by["02"]], lambda step: ran.append(step.name) or _fetched(tmp_path, turned, step) or 0)
    assert ran == ["02"] and rr.fresh(by["02"])[0]


def test_an_extent_is_compared_as_the_fetch_scripts_compare_it(tmp_path):
    from pixelmedia.projection import render_extent_wgs84

    step = {s.name: s for s in rr.fetch_steps(FRAMED, tmp_path)}["02"]
    extent = render_extent_wgs84(FRAMED)
    # to seven decimals, as sources.already_fetched does
    _fetched(tmp_path, FRAMED, step, bbox=[round(v, 7) for v in extent])
    assert rr.fresh(step)[0]
    _fetched(tmp_path, FRAMED, step, bbox=[extent[0] + 2e-7, *extent[1:]])
    assert not rr.fresh(step)[0]
    # an entry without an extent, and a file the manifest does not know, are taken as they were: on disk is done
    _fetched(tmp_path, FRAMED, step, bbox=None)
    assert rr.fresh(step) == (True, "outputs exist")
    (tmp_path / "data" / "raw" / "MANIFEST.json").unlink()
    assert rr.fresh(step) == (True, "outputs exist")
    # ... also for a config whose frames cannot be computed: nothing to compare with
    _fetched(tmp_path, FRAMED, step)
    bare = {s.name: s for s in rr.fetch_steps({**FRAMED, "camera": {}}, tmp_path)}["02"]
    assert rr.fresh(bare)[0] and "not compared" in rr.fresh(bare)[1]


def test_the_boundary_and_the_steps_with_checks_of_their_own_are_not_compared_with_the_frames_extent(tmp_path):
    by = {s.name: s for s in rr.fetch_steps(FRAMED, tmp_path)}
    # the boundary is fetched for a box of its own (projection.CITY_FETCH_BBOX), the same for every area
    _fetched(tmp_path, FRAMED, by["04l"], bbox=[-75.46, 39.86, -75.32, 39.98])
    assert by["04l"].done is None and rr.fresh(by["04l"]) == (True, "outputs exist")
    assert by["03"].done is not None and by["04c"].done is not None and by["01b"].done is not None
    compared = sorted(s.name for s in by.values() if s.phase == "fetch" and s.outputs and s.done is not None)
    assert compared == ["01", "02", "04", "04b", "04d", "04e", "04f", "04g", "04h", "04i", "04j", "04k", "04s"]


def test_data_check_medias_footprint_file_is_current():
    # Media's composite on this machine, if it is here: merged from the
    # downloads on disk under the config's settings (the review recomputed
    # the three checksums: all match). A data check: see the top of this file
    cfg = load_config("media_borough")
    merge = {s.name: s for s in rr.fetch_steps(cfg, REPO_ROOT)}["01b"]
    if not merge.outputs[0].exists():
        pytest.skip("the footprint file is not on this machine (scripts/01b_merge_footprints.py)")
    data_check(*rr.fresh(merge))


def test_scene_rebuilds_when_the_footprints_or_the_land_cover_change(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    scene = by["05"]
    now = time.time()
    for p in scene.inputs:
        _touch(p, now - 100)
    for p in scene.outputs:
        _touch(p, now - 50)
    assert rr.fresh(scene)[0]
    for changed in (by["01b"].outputs[0], by["04s"].outputs[0]):
        _touch(changed, now)
        ok, why = rr.fresh(scene)
        assert not ok and changed.name in why
        _touch(changed, now - 100)
    assert rr.fresh(scene)[0]


def test_imagery_is_done_when_the_manifest_records_it(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    assert by["03"].outputs == []  # tiles are shared between areas; the manifest entry is the area's record
    m = tmp_path / "data" / "raw" / "MANIFEST.json"
    assert not rr.fresh(by["03"])[0]  # no manifest at all
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({}))
    assert not rr.fresh(by["03"])[0]
    # Another imagery service's entry (the original pipeline's) is not this area's imagery
    m.write_text(json.dumps({"imagery/testarea/CityImagery_2024_3in/19": {}}))
    ok, why = rr.fresh(by["03"])
    assert not ok and "imagery/testarea/PEMA_2021/19" in why
    m.write_text(json.dumps({imagery.manifest_key(CFG): {}}))
    assert rr.fresh(by["03"]) == (True, "manifest has imagery/testarea/PEMA_2021/19")


def _imagery(root, entry, tiles, key="imagery/media_borough/PEMA_2021/19", markers=()):
    """A manifest with the area's imagery entry, and these tiles (x, y) on disk; markers: tiles (x, y) the
    source does not cover, for which 03 leaves an empty <y>_<x>.none."""
    m = root / "data" / "raw" / "MANIFEST.json"
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({key: entry}))
    folder = root / "data" / "raw" / "imagery" / key.split("/")[2] / key.split("/")[3]
    folder.mkdir(parents=True, exist_ok=True)
    for x, y in tiles:
        (folder / f"{y}_{x}.jpg").write_text("x")
    for x, y in markers:
        (folder / f"{y}_{x}.none").touch()
    return folder


# The tiles of a 3 x 2 range, as 03 names them: <y>_<x>.jpg
RANGE = {"tile_x_range": [10, 12], "tile_y_range": [20, 21]}
SIX = [(x, y) for y in (20, 21) for x in (10, 11, 12)]
ENTRY = {**RANGE, "tile_count": 6, "tiles_without_coverage": 0}


@pytest.fixture
def six_tiles(monkeypatch):
    """An area that needs the six tiles of RANGE: what imagery.area_tiles and imagery.tile_range make of the
    config (for Media 1,279 tiles in a range of 1,936; the borough's boundary is not needed here)."""
    needed = list(SIX)
    monkeypatch.setattr(imagery, "area_tiles", lambda cfg: list(needed))
    monkeypatch.setattr(imagery, "tile_range", lambda cfg: (10, 12, 20, 21))
    return needed


def test_media_imagery_is_judged_by_the_pema_manifest_entry(tmp_path, six_tiles):
    step = {s.name: s for s in rr.fetch_steps(_media(), tmp_path)}["03"]
    _imagery(tmp_path, ENTRY, SIX, key="imagery/media_borough/PEMA_2021/18")  # another zoom
    assert not rr.fresh(step)[0]
    _imagery(tmp_path, ENTRY, SIX)
    assert rr.fresh(step) == (True, "manifest has imagery/media_borough/PEMA_2021/19 and the 6 tiles the area "
                                    "needs are on disk")


def test_imagery_is_not_done_while_a_tile_the_area_needs_is_missing(tmp_path, six_tiles):
    # A tile missing from disk became grey ground without an error: the
    # readers take a missing tile of a clipped area to lie outside the fetched
    # ground, and the runner called the step done as soon as the manifest had
    # its entry (review of Nov. 24, RI-05)
    step = {s.name: s for s in rr.fetch_steps(_media(), tmp_path)}["03"]
    folder = _imagery(tmp_path, ENTRY, SIX[:-1])
    ok, why = rr.fresh(step)
    assert not ok and why == "5 of 6 imagery tiles on disk (data/raw/imagery/PEMA_2021/19)"
    (folder / "21_12.jpg").write_text("x")
    assert rr.fresh(step)[0]
    # a download in progress and a tile outside the range are not tiles of this area
    (folder / "21_12.jpg").unlink()
    for name in ("21_12.jpg.part", "22_12.jpg", "21_13.jpg"):
        (folder / name).write_text("x")
    assert not rr.fresh(step)[0]


def test_a_tile_of_another_area_does_not_stand_in_for_one_this_area_needs(tmp_path, six_tiles):
    # The step counted the pictures inside the box of the manifest's range, and a clipped area needs only
    # some tiles of its box: Media 1,279 of 1,936. A neighbouring area's tile in one of the other cells (the
    # folder is shared) made up for a missing one (review of the fix round, R-infra-05)
    six_tiles[:] = SIX[:4]  # the area needs four tiles of the six in its box
    step = {s.name: s for s in rr.fetch_steps(_media(), tmp_path)}["03"]
    entry = {**RANGE, "tile_count": 4, "tiles_without_coverage": 0}
    folder = _imagery(tmp_path, entry, SIX)  # all six on disk: more than it needs is another area's business
    assert rr.fresh(step)[0]
    (folder / "20_10.jpg").unlink()  # one of its four goes; four pictures are still in the box
    ok, why = rr.fresh(step)
    assert not ok and why == "3 of 4 imagery tiles on disk (data/raw/imagery/PEMA_2021/19)"


def test_a_picture_of_no_bytes_is_no_tile(tmp_path, six_tiles):
    # What a download that was cut off, or a full disk, leaves behind
    step = {s.name: s for s in rr.fetch_steps(_media(), tmp_path)}["03"]
    folder = _imagery(tmp_path, ENTRY, SIX)
    assert rr.fresh(step)[0]
    (folder / "20_11.jpg").write_bytes(b"")
    ok, why = rr.fresh(step)
    assert not ok and why == "5 of 6 imagery tiles on disk (data/raw/imagery/PEMA_2021/19)"


def test_tiles_without_coverage_are_on_disk_as_markers(tmp_path, six_tiles):
    # 03 writes no picture for a tile its source files do not cover, only an empty <y>_<x>.none
    step = {s.name: s for s in rr.fetch_steps(_media(), tmp_path)}["03"]
    entry = {**RANGE, "tile_count": 6, "tiles_without_coverage": 2}
    _imagery(tmp_path, entry, SIX[:4], markers=SIX[4:])
    assert rr.fresh(step) == (True, "manifest has imagery/media_borough/PEMA_2021/19 and the 6 tiles the area "
                                    "needs are on disk")
    # neither a picture nor a marker: missing, whatever the manifest counts
    _imagery(tmp_path / "b", entry, SIX[:4], markers=SIX[4:5])
    ok, why = rr.fresh({s.name: s for s in rr.fetch_steps(_media(), tmp_path / "b")}["03"])
    assert not ok and why.startswith("5 of 6 imagery tiles on disk")


def test_an_imagery_entry_without_a_count_is_taken_at_its_word(tmp_path, six_tiles):
    # The original pipeline's entries (a tile server's downloads) recorded no count: nothing to compare
    step = {s.name: s for s in rr.fetch_steps(_media(), tmp_path)}["03"]
    for entry in ({}, {"tile_count": 6}, RANGE):
        _imagery(tmp_path, entry, [])
        assert rr.fresh(step) == (True, "manifest has imagery/media_borough/PEMA_2021/19"), entry


def test_an_imagery_entry_made_for_other_frames_is_fetched_again(tmp_path, six_tiles):
    # The scene build and the no-data mask read the tile range from the manifest entry: an entry written for
    # the frames of another camera is 03's to write again, even when every tile of today's frames is on disk
    step = {s.name: s for s in rr.fetch_steps(_media(), tmp_path)}["03"]
    for entry in ({**ENTRY, "tile_x_range": [9, 12]}, {**ENTRY, "tile_y_range": [20, 22]}, {**ENTRY, "tile_count": 5}):
        _imagery(tmp_path, entry, SIX)
        ok, why = rr.fresh(step)
        assert not ok and why.startswith("imagery/media_borough/PEMA_2021/19 in the manifest is for other frames"), why


def test_the_tiles_are_looked_for_in_the_folder_of_the_configs_zoom(tmp_path, six_tiles):
    cfg = {**_media(), "imagery_zoom": 18}
    step = {s.name: s for s in rr.fetch_steps(cfg, tmp_path)}["03"]
    _imagery(tmp_path, ENTRY, SIX, key="imagery/media_borough/PEMA_2021/18")
    assert rr.fresh(step) == (True, "manifest has imagery/media_borough/PEMA_2021/18 and the 6 tiles the area "
                                    "needs are on disk")
    # the same entry with its tiles in the folder of the default zoom: none of them is this area's
    (tmp_path / "data" / "raw" / "imagery" / "PEMA_2021" / "18").rename(tmp_path / "data" / "raw" / "imagery" /
                                                                         "PEMA_2021" / "19")
    ok, why = rr.fresh(step)
    assert not ok and why == "0 of 6 imagery tiles on disk (data/raw/imagery/PEMA_2021/18)"


def test_tiles_that_cannot_be_listed_leave_the_step_to_do(tmp_path, monkeypatch):
    # An area clipped to a boundary that is not fetched yet: 04l runs first; --plan asks before it
    def no_boundary(cfg):
        raise FileNotFoundError("city_limits.geojson is missing")

    monkeypatch.setattr(imagery, "area_tiles", no_boundary)
    step = {s.name: s for s in rr.fetch_steps(_media(), tmp_path)}["03"]
    _imagery(tmp_path, ENTRY, SIX)
    ok, why = rr.fresh(step)
    assert not ok and why.startswith("the tiles the area needs cannot be listed")


def test_data_check_medias_imagery_is_complete():
    # A data check: see the top of this file
    cfg = load_config("media_borough")
    manifest = REPO_ROOT / "data" / "raw" / "MANIFEST.json"
    if not manifest.exists() or imagery.manifest_key(cfg) not in json.loads(manifest.read_text()):
        pytest.skip("Media's imagery is not on this machine (scripts/03_fetch_imagery.py)")
    step = {s.name: s for s in rr.fetch_steps(cfg, REPO_ROOT)}["03"]
    ok, why = rr.fresh(step)
    data_check(ok and why.endswith("tiles the area needs are on disk"), why)


# ---------------------------------------------------------------- code is an input


SKELETON = {
    "scripts/05_build_scene.py": "from pixelmedia import roofs\nfrom pixelmedia.projection import load_config\n\n\n"
                                 "def lawn_step():\n    from pixelmedia import lawns\n",
    "scripts/06_render.py": "from pixelmedia.browser_render import Renderer\n"
                            "from pixelmedia.projection import load_config\n",
    "scripts/09_check_alignment.py": "from pixelmedia.projection import load_config\nfrom pixelmedia.qa import "
                                     "alignment_failed\n",
    "scripts/18_qa_scan.py": "from pixelmedia.qa_scan import scan_report\nimport pixelmedia.footprints\n",
    "src/pixelmedia/__init__.py": "",
    "src/pixelmedia/roofs.py": "from . import lidar\nfrom .projection import REPO_ROOT\n",
    "src/pixelmedia/lidar.py": "import numpy\n",
    "src/pixelmedia/lawns.py": "",
    "src/pixelmedia/projection.py": "import json\n",
    "src/pixelmedia/browser_render.py": "",
    "src/pixelmedia/qa.py": "",
    "src/pixelmedia/qa_scan.py": "",
    "src/pixelmedia/footprints.py": "from . import sources\n",
    "src/pixelmedia/sources.py": "from .projection import REPO_ROOT\n",
    # runs after the drawing: no step before the GPU reads it
    "src/pixelmedia/waterpaint.py": "from . import sources\n",
    "render/render.js": "", "render/index.html": "", "render/vendor/three.module.js": "",
}


def _skeleton(root, t):
    for rel, text in SKELETON.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, (t, t))


def _built(root, cfg, t):
    """Every input of every step at time t, every output of the steps before the GPU after it, in step order."""
    _skeleton(root, t)
    steps = rr.plan(cfg, root, FRAMES, _opts())
    for s in steps:
        for p in s.inputs:
            if not p.exists():
                _touch(p, t)
    for k, s in enumerate(steps):
        if s.phase in ("fetch", "build", "check"):
            for p in s.outputs:
                _touch(p, t + 100 + k)
    return steps


def _todo(root, cfg):
    return {s.name: rr.fresh(s)[1] for s in rr.plan(cfg, root, FRAMES, _opts())
            if s.phase in ("build", "check") and s.name != "01b" and not rr.fresh(s)[0]}


def test_a_scripts_code_is_the_script_and_every_module_it_reaches(tmp_path):
    _skeleton(tmp_path, time.time())
    code = _rel(rr.code_inputs(tmp_path, "scripts/05_build_scene.py"), tmp_path)
    # imported at the top, imported inside a function, and reached through another module (roofs -> lidar)
    assert code == ["scripts/05_build_scene.py", "src/pixelmedia/__init__.py", "src/pixelmedia/lawns.py",
                    "src/pixelmedia/lidar.py", "src/pixelmedia/projection.py", "src/pixelmedia/roofs.py"]
    assert _rel(rr.code_inputs(tmp_path, "scripts/18_qa_scan.py"), tmp_path) == [
        "scripts/18_qa_scan.py", "src/pixelmedia/__init__.py", "src/pixelmedia/footprints.py",
        "src/pixelmedia/projection.py", "src/pixelmedia/qa_scan.py", "src/pixelmedia/sources.py"]
    # a script that is not there has no code to watch; one that does not parse is watched by itself
    assert rr.code_inputs(tmp_path, "scripts/99_missing.py") == []
    (tmp_path / "scripts" / "06_render.py").write_text("from pixelmedia import (\n")
    assert _rel(rr.code_inputs(tmp_path, "scripts/06_render.py"), tmp_path) == ["scripts/06_render.py"]


def test_steps_before_the_gpu_are_redone_when_their_code_changes(tmp_path):
    # The runner called the scene, the renders and the checks done after any
    # edit of the build script, the renderer or the package: it would have
    # gated and drawn stale frames (review of Nov. 24, RI-02)
    now = time.time()
    _built(tmp_path, CFG, now - 1000)
    assert _todo(tmp_path, CFG) == {}
    later = iter(range(1, 100))

    def edit(rel):
        t = now + next(later)
        os.utime(tmp_path / rel, (t, t))

    edit("src/pixelmedia/waterpaint.py")  # no step before the GPU runs it
    assert _todo(tmp_path, CFG) == {}
    edit("render/render.js")
    todo = _todo(tmp_path, CFG)
    assert set(todo) == {"06_color", "06_mask"} and all("render.js" in why for why in todo.values())
    _built(tmp_path, CFG, now - 1000)
    edit("render/vendor/three.module.js")
    assert set(_todo(tmp_path, CFG)) == {"06_color", "06_mask"}
    _built(tmp_path, CFG, now - 1000)
    (tmp_path / "render" / ".DS_Store").write_text("left by a file manager, newer than every render")
    assert _todo(tmp_path, CFG) == {}
    _built(tmp_path, CFG, now - 1000)
    edit("src/pixelmedia/lidar.py")  # reached by the scene build only, through roofs
    todo = _todo(tmp_path, CFG)
    assert set(todo) == {"05"} and "lidar.py" in todo["05"]
    _built(tmp_path, CFG, now - 1000)
    edit("scripts/05_build_scene.py")
    assert set(_todo(tmp_path, CFG)) == {"05"}
    _built(tmp_path, CFG, now - 1000)
    edit("src/pixelmedia/qa_scan.py")
    assert set(_todo(tmp_path, CFG)) == {"18"}
    _built(tmp_path, CFG, now - 1000)
    edit("src/pixelmedia/qa.py")
    assert set(_todo(tmp_path, CFG)) == {"09"}
    _built(tmp_path, CFG, now - 1000)
    edit("src/pixelmedia/projection.py")  # every step loads the config through it
    assert set(_todo(tmp_path, CFG)) == {"05", "06_color", "06_mask", "09", "18"}


def test_the_checks_are_redone_when_the_settings_they_read_change(tmp_path):
    now = time.time()
    pinned = {**CFG, "facade_attrs": {"landmarks": "config/media_landmarks.json"}}
    _built(tmp_path, pinned, now - 1000)
    assert _todo(tmp_path, pinned) == {}
    for k, (rel, due) in enumerate([
            ("config/media_landmarks.json", {"05"}), ("config/roof_shapes.json", {"05"}),
            ("config/ground_fills.json", {"05"}), ("config/photo_overrides.json", {"05"}),
            ("data/raw/MANIFEST.json", {"05"}), ("data/raw/city_limits.geojson", {"05"}),
            ("config/testarea.json", {"05", "18"})]):  # the needle thresholds live in the area config
        _built(tmp_path, pinned, now - 1000)
        os.utime(tmp_path / rel, (now + k, now + k))
        assert set(_todo(tmp_path, pinned)) == due, rel


def test_the_scene_is_redone_when_the_landmarks_kept_on_this_machine_change(tmp_path):
    # The build makes one list of the landmark file's entries and those of the file of the same name in the
    # folder "local" beside it, which git ignores (facade_attrs.load_landmarks). The runner watched the tracked
    # file alone: an edit of the other left the scene "fresh" (review of C2, R-cp-10)
    from pixelmedia.facade_attrs import local_landmark_file

    now = time.time()
    pinned = {**CFG, "facade_attrs": {"landmarks": "config/media_landmarks.json"}}
    local = local_landmark_file(tmp_path / "config" / "media_landmarks.json")
    assert local == tmp_path / "config" / "local" / "media_landmarks.json"

    def watching(cfg):
        return [s.name for s in rr.plan(cfg, tmp_path, FRAMES, _opts()) if local in s.inputs]

    # a machine without such a file: nothing more is watched, and the plan makes no file up
    _built(tmp_path, pinned, now - 1000)
    assert watching(pinned) == [] and not local.exists() and _todo(tmp_path, pinned) == {}
    # with one: an input of the scene build and of no other step, wherever the config names the tracked file
    _touch(local, now - 1000)
    assert watching(pinned) == ["05"] and watching(CFG) == []
    scene = {s.name: s for s in rr.plan(pinned, tmp_path, FRAMES, _opts())}["05"]
    at = scene.inputs.index(tmp_path / "config" / "media_landmarks.json")
    assert scene.inputs[at + 1] == local, "the two files of one list stand together"
    assert _todo(tmp_path, pinned) == {}, "written before the scene was built: nothing is due"
    os.utime(local, (now, now))
    todo = _todo(tmp_path, pinned)
    assert set(todo) == {"05"} and todo["05"] == f"input newer than outputs: {local}"
    # the build run again (its outputs newer than the file): done
    for p in scene.outputs:
        os.utime(p, (now + 5, now + 5))
    assert "05" not in _todo(tmp_path, pinned)
    # a landmark file named by its whole path is read the same way (facade_attrs.load_layers)
    whole = {**CFG, "facade_attrs": {"landmarks": str(tmp_path / "config" / "media_landmarks.json")}}
    assert watching(whole) == ["05"]


def test_the_repaint_is_redone_when_the_scene_build_writes_new_water_bodies(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    assert tmp_path / "data" / "processed" / "testarea_water_bodies.geojson" in by["10"].inputs


def test_the_repaint_is_redone_when_its_settings_change(tmp_path):
    # "repaint_river": false leaves the river's polygons out of the repaint, and the hold list says which
    # invented-water flags stay as drawn: both change what step 10 writes, and neither was an input of it.
    # After the first drawing an edit of the config left the ribbon over the creek where it was (R-infra-07)
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    repaint, scan = by["10"], by["10b"]
    assert _rel(repaint.inputs, tmp_path) == [
        "output/testarea/joint/run1/result.json", "data/processed/testarea_water_bodies.geojson",
        "config/testarea.json", "config/invented_water_holds.json"]
    now = time.time()
    for p in repaint.inputs:
        _touch(p, now - 100)
    _touch(repaint.outputs[0], now - 50)
    _touch(scan.outputs[0], now - 40)
    assert rr.fresh(repaint)[0] and rr.fresh(scan)[0]
    for edited in ("config/testarea.json", "config/invented_water_holds.json"):
        os.utime(tmp_path / edited, (now, now))
        ok, why = rr.fresh(repaint)
        assert not ok and edited.split("/")[1] in why
        os.utime(tmp_path / edited, (now - 100, now - 100))
    assert rr.fresh(repaint)[0]
    # the repaint written again, the scan of invented water follows it
    _touch(repaint.outputs[0], now)
    assert not rr.fresh(scan)[0]


def test_the_real_scripts_reach_the_modules_they_run():
    scene = {p.name for p in rr.code_inputs(REPO_ROOT, "scripts/05_build_scene.py")}
    assert {"05_build_scene.py", "roofs.py", "trees.py", "facade_attrs.py", "trueortho.py", "shadows.py",
            "phototone.py", "lawns.py", "lidar.py", "photogrid.py", "reviewed.py", "projection.py"} <= scene
    render = {p.name for p in rr.code_inputs(REPO_ROOT, "scripts/06_render.py")}
    assert {"06_render.py", "browser_render.py", "projection.py", "scenes.py"} <= render and "roofs.py" not in render
    assert "qa_scan.py" in {p.name for p in rr.code_inputs(REPO_ROOT, "scripts/18_qa_scan.py")}
    assert "qa.py" in {p.name for p in rr.code_inputs(REPO_ROOT, "scripts/09_check_alignment.py")}


def test_lidar_fetch_skipped_once_the_grid_is_cached(tmp_path):
    # Raw tiles may have been pruned: a valid grid means 05 never reads them
    import numpy as np

    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    ok, why = rr.fresh(by["04c"])
    assert not ok and "testarea_tiles.txt" in why
    grid = tmp_path / "data" / "processed" / "testarea_lidar_grid.npz"
    grid.parent.mkdir(parents=True)
    np.savez(grid, dsm=0, ground=0, origin=0)  # a grid from before "struct": 05 would regrid from the tiles
    assert not rr.fresh(by["04c"])[0]
    np.savez(grid, dsm=0, ground=0, origin=0, struct=0)
    assert rr.fresh(by["04c"]) == (True, "LiDAR grid cached")


def test_lidar_fetch_needs_every_listed_tile(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    lidar = tmp_path / "data" / "raw" / "lidar"
    lidar.mkdir(parents=True)
    (lidar / "testarea_tiles.txt").write_text("\n".join(TILES) + "\n")
    _touch(lidar / TILES[0])
    _touch(lidar / (TILES[1] + ".part"))  # a download in progress is not a tile
    ok, why = rr.fresh(by["04c"])
    assert not ok and "1 of 2" in why and TILES[1] in why
    _touch(lidar / TILES[1])
    assert rr.fresh(by["04c"]) == (True, "all 2 listed LiDAR tile(s) on disk")


def test_lidar_tiles_may_be_laz_or_las(tmp_path):
    # The 2024 tiles Media uses are compressed (.laz); the original
    # pipeline's were .las. The list holds file names and each is looked for
    # under its own name, the one the scene build opens
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    lidar = tmp_path / "data" / "raw" / "lidar"
    lidar.mkdir(parents=True)
    names = [TILES[0], "Philadelphia_1.las"]
    (lidar / "testarea_tiles.txt").write_text("\n".join(names) + "\n")
    _touch(lidar / TILES[0])
    _touch(lidar / "Philadelphia_1.laz")  # the listed .las is not there under that name
    assert not rr.fresh(by["04c"])[0]
    _touch(lidar / "Philadelphia_1.las")
    assert rr.fresh(by["04c"])[0]


def test_an_empty_lidar_tile_list_is_not_done(tmp_path):
    # A LiDAR area whose list names no tiles can't be gridded: stop at the
    # fetch instead of in the scene build
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    lidar = tmp_path / "data" / "raw" / "lidar"
    lidar.mkdir(parents=True)
    (lidar / "testarea_tiles.txt").write_text("\n")
    ok, why = rr.fresh(by["04c"])
    assert not ok and "lists no tiles" in why


def test_a_done_check_may_answer_with_a_plain_bool(tmp_path):
    assert rr.fresh(rr.Step(name="x", cmd=[], outputs=[], done=lambda: True)) == (True, "done")
    assert rr.fresh(rr.Step(name="x", cmd=[], outputs=[], done=lambda: False)) == (False, "not done")
    # the built-in checks answer truthy or falsy too, so callers can use them as booleans
    step = {s.name: s for s in rr.fetch_steps(CFG, tmp_path)}["03"]
    assert not step.done() and step.done().why


def test_build_step_reruns_when_an_input_is_newer(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    s = by["18"]
    now = time.time()
    for p in s.inputs:
        _touch(p, now - 100)
    for p in s.outputs:
        _touch(p, now - 50)
    assert rr.fresh(s)[0]
    _touch(s.inputs[0], now)
    ok, why = rr.fresh(s)
    assert not ok and "newer" in why


def test_render_step_needs_every_frame(tmp_path):
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    outs = {p.name for p in by["06_color"].outputs}
    assert {f"{f}.png" for f in FRAMES} <= outs and "mosaic.png" in outs
    assert {p.name for p in by["06_mask"].outputs} == {f"{f}.png" for f in FRAMES}


def test_gpu_launch_is_never_repeated(tmp_path):
    # Once call.json exists the launch counts as done even if renders are
    # newer: a second launch would pay twice. The runner warns instead.
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    s = by["15_launch"]
    now = time.time()
    _touch(s.outputs[0], now - 100)
    for p in s.inputs:
        _touch(p, now)
    assert rr.fresh(s)[0]


# ---------------------------------------------------------------- gates

# Reviewed hits as config/qa_exceptions.json lists them (made-up entries: a
# roof part of footprint 1204 and a LiDAR structure with no footprint)
EXC = {"match_m": 3.0, "match_h_m": 2.0,
       "needles": [{"id": "1204-3", "areas": ["media_borough"], "lonlat": [-75.391600, 39.920200], "h_m": 51.29},
                   {"id": "s77-0", "areas": ["media_borough"], "lonlat": [-75.384300, 39.916300], "h_m": 40.86}],
       "alignment": [{"area": "testarea", "frame": "frame_09_09"}]}


def _ident(xy):
    """local_xy -> lon/lat stand-in: 1 local m = 1e-5 degrees."""
    return (xy[0] * 1e-5, xy[1] * 1e-5)


def _gates(**kw):
    base = dict(area="testarea", alignment_rows=[], needles=[], scene_qa={"facade_match_rate": 0.99},
                exceptions=EXC, to_lonlat=_ident, run_frames=100, new_frames=80, budget_usd=15.0,
                facades_required=True)
    base.update(kw)
    return rr.evaluate_gates(**base)


def _row(frame, iou=1.0, shift=(0, 0), px=10000):
    return {"frame": frame, "iou": iou, "iou_1px": iou, "best_shift_px": list(shift), "building_px": px}


def test_clean_area_passes():
    g = _gates()
    assert g["pass"] and g["failures"] == []
    assert g["estimated_usd"] == pytest.approx(100 * rr.USD_PER_FRAME)


def test_alignment_fail_stops():
    g = _gates(alignment_rows=[_row("frame_01_01", iou=0.95), _row("frame_02_02", iou=0.95, px=100)])
    assert not g["pass"]
    assert [f["gate"] for f in g["failures"]] == ["alignment"]
    assert "frame_01_01" in g["failures"][0]["message"] and "frame_02_02" not in g["failures"][0]["message"]


def test_alignment_shift_stops_and_reviewed_frame_passes():
    assert not _gates(alignment_rows=[_row("frame_01_01", iou=0.985, shift=(4, 0))])["pass"]
    assert _gates(alignment_rows=[_row("frame_09_09", iou=0.95)])["pass"]


def test_missing_alignment_report_stops():
    g = _gates(alignment_rows=None)
    assert not g["pass"] and g["failures"][0]["gate"] == "alignment"


def test_unreviewed_needle_stops():
    n = {"id": "777-1", "h_m": 60.0, "local_xy": [100.0, 100.0], "area_m2": 9.0, "neighbor_max_m": 10.0}
    g = _gates(needles=[n])
    assert not g["pass"] and g["failures"][0]["gate"] == "needles" and "777-1" in g["failures"][0]["message"]


def test_reviewed_needle_by_id_only_in_its_areas():
    n = {"id": "1204-3", "h_m": 51.29, "local_xy": [0.0, 0.0]}
    assert _gates(area="media_borough", needles=[n])["pass"]
    # Same id in another area is a different part (ids aren't global)
    assert not _gates(area="testarea", needles=[n])["pass"]


def test_reviewed_needle_by_position_and_height_in_any_area():
    # Structure ids are renumbered per area: the same mast seen from a
    # neighbouring region has another id but the same place and height
    lon, lat = -75.384300, 39.916300
    n = {"id": "s12-0", "h_m": 41.5, "local_xy": [0.0, 0.0]}
    about_1m_east = lambda xy: (lon + 1e-5, lat)  # noqa: E731
    about_85m_east = lambda xy: (lon + 1e-3, lat)  # noqa: E731
    assert _gates(needles=[n], to_lonlat=about_1m_east)["pass"]
    assert not _gates(needles=[dict(n, h_m=48.0)], to_lonlat=about_1m_east)["pass"]  # not the same height
    assert not _gates(needles=[n], to_lonlat=about_85m_east)["pass"]


def test_a_real_spire_passes_the_gate_through_a_reviewed_exception():
    # The scan finds a steeple built up in steps as one stack (qa_scan); a
    # person looks at it once, and the entry they add covers it by where it
    # stands and how tall it is, since prisms are renumbered by every build
    from pixelmedia.qa_scan import find_needles

    def rect(pid, x0, y0, x1, y1, h, **more):
        return {"id": pid, "h": h, "polys": [[[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]], **more}

    church = [rect("9-0", 0, 0, 12, 30, 14.0), rect("9-1", 4, 0, 8, 4, 20.0, z0=14.0),
              rect("9-2", 5, 1, 7, 3, 26.0, z0=20.0), rect("9-3", 5.5, 1.5, 6.5, 2.5, 31.0, z0=26.0)]
    (hit,) = find_needles(church, min_h_m=18.0, min_jump_m=8.0, max_m2=40.0)
    assert (hit["id"], hit["h_m"], hit["prisms"]) == ("9-3", 31.0, 3)
    stopped = _gates(needles=[hit])
    assert not stopped["pass"] and "9-3 31.0 m" in stopped["failures"][0]["message"]
    reviewed = {**EXC, "needles": [{"id": "a_steeple", "areas": [], "lonlat": list(_ident(hit["local_xy"])),
                                    "h_m": 31.0, "note": "a real steeple: the photo shows its shadow"}]}
    passed = _gates(needles=[hit], exceptions=reviewed)
    assert passed["pass"] and passed["needles"][0]["reviewed"] == "a_steeple"
    # the next build numbers the prisms differently: the same steeple, still covered
    assert _gates(needles=[{**hit, "id": "9-12"}], exceptions=reviewed)["pass"]
    # ... but a steeple that grew 3.5 m (a reviewed spire shape raised it to the LiDAR's peak) is looked at again
    assert not _gates(needles=[{**hit, "h_m": 34.5}], exceptions=reviewed)["pass"]


def test_facade_match_rate_gate():
    assert not _gates(scene_qa={"facade_match_rate": 0.94})["pass"]
    assert _gates(scene_qa={"facade_match_rate": 0.95})["pass"]
    # Facades configured but the rate missing: the build didn't apply them
    assert not _gates(scene_qa={})["pass"]
    assert _gates(scene_qa={}, facades_required=False)["pass"]


@pytest.mark.parametrize("mode", ["opa", "attributes", "media"])
def test_the_facade_gate_reads_facade_match_rate_whatever_the_facade_mode(tmp_path, mode):
    # In Philadelphia the rate was the share of footprints joined to a
    # property record. Media has no such records; whatever its facade mode
    # counts as a match, the scene build writes it under the same key, and
    # the gate reads that key and nothing else
    cfg = {**CFG, "facades": mode}
    low = rr.run_region(cfg, tmp_path / "low", FRAMES, new_frames=2, opts=_opts(stop_before_gpu=True),
                        execute=CheckExec(tmp_path / "low", rate=0.94), sleep=lambda s: None, to_lonlat=_ident,
                        exceptions=EXC)
    assert low["status"] == "stopped_at_gates" and low["gates"]["facade_match_rate"] == 0.94
    assert [f["gate"] for f in low["gates"]["failures"]] == ["facades"]
    assert "facade match rate 0.94 under 0.95" in low["gates"]["failures"][0]["message"]
    good = rr.run_region(cfg, tmp_path / "good", FRAMES, new_frames=2, opts=_opts(stop_before_gpu=True),
                         execute=CheckExec(tmp_path / "good", rate=0.95), sleep=lambda s: None, to_lonlat=_ident,
                         exceptions=EXC)
    assert good["status"] == "ready_for_gpu" and good["gates"]["facade_match_rate"] == 0.95


def test_a_scene_qa_without_the_rate_stops_a_facade_config_and_no_other(tmp_path):
    class NoRate(CheckExec):
        def __call__(self, step):
            code = super().__call__(step)
            if step.name == "05":  # a scene build that wrote its QA under another name
                (self.root / "data" / "processed" / "testarea_qa.json").write_text(json.dumps({"facade_coverage": 1.0}))
            return code

    stopped = rr.run_region(CFG, tmp_path / "a", FRAMES, new_frames=2, opts=_opts(stop_before_gpu=True),
                            execute=NoRate(tmp_path / "a"), sleep=lambda s: None, to_lonlat=_ident, exceptions=EXC)
    assert stopped["status"] == "stopped_at_gates"
    assert stopped["gates"]["failures"][0]["message"] == "no facade match rate in the scene QA (facades not applied?)"
    plain = {k: v for k, v in CFG.items() if k != "facades"}
    passed = rr.run_region(plain, tmp_path / "b", FRAMES, new_frames=2, opts=_opts(stop_before_gpu=True),
                           execute=NoRate(tmp_path / "b"), sleep=lambda s: None, to_lonlat=_ident, exceptions=EXC)
    assert passed["status"] == "ready_for_gpu" and passed["gates"]["facade_match_rate"] is None


def test_budget_gate_counts_every_frame_in_the_run():
    # Known-band frames are not decoded but still go through the sampler, so
    # GPU time follows the whole canvas, and every frame in the run counts
    g = _gates(run_frames=1400, new_frames=100, budget_usd=15.0)
    assert not g["pass"] and g["failures"][0]["gate"] == "budget"
    assert _gates(run_frames=1300, budget_usd=15.0)["pass"]
    # Media's 28 frames come to $0.31; the gate only bites with a budget of that order
    g = _gates(run_frames=28, new_frames=28, budget_usd=0.30)
    assert g["estimated_usd"] == pytest.approx(0.31) and [f["gate"] for f in g["failures"]] == ["budget"]
    assert _gates(run_frames=28, new_frames=28, budget_usd=0.31)["pass"]


# The cost of a drawing follows the windows the sampler runs, not the frame
# count: 1,024 px windows on a 768 px stride over the whole canvas, in two
# grids that take turns over the steps (pixelmedia.windows), 0.68 s a pass


def _full(cols, rows):
    return [(c, r) for r in range(rows) for c in range(cols)]


def test_the_estimate_reproduces_the_logged_old_city_drawing():
    # CHANGELOG: "Full Old City, LoRA + Lightning 8-step, one joint pass. 5.4 min, ~$0.36. ... 476 forward passes"
    est = rr.drawing_estimate(_full(6, 5), frame_px=1024, steps=8)
    assert est["windows_per_grid"] == [56, 63] and est["forwards"] == 476
    assert est["gpu_min"] == 5.4 and est["usd"] == 0.36
    assert est["basis"] == "windows x steps" and est["steps"] == 8 and est["canvas_frames"] == [6, 5]
    assert rr.SECONDS_PER_FORWARD == 0.68  # 5.4 min / 476 passes; 54.3 min / 4,860 passes on a larger run


def test_the_estimate_follows_steps_and_the_shape_of_the_canvas():
    one = rr.drawing_estimate([(0, 0)], steps=8)
    assert one["windows_per_grid"] == [1, 1] and one["forwards"] == 8
    assert rr.drawing_estimate([(0, 0)], steps=4)["forwards"] == 4
    assert rr.drawing_estimate(_full(6, 5), steps=40)["forwards"] == 5 * 476
    assert rr.drawing_estimate(_full(6, 5), steps=3)["forwards"] == 56 + 63 + 56  # the grids take turns, A first
    # the same number of frames costs more scattered than in a block: more windows touch them
    block = rr.drawing_estimate(_full(2, 2), steps=8)["forwards"]
    scattered = rr.drawing_estimate([(0, 0), (3, 0), (0, 3), (3, 3)], steps=8)["forwards"]
    assert scattered > block
    # empty corners of the canvas cost nothing where no window touches a frame
    corners = rr.drawing_estimate([(0, 0), (9, 9)], steps=8)["forwards"]
    assert corners < rr.drawing_estimate(_full(10, 10), steps=8)["forwards"]
    assert rr.LIGHTNING_STEPS == {"4": 4, "8": 8, "none": 40}  # as 15_joint_sample.py sets them
    with pytest.raises(ValueError):
        rr.drawing_estimate([], steps=8)
    with pytest.raises(ValueError):
        rr.drawing_estimate([(0, 0)], frame_px=512)  # a canvas smaller than one window


def test_frame_names_give_the_cells_of_the_canvas():
    assert rr.frame_cells(["frame_02_02", "frame_10_03"]) == [(2, 2), (10, 3)]
    assert rr.frame_cells(FRAMES) == [(0, 0), (1, 0), (0, 1)]
    assert rr.frame_cells(["frame_02_02", "overview"]) is None and rr.frame_cells([]) is None


@pytest.mark.skipif(not CITY_LIMITS.exists(), reason="the borough boundary is not on this machine (04l)")
def test_medias_drawing_costs_what_its_windows_cost():
    # 28 frames kept of a 10 x 7 canvas: 141 windows, 564 passes, 6.4 min and
    # $0.42. Frames x $0.011 said $0.31 and 4.8 min (review of Nov. 24, D-10)
    cfg = load_config("media_borough")
    names = [f.name for f in area_setup(cfg)[2]]
    est = rr.drawing_estimate(rr.frame_cells(names), cfg["camera"]["frame_px"], rr.LIGHTNING_STEPS["8"])
    assert est["canvas_frames"] == [10, 7] and est["windows_per_grid"] == [63, 78] and est["forwards"] == 564
    assert (est["gpu_min"], est["usd"]) == (6.4, 0.42)
    assert round(len(names) * rr.USD_PER_FRAME, 2) == 0.31


def test_budget_gate_uses_the_estimate_from_windows_when_it_has_one():
    est = rr.drawing_estimate(_full(6, 5), steps=8)  # $0.36
    g = _gates(run_frames=30, new_frames=30, budget_usd=0.35, estimate=est)
    assert [f["gate"] for f in g["failures"]] == ["budget"]
    assert "476 forward passes" in g["failures"][0]["message"] and "$0.36" in g["failures"][0]["message"]
    assert (g["estimated_usd"], g["estimated_gpu_min"]) == (0.36, 5.4) and g["estimate"] == est
    assert _gates(run_frames=30, new_frames=30, budget_usd=0.36, estimate=est)["pass"]
    # frames x the per-frame rate (30 x $0.011 = $0.33) would have passed a $0.35 budget
    per_frame = _gates(run_frames=30, new_frames=30, budget_usd=0.35)
    assert per_frame["pass"] and per_frame["estimated_usd"] == 0.33 and "estimate" not in per_frame


def test_the_run_estimates_from_its_frames_and_steps(tmp_path):
    rep = rr.run_region(CFG, tmp_path, FRAMES, new_frames=2, opts=_opts(stop_before_gpu=True),
                        execute=CheckExec(tmp_path), sleep=lambda s: None, to_lonlat=_ident, exceptions=EXC)
    est = rep["gates"]["estimate"]
    assert est == rr.drawing_estimate([(0, 0), (1, 0), (0, 1)], 1024, 8)
    assert rep["gates"]["estimated_usd"] == est["usd"] and rep["gates"]["estimated_gpu_min"] == est["gpu_min"]
    # four steps, half the passes
    rep4 = rr.run_region(CFG, tmp_path / "four", FRAMES, new_frames=2, opts=_opts(stop_before_gpu=True, lightning="4"),
                         execute=CheckExec(tmp_path / "four"), sleep=lambda s: None, to_lonlat=_ident, exceptions=EXC)
    assert rep4["gates"]["estimate"]["forwards"] * 2 == est["forwards"]
    # frames the canvas cannot be read from: the per-frame rate, as before
    odd = rr.run_region(CFG, tmp_path / "odd", ["a", "b"], new_frames=2, opts=_opts(stop_before_gpu=True),
                        execute=CheckExec(tmp_path / "odd", frames=["a", "b"]), sleep=lambda s: None, to_lonlat=_ident,
                        exceptions=EXC)
    assert "estimate" not in odd["gates"] and odd["gates"]["estimated_usd"] == round(2 * rr.USD_PER_FRAME, 2)


def test_every_failing_gate_is_reported():
    g = _gates(alignment_rows=[_row("frame_01_01", iou=0.9)], scene_qa={"facade_match_rate": 0.5}, run_frames=5000,
               needles=[{"id": "x", "h_m": 60.0, "local_xy": [0.0, 0.0]}])
    assert {f["gate"] for f in g["failures"]} == {"alignment", "needles", "facades", "budget"}


# ---------------------------------------------------------------- run loop


class FakeExec:
    """Records commands; each step 'creates' its outputs unless told to fail."""

    def __init__(self, root=None, fail=(), codes=None):
        self.root, self.calls, self.fail, self.codes = root, [], set(fail), codes or {}

    def root_manifest(self, step):
        m = self.root / "data" / "raw" / "MANIFEST.json"
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(json.dumps({imagery.manifest_key(CFG): {}}))

    def __call__(self, step):
        self.calls.append(step.name)
        if step.name in self.fail:
            return 3
        for p in step.outputs:
            _touch(p)
        if step.name == "03":  # 03 and 04c are judged by the manifest and the tile list
            self.root_manifest(step)
        if step.name == "04c":
            lidar = self.root / "data" / "raw" / "lidar"
            _touch(lidar / TILES[0])
            (lidar / "testarea_tiles.txt").write_text(TILES[0] + "\n")
        if step.name == "15_collect":
            return 0
        return self.codes.get(step.name, 0)


def test_run_steps_skips_fresh_and_retries(tmp_path):
    steps = rr.plan(CFG, tmp_path, FRAMES, _opts())[:3]
    for p in steps[0].outputs:
        _touch(p)
    ex = FakeExec(tmp_path)
    log = rr.run_steps(steps, ex, sleep=lambda s: None)
    assert ex.calls == [s.name for s in steps[1:]]
    assert [r["status"] for r in log] == ["skipped", "ran", "ran"]

    flaky = rr.Step(name="flaky", cmd=["x"], outputs=[tmp_path / "f"], retries=2, retry_wait_s=0, phase="fetch")
    attempts = []

    def ex2(step):
        attempts.append(1)
        return 1 if len(attempts) < 3 else (_touch(tmp_path / "f") or 0)

    assert rr.run_steps([flaky], ex2, sleep=lambda s: None)[0]["attempts"] == 3
    with pytest.raises(rr.StepFailed):
        rr.run_steps([rr.Step(name="bad", cmd=["x"], outputs=[tmp_path / "g"], retries=1, phase="fetch")],
                     lambda s: 1, sleep=lambda s: None)


def test_fetches_are_retried_and_the_merge_is_not(tmp_path):
    by = {s.name: s for s in rr.fetch_steps(CFG, tmp_path)}
    ex = FakeExec(tmp_path, fail={"02", "01b"})
    waits = []
    with pytest.raises(rr.StepFailed, match="step 02 failed"):
        rr.run_steps([by["02"]], ex, sleep=waits.append)
    assert ex.calls.count("02") == 4 and waits == [30.0, 30.0, 30.0]  # downloads: three more tries, 30 s apart
    for p in by["01"].outputs:
        _touch(p)
    with pytest.raises(rr.StepFailed, match="step 01b failed"):
        rr.run_steps([by["01b"]], ex, sleep=waits.append)
    assert ex.calls.count("01b") == 1 and len(waits) == 3


def test_a_step_that_exits_0_without_its_result_fails_with_the_reason(tmp_path):
    # e.g. the imagery fetch returned but the manifest has no entry for the area
    step = {s.name: s for s in rr.fetch_steps(CFG, tmp_path)}["03"]
    with pytest.raises(rr.StepFailed, match="step 03 finished but no imagery/testarea/PEMA_2021/19"):
        rr.run_steps([step], lambda s: 0, sleep=lambda s: None)


def _write_checks(root, step, frames=FRAMES, needles=(), rate=0.99, align=None):
    """What 05 (scene QA), 09 (alignment) and 18 (needles) would write."""
    out = root / "output" / "testarea"
    if step == "05":
        proc = root / "data" / "processed"
        proc.mkdir(parents=True, exist_ok=True)
        (proc / "testarea_qa.json").write_text(json.dumps({"facade_match_rate": rate}))
    if step == "09":
        (out / "masks").mkdir(parents=True, exist_ok=True)
        (out / "masks" / "alignment_report.json").write_text(
            json.dumps(align if align is not None else [_row(f) for f in frames]))
    if step == "18":
        (out / "qa_scan.json").write_text(json.dumps({"needles": list(needles)}))


class CheckExec(FakeExec):
    """FakeExec whose check steps write the given reports, and whose
    collect step finishes the run on its second call."""

    def __init__(self, root, collect_after=2, **checks):
        super().__init__(root)
        self.checks, self.collect_after, self.collects = checks, collect_after, 0

    def __call__(self, step):
        code = super().__call__(step)
        _write_checks(self.root, step.name, **self.checks)
        if step.name == "15_collect":
            self.collects += 1
            res = self.root / "output" / "testarea" / "joint" / "run1" / "result.json"
            if self.collects >= self.collect_after:
                _touch(res)
                res.write_text(json.dumps({"total_seconds": 3600}))
            elif res.exists():
                res.unlink()
        if step.name == "10":
            p = self.root / "output" / "testarea" / "postprocessed" / "run1" / "water" / "report.json"
            p.write_text(json.dumps({"invented_water": {"repaired": 2, "held": 1}}))
        if step.name == "10b":
            step.outputs[0].write_text(json.dumps([{"area_px": 50, "exempt": None}, {"area_px": 9, "exempt": "held"}]))
        return code


def _run(tmp_path, ex, **kw):
    return rr.run_region(CFG, tmp_path, FRAMES, new_frames=2, opts=_opts(**kw), execute=ex, sleep=lambda s: None,
                         to_lonlat=_ident, exceptions=EXC)


def test_gate_failure_stops_before_any_gpu_step(tmp_path):
    ex = CheckExec(tmp_path, rate=0.5)
    rep = _run(tmp_path, ex)
    assert rep["status"] == "stopped_at_gates"
    assert "15_launch" not in ex.calls and "15_collect" not in ex.calls
    assert rep["gates"]["failures"][0]["gate"] == "facades"
    saved = json.loads((tmp_path / "output" / "testarea" / "region_report.json").read_text())
    assert saved["status"] == "stopped_at_gates"


def test_stop_before_gpu(tmp_path):
    ex = CheckExec(tmp_path)
    rep = _run(tmp_path, ex, stop_before_gpu=True)
    assert rep["status"] == "ready_for_gpu" and rep["gates"]["pass"]
    assert "15_launch" not in ex.calls
    # every data step ran once, in plan order, before the scene build
    assert ex.calls[:len(MEDIA_FETCH)] == list(MEDIA_FETCH) and ex.calls[len(MEDIA_FETCH)] == "05"


def test_full_run_collects_until_done_then_postprocesses(tmp_path):
    ex = CheckExec(tmp_path, collect_after=3)
    rep = _run(tmp_path, ex)
    assert rep["status"] == "done"
    assert ex.calls.count("15_launch") == 1 and ex.calls.count("15_collect") == 3
    assert ex.calls[-2:] == ["10", "10b"]
    assert rep["gpu"]["estimated_cost_usd"] == pytest.approx(3.95, abs=0.01)
    assert rep["invented_water"] == {"repaired": 2, "held": 1}
    assert rep["invented_water_scan"]["flagged_blobs"] == 1 and rep["invented_water_scan"]["flagged_px"] == 50
    # Resume: everything is fresh, nothing runs again
    ex2 = CheckExec(tmp_path)
    rep2 = _run(tmp_path, ex2)
    assert rep2["status"] == "done" and ex2.calls == []


def test_no_wait_leaves_the_drawing_running(tmp_path):
    ex = CheckExec(tmp_path, collect_after=99)
    rep = _run(tmp_path, ex, no_wait=True)
    assert rep["status"] == "drawing" and ex.calls.count("15_collect") == 1 and "10" not in ex.calls


def test_wait_gives_up_after_max_wait(tmp_path):
    ex = CheckExec(tmp_path, collect_after=10**6)
    clock = iter(range(0, 10**6, 5))
    rep = rr.run_region(CFG, tmp_path, FRAMES, new_frames=2, opts=_opts(poll_s=5.0, max_wait_s=20.0), execute=ex,
                        sleep=lambda s: None, to_lonlat=_ident, exceptions=EXC, clock=lambda: next(clock))
    assert rep["status"] == "drawing" and "10" not in ex.calls


def test_needs_run_name_and_prompt_for_gpu(tmp_path):
    with pytest.raises(ValueError, match="run-name"):
        rr.plan(CFG, tmp_path, FRAMES, _opts(run_name=None))
    with pytest.raises(ValueError, match="prompt"):
        rr.plan(CFG, tmp_path, FRAMES, _opts(prompt_text=None))
    # Fine when stopping before the GPU
    rr.plan(CFG, tmp_path, FRAMES, _opts(run_name=None, prompt_text=None, stop_before_gpu=True))


def test_scene_rebuilds_when_reviewed_corrections_change(tmp_path):
    # Height overrides, stadium and structure exclusions, part caps and the
    # three lists of reviewed places change scenes, so the scene build depends
    # on them like on the raw data
    by = {s.name: s for s in rr.plan(CFG, tmp_path, FRAMES, _opts())}
    names = {p.name for p in by["05"].inputs}
    assert {"height_overrides.json", "stadium_exclusions.json", "structure_exclusions.json",
            "part_caps.json", "roof_shapes.json", "ground_fills.json", "photo_overrides.json"} <= names
    # the reviewed facade records a config names (Media: config/media_landmarks.json)
    assert "media_landmarks.json" not in names
    pinned = {**CFG, "facade_attrs": {"landmarks": "config/media_landmarks.json"}}
    scene = {s.name: s for s in rr.plan(pinned, tmp_path, FRAMES, _opts())}["05"]
    assert tmp_path / "config" / "media_landmarks.json" in scene.inputs
    # ... and what else the build opens: the manifest (the imagery's tile range)
    assert tmp_path / "data" / "raw" / "MANIFEST.json" in by["05"].inputs
    # The golf and vessel review lists still feed the scene build for a
    # config that uses them, though their fetches are no longer planned
    assert "golf.json" in names and "vessels.json" not in names
    with_vessels = {s.name: s for s in rr.plan({**CFG, "vessels": True}, tmp_path, FRAMES, _opts())}
    assert "vessels.json" in {p.name for p in with_vessels["05"].inputs}


# ---------------------------------------------------------------- the script


def _script():
    spec = importlib.util.spec_from_file_location("run_region", REPO_ROOT / "scripts" / "22_run_region.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_steps_run_with_the_runners_own_python(monkeypatch, capsys):
    script = _script()
    calls = []

    def fake_run(cmd, cwd=None, env=None):
        calls.append((cmd, cwd, env))
        return types.SimpleNamespace(returncode=7)

    monkeypatch.setattr(script, "subprocess", types.SimpleNamespace(run=fake_run))
    monkeypatch.setattr(script, "AREA", ["media_borough"])
    monkeypatch.setenv("PM_AREA", "another_area")
    assert script.execute(rr.Step(name="01", cmd=["scripts/01_fetch_buildings.py"], outputs=[])) == 7
    cmd, cwd, env = calls[-1]
    # this interpreter, not `uv run`: the same environment for every step, never re-synced mid-run
    assert cmd == [sys.executable, "scripts/01_fetch_buildings.py"]
    assert cwd == REPO_ROOT and env["PM_AREA"] == "media_borough"
    # the boundary is one file for every area: its script runs without PM_AREA
    script.execute(rr.Step(name="04l", cmd=["scripts/04l_fetch_city_limits.py"], outputs=[], area_env=False))
    assert "PM_AREA" not in calls[-1][2]
    assert "uv run" not in capsys.readouterr().out


@pytest.mark.skipif(not CITY_LIMITS.exists(), reason="the borough boundary is not on this machine (04l)")
def test_script_hands_media_to_the_runner(monkeypatch):
    script = _script()
    cfg = load_config("media_borough")
    frames = [f.name for f in area_setup(cfg)[2]]
    seen = {}

    def fake_run_steps(steps, execute):
        seen["first"] = [s.name for s in steps]

    def fake_run_region(cfg, root, names, new_frames, opts, execute, to_lonlat, exceptions):
        seen.update(area=cfg["name"], root=root, names=names, new_frames=new_frames, opts=opts, execute=execute,
                    origin=to_lonlat((0.0, 0.0)), exceptions=exceptions)
        return {"status": seen.get("status", "ready_for_gpu")}

    monkeypatch.setattr(script, "run_steps", fake_run_steps)
    monkeypatch.setattr(script, "run_region", fake_run_region)
    monkeypatch.setattr(sys, "argv", ["22_run_region.py", "media_borough", "--stop-before-gpu", "--budget-usd", "1"])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 0
    assert seen["first"] == ["04l"]  # the boundary is fetched before frames are counted
    assert seen["area"] == "media_borough" and seen["root"] == REPO_ROOT
    assert seen["names"] == frames and seen["new_frames"] == len(frames)  # no known neighbours: every frame is new
    assert seen["opts"].stop_before_gpu and seen["opts"].known == [] and seen["opts"].budget_usd == 1.0
    assert seen["opts"].run_name is None  # the placeholder run name is for --plan only
    assert seen["execute"] is script.execute
    assert seen["origin"] == pytest.approx(tuple(cfg["projection_origin"]))  # needles are located in lon/lat
    assert seen["exceptions"] == json.loads((REPO_ROOT / "config" / "qa_exceptions.json").read_text())
    # a stop at the gates is exit code 2
    seen["status"] = "stopped_at_gates"
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 2


@pytest.mark.skipif(not CITY_LIMITS.exists(), reason="the borough boundary is not on this machine (04l)")
def test_plan_lists_every_step_for_media_and_runs_nothing(monkeypatch, capsys):
    script = _script()

    def no_run(*a, **kw):
        raise AssertionError("--plan must not run anything")

    # no subprocess, and neither run loop is even entered (not the boundary fetch either)
    monkeypatch.setattr(script, "subprocess", types.SimpleNamespace(run=no_run))
    monkeypatch.setattr(script, "run_steps", no_run)
    monkeypatch.setattr(script, "run_region", no_run)
    monkeypatch.setattr(sys, "argv", ["22_run_region.py", "media_borough", "--plan"])
    script.main()
    out = capsys.readouterr().out
    cfg = load_config("media_borough")
    frames = area_setup(cfg)[2]
    assert f"media_borough: {len(frames)} frames, 0 known (none), {len(frames)} new" in out
    listed = [line.split()[1] for line in out.splitlines() if line.startswith(("  done", "  todo"))]
    expected = [n for n in MEDIA_FETCH if n != "04c" or rr.uses_lidar(cfg)] + AFTER_FETCH
    assert listed == expected
    # without --run-name the drawing steps are listed but can't be judged
    drawing = [line for line in out.splitlines() if line.split()[1:2] and line.split()[1] in AFTER_FETCH[5:]]
    assert len(drawing) == 4 and all("todo" in line and "needs --run-name" in line for line in drawing)
    # paths in the reasons are shown from the repository root
    assert str(REPO_ROOT) not in out
    # the drawing's cost by its windows, before anything is run
    assert "estimate: 564 forward passes (63 + 78 windows, 8 steps), about $0.42 and 6.4 GPU min" in out
