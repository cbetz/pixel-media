import ast
import itertools
import json

import numpy as np
import pytest

from pixelmedia import projection
from pixelmedia.projection import REPO_ROOT, IsoCamera, LocalFrame, frame_lattice, load_config

CFG = load_config("oldcity")
BBOX = CFG["bbox_wgs84"]


@pytest.fixture(scope="module")
def frame():
    return LocalFrame(BBOX)


@pytest.fixture(scope="module")
def cam():
    return IsoCamera.from_config(CFG)


def test_basis_is_orthonormal(cam):
    f, r, u = cam.basis
    for v in (f, r, u):
        assert np.isclose(np.linalg.norm(v), 1.0)
    assert np.isclose(f @ r, 0) and np.isclose(f @ u, 0) and np.isclose(r @ u, 0)
    # The camera looks down, and screen-up has a positive vertical component.
    assert f[2] < 0 and u[2] > 0


def test_wgs84_local_round_trip(frame):
    west, south, east, north = BBOX
    lons = np.linspace(west, east, 7)
    lats = np.linspace(south, north, 7)
    lo, la = np.meshgrid(lons, lats)
    e, n = frame.to_local(lo.ravel(), la.ravel())
    lo2, la2 = frame.to_wgs84(e, n)
    # 1e-9 degrees is about 0.1 mm
    assert np.allclose(lo2, lo.ravel(), atol=1e-9)
    assert np.allclose(la2, la.ravel(), atol=1e-9)


def test_local_distances_match_geodesic(frame):
    # Independence Hall to the Ben Franklin Bridge anchorage is about 600 m;
    # the local frame must agree with the WGS84 geodesic to well under a pixel.
    from pyproj import Geod

    a, b = (-75.1500, 39.9489), (-75.1426, 39.9535)
    _, _, geodesic = Geod(ellps="WGS84").inv(*a, *b)
    (e1, e2), (n1, n2) = frame.to_local([a[0], b[0]], [a[1], b[1]])
    local = np.hypot(e2 - e1, n2 - n1)
    assert abs(local - geodesic) < 0.05


def test_screen_round_trip_under_5cm(frame, cam):
    """lat/lon -> pixel -> lat/lon at several heights."""
    west, south, east, north = BBOX
    rng = np.random.default_rng(0)
    lons = rng.uniform(west, east, 200)
    lats = rng.uniform(south, north, 200)
    for h in (0.0, 12.0, 117.0):
        e, n = frame.to_local(lons, lats)
        sx, sy = cam.world_to_screen(e, n, h)
        e2, n2 = cam.screen_to_ground(sx, sy, h)
        lon2, lat2 = frame.to_wgs84(e2, n2)
        e3, n3 = frame.to_local(lon2, lat2)
        assert np.max(np.hypot(e3 - e, n3 - n)) < 0.05


def test_height_moves_points_straight_up_screen(cam):
    # Standing something up must move it up the screen, not sideways.
    sx0, sy0 = cam.world_to_screen(10.0, 20.0, 0.0)
    sx1, sy1 = cam.world_to_screen(10.0, 20.0, 30.0)
    assert np.isclose(sx0, sx1)
    assert sy1 < sy0


def test_lattice_tiles_without_gaps_or_overlaps(frame, cam):
    size = CFG["camera"]["frame_px"]
    frames = frame_lattice(cam, frame, BBOX, size, max_height_m=120)
    origins = {(f.x0, f.y0) for f in frames}
    assert len(origins) == len(frames), "duplicate frames"
    for f in frames:
        assert f.x0 % size == 0 and f.y0 % size == 0
    xs = sorted({f.x0 for f in frames})
    ys = sorted({f.y0 for f in frames})
    # Full rectangle: every (x, y) combination present, consecutive steps of `size`
    assert origins == set(itertools.product(xs, ys))
    assert all(b - a == size for a, b in zip(xs, xs[1:]))
    assert all(b - a == size for a, b in zip(ys, ys[1:]))


def test_lattice_covers_bbox_corners(frame, cam):
    size = CFG["camera"]["frame_px"]
    frames = frame_lattice(cam, frame, BBOX, size, max_height_m=120)
    x_min = min(f.x0 for f in frames)
    x_max = max(f.x0 for f in frames) + size
    y_min = min(f.y0 for f in frames)
    y_max = max(f.y0 for f in frames) + size
    west, south, east, north = BBOX
    e, n = frame.to_local([west, east, east, west], [south, south, north, north])
    for h in (0.0, 120.0):
        sx, sy = cam.world_to_screen(e, n, h)
        assert sx.min() >= x_min and sx.max() <= x_max
        assert sy.min() >= y_min and sy.max() <= y_max


def test_frustum_matches_screen_convention(cam):
    from pixelmedia.projection import Frame

    f = Frame(col=0, row=0, x0=-1024, y0=2048, size=1024)
    fr = f.frustum(cam.meters_per_pixel)
    assert fr["right"] - fr["left"] == pytest.approx(1024 * cam.meters_per_pixel)
    assert fr["top"] - fr["bottom"] == pytest.approx(1024 * cam.meters_per_pixel)
    # Screen y grows downward, view-space y grows upward
    assert fr["top"] == pytest.approx(-2048 * cam.meters_per_pixel)


def test_shared_projection_origin_lines_regions_up():
    # Regions drawn separately must share one screen space so they can be
    # merged into one map: a config's "projection_origin" replaces the bbox
    # center. North Philly uses South Philly's origin
    import json

    from pixelmedia.projection import REPO_ROOT, area_setup, local_frame

    south = json.loads((REPO_ROOT / "config" / "south_lidar.json").read_text())
    north = dict(south, name="north_test", bbox_wgs84=[-75.205, 39.975, -75.125, 40.005],
                 projection_origin=[-75.165, 39.9275])
    fs, cam_s, frames_s = area_setup(south)
    fn, cam_n, frames_n = area_setup(north)
    # Equal to float precision (the bbox-center arithmetic gives -75.16499999999999)
    assert fn.lon0 == pytest.approx(fs.lon0, abs=1e-12) and fn.lat0 == pytest.approx(fs.lat0, abs=1e-12)
    # The same point projects to the same screen pixel in both
    lon, lat = -75.1636, 39.9800
    es, ns = fs.to_local([lon], [lat])
    en, nn = fn.to_local([lon], [lat])
    (xs, ys), (xn, yn) = cam_s.world_to_screen(es, ns, 0.0), cam_n.world_to_screen(en, nn, 0.0)
    assert abs(xs[0] - xn[0]) < 1e-6 and abs(ys[0] - yn[0]) < 1e-6
    # Frames covering the same screen area sit on the same global lattice
    lat_s = {(f.x0, f.y0) for f in frames_s}
    lat_n = {(f.x0, f.y0) for f in frames_n}
    assert lat_s & lat_n, "the regions overlap along Girard Ave"
    assert all(x % 1024 == 0 and y % 1024 == 0 for x, y in lat_s | lat_n)
    # Without the key, the origin is still the bbox center
    assert local_frame(south).lon0 == (south["bbox_wgs84"][0] + south["bbox_wgs84"][2]) / 2


# ---------------------------------------------------------------- an area config's keys
#
# Every setting defaults to what the build always did when its key is absent,
# so a misspelt key used to look like a switch that is off: "tru_ortho": true
# built the map without the true-ortho step and said nothing (review of
# Nov. 24, RI-20). load_config refuses a top-level key it does not know.
#
# The names it knows are data, config/config_keys.json, not code: while the
# list stood in projection.py, which every step of the scene build imports,
# one added name gave every cached step a new key and cost a cold build
# (R-infra-01).


def _area_configs():
    """(name for load_config, path) of every area config under config/, the retired ones included."""
    found = []
    for path in sorted([*(REPO_ROOT / "config").glob("*.json"), *(REPO_ROOT / "config" / "retired").glob("*.json")]):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "bbox_wgs84" in data and "name" in data:
            found.append((path.relative_to(REPO_ROOT / "config").with_suffix("").as_posix(), path))
    return found


def test_every_config_in_config_still_loads():
    configs = _area_configs()
    assert len(configs) >= 30 and "media_borough" in [name for name, _ in configs]
    for name, path in configs:
        assert load_config(name) == json.loads(path.read_text()), name


def test_the_known_keys_are_one_list():
    keys = projection.config_keys()
    assert len(set(keys)) == len(keys) and all(isinstance(k, str) and k for k in keys)
    used = {k for _, path in _area_configs() for k in json.loads(path.read_text())}
    assert used <= set(keys)
    # settings no config in config/ sets today, which the build reads all the same
    for key in ("true_ortho_options", "true_ortho_confirm", "shadows", "lawn_building_margin_m", "trees_lidar",
                "facades_unmatched", "lawn_woods_mode", "bridge_bands", "frame_check", "check_valid_polygons",
                "repaint_river"):
        assert key in keys, key
    # the tile build reads this one from each area's config (tiles.plan_map), and no config sets it (R-infra-08)
    assert "credit_skip" in keys
    # the settings of this round, listed before any config sets them
    for key in ("frame_check", "check_valid_polygons", "repaint_river", "strip_balance", "water_paint", "tree_tint"):
        assert key in keys, key


def test_the_key_list_is_a_data_file_and_not_code():
    # The list is config/config_keys.json: {"about": ..., "groups": {group: [names]}}
    path = projection.CONFIG_KEYS_FILE
    assert path == REPO_ROOT / "config" / "config_keys.json" and path.is_file()
    data = json.loads(path.read_text())
    assert set(data) == {"about", "groups"} and isinstance(data["about"], str) and data["about"]
    assert all(isinstance(names, list) and names for names in data["groups"].values())
    assert projection.config_keys() == tuple(name for names in data["groups"].values() for name in names)
    # ...and the module holds no copy of it: no statement of projection.py names the keys, so the code of
    # every step that imports the module is the same before and after a key is added
    tree = ast.parse((REPO_ROOT / "src" / "pixelmedia" / "projection.py").read_text())
    assigned = {t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets
                if isinstance(t, ast.Name)}
    assert "CONFIG_KEYS" not in assigned
    literals = [node for node in ast.walk(tree) if isinstance(node, (ast.Tuple, ast.List, ast.Set))
                and len(node.elts) > 8 and all(isinstance(e, ast.Constant) and isinstance(e.value, str)
                                               for e in node.elts)]
    assert literals == []
    # the name the list had while it was code still answers, from the file
    assert projection.CONFIG_KEYS == projection.config_keys()


def test_a_new_key_is_one_line_of_the_data_file(tmp_path, monkeypatch):
    good = json.loads((REPO_ROOT / "config" / "media_borough.json").read_text())
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "new.json").write_text(json.dumps({**good, "a_new_setting": 1}))
    monkeypatch.setattr(projection, "REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="unknown top-level key 'a_new_setting'"):
        load_config("new")
    data = json.loads(projection.CONFIG_KEYS_FILE.read_text())
    data["groups"]["checks"].append("a_new_setting")
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps(data))
    monkeypatch.setattr(projection, "CONFIG_KEYS_FILE", keys)
    assert load_config("new")["a_new_setting"] == 1
    assert projection.config_keys()[-1] == "a_new_setting" and "a_new_setting" in projection.config_keys(keys)


@pytest.mark.parametrize("text, said", [
    ("[1, 2]", "groups"),
    ('{"about": "x"}', "groups"),
    ('{"about": "x", "groups": ["name"]}', "groups"),
    ('{"about": "x", "groups": {"area": "name"}}', "a list of key names"),
    ('{"about": "x", "groups": {"area": ["name", 3]}}', "a list of key names"),
    ('{"about": "x", "groups": {"area": ["name", ""]}}', "a list of key names"),
    ('{"about": "x", "groups": {"area": ["name"], "more": ["label", "name"]}}', "twice: name"),
    ('{"about": "x", "groups": {"area": [', "not JSON"),
])
def test_a_key_list_that_cannot_be_read_stops_every_load(tmp_path, monkeypatch, text, said):
    # A list that lost a group would refuse keys that are fine, one with a name twice was edited by hand and
    # not looked at: neither is used
    keys = tmp_path / "keys.json"
    keys.write_text(text)
    monkeypatch.setattr(projection, "CONFIG_KEYS_FILE", keys)
    with pytest.raises(ValueError) as stop:
        load_config("media_borough")
    assert "keys.json" in str(stop.value) and said in str(stop.value)
    monkeypatch.setattr(projection, "CONFIG_KEYS_FILE", tmp_path / "gone.json")
    with pytest.raises(FileNotFoundError, match="gone.json"):
        load_config("media_borough")


def test_no_step_reads_the_key_list(tmp_path):
    # The list is read by load_config and by nothing else: no input of a step of the runner (an input newer
    # than a step's outputs makes it due), no file of the scene build or of the renderer (a file a step reads
    # is part of its cache key)
    from pixelmedia import region_runner

    cfg = load_config("media_borough")
    opts = region_runner.Options(run_name="r", known=[], prompt_text="p")
    for step in region_runner.plan(cfg, REPO_ROOT, ["frame_02_02"], opts):
        assert not [p for p in step.inputs if p.name == projection.CONFIG_KEYS_FILE.name], step.name
    # the scripts of those steps may speak of the list (a comment, a docstring); none may name its file in code
    for script in ("05_build_scene.py", "06_render.py", "09_check_alignment.py", "18_qa_scan.py"):
        try:
            tree = ast.parse((REPO_ROOT / "scripts" / script).read_text())
        except SyntaxError:  # a file someone is editing this minute: judged when it parses
            continue
        docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                      if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body
                      and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
        named = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
                 and "config_keys" in node.value and id(node) not in docstrings]
        assert named == [], f"scripts/{script} names the key list in code, line {named}"
        assert not [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                    and node.attr in ("CONFIG_KEYS_FILE", "config_keys", "CONFIG_KEYS")], script


# Names a config is held under where it is read (the scan below). A loop over one of CONFIG_LISTS binds
# further names for its body: "for c in cfgs"
CONFIG_NAMES = {"cfg", "kcfg", "acfg", "base_cfg", "area_cfg", "cfg0", "known_cfg"}
CONFIG_LISTS = {"cfgs", "configs"}
# Keys read from a name of CONFIG_NAMES that holds another kind of config there, by file
OTHER_CONFIGS = {
    "gpu/train_app.py": {"config"},  # the trainer's YAML
    "scripts/29_flyover.py": {"credit", "fps", "safe", "shots", "size", "start", "version"},  # config/flyover/
    "scripts/29_trace_vessels.py": {"groups"},  # config/vessels.json
    "scripts/30_build_vessels.py": {"groups", "kind_defaults_m", "review"},
    "scripts/31_vessel_crops.py": {"groups"},
    # the approach settings of a bridge in config/bridge_structures.json
    "src/pixelmedia/bridges.py": {"datum_blend_m", "deck_thickness_m", "fallback_grade", "ground_radius_m",
                                  "max_spread_m", "pier_length_m", "pier_rgb", "pier_spacing_m",
                                  "stop_above_ground_m"},
}


def config_reads(text: str) -> dict:
    """{key: [line numbers]} of the text keys a Python source reads from an area config: X.get("key"),
    X.pop("key"), X.setdefault("key"), X["key"] and "key" in X, where X is a name of CONFIG_NAMES, an
    attribute of that name (self.cfg), k["cfg"], cfgs[i], (cfg or {}), or the variable of a loop over a list
    of configs. A key that is itself a loop variable over a tuple of names (cfg.get(k) for k in AREA_KEYS)
    counts for every name of the tuple."""
    tree = ast.parse(text)

    def strings(node):
        return [e.value for e in node.elts] if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and node.elts \
            and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts) else None

    constants = {t.id: strings(node.value) for node in tree.body if isinstance(node, ast.Assign) and strings(node.value)
                 for t in node.targets if isinstance(t, ast.Name)}
    found = {}

    def names_in(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    def bind(target, iterable, cfgs, keys):
        cfgs, keys = set(cfgs), dict(keys)
        if names_in(iterable) & CONFIG_LISTS:
            cfgs |= names_in(target)
        listed = strings(iterable) or (constants.get(iterable.id) if isinstance(iterable, ast.Name) else None)
        if listed and isinstance(target, ast.Name):
            keys[target.id] = listed
        return cfgs, keys

    def is_config(node, cfgs):
        if isinstance(node, ast.Name):
            return node.id in CONFIG_NAMES or node.id in cfgs
        if isinstance(node, ast.Attribute):
            return node.attr in CONFIG_NAMES
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            return is_config(node.values[0], cfgs)
        if isinstance(node, ast.Subscript):
            return (isinstance(node.slice, ast.Constant) and node.slice.value == "cfg") \
                or (isinstance(node.value, ast.Name) and node.value.id in CONFIG_LISTS)
        return False

    def key_of(node, keys):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        return keys.get(node.id, []) if isinstance(node, ast.Name) else []

    def visit(node, cfgs, keys):
        if isinstance(node, ast.For):
            visit(node.iter, cfgs, keys)
            inner = bind(node.target, node.iter, cfgs, keys)
            for child in node.body + node.orelse:
                visit(child, *inner)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner = (cfgs, keys)
            for gen in node.generators:
                visit(gen.iter, *inner)
                inner = bind(gen.target, gen.iter, *inner)
                for cond in gen.ifs:
                    visit(cond, *inner)
            for part in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]):
                visit(part, *inner)
            return
        hit = []
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args \
                and node.func.attr in ("get", "pop", "setdefault") and is_config(node.func.value, cfgs):
            hit = key_of(node.args[0], keys)
        elif isinstance(node, ast.Subscript) and is_config(node.value, cfgs):
            hit = key_of(node.slice, keys)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)) \
                and is_config(node.comparators[0], cfgs):
            hit = key_of(node.left, keys)
        for key in hit:
            if key != "cfg":  # k["cfg"]["name"]: the inner subscript names the config, not a key of it
                found.setdefault(key, []).append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, cfgs, keys)

    visit(tree, set(), {})
    return found


def test_the_scan_finds_a_key_however_it_is_read():
    source = (
        'KEYS = ("name", "camera")\n'
        'def f(cfg, cfgs, known, self):\n'
        '    a = cfg.get("true_ortho") or cfg["roofs"]\n'
        '    b = "vessels" in cfg and "golf_correct" not in cfg\n'
        '    c = [c.get("credit_skip") for c in cfgs]\n'
        '    for other in cfgs[1:]:\n'
        '        other.pop("label")\n'
        '    d = {k: cfg.get(k) for k in KEYS}\n'
        '    e = (cfg or {}).get("qa")\n'
        '    g = known[0]["cfg"]["imagery"], self.cfg.get("lidar")\n'
        '    h = [cfg[k] for k in ("trees", "facades")]\n'
        '    block = cfg["camera"]\n'
        '    return block["frame_px"], settings.get("not_a_config"), other.get("after_the_loop")\n')
    assert set(config_reads(source)) == {"true_ortho", "roofs", "vessels", "golf_correct", "credit_skip", "label",
                                         "name", "camera", "qa", "imagery", "lidar", "trees", "facades"}


def test_every_key_the_code_reads_from_an_area_config_is_listed():
    # credit_skip was read by the tile build and missing from the list: a config that set it failed every
    # load (R-infra-08). A key the code comes to read must be put in config/config_keys.json with it
    listed = set(projection.config_keys())
    missing, read = [], set()
    for folder in ("scripts", "src/pixelmedia", "gpu"):
        for path in sorted((REPO_ROOT / folder).glob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            try:
                reads = config_reads(path.read_text())
            except SyntaxError:  # a file someone is editing this minute: its keys are judged when it parses
                continue
            for key, lines in reads.items():
                if key in OTHER_CONFIGS.get(rel, ()):
                    continue
                read.add(key)
                if key not in listed:
                    missing.append(f"{key!r} ({rel}:{lines[0]})")
    assert not missing, ("read from an area config and not in config/config_keys.json: " + ", ".join(missing)
                         + ". Add the key to the list (or, where the name holds another kind of config, to "
                           "OTHER_CONFIGS in this test)")
    # the scan sees what it is meant to see: the bulk of the list, and the key the review found missing
    assert len(read) >= 50 and "credit_skip" in read and "qa" in read


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    monkeypatch.setattr(projection, "REPO_ROOT", tmp_path)
    return tmp_path / "config"


def test_a_misspelt_key_is_refused_and_named(config_dir):
    good = json.loads((REPO_ROOT / "config" / "media_borough.json").read_text())
    (config_dir / "good.json").write_text(json.dumps(good))
    assert load_config("good") == good
    (config_dir / "typo.json").write_text(json.dumps({**good, "tru_ortho": True}))
    with pytest.raises(ValueError) as stop:
        load_config("typo")
    said = str(stop.value)
    assert "config/typo.json" in said and "'tru_ortho'" in said and "did you mean 'true_ortho'" in said
    assert "config/config_keys.json" in said  # where a new setting is added
    # several at once, each named; one that resembles nothing is named without a guess
    (config_dir / "two.json").write_text(json.dumps({**good, "shadow_corect": True, "zzz": 1}))
    with pytest.raises(ValueError) as stop:
        load_config("two")
    assert "'shadow_corect' (did you mean 'shadow_correct'?)" in str(stop.value) and "'zzz'" in str(stop.value)
    assert "did you mean" not in str(stop.value).split("'zzz'")[1].split(".")[0]


def test_only_the_top_level_is_checked_here(config_dir):
    # Blocks check their own keys where they are read (the "qa" needle settings,
    # "facade_attrs", "trees_lidar", "lawn_landcover", "footprints" params)
    good = json.loads((REPO_ROOT / "config" / "media_borough.json").read_text())
    (config_dir / "nested.json").write_text(json.dumps({**good, "roofs": {"any_option": 1}, "camera": {**good["camera"],
                                                                                              "note": "x"}}))
    assert load_config("nested")["roofs"] == {"any_option": 1}
    # a file that is not an object is not a config
    (config_dir / "list.json").write_text("[1, 2]")
    with pytest.raises(ValueError, match="config/list.json.*object"):
        load_config("list")


def test_the_area_is_still_picked_by_the_environment(monkeypatch):
    monkeypatch.setenv("PM_AREA", "oldcity")
    assert load_config()["name"] == "oldcity"
    monkeypatch.delenv("PM_AREA")
    assert load_config()["name"] == projection.DEFAULT_AREA == "media_borough"
