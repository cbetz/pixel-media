"""The glue of the scene build (scripts/05_build_scene.py): main_single, main_tiled, area_buildings,
roof_buildings, write_qa and the real true-ortho step, run whole on small synthetic areas.

tests/test_scene.py covers the build's helpers one by one. Here the functions that tie them together run
as the build runs them: a two-by-two-tile area with its own data/raw and data/processed in tmp_path, the
slow modules (pixelmedia.roofs, trees, shadows, phototone, lawns, facade_attrs and the true-ortho
resampling) replaced by cheap stand-ins that record their calls and leave a mark of their own on the
photo. Everything a stand-in is handed is what the real module would be handed, so a broken rule in the
glue (trees placed as if no building stood, roof colours from the uncorrected photo, a key that forgets
an input) shows here.

The stand-ins take exactly the arguments the build passes today and check each of them (the `site` fixture):
an argument wired into a step fails here until the stand-in is told to expect it, and then it must say what
the argument has to be (its type, its lattice, its values). They took any argument before, so nothing a step
was handed could fail these tests. A new module the build calls needs a stand-in of its own in the fixture;
those for what the photo chain calls beside the photo modules (the LiDAR lattice, the water test, the strip
balance, the ground fill, the water paint) are in tests/scene_stand_ins.py. The roofs' stand-in takes the area's
reviewed roof shapes when it has any and reports what became of each, as pixelmedia.roofs does; the facades'
stand-in is asked once per building (facade_attrs.building_fields), with the layers loaded strict.
"""

import importlib.util
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageFilter
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from pixelmedia.projection import REPO_ROOT, area_setup, local_frame

Z = 19
TX, TY = 152350, 198634  # the z19 tile that holds Media's projection origin; the area is this one and three more
SERVICE = "TEST_2021"
CFG = {
    "name": "t_glue", "label": "synthetic",
    "bbox_wgs84": [-75.38955688476562, 39.92026933763398, -75.38818359375, 39.921322558846626],
    "projection_origin": [-75.3889, 39.9208],
    "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024},
    "max_height_m": 60, "imagery_zoom": Z, "imagery": {"service": SERVICE},
    "default_building_height_m": 7.0, "height_outlier_ratio": 3.0, "ground_filter": {"median_px": 3},
    "wall_tint": {"max_height_m": 20, "color": [150, 82, 62], "mix": 0.55},
    "building_shapes": "roofs", "roofs": {}, "trees": "lidar", "roof_tier_sides": "photo",
    "true_ortho": True, "shadow_correct": True, "photo_tone": {"pavement": 138}, "lawn_correct": "landcover",
    "lawn_landcover": {},
}
HOUSE, SHED, NEW = 291770230, 448949774, 123456789  # a footprint building and two the LiDAR found alone
GONE = 838489897  # a footprint the roofs module dropped
VOLATILE = ("build_seconds", "build_peak_memory_mb", "photo_steps")  # QA entries that differ from run to run


_PACKAGE = {}


def _load_script(name="build_scene_glue"):
    """The build script as a module. Its cache keys hold the source of the package's modules: it reads a copy
    made once for this file, so that a key cannot change between two builds of one test because someone saved
    a module meanwhile."""
    import shutil
    import tempfile
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "05_build_scene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if "src" not in _PACKAGE:
        _PACKAGE["folder"] = tempfile.TemporaryDirectory(prefix="pixelmedia_package_")  # removed with the process
        _PACKAGE["src"] = Path(_PACKAGE["folder"].name) / "pixelmedia"
        shutil.copytree(module.SRC, _PACKAGE["src"], ignore=shutil.ignore_patterns("__pycache__"))
    module.SRC = _PACKAGE["src"]
    return module


def _grid(tiles_dir=None):
    from pixelmedia.photogrid import MosaicGrid

    return MosaicGrid(Z, TX * 256, TY * 256, 512, 512, local_frame(CFG), tiles_dir=tiles_dir)


def _rect(c0, r0, c1, r1):
    """An unclosed [east, north] ring around the photo's pixels [c0, c1) x [r0, r1)."""
    e, n = _grid().px_to_local([c0, c1, c1, c0], [r0, r0, r1, r1])
    return [[round(float(a), 2), round(float(b), 2)] for a, b in zip(e, n)]


def _lonlat_ring(c0, r0, c1, r1):
    frame = local_frame(CFG)
    ring = _rect(c0, r0, c1, r1)
    lon, lat = frame.to_wgs84([p[0] for p in ring + ring[:1]], [p[1] for p in ring + ring[:1]])
    return [[float(a), float(b)] for a, b in zip(lon, lat)]


def _photo():
    """Grey ground with a red block (the house), a blue patch on it, a green block (the shed) and a tan one."""
    rgb = np.full((512, 512, 3), 100, np.uint8)
    rgb[100:200, 100:300] = (200, 40, 40)
    rgb[130:170, 150:250] = (40, 40, 220)
    rgb[300:400, 350:450] = (30, 180, 60)
    rgb[330:410, 60:140] = (190, 170, 120)
    return rgb


SPIRE = (284, 184, 296, 196)  # photo pixels of the prism a reviewed spire puts on the house's block


def _roofs_result(bad_prism=False, bow_tie=False, shapes=None):
    """What pixelmedia.roofs.for_area returns, for three buildings on the photo's blocks. bad_prism: one part
    does not rise above its base; bow_tie: the outline of the house's upper tier crosses itself. shapes: the
    area's reviewed roof shapes as the build hands them (local metres): each is reported as pixelmedia.roofs
    reports it ("shapes"), applied to the building whose plan holds its point (a spire adds a prism of kind
    "spire" on the house's block), or not applied when no plan does."""
    from shapely.geometry import Point

    house, shed, new = _rect(100, 100, 300, 200), _rect(350, 300, 450, 400), _rect(60, 330, 140, 410)
    tier2 = _rect(150, 130, 250, 170)
    if bow_tie:
        tier2 = [tier2[0], tier2[2], tier2[1], tier2[3]]
    flags = {"new_since_photo": False, "partial": False, "default_height": False}
    buildings = [
        {"id": HOUSE, "source": "microsoft", "geom": Polygon(house), "eave_m": 6.0, "top_m": 9.0, "form": "pitched",
         "base_from": "walls", "flags": {**flags, "partial": True, "crowns": 1, "lowered": 0, "needles": 0},
         "parts": [{"polys": [[house]], "h": 6.0, "z0": 0.0, "kind": "body"},
                   {"polys": [[_rect(110, 110, 290, 190)]], "h": 6.5, "z0": 6.0, "kind": "roof"},
                   {"polys": [[tier2]], "h": 7.0, "z0": 6.5, "kind": "roof"},
                   {"polys": [[_rect(100, 100, 104, 200)]], "h": 6.5, "z0": 6.0, "kind": "gable"},
                   {"polys": [[_rect(280, 180, 300, 200)]], "h": 6.0 if bad_prism else 9.0,
                    "z0": 6.0 if bad_prism else 0.0, "kind": "block"}]},
        {"id": SHED, "source": "lidar", "geom": Polygon(shed), "eave_m": 3.0, "top_m": 3.5, "form": "pitched",
         "base_from": "ring", "flags": {**flags, "crowns": 0, "lowered": 2, "needles": 0},
         "parts": [{"polys": [[shed]], "h": 3.0, "z0": 0.0, "kind": "body"},
                   {"polys": [[_rect(370, 320, 430, 380)]], "h": 3.5, "z0": 3.0, "kind": "roof"}]},
        {"id": NEW, "source": "lidar", "geom": Polygon(new), "eave_m": 8.0, "top_m": 8.0, "form": "flat",
         "base_from": "attached", "flags": {**flags, "new_since_photo": True},
         "parts": [{"polys": [[new]], "h": 8.0, "z0": 0.0, "kind": "body"}]},
    ]
    built = {"buildings": buildings,
             "dropped": [{"id": GONE, "source": "microsoft", "geom": Polygon(_rect(10, 10, 40, 40)), "area_m2": 47.3,
                          "why": "no roof evidence"}],
             "added": [{"id": SHED, "area_m2": 525.0}, {"id": NEW, "area_m2": 336.0}],
             "snap": [{"moved": True}, {"moved": False}],
             "rejected": [{"why": "evergreen"}, {"why": "hedge"}, {"why": "evergreen"}], "options": {"tier_m": 0.5}}
    if shapes is not None:
        built["shapes"] = []
        for shape in shapes:
            on = next((b for b in buildings if b["geom"].covers(Point(shape["e"], shape["n"]))), None)
            report = {**shape, "applied": on is not None, "building": None if on is None else on["id"]}
            if on is not None and shape["kind"] == "spire":
                on["parts"].append({"polys": [[_rect(*SPIRE)]], "h": 14.0, "z0": 9.0, "kind": "spire"})
                on["top_m"] = 14.0
                on["flags"]["shape"] = "spire"
                report.update(foot_m=9.0, peak_m=14.0, tower_m=None, peak_off_m=0.25)
            elif on is not None:
                on["flags"]["shape"] = "round"
                report.update(plans_joined=[on["id"]], standing=0.98)
            built["shapes"].append(report)
    return built


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A two-by-two-tile area on disk and the script loaded against it. Returns a namespace: bs (the script),
    cfg, raw, processed, calls (what the stand-ins were asked, in order), seen (what they were handed),
    build(cfg=None) -> (QA, scene), final() -> the photo after the photo steps as the build cached it."""
    import scene_stand_ins as stand
    from pixelmedia import facade_attrs, imagery, lawns, phototone, reviewed, roofs, shadows, sources
    from pixelmedia import trees as lidar_trees
    from pixelmedia.photogrid import MosaicGrid

    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    processed.mkdir()
    bs = _load_script()
    monkeypatch.setattr(sources, "RAW", raw)
    monkeypatch.setattr(bs, "RAW", raw)
    monkeypatch.setattr(bs, "PROCESSED", processed)
    monkeypatch.delenv("PM_NO_CACHE", raising=False)
    (tmp_path / "lists").mkdir()
    for name in ("HEIGHT_OVERRIDES", "STADIUM_EXCLUSIONS", "STRUCTURE_EXCLUSIONS", "PART_CAPS"):
        monkeypatch.setattr(reviewed, name, tmp_path / "lists" / f"{name.lower()}.json")
        (tmp_path / "lists" / f"{name.lower()}.json").write_text(json.dumps({"entries": []}))  # as in config/
    for name in ("ROOF_SHAPES", "PHOTO_OVERRIDES"):  # the reviewed places the roofs path reads with the config
        monkeypatch.setattr(reviewed, name, tmp_path / "lists" / f"{name.lower()}.json")
        (tmp_path / "lists" / f"{name.lower()}.json").write_text(json.dumps({"about": "test", "entries": []}))

    tiles = raw / "imagery" / SERVICE / str(Z)
    tiles.mkdir(parents=True)
    photo = _photo()
    for j in range(2):
        for i in range(2):
            Image.fromarray(photo[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256]).save(
                tiles / f"{TY + j}_{TX + i}.jpg", quality=95, subsampling=0)
    (raw / "MANIFEST.json").write_text(json.dumps({imagery.manifest_key(CFG): {
        "tile_x_range": [TX, TX + 1], "tile_y_range": [TY, TY + 1], "tile_count": 4, "zoom": Z}}))
    features = [{"type": "Feature", "properties": {"objectid": HOUSE, "building": "house", "source": "microsoft"},
                 "geometry": {"type": "Polygon", "coordinates": [_lonlat_ring(100, 100, 300, 200)]}},
                {"type": "Feature", "properties": {"objectid": GONE, "source": "microsoft"},
                 "geometry": {"type": "Polygon", "coordinates": [_lonlat_ring(10, 10, 40, 40)]}}]
    (raw / "t_glue_buildings.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    calls, seen = [], {}

    def a_photo(rgb, grid):
        """What every photo step is handed: the whole-area photo, uint8, on the area's grid."""
        assert isinstance(grid, MosaicGrid) and grid.shape == (512, 512)
        assert isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (512, 512, 3)

    def plans_of(buildings):
        """One shapely plan per building, in local metres."""
        assert all(isinstance(g, BaseGeometry) and g.geom_type in ("Polygon", "MultiPolygon") for g in buildings)
        return [g.wkb_hex for g in buildings]

    def for_area(cfg, *, shapes=None):
        calls.append("roofs")
        assert cfg["building_shapes"] == "roofs" and cfg["name"].startswith("t_")
        seen["roofs_cfg"] = cfg.get("roofs")
        # the area's reviewed roof shapes, only when it has any: in local metres (pixelmedia.roofs' option
        # "shapes"), each with the name of its entry, which the roofs quote when a shape cannot be applied
        seen["roofs_shapes"] = shapes
        if shapes is not None:
            assert isinstance(shapes, list) and shapes, "an area without a reviewed shape hands none over"
            for shape in shapes:
                assert shape["kind"] in ("round", "spire") and isinstance(shape["name"], str) and shape["name"]
                assert isinstance(shape["e"], float) and isinstance(shape["n"], float)
                assert not {"id", "area", "lonlat", "reason", "source", "reviewed"} & set(shape), "paperwork stays behind"
        return _roofs_result(shapes=shapes, **{k: True for k in ("bad_prism", "bow_tie") if cfg["roofs"].get(k)})
        # (settings, so that the key follows)

    def area_trees(cfg, buildings):
        calls.append("trees")
        assert cfg.get("trees") == "lidar"
        seen["trees_buildings"] = plans_of(buildings)
        return [[5.0, -20.0, 3.0], [-30.0, 10.5, 4.25]], {"trees": 2, "confirmed": 1}

    def read(self):
        calls.append("read")
        return real_read(self)

    def true_ortho(cfg, rgb, grid, job):
        calls.append("true_ortho")
        a_photo(rgb, grid)
        assert np.array_equal(rgb, real_read(grid)), "the true-ortho step is handed the photo as fetched"
        plans, new = job["plans"], job["new"]
        assert callable(job["log"]) and len(new) == len(plans) and all(isinstance(flag, bool) for flag in new)
        assert job["made"] == {}, "the first step of the chain: nothing has been made yet"
        seen["true_ortho"] = (plans_of(plans), list(new))
        # with the roofs' buildings come their eaves and tops, one of each per plan, for the plan surface
        seen["heights"] = (job.get("eaves"), job.get("tops"))
        out = rgb.copy()
        out[..., 0] //= 2
        seen["after_true_ortho"] = out.copy()
        made = stand.made_by_true_ortho(grid, len(plans))
        job["made"].update(made)  # what the real step makes for the steps after it
        seen["made_by_true_ortho"] = made
        return out, {"true_ortho": bs._brief_lean_model({"model": made["model"], "roofs_measured": len(plans)})}

    def correct(rgb, grid, cfg, *, lean, leave, log, suns, roofs, strips, relight_roofs, ndvi):
        calls.append("shadows")
        a_photo(rgb, grid)
        if cfg.get("true_ortho"):
            before = seen["after_ground_fills" if "ground_fills" in bs.photo_steps_on(cfg) else "after_true_ortho"]
            assert np.array_equal(rgb, before), "the shadow step is handed the true-ortho photo (after the ground fills)"
        assert callable(log) and isinstance(lean, float) and cfg["shadow_correct"] is True
        if not cfg.get("lidar_water_min_m2"):
            assert leave is None  # no water to keep off
        # the scene's plans as labels on the LiDAR lattice (never without them), the lean model's strips when
        # the true-ortho step made them, and the roofs relit only when their pictures lie on them
        assert roofs.dtype == np.int32 and roofs.shape == stand.lattice(grid)[2]
        assert relight_roofs is (lean == 0.0)
        if cfg.get("true_ortho"):
            assert np.array_equal(strips, seen["made_by_true_ortho"]["strips"]) and strips.dtype == np.uint8
        else:
            assert strips is None
        seen["shadows_lean"] = lean
        seen["shadows"] = {"leave": leave, "suns": suns, "roofs": roofs, "strips": strips,
                           "relight_roofs": relight_roofs, "ndvi": ndvi}
        white = float(np.percentile(rgb[::4, ::4].max(axis=2), 99.99))  # the photo's white before relighting
        out = rgb.copy()
        out[..., 1] = out[..., 1] // 2 + 60
        seen["after_shadows"] = out.copy()
        report = {"lean": lean, "white_level": white, "suns": [{"azimuth": float(a), "elevation": float(e)}
                                                               for a, e in (stand.SUNS if suns is None else suns)]}
        return SimpleNamespace(rgb=out, mask=np.zeros(grid.shape, np.uint8), report=report, model=None)

    def tone_photo(cfg, rgb, grid, classes, *, valid, in_place):
        calls.append("tone")
        a_photo(rgb, grid)
        if not cfg.get("strip_balance"):
            assert np.array_equal(rgb, seen["after_shadows"]), "the tone step is handed the relit photo"
        assert classes.shape == grid.shape and classes.dtype == np.uint8
        assert valid.shape == grid.shape and valid.dtype == bool and in_place is True
        # the white point is the photo's own from before the shadow step, not the relit photo's
        assert isinstance(cfg["photo_tone"]["white_level"], float)
        seen["tone_white_level"] = cfg["photo_tone"]["white_level"]
        level = cfg["photo_tone"]["pavement"]
        rgb[..., 2] = np.where(rgb[..., 2] > 128, level, 255 - rgb[..., 2])
        return rgb, {"photo_tone": {"pavement": level}}

    def lawn_photo(cfg, rgb, grid, classes, *, buildings, water, valid, in_place, **settings):
        calls.append("lawns")
        a_photo(rgb, grid)
        assert classes.shape == grid.shape and valid.shape == grid.shape and in_place is True
        if not cfg.get("lidar_water_min_m2"):
            assert list(water) == []  # no LiDAR water in these configs
        # what the band brings, when the area has one: taken out of `settings`, which is then the config's alone
        seen["lawns_band"] = {name: settings.pop(name) for name in (
            "ndvi", "open_ground", "canopy_h", "lattice_origin", "lattice_res", "filled", "keep") if name in settings}
        seen["lawns_water"] = list(water)
        seen["lawns_buildings"] = plans_of(buildings)
        seen["lawns_settings"] = settings  # the config's lawn settings and margin, nothing else (asserted by tests)
        rgb[440:500, 200:320] = (110, 132, 87)
        return rgb, {"lawn_corrected_px": 60 * 120}

    def load_layers(cfg, *, strict):
        # strict: a layer file that is not on disk stops the build instead of drawing the map without it
        assert cfg["facades"] == "attributes" and strict is True
        return {"missing": []}

    def facade_params(cfg):
        assert cfg["facades"] == "attributes"
        return {"params_of": cfg["name"]}

    def records(items, layers, params):
        assert layers == {"missing": []} and params == {"params_of": "t_glue"}  # what the two calls above returned
        assert all({"id", "geom", "parts", "source", "props"} <= set(b) for b in items)
        seen["facade_props"] = {b["id"]: b["props"] for b in items}
        wall = {"house": [150, 60, 50]}
        made = [{"facade": {"s": 5, "w": wall.get(b["props"].get("building"), [90, 90, 90]), "g": [52, 60, 70], "f": 3.0,
                            "p": 2.6, "b": 6, "d": [1.0, 0.0, 0.0, 0.0]},
                 "color": wall.get(b["props"].get("building"), [90, 90, 90])} for b in items]
        seen["facade_records"] = made
        return made

    def summary(recs):
        assert recs is seen["facade_records"]
        return {"facade_match_rate": 1.0, "facade_styles": {"detached": len(recs)}}

    def building_fields(rec, parts, p):
        # one call per building: its record, its parts as pixelmedia.roofs made them, the area's parameters
        assert any(rec is made for made in seen["facade_records"]) and p == {"params_of": "t_glue"}
        assert all({"polys", "h", "z0", "kind"} <= set(part) for part in parts)
        seen.setdefault("building_fields", []).append([part["kind"] for part in parts])
        plain = {k: v for k, v in {**rec["facade"], "s": 0, "b": 0}.items() if k != "d"}
        return [{} if part["kind"] == "roof" else
                {"facade": plain if part["kind"] in ("gable", "spire") else rec["facade"], "color": rec["color"]}
                for part in parts]

    def scene_fields(*args, **kwargs):
        raise AssertionError("a building's parts are fitted in one call (facade_attrs.building_fields), not one by one")

    def landcover_on_grid(cfg, grid):
        assert isinstance(grid, MosaicGrid) and "name" in cfg
        return np.zeros(grid.shape, np.uint8)

    def tile_mask(grid):
        assert isinstance(grid, MosaicGrid)
        return np.ones(grid.shape, bool)

    def note(name):
        calls.append(name)
        if name == "ground_fills":
            # the fill stand-in paints the true-ortho photo: what the shadow step must then be handed
            painted = seen["after_true_ortho"].copy()
            painted[40:60, 20:50] = stand.FILL_RGB
            seen["after_ground_fills"] = painted

    def strip_suns(cfg, rgb, grid, job, roofs):  # the suns of the strips, found on the photo before it is relit
        calls.append("suns")
        a_photo(rgb, grid)
        seen["suns_photo"], seen["suns_roofs"] = rgb.copy(), roofs
        return list(stand.SUNS)

    real_read = MosaicGrid.read
    fills = stand.install(monkeypatch, _grid(), seen, note, tmp_path / "lists")
    monkeypatch.setattr(bs, "strip_suns", strip_suns, raising=False)
    monkeypatch.setattr(roofs, "for_area", for_area)
    monkeypatch.setattr(lidar_trees, "area_trees", area_trees)
    monkeypatch.setattr(MosaicGrid, "read", read)
    monkeypatch.setattr(bs, "_true_ortho_step", true_ortho)
    monkeypatch.setattr(shadows, "correct", correct)
    monkeypatch.setattr(phototone, "tone_photo", tone_photo)
    monkeypatch.setattr(phototone, "landcover_on_grid", landcover_on_grid)
    monkeypatch.setattr(phototone, "tile_mask", tile_mask)
    monkeypatch.setattr(lawns, "lawn_photo", lawn_photo)
    monkeypatch.setattr(facade_attrs, "load_layers", load_layers)
    monkeypatch.setattr(facade_attrs, "params", facade_params)
    monkeypatch.setattr(facade_attrs, "records", records)
    monkeypatch.setattr(facade_attrs, "summary", summary)
    monkeypatch.setattr(facade_attrs, "building_fields", building_fields)
    monkeypatch.setattr(facade_attrs, "scene_fields", scene_fields)

    def build(cfg=None, tiled=False):
        cfg = CFG if cfg is None else cfg
        frame, cam, frames = area_setup(cfg)
        (bs.main_tiled if tiled else bs.main_single)(cfg, frame, cam, frames)
        qa = json.loads((processed / f"{cfg['name']}_qa.json").read_text())
        scene_path = processed / f"{cfg['name']}_scene.json"
        return qa, json.loads(scene_path.read_text()) if scene_path.exists() else None

    def final():
        with np.load(processed / "t_glue_cache_photo_lawns.npz", allow_pickle=False) as z:
            return z["rgb"]

    return SimpleNamespace(bs=bs, cfg=CFG, raw=raw, processed=processed, tiles=tiles, lists=tmp_path / "lists",
                           calls=calls, seen=seen, build=build, final=final, grid=_grid(tiles), fills=fills,
                           fetched=lambda: real_read(_grid(tiles)))


def _texture_bytes(bs, rgb, median_px=3):
    """The ground texture file the build writes for a photo: median-filtered, JPEG at the build's quality."""
    out = io.BytesIO()
    Image.fromarray(rgb).filter(ImageFilter.MedianFilter(median_px)).save(out, format="JPEG",
                                                                         quality=bs.GROUND_JPEG_QUALITY)
    return out.getvalue()


def _steady(qa):
    return {k: v for k, v in qa.items() if k not in VOLATILE}


ALL_STEPS = ["roofs", "trees", "read", "true_ortho", "shadows", "tone", "lawns"]
IDS = [f"{HOUSE}-0", f"{HOUSE}-1", f"{HOUSE}-2", f"{HOUSE}-3", f"{HOUSE}-4", f"s{SHED}-0", f"s{SHED}-1", f"s{NEW}-0"]


def test_main_single_builds_the_scene_from_the_roofs_the_trees_and_the_corrected_photo(site):
    from pixelmedia import roofs

    bs = site.bs
    qa, scene = site.build()
    built = _roofs_result()
    plans = [b["geom"].wkb_hex for b in built["buildings"]]
    # every slow step ran once and in the build's order: the buildings, the trees around them, then the photo
    assert site.calls == ALL_STEPS
    # the trees are placed clear of the buildings' plans, the true-ortho step is told which are new, and the
    # lawn step keeps off the plans; after the true-ortho step the shadow step is told the roofs do not lean
    assert site.seen["trees_buildings"] == plans and site.seen["lawns_buildings"] == plans
    assert site.seen["true_ortho"] == (plans, [False, False, True]) and site.seen["shadows_lean"] == 0.0
    assert site.seen["lawns_settings"] == {}  # nothing but the config's own lawn settings (none here)
    # with the plans the true-ortho step is handed each building's eave and top, for the plan surface
    assert site.seen["heights"] == ([6.0, 3.0, 8.0], [9.0, 3.5, 8.0])
    # the shadow step: the plans as labels on the LiDAR lattice (building k is k + 1), the lean model's strips,
    # roofs relit after the true-ortho step; this area has no near-infrared band and no water, so the module
    # finds its own suns and is handed neither NDVI nor anything to leave; the lawn step likewise gets no band
    handed = site.seen["shadows"]
    assert set(np.unique(handed["roofs"])) == {0, 1, 2, 3} and handed["relight_roofs"] is True
    assert handed["suns"] is None and handed["ndvi"] is None and handed["leave"] is None
    assert site.seen["lawns_band"] == {} and site.seen["lawns_water"] == []
    # no ground fill, no strip balance and no water paint without an entry or a switch
    assert not {"ground_fills", "strip_balance", "water_paint"} & set(site.calls)
    # ... and no reviewed roof shape: the roofs are asked as they always were
    assert site.seen["roofs_shapes"] is None and "roofs_shapes" not in qa and "roofs_photo_overrides" not in qa

    # the scene: one building per prism; a building the LiDAR found alone is s<id>-<k>
    assert scene["name"] == "t_glue" and [b["id"] for b in scene["buildings"]] == IDS
    assert scene["trees"] == [[5.0, -20.0, 3.0], [-30.0, 10.5, 4.25]]
    assert len(scene["frames"]) == 4 and scene["frame_px"] == 1024
    assert scene["ground"]["image"] == "data/processed/t_glue_ground.jpg"
    parts = {b["id"]: b for b in scene["buildings"]}
    assert all(len(b["polys"]) == 1 and b["h"] > b.get("z0", 0.0) for b in scene["buildings"])
    assert parts[f"{HOUSE}-0"]["polys"] == built["buildings"][0]["parts"][0]["polys"]
    assert parts[f"{HOUSE}-1"]["z0"] == 6.0 and "z0" not in parts[f"{HOUSE}-0"]

    # roof colours come from the photo AFTER the photo steps (the picture the roofs will wear), not as fetched
    final, fetched, grid = site.final(), site.fetched(), site.grid
    assert not np.array_equal(final, fetched)
    for key, k in ((f"{HOUSE}-1", 1), (f"{HOUSE}-2", 2)):
        polys = built["buildings"][0]["parts"][k]["polys"]
        after, before = bs.polygon_means(final, grid, [polys])[0], bs.polygon_means(fetched, grid, [polys])[0]
        assert parts[key]["color"] == roofs.riser_color(after) != roofs.riser_color(before)
        assert parts[key]["sides"] == "roof" and "facade" not in parts[key] and "roof_rgb" not in parts[key]
    # no facade records: walls are the building's mean roof colour (of the corrected photo) blended toward brick
    house_mean, shed_mean, new_mean = bs.polygon_means(final, grid, [roofs.rings(b["geom"]) for b in built["buildings"]])
    wall = bs.wall_color(house_mean, 9.0, CFG["wall_tint"])
    assert parts[f"{HOUSE}-0"]["color"] == wall == parts[f"{HOUSE}-3"]["color"] == parts[f"{HOUSE}-4"]["color"]
    # a building the LiDAR found alone that the photo shows (not flagged new) wears the photo like a footprint
    # building: no flat roof colour, its tier in the colour of the photo inside the tier's own outline
    assert "roof_rgb" not in parts[f"s{SHED}-0"] and "roof_rgb" not in parts[f"s{SHED}-1"]
    shed_tier = built["buildings"][1]["parts"][1]["polys"]
    assert parts[f"s{SHED}-1"]["color"] == roofs.riser_color(bs.polygon_means(final, grid, [shed_tier])[0])
    assert parts[f"s{SHED}-0"]["color"] == bs.wall_color(shed_mean, 3.5, CFG["wall_tint"])
    # ... and its roof tiers have roof sides too: no stripes on any pitched roof
    assert parts[f"s{SHED}-1"]["sides"] == "roof" and "sides" not in parts[f"s{SHED}-0"]
    assert [b["id"] for b in scene["buildings"] if "sides" in b] == [f"{HOUSE}-1", f"{HOUSE}-2", f"s{SHED}-1"]
    # only a building flagged as newer than the photo takes a flat roof colour: the typical roof (the footprint
    # buildings' median: the house), not the picture of what lay there before it was built
    assert parts[f"s{NEW}-0"]["roof_rgb"] == house_mean != new_mean
    assert [b["id"] for b in scene["buildings"] if "roof_rgb" in b] == [f"s{NEW}-0"]
    assert qa["roofs_typical_roof_rgb"] == house_mean
    # no part says what kind it is: only the prisms of a reviewed spire do
    assert not [b["id"] for b in scene["buildings"] if "kind" in b]

    # the ground texture: the corrected photo, median-filtered, at the build's JPEG quality
    texture = site.processed / "t_glue_ground.jpg"
    assert texture.read_bytes() == _texture_bytes(bs, final)
    with Image.open(texture) as im:
        assert im.size == (512, 512)

    # the QA file
    assert qa["frames"] == 4 and qa["trees_in_scene"] == 2 and qa["ground_texture_px"] == [512, 512]
    # buildings are counted as buildings, their prisms beside them
    assert qa["buildings_in_scene"] == 3 == qa["roofs_buildings"] and qa["scene_parts"] == 8 == len(scene["buildings"])
    assert qa["ground_median_filter_px"] == 3 and qa["uv_fit_max_residual_m"] < 0.05
    assert qa["building_shapes"] == "roofs" and qa["roofs_buildings"] == 3 and qa["roofs_footprints"] == 2
    assert qa["roofs_by_source"] == {"lidar": 2, "microsoft": 1} and qa["roofs_by_form"] == {"pitched": 2, "flat": 1}
    assert qa["roofs_parts_by_kind"] == {"roof": 3, "body": 3, "gable": 1, "block": 1}
    assert qa["roofs_dropped"] == 1 and qa["roofs_dropped_ids"] == [GONE] and qa["roofs_dropped_m2"] == 47.3
    assert qa["buildings_dropped"] == [{"objectid": GONE, "reason": "no roof evidence", "source": "microsoft",
                                        "area_m2": 47.3}]
    assert qa["roofs_added"] == 2 and qa["roofs_added_m2"] == 861.0 and qa["roofs_new_since_photo"] == 1
    assert qa["roofs_structures"] == 2 and qa["roofs_structures_moved"] == 1 and qa["roofs_trimmed"] == 1
    assert qa["roofs_eave_m"]["max"] == 8.0 and qa["roofs_top_m"]["max"] == 9.0
    assert qa["roofs_flat_roofs"] == 1 and qa["roofs_flat_roofs_typical_color"] == 1
    # what the roofs module decided, counted: what each building stands on, why footprints and pieces of roof
    # were left out, on how many buildings a level was removed, absorbed as a tree or brought down
    assert qa["roofs_base_from"] == {"walls": 1, "ring": 1, "attached": 1}
    assert qa["roofs_dropped_why"] == {"no roof evidence": 1} and qa["roofs_rejected_why"] == {"evergreen": 2, "hedge": 1}
    assert qa["roofs_flags"] == {"crowns": 1, "lowered": 1, "needles": 0, "shape": 0}
    assert qa["lidar_fallback_single_height"] == 0 and qa["buildings_downloaded"] == 2
    assert qa["trees"] == "lidar" and qa["trees_lidar"]["trees"] == 2
    assert qa["photo_steps"]["on"] == ["true_ortho", "shadows", "tone", "lawns"] and qa["photo_steps"]["from_cache"] == []
    assert qa["true_ortho"]["roofs_measured"] == 3 and qa["shadows"]["lean"] == 0.0 and qa["lawn_corrected_px"] == 7200
    # the tone step's white point is the shadow step's own measure of the photo before it was relit
    assert qa["shadows_white_level_before"] == qa["shadows"]["white_level"] == site.seen["tone_white_level"]
    assert qa["tallest_buildings_m"][0] == {"id": f"{HOUSE}-4", "h": 9.0}
    assert set(qa["build_seconds"]) >= {"buildings", "trees", "photo", "colors", "ground", "scene", "total"}
    # every cached step's key is on record: which step's question changed between two builds can be read off
    keys = {"roofs": qa["roofs_key"], "buildings": qa["buildings_key"], "trees": qa["trees_key"], **qa["photo_keys"],
            "ground": qa["ground_key"]}
    assert set(keys) == {"roofs", "buildings", "trees", "photo", "landcover_px", "true_ortho", "shadows", "tone",
                         "lawns", "ground"}
    assert all(len(k) == 64 for k in keys.values()) and len(set(keys.values())) == 10
    assert qa["photo_key"] == qa["photo_keys"]["lawns"]
    assert qa["build_peak_memory_mb"] > 0
    # no file but the build's own is left in the folder
    assert sorted(p.name for p in site.processed.iterdir()) == [
        "t_glue_cache_ground.npz", "t_glue_cache_landcover_px.npz", "t_glue_cache_photo_lawns.npz",
        "t_glue_cache_photo_shadows.npz", "t_glue_cache_photo_true_ortho.npz", "t_glue_cache_roofs.npz",
        "t_glue_cache_trees.npz", "t_glue_ground.jpg", "t_glue_qa.json", "t_glue_scene.json"]


def test_a_second_build_computes_nothing_and_writes_the_same_scene(site):
    qa, _ = site.build()
    scene_path, texture = site.processed / "t_glue_scene.json", site.processed / "t_glue_ground.jpg"
    scene_bytes, texture_bytes, written = scene_path.read_bytes(), texture.read_bytes(), texture.stat().st_mtime_ns
    del site.calls[:]
    again, _ = site.build()
    # no roofs, no trees, no photo step, and the photo's tiles are not even read
    assert site.calls == []
    assert scene_path.read_bytes() == scene_bytes
    # the texture file of the first build is kept: the same file, not written again
    assert texture.read_bytes() == texture_bytes and texture.stat().st_mtime_ns == written
    assert _steady(again) == _steady(qa)
    assert again["photo_steps"] == {"on": ["true_ortho", "shadows", "tone", "lawns"],
                                    "from_cache": ["true_ortho", "shadows", "tone", "lawns"], "seconds": {}}
    # PM_NO_CACHE=1 computes everything again and comes to the same scene
    del site.calls[:]
    site_env = pytest.MonkeyPatch()
    try:
        site_env.setenv("PM_NO_CACHE", "1")
        cold, _ = site.build()
    finally:
        site_env.undo()
    assert site.calls == ALL_STEPS and scene_path.read_bytes() == scene_bytes and texture.read_bytes() == texture_bytes
    assert _steady(cold) == _steady(qa)


def test_the_same_files_written_again_change_nothing(site):
    import os

    site.build()
    scene_path = site.processed / "t_glue_scene.json"
    scene = scene_path.read_bytes()
    del site.calls[:]
    # scripts/01b_merge_footprints.py writes the footprint file anew on every run (and an edit of the area config
    # makes it run); a reviewed list is saved again unchanged: the same bytes at a later time ask the same question
    for path in (site.raw / "t_glue_buildings.geojson", site.lists / "structure_exclusions.json",
                 site.lists / "part_caps.json"):
        path.write_bytes(path.read_bytes())
        at = path.stat()
        os.utime(path, ns=(at.st_atime_ns, at.st_mtime_ns + 5_000_000_000))
    site.build()
    assert site.calls == [] and scene_path.read_bytes() == scene


def test_code_saved_while_a_build_runs_does_not_lend_its_key_to_the_results_of_the_code_before(site, monkeypatch,
                                                                                              capsys):
    # R-build-01. photogrid.py is loaded by the tree step and is in the trees' and the photo steps' keys, not in
    # the roofs'. Saved while the roofs are shaped, it used to be read anew when those keys were made, minutes
    # later: results of the code as loaded were stored under the saved code's keys
    from pixelmedia import roofs

    bs = site.bs
    module = bs.SRC / "photogrid.py"
    text = module.read_text()
    saved = text + "\n\nSAVED_WHILE_THE_ROOFS_WERE_SHAPED = True\n"
    shaped = roofs.for_area

    def for_area(cfg, *args, **more):
        module.write_text(saved)
        return shaped(cfg, *args, **more)

    monkeypatch.setattr(roofs, "for_area", for_area)
    try:
        qa, _ = site.build()
        assert site.calls == ALL_STEPS
        # the build says so, on the terminal and in the QA file
        assert qa["code_changed_during_build"] == ["pixelmedia/photogrid.py"]
        assert "pixelmedia/photogrid.py changed on disk while this build ran" in capsys.readouterr().out
        monkeypatch.setattr(roofs, "for_area", shaped)
        # the file as it was when the build started, read by another process: these are that code's results
        module.write_text(text)
        bs.forget_code()
        del site.calls[:]
        back, _ = site.build()
        assert site.calls == [] and "code_changed_during_build" not in back
        assert _keys(back) == _keys(qa)
        # the saved file, read by another process: the steps that run the module are computed by it
        module.write_text(saved)
        bs.forget_code()
        after, _ = site.build()
        assert site.calls == ["trees", "read", "true_ortho", "shadows", "tone", "lawns"]
        assert sorted(k for k in _keys(qa) if _keys(after)[k] != _keys(qa)[k]) == [
            "ground", "landcover_px", "lawns", "photo", "shadows", "tone", "trees", "true_ortho"]
    finally:
        module.write_text(text)


def test_another_footprint_file_shapes_the_roofs_again_and_everything_after_them(site):
    site.build()
    del site.calls[:]
    path = site.raw / "t_glue_buildings.geojson"
    data = json.loads(path.read_text())
    data["features"].append({"type": "Feature", "properties": {"objectid": 555000111},
                             "geometry": {"type": "Polygon", "coordinates": [_lonlat_ring(460, 20, 500, 60)]}})
    path.write_text(json.dumps(data))
    qa, _ = site.build()
    assert site.calls == ALL_STEPS and qa["roofs_footprints"] == 3
    # another roofs setting likewise
    del site.calls[:]
    site.build({**CFG, "roofs": {"tier_m": 1.0}})
    assert site.calls == ALL_STEPS and site.seen["roofs_cfg"] == {"tier_m": 1.0}


def test_a_reviewed_entry_changes_the_buildings_and_what_is_placed_around_them(site):
    qa, scene = site.build()
    del site.calls[:]
    frame = local_frame(CFG)
    e, n = _grid().px_to_local(400, 350)  # on the shed
    lon, lat = frame.to_wgs84(float(e), float(n))
    (site.lists / "structure_exclusions.json").write_text(json.dumps({"entries": [
        {"id": "hedge", "lonlat": [float(lon), float(lat)], "reason": "t", "source": "t", "reviewed": "2026-11-24"}]}))
    again, after = site.build()
    # the roofs come from the cache; the trees and every photo step that looks at the buildings run again
    assert site.calls == ["trees", "read", "true_ortho", "shadows", "tone", "lawns"]
    kept = [b["geom"].wkb_hex for b in _roofs_result()["buildings"] if b["id"] != SHED]
    assert site.seen["trees_buildings"] == kept and site.seen["true_ortho"] == (kept, [False, True])
    assert [b["id"] for b in after["buildings"]] == [i for i in IDS if not i.startswith(f"s{SHED}")]
    assert again["roofs_dropped_reviewed"] == {"hedge": [SHED]} and again["roofs_buildings"] == 2
    assert "roofs_dropped_reviewed" not in qa
    # the counts are of the scene: two buildings in six prisms, one of them added by the LiDAR (two before review)
    assert again["buildings_in_scene"] == 2 and again["scene_parts"] == 6
    assert again["roofs_added"] == 1 and again["roofs_added_m2"] == 336.0 and again["roofs_added_before_review"] == 2
    assert qa["roofs_added"] == 2 and "roofs_added_before_review" not in qa
    assert again["roofs_by_source"] == {"microsoft": 1, "lidar": 1} and again["roofs_flat_roofs"] == 1
    # the entry taken out again: the roofs are still the cached ones, and the scene is the first build's
    (site.lists / "structure_exclusions.json").write_text(json.dumps({"entries": []}))
    del site.calls[:]
    back, restored = site.build()
    assert "roofs" not in site.calls and restored["buildings"] == scene["buildings"]


def _keys(qa):
    return {"roofs": qa["roofs_key"], "buildings": qa["buildings_key"], "trees": qa["trees_key"], **qa["photo_keys"],
            "ground": qa["ground_key"]}


def test_a_changed_photo_step_redoes_what_follows_and_writes_the_texture_again(site):
    start, _ = site.build()
    texture = site.processed / "t_glue_ground.jpg"
    first = texture.read_bytes()
    del site.calls[:]
    qa, scene = site.build({**CFG, "photo_tone": {"pavement": 150}})
    # the shadows' photo is the start: the tiles are not read, the buildings and trees not touched
    assert site.calls == ["tone", "lawns"] and qa["photo_tone"] == {"pavement": 150}
    assert qa["photo_steps"]["from_cache"] == ["true_ortho", "shadows"]
    # the keys on record say the same: the tone step's question changed, and with it what builds on it
    assert sorted(k for k in _keys(qa) if _keys(qa)[k] != _keys(start)[k]) == ["ground", "lawns", "tone"]
    final = site.final()
    assert texture.read_bytes() == _texture_bytes(site.bs, final) != first
    # and the roofs take their colours from the new photo
    from pixelmedia import roofs

    polys = _roofs_result()["buildings"][0]["parts"][2]["polys"]
    tier = next(b for b in scene["buildings"] if b["id"] == f"{HOUSE}-2")
    assert tier["color"] == roofs.riser_color(site.bs.polygon_means(final, site.grid, [polys])[0])
    # another median filter: the photo is the cached one, the texture is written again
    del site.calls[:]
    site.build({**CFG, "photo_tone": {"pavement": 150}, "ground_filter": {"median_px": 5}})
    assert site.calls == [] and texture.read_bytes() == _texture_bytes(site.bs, final, 5)


def test_the_texture_is_what_the_ground_step_made_whatever_is_done_to_the_picture_after_it(site, monkeypatch):
    # R-build-02. Between the texture's filter and its file main_single held the picture, and a line added there
    # changed the file without changing the texture's key: the next build kept the file of before. The step
    # that makes the texture now writes it; what is done to the picture afterwards cannot reach the file
    bs = site.bs
    paint = bs.colored

    def colored(buildings, ground, cfg, cache=None):
        ground["ground"].paste((0, 0, 0), (0, 0, 256, 256))  # after the ground step: main_single's own doing
        return paint(buildings, ground, cfg, cache)

    monkeypatch.setattr(bs, "colored", colored)
    site.build()
    texture = site.processed / "t_glue_ground.jpg"
    assert texture.read_bytes() == _texture_bytes(bs, site.final())


def test_a_photo_changed_between_the_photo_steps_and_the_texture_writes_the_texture_again(site, monkeypatch):
    # R-build-02. The texture's key held the photo's key, not the photo: changed on the way (a paint wired into
    # a function between the steps), the photo was another and the texture's key the same
    bs = site.bs
    qa, _ = site.build()
    texture = site.processed / "t_glue_ground.jpg"
    first = texture.read_bytes()
    gather = bs.area_buildings

    def area_buildings(cfg, frame):
        out = gather(cfg, frame)
        rgb, grid = out["texture"]
        out["texture"] = (255 - rgb, grid)
        return out

    monkeypatch.setattr(bs, "area_buildings", area_buildings)
    del site.calls[:]
    again, _ = site.build()
    assert site.calls == [] and again["photo_key"] == qa["photo_key"]  # the photo steps' own results are the same
    assert again["ground_key"] != qa["ground_key"]
    assert texture.read_bytes() == _texture_bytes(bs, 255 - site.final()) != first
    # the same again: kept
    written = texture.stat().st_mtime_ns
    site.build()
    assert texture.stat().st_mtime_ns == written
    # without the change the texture is the first build's again
    monkeypatch.setattr(bs, "area_buildings", gather)
    site.build()
    assert texture.read_bytes() == first


def test_the_scene_carries_the_tree_tint_switch_only_when_the_config_asks(site, monkeypatch):
    # R-facades-trees-11: "tree_tint": "position" makes render.js tint each tree ball by its place instead of
    # its place in the list. The switch travels in the scene; without the config key the scene is as before
    _, scene = site.build()
    assert "tree_tint" not in scene
    plain = (site.processed / "t_glue_scene.json").read_bytes()
    del site.calls[:]
    _, by_place = site.build({**CFG, "tree_tint": "position"})
    assert by_place["tree_tint"] == "position" and site.calls == []  # paint only: no step is computed again
    assert {k: v for k, v in by_place.items() if k != "tree_tint"} == scene
    _, named = site.build({**CFG, "tree_tint": "order"})  # the default by its name: the scene of before
    assert (site.processed / "t_glue_scene.json").read_bytes() == plain and "tree_tint" not in named
    before = _outputs(site)
    with pytest.raises(ValueError, match="tree_tint"):
        site.build({**CFG, "tree_tint": "random"})
    assert _outputs(site) == before
    # render tiles carry it too
    monkeypatch.setattr(site.bs, "TILE_REACH_M", 20.0)
    site.build({**CFG, "tree_tint": "position", "render_tile_frames": 1}, tiled=True)
    tiles = sorted((site.processed / "t_glue" / "tiles").glob("t_??_??.json"))
    assert tiles and all(json.loads(p.read_text())["tree_tint"] == "position" for p in tiles)


def _sha256(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_scene_names_its_textures_sha256(site, monkeypatch):
    # R-build-10: a scene of the cached steps says which texture it was written with
    from pixelmedia import browser_render

    _, scene = site.build()
    texture = site.processed / "t_glue_ground.jpg"
    assert scene["ground"]["sha256"] == _sha256(texture)
    assert set(scene["ground"]) == {"image", "extent_m", "uv_poly", "sha256"}
    # a second build keeps the texture file and names it all the same (the scene's bytes are the same)
    _, again = site.build()
    assert again["ground"] == scene["ground"]
    # another photo: another texture, another name
    _, toned = site.build({**CFG, "photo_tone": {"pavement": 150}})
    assert toned["ground"]["sha256"] == _sha256(texture) != scene["ground"]["sha256"]
    # render tiles: each tile's scene names its own texture
    monkeypatch.setattr(site.bs, "TILE_REACH_M", 20.0)
    site.build({**CFG, "render_tile_frames": 1}, tiled=True)
    tiles = site.processed / "t_glue" / "tiles"
    hashes = {json.loads(p.read_text())["ground"]["sha256"]: _sha256(tiles / f"{p.stem}_ground.jpg")
              for p in sorted(tiles.glob("t_??_??.json"))}
    assert len(hashes) == 4 and all(named == real for named, real in hashes.items())
    # the root the renderer would be handed: every scene and its texture belong together
    root = site.processed.parent
    for path in (site.processed / "t_glue_scene.json", *sorted(tiles.glob("t_??_??.json"))):
        named = json.loads(path.read_text().replace("data/processed/", "processed/"))
        assert browser_render.texture_fault(named, root) is None


def test_a_build_killed_between_its_renames_leaves_a_scene_that_names_another_texture(site, monkeypatch):
    # R-build-10: the scene is renamed first, the texture right after it. Killed in between, the new scene
    # stands over the texture of the build before: the scene says so itself, and the next build puts it right
    import os

    from pixelmedia import browser_render

    site.build()
    before = _outputs(site)
    root = site.processed.parent

    def fault():
        text = (site.processed / "t_glue_scene.json").read_text().replace("data/processed/", "processed/")
        return browser_render.texture_fault(json.loads(text), root)

    assert fault() is None
    rename = os.replace

    def killed_after_the_scene(src, dst):
        rename(src, dst)
        if str(dst).endswith("_scene.json"):
            raise _CutOff(str(dst))

    monkeypatch.setattr(os, "replace", killed_after_the_scene)
    with pytest.raises(_CutOff):
        site.build({**CFG, "photo_tone": {"pavement": 150}})
    monkeypatch.setattr(os, "replace", rename)
    after = _outputs(site)
    assert after["scene.json"] != before["scene.json"] and after["ground.jpg"] == before["ground.jpg"]
    assert after["qa.json"] == before["qa.json"]  # the QA file is replaced last: it is still the build's before
    assert "t_glue_ground.jpg" in fault()
    site.build({**CFG, "photo_tone": {"pavement": 150}})
    assert fault() is None and _outputs(site)["ground.jpg"] == _texture_bytes(site.bs, site.final())


def test_a_qa_entry_that_cannot_be_written_stops_the_build_before_any_file_is_replaced(site, monkeypatch):
    # R-build-10: the QA text was made after scene and texture had been renamed: a value JSON cannot write
    # left a new scene and texture beside the QA file of the build before
    from pixelmedia import facade_attrs

    site.build()
    before = _outputs(site)
    monkeypatch.setattr(facade_attrs, "summary", lambda recs, **more: {
        "facade_match_rate": 1.0, "facade_styles": {"detached": len(recs)}, "facade_kinds_seen": {"a set", "is no JSON"}})
    with pytest.raises(TypeError, match="set"):
        site.build({**CFG, "facades": "attributes", "photo_tone": {"pavement": 150}})  # another photo: all three due
    assert _outputs(site) == before
    assert not [p.name for p in site.processed.iterdir() if p.name.startswith(".")]


OUTPUTS = ("ground.jpg", "scene.json", "qa.json")


def _outputs(site):
    return {name: (site.processed / f"t_glue_{name}").read_bytes() for name in OUTPUTS
            if (site.processed / f"t_glue_{name}").exists()}


def test_a_prism_the_renderer_cannot_draw_stops_the_build_before_anything_is_written(site):
    bad = {**CFG, "roofs": {"bad_prism": True}}
    with pytest.raises(ValueError, match=f"building '{HOUSE}-4'.*above its base"):
        site.build(bad)
    # neither a scene nor a texture: a new texture under the scene of an earlier build would be drawn together
    assert _outputs(site) == {}
    site.build()
    before = _outputs(site)
    # the same after a good build, with a setting that makes another photo (so another texture would be due)
    with pytest.raises(ValueError, match="above its base"):
        site.build({**bad, "photo_tone": {"pavement": 150}})
    assert _outputs(site) == before


def test_a_lidar_grid_that_is_no_longer_current_stops_the_build(site, monkeypatch):
    from pixelmedia import lidar

    qa, _ = site.build()
    assert "lidar_grid" not in qa  # no grid on disk for this area: the first step that needs one would make it
    answers = {"keyless": {"exists": True, "keyed": False, "key": None, "current": None, "differs": []},
               "current": {"exists": True, "keyed": True, "key": "ab" * 32, "current": True, "differs": []},
               "stale": {"exists": True, "keyed": True, "key": "ab" * 32, "current": False,
                         "differs": ["code: lidar.grid_las", "tiles: the list names 17 tiles now (x.laz differ)"]}}
    asked = []

    def status(cfg, **where):
        asked.append(where)
        return answers[which]

    monkeypatch.setattr(lidar, "grid_status", status)
    which = "keyless"  # made before grids recorded what they were made from (Media's of Nov. 24): used, and said
    qa, _ = site.build()
    assert qa["lidar_grid"] == {"keyed": False} and asked[-1] == {"raw": site.raw}
    which = "current"
    qa, _ = site.build()
    assert qa["lidar_grid"] == {"keyed": True, "key": "ab" * 32}
    # made by other code, or from other tiles: everything computed from it would be stale and nothing would say so
    which = "stale"
    before = _outputs(site)
    with pytest.raises(ValueError, match="lidar_grid.npz.*code: lidar.grid_las.*PM_KEEP_LIDAR_GRID"):
        site.build()
    assert _outputs(site) == before
    # the way out when the tiles are gone: use it all the same, and say so in the QA
    monkeypatch.setenv("PM_KEEP_LIDAR_GRID", "1")
    qa, _ = site.build()
    assert qa["lidar_grid"] == {"keyed": True, "key": "ab" * 32, "kept_although": answers["stale"]["differs"]}
    # a config that asks for none of the new steps does not ask about the grid
    monkeypatch.delenv("PM_KEEP_LIDAR_GRID")
    del asked[:]
    from pixelmedia import imagery

    manifest = json.loads((site.raw / "MANIFEST.json").read_text())
    manifest[imagery.manifest_key(LEGACY)] = {"tile_x_range": [TX, TX + 1], "tile_y_range": [TY, TY + 1]}
    (site.raw / "MANIFEST.json").write_text(json.dumps(manifest))
    (site.raw / "t_legacy_glue_buildings.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    (site.raw / "t_legacy_glue_trees.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    site.build(LEGACY)
    assert asked == []


def _damage(path, member):
    """Flip eight bytes in the middle of one stored array of an .npz: the archive's index stays whole."""
    raw = bytearray(path.read_bytes())
    start = raw.find(member.encode() + b".npy") + len(member) + 4
    ends = [at for at in (raw.find(b"PK\x03\x04", start), raw.find(b"PK\x01\x02", start)) if at > 0]
    middle = (start + min(ends)) // 2
    raw[middle:middle + 8] = bytes(b ^ 0xFF for b in raw[middle:middle + 8])
    path.write_bytes(bytes(raw))


def test_a_damaged_cache_is_computed_again_and_a_dead_builds_leftovers_are_swept(site):
    qa, scene = site.build()
    # 4198625: a process id no process has (above the largest macOS and Linux hand out)
    orphan = site.processed / ".t_glue_cache_photo_lawns.npz.4198625.part"
    orphan.write_bytes(b"what a killed build left")
    # the last photo's bytes are damaged on disk (the archive's index is whole): the build starts from the
    # photo before it instead of stopping, and writes the cache anew
    _damage(site.processed / "t_glue_cache_photo_lawns.npz", "rgb")
    del site.calls[:]
    again, same = site.build()
    assert site.calls == ["tone", "lawns"] and same == scene and _steady(again) == _steady(qa)
    assert not orphan.exists()
    del site.calls[:]
    site.build()
    assert site.calls == []  # whole again
    # the same for the roofs and the trees, and for the record of the texture
    _damage(site.processed / "t_glue_cache_roofs.npz", "built")
    _damage(site.processed / "t_glue_cache_trees.npz", "trees")
    (site.processed / "t_glue_cache_ground.npz").write_bytes(b"PK no archive")
    texture = site.processed / "t_glue_ground.jpg"
    written = texture.stat().st_mtime_ns
    _, same = site.build()
    assert site.calls == ["roofs", "trees"] and same == scene
    assert texture.stat().st_mtime_ns != written and texture.read_bytes() == _texture_bytes(site.bs, site.final())


def test_polygons_that_cross_themselves_stop_the_build_only_when_the_config_asks_for_valid_ones(site):
    crossed = {**CFG, "roofs": {"bow_tie": True}}
    _, scene = site.build(crossed)  # as before: the renderer draws such a prism, and the build lets it through
    assert [b["id"] for b in scene["buildings"]] == IDS
    before = _outputs(site)
    with pytest.raises(ValueError, match=f"building '{HOUSE}-2'.*not a valid polygon"):
        site.build({**crossed, "check_valid_polygons": True})
    assert _outputs(site) == before and site.calls.count("roofs") == 1  # nothing written, nothing recomputed
    # the switch alone changes nothing for a scene whose polygons are valid
    _, checked = site.build({**CFG, "check_valid_polygons": True})
    assert [b["id"] for b in checked["buildings"]] == IDS


class _CutOff(Exception):
    """Stands for the build being killed half way through writing a file."""


@pytest.mark.parametrize("victim", OUTPUTS)
def test_a_build_cut_off_while_it_writes_a_file_leaves_the_file_of_the_build_before(site, victim):
    from pathlib import Path

    site.build()
    before = _outputs(site)
    real_text, real_save = Path.write_text, Image.Image.save

    def half(path):
        data = Path(path).read_bytes()
        Path(path).write_bytes(data[:len(data) // 2])
        raise _CutOff(str(path))

    def write_text(self, data, *args, **kwargs):
        real_text(self, data, *args, **kwargs)
        if victim in self.name:
            half(self)

    def save(self, fp, *args, **kwargs):
        real_save(self, fp, *args, **kwargs)
        if victim in str(fp):
            half(fp)

    with pytest.MonkeyPatch.context() as cut:
        cut.setattr(Path, "write_text", write_text)
        cut.setattr(Image.Image, "save", save)
        with pytest.raises(_CutOff):
            site.build({**CFG, "photo_tone": {"pavement": 150}})  # another photo: all three files are due
    # the file that was being written is still the whole file of the build before, and nothing is left beside it
    assert (site.processed / f"t_glue_{victim}").read_bytes() == before[victim]
    assert not [p.name for p in site.processed.iterdir() if p.name.startswith(".")]
    # the next build writes all three
    qa, scene = site.build({**CFG, "photo_tone": {"pavement": 150}})
    after = _outputs(site)
    assert all(after[name] != before[name] for name in OUTPUTS) and qa["photo_tone"] == {"pavement": 150}
    assert after["ground.jpg"] == _texture_bytes(site.bs, site.final())


def test_facade_records_get_each_buildings_footprint_properties_and_no_photo_step_reads_the_tiles_once(site):
    from pixelmedia import roofs

    cfg = {k: v for k, v in CFG.items() if k not in ("true_ortho", "shadow_correct", "photo_tone", "lawn_correct")}
    cfg["facades"] = "attributes"
    qa, scene = site.build(cfg)
    # no photo step is on: the tiles are read once, as fetched, and the roofs take their colours from them
    assert site.calls == ["roofs", "trees", "read"]
    assert "photo_steps" not in qa and not list(site.processed.glob("t_glue_cache_photo_*"))
    fetched = site.fetched()
    assert (site.processed / "t_glue_ground.jpg").read_bytes() == _texture_bytes(site.bs, fetched)
    # every building's record is worked out from its own footprint's properties; a building the LiDAR found
    # alone has none
    assert site.seen["facade_props"] == {HOUSE: {"objectid": HOUSE, "building": "house", "source": "microsoft"},
                                        SHED: {}, NEW: {}}
    # each building's parts are fitted to its record in one call, in the buildings' order
    assert site.seen["building_fields"] == [["body", "roof", "roof", "gable", "block"], ["body", "roof"], ["body"]]
    parts = {b["id"]: b for b in scene["buildings"]}
    body, gable, block = parts[f"{HOUSE}-0"], parts[f"{HOUSE}-3"], parts[f"{HOUSE}-4"]
    assert body["facade"]["w"] == [150, 60, 50] == body["color"] and body["facade"]["s"] == 5
    assert block["facade"] == body["facade"] and gable["facade"]["s"] == 0 and "d" not in gable["facade"]
    assert parts[f"s{SHED}-0"]["facade"]["w"] == [90, 90, 90]
    tier = _roofs_result()["buildings"][0]["parts"][1]["polys"]
    assert parts[f"{HOUSE}-1"]["color"] == roofs.riser_color(site.bs.polygon_means(fetched, site.grid, [tier])[0])
    assert "facade" not in parts[f"{HOUSE}-1"]
    assert qa["facade_match_rate"] == 1.0 and qa["facade_styles"] == {"detached": 3}
    # any other facade mode cannot go with the roofs
    with pytest.raises(ValueError, match="attributes"):
        site.build({**cfg, "facades": "opa"})


@pytest.mark.parametrize("steps_on", [True, False])
def test_a_photo_tile_gone_from_disk_stops_the_build_instead_of_becoming_grey_ground(site, steps_on):
    # A clipped area (Media is one): a tile that is not on disk is taken to lie outside the fetched ground and
    # read as grey. One that the manifest says was fetched must not go the same way
    cfg = {**CFG, "clip_frames_to_area": True}
    if not steps_on:
        cfg = {k: v for k, v in cfg.items() if k not in ("true_ortho", "shadow_correct", "photo_tone", "lawn_correct")}
    (site.tiles / f"{TY + 1}_{TX}.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 of the 4 photo tiles"):
        site.build(cfg)
    assert _outputs(site) == {} and "read" not in site.calls


@pytest.mark.parametrize("shapes", ["roofs", "footprints"])
def test_a_tiled_build_without_photo_steps_counts_the_photo_tiles_too(site, monkeypatch, shapes):
    # R-build-11 (the review's mutant T01): every tile's texture is cut from the tiles as fetched, each by its
    # own range, so nothing but the count made once for the whole area notices a missing tile. With the roofs
    # the whole photo is read for their colours, which counts too; with footprints as loaded nothing else does
    from pixelmedia import imagery

    if shapes == "roofs":
        cfg = {k: v for k, v in CFG.items() if k not in ("true_ortho", "shadow_correct", "photo_tone", "lawn_correct")}
    else:
        cfg = {**LEGACY, "name": "t_legacy_tiled"}
        manifest = json.loads((site.raw / "MANIFEST.json").read_text())
        manifest[imagery.manifest_key(cfg)] = {"tile_x_range": [TX, TX + 1], "tile_y_range": [TY, TY + 1], "tile_count": 4}
        (site.raw / "MANIFEST.json").write_text(json.dumps(manifest))
        for what in ("buildings", "trees"):
            (site.raw / f"t_legacy_tiled_{what}.geojson").write_text(json.dumps({"type": "FeatureCollection",
                                                                                 "features": []}))
    cfg = {**cfg, "clip_frames_to_area": True, "render_tile_frames": 1}
    name = cfg["name"]
    monkeypatch.setattr(site.bs, "TILE_REACH_M", 20.0)
    (site.tiles / f"{TY + 1}_{TX}.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 of the 4 photo tiles"):
        site.build(cfg, tiled=True)
    assert not (site.processed / f"{name}_tiles.json").exists() and not (site.processed / f"{name}_qa.json").exists()
    assert not list((site.processed / name / "tiles").glob("t_*"))


@pytest.mark.parametrize("which", ["trees", "photo step"])
def test_the_lidar_grid_is_checked_for_every_build_that_reads_it(site, monkeypatch, which):
    # R-build-11 (the review's mutant G01): not only a roofs build reads the grid. LiDAR trees around loaded
    # footprints, or a photo step on them, are computed from it too
    from pixelmedia import imagery, lidar

    extra = {"trees": "lidar"} if which == "trees" else {"lawn_correct": "landcover", "lawn_landcover": {}}
    cfg = {**LEGACY, "name": "t_legacy_grid", **extra}
    manifest = json.loads((site.raw / "MANIFEST.json").read_text())
    manifest[imagery.manifest_key(cfg)] = {"tile_x_range": [TX, TX + 1], "tile_y_range": [TY, TY + 1], "tile_count": 4}
    (site.raw / "MANIFEST.json").write_text(json.dumps(manifest))
    (site.raw / "t_legacy_grid_buildings.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    (site.raw / "t_legacy_grid_trees.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    stale = {"exists": True, "keyed": True, "key": "ab" * 32, "current": False, "differs": ["code: lidar.grid_las"]}
    monkeypatch.setattr(lidar, "grid_status", lambda cfg, **where: stale)
    with pytest.raises(ValueError, match="lidar_grid.npz.*code: lidar.grid_las"):
        site.build(cfg)
    assert site.calls == [] and not (site.processed / "t_legacy_grid_scene.json").exists()
    monkeypatch.setattr(lidar, "grid_status", lambda cfg, **where: {**stale, "current": True, "differs": []})
    qa, _ = site.build(cfg)
    assert qa["lidar_grid"] == {"keyed": True, "key": "ab" * 32}
    assert site.calls == (["trees"] if which == "trees" else ["read", "lawns"])


def test_an_argument_the_stand_ins_do_not_expect_fails_the_build(site, monkeypatch):
    # R-build-11: the stand-ins took any argument, so what a step was handed could not fail a test. An
    # argument wired into a step now fails here until its stand-in is told what the argument has to be
    from pixelmedia import shadows

    bs = site.bs

    real = bs._shadows_step
    today = {}

    def shadows_step(cfg, rgb, grid, job):  # the shadow step as a later round may wire it: one argument more
        correct = shadows.correct
        shadows.correct = lambda *a, **k: today.update(k) or correct(*a, **k, horizon=np.zeros((4, 4), np.float32))
        try:
            return real(cfg, rgb, grid, job)
        finally:
            shadows.correct = correct

    monkeypatch.setattr(bs, "_shadows_step", shadows_step)
    with pytest.raises(TypeError, match="horizon"):
        site.build()
    assert set(today) == {"lean", "leave", "log", "suns", "roofs", "strips", "relight_roofs", "ndvi"}  # today's
    # ... and so does an argument of the wrong kind: the lean as a string
    def shadows_step(cfg, rgb, grid, job):  # noqa: E306
        result = shadows.correct(rgb, grid, cfg, **{**today, "lean": str(job["lean"])})
        return result.rgb, {"shadows": result.report}

    monkeypatch.setattr(bs, "_shadows_step", shadows_step)
    with pytest.raises(AssertionError):
        site.build()


def test_another_photo_tile_reads_the_photo_again(site):
    site.build()
    del site.calls[:]
    tile = site.tiles / f"{TY}_{TX}.jpg"
    with Image.open(tile) as im:
        im.rotate(180).save(tile, quality=60)  # the same name, another picture
    site.build()
    assert site.calls == ["read", "true_ortho", "shadows", "tone", "lawns"]  # the buildings and trees stay


def test_render_tiles_hold_the_same_buildings_as_the_single_scene(site, monkeypatch):
    _, single = site.build()
    del site.calls[:]
    # a tile's ground reaches 360 m past its frames (a tower that tall could lean into them): 20 m keeps the
    # four textures of this test small
    monkeypatch.setattr(site.bs, "TILE_REACH_M", 20.0)
    qa, _ = site.build({**CFG, "render_tile_frames": 1}, tiled=True)
    assert site.calls == []  # the same buildings, trees and photo: all from the caches
    index = json.loads((site.processed / "t_glue_tiles.json").read_text())
    assert sorted(f for t in index for f in t["frames"]) == sorted(f["name"] for f in single["frames"])
    assert qa["render_tiles"] == len(index) == 4 and qa["frames"] == 4
    assert qa["buildings_in_scene"] == 3 and qa["scene_parts"] == 8
    for entry in index:
        scene = json.loads((site.processed.parent / entry["scene"].replace("data/processed", "processed")).read_text())
        assert [f["name"] for f in scene["frames"]] == entry["frames"]
        by_id = {b["id"]: b for b in single["buildings"]}
        assert scene["buildings"] and all(by_id[b["id"]] == b for b in scene["buildings"])
        with Image.open(site.processed / "t_glue" / "tiles" / f"{entry['tile']}_ground.jpg") as im:
            assert list(im.size) == entry["texture_px"]


# ---------------------------------------------------------------- the old path: City heights, a tree inventory

LEGACY = {k: CFG[k] for k in ("label", "bbox_wgs84", "projection_origin", "camera", "max_height_m", "imagery_zoom",
                              "imagery", "default_building_height_m", "height_outlier_ratio", "ground_filter",
                              "wall_tint")} | {"name": "t_legacy_glue"}


def test_a_config_without_the_new_keys_builds_as_it_always_did(site):
    from pixelmedia import imagery

    raw, processed, bs = site.raw, site.processed, site.bs
    manifest = json.loads((raw / "MANIFEST.json").read_text())
    manifest[imagery.manifest_key(LEGACY)] = {"tile_x_range": [TX, TX + 1], "tile_y_range": [TY, TY + 1]}
    (raw / "MANIFEST.json").write_text(json.dumps(manifest))
    features = []
    for objectid, box, approx, top in ((1001, (100, 100, 300, 200), 30.0, 32.0), (1002, (350, 300, 450, 400), None, 20.0),
                                       (1003, (60, 330, 140, 410), None, None)):
        features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [_lonlat_ring(*box)]},
                         "properties": {"objectid": objectid, "approx_hgt": approx, "max_hgt": top,
                                        "address": f"{objectid} TEST ST"}})
    (raw / "t_legacy_glue_buildings.geojson").write_text(json.dumps({"type": "FeatureCollection",
                                                                    "features": features}))
    frame = local_frame(LEGACY)
    lon, lat = frame.to_wgs84([5.0, -20.0], [-10.0, 30.0])
    (raw / "t_legacy_glue_trees.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"tree_dbh": dbh}, "geometry": {"type": "Point", "coordinates": [float(a), float(b)]}}
        for a, b, dbh in zip(lon, lat, (12, None))]}))
    qa, scene = site.build(LEGACY)
    # none of the slow modules is asked: only the tiles are read, by the build's own mosaic
    assert site.calls == []
    assert [b["id"] for b in scene["buildings"]] == [1001, 1002, 1003]
    assert [b["h"] for b in scene["buildings"]] == [9.14, 6.1, 7.0]  # 30 ft, 20 ft, the default
    assert all(set(b) == {"id", "h", "color", "polys"} for b in scene["buildings"])
    # the scene holds the keys it always held: no hash of the texture, no switch for the trees' tint
    assert set(scene) == {"name", "origin_wgs84", "camera", "meters_per_pixel", "frame_px", "frames", "ground",
                          "buildings", "trees"} and set(scene["ground"]) == {"image", "extent_m", "uv_poly"}
    fetched = site.fetched()
    roofs_rgb = bs.polygon_means(fetched, site.grid, [b["polys"] for b in scene["buildings"]])
    for b, roof in zip(scene["buildings"], roofs_rgb):  # the mean roof colour blended toward brick
        assert all(abs(x - y) <= 2 for x, y in zip(b["color"], bs.wall_color(roof, b["h"], LEGACY["wall_tint"])))
    assert scene["trees"] == [[5.0, -10.0, 2.8], [-20.0, 30.0, 2.5]]
    assert (processed / "t_legacy_glue_ground.jpg").read_bytes() == _texture_bytes(bs, fetched)
    # the QA file holds exactly what it always held: no build cost, nothing of the new steps
    assert qa == {"buildings_downloaded": 3, "buildings_in_scene": 3, "buildings_dropped": [],
                  "height_source_counts": {"approx_hgt": 1, "max_hgt": 1, "default": 1},
                  "height_outliers_max_gt_ratio_x_approx": [],
                  "tallest_buildings_m": [{"id": 1001, "h": 9.14}, {"id": 1003, "h": 7.0}, {"id": 1002, "h": 6.1}],
                  "trees_in_scene": 2, "ground_texture_px": [512, 512], "ground_texture_source_px": [512, 512],
                  "uv_fit_max_residual_m": qa["uv_fit_max_residual_m"], "ground_median_filter_px": 3, "frames": 4}
    # and no cache file is written for it
    assert sorted(p.name for p in processed.iterdir()) == ["t_legacy_glue_ground.jpg", "t_legacy_glue_qa.json",
                                                           "t_legacy_glue_scene.json"]


def test_loaded_footprints_with_a_photo_step_hand_their_plans_to_the_step(site):
    # Footprints as loaded (no roofs module) with the land-cover lawns switched on: the lawn step keeps off the
    # footprints' own plans, the photo is cached under the footprint file's content, and the build's cost is
    # written into the QA
    from pixelmedia import imagery

    cfg = {**LEGACY, "name": "t_legacy_lawns", "lawn_correct": "landcover", "lawn_landcover": {}}
    raw = site.raw
    manifest = json.loads((raw / "MANIFEST.json").read_text())
    manifest[imagery.manifest_key(cfg)] = {"tile_x_range": [TX, TX + 1], "tile_y_range": [TY, TY + 1], "tile_count": 4}
    (raw / "MANIFEST.json").write_text(json.dumps(manifest))
    boxes = {2001: (100, 100, 300, 200), 2002: (350, 300, 450, 400)}
    features = [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [_lonlat_ring(*box)]},
                 "properties": {"objectid": objectid, "approx_hgt": 30.0, "max_hgt": 32.0}}
                for objectid, box in boxes.items()]
    (raw / "t_legacy_lawns_buildings.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    (raw / "t_legacy_lawns_trees.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    qa, scene = site.build(cfg)
    assert site.calls == ["read", "lawns"]
    handed = [Polygon(_rect(*box)) for box in boxes.values()]
    from shapely import wkb

    got = [wkb.loads(h, hex=True) for h in site.seen["lawns_buildings"]]
    assert len(got) == 2 and all(a.symmetric_difference(b).area < 0.1 for a, b in zip(got, handed))
    assert [b["id"] for b in scene["buildings"]] == [2001, 2002] and qa["buildings_in_scene"] == 2
    assert "scene_parts" not in qa and "lidar_grid" not in qa  # no grid on disk, and loaded footprints are buildings
    assert qa["photo_steps"]["on"] == ["lawns"] and qa["lawn_corrected_px"] == 7200 and qa["build_peak_memory_mb"] > 0
    with np.load(site.processed / "t_legacy_lawns_cache_photo_lawns.npz", allow_pickle=False) as z:
        final = z["rgb"]
    assert (site.processed / "t_legacy_lawns_ground.jpg").read_bytes() == _texture_bytes(site.bs, final)
    # a second build computes nothing; another footprint file redoes the lawns (they keep off other plans)
    del site.calls[:]
    site.build(cfg)
    assert site.calls == []
    features[0]["properties"]["approx_hgt"] = 40.0
    (raw / "t_legacy_lawns_buildings.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    site.build(cfg)
    assert site.calls == ["read", "lawns"]


# ---------------------------------------------------------------- the real true-ortho step (_true_ortho_step)


def _lidar_town():
    """LiDAR layers of an 80 m square: level ground at 50 m and three flat roofs 6 m up, each 12 x 10 m."""
    res, origin = 0.5, (-40.0, 40.0)
    ground = np.full((160, 160), 50.0, np.float32)
    dsm, low = ground.copy(), np.full((160, 160), np.nan, np.float32)

    def cells(e0, n0, e1, n1):
        return (slice(int((origin[1] - n1) / res), int((origin[1] - n0) / res)),
                slice(int((e0 - origin[0]) / res), int((e1 - origin[0]) / res)))

    boxes = {"old": (-30, 10, -18, 20), "new": (5, 10, 17, 20), "unmapped": (-30, -25, -18, -15)}
    for box in boxes.values():
        at = cells(*box)
        dsm[at], low[at], ground[at] = 56.0, 56.0, np.nan
    return {"dsm": dsm, "ground": ground, "low": low, "origin": origin, "res": res}, boxes, cells


def _ortho_job(plans, new, **handed):
    """What area_photo hands the true-ortho step: the plans, the flags, the log, an empty `made`, and whatever
    was handed in beside them (the buildings' eaves and tops)."""
    return {"plans": plans, "new": new, "log": lambda *_: None, "made": {}, **handed}


def test_the_true_ortho_step_moves_only_roofs_another_source_confirms(monkeypatch, tmp_path):
    from shapely.geometry import box

    from pixelmedia import landcover, lidar, sources, trueortho

    bs = _load_script("build_scene_true_ortho")
    monkeypatch.setattr(sources, "RAW", tmp_path)  # no land cover file here
    layers, boxes, cells = _lidar_town()
    monkeypatch.setattr(lidar, "load_layers", lambda cfg, members=None, **more: {
        **{m: layers[m] for m in members}, "origin": layers["origin"], "res": layers["res"]})
    handed = {}

    def correct_photo(rgb, grid, height, origin, **more):
        handed.update(height=np.array(height), origin=tuple(origin), more=more)
        return rgb + 1, np.zeros(rgb.shape[:2], bool), {"model": None, "roofs_measured": 2}

    monkeypatch.setattr(trueortho, "correct_photo", correct_photo)
    rgb = np.zeros((8, 8, 3), np.uint8)
    plans, new = [box(*boxes["old"]), box(*boxes["new"])], [False, True]
    cfg = {"name": "t_ortho", "true_ortho_options": {"block_px": 512}}
    job = _ortho_job(plans, new)
    out, qa = bs._true_ortho_step(cfg, rgb, "the grid", job)
    report, made = qa["true_ortho"], job["made"]
    assert np.array_equal(out, rgb + 1) and made["filled"].shape == (8, 8) and made["filled"].dtype == bool

    def inside(name, shrink=1):
        rows, cols = cells(*boxes[name])
        return handed["height"][rows.start + shrink:rows.stop - shrink, cols.start + shrink:cols.stop - shrink]

    # the roof a scene building confirms is moved: its picture goes 6 m up; the roof of a building flagged as
    # newer than the photo is not (the photo shows the ground there), nor a roof nothing confirms
    assert handed["height"].shape == (160, 160) and handed["origin"] == (-40.0, 40.0)
    assert np.allclose(inside("old"), 6.0, atol=0.05)
    assert not inside("new", 0).any() and not inside("unmapped", 0).any()
    assert float((handed["height"] > 0).sum()) * 0.25 == pytest.approx(120.0, abs=12.0)
    assert report["surface_roof_m2"] == pytest.approx(120.0, abs=12.0) and report["roofs_measured"] == 2
    assert report["confirm_sources"] == ["landcover", "buildings"]
    assert handed["more"]["res"] == 0.5 and handed["more"]["block_px"] == 512  # the config's options are passed on
    # Without the buildings' heights the photo is corrected with the roof surface the lean is measured on, as
    # before: no other surface is handed over. No land cover here: no kinds for the texture. The dict that
    # receives the mask of unseen roof is always handed over
    assert "surface" not in handed["more"] and handed["more"]["kinds"] is None and handed["more"]["masks"] == {}
    assert "plan_surface" not in report
    # what the step leaves for the steps after it: the surface it corrected with, and, without a lean model,
    # no strips
    assert made["surface"].dtype == np.float32 and np.array_equal(made["surface"], handed["height"])
    assert made["strips"] is None and made["model"] is None
    assert made["unseen_roof"].shape == (8, 8) and not made["unseen_roof"].any()

    # the land cover's structure classes confirm a roof too, also one no scene building stands on
    codes = np.zeros((160, 160), np.uint8)
    codes[cells(*boxes["unmapped"])] = landcover.STRUCTURES
    (tmp_path / "t_ortho_landcover.tif").write_bytes(b"present")
    monkeypatch.setattr(landcover, "class_grid_local", lambda cfg, res, bounds, **more: codes)
    bs._true_ortho_step(cfg, rgb, "the grid", _ortho_job(plans, new))
    assert np.allclose(inside("old"), 6.0, atol=0.05) and np.allclose(inside("unmapped"), 6.0, atol=0.05)
    assert not inside("new", 0).any()
    # ... and the same grid of classes goes to the texture as the kinds of ground
    assert handed["more"]["kinds"] is codes
    # each source can be switched off: with the land cover alone the scene's buildings confirm nothing
    _, qa = bs._true_ortho_step({**cfg, "true_ortho_confirm": ["landcover"]}, rgb, "the grid", _ortho_job(plans, new))
    assert not inside("old", 0).any() and np.allclose(inside("unmapped"), 6.0, atol=0.05)
    assert qa["true_ortho"]["confirm_sources"] == ["landcover"]
    assert handed["more"]["kinds"] is codes  # the kinds do not depend on what confirms
    with pytest.raises(ValueError, match="true_ortho_confirm"):
        bs._true_ortho_step({**cfg, "true_ortho_confirm": ["census"]}, rgb, "the grid", _ortho_job(plans, new))
    # what the code hands over is not the config's to set
    for name in ("surface", "kinds", "masks"):
        with pytest.raises(ValueError, match=name):
            bs._true_ortho_step({**cfg, "true_ortho_options": {name: None}}, rgb, "the grid", _ortho_job(plans, new))


def test_the_true_ortho_step_gives_every_plan_cell_a_height_and_keeps_what_it_made(monkeypatch, tmp_path):
    # C6, C2, S-07: with the buildings' eaves and tops the photo is corrected with a surface that has a height in
    # every cell of a standing building's plan; the strips are made once, on that surface; the made-up pixels,
    # the surface, the strips and the model are kept for the steps that follow
    from shapely.geometry import box

    from pixelmedia import landcover, lidar, sources, trueortho

    bs = _load_script("build_scene_plan_surface")
    monkeypatch.setattr(sources, "RAW", tmp_path)
    layers, boxes, cells = _lidar_town()
    # the old building's plan is two and a half meters wider than its roof on the east side: half a meter of
    # ground the LiDAR saw between the two, then a rough porch roof at 2.6 m that the roof rule does not know,
    # and one cell of branch at 16 m over it
    porch = cells(-17.5, 10, -15.5, 20)
    rng = np.random.default_rng(3)
    layers["low"][porch] = 52.6 + rng.uniform(-0.4, 0.4, layers["low"][porch].shape).astype(np.float32)
    layers["dsm"][porch] = layers["low"][porch]
    layers["ground"][porch] = np.nan
    branch = (porch[0].start + 4, porch[1].start + 1)
    layers["low"][branch] = layers["dsm"][branch] = 66.0
    monkeypatch.setattr(lidar, "load_layers", lambda cfg, members=None, **more: {
        **{m: layers[m] for m in members}, "origin": layers["origin"], "res": layers["res"]})
    codes = np.full((160, 160), landcover.LOW_VEGETATION, np.uint8)
    (tmp_path / "t_ortho_landcover.tif").write_bytes(b"present")
    monkeypatch.setattr(landcover, "class_grid_local", lambda cfg, res, bounds, **more: codes)
    model = {"strips": [{"a": -0.2, "b": 0.3, "kn": 0.02}, {"a": 0.2, "b": 0.3, "kn": 0.02}], "neighbours": 1,
             "anchors": [[-24.0, 15.0, 0], [11.0, 15.0, 1]], "own": [[-24.0, -20.0, 1]]}
    handed, asked = {}, {}
    real_plan_surface, real_strips = trueortho.plan_surface, trueortho.strip_raster

    def plan_surface(height, origin, plans, **more):
        asked["plan_surface"] = {"height": np.array(height), "plans": list(plans), **more}
        return real_plan_surface(height, origin, plans, **more)

    def strip_raster(lean, surface, origin, **more):
        asked.setdefault("strip_raster", []).append({"model": lean.to_dict(), "surface": np.array(surface), **more})
        return real_strips(lean, surface, origin, **more)

    def correct_photo(rgb, grid, height, origin, **more):
        handed.update(height=np.array(height), more=dict(more))
        unseen = np.zeros(rgb.shape[:2], bool)
        unseen[2, 3:5] = True
        more["masks"]["unseen_roof"] = unseen
        filled = np.zeros(rgb.shape[:2], bool)
        filled[5:7, 1:6] = True
        return rgb + 1, filled, {"model": model, "roofs_measured": 2, "unseen_roof_share": 0.03125}

    monkeypatch.setattr(trueortho, "plan_surface", plan_surface)
    monkeypatch.setattr(trueortho, "strip_raster", strip_raster)
    monkeypatch.setattr(trueortho, "correct_photo", correct_photo)
    rgb = np.zeros((8, 8, 3), np.uint8)
    wide = (boxes["old"][0], boxes["old"][1], boxes["old"][2] + 2.5, boxes["old"][3])  # the plan with its porch
    plans, new = [box(*wide), box(*boxes["new"])], [False, True]
    cfg = {"name": "t_ortho", "true_ortho_options": {"texture": True, "unseen_roof": "flat", "fit": {"own_margin": 1.1}}}
    job = _ortho_job(plans, new, eaves=[5.5, None], tops=[6.0, 6.0])
    out, qa = bs._true_ortho_step(cfg, rgb, "the grid", job)
    report, made = qa["true_ortho"], job["made"]
    # the plan surface is asked with the roof surface the lean is measured on, what the LiDAR saw in every cell
    # (taken from the roof layers), the new buildings to skip, the eaves as fallback and the tops as ceiling
    wanted = asked["plan_surface"]
    assert np.array_equal(wanted["height"], handed["height"]) and wanted["plans"] == plans
    assert wanted["skip"] == new and wanted["fallback_m"] == [5.5, None] and wanted["top_m"] == [6.0, 6.0]
    assert wanted["res"] == 0.5 and wanted["seen"].shape == (160, 160) and wanted["seen"].dtype == np.float32
    assert wanted["seen"][branch] == pytest.approx(16.0, abs=0.01)  # what the LiDAR saw there: the branch
    assert np.isnan(wanted["seen"][0, 0])  # nothing solid on open ground
    # correct_photo measures the lean on the roof surface and corrects with the plan surface; the land cover's
    # classes, the dict for the unseen roof and the config's options go with it
    surface = handed["more"]["surface"]
    assert handed["more"]["kinds"] is codes and handed["more"]["texture"] is True
    assert handed["more"]["unseen_roof"] == "flat" and handed["more"]["fit"] == {"own_margin": 1.1}
    assert not handed["height"][porch].any(), "the roof rule does not know the porch"
    porch_cells = surface[porch]
    assert (surface[cells(*wide)] > 0).all(), "every cell of the plan has a height, the strip of ground too"
    # ... the porch at its own height, and the branch above the building's top not believed
    assert np.median(porch_cells) == pytest.approx(2.6, abs=0.5) and porch_cells.max() < 7.0
    rows, cols = cells(*boxes["new"])
    assert not surface[rows, cols].any(), "a building newer than the photo keeps the ground's picture"
    # what the step made, for the steps after it and for the record
    assert np.array_equal(made["surface"], surface) and made["surface"].dtype == np.float32
    assert made["filled"].dtype == bool and int(made["filled"].sum()) == 10
    assert made["unseen_roof"].dtype == bool and int(made["unseen_roof"].sum()) == 2
    assert made["model"] == model
    # the one strip raster: made once, from the report's model, on the surface the photo was corrected with
    assert len(asked["strip_raster"]) == 1 and asked["strip_raster"][0]["model"] == model
    assert np.array_equal(asked["strip_raster"][0]["surface"], surface) and asked["strip_raster"][0]["res"] == 0.5
    assert made["strips"].dtype == np.uint8 and made["strips"].shape == (160, 160)
    assert set(np.unique(made["strips"])) == {0, 1}
    # the QA: the unseen share, the plan surface's counts, and the model without its long lists
    assert report["unseen_roof_share"] == 0.03125
    assert report["plan_surface"]["plan_cells"] > report["plan_surface"]["roof_cells"] > 0
    assert report["plan_surface"]["over_top_cells"] == 1 and report["plan_surface"]["left_cells"] == 0
    assert report["model"] == {"strips": model["strips"], "anchors": 2, "neighbours": 1, "own": 1}
    # every raster of `made` survives the cache to the bit
    back = bs.unpack_made(bs.pack_made(made))
    assert set(back) == set(made) and back["model"] == model
    for name in ("filled", "unseen_roof", "surface", "strips"):
        assert back[name].dtype == made[name].dtype and np.array_equal(back[name], made[name])
