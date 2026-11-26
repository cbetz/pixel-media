"""The ground photo's chain as scripts/05_build_scene.py wires it (the fix round of Nov. 24, second half):
the photo as fetched, true-ortho, ground fills, shadows, strip balance, tone, lawns, water paint.

Each test starts from one wiring of that round: what a step is handed (the photo's near-infrared band, the
plans as labels, the lean model's strip raster, the made-up pixels, the roof surface, the water the band
confirms, the strips' suns), that the step's key changes when that input changes and only then, that a build
which starts from any later cache hands the steps that still run what a build from the tiles hands them, and
that an area without the new keys, the band or a reviewed entry gets the calls it always got.

The photo modules are the stand-ins of tests/test_scene.py (fixture photo_chain: area_photo alone) and of
tests/test_scene_glue.py (fixture site: a whole build); tests/scene_stand_ins.py holds what both share.
"""

import json

import numpy as np
import pytest
from shapely.geometry import Polygon

import scene_stand_ins as stand
from pixelmedia.projection import REPO_ROOT
from test_scene import _all_on, _rect, _the_package_as_it_is_now, build_scene, photo_chain  # noqa: F401
from test_scene_glue import CFG, _lonlat_ring, _texture_bytes, site  # noqa: F401

CHAIN = ["true_ortho", "ground_fills", "shadows", "strip_balance", "tone", "lawns", "water_paint"]
POND = (500, 300, 560, 350)  # photo pixels of the chain's area without a LiDAR return: 14 m by 11 m of water
FULL = {"strip_balance": {"blend_m": 40}, "water_paint": True, "lidar_water_min_m2": 20}


def _plans(grid):
    """Three buildings as shapely plans in local meters (the chain's own plans are names)."""
    return [Polygon(_rect(grid, *box)) for box in ((100, 100, 300, 200), (400, 60, 500, 140), (60, 330, 140, 410))]


def _go(chain, cfg, **more):
    """area_photo with real plans, flags and a made-receiver: (rgb, QA, made)."""
    made = {}
    rgb, _, qa = build_scene.area_photo(cfg, more.pop("plans", _plans(chain.grid)), more.pop("new", [False, True, False]),
                                        more.pop("upstream", "buildings-1"), log=more.pop("log", lambda *_: None),
                                        made=made, **more)
    return rgb, qa, made


def _names(chain):
    return [call[0] for call in chain]


def _fill_entry(grid, name="gone house", buffer_m=2.5, **more):
    """A reviewed ground fill of the chain's area: a polygon on the photo's pixels [20, 50) x [40, 60)."""
    ring = _rect(grid, 20, 40, 50, 60)
    lon, lat = grid.frame.to_wgs84([pt[0] for pt in ring], [pt[1] for pt in ring])
    points = [[float(a), float(b)] for a, b in zip(lon, lat)]
    return {"id": name, "area": "t_photo_chain", "lonlat": points[0], "buffer_m": buffer_m, "polygon": points,
            "reason": "the roof's picture lies on a lot the LiDAR shows empty", "source": "test", "reviewed": "2026-11-24",
            **more}


def _give_fills(monkeypatch, chain, entries):
    """Put entries into the reviewed list the build reads. (The loader's own checks need the area's ground
    polygon, which this camera-less area has none of: tests/test_reviewed.py holds the loader to them.)"""
    from pixelmedia import reviewed

    chain.fills.write_text(json.dumps({"about": "test", "entries": entries}))
    monkeypatch.setattr(reviewed, "ground_fills", lambda cfg, path=None: [e for e in entries if e["area"] == cfg["name"]])


def _everything(monkeypatch, chain, **more):
    """The chain's area with every step on: the band, a pond the LiDAR got no return from, one ground fill."""
    stand.lidar_layers(monkeypatch, chain.grid, chain.seen, POND)
    bands = stand.give_bands(monkeypatch, chain.grid, dark=POND)
    _give_fills(monkeypatch, chain, [_fill_entry(chain.grid)])
    return _all_on(**FULL, **more), bands


def test_the_steps_follow_their_switches_and_the_reviewed_list(photo_chain, monkeypatch):
    on = build_scene.photo_steps_on
    # the chain of this round, and after it the rail paint of round R1 (tests/test_scene_rail.py)
    assert build_scene.PHOTO_STEPS == (*CHAIN, "rail_paint")
    # the two switches of this round: the strip balance after the shadows, the water paint last
    cfg = _all_on(strip_balance=True, water_paint={"texture": 0.2}, lidar_water_min_m2=20)
    assert on(cfg) == ["true_ortho", "shadows", "strip_balance", "tone", "lawns", "water_paint"]
    assert on({**cfg, "strip_balance": False, "water_paint": None}) == ["true_ortho", "shadows", "tone", "lawns"]
    # the ground fills are switched by the reviewed list: an entry for the area, and the true-ortho step
    _give_fills(monkeypatch, photo_chain, [_fill_entry(photo_chain.grid)])
    assert on(cfg) == ["true_ortho", "ground_fills", "shadows", "strip_balance", "tone", "lawns", "water_paint"]
    assert "ground_fills" not in on({**cfg, "true_ortho": False})
    assert "ground_fills" not in on({**cfg, "name": "t_another_area"})  # the entry is another area's
    _give_fills(monkeypatch, photo_chain, [])
    assert "ground_fills" not in on(cfg)
    # the photos that are kept: after the slow steps, and the last one of the chain
    assert build_scene.PHOTO_STEPS_CACHED == ("true_ortho", "shadows", "lawns", "water_paint")
    # every step has its function, and with it a key of its own
    assert {step: names[-1] for step, names in build_scene.STEP_FUNCTIONS.items() if step in CHAIN} == {
        "true_ortho": "_true_ortho_step", "ground_fills": "_ground_fills_step", "shadows": "_shadows_step",
        "strip_balance": "_strip_balance_step", "tone": "_tone_step", "lawns": "_lawns_step",
        "water_paint": "_water_paint_step"}


def test_the_chain_runs_in_its_order_and_every_step_gets_what_the_ones_before_made(photo_chain, monkeypatch):
    seen, grid = photo_chain.seen, photo_chain.grid
    cfg, bands = _everything(monkeypatch, photo_chain)
    heights = {"eaves": [6.0, 3.0, None], "tops": [9.0, 3.5, 8.0]}
    rgb, qa, made = _go(photo_chain, cfg, handed=heights)
    assert _names(photo_chain) == ["true_ortho", "ground_fills", "suns", "shadows", "strip_balance", "tone", "lawns",
                                   "water_paint"]
    assert qa["photo_steps"]["on"] == CHAIN and qa["photo_steps"]["from_cache"] == []
    assert set(qa["photo_steps"]["seconds"]) == set(CHAIN)
    by_true_ortho = stand.made_by_true_ortho(grid)
    origin, res, lattice = stand.lattice(grid)

    # C1: the bands are read once, and the steps that read them get these very arrays
    assert bands.asked == ["t_photo_chain"]
    # C6: the true-ortho step gets the buildings' eaves and tops with the plans
    assert seen["true_ortho"] == heights

    # D6: the ground fill works on the true-ortho photo, with the lean model, the strips and the surface of that
    # step: one mask for all places, what stands is blocked
    fill = seen["fill_ground"]
    assert fill["photo"][5, 7, 0] == 27 and not (fill["photo"][45, 30] == stand.FILL_RGB).all()
    assert np.array_equal(fill["blocked"], by_true_ortho["surface"] > 0)
    gone, = seen["gone_roof_mask"]
    assert gone["height"] is None and gone["buffer_m"] == 2.5  # a polygon is filled as drawn, grown by its buffer
    assert np.array_equal(gone["strips"], by_true_ortho["strips"])
    assert gone["plan"].symmetric_difference(Polygon(_rect(grid, 20, 40, 50, 60))).area < 0.01
    assert fill["mask"].any() and qa["ground_fills"]["entries"] == [
        {"id": "gone house", "height_m": None, "buffer_m": 2.5, "mask_m2": float(fill["mask"].sum()) * 0.25,
         "standing_m2": float((fill["mask"] & fill["blocked"]).sum()) * 0.25}]
    assert qa["ground_fills"]["painted_px"] == 600 and qa["ground_fills"]["deep_px"] == 0

    # C8: the suns are found once, on the photo the shadow step is handed (filled, not yet relit), and the same
    # suns go to the cast shade and to the shadow step
    assert (seen["suns"]["photo"][45, 30] == stand.FILL_RGB).all() and seen["suns"]["photo"][0, 0, 1] != 60
    assert np.array_equal(seen["suns"]["photo"], seen["shadows"]["photo"])
    assert np.array_equal(seen["suns"]["roofs"], seen["shadows"]["roofs"])  # searched with the roofs the step gets
    suns = [list(sun) for sun in stand.SUNS]
    assert seen["cast_shade"]["suns"] == suns == [list(sun) for sun in seen["shadows"]["suns"]] == made["suns"]
    # the water: the no-return patches judged by the band, off the plans grown a meter, with the height of the
    # LiDAR surface and the cast shade
    asked = seen["confirm_water"]
    assert asked["band"] and asked["min_m2"] == 20.0 and asked["shade"] is not None
    pond = stand.cells(grid, *POND)
    assert asked["candidates"]["lidar_void"][pond].mean() > 0.9 and not asked["candidates"]["lidar_void"][:10, :10].any()
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    on_plans = rasterize([(g, 1) for g in _plans(grid)], out_shape=lattice, fill=0, dtype="uint8",
                         transform=Affine(res, 0.0, origin[0], 0.0, -res, origin[1])).astype(bool)
    assert on_plans.any() and np.array_equal(asked["exclude"], build_scene._grown(on_plans, 2)), "the plans, grown a meter"
    assert asked["height"].max() == pytest.approx(1.0) and asked["height"][pond].max() == 0.0  # dsm less ground
    water = made["water"]
    assert water.dtype == bool and water.shape == lattice and water[pond].mean() > 0.9 and water.sum() < 1.2 * pond_cells(pond)
    assert qa["lidar_water"]["confirmed"] == 1 and qa["lidar_water"]["candidates"] == 1 and qa["lidar_water"]["shade_known"]
    assert qa["lidar_water"]["patches"][0]["water"] is True and qa["lidar_water"]["pieces"] == 1

    # C5: the shadow step gets the plans as labels, the strips of the lean model, the roofs to relight, the
    # NDVI, and leaves the confirmed water (grown by the rim) alone
    shadow = seen["shadows"]
    assert (shadow["roofs"] == 3).all() and np.array_equal(shadow["strips"], by_true_ortho["strips"])
    assert shadow["relight_roofs"] is True and shadow["ndvi"] is bands.ndvi
    assert np.array_equal(shadow["leave"], build_scene._grown(water, build_scene.LIDAR_WATER_RIM_CELLS))
    assert photo_chain[3] == ("shadows", 0.0, int(shadow["leave"].sum()))

    # D3: the strip balance after the shadows and before the tone, on the same strips, with the config's blend
    balance = seen["balance_strips"]
    assert (balance["photo"][..., 1] == 60).all() and balance["photo"][24, 8, 0] != 251
    assert np.array_equal(balance["strips"], by_true_ortho["strips"]) and balance["options"] == {"blend_m": 40}
    assert seen["tone"]["photo"][24, 8, 0] == 251 and (seen["tone"]["photo"][..., 2] != 7).any()
    # ... and the tone step keeps the white level of before the shadow step
    assert photo_chain[5][0] == "tone" and photo_chain[5][1] == qa["shadows_white_level_before"] == 216.0
    assert qa["strip_balance"]["curves"][0]["gain_rgb"] == [1.1, 1.1, 1.1] and qa["strip_balance"]["blend_m"] == 40.0

    # C7: the lawn step gets the band, the LiDAR's cover, the made-up pixels (the true-ortho mask joined with
    # the ground fill, a bool mask on the photo's pixels), the roof surface to keep, and the water's outlines
    lawn = seen["lawns"]
    assert (lawn["photo"][..., 2] == 7).all() and lawn["photo"][4, 6, 1] != 200
    assert lawn["ndvi"] is bands.ndvi and tuple(lawn["lattice_origin"]) == origin and lawn["lattice_res"] == res
    assert lawn["open_ground"].dtype == bool and lawn["open_ground"].shape == lattice
    assert lawn["canopy_h"].dtype == np.float32 and lawn["canopy_h"].shape == lattice
    painted = np.zeros(grid.shape, bool)
    painted[40:60, 20:50] = True
    assert lawn["filled"].dtype == bool and np.array_equal(lawn["filled"], by_true_ortho["filled"] | painted)
    assert np.array_equal(made["filled"], lawn["filled"])
    keep, = lawn["keep"]
    assert keep.dtype == bool and np.array_equal(keep, by_true_ortho["surface"] > 0)  # no foliage in this band
    assert len(lawn["water"]) == 1 and lawn["water"][0].area == pytest.approx(float(water.sum()) * 0.25)
    assert photo_chain[6] == ("lawns", 3, 1, {})

    # C8: the water paint is last, on the lawns' photo, with the same water
    paint = seen["paint_water"]
    assert paint["photo"][4, 6, 1] == 200 and np.array_equal(paint["water"], water) and paint["options"] == {}
    assert (rgb[4:12, 4:12] == stand.PAINT_RGB).all() and qa["water_paint"]["pixels"] == 64
    # ... and the bodies of the water-bodies file are made with it, from the same raster
    assert np.array_equal(seen["water_bodies"]["water"], water) and seen["water_bodies"]["band"]
    bodies = made["water_bodies"]
    assert bodies["type"] == "FeatureCollection" and len(bodies["features"]) == 1
    assert bodies["features"][0]["properties"]["source"] == "lidar_void"
    assert bodies["features"][0]["properties"]["area_m2"] == pytest.approx(float(water.sum()) * 0.25, abs=0.06)

    # what the chain made is all there for the caller, in the types the later steps need
    assert set(made) == {"filled", "unseen_roof", "surface", "strips", "model", "suns", "water", "water_bodies"}
    assert made["surface"].dtype == np.float32 and made["strips"].dtype == np.uint8 and made["unseen_roof"].dtype == bool
    assert np.array_equal(made["unseen_roof"], by_true_ortho["unseen_roof"]) and made["model"] == by_true_ortho["model"]


def pond_cells(at):
    return (at[0].stop - at[0].start) * (at[1].stop - at[1].start)


def _snapshot(seen):
    """What the stand-ins were handed, as one digest per call."""
    return {name: build_scene.digest(what) for name, what in seen.items() if name != "lidar_layers"}


@pytest.mark.parametrize("after, again", [
    ("true_ortho", ["ground_fills", "suns", "shadows", "strip_balance", "tone", "lawns", "water_paint"]),
    ("shadows", ["strip_balance", "tone", "lawns", "water_paint"]),
    ("lawns", ["water_paint"]),
    ("water_paint", []),
])
def test_a_build_from_a_later_cache_hands_every_step_what_a_build_from_the_tiles_hands_it(photo_chain, monkeypatch,
                                                                                          tmp_path, after, again):
    # What a step derives and a later step needs (the filled mask, the surface, the strips, the water, the suns)
    # is kept with the photo of every cached step: a build that starts after any of them hands the steps that
    # still run the same inputs, and returns the same photo and the same made-things
    cfg, _ = _everything(monkeypatch, photo_chain)
    first, qa, made = _go(photo_chain, cfg)
    cold = _snapshot(photo_chain.seen)
    kept = list(build_scene.PHOTO_STEPS_CACHED)
    for later in kept[kept.index(after) + 1:]:  # the photos after this one are gone: the build starts from it
        (tmp_path / "processed" / f"t_photo_chain_cache_photo_{later}.npz").unlink()
    del photo_chain[:]
    photo_chain.seen.clear()
    again_rgb, again_qa, again_made = _go(photo_chain, cfg)
    assert _names(photo_chain) == again and again_qa["photo_steps"]["from_cache"] == CHAIN[:CHAIN.index(after) + 1]
    assert np.array_equal(again_rgb, first)
    warm = _snapshot(photo_chain.seen)
    assert set(warm) <= set(cold) and bool(warm) == bool(again)
    assert {name: cold[name] for name in warm} == warm  # every step that ran again was handed what it was handed cold
    assert set(again_made) == set(made) and build_scene.digest(again_made) == build_scene.digest(made)
    for key in ("true_ortho", "ground_fills", "shadows", "strip_balance", "lidar_water", "water_paint", "photo_keys"):
        assert again_qa[key] == qa[key]  # each cache carries the record of every step before it
    # the lawn step's filled mask is a bool mask on the photo's pixels whichever cache the build started from
    if "lawns" in again:
        assert photo_chain.seen["lawns"]["filled"].dtype == bool and photo_chain.seen["lawns"]["filled"].shape == first.shape[:2]
    # and once more, from the caches just written: nothing
    del photo_chain[:]
    assert np.array_equal(_go(photo_chain, cfg)[0], first) and photo_chain == []


def test_the_caches_hold_the_photo_the_record_and_what_was_made(photo_chain, monkeypatch, tmp_path):
    cfg, _ = _everything(monkeypatch, photo_chain)
    _, qa, made = _go(photo_chain, cfg)
    folder = tmp_path / "processed"
    assert sorted(p.name for p in folder.iterdir()) == [
        "t_photo_chain_cache_landcover_px.npz", "t_photo_chain_cache_photo_lawns.npz",
        "t_photo_chain_cache_photo_shadows.npz", "t_photo_chain_cache_photo_true_ortho.npz",
        "t_photo_chain_cache_photo_water_paint.npz"]
    held = {}
    for step in build_scene.PHOTO_STEPS_CACHED:
        with np.load(folder / f"t_photo_chain_cache_photo_{step}.npz", allow_pickle=False) as z:
            assert set(z.files) == {"key", "rgb", "meta", "made"} and str(z["key"]) == qa["photo_keys"][step]
            held[step] = build_scene.unpack_made(z["made"])
    # after the true-ortho step: its masks, surface, strips and model; the fill, the suns and the water come later
    assert set(held["true_ortho"]) == {"filled", "unseen_roof", "surface", "strips", "model"}
    assert not held["true_ortho"]["filled"][45, 30] and held["shadows"]["filled"][45, 30]  # the ground fill joined
    assert set(held["shadows"]) == set(held["lawns"]) == set(held["water_paint"]) == set(made)
    assert build_scene.digest(held["water_paint"]) == build_scene.digest(made)
    # a cache laid out as before this round (no made-things) is no cache: the chain starts again
    path = folder / "t_photo_chain_cache_photo_water_paint.npz"
    with np.load(path, allow_pickle=False) as z:
        old = {name: z[name] for name in ("key", "rgb", "meta")}
    np.savez(path, **old)
    del photo_chain[:]
    _go(photo_chain, cfg)
    assert _names(photo_chain) == ["water_paint"]


def test_packed_rasters_come_back_to_the_bit():
    rng = np.random.default_rng(5)
    made = {"filled": rng.random((37, 53)) > 0.9, "surface": (rng.random((20, 31)) * 9).astype(np.float32),
            "strips": (rng.random((20, 31)) > 0.5).astype(np.uint8), "none": None, "suns": [[191.777, 30.237]],
            "model": {"strips": [{"a": 1.0}], "anchors": [[1.5, 2.5, 0]]}, "empty": np.zeros((0, 4), bool),
            "labels": rng.integers(0, 4000, (5, 7)).astype(np.int32)}
    packed = build_scene.pack_made(made)
    assert packed.dtype == np.uint8 and packed.ndim == 1
    back = build_scene.unpack_made(packed)
    assert list(back) == list(made)
    for name, value in made.items():
        if isinstance(value, np.ndarray):
            assert back[name].dtype == value.dtype and back[name].shape == value.shape and np.array_equal(back[name], value)
            assert back[name].flags.writeable, "a step may add to a mask it was handed"
        else:
            assert back[name] == value
    assert build_scene.digest(back) == build_scene.digest(made)
    assert build_scene.unpack_made(build_scene.pack_made({})) == {}


KEY_STEPS = [step for step in CHAIN]


@pytest.mark.parametrize("setting, value, again", [
    ("true_ortho_options", {"texture": True, "unseen_roof": "flat"}, KEY_STEPS),
    ("lidar_water_min_m2", 30, KEY_STEPS[2:]),
    ("strip_balance", {"blend_m": 20}, KEY_STEPS[3:]),
    ("strip_balance", True, KEY_STEPS[3:]),
    ("photo_tone", {"pavement": 150}, KEY_STEPS[4:]),
    ("lawn_landcover", {"shade": 0.35, "texture": 2.5}, KEY_STEPS[5:]),
    ("lawn_building_margin_m", 0.25, KEY_STEPS[5:]),
    ("dried_ponds", {"reach_m": 30}, KEY_STEPS[5:]),
    ("water_paint", {"texture": 0.1}, KEY_STEPS[6:]),
    # settings of other scripts and of the scene, not of the photo: no step again
    ("tree_tint", "position", []),
    ("frame_check", {"fill": 0.004}, []),
    ("repaint_river", False, []),
    ("repaint_bodies", False, []),
    ("repaint_round_plain", True, []),
])
def test_each_new_setting_is_in_its_own_steps_key_and_in_no_earlier_one(photo_chain, monkeypatch, setting, value, again):
    cfg, _ = _everything(monkeypatch, photo_chain)
    _, before, _ = _go(photo_chain, cfg)
    del photo_chain[:]
    _, after, _ = _go(photo_chain, {**cfg, setting: value})
    assert [s for s in CHAIN if after["photo_keys"][s] != before["photo_keys"][s]] == again
    ran = [name for name in _names(photo_chain) if name != "suns"]
    # a step whose photo is not kept runs again with the step after it: the chain restarts after the last kept
    # photo before the first changed key
    first = CHAIN.index(again[0]) if again else len(CHAIN)
    start = max([CHAIN.index(s) + 1 for s in build_scene.PHOTO_STEPS_CACHED if CHAIN.index(s) < first], default=0)
    assert ran == (CHAIN[start:] if again else [])
    del photo_chain[:]
    _go(photo_chain, {**cfg, setting: value})  # the same again: nothing
    assert photo_chain == []


def test_the_bands_key_is_in_the_keys_of_the_steps_that_read_them(photo_chain, monkeypatch, tmp_path):
    from pixelmedia import ndvi, roofs

    cfg, _ = _everything(monkeypatch, photo_chain)
    _, before, _ = _go(photo_chain, cfg)
    del photo_chain[:]
    monkeypatch.setattr(ndvi, "cache_key", lambda cfg: "bands-2")  # other source files, another lattice, other code
    _, after, _ = _go(photo_chain, cfg)
    # the shadow step reads the NDVI and the water the band confirms; everything after it follows. The
    # true-ortho step and the ground fills read no band: their keys stay, and the true-ortho photo is the start
    # (the fills' photo is not kept, so they are painted again on the way)
    assert [s for s in CHAIN if after["photo_keys"][s] != before["photo_keys"][s]] == CHAIN[2:]
    assert _names(photo_chain) == ["ground_fills", "suns", "shadows", "strip_balance", "tone", "lawns", "water_paint"]
    # alone, each step that reads the band holds its key by itself; the tone step, which reads none, does not
    for alone, follows in (({"shadow_correct": True}, True), ({"lawn_correct": "landcover", "lawn_landcover": {}}, True),
                           ({"photo_tone": {"pavement": 138}}, False)):
        one = {**PHOTO_ONLY, **alone}
        keys = []
        for name in ("bands-2", "bands-3"):
            monkeypatch.setattr(ndvi, "cache_key", lambda cfg, name=name: name)
            keys.append(_go(photo_chain, one)[1]["photo_key"])
        assert (keys[0] != keys[1]) is follows, alone
    # the roofs read the bands by themselves (roofs.area_inputs): their key holds the bands' key too
    monkeypatch.setattr(build_scene, "PROCESSED", tmp_path / "roofs")
    shaped = []
    monkeypatch.setattr(roofs, "for_area", lambda cfg: shaped.append(1) or {
        "buildings": [], "dropped": [], "added": [], "snap": [], "rejected": [], "options": {}})
    roofs_cfg = {"name": "t_photo_chain", "building_shapes": "roofs", "roofs": {}}
    keys = []
    for name in ("bands-3", "bands-3", "bands-4"):
        monkeypatch.setattr(ndvi, "cache_key", lambda cfg, name=name: name)
        keys.append(build_scene.shaped_roofs(roofs_cfg, log=lambda *_: None)[1])
    assert keys[0] == keys[1] != keys[2] and len(shaped) == 2


def test_the_land_cover_is_upstream_of_the_strip_balance(photo_chain, monkeypatch):
    # the balance matches the strips class by class: when the land cover on the photo's pixels changes (its key
    # is a step's of its own), the balance and everything after it is made again; the steps before it are not
    cfg, _ = _everything(monkeypatch, photo_chain)
    _, before, _ = _go(photo_chain, cfg)
    del photo_chain[:]
    monkeypatch.setitem(build_scene.STEP_VERSIONS, "landcover_px", build_scene.STEP_VERSIONS["landcover_px"] + 1)
    _, after, _ = _go(photo_chain, cfg)
    assert [s for s in CHAIN if after["photo_keys"][s] != before["photo_keys"][s]] == CHAIN[3:]
    assert _names(photo_chain) == CHAIN[3:]  # from the shadow step's photo
    # alone after the shadows, without the tone step and the lawns: the balance holds the key by itself
    alone = {k: v for k, v in cfg.items() if k not in ("photo_tone", "lawn_correct", "lawn_landcover", "water_paint")}
    keys = []
    for version in (3, 3, 4):
        monkeypatch.setitem(build_scene.STEP_VERSIONS, "landcover_px", version)
        keys.append(_go(photo_chain, alone)[1]["photo_keys"]["strip_balance"])
    assert keys[0] == keys[1] != keys[2]


PHOTO_ONLY = {"name": "t_photo_chain", "bbox_wgs84": [-75.399685, 39.911963, -75.378087, 39.929568],
              "projection_origin": [-75.3889, 39.9208], "imagery_zoom": 19, "clip_frames_to_area": True,
              "imagery": {"service": "TEST_2021"}}


def test_the_reviewed_list_and_the_footprint_file_are_in_the_fill_steps_key(photo_chain, monkeypatch, tmp_path):
    cfg, _ = _everything(monkeypatch, photo_chain)
    _, before, _ = _go(photo_chain, cfg)
    # another entry: the fills run again and everything after them; the true-ortho photo is the start
    del photo_chain[:]
    _give_fills(monkeypatch, photo_chain, [_fill_entry(photo_chain.grid, buffer_m=4.0)])
    _, after, _ = _go(photo_chain, cfg)
    assert [s for s in CHAIN if after["photo_keys"][s] != before["photo_keys"][s]] == CHAIN[1:]
    assert _names(photo_chain)[:2] == ["ground_fills", "suns"] and photo_chain.seen["gone_roof_mask"][-1]["buffer_m"] == 4.0
    # the same list written again changes nothing
    del photo_chain[:]
    photo_chain.fills.write_bytes(photo_chain.fills.read_bytes())
    assert _go(photo_chain, cfg)[1]["photo_keys"] == after["photo_keys"] and photo_chain == []
    # the footprint file, of which an entry may name a footprint: another file, the fills again
    (tmp_path / "t_photo_chain_buildings.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    _, with_file, _ = _go(photo_chain, cfg)
    assert [s for s in CHAIN if with_file["photo_keys"][s] != after["photo_keys"][s]] == CHAIN[1:]
    # the last entry taken out: the step is off, and the chain is the one without it
    del photo_chain[:]
    _give_fills(monkeypatch, photo_chain, [])
    _, without, _ = _go(photo_chain, cfg)
    assert "ground_fills" not in without["photo_keys"] and "ground_fills" not in without
    assert without["photo_keys"]["true_ortho"] == before["photo_keys"]["true_ortho"]
    assert _names(photo_chain)[0] == "suns" and "ground_fills" not in _names(photo_chain)
    assert not photo_chain.seen["lawns"]["filled"][45, 30]  # no fill joined the made-up pixels this time


def test_a_ground_fill_of_a_footprint_is_swept_by_the_buildings_height(photo_chain, monkeypatch, tmp_path):
    # D6: an entry that names a footprint is swept to where its roof's picture lies: the height is the footprint
    # file's own eave height and a meter for the roof, six meters where the file has none
    grid = photo_chain.grid
    cfg, _ = _everything(monkeypatch, photo_chain)

    def feature(objectid, box, height):
        ring = _rect(grid, *box)
        lon, lat = grid.frame.to_wgs84([pt[0] for pt in ring + ring[:1]], [pt[1] for pt in ring + ring[:1]])
        return {"type": "Feature", "properties": {"objectid": objectid, "height_attr_m": height},
                "geometry": {"type": "Polygon", "coordinates": [[[float(a), float(b)] for a, b in zip(lon, lat)]]}}

    (tmp_path / "t_photo_chain_buildings.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        feature(7001, (20, 40, 50, 60), 5.82), feature(7002, (600, 400, 640, 430), None),
        feature(7003, (280, 180, 330, 230), 4.0)]}))
    entries = []
    for name, objectid, box in (("a", 7001, (20, 40, 50, 60)), ("b", 7002, (600, 400, 640, 430)),
                                ("c", 7003, (280, 180, 330, 230))):
        entry = _fill_entry(grid, name=name)
        del entry["polygon"]
        ring = _rect(grid, *box)
        lon, lat = grid.frame.to_wgs84(ring[0][0], ring[0][1])
        entries.append({**entry, "footprint": objectid, "lonlat": [float(lon), float(lat)]})
    _give_fills(monkeypatch, photo_chain, entries)
    _, qa, _ = _go(photo_chain, cfg)
    first, second, third = photo_chain.seen["gone_roof_mask"]
    assert first["height"] == pytest.approx(6.82) and second["height"] == 6.0 and third["height"] == 5.0
    assert first["plan"].symmetric_difference(Polygon(_rect(grid, 20, 40, 50, 60))).area < 0.01  # the outline, not grown
    record = qa["ground_fills"]["entries"]
    assert [(e["id"], e["footprint"], e["height_m"]) for e in record] == [
        ("a", 7001, pytest.approx(6.82)), ("b", 7002, 6.0), ("c", 7003, 5.0)]
    # the record says how much of a place stands today and is left alone: the third footprint reaches onto a
    # building of the surface the photo was corrected with
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    origin, res, lattice = stand.lattice(grid)
    place = rasterize([(third["plan"].buffer(2.5), 1)], out_shape=lattice, fill=0, dtype="uint8",
                      transform=Affine(res, 0.0, origin[0], 0.0, -res, origin[1])).astype(bool)
    standing = float((place & (stand.made_by_true_ortho(grid)["surface"] > 0)).sum()) * res * res
    assert [e["standing_m2"] for e in record] == [0.0, 0.0, round(standing, 1)] and 0 < standing < record[2]["mask_m2"]
    # the places are one mask, painted in one call
    assert _names(photo_chain).count("ground_fills") == 1
    one, two = stand.cells(grid, 20, 40, 50, 60), stand.cells(grid, 600, 400, 640, 430)
    assert photo_chain.seen["fill_ground"]["mask"][one].all() and photo_chain.seen["fill_ground"]["mask"][two].all()
    # a footprint the file does not have stops the build, and so does a place too deep to be painted from its rim
    _give_fills(monkeypatch, photo_chain, [{**entries[0], "footprint": 9999}])
    with pytest.raises(ValueError, match="9999"):
        _go(photo_chain, cfg)
    _give_fills(monkeypatch, photo_chain, entries[:1])
    photo_chain.seen["fill_ground_deep_px"] = 1234
    with pytest.raises(ValueError, match="1,234 pixels.*too deep"):
        _go(photo_chain, cfg)


def test_without_a_lean_model_nothing_is_balanced_and_a_ground_fill_is_refused(photo_chain, monkeypatch):
    cfg, _ = _everything(monkeypatch, photo_chain)
    real = build_scene._true_ortho_step

    def no_model(cfg, rgb, grid, job):
        out, qa = real(cfg, rgb, grid, job)
        job["made"].update(strips=None, model=None)
        return out, qa

    monkeypatch.setattr(build_scene, "_true_ortho_step", no_model)
    with pytest.raises(ValueError, match="gone house.*no lean model"):
        _go(photo_chain, cfg)
    _give_fills(monkeypatch, photo_chain, [])
    del photo_chain[:]
    _, qa, made = _go(photo_chain, cfg)
    # no strip raster: the shadow step finds its own strips, and the balance leaves the photo as it is and says so
    assert photo_chain.seen["shadows"]["strips"] is None and "strip_balance" not in _names(photo_chain)
    assert qa["strip_balance"]["changed"] is False and "no strip raster" in qa["strip_balance"]["note"]
    assert made["strips"] is None


def test_an_area_without_the_band_gets_the_water_and_the_calls_it_always_got(photo_chain, monkeypatch):
    # C8, opt-in: no four-band photo. Every no-return patch is water, as before the band was read; nothing is
    # judged; the shadow step finds its own suns; the lawn step gets no band and no made-up mask
    grid = photo_chain.grid
    stand.lidar_layers(monkeypatch, grid, photo_chain.seen, POND)
    plans = _plans(grid)
    cfg = _all_on(lidar_water_min_m2=20)
    rgb, qa, made = _go(photo_chain, cfg, plans=plans)
    assert _names(photo_chain) == ["true_ortho", "shadows", "tone", "lawns"]  # no sun search before the shadow step
    void, outlines = build_scene.lidar_voids(cfg, plans, 20.0)
    asked = photo_chain.seen["confirm_water"]
    assert asked["band"] is False and list(asked["candidates"]) == ["lidar_void"]
    assert np.array_equal(asked["candidates"]["lidar_void"], void) and np.array_equal(made["water"], void)
    shadow = photo_chain.seen["shadows"]
    assert shadow["suns"] is None and shadow["ndvi"] is None
    assert np.array_equal(shadow["leave"], build_scene._grown(void, build_scene.LIDAR_WATER_RIM_CELLS))
    lawn = photo_chain.seen["lawns"]
    assert set(lawn) == {"water", "photo"}, "no band: the lawn step's call is the one of before"
    assert [g.wkb for g in lawn["water"]] == [g.wkb for g in outlines] and len(outlines) == 1
    assert qa["lidar_water"] == {"min_m2": 20.0, "min_width_m": build_scene.LIDAR_WATER_MIN_WIDTH_M, "pieces": 1,
                                 "m2": round(outlines[0].area, 1)}
    assert "cast_shade" not in photo_chain.seen and "paint_water" not in photo_chain.seen
    # the suns the shadow step found are kept all the same
    assert made["suns"] == [list(sun) for sun in stand.SUNS]


def test_the_band_without_water_asks_for_no_suns(photo_chain, monkeypatch):
    # the suns are searched before the shadow step only where the water needs them
    stand.give_bands(monkeypatch, photo_chain.grid)
    _, qa, made = _go(photo_chain, _all_on())
    assert _names(photo_chain) == ["true_ortho", "shadows", "tone", "lawns"]
    assert photo_chain.seen["shadows"]["suns"] is None and photo_chain.seen["shadows"]["ndvi"] is not None
    assert "water" not in made and "lidar_water" not in qa
    # the lawns get the band, the made-up mask and the roof keep all the same
    assert set(photo_chain.seen["lawns"]) == {"ndvi", "open_ground", "canopy_h", "lattice_origin", "lattice_res",
                                              "filled", "keep", "water", "photo"}


def test_the_water_is_confirmed_at_the_configs_smallest_size(photo_chain, monkeypatch):
    # one smallest body of water, the config's (lidar_water_min_m2): the no-return patches are found with it and
    # the band's verdict is asked with it, whatever it is
    cfg, _ = _everything(monkeypatch, photo_chain)
    _, qa, _ = _go(photo_chain, {**cfg, "lidar_water_min_m2": 35})
    assert photo_chain.seen["confirm_water"]["min_m2"] == 35.0 and qa["lidar_water"]["min_m2"] == 35.0


def test_the_water_paints_options_reach_the_painter(photo_chain, monkeypatch):
    # "water_paint": true paints with the module's own colour, texture and edge; an object names its own
    cfg, _ = _everything(monkeypatch, photo_chain)
    _go(photo_chain, cfg)
    assert photo_chain.seen["paint_water"]["options"] == {}
    options = {"color": [70, 90, 100], "texture": 0.1, "edge_m": 2.0}
    _, qa, _ = _go(photo_chain, {**cfg, "water_paint": options})
    assert photo_chain.seen["paint_water"]["options"] == options
    assert qa["water_paint"]["texture"] == 0.1 and qa["water_paint"]["color"] == [70, 90, 100]


def test_without_the_true_ortho_step_the_lawns_are_told_there_is_no_made_up_ground(photo_chain, monkeypatch):
    # C7: with the band the lawn step must be told about made-up ground in every build: the true-ortho mask, or
    # False said outright for an area whose true-ortho step is off. There is no roof surface to keep then
    stand.give_bands(monkeypatch, photo_chain.grid)
    cfg = {**PHOTO_ONLY, "shadow_correct": True, "lawn_correct": "landcover", "lawn_landcover": {}}
    _go(photo_chain, cfg)
    lawn = photo_chain.seen["lawns"]
    assert lawn["filled"] is False and "keep" not in lawn and lawn["ndvi"] is not None
    assert photo_chain.seen["shadows"]["strips"] is None and photo_chain.seen["shadows"]["relight_roofs"] is False


def test_the_tone_step_takes_the_white_level_from_the_shadow_steps_report(photo_chain, monkeypatch):
    from pixelmedia import shadows

    correct = shadows.correct

    def with_another_white(*args, **kwargs):
        result = correct(*args, **kwargs)
        result.report["white_level"] = 201.5
        return result

    monkeypatch.setattr(shadows, "correct", with_another_white)
    _, qa, _ = _go(photo_chain, _all_on())
    assert photo_chain[2][:2] == ("tone", 201.5) and qa["shadows_white_level_before"] == 201.5


def test_a_strip_with_too_few_shadows_is_said_aloud_and_flagged(photo_chain, monkeypatch):
    # repair-shadows' request: the module gives a strip a sun however few shadows it shows, and says so in its
    # report (strips_given.strips_without_enough_shadows). The build repeats it in its log and at the top of the
    # QA, and prints what the step did on the roofs; a report without such a strip adds nothing
    from pixelmedia import shadows

    correct = shadows.correct
    unsure = []

    def with_a_thin_strip(*args, **kwargs):
        result = correct(*args, **kwargs)
        result.report["strips_given"] = {"sun_of_strip": {"0": 1, "1": 0}, "strips_without_enough_shadows": list(unsure)}
        result.report["roofs_relit"] = {"roofs": 12}
        return result

    monkeypatch.setattr(shadows, "correct", with_a_thin_strip)
    said = []
    _, qa, _ = _go(photo_chain, _all_on(), log=said.append)
    assert "shadows_strips_without_enough_shadows" not in qa and not any("WARNING" in line for line in said)
    assert any("roofs relit" in line and '"roofs": 12' in line for line in said)
    unsure.append("1")
    del said[:]
    _, qa, _ = _go(photo_chain, _all_on(), new=[True, False, False], log=said.append)  # other flags: from the tiles
    assert qa["shadows_strips_without_enough_shadows"] == ["1"] == qa["shadows"]["strips_given"]["strips_without_enough_shadows"]
    assert any("WARNING: strip 1 " in line and "too few shadows" in line for line in said)


@pytest.mark.parametrize("config, said", [
    ({"strip_balance": True, "true_ortho": False}, "strip_balance.*true_ortho"),
    ({"water_paint": True}, "water_paint.*lidar_water_min_m2"),
    ({"strip_balance": {"blend": 40}, "lidar_water_min_m2": 20}, "strip_balance.*blend"),
    ({"strip_balance": {"levels": [[1, 2, 3]]}, "lidar_water_min_m2": 20}, "strip_balance.*levels"),
    ({"strip_balance": 40}, "strip_balance.*true or an object"),
    ({"water_paint": {"colour": [1, 2, 3]}, "lidar_water_min_m2": 20}, "water_paint.*colour"),
    ({"dried_ponds": {"reach_m": 30}}, "dried_ponds.*near-infrared"),
    ({"dried_ponds": {"reach": 30}}, "dried_ponds.*reach"),
])
def test_a_setting_that_cannot_act_stops_the_build(photo_chain, monkeypatch, config, said):
    with pytest.raises(ValueError, match=said):
        _go(photo_chain, _all_on(**config))


def test_dried_ponds_keep_their_beds_and_ponds_with_water_do_not(photo_chain, monkeypatch, tmp_path):
    # E3: with "dried_ponds" a pond the wetland inventory draws is a dried pond when the confirmed water covers
    # under half its outline and its bed covers half of it or more (open ground with the bed's weak signal: no
    # water, nothing built); its bed goes into the lawn step's keep. A rule, not a list: of Media's five mapped
    # ponds one holds water beside its displaced outline, one left no trace in a wooded yard, two are built over
    # (water tanks, a plant), and one is the drained lake
    from pixelmedia import landcover, lawns

    grid = photo_chain.grid
    wet, bed_box, half = (495, 295, 565, 355), (150, 300, 230, 360), (500, 300, 610, 350)
    gone, tanks = (300, 380, 360, 430), (640, 60, 720, 120)
    cfg, _ = _everything(monkeypatch, photo_chain, dried_ponds={"reach_m": 30})
    # the bed and the tank yard read weak in the band (dead reeds; gravel and pavement)
    bands = stand.give_bands(monkeypatch, grid, dark=POND, weak=(bed_box, tanks))
    codes = np.full(stand.lattice(grid)[2], landcover.LOW_VEGETATION, np.uint8)
    codes[stand.cells(grid, *tanks)] = landcover.OTHER_IMPERVIOUS  # the tank yard is built over
    (tmp_path / "t_photo_chain_landcover.tif").write_bytes(b"present")
    monkeypatch.setattr(landcover, "class_grid_local", lambda cfg, res, bounds, **more: codes)

    def pond(box, kind="Freshwater Pond"):
        ring = _rect(grid, *box)
        lon, lat = grid.frame.to_wgs84([pt[0] for pt in ring + ring[:1]], [pt[1] for pt in ring + ring[:1]])
        return {"type": "Feature", "properties": {"WETLAND_TYPE": kind},
                "geometry": {"type": "Polygon", "coordinates": [[[float(a), float(b)] for a, b in zip(lon, lat)]]}}

    (tmp_path / "t_photo_chain_wetlands.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        pond(wet), pond(bed_box), pond(half, "Lake"), pond(gone), pond(tanks), pond((300, 20, 340, 50), "Riverine")]}))
    asked = []
    real_bed = lawns.pond_bed
    monkeypatch.setattr(lawns, "pond_bed", lambda shapes, *a, **k: asked.append((list(shapes), a, k)) or real_bed(shapes, *a, **k))
    _, qa, _ = _go(photo_chain, cfg)
    (shapes, (ndvi, origin, res), options), = asked
    # one dried pond: the bed. Not the pond that holds the water, not the lake that is half under water, not
    # the spot whose ground reads like the lawn around it (no bed), not the yard that is built over
    assert len(shapes) == 1 and shapes[0].symmetric_difference(Polygon(_rect(grid, *bed_box))).area < 0.01
    assert ndvi is bands.ndvi and tuple(origin) == bands.origin and res == bands.res and options == {"reach_m": 30}
    roofs, bed = photo_chain.seen["lawns"]["keep"]
    assert bed.dtype == bool and bed[stand.cells(grid, *bed_box)].mean() > 0.9 and not bed[stand.cells(grid, *wet)].any()
    assert not bed[stand.cells(grid, *gone)].any() and not bed[stand.cells(grid, *tanks)].any()
    record = qa["dried_ponds"]
    assert record["reach_m"] == 30 and record["bed_share"] == 0.5 and record["dry"] == 1
    assert [p["dry"] for p in record["ponds"]] == [False, True, False, False, False]
    shares = [(p["water_share"], p["bed_share"]) for p in record["ponds"]]
    assert shares[0][0] > 0.6 and shares[0][1] == 0.0  # water, and no weak ground beside it
    assert shares[1] == (0.0, pytest.approx(1.0, abs=0.08))  # the bed: no water, weak ground all over
    assert 0.5 <= shares[2][0] < 0.6
    assert shares[3] == (0.0, 0.0) and shares[4] == (0.0, 0.0)  # like the lawn around it; weak but built over
    assert all(len(p["lonlat"]) == 2 and p["m2"] > 0 for p in record["ponds"])
    # the two shares are the rule's own constants: half the outline each
    assert build_scene.DRIED_POND_WATER_SHARE == 0.5 == build_scene.DRIED_POND_BED_SHARE
    # a config may name the bed's share itself; at 0 the water alone decides (E3 as it was first written): the
    # spot without a bed and the built-over yard count as dried ponds too, the two with water still do not
    del photo_chain[:], asked[:]
    _, qa, _ = _go(photo_chain, {**cfg, "dried_ponds": {"reach_m": 30, "bed_share": 0}})
    (shapes, _, options), = asked
    assert len(shapes) == 3 and options == {"reach_m": 30}
    assert qa["dried_ponds"]["bed_share"] == 0.0 and qa["dried_ponds"]["dry"] == 3
    assert [p["dry"] for p in qa["dried_ponds"]["ponds"]] == [False, True, False, True, True]
    assert "lawns" in _names(photo_chain) and "shadows" not in _names(photo_chain)  # the lawn step's key alone
    # without the key no pond is asked about, and the keep is the roofs' alone
    del photo_chain[:], asked[:]
    _, qa, _ = _go(photo_chain, {k: v for k, v in cfg.items() if k != "dried_ponds"})
    assert asked == [] and "dried_ponds" not in qa and len(photo_chain.seen["lawns"]["keep"]) == 1


def test_the_suns_are_searched_as_the_shadow_module_searches_them(monkeypatch):
    # C8: the suns must be known before the shadow step is told what to leave, and the module finds them only
    # inside its own call. The build's search (strip_suns) is the module's own, prepared as shadows.correct
    # prepares it: the LiDAR surfaces with the plans' labels as the drawn roofs, the photo on the lattice, the
    # open ground the photo shows, the flight date. Its Sun records go to the module as they are
    from types import SimpleNamespace

    from pixelmedia import photogrid, shadows
    from test_scene import _grid

    grid = _grid(600, 400)
    stand.lidar_layers(monkeypatch, grid, {})
    origin, res, lattice = stand.lattice(grid)
    rgb = np.full((400, 600, 3), 90, np.uint8)
    roofs = np.zeros(lattice, np.int32)
    roofs[5:20, 5:30] = 1
    surf, asked = SimpleNamespace(ground=np.zeros(lattice, np.float32)), {}
    found = [shadows.Sun(191.777, 30.237, None, None), shadows.Sun(199.155, 28.82, None, None)]

    def surfaces(dsm, ground, low, cell, *, drawn):
        asked["surfaces"] = (dsm.shape, ground.shape, low.shape, cell, drawn)
        return surf

    def mosaic_to_lidar(photo, on, at, shape, *, method, res):
        asked["cells"] = (photo, on, tuple(at), tuple(shape), method, res)
        cells = np.full((*shape, 3), 90.0, np.float32)
        cells[0, 0] = np.nan  # off the photo
        return cells

    def photo_ok(cells, fill):
        asked["photo_ok"] = (bool(np.isnan(cells[0, 0]).all()), tuple(fill))
        return np.isfinite(cells[..., 0])

    def open_ground(surfaces_, extra):
        assert surfaces_ is surf
        return extra

    def find_suns(lum, valid, surfaces_, cell, *, day, lonlat, log):
        asked["find"] = (lum.shape, float(lum[1, 1]), float(lum[0, 0]), valid.copy(), surfaces_, cell, day, lonlat, callable(log))
        return found, ["the windows behind them"]

    monkeypatch.setattr(shadows, "surfaces", surfaces)
    monkeypatch.setattr(photogrid, "mosaic_to_lidar", mosaic_to_lidar)
    monkeypatch.setattr(shadows, "_photo_ok", photo_ok)
    monkeypatch.setattr(shadows, "open_ground", open_ground)
    monkeypatch.setattr(shadows, "find_suns", find_suns)
    monkeypatch.setattr(shadows, "flight_date", lambda cfg: "2021-01-24")
    said = []
    suns = build_scene.strip_suns({"name": "t"}, rgb, grid, {"log": said.append}, roofs)
    assert suns == found and [tuple(sun[:2]) for sun in suns] == stand.SUNS
    assert asked["surfaces"] == (lattice, lattice, lattice, res, roofs) and asked["surfaces"][4] is roofs
    photo, on, at, shape, method, cell = asked["cells"]
    assert photo is rgb and on is grid and (at, shape, method, cell) == (origin, lattice, "bilinear", res)
    assert asked["photo_ok"] == (True, tuple(grid.fill)), "the photo's own cells are judged before the gaps are zeroed"
    shape, lum, off, valid, surfaces_, cell, day, lonlat, logs = asked["find"]
    assert shape == lattice and lum == pytest.approx(90.0, abs=0.01) and off == 0.0 and surfaces_ is surf
    assert valid.dtype == bool and not valid[0, 0] and valid[1:, 1:].all() and cell == res and logs
    assert day == "2021-01-24" and lonlat == (grid.frame.lon0, grid.frame.lat0)
    assert any("finding the sun of 2021-01-24" in line for line in said)
    # a config that pins the suns is taken at its word: no LiDAR is read and nothing is searched
    asked.clear()
    pinned = build_scene.strip_suns({"name": "t", "shadows": {"sun": [[190, 30.5], [200.25, 29]]}}, rgb, grid,
                                    {"log": said.append}, roofs)
    assert pinned == [(190.0, 30.5), (200.25, 29.0)] and asked == {}


def test_the_builds_sun_search_finds_what_the_shadow_module_finds_by_itself(monkeypatch):
    # strip_suns repeats what shadows.correct does before its own search (the module has no call for the search
    # alone). On the shadow suite's own synthetic town, with the real module: the two find the same sun to the
    # digit, and the module handed the build's suns writes the photo it writes with its own. The search moved
    # in front of the water; nothing else changed
    from datetime import datetime, timezone

    import test_shadows as town
    from pixelmedia import landcover, lidar, shadows

    when = datetime(2021, 1, 24, 18, 25, tzinfo=timezone.utc)
    sun = shadows.sun_position(when, town.LON0, town.LAT0)
    boxes = [(e, n, e + 14, n + 12, 7.0 + (e + n) % 5) for e in range(-110, 100, 34) for n in range(-80, 70, 40)]
    scene = town.Scene((-120, -90, 120, 90), boxes, [sun], lawn_from_e=1e9, sub=2)
    layers = {"dsm": scene.dsm, "ground": scene.ground, "low": scene.dsm, "origin": scene.origin, "res": town.RES}
    monkeypatch.setattr(lidar, "load_layers", lambda cfg, members=None: {k: layers[k] for k in (*members, "origin", "res")})
    step = lambda res_m: int(round(res_m / town.RES))  # noqa: E731
    codes = np.full(scene.shape, landcover.ROADS, np.uint8)
    monkeypatch.setattr(landcover, "class_grid_local", lambda cfg, res_m, bounds, lc=None: codes[::step(res_m), ::step(res_m)])
    cfg = {"name": "t_shadows", "shadows": {"flight_date": "2021-01-24"}}
    quiet = {"log": lambda *_: None}
    roofs = shadows.plan_labels([Polygon([(a, b), (c, b), (c, d), (a, d)]) for a, b, c, d, _ in boxes], scene.origin,
                                scene.shape, town.RES)

    def found(suns):
        return [(round(float(s[0]), 3), round(float(s[1]), 3)) for s in suns]

    # after the true-ortho step: the plans' labels, the roofs relit
    mine = build_scene.strip_suns(cfg, scene.rgb, scene.grid, quiet, roofs)
    own = shadows.correct(scene.rgb, scene.grid, cfg, lean=0.0, roofs=roofs, relight_roofs=True, measure=False, log=None)
    assert found(mine) == [(s["azimuth"], s["elevation"]) for s in own.report["suns"]] and len(mine) == 1
    assert abs(mine[0][0] - sun[0]) < 1.0
    handed = shadows.correct(scene.rgb, scene.grid, cfg, lean=0.0, suns=mine, roofs=roofs, relight_roofs=True,
                             measure=False, log=None)
    assert np.array_equal(handed.rgb, own.rgb) and handed.report["suns"] == own.report["suns"]
    # on the photo as fetched, without plans
    mine = build_scene.strip_suns(cfg, scene.rgb, scene.grid, quiet, None)
    own = shadows.correct(scene.rgb, scene.grid, cfg, lean=0.45, measure=False, log=None)
    assert found(mine) == [(s["azimuth"], s["elevation"]) for s in own.report["suns"]]


def test_building_heights_are_the_eaves_and_the_tops_of_everything_over_a_plan():
    buildings = [
        {"eave_m": 6.0, "top_m": 9.0, "parts": [{"h": 6.0}, {"h": 9.0}]},
        # a steeple's prisms stand on their church: the top is the highest part, whatever "top_m" says
        {"eave_m": 11.0, "top_m": 14.0, "parts": [{"h": 11.0}, {"h": 14.0}, {"h": 31.2, "kind": "spire"}]},
        {"eave_m": None, "top_m": None, "parts": []},
        {"top_m": 7.5, "parts": [{"h": 3.0}]},  # a part cap brought the parts down below the measured top
    ]
    assert build_scene.building_heights(buildings) == {"eaves": [6.0, 11.0, None, None], "tops": [9.0, 31.2, None, 7.5]}


# ---------------------------------------------------------------- the whole build (fixture site)

SITE_POND = (200, 420, 280, 480)  # photo pixels of the site without a LiDAR return, off every plan


def _site_with_water(site, monkeypatch, dark=True):
    stand.lidar_layers(monkeypatch, site.grid, site.seen, SITE_POND)
    return stand.give_bands(monkeypatch, site.grid, dark=SITE_POND if dark else None)


def test_the_water_bodies_file_is_written_on_every_build_and_read_back_by_the_repaint(site, monkeypatch):
    from pixelmedia import waterpaint
    from pixelmedia.projection import area_setup

    _site_with_water(site, monkeypatch)
    cfg = {**CFG, "lidar_water_min_m2": 20, "water_paint": True}
    path = site.processed / "t_glue_water_bodies.geojson"
    assert path == waterpaint.water_bodies_path(cfg) and not path.exists()
    qa, scene = site.build(cfg)
    assert site.calls == ["roofs", "trees", "read", "true_ortho", "suns", "shadows", "tone", "lawns", "water_paint"]
    bodies = json.loads(path.read_text())
    assert bodies["type"] == "FeatureCollection" and len(bodies["features"]) == 1
    assert qa["water_bodies_file"] == {"name": "t_glue_water_bodies.geojson", "bodies": 1}
    assert bodies["features"][0]["properties"]["source"] == "lidar_void"
    assert bodies["features"][0]["properties"]["nir_median"] == 30.0
    # the repaint's reader puts the body where the pond is on the screen
    frame, cam, _ = area_setup(cfg)
    geometry = waterpaint.water_bodies_geometry(cfg, frame, cam, 0.0, 0.0)
    e, n = site.grid.px_to_local([240], [450])  # the middle of the pond, in the photo's pixels
    sx, sy = cam.world_to_screen(e, n, 0.0)
    from shapely.geometry import Point

    assert not geometry.is_empty and geometry.contains(Point(float(sx[0]), float(sy[0])))
    assert geometry.area == pytest.approx(bodies["features"][0]["properties"]["area_m2"] / cam.meters_per_pixel ** 2
                                          * np.sin(np.radians(45)), rel=0.05)
    # the texture is the painted photo, and the paint step's photo is the last one kept
    with np.load(site.processed / "t_glue_cache_photo_water_paint.npz", allow_pickle=False) as z:
        final = z["rgb"]
    assert (final[4:12, 4:12] == stand.PAINT_RGB).all()
    assert (site.processed / "t_glue_ground.jpg").read_bytes() == _texture_bytes(site.bs, final)
    # a second build computes nothing and writes the file again, with the same bytes; so does one after the file
    # was lost
    text, scene_bytes = path.read_bytes(), (site.processed / "t_glue_scene.json").read_bytes()
    del site.calls[:]
    again, _ = site.build(cfg)
    assert site.calls == [] and path.read_bytes() == text
    assert (site.processed / "t_glue_scene.json").read_bytes() == scene_bytes
    path.unlink()
    site.build(cfg)
    assert site.calls == [] and path.read_bytes() == text
    # nothing of the build's is left beside its outputs
    assert not [p.name for p in site.processed.iterdir() if p.name.startswith(".")]
    # a temporary of a build that died while it wrote the file is swept by the next build
    orphan = site.processed / ".t_glue_water_bodies.geojson.4198625.part"
    orphan.write_text("half a file")
    site.build(cfg)
    assert not orphan.exists()


def test_the_water_bodies_file_is_written_also_when_no_water_is_confirmed_and_only_with_water_paint(site, monkeypatch):
    _site_with_water(site, monkeypatch, dark=False)  # the band does not confirm the no-return patch
    cfg = {**CFG, "lidar_water_min_m2": 20, "water_paint": True}
    path = site.processed / "t_glue_water_bodies.geojson"
    qa, _ = site.build(cfg)
    assert json.loads(path.read_text()) == {"type": "FeatureCollection", "features": []}
    assert qa["water_bodies_file"]["bodies"] == 0 and qa["lidar_water"]["confirmed"] == 0
    # the patch that is no water is left to the shadow step (nothing to leave) and to the lawn step (no outline)
    assert not site.seen["shadows"]["leave"].any() and site.seen["lawns_water"] == []
    # without "water_paint" the build paints nothing and writes no such file (one that is there stays as it is)
    path.write_text("another build's")
    del site.calls[:]
    qa, _ = site.build({**CFG, "lidar_water_min_m2": 20})
    assert "water_paint" not in site.calls and "water_bodies_file" not in qa and path.read_text() == "another build's"
    path.unlink()
    site.build({**CFG, "lidar_water_min_m2": 20})
    assert not path.exists()


def test_render_tiles_write_the_water_bodies_file_beside_their_index(site, monkeypatch):
    # the layout with render tiles has one photo and so one water-bodies file, written with the index on every
    # build and only with "water_paint"
    _site_with_water(site, monkeypatch)
    cfg = {**CFG, "lidar_water_min_m2": 20, "water_paint": True, "render_tile_frames": 1}
    path = site.processed / "t_glue_water_bodies.geojson"
    qa, _ = site.build(cfg, tiled=True)
    assert len(json.loads(path.read_text())["features"]) == 1
    assert qa["water_bodies_file"] == {"name": "t_glue_water_bodies.geojson", "bodies": 1}
    text, index = path.read_bytes(), (site.processed / "t_glue_tiles.json").read_bytes()
    del site.calls[:]
    path.unlink()
    site.build(cfg, tiled=True)
    assert site.calls == [] and path.read_bytes() == text
    assert (site.processed / "t_glue_tiles.json").read_bytes() == index
    assert not [p.name for p in site.processed.iterdir() if p.name.startswith(".")]
    path.unlink()
    qa, _ = site.build({k: v for k, v in cfg.items() if k != "water_paint"}, tiled=True)
    assert not path.exists() and "water_bodies_file" not in qa


def test_a_reviewed_ground_fill_runs_through_the_whole_build(site, monkeypatch):
    # E14: the list is read with the config, by the real loader: the entry's place is judged on the area's map
    ring = _lonlat_ring(20, 40, 50, 60)
    entry = {"id": "gone shed", "area": "t_glue", "lonlat": ring[0], "buffer_m": 2.5, "polygon": ring,
             "reason": "the roof's picture lies on a lot the LiDAR shows empty", "source": "test", "reviewed": "2026-11-24"}
    plain, _ = site.build()
    del site.calls[:]
    site.fills.write_text(json.dumps({"about": "test", "entries": [entry]}))
    qa, _ = site.build()
    # the roofs, the trees and the true-ortho photo are served from the caches; the fill and what follows run
    assert site.calls == ["ground_fills", "shadows", "tone", "lawns"]
    assert qa["photo_steps"]["on"] == ["true_ortho", "ground_fills", "shadows", "tone", "lawns"]
    assert [e["id"] for e in qa["ground_fills"]["entries"]] == ["gone shed"] and qa["ground_fills"]["painted_px"] == 600
    final = site.final()
    assert (final[45, 30] != site.fetched()[45, 30]).any()
    # an entry whose place is not on the area's ground stops the build before anything is replaced
    before = (site.processed / "t_glue_scene.json").read_bytes()
    site.fills.write_text(json.dumps({"about": "test", "entries": [{**entry, "lonlat": [-75.0, 40.5]}]}))
    with pytest.raises(ValueError, match="gone shed.*not on the ground"):
        site.build()
    assert (site.processed / "t_glue_scene.json").read_bytes() == before
    # the list emptied again: the chain without the step, and the record of the first build
    site.fills.write_text(json.dumps({"about": "test", "entries": []}))
    back, _ = site.build()
    assert "ground_fills" not in back and back["photo_keys"] == plain["photo_keys"]


def test_the_roofs_are_shaped_again_when_the_bands_change(site, monkeypatch):
    from pixelmedia import ndvi

    stand.give_bands(monkeypatch, site.grid, key="bands-1")
    first, _ = site.build()
    del site.calls[:]
    site.build()
    assert site.calls == []
    monkeypatch.setattr(ndvi, "cache_key", lambda cfg: "bands-2")
    after, _ = site.build()
    assert site.calls[0] == "roofs" and after["roofs_key"] != first["roofs_key"]
    # with the band every step of the stand-in area that reads it is handed it: the shadow step its NDVI, the
    # lawn step the band, the LiDAR's cover, the made-up mask and the roof keep
    assert site.seen["shadows"]["ndvi"] is not None and site.seen["shadows"]["suns"] is None  # no water: no search
    assert set(site.seen["lawns_band"]) == {"ndvi", "open_ground", "canopy_h", "lattice_origin", "lattice_res",
                                            "filled", "keep"}
    assert site.seen["lawns_band"]["filled"].dtype == bool and site.seen["lawns_band"]["filled"].shape == (512, 512)


# ---------------------------------------------------------------- Media's own config and lists


def test_medias_config_sets_the_ground_keys_of_this_round():
    from pixelmedia import projection

    cfg = projection.load_config("media_borough")
    assert cfg["true_ortho_options"] == {"fit": {"own_margin": 1.1}, "texture": True, "unseen_roof": "flat"}
    assert cfg["strip_balance"] == {"blend_m": 40} and cfg["water_paint"] is True
    # The clearing's light gate is switched off (null: the one pair of the lawn settings for which None is a
    # value). Media's buildings and trees are drawn from the LiDAR of December 2024, so its ground follows that
    # LiDAR too: where the January 2021 photo shows a wood that has been felled since, the gate kept the wood's
    # dark picture on the ground (1,786 m2 at the map's west edge, the largest dark blob on the map), with no
    # tree drawn on it
    assert cfg["lawn_landcover"] == {"shade": 0.35, "texture": 2.5, "shade_range": [0.85, 1.2],
                                     "texture_range": [0.75, 1.45], "fill_texture": False,
                                     "crown_clearing_light": None}
    assert cfg["lawn_building_margin_m"] == 0.25 and cfg["dried_ponds"] == {"reach_m": 30}
    assert cfg["frame_check"] == {"fill": 0.004} and cfg["repaint_river"] is False and cfg["tree_tint"] == "position"
    # after the drawing: the water the model drew stays, and only a body the drawing lost is repainted where
    # the render shows its water ("lost", since round R2: a creek reach and two pools of the first styled
    # drawing); the day the bodies are repainted again the round tanks get no shore band and no ripples
    assert cfg["repaint_bodies"] == "lost" and cfg["repaint_round_plain"] is True
    # the suns are measured, not pinned; small roof pieces do not settle their own strip
    assert "sun" not in (cfg.get("shadows") or {}) and "own_min_piece_m2" not in cfg["true_ortho_options"]
    assert "dried_ponds" in projection.config_keys()
    # ... and since round R1 the tracks are painted in, after the chain of this round
    assert cfg["rail_paint"] is True and build_scene.photo_steps_on(cfg) == [*CHAIN, "rail_paint"]
    assert build_scene.step_options(cfg, "rail_paint", build_scene.RAIL_PAINT_OPTIONS) == {}
    # the options read as the steps read them
    assert build_scene.step_options(cfg, "strip_balance", build_scene.STRIP_BALANCE_OPTIONS) == {"blend_m": 40}
    assert build_scene.step_options(cfg, "water_paint", build_scene.WATER_PAINT_OPTIONS) == {}
    assert build_scene.step_options(cfg, "dried_ponds", ("reach_m",)) == {"reach_m": 30}


def test_medias_lawn_settings_load_with_the_clearings_light_gate_switched_off():
    # The lawn block checks its own keys: Media's loads, with the gate's pair said as None (a pair that is not
    # two rising numbers is refused, but for the one that None switches off). The module's default stays the
    # ramp that was fitted on Media's felled strip: only Media's config switches it off
    from pixelmedia import lawns, projection

    cfg = projection.load_config("media_borough")
    handed = lawns.landcover_lawn_config(cfg)
    assert handed == cfg["lawn_landcover"] and "crown_clearing_light" in handed and handed["crown_clearing_light"] is None
    assert lawns.PAIRS_OFF == ("crown_clearing_light",) and lawns.LANDCOVER["crown_clearing_light"] == (0.62, 0.72)
    # every other pair of Media's block is two rising numbers, and none of them may be None
    for key in ("shade_range", "texture_range"):
        assert handed[key][0] < handed[key][1]
        with pytest.raises(ValueError, match=key):
            lawns.landcover_lawn_config({**cfg, "lawn_landcover": {**cfg["lawn_landcover"], key: None}})


def test_a_lawn_gate_switched_off_reaches_the_lawn_step_as_none_and_moves_the_keys_from_the_lawns_on(photo_chain,
                                                                                                    monkeypatch):
    # Media's "crown_clearing_light": null must reach pixelmedia.lawns.lawn_photo as the setting None, not as a
    # config without the setting (the module's default ramp would then stay on, and the felled wood dark). And
    # the lawns' key tells the gate switched off from the gate left at its default: the lawn step and what
    # follows it compute again, no step before it
    from pixelmedia import projection

    media = projection.load_config("media_borough")["lawn_landcover"]
    assert "crown_clearing_light" in media and media["crown_clearing_light"] is None
    default = {k: v for k, v in media.items() if k != "crown_clearing_light"}
    assert default == {"shade": 0.35, "texture": 2.5, "shade_range": [0.85, 1.2], "texture_range": [0.75, 1.45],
                       "fill_texture": False}
    cfg, _ = _everything(monkeypatch, photo_chain)
    _, before, _ = _go(photo_chain, {**cfg, "lawn_landcover": default})
    handed = next(call for call in photo_chain if call[0] == "lawns")[3]
    assert handed == default
    del photo_chain[:]
    _, after, _ = _go(photo_chain, {**cfg, "lawn_landcover": media})
    handed = next(call for call in photo_chain if call[0] == "lawns")[3]
    assert handed == {**default, "crown_clearing_light": None} and handed["crown_clearing_light"] is None
    assert [s for s in CHAIN if after["photo_keys"][s] != before["photo_keys"][s]] == ["lawns", "water_paint"]
    assert after["photo_keys"]["photo"] == before["photo_keys"]["photo"]
    assert after["photo_keys"]["landcover_px"] == before["photo_keys"]["landcover_px"]
    # the chain starts again after the last photo that is kept before the lawns: the shadows'
    assert _names(photo_chain) == ["strip_balance", "tone", "lawns", "water_paint"]
    assert after["photo_steps"]["from_cache"] == ["true_ortho", "ground_fills", "shadows"]
    del photo_chain[:]
    _go(photo_chain, {**cfg, "lawn_landcover": media})  # the same again: nothing
    assert photo_chain == []
    # the gate left out, said as its default ramp, and switched off are three questions: three keys
    _, ramp, _ = _go(photo_chain, {**cfg, "lawn_landcover": {**default, "crown_clearing_light": [0.62, 0.72]}})
    assert len({q["photo_keys"]["lawns"] for q in (before, after, ramp)}) == 3


def test_medias_ground_fills_name_footprints_of_its_footprint_file():
    from pixelmedia import projection, reviewed

    cfg = projection.load_config("media_borough")
    entries = build_scene.ground_fill_entries(cfg)
    assert [e["id"] for e in entries] and all(e["area"] == "media_borough" for e in entries)
    assert 532495672 in [e.get("footprint") for e in entries]  # 600 North Olive Street
    path = REPO_ROOT / "data" / "processed" / "media_borough_buildings.geojson"
    if not path.exists():
        pytest.skip("Media's footprint file is not on disk")
    known = {f["properties"]["objectid"] for f in json.loads(path.read_text())["features"]}
    assert {e["footprint"] for e in entries if "footprint" in e} <= known
    assert all(e["source"] and e["reason"] for e in entries) and reviewed.GROUND_FILLS.name == "ground_fills.json"
