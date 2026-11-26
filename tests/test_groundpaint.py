"""Open water on the ground photo (pixelmedia.groundpaint): which of the
candidate patches (LiDAR no-return patches, the land cover's water) the
photo's near-infrared band confirms as water, how far each body reaches,
the file of water bodies for the repaint, and the paint itself. Synthetic
rasters and photos; the last test reads Media's real data and skips
without it."""

import json

import numpy as np
import pytest

from pixelmedia import groundpaint as gp
from pixelmedia import landcover as lc
from pixelmedia import waterpaint
from pixelmedia.photogrid import MosaicGrid, merc_px
from pixelmedia.projection import LocalFrame

RES = 0.5
FRAME = LocalFrame([-75.40, 39.91, -75.38, 39.93], origin=(-75.3889, 39.9208))
ORIGIN, SHAPE = (-100.0, 80.0), (320, 400)  # 200 x 160 m of 0.5 m cells around the frame's origin


def _cells():
    """(east, north) of every cell center of the test lattice."""
    e = ORIGIN[0] + (np.arange(SHAPE[1]) + 0.5) * RES
    n = ORIGIN[1] - (np.arange(SHAPE[0]) + 0.5) * RES
    return np.meshgrid(e, n)


def _disc(e, n, ce, cn, radius):
    return (e - ce) ** 2 + (n - cn) ** 2 < radius**2


def _box(e, n, e0, n0, e1, n1):
    return (e > e0) & (e < e1) & (n > n0) & (n < n1)


def _scene():
    """A winter photo's near-infrared band (lawn 130 in the sun), its land
    cover and the LiDAR's no-return patches, with eight places:

      pond      a dark pond (30) on the lawn, the void over all of it
      tank      a round clarifier (30), a bright bridge across it, the void over one side of the bridge only
      pool      a pool (33) with a bright deck; the land cover calls pool and deck pavement
      drive     fresh asphalt in the sun (95) that swallowed the pulse
      shade     a void on a street in a building's shadow: street and void are equally dark (31)
      woods     ground under bare trees (75)
      creek     a creek 4 m wide (32) without a void, in a strip of 8 m that the land cover maps as water; the
                rest of the strip is its bank (110)
      speck     four cells of the land cover's water
    """
    e, n = _cells()
    nir = np.full(SHAPE, 130.0)
    classes = np.full(SHAPE, lc.LOW_VEGETATION, np.uint8)
    void = np.zeros(SHAPE, bool)
    where = {}
    # the pond
    where["pond"] = _disc(e, n, -60, 45, 14)
    nir[where["pond"]] = 30
    void |= _disc(e, n, -60, 45, 13.5)
    # the clarifier: 23 m across, a bridge 1 m wide from rim to rim
    tank = _disc(e, n, 0, 45, 11.5)
    bridge = tank & (np.abs(e - 0) < 0.5)
    nir[tank] = 30
    nir[bridge] = 110
    where["tank"], where["bridge"] = tank & ~bridge, bridge
    void |= tank & (e > 1.0) & _disc(e, n, 0, 45, 11.0)
    # the pool and its deck
    deck = _box(e, n, 40, 30, 80, 60)
    pool = _box(e, n, 48, 36, 72, 54)
    classes[deck] = lc.OTHER_IMPERVIOUS
    nir[deck] = 170
    nir[pool] = 33
    where["pool"] = pool
    void |= _box(e, n, 49, 37, 71, 53)
    # fresh asphalt in the sun
    road = np.abs(n + 10) < 5
    classes[road] = lc.ROADS
    nir[road] = 118
    where["drive"] = _box(e, n, -70, -13, -62, -7)
    nir[where["drive"]] = 95
    void |= where["drive"]
    # a street in a building's shadow
    shadow = _box(e, n, -20, -15, 30, -5)
    nir[shadow] = 31
    where["shade"] = _box(e, n, 0, -13, 8, -7)
    void |= where["shade"]
    # ground under bare trees
    classes[n < -40] = lc.TREE_CANOPY
    nir[n < -40] = 100
    where["woods"] = _box(e, n, -80, -60, -72, -54)
    nir[where["woods"]] = 75
    void |= where["woods"]
    # a creek on the land cover, no void
    mapped = _box(e, n, 20, -70, 90, -62)
    classes[mapped] = lc.WATER
    nir[mapped] = 110
    where["creek"] = _box(e, n, 20, -68, 90, -64)
    nir[where["creek"]] = 32
    where["mapped"] = mapped
    speck = _box(e, n, -20, -71, -19, -70)
    classes[speck] = lc.WATER
    nir[speck] = 30
    where["speck"] = speck
    rng = np.random.default_rng(0)
    nir = np.clip(np.rint(nir + rng.normal(0, 1.5, SHAPE)), 0, 255).astype(np.uint8)
    return nir, classes, void, where


def _verdicts(patches, where):
    """{place: the patch that holds most of it}."""
    out = {}
    for name, mask in where.items():
        best = max(patches, key=lambda p: int(mask[p["rows"][0]:p["rows"][1], p["cols"][0]:p["cols"][1]].sum()), default=None)
        if best is not None and mask[best["rows"][0]:best["rows"][1], best["cols"][0]:best["cols"][1]].any():
            out[name] = best
    return out


# ------------------------------------------------------------ which patches are water


def test_dark_in_the_near_infrared_is_water_and_bright_is_not():
    nir, classes, void, where = _scene()
    mask, patches = gp.confirm_water(void, nir, classes=classes)
    assert mask.dtype == bool and mask.shape == SHAPE and len(patches) == 6
    got = _verdicts(patches, where)
    assert got["pond"]["water"] and got["tank"]["water"] and got["pool"]["water"]
    assert not got["drive"]["water"] and not got["woods"]["water"]
    assert 28 <= got["pond"]["nir_median"] <= 32 and 93 <= got["drive"]["nir_median"] <= 97
    assert "near-infrared" in got["drive"]["reason"] and got["pond"]["source"] == "lidar_void"
    # what is water is in the mask, what is not is not
    assert mask[where["pond"]].mean() > 0.9 and mask[where["pool"]].mean() > 0.8
    for name in ("drive", "woods", "shade"):
        assert not mask[where[name]].any(), name
    assert got["pond"]["area_m2"] == pytest.approx(np.pi * 13.5**2, rel=0.03)
    json.dumps(patches)  # the verdicts go into the scene's QA file


def test_the_water_level_lies_between_the_creek_and_the_machinery():
    """Media's brightest water in the frames is a stretch of Ridley Creek
    at 57 counts (frame_05_06 (945, 996)), its darkest no-return patch that
    is not water the sewage plant's machinery at 67 (frame_04_06 (1013,
    856)): 60 lies between, and the two stand-ins at 55 and 65 hold it
    there."""
    e, n = _cells()
    nir = np.full(SHAPE, 130, np.uint8)
    classes = np.full(SHAPE, lc.LOW_VEGETATION, np.uint8)
    creek, machinery = _box(e, n, -60, 20, -30, 28), _box(e, n, 20, 20, 50, 28)
    nir[creek], nir[machinery] = 55, 65
    assert gp.WATER_MAX_NIR == 60.0
    mask, patches = gp.confirm_water(creek | machinery, nir, classes=classes)
    got = _verdicts(patches, {"creek": creek, "machinery": machinery})
    assert got["creek"]["water"] and got["creek"]["nir_median"] == 55.0 and mask[creek].all()
    assert not got["machinery"]["water"] and got["machinery"]["nir_median"] == 65.0 and not mask[machinery].any()
    assert "not dark" in got["machinery"]["reason"] and "60" in got["machinery"]["reason"]
    # the level can be handed over, for another photo
    assert gp.confirm_water(creek | machinery, nir, max_nir=70.0)[0][machinery].all()
    assert not gp.confirm_water(creek | machinery, nir, max_nir=50.0)[0].any()


def test_a_patch_on_pavement_must_be_darker_than_the_ground_around_it():
    nir, classes, void, where = _scene()
    mask, patches = gp.confirm_water(void, nir, classes=classes)
    got = _verdicts(patches, where)
    # the street in a building's shadow is as dark as a pond, and so is the street around it: shade, not water
    shade, pool = got["shade"], got["pool"]
    assert shade["nir_median"] < 40 and not shade["water"] and "pavement" in shade["reason"]
    assert shade["paved_share"] > 0.9 and shade["ring_nir_median"] < 40
    # the pool lies on what the land cover calls pavement too, but its deck is bright
    assert pool["paved_share"] > 0.9 and pool["ring_nir_median"] > 150 and pool["water"]
    # without the land cover nothing says the street is a street: the darkness alone decides (today's best guess)
    _, blind = gp.confirm_water(void, nir)
    assert _verdicts(blind, where)["shade"]["water"]


def test_a_body_reaches_as_far_as_the_dark_water_does():
    nir, classes, void, where = _scene()
    mask, patches = gp.confirm_water(void, nir, classes=classes)
    tank = _verdicts(patches, where)["tank"]
    # the void covers the east half of the tank; the water west of the bridge belongs to it too, the bridge does not
    assert void[where["tank"]].mean() < 0.5
    assert mask[where["tank"]].mean() > 0.97 and mask[where["bridge"]].mean() < 0.05
    assert tank["area_m2"] < 220 and 380 < tank["water_m2"] < 420
    # nothing outside the tank: the lawn around it is bright
    e, n = _cells()
    assert not mask[_disc(e, n, 0, 45, 20) & ~_disc(e, n, 0, 45, 12)].any()
    # the pond's void misses its last half meter: the paint goes to the bank
    assert mask[where["pond"]].mean() > 0.97
    # no reach: the patches alone
    plain, _ = gp.confirm_water(void, nir, classes=classes, reach_m=0.0)
    assert plain[where["tank"]].mean() < 0.5 and np.array_equal(plain & void, plain)


def test_a_body_does_not_run_along_a_shadow():
    nir, classes, void, where = _scene()
    e, n = _cells()
    # a building's shadow 60 m long touches the pond: as dark as the water (31)
    shadow = _box(e, n, -46.5, 40, 20, 50)
    dark = nir.copy()
    dark[shadow & ~where["pond"] & ~where["tank"] & ~where["bridge"]] = 31
    mask, patches = gp.confirm_water(void, dark, classes=classes)
    pond = _verdicts(patches, where)["pond"]
    assert pond["water"] and pond["reach"].startswith("none") and pond["water_m2"] == pond["area_m2"]
    assert not mask[shadow & ~void].any() and mask[void & where["pond"]].all()
    # dark ground that does end, but is many times the patch, is not the patch's water either: a no-return patch
    # of 25 m2 in the corner of a shadow of 12 x 12 m
    small = np.zeros(SHAPE, bool)
    small[_box(e, n, -90, -35, -85, -30)] = True
    blob = nir.copy()
    blob[_box(e, n, -90, -35, -78, -23)] = 31
    mask, patches = gp.confirm_water(small, blob, classes=classes)
    assert patches[0]["water"] and "times the patch" in patches[0]["reach"] and np.array_equal(mask, small)
    # the same shadow kept off by the caller (a building's plan, say) changes nothing for the pond
    mask, _ = gp.confirm_water(void, dark, classes=classes, exclude=shadow & ~where["pond"])
    assert mask[where["pond"]].mean() > 0.97 and not mask[shadow & ~where["pond"]].any()


def test_the_land_covers_water_counts_where_the_band_confirms_it():
    nir, classes, void, where = _scene()
    water = classes == lc.WATER
    mask, patches = gp.confirm_water({"lidar_void": void, "landcover": water}, nir, classes=classes)
    got = _verdicts(patches, where)
    creek = got["creek"]
    assert creek["source"] == "landcover" and got["pond"]["source"] == "lidar_void"
    # of the mapped strip the dark cells are water: the creek, not its bank
    assert creek["water"] and mask[where["creek"]].mean() > 0.95 and not mask[where["mapped"] & ~where["creek"]].any()
    assert creek["area_m2"] == pytest.approx(70 * 4, rel=0.05) and 28 <= creek["nir_median"] <= 36
    # the land cover's word alone paints nothing: a mapped strip that is bright all over is no water
    bright = nir.copy()
    bright[where["creek"]] = 110
    mask, patches = gp.confirm_water({"lidar_void": void, "landcover": water}, bright, classes=classes)
    assert not mask[where["mapped"]].any() and "creek" not in _verdicts(patches, where)
    # four cells of mapped water are too small to be a body
    speck = got["speck"]
    assert not speck["water"] and speck["area_m2"] < gp.WATER_MIN_M2 and "m2" in speck["reason"]
    # without the band nothing confirms the mapped water, banks and all: it is no candidate then
    mask, patches = gp.confirm_water({"lidar_void": void, "landcover": water}, None)
    assert not mask[where["mapped"]].any() and np.array_equal(mask, void)
    assert {p["source"] for p in patches} == {"lidar_void"}
    # a no-return patch is judged whole and once: mapped water inside one that is not water does not count again
    e, n = _cells()
    puddle = _box(e, n, -69.5, -12.5, -65, -7.5)  # 22 m2 of the asphalt patch, dark and mapped as water
    wet = nir.copy()
    wet[puddle] = 30
    mask, patches = gp.confirm_water({"lidar_void": void, "landcover": water | puddle}, wet, classes=classes)
    drive = _verdicts(patches, where)["drive"]
    assert drive["source"] == "lidar_void" and not drive["water"] and not mask[where["drive"]].any()
    assert sum(p["source"] == "landcover" for p in patches) == 2  # the creek and the speck, as before


def test_without_the_band_every_patch_is_water_as_before():
    nir, classes, void, where = _scene()
    mask, patches = gp.confirm_water(void, None, classes=classes)
    assert np.array_equal(mask, void) and all(p["water"] and p["nir_median"] is None for p in patches)
    # ... and only the no-return patches, whatever else is handed over: the land cover's water, the LiDAR
    # surface's height, the cast shade (an area without a four-band photo gets the raster it had)
    everything = {"lidar_void": void, "landcover": classes == lc.WATER, "wetlands": np.ones(SHAPE, bool)}
    tall, dark = np.full(SHAPE, 30.0, np.float32), np.ones(SHAPE, bool)
    verdicts = [(p["source"], p["rows"], p["cols"], p["water"], p["reason"], p["water_m2"]) for p in patches]

    def same(listed):
        return [(p["source"], p["rows"], p["cols"], p["water"], p["reason"], p["water_m2"]) for p in listed] == verdicts

    again, listed = gp.confirm_water(everything, None, classes=classes, height=tall, shade=dark)
    assert np.array_equal(again, void) and same(listed)
    again, listed = gp.confirm_water({"landcover": classes == lc.WATER, "lidar_void": void}, None, classes=classes)
    assert np.array_equal(again, void) and same(listed), "whatever the order of the sources"
    nothing, listed = gp.confirm_water({"landcover": classes == lc.WATER}, None)
    assert not nothing.any() and nothing.shape == SHAPE and listed == []
    # ... and where the band has no data
    valid = np.ones(SHAPE, bool)
    valid[where["drive"]] = False
    mask, patches = gp.confirm_water(void, nir, valid=valid, classes=classes)
    drive = _verdicts(patches, where)["drive"]
    assert drive["water"] and drive["nir_median"] is None and mask[where["drive"]].all()
    # ... but a patch with data on most of its cells is judged by them: a third without data settles nothing
    e, n = _cells()
    valid = np.ones(SHAPE, bool)
    valid[where["drive"] & (e < -67.4)] = False
    assert 0.25 < 1.0 - valid[where["drive"]].mean() < 0.45
    mask, patches = gp.confirm_water(void, nir, valid=valid, classes=classes)
    drive = _verdicts(patches, where)["drive"]
    assert not drive["water"] and 93 <= drive["nir_median"] <= 97 and not mask[where["drive"]].any()
    with pytest.raises(ValueError):
        gp.confirm_water(void[:10], nir)


# ------------------------------------------------------------ the scanner's blind strip


def _woods():
    """(nir, classes, void, height, where): two woods and five no-return
    patches, every one of them dark in the near-infrared.

      strip    3.5 m wide and 14 m long along the north edge of a wood 27 m tall, in its shade: the ground the
               scanner could not see behind the trees
      pond     13.5 m across, with the same wood along its south bank
      pool     3.5 m wide and 8 m long on an open lawn
      narrows  a stretch of creek 4.5 m wide between the trees of a second wood, 25 m tall (branches hide the rest
               of the water), and 3 m downstream of it
      creek    the same creek 12 m wide

    height is the LiDAR surface above the ground: the woods' crowns, with one cell in ten a pulse that went
    through to the ground, and 0 on open ground and where nothing came back."""
    e, n = _cells()
    rng = np.random.default_rng(3)
    nir = np.full(SHAPE, 130.0)
    classes = np.full(SHAPE, lc.LOW_VEGETATION, np.uint8)
    height = np.zeros(SHAPE, np.float32)
    lace = rng.random(SHAPE) < 0.9
    north_wood, south_wood = _box(e, n, -95, 10, -30, 40), _box(e, n, 0, -60, 95, -10)
    for wood, tall in ((north_wood, 27.0), (south_wood, 25.0)):
        classes[wood] = lc.TREE_CANOPY
        nir[wood] = 100
        height[wood & lace] = tall
    nir[_box(e, n, -95, 40, -30, 52)] = 52  # the north wood's shade on the lawn
    where = {"strip": _box(e, n, -88, 40, -74, 43.5), "pond": _box(e, n, -50, 40, -36.5, 53.5),
             "pool": _box(e, n, 20, 50, 28, 53.5), "narrows": _box(e, n, 10, -37.5, 30, -33),
             "creek": _box(e, n, 33, -41, 60, -29)}
    void = np.zeros(SHAPE, bool)
    for name, level in (("strip", 38), ("pond", 30), ("pool", 33), ("narrows", 32), ("creek", 32)):
        void |= where[name]
        nir[where[name]] = level
    height[void] = 0.0
    nir = np.clip(np.rint(nir + rng.normal(0, 1.5, SHAPE)), 0, 255).astype(np.uint8)
    return nir, classes, void, height, where


def test_the_strip_the_scanner_could_not_see_behind_tall_trees_is_no_water():
    nir, classes, void, height, where = _woods()
    # by the band alone all five are water: the strip is as dark as a pond, because it lies in the wood's shade
    mask, patches = gp.confirm_water(void, nir, classes=classes)
    assert len(patches) == 5 and all(p["water"] for p in patches) and mask[where["strip"]].all()
    assert all(p["width_m"] is None and p["height_around_m"] is None for p in patches)
    # with the LiDAR surface's height the strip is known for what it is: 3.5 m wide where trees of 27 m hide 8 m
    mask, patches = gp.confirm_water(void, nir, classes=classes, height=height)
    got = _verdicts(patches, where)
    strip = got["strip"]
    assert not strip["water"] and "blind strip" in strip["reason"] and not mask[where["strip"]].any()
    assert strip["width_m"] == 3.5 and strip["height_around_m"] == pytest.approx(27.0, abs=0.5)
    assert strip["nir_median"] < 45, "it is dark all the same"
    # a pond beside the same wood is too wide to be hidden, and a pool in the open has nothing to hide it
    assert got["pond"]["water"] and got["pond"]["width_m"] == 13.5 and got["pond"]["height_around_m"] > 20
    assert got["pool"]["water"] and got["pool"]["width_m"] == 3.5 and got["pool"]["height_around_m"] == 0.0
    assert mask[where["pond"]].all() and mask[where["pool"]].all()
    json.dumps(patches)
    # the rule is the width against WATER_BLIND_RATIO times the height around: 8.1 m here
    assert gp.WATER_BLIND_RATIO == 0.3
    for wide, water in ((7.5, False), (9.0, True)):
        e, n = _cells()
        other = void & ~where["strip"] | _box(e, n, -88, 40, -74, 40 + wide)
        dark = nir.copy()
        dark[other & ~void] = 38
        tall = np.where(other, 0.0, height)
        _, again = gp.confirm_water(other, dark, classes=classes, height=tall)
        assert _verdicts(again, where)["strip"]["water"] is water, wide
    # a height raster of another shape is an error, and cells without a value count as open ground
    with pytest.raises(ValueError, match="height"):
        gp.confirm_water(void, nir, classes=classes, height=height[:, :-1])
    gaps = np.where(void, np.nan, height)
    assert [p["water"] for p in gp.confirm_water(void, nir, classes=classes, height=gaps)[1]] == [p["water"] for p in patches]


def test_a_narrow_stretch_of_a_creek_that_goes_on_is_water():
    nir, classes, void, height, where = _woods()
    mask, patches = gp.confirm_water(void, nir, classes=classes, height=height)
    got = _verdicts(patches, where)
    # 4.5 m of water between trees of 25 m is as narrow as a blind strip, but the creek goes on 3 m further
    narrows = got["narrows"]
    assert narrows["width_m"] == 4.5 and narrows["width_m"] < gp.WATER_BLIND_RATIO * narrows["height_around_m"]
    assert got["creek"]["water"] and narrows["water"] and "goes on" in narrows["reason"]
    assert mask[where["narrows"]].all() and mask[where["creek"]].all()
    # the same stretch with no other water within WATER_BLIND_NEAR_M is taken for a blind strip
    alone = void & ~where["creek"]
    mask, patches = gp.confirm_water(alone, nir, classes=classes, height=height)
    narrows = _verdicts(patches, where)["narrows"]
    assert not narrows["water"] and "blind strip" in narrows["reason"] and not mask[where["narrows"]].any()
    # ... and so it is when the water beside it is further off than that
    e, n = _cells()
    downstream = _box(e, n, 30 + gp.WATER_BLIND_NEAR_M + 2.0, -41, 75, -29)
    far = alone | downstream
    dark = nir.copy()
    dark[where["creek"]] = 100
    dark[downstream] = 32
    tall = np.where(far, 0.0, height)
    mask, patches = gp.confirm_water(far, dark, classes=classes, height=tall)
    assert mask[downstream].all() and not _verdicts(patches, where)["narrows"]["water"]
    # water the land cover maps beside it, dark in the band, speaks for it as well
    mapped = _box(e, n, 31, -40, 60, -30)
    mask, patches = gp.confirm_water({"lidar_void": alone, "landcover": mapped}, nir, classes=classes, height=height)
    narrows = _verdicts(patches, where)["narrows"]
    assert narrows["water"] and narrows["source"] == "lidar_void" and "goes on" in narrows["reason"]
    assert any(p["source"] == "landcover" and p["water"] for p in patches)
    # mapped water is not judged this way at all, however narrow between the trees: the map is its witness, not a
    # missing return
    stream = _box(e, n, 10, -52, 60, -49)
    wet = nir.copy()
    wet[stream] = 32
    mask, patches = gp.confirm_water({"lidar_void": np.zeros(SHAPE, bool), "landcover": stream}, wet, classes=classes,
                                     height=height)
    assert len(patches) == 1 and patches[0]["source"] == "landcover" and patches[0]["water"] and mask[stream].all()
    assert patches[0]["width_m"] is None and patches[0]["height_around_m"] is None
    # a chain holds through its links: two narrow stretches in a row, the second one beside the wide creek
    link = _box(e, n, 1, -37.5, 7, -33)
    chain = void | link
    dark = nir.copy()
    dark[link] = 32
    tall = np.where(chain, 0.0, height)
    mask, patches = gp.confirm_water(chain, dark, classes=classes, height=tall)
    assert len(patches) == 6 and mask[link].all() and mask[where["narrows"]].all()
    assert sum("goes on" in p["reason"] for p in patches) == 2


# ------------------------------------------------------------ pavement: the cast shadow decides


def _street():
    """(nir, classes, void, shade, where): pavement in January light with
    four no-return patches on it, all dark in the near-infrared.

      gable   25 m2 of a street inside a gable's shadow of 7 x 7 m: sunlit asphalt all round the shadow
      court   a pool of 10 x 6 m in the sun, on a court of dark rubber (the pool is at 0.45 of the court)
      deck    a pool of 10 x 6 m in the sun on a bright deck (at 0.2 of it)
      eaves   24 m2 of a car park, three fifths of it in a building's shadow

    shade is the cast shade: True in the gable's and the building's shadows."""
    e, n = _cells()
    nir = np.full(SHAPE, 130.0)
    classes = np.full(SHAPE, lc.LOW_VEGETATION, np.uint8)
    shade = np.zeros(SHAPE, bool)
    street = np.abs(n - 40) < 8
    classes[street] = lc.ROADS
    nir[street] = 120
    gable = _box(e, n, -63.5, 36.5, -56.5, 43.5)
    nir[gable] = 40
    shade |= gable
    where = {"gable": _box(e, n, -62.5, 37.5, -57.5, 42.5), "gable shadow": gable}
    for name, e0, level in (("court", -20, 73), ("deck", 30, 165)):
        paved = _box(e, n, e0, -20, e0 + 30, 10)
        classes[paved] = lc.OTHER_IMPERVIOUS
        nir[paved] = level
        where[name] = _box(e, n, e0 + 10, -8, e0 + 20, -2)
        nir[where[name]] = 33
    park = _box(e, n, -90, -60, -40, -30)
    classes[park] = lc.OTHER_IMPERVIOUS
    nir[park] = 115
    shadow = _box(e, n, -90, -60, -66.4, -30)  # the building stands west of the car park
    nir[shadow] = 38
    shade |= shadow
    where["eaves"] = _box(e, n, -70, -48, -64, -44)
    nir[where["eaves"]] = 38
    void = np.zeros(SHAPE, bool)
    for name in ("gable", "court", "deck", "eaves"):
        void |= where[name]
    rng = np.random.default_rng(5)
    nir = np.clip(np.rint(nir + rng.normal(0, 1.5, SHAPE)), 0, 255).astype(np.uint8)
    return nir, classes, void, shade, where


def test_a_small_shadow_on_sunlit_pavement_is_no_pool():
    nir, classes, void, shade, where = _street()
    # without a raster of cast shade the ring decides, and strictly: a shadow no bigger than its patch has sunlit
    # asphalt all round it (0.33 of it here), as a pool has its deck
    mask, patches = gp.confirm_water(void, nir, classes=classes)
    got = _verdicts(patches, where)
    gable = got["gable"]
    assert gable["paved_share"] == 1.0 and 0.30 < gable["nir_median"] / gable["ring_nir_median"] < 0.37
    assert not gable["water"] and "pavement" in gable["reason"] and not mask[where["gable shadow"]].any()
    assert got["deck"]["water"] and got["deck"]["nir_median"] / got["deck"]["ring_nir_median"] < 0.25
    assert gp.WATER_PAVED_CONTRAST == 0.3
    # the price of the strict ring: a pool on a dark court is refused too
    assert not got["court"]["water"] and not got["eaves"]["water"]
    assert all(p["shade_share"] is None for p in patches)


def test_on_pavement_the_cast_shadow_decides_when_it_is_known():
    nir, classes, void, shade, where = _street()
    mask, patches = gp.confirm_water(void, nir, classes=classes, shade=shade)
    got = _verdicts(patches, where)
    # the patch in the gable's shadow is shade, whatever lies around it
    gable = got["gable"]
    assert not gable["water"] and gable["shade_share"] == 1.0 and "cast shade" in gable["reason"]
    assert not mask[where["gable shadow"]].any()
    # a dark patch on pavement in the sun is water: the pool on the dark court too, which the ring refuses
    for name in ("court", "deck"):
        assert got[name]["water"] and got[name]["shade_share"] == 0.0 and mask[where[name]].all(), name
    # more than half of the patch in shade: shade (WATER_PAVED_SHADE)
    assert gp.WATER_PAVED_SHADE == 0.5
    eaves = got["eaves"]
    assert eaves["shade_share"] == pytest.approx(0.6, abs=0.02) and not eaves["water"]
    e, n = _cells()
    less = shade & ~(where["eaves"] & (e > -67.6))  # the shadow's edge 1.2 m further west: two fifths in shade
    mask, patches = gp.confirm_water(void, nir, classes=classes, shade=less)
    eaves = _verdicts(patches, where)["eaves"]
    assert eaves["shade_share"] == pytest.approx(0.4, abs=0.02) and eaves["water"]
    json.dumps(patches)
    # off the pavement the shadow decides nothing: a pond in a wood's shade is water as before
    nir, classes, void, where = _scene()
    dark = np.ones(SHAPE, bool)
    mask, patches = gp.confirm_water(void, nir, classes=classes, shade=dark)
    got = _verdicts(patches, where)
    assert got["pond"]["water"] and got["pond"]["shade_share"] == 1.0 and got["tank"]["water"]
    assert not got["shade"]["water"] and "cast shade" in got["shade"]["reason"]
    # only a boolean raster on the lattice is cast shade (a depth in meters or a share is not)
    for wrong in (dark[:, :-1], dark.astype(np.float32), dark.astype(np.uint8)):
        with pytest.raises(ValueError, match="shade"):
            gp.confirm_water(void, nir, classes=classes, shade=wrong)


def test_cast_shade_is_the_ground_under_the_shadow_of_the_lidar_surface():
    e, n = _cells()
    ground = np.full(SHAPE, 50.0, np.float32)
    height = np.zeros(SHAPE, np.float32)
    block = _box(e, n, -10, -10, 10, 0)  # 20 m wide, 10 m tall
    height[block] = 10.0
    # the sun in the south, 30 degrees up: the shadow lies north of the block, 17.3 m long; the ground more than
    # WATER_SHADE_DEPTH_M (1 m) under the shadow's surface reaches 15.6 m
    shade = gp.cast_shade(height, ground, [(180.0, 30.0)])
    assert shade.dtype == bool and shade.shape == SHAPE and gp.WATER_SHADE_DEPTH_M == 1.0
    north = (np.abs(e) < 8) & (n > 0)
    assert shade[north & (n < 14.5)].all() and not shade[north & (n > 16.5)].any()
    assert not shade[n < -11].any() and not shade[np.abs(e) > 12].any()
    assert shade[block].all(), "the ground under the block itself"
    reach = float(n[shade & north].max())
    assert reach == pytest.approx((10.0 - 1.0) / np.tan(np.radians(30.0)), abs=0.75)
    # a shallower limit reaches further, a lower sun too
    assert gp.cast_shade(height, ground, [(180.0, 30.0)], min_depth_m=0.2)[north & (n < 16.5)].all()
    assert gp.cast_shade(height, ground, [(180.0, 20.0)])[north & (n < 23.0)].all()
    # the terrain counts: on ground that rises 4 m to the north the shadow is shorter
    slope = (50.0 + np.clip(n, 0, 20) * 0.2).astype(np.float32)
    assert not gp.cast_shade(height, slope, [(180.0, 30.0)])[north & (n > 12.5)].any()
    # two suns (two flight strips): what lies in the shade of both, so their order does not matter
    west, east = gp.cast_shade(height, ground, [(210.0, 30.0)]), gp.cast_shade(height, ground, [(150.0, 30.0)])
    both = gp.cast_shade(height, ground, [(210.0, 30.0), (150.0, 30.0)])
    assert np.array_equal(both, west & east)
    assert np.array_equal(both, gp.cast_shade(height, ground, [(150.0, 30.0), (210.0, 30.0)]))
    assert 0 < both.sum() < min(west.sum(), east.sum())
    # the suns as the shadow step has them: its own records, or the dicts of its report
    from pixelmedia import shadows

    record = shadows.Sun(180.0, 30.0, None, None)
    assert np.array_equal(gp.cast_shade(height, ground, [record]), shade)
    assert np.array_equal(gp.cast_shade(height, ground, [{"azimuth": 180.0, "elevation": 30.0, "time_utc": None}]), shade)
    # cells without a return (NaN) stand as high as the ground
    holes = height.copy()
    holes[~block] = np.nan
    assert np.array_equal(gp.cast_shade(holes, ground, [(180.0, 30.0)]), shade)
    with pytest.raises(ValueError):
        gp.cast_shade(height, ground[:-1], [(180.0, 30.0)])
    with pytest.raises(ValueError):
        gp.cast_shade(height, ground, [])


# ------------------------------------------------------------ the file of water bodies


def test_water_bodies_are_polygons_in_longitude_and_latitude():
    nir, classes, void, where = _scene()
    sources = {"lidar_void": void, "landcover": where["creek"]}
    mask, patches = gp.confirm_water(sources, nir, classes=classes)
    doc = gp.water_bodies(mask, ORIGIN, FRAME, nir=nir, candidates=sources)
    assert doc["type"] == "FeatureCollection" and len(doc["features"]) == 4
    json.dumps(doc)
    by_area = sorted(doc["features"], key=lambda f: -f["properties"]["area_m2"])
    pond = by_area[0]
    assert pond["geometry"]["type"] == "Polygon" and pond["properties"]["source"] == "lidar_void"
    assert pond["properties"]["area_m2"] == pytest.approx(np.pi * 14**2, rel=0.03)
    assert 28 <= pond["properties"]["nir_median"] <= 32
    lon, lat = np.array(pond["geometry"]["coordinates"][0]).T
    e, n = FRAME.to_local(lon, lat)
    assert abs(np.mean(e) + 60) < 1.0 and abs(np.mean(n) - 45) < 1.0 and np.ptp(e) == pytest.approx(28, abs=1.5)
    assert {f["properties"]["source"] for f in doc["features"]} == {"lidar_void", "landcover"}
    # the tank's two halves are one body with the bridge as a gap, or two polygons: either way all of its water
    tank = [f for f in doc["features"] if 350 < f["properties"]["area_m2"] < 430]
    assert len(tank) == 1 and tank[0]["geometry"]["type"] in ("Polygon", "MultiPolygon")
    assert gp.water_bodies(np.zeros(SHAPE, bool), ORIGIN, FRAME)["features"] == []
    # the same water as shapely polygons in local meters (what the lawn step is handed)
    polys = gp.water_polygons(mask, ORIGIN)
    assert len(polys) == 5 and sum(p.area for p in polys) == pytest.approx(mask.sum() * RES * RES)
    biggest = max(polys, key=lambda p: p.area)
    assert abs(biggest.centroid.x + 60) < 0.5 and abs(biggest.centroid.y - 45) < 0.5 and biggest.is_valid
    assert gp.water_polygons(np.zeros(SHAPE, bool), ORIGIN) == []


def _local(geometry):
    """A feature's GeoJSON geometry as a shapely one in local meters."""
    import shapely
    from shapely.geometry import shape

    return shapely.transform(shape(geometry), lambda c: np.column_stack(FRAME.to_local(c[:, 0], c[:, 1])))


def _cells_outline(mask):
    """The union of a raster's True cells as a shapely geometry in local meters."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    rows, cols = np.nonzero(mask)
    return unary_union([box(ORIGIN[0] + c * RES, ORIGIN[1] - (r + 1) * RES, ORIGIN[0] + (c + 1) * RES, ORIGIN[1] - r * RES)
                        for r, c in zip(rows, cols)])


def test_every_water_body_written_is_a_valid_polygon():
    from shapely.geometry import shape

    # water cells that touch at a corner only: traced as one ring, the outline would cross itself there
    water = np.zeros(SHAPE, bool)
    water[100:110, 100:110] = True
    water[110:120, 110:120] = True
    water[130:140, 100:110] = True
    water[133:136, 103:106] = False  # an island
    water[140, 110] = True  # a single cell at the corner of the pond with the island
    doc = gp.water_bodies(water, ORIGIN, FRAME)
    assert len(doc["features"]) == 2
    for feature in doc["features"]:
        geometry = shape(feature["geometry"])
        assert geometry.is_valid and not geometry.is_empty, feature["geometry"]["type"]
        assert feature["geometry"]["type"] in ("Polygon", "MultiPolygon")
    corner = max(doc["features"], key=lambda f: f["properties"]["area_m2"] == 50.0)
    assert corner["properties"]["area_m2"] == 50.0 and corner["geometry"]["type"] == "MultiPolygon"
    assert len(corner["geometry"]["coordinates"]) == 2, "two squares that meet in a point"
    # nothing is lost or gained by it: the polygons are the cells, the island a hole
    assert sum(_local(f["geometry"]).area for f in doc["features"]) == pytest.approx(water.sum() * RES * RES, rel=2e-3)
    island = [f for f in doc["features"] if f is not corner][0]
    holes = [len(polygon) - 1 for polygon in island["geometry"]["coordinates"]]
    assert island["geometry"]["type"] == "MultiPolygon" and sorted(holes) == [0, 1]
    # ... and so are the bodies of a whole scene, reach and all
    nir, classes, void, where = _scene()
    sources = {"lidar_void": void, "landcover": classes == lc.WATER}
    mask, _ = gp.confirm_water(sources, nir, classes=classes)
    doc = gp.water_bodies(mask, ORIGIN, FRAME, nir=nir, candidates=sources)
    assert len(doc["features"]) >= 4 and all(shape(f["geometry"]).is_valid for f in doc["features"])


def test_the_bodies_file_puts_the_water_on_its_cells():
    """Where the file's polygons lie, in local meters through the frame the
    readers use: on the outline of the water's cells to a few centimeters
    (the file's seven decimals of a degree), far inside a quarter of a
    cell. A cell's shift (0.5 m) or the datum's (0.40 m east, 1.02 m south)
    would show."""
    nir, classes, void, where = _scene()
    sources = {"lidar_void": void, "landcover": where["creek"]}
    mask, _ = gp.confirm_water(sources, nir, classes=classes)
    doc = gp.water_bodies(mask, ORIGIN, FRAME, nir=nir, candidates=sources)
    cells = _cells_outline(mask)
    from shapely.ops import unary_union

    written = unary_union([_local(f["geometry"]) for f in doc["features"]])
    assert written.symmetric_difference(cells).area < 0.002 * cells.area
    assert written.boundary.hausdorff_distance(cells.boundary) < RES / 4
    assert written.boundary.hausdorff_distance(cells.boundary) < 0.03, "the rounding of the coordinates, no more"
    # every feature by itself as well: its own cells, with a corner of the lattice at every vertex
    for feature in doc["features"]:
        g = _local(feature["geometry"])
        assert g.area == pytest.approx(feature["properties"]["area_m2"], rel=2e-3)
        for polygon in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            x, y = np.asarray(polygon.exterior.coords).T
            col, row = (x - ORIGIN[0]) / RES, (ORIGIN[1] - y) / RES
            assert np.abs(col - np.rint(col)).max() < 0.05 and np.abs(row - np.rint(row)).max() < 0.05
    # the pond's place, as the lattice has it
    pond = max(doc["features"], key=lambda f: f["properties"]["area_m2"])
    g = _local(pond["geometry"])
    rows, cols = np.nonzero(mask & where["pond"])
    west, east = ORIGIN[0] + cols.min() * RES, ORIGIN[0] + (cols.max() + 1) * RES
    south, north = ORIGIN[1] - (rows.max() + 1) * RES, ORIGIN[1] - rows.min() * RES
    assert np.allclose(g.bounds, (west, south, east, north), atol=0.03)


# ------------------------------------------------------------ the paint


def _photo(mask):
    """(rgb, grid): a 137 x 115 m photo around the frame's origin: lawn
    (118, 128, 96), and dark water (28, 31, 34) where `mask` (on the test
    lattice) says, with a lighter patch of algae in the pond."""
    cx, cy = merc_px(-75.3889, 39.9208, 19)
    grid = MosaicGrid(19, int(cx) - 300, int(cy) - 250, 600, 500, FRAME)
    e, n = grid.centers_local()
    col = np.clip(((e - ORIGIN[0]) / RES).astype(int), 0, SHAPE[1] - 1)
    row = np.clip(((ORIGIN[1] - n) / RES).astype(int), 0, SHAPE[0] - 1)
    wet = mask[row, col]
    rng = np.random.default_rng(1)
    rgb = np.array([118.0, 128.0, 96.0]) + rng.normal(0, 4.0, (500, 600, 1))
    rgb = np.where(wet[..., None], np.array([28.0, 31.0, 34.0]) + rng.normal(0, 1.0, (500, 600, 1)), rgb)
    algae = wet & _disc(e, n, -60, 45, 3)
    rgb[algae] = (60.0, 90.0, 50.0)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), grid, wet, algae, (e, n)


def _water():
    e, n = _cells()
    return _disc(e, n, -60, 45, 14) | (_disc(e, n, 0, 45, 11.5) & (np.abs(e) >= 0.5))


def test_water_takes_the_repaints_colour_and_nothing_else_changes():
    mask = _water()
    rgb, grid, wet, algae, (e, n) = _photo(mask)
    out, report = gp.paint_water(rgb, grid, mask, ORIGIN)
    assert out is not rgb and out.dtype == np.uint8 and out.shape == rgb.shape
    assert np.array_equal(out[~wet], rgb[~wet]), "not one pixel outside the water"
    base = np.array(waterpaint.WATER_STYLE["base"], float)
    deep = _disc(e, n, -60, 45, 10) & ~_disc(e, n, -60, 45, 5)  # well inside the pond, off the algae
    assert np.abs(np.median(out[deep], axis=0) - base).max() <= 2.0
    assert report["color"] == list(waterpaint.WATER_STYLE["base"]) and report["pixels"] == int((out != rgb).any(axis=2).sum())
    assert 0.9 * wet.sum() < report["pixels"] <= wet.sum()
    json.dumps(report)
    # another colour, and in place
    work = rgb.copy()
    same, _ = gp.paint_water(work, grid, mask, ORIGIN, color=(40, 90, 160), in_place=True)
    assert same is work and np.abs(np.median(work[deep], axis=0) - (40, 90, 160)).max() <= 2.0
    # nothing to paint: the photo itself comes back
    same, report = gp.paint_water(rgb, grid, np.zeros(SHAPE, bool), ORIGIN)
    assert same is rgb and report["pixels"] == 0


def test_the_edge_is_soft_and_inside_the_water():
    mask = _water()
    rgb, grid, wet, algae, (e, n) = _photo(mask)
    out, _ = gp.paint_water(rgb, grid, mask, ORIGIN, texture=0.0)
    base = np.array(waterpaint.WATER_STYLE["base"], float)
    radius = np.hypot(e + 60, n - 45)

    def taken(painted):  # how much of the paint a pixel took, by its blue (34 in the water, 96 on the lawn, 140 in the paint)
        return (painted[..., 2].astype(float) - rgb[..., 2]) / (base[2] - rgb[..., 2])

    share = taken(out)

    def ring(r0, r1):
        return float(np.median(share[(radius >= r0) & (radius < r1) & ~algae]))

    assert ring(0.0, 11.5) > 0.97 and ring(14.2, 16.0) == 0.0
    steps = [ring(r, r + 0.5) for r in (13.5, 13.0, 12.5, 12.0)]
    assert steps[0] < 0.35 and steps == sorted(steps) and steps[-1] > 0.9, steps
    # a harder edge on request
    hard, _ = gp.paint_water(rgb, grid, mask, ORIGIN, texture=0.0, edge_m=0.5)
    share = taken(hard)
    assert ring(13.0, 13.5) > 0.9


def test_narrow_water_takes_the_full_colour_at_its_centre_line():
    """A stream 1 to 3 m wide is water like a pond: the paint reaches the
    full colour along its centre line and fades toward its banks. (With an
    edge of 1 m on each side whatever the width, a stream of 1.5 m took no
    paint at all and one of 2 m three fifths: Media's stream in the drained
    lake bed stayed a dark grey line.)"""
    e, n = _cells()
    base = np.array(waterpaint.WATER_STYLE["base"], float)
    centre_share = {}
    for width in (1.0, 1.5, 2.0, 3.0, 6.0):
        mask = _box(e, n, -20.0, -30, -20.0 + width, 30)  # banks on cell edges: 2, 3, 4, 6 and 12 cells wide
        assert mask.any(axis=0).sum() == round(width / RES)
        rgb, grid, wet, _, (pe, pn) = _photo(mask)
        out, report = gp.paint_water(rgb, grid, mask, ORIGIN, texture=0.0)
        took = (out[..., 2].astype(float) - rgb[..., 2]) / (base[2] - rgb[..., 2])
        along = wet & (np.abs(pn) < 20)
        centre = along & (np.abs(pe - (-20.0 + width / 2)) < 0.13)
        assert centre.sum() > 100
        centre_share[width] = float(np.median(took[centre]))
        assert centre_share[width] > 0.95, (width, centre_share)
        assert np.abs(np.median(out[centre], axis=0) - base).max() <= 3.0, width
        # softer at the banks (from 2 m up the paint is under half there), and nothing outside the water
        banks = along & (np.abs(pe - (-20.0 + width / 2)) > width / 2 - 0.2)
        assert float(np.median(took[banks])) < (0.9 if width < 2.0 else 0.5), width
        assert np.array_equal(out[~wet], rgb[~wet]) and report["pixels"] > 0.8 * wet.sum()
    # wide water is painted as before: full from 1 m inside its outline, a soft edge of 1 m
    mask = _box(e, n, -30, -20, -10, 20)
    rgb, grid, wet, _, (pe, pn) = _photo(mask)
    out, _ = gp.paint_water(rgb, grid, mask, ORIGIN, texture=0.0)
    took = (out[..., 2].astype(float) - rgb[..., 2]) / (base[2] - rgb[..., 2])
    inside = np.minimum(np.minimum(pe + 30, -10 - pe), np.minimum(pn + 20, 20 - pn))  # meters from the outline
    assert took[wet & (inside > 1.3)].min() > 0.97
    rim = [float(np.median(took[wet & (inside > lo) & (inside <= lo + 0.25)])) for lo in (0.0, 0.25, 0.5, 0.75)]
    assert rim[0] < 0.35 and rim == sorted(rim) and 0.6 < rim[-1] < 1.0, rim
    # a neck of 1.5 m between two ponds is water too
    ponds = _disc(e, n, -60, 0, 8) | _disc(e, n, -30, 0, 8) | _box(e, n, -55, -0.75, -35, 0.75)
    rgb, grid, wet, _, (pe, pn) = _photo(ponds)
    out, _ = gp.paint_water(rgb, grid, ponds, ORIGIN, texture=0.0)
    took = (out[..., 2].astype(float) - rgb[..., 2]) / (base[2] - rgb[..., 2])
    neck = wet & (np.abs(pe + 45) < 3) & (np.abs(pn) < 0.13)
    assert neck.sum() > 20 and float(np.median(took[neck])) > 0.95


def test_a_little_of_the_photos_own_variation_stays():
    mask = _water()
    rgb, grid, wet, algae, (e, n) = _photo(mask)
    flat, _ = gp.paint_water(rgb, grid, mask, ORIGIN, texture=0.0)
    out, report = gp.paint_water(rgb, grid, mask, ORIGIN)
    assert report["texture"] == gp.WATER_TEXTURE
    core = _disc(e, n, -60, 45, 2)
    around = _disc(e, n, -60, 45, 11) & ~_disc(e, n, -60, 45, 8)
    lum = lambda a, m: float(np.median(a[m].astype(float) @ np.array([0.299, 0.587, 0.114])))  # noqa: E731
    # the algae is three times as bright as the water in the photo; in the paint it is a little lighter, no more
    assert lum(flat, core) == pytest.approx(lum(flat, around), abs=1.0)
    lift = lum(out, core) / lum(out, around)
    assert 1.05 < lift <= 1.0 + gp.WATER_TEXTURE + 0.02
    # and it is the water's colour all the same: bluer than green, never the algae's green
    assert (out[core][:, 2] > out[core][:, 1]).all() and (out[core][:, 1] > out[core][:, 0]).all()
    assert np.abs(out[around].astype(float).std(axis=0)).max() < 6.0


def test_a_window_or_other_blocks_give_the_whole_photos_values():
    mask = _water()
    rgb, grid, wet, algae, _ = _photo(mask)
    whole, _ = gp.paint_water(rgb, grid, mask, ORIGIN)
    small, _ = gp.paint_water(rgb, grid, mask, ORIGIN, block_px=128)
    assert np.array_equal(small, whole)
    # in place too: every block reads the photo as it was, not what its neighbour has painted
    work = rgb.copy()
    same, _ = gp.paint_water(work, grid, mask, ORIGIN, block_px=128, in_place=True)
    assert same is work and np.array_equal(work, whole)
    # pixels without a picture keep their grey and are not read
    valid = np.ones(grid.shape, bool)
    valid[:, :150] = False
    grey = rgb.copy()
    grey[:, :150] = 128
    out, _ = gp.paint_water(grey, grid, mask, ORIGIN, valid=valid)
    assert (out[:, :150] == 128).all() and np.array_equal(out[:, 200:], whole[:, 200:])
    with pytest.raises(ValueError):
        gp.paint_water(rgb[:10], grid, mask, ORIGIN)


# ------------------------------------------------------------ Media's real data


def test_media_pond_and_pool_are_water_and_the_car_park_is_not():
    """Three of Media's LiDAR no-return patches, cut from the real grids:
    Glen Providence Park's pond, the swim club's pool, and a patch on a car
    park (frame_05_05 (649, 798)) that is not water."""
    from pixelmedia import lidar, ndvi
    from pixelmedia.projection import load_config

    cfg = load_config("media_borough")
    if not lidar.grid_cache_path(cfg).exists():
        pytest.skip("Media's LiDAR grid is not on disk")
    bands = ndvi.load_cached(cfg)
    if bands is None:
        pytest.skip("Media's bands are not cached (ndvi.for_area builds them)")
    dsm = lidar.load_layers(cfg, ("dsm",))["dsm"]
    frame = LocalFrame(cfg["bbox_wgs84"], cfg.get("projection_origin"))
    places = {"pond": (-75.398823, 39.919946, True), "pool": (-75.395514, 39.923504, True),
              "car park": (-75.394735, 39.915416, False)}
    for name, (lon, lat, water) in places.items():
        e, n = frame.to_local(lon, lat)
        r, c = int((bands.origin[1] - n) / bands.res), int((e - bands.origin[0]) / bands.res)
        sl = (slice(r - 120, r + 120), slice(c - 120, c + 120))
        void = np.isnan(dsm[sl])
        void[:, :] &= gp._box_count(void, 1) >= 5  # single cells without a return are not patches
        mask, patches = gp.confirm_water(void, bands.nir[sl], valid=bands.valid[sl], min_m2=15.0)
        here = [p for p in patches if p["rows"][0] <= 120 < p["rows"][1] and p["cols"][0] <= 120 < p["cols"][1]]
        assert here, name
        biggest = max(here, key=lambda p: p["area_m2"])
        assert biggest["water"] is water, (name, biggest)
        assert bool(mask[120, 120]) is water, name


MEDIA_SUNS = ((191.8, 30.2), (199.2, 28.8))  # azimuth and elevation of the sun in Media's two flight strips


@pytest.fixture(scope="module")
def media():
    """(cfg, bands, LiDAR layers) of Media, read once for the tests that
    judge its real patches and let go after them; skips without the data."""
    from pixelmedia import lidar, ndvi
    from pixelmedia.projection import load_config

    cfg = load_config("media_borough")
    if not lidar.grid_cache_path(cfg).exists():
        pytest.skip("Media's LiDAR grid is not on disk")
    bands = ndvi.load_cached(cfg)
    if bands is None:
        pytest.skip("Media's bands are not cached (ndvi.for_area builds them)")
    return cfg, bands, lidar.load_layers(cfg, ("dsm", "ground"))


def _media_patch(media, lon, lat, half=120, **kw):
    """(patch, water at the place, patches): the no-return patch at a place
    of Media as confirm_water judges it, on a window of the real grids
    (60 m either side). The patches are made as the build makes them (cells
    without a return, single cells closed over, at least 2 m wide), without
    the buildings' plans. kw: height=True hands over the LiDAR surface's
    height above the filled ground, classes=True the land cover, shade=True
    the cast shade of that surface under MEDIA_SUNS."""
    from pixelmedia import lidar

    cfg, bands, layers = media
    e, n = LocalFrame(cfg["bbox_wgs84"], cfg.get("projection_origin")).to_local(lon, lat)
    r, c = int((bands.origin[1] - n) / bands.res), int((e - bands.origin[0]) / bands.res)
    r0, c0 = max(r - half, 0), max(c - half, 0)
    r1, c1 = min(r + half, bands.shape[0]), min(c + half, bands.shape[1])
    sl = (slice(r0, r1), slice(c0, c1))
    r, c = r - r0, c - c0
    dsm = layers["dsm"][sl]
    closed = ~gp._grow(~gp._grow(np.isnan(dsm), 1), 1)
    void = gp._grow(~gp._grow(~closed, 2), 2) & closed
    ground = lidar.filled_ground(layers["ground"][sl])
    height = np.where(np.isfinite(dsm), dsm - ground, 0.0)
    if kw.pop("height", False):
        kw["height"] = height
    if kw.pop("shade", False):
        kw["shade"] = gp.cast_shade(height, ground, MEDIA_SUNS)
    if kw.pop("classes", False):
        if not lc.path(cfg).exists():
            pytest.skip("Media's land cover is not on disk")
        west, north = bands.origin[0] + c0 * bands.res, bands.origin[1] - r0 * bands.res
        kw["classes"] = lc.class_grid_local(cfg, bands.res, (west, north - (r1 - r0) * bands.res,
                                                             west + (c1 - c0) * bands.res, north))
    mask, patches = gp.confirm_water(void, bands.nir[sl], valid=bands.valid[sl], **kw)
    here = [p for p in patches if p["rows"][0] <= r < p["rows"][1] and p["cols"][0] <= c < p["cols"][1]
            and p["area_m2"] >= gp.WATER_MIN_M2]
    assert here, (lon, lat)
    return min(here, key=lambda p: abs(p["row"] - r) + abs(p["col"] - c)), bool(mask[r, c]), patches


def test_media_the_strip_behind_the_trees_is_no_pond_and_the_creek_is_water(media):
    """Media's no-return patches that the blind-strip rule is about, cut
    from the real grids: the 20 m2 at frame_07_04 (189, 919), 3.5 m wide
    along the north edge of trees 27 m tall, and stretches of Ridley Creek
    between trees as tall (review of Nov. 24, R-bands-tone-02)."""
    strip = (-75.387998, 39.914007)
    patch, water, _ = _media_patch(media, *strip)
    assert patch["water"] and water and 35 <= patch["nir_median"] <= 43, "by the band alone it passes for a pond"
    patch, water, _ = _media_patch(media, *strip, height=True)
    assert not patch["water"] and not water and "blind strip" in patch["reason"]
    assert patch["width_m"] == 3.5 and 24 <= patch["height_around_m"] <= 30
    # the creek in the frames is too wide to be hidden: frame_05_06 (945, 996), 7.5 m between trees of 17 m
    patch, water, _ = _media_patch(media, -75.398933, 39.912101, height=True)
    assert patch["water"] and water and patch["width_m"] >= 7.0 and patch["area_m2"] > 300
    # ... and it is the brightest water of the frames (57 counts), as the sewage plant's machinery at frame_04_06
    # (1013, 856) is the darkest no-return patch there that is none (66): the level of 60 lies between the two
    assert 54 <= patch["nir_median"] <= 59
    patch, water, _ = _media_patch(media, -75.400308, 39.914452, height=True)
    assert not patch["water"] and not water and 62 <= patch["nir_median"] <= 70 and "not dark" in patch["reason"]
    # two of its narrow stretches upstream (39 and 53 m2, 3.5 and 4.5 m wide between trees of 25 m): water, because
    # the creek goes on beside them
    for lon, lat in ((-75.401735, 39.914168), (-75.402004, 39.914312)):
        patch, water, _ = _media_patch(media, lon, lat, height=True)
        assert patch["water"] and water and "goes on" in patch["reason"], (lon, lat, patch)
        assert patch["width_m"] < gp.WATER_BLIND_RATIO * patch["height_around_m"]
    # the pond and the pool as before
    for lon, lat in ((-75.398823, 39.919946), (-75.395514, 39.923504)):
        patch, water, _ = _media_patch(media, lon, lat, height=True)
        assert patch["water"] and water and patch["width_m"] > 10


def test_media_shaded_asphalt_is_no_water_and_the_pool_is(media):
    """The five no-return patches on asphalt in the shade of houses and
    trees that the ring's contrast of 0.6 took for water (review of Nov. 24,
    R-bands-tone-01: 0.36 to 0.55 of their ring, all outside the frames),
    the swim club's pool, and a pair of basins on pavement west of the
    creek (0.37 of its ring, a quarter of it in shade)."""
    asphalt = ((-75.379909, 39.925039), (-75.377845, 39.922441), (-75.377207, 39.922098), (-75.376003, 39.92167),
               (-75.374102, 39.918865))
    pool, basins = (-75.395514, 39.923504), (-75.403495, 39.915442)
    for lon, lat in asphalt:
        # without the cast shade: the ring, at 0.3
        patch, water, _ = _media_patch(media, lon, lat, half=200, classes=True)
        assert patch["paved_share"] > 0.5 and patch["nir_median"] < gp.WATER_MAX_NIR, (lon, lat, patch)
        assert not patch["water"] and not water and "pavement" in patch["reason"], (lon, lat, patch)
        # with it: more than half of each lies in cast shade
        patch, water, _ = _media_patch(media, lon, lat, half=200, classes=True, shade=True)
        assert not patch["water"] and not water and "cast shade" in patch["reason"], (lon, lat, patch)
        assert patch["shade_share"] > 0.6, (lon, lat, patch)
    for kw in ({}, {"shade": True}):
        patch, water, _ = _media_patch(media, *pool, half=200, classes=True, **kw)
        assert patch["water"] and water and patch["area_m2"] > 700, kw
    # the basins: water where the shade is known; the strict ring alone refuses them
    patch, water, _ = _media_patch(media, *basins, half=200, classes=True, shade=True)
    assert patch["water"] and water and patch["paved_share"] > 0.9 and patch["shade_share"] < 0.4
    patch, water, _ = _media_patch(media, *basins, half=200, classes=True)
    assert not patch["water"] and "pavement" in patch["reason"]
