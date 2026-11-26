"""Stand-ins for what the photo chain of scripts/05_build_scene.py calls beside the photo modules themselves,
shared by the fixtures of tests/test_scene.py (photo_chain) and tests/test_scene_glue.py (site) and by
tests/test_scene_ground.py: a synthetic LiDAR lattice under the test area's photo, the photo's red and
near-infrared bands on it, and cheap stand-ins for the calls the chain makes into pixelmedia.lidar, groundpaint,
phototone.balance_strips and the true-ortho module's ground fill.

Each stand-in takes exactly the arguments the build passes today, checks what each must be (its type, its
lattice, its values) and records it in `seen` under the call's name: an argument wired into a step fails here
until the stand-in is told to expect it. Where the real function is cheap on a lattice of a few hundred cells a
side (the water test, the cast shade, the water's outlines) the stand-in checks, records and then runs it, so
that what comes out is what the real module makes of what it was handed.
"""

import json

import numpy as np

RES = 0.5
PAINT_RGB = (88, 124, 140)  # the water paint's mark on the photo
FILL_RGB = (97, 112, 71)  # the ground fill's mark
SUNS = [(191.777, 30.237), (199.155, 28.82)]  # what the stand-in sun search finds: one sun a strip


def lattice(grid):
    """((west edge, north edge), cell size, (rows, cols)) of a synthetic LiDAR lattice: the photo grid's ground
    and two meters more on every side, in cells of half a meter."""
    e0, n0, e1, n1 = grid.bounds_local()
    west, north = float(np.floor(e0)) - 2.0, float(np.ceil(n1)) + 2.0
    rows = int(round((north - (float(np.floor(n0)) - 2.0)) / RES))
    cols = int(round((float(np.ceil(e1)) + 2.0 - west) / RES))
    return (west, north), RES, (rows, cols)


def cells(grid, c0, r0, c1, r1):
    """The lattice cells (row slice, column slice) under the photo's pixels [c0, c1) x [r0, r1)."""
    (west, north), res, _ = lattice(grid)
    e, n = grid.px_to_local([c0, c1], [r0, r1])
    return (slice(int((north - float(n[0])) / res), int(np.ceil((north - float(n[1])) / res))),
            slice(int((float(e[0]) - west) / res), int(np.ceil((float(e[1]) - west) / res))))


def layers(grid, pond=None):
    """The four LiDAR layers on that lattice: level ground at 60 m with a return from every cell, and one meter
    above it the highest and the class-1 returns. pond: photo pixels (c0, r0, c1, r1) from which nothing came
    back (open water: no highest return, no ground return)."""
    origin, res, shape = lattice(grid)
    ground = np.full(shape, 60.0, np.float32)
    out = {"ground": ground, "dsm": ground + 1.0, "low": ground + 1.0, "struct": ground + 1.0}
    if pond is not None:
        at = cells(grid, *pond)
        for name in out:
            out[name][at] = np.nan
    return {**out, "origin": origin, "res": res}


class Bands:
    """What pixelmedia.ndvi.for_area hands out, on the synthetic lattice: red 100 and near-infrared 180
    everywhere (grass: NDVI 0.29), every cell valid. dark: photo pixels (c0, r0, c1, r1) where the
    near-infrared is 30 (open water); weak: boxes of photo pixels where it is 150 (NDVI 0.2: dead reeds, bare
    ground, pavement)."""

    def __init__(self, grid, dark=None, weak=()):
        self.origin, self.res, shape = lattice(grid)
        self.red = np.full(shape, 100, np.uint8)
        self.nir = np.full(shape, 180, np.uint8)
        for box in weak:
            self.nir[cells(grid, *box)] = 150
        if dark is not None:
            self.nir[cells(grid, *dark)] = 30
        self.valid = np.ones(shape, bool)
        self.count = np.full(shape, 9, np.uint8)
        with np.errstate(invalid="ignore"):
            self.ndvi = ((self.nir.astype(np.float32) - self.red) / (self.nir.astype(np.float32) + self.red)).astype(np.float32)
        self.shape = shape


def give_bands(monkeypatch, grid, key="bands-1", dark=None, weak=()):
    """Make pixelmedia.ndvi hand out Bands for every area (and `key` as their cache key); returns them."""
    from pixelmedia import ndvi

    bands = Bands(grid, dark, weak)
    asked = []

    def for_area(cfg, *, log=None):
        assert callable(log), "the build's own log goes to the bands' reader"
        asked.append(cfg["name"])
        return bands

    monkeypatch.setattr(ndvi, "for_area", for_area)
    monkeypatch.setattr(ndvi, "cache_key", lambda cfg: key)
    bands.asked = asked
    return bands


def lidar_layers(monkeypatch, grid, seen, pond=None):
    """Make pixelmedia.lidar.load_layers hand out the synthetic layers (layers), with `pond` as photo pixels
    without a return; every call's members are recorded under seen["lidar_layers"]."""
    from pixelmedia import lidar

    origin, res, _ = lattice(grid)
    given = layers(grid, pond)

    def load_layers(cfg, members=lidar.GRID_MEMBERS, **where):
        assert not where and "name" in cfg and set(members) <= set(lidar.GRID_MEMBERS)
        seen.setdefault("lidar_layers", []).append(tuple(members))
        return {**{m: given[m].copy() for m in members}, "origin": origin, "res": res}

    monkeypatch.setattr(lidar, "load_layers", load_layers)


def install(monkeypatch, grid, seen, note, lists, pond=None):
    """Put the stand-ins in place. grid: the test area's photo grid; seen: the dict that receives what each call
    was handed, under the call's name; note(name): the fixture's own record of a slow call, in order; lists: a
    folder for the reviewed list of ground fills (an empty list is written there); pond: photo pixels without a
    LiDAR return (layers)."""
    from pixelmedia import groundpaint, lidar, phototone, reviewed, trueortho
    from pixelmedia.photogrid import MosaicGrid

    origin, res, shape = lattice(grid)
    at_lattice = origin

    def a_lattice_raster(raster, dtype, what):
        assert isinstance(raster, np.ndarray) and raster.shape == shape, f"{what} must lie on the LiDAR lattice"
        assert raster.dtype == dtype, f"{what} must be {np.dtype(dtype)}, not {raster.dtype}"

    lidar_layers(monkeypatch, grid, seen, pond)

    def cast_shade(height, ground, suns, *, res):
        a_lattice_raster(height, np.float32, "the height above the ground")
        a_lattice_raster(ground, np.float32, "the filled ground")
        assert np.isfinite(ground).all() and res == RES and len(suns) == 2
        seen["cast_shade"] = {"suns": [list(map(float, s)) for s in suns], "height": height.copy()}
        return real["cast_shade"](height, ground, suns, res=res)

    def confirm_water(candidates, nir, *, res, min_m2, **judged):
        assert isinstance(candidates, dict) and list(candidates)[0] == "lidar_void" and res == RES
        assert all(mask.dtype == bool for mask in candidates.values()) and isinstance(min_m2, float)
        if nir is None:  # no band to judge with: the no-return patches alone, and nothing to judge them by
            assert list(candidates) == ["lidar_void"] and judged == {}
        else:
            a_lattice_raster(nir, np.uint8, "the near-infrared band")
            assert set(judged) == {"valid", "classes", "exclude", "height", "shade"}
            a_lattice_raster(judged["valid"], bool, "valid")
            a_lattice_raster(judged["exclude"], bool, "exclude")
            a_lattice_raster(judged["height"], np.float32, "height")
            assert judged["shade"] is None or (judged["shade"].dtype == bool and judged["shade"].shape == shape)
            assert judged["classes"] is None or judged["classes"].shape == shape
        seen["confirm_water"] = {"candidates": {k: v.copy() for k, v in candidates.items()}, "band": nir is not None,
                                 "min_m2": min_m2, **{k: (None if v is None else v.copy()) for k, v in judged.items()}}
        return real["confirm_water"](candidates, nir, res=res, min_m2=min_m2, **judged)

    def water_bodies(water, at, frame, *, res, nir, candidates):
        assert water.dtype == bool and tuple(at) == origin and res == RES and "lidar_void" in candidates
        assert hasattr(frame, "to_wgs84"), "the area's local frame turns the cells into longitudes and latitudes"
        seen["water_bodies"] = {"water": water.copy(), "band": nir is not None}
        return real["water_bodies"](water, at, frame, res=res, nir=nir, candidates=candidates)

    def paint_water(rgb, on, water, at, *, res, valid, in_place, **options):
        note("water_paint")
        assert isinstance(on, MosaicGrid) and rgb.shape == (on.height, on.width, 3) and rgb.dtype == np.uint8
        a_lattice_raster(water, bool, "the water")
        assert tuple(at) == origin and res == RES and in_place is True
        assert valid.shape == on.shape and valid.dtype == bool
        seen["paint_water"] = {"water": water.copy(), "options": dict(options), "photo": rgb.copy()}
        rgb[4:12, 4:12] = PAINT_RGB
        return rgb, {"pixels": 64, "color": list(options.get("color", PAINT_RGB)),
                     "texture": float(options.get("texture", 0.25)), "edge_m": float(options.get("edge_m", 1.0))}

    def balance_strips(rgb, on, label, at, *, classes, valid, res, in_place, **options):
        note("strip_balance")
        assert isinstance(on, MosaicGrid) and rgb.shape == (on.height, on.width, 3) and rgb.dtype == np.uint8
        a_lattice_raster(label, np.uint8, "the strip raster")
        assert tuple(at) == origin and res == RES and in_place is True
        assert classes.shape == on.shape and valid.shape == on.shape and valid.dtype == bool
        assert "levels" not in options and "curves" not in options, "the strips' levels are measured, never handed over"
        seen["balance_strips"] = {"strips": label.copy(), "options": dict(options), "photo": rgb.copy()}
        rgb[20:28, 4:12, 0] = 251
        return rgb, {"changed": True, "blend_m": float(options.get("blend_m", 80.0)), "levels_from": "measured",
                     "curves": [{"gain_rgb": [1.1, 1.1, 1.1], "knee": 120.0, "white": 228.5},
                                {"gain_rgb": [1.0, 1.0, 1.0], "knee": None, "white": None}]}

    def model_from_dict(data):
        assert isinstance(data, dict) and "strips" in data, "the lean model as the true-ortho step's report holds it"
        return ("the lean model of", json.dumps(data, sort_keys=True))

    def gone_roof_mask(plans, heights, model, at, lattice_shape, *, res, strips, buffer_m):
        assert model[0] == "the lean model of" and tuple(at) == origin and tuple(lattice_shape) == shape and res == RES
        assert len(plans) == len(heights) == 1 and plans[0].geom_type in ("Polygon", "MultiPolygon")
        assert strips is None or (strips.shape == shape and strips.dtype == np.uint8)
        seen.setdefault("gone_roof_mask", []).append({"plan": plans[0], "height": heights[0], "buffer_m": buffer_m,
                                                      "strips": None if strips is None else strips.copy()})
        from rasterio.features import rasterize
        from rasterio.transform import Affine

        transform = Affine(res, 0.0, origin[0], 0.0, -res, origin[1])
        return rasterize([(plans[0].buffer(buffer_m), 1)], out_shape=shape, transform=transform, fill=0,
                         dtype="uint8").astype(bool)

    def fill_ground(rgb, on, mask, *, blocked, origin, res, info):
        note("ground_fills")
        assert isinstance(on, MosaicGrid) and rgb.shape == (on.height, on.width, 3) and rgb.dtype == np.uint8
        a_lattice_raster(mask, bool, "the places to fill")
        a_lattice_raster(blocked, bool, "what stands (the surface the photo was corrected with, over 0)")
        assert tuple(origin) == at_lattice and res == RES and info == {}
        seen["fill_ground"] = {"mask": mask.copy(), "blocked": blocked.copy(), "photo": rgb.copy()}
        out = rgb.copy()
        painted = np.zeros(on.shape, bool)
        painted[40:60, 20:50] = True
        out[painted] = FILL_RGB
        info.update(places=1, painted_px=int(painted.sum()), textured_px=int(painted.sum()), left_px=0,
                    deep_px=seen.get("fill_ground_deep_px", 0))
        return out, painted

    real = {"cast_shade": groundpaint.cast_shade, "confirm_water": groundpaint.confirm_water,
            "water_bodies": groundpaint.water_bodies}
    monkeypatch.setattr(groundpaint, "cast_shade", cast_shade)
    monkeypatch.setattr(groundpaint, "confirm_water", confirm_water)
    monkeypatch.setattr(groundpaint, "water_bodies", water_bodies)
    monkeypatch.setattr(groundpaint, "paint_water", paint_water)
    monkeypatch.setattr(phototone, "balance_strips", balance_strips)
    monkeypatch.setattr(trueortho.LeanModel, "from_dict", staticmethod(model_from_dict))
    monkeypatch.setattr(trueortho, "gone_roof_mask", gone_roof_mask)
    monkeypatch.setattr(trueortho, "fill_ground", fill_ground)
    lists.mkdir(parents=True, exist_ok=True)
    fills = lists / "ground_fills.json"
    fills.write_text(json.dumps({"about": "test", "entries": []}))
    monkeypatch.setattr(reviewed, "GROUND_FILLS", fills)
    return fills


def made_by_true_ortho(grid, plans=3):
    """What the true-ortho stand-ins of the fixtures put into job["made"]: a filled mask and a mask of unseen
    roof on the photo's pixels, a surface and a strip raster (west strip 0, east strip 1) on the lattice, and
    a lean model."""
    _, _, shape = lattice(grid)
    filled = np.zeros(grid.shape, bool)
    filled[200:230, 300:340] = True
    unseen = np.zeros(grid.shape, bool)
    unseen[120:124, 200:210] = True
    surface = np.zeros(shape, np.float32)
    surface[cells(grid, 100, 100, 300, 200)] = 6.0
    strips = np.zeros(shape, np.uint8)
    strips[:, shape[1] // 2:] = 1
    model = {"strips": [{"a": 1.0, "wander": [[0, 0]]}], "anchors": list(range(1, plans))}
    return {"filled": filled, "unseen_roof": unseen, "surface": surface, "strips": strips, "model": model}
