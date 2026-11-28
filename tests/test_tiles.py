"""scripts/16_build_tiles.py and pixelmedia.tiles: the pyramid the viewer loads.

Everything is built in a temporary folder from synthetic frames on a small
made-up area ("testville", ten 256 px frames, an L-shaped town inside its box),
so no real data is needed. Two tests at the end read Media's own config and
manifest and are skipped where the borough boundary has not been fetched.

What a map.json says about its map (its note, how it was drawn) is followed
into the pages: the viewer's two pages are opened in headless Chromium beside
a map cut here, from a loopback server (tests/viewer_site.py). Nothing leaves
the machine.
"""

import contextlib
import importlib.util
import json
import math
import os
import random
import shutil
import urllib.parse
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import viewer_site as vs
from pixelmedia import projection, tiles
from pixelmedia.projection import REPO_ROOT, area_setup
from pixelmedia.regions import union_lattice
from pixelmedia.viewer_geo import lonlat_to_px, point_in_rings

SIZE = 256
CFG = {
    "name": "testville",
    "label": "Testville, Nowhere",
    "bbox_wgs84": [-75.3930, 39.9180, -75.3850, 39.9236],
    "projection_origin": [-75.3889, 39.9208],
    "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.6, "frame_px": SIZE},
    "max_height_m": 30,
    "clip_frames_to_area": True,
    "clip_to_city": True,
}
# The town: an L inside the box, so the kept frames start at column 1, row 1
# of the lattice rectangle and leave five cells of the union empty
TOWN = [[-75.3900, 39.9190], [-75.3858, 39.9190], [-75.3858, 39.9204], [-75.3880, 39.9204],
        [-75.3880, 39.9224], [-75.3900, 39.9224], [-75.3900, 39.9190]]
INSIDE = (-75.3890, 39.9198)      # in the town
NOTCH = (-75.3866, 39.9216)       # in the box and on the map, but outside the L
MANIFEST = {
    "city_limits.geojson": {"credit": "Boundary Office", "license": "Public domain"},
    "testville_buildings.geojson": {"credit": "Footprints: Rooftop Survey", "license": "CC BY 4.0"},
    "testville_streets_overpass.json": {"credit": "© OpenStreetMap contributors",
                                        "license": "Open Database License (ODbL) 1.0"},
    "testville_streets.geojson": {"credit": "© OpenStreetMap contributors",
                                  "license": "Open Database License (ODbL) 1.0",
                                  "derived_from": {"file": "testville_streets_overpass.json"}},
    "imagery/testville/AERIAL_2021/19": {"credit": "Aerial imagery: State Survey, 2021", "license": "None stated"},
    "lidar/testville_tiles.txt": {"credit": "Lidar: National Survey", "license": "Public domain"},
    "testville_trees.geojson": {"credit": None, "license": "not applicable: no data was downloaded"},
    "otherville_buildings.geojson": {"credit": "Footprints: Somewhere Else", "license": "x"},
    "cache/big_download.zip": {"credit": "Footprints: Rooftop Survey", "license": "CC BY 4.0"},
}


def _script():
    spec = importlib.util.spec_from_file_location("build_tiles", REPO_ROOT / "scripts" / "16_build_tiles.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def town(tmp_path, monkeypatch):
    """A root folder with the town's boundary in place of Media's."""
    limits = tmp_path / "data" / "raw" / "city_limits.geojson"
    limits.parent.mkdir(parents=True)
    limits.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [TOWN]}}]}))
    monkeypatch.setattr(projection, "CITY_LIMITS", limits)
    monkeypatch.setattr(tiles, "SYNTHETIC_MARKS", [(*INSIDE, "Town hall"), (0.0, 0.0, "nowhere near")])
    return tmp_path


def lattice():
    frame, cam, frames = area_setup(CFG)
    return frame, cam, union_lattice([(CFG["name"], frames)])


def ground_px(lon, lat):
    """Map pixel of a ground point, from the real projection (not the fit)."""
    frame, cam, u = lattice()
    e, n = frame.to_local(lon, lat)
    sx, sy = cam.world_to_screen(e, n, 0.0)
    return float(sx) - u["x0"], float(sy) - u["y0"]


def level_pixels(out, level=None, stem="map"):
    """One pyramid level put back together from its tiles (top level by default)."""
    meta = json.loads((out / "map.json").read_text())
    top = math.ceil(math.log2(max(meta["width"], meta["height"])))
    level = top if level is None else level
    scale = 2 ** (top - level)
    w, h = math.ceil(meta["width"] / scale), math.ceil(meta["height"] / scale)
    canvas = np.full((h, w, 3), 255, np.uint8)
    seen = np.zeros((h, w), bool)
    o = meta.get("overlap", 0)
    for p in (out / f"{stem}_files" / str(level)).glob("*.webp"):
        c, r = map(int, p.stem.split("_"))
        t = np.asarray(Image.open(p).convert("RGB"))
        # A tile starts `overlap` pixels early on every side that has a neighbour
        x0, y0 = c * 512 - (o if c else 0), r * 512 - (o if r else 0)
        if seen[y0:y0 + t.shape[0], x0:x0 + t.shape[1]].any():      # where tiles overlap, they agree
            both = seen[y0:y0 + t.shape[0], x0:x0 + t.shape[1]]
            assert (canvas[y0:y0 + t.shape[0], x0:x0 + t.shape[1]][both] == t[both]).all(), p
        canvas[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
        seen[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = True
    assert seen.all(), "tiles do not cover the level"
    return canvas


def expected_mosaic(u, sources):
    """What the top level must hold: each frame in its cell, background elsewhere."""
    want = np.empty((u["rows"] * SIZE, u["cols"] * SIZE, 3), np.uint8)
    want[:] = tiles.BACKGROUND
    for (c, r), _ in u["cells"].items():
        want[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] = np.asarray(Image.open(sources[(c, r)]).convert("RGB"))
    return want


def write_renders(root, seed=0, area="testville"):
    """Stand-ins for render frames: noise, so a tile from the wrong place cannot match."""
    _, _, u = lattice()
    rng = np.random.default_rng(seed)
    folder = root / "output" / area / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    sources = {}
    for cell, (_, f) in sorted(u["cells"].items()):
        sources[cell] = folder / f"{f.name}.png"
        Image.fromarray(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)).save(sources[cell])
    return u, sources


def build(root, **kw):
    kw.setdefault("stage", "render")
    kw.setdefault("manifest", MANIFEST)
    kw.setdefault("log", lambda *_: None)
    return tiles.build_map([CFG], kw.pop("name", "testmap"), kw.pop("version", "r1"), root=root, **kw)


def leftovers(root, name="testmap"):
    """The versions in tiles/, after checking that nothing else was left in the map's folder."""
    folder = root / "output" / name
    if not folder.exists():
        return []
    assert {p.name for p in folder.iterdir()} <= {"tiles"} | {p.name for p in folder.glob("FROZEN_*.json")}, \
        sorted(p.name for p in folder.rglob("*") if p.is_dir())[:10]
    return sorted(p.name for p in (folder / "tiles").iterdir()) if (folder / "tiles").exists() else []


# --- the test area is what the tests assume --------------------------------------------

def test_the_test_area_is_clipped_like_media(town):
    _, _, frames = area_setup(CFG)
    _, _, u = lattice()
    assert len(frames) == 10
    assert (min(f.col for f in frames), min(f.row for f in frames)) == (1, 1)
    assert (u["cols"], u["rows"], u["x0"], u["y0"]) == (5, 3, -512, -512)
    assert u["cols"] * u["rows"] - len(u["cells"]) == 5


def test_background_is_the_repaint_background():
    from pixelmedia import nodata

    assert tiles.BACKGROUND == nodata.BACKGROUND


# --- the synthetic test pattern -----------------------------------------------------------

def test_synthetic_frames_are_reproducible_and_all_different(town):
    _, _, u = lattice()
    scene = tiles.synthetic_scene([CFG], u)
    origin = (u["x0"], u["y0"])
    seen = set()
    for _, f in u["cells"].values():
        a, b = tiles.synthetic_frame(f, origin, scene), tiles.synthetic_frame(f, origin, scene)
        assert a.size == (SIZE, SIZE) and a.mode == "RGB"
        assert a.tobytes() == b.tobytes()
        seen.add(a.tobytes())
    assert len(seen) == len(u["cells"])


def test_synthetic_frame_says_where_it_is(town):
    # Border, cell tone and the heavy grid lines are placed in map pixels:
    # heavy lines fall on multiples of 512 map px whatever the frame's offset
    _, _, u = lattice()
    origin = (u["x0"], u["y0"])
    for (c, r), (_, f) in u["cells"].items():
        a = np.asarray(tiles.synthetic_frame(f, origin))
        assert tuple(a[0, 100]) == tiles.EDGE and tuple(a[100, SIZE - 1]) == tiles.EDGE
        assert tuple(a[60, 100]) == tiles.PAPER[(c + r) % 2]
        for g in range(128, SIZE, 128):
            heavy = (c * SIZE + g) % 512 == 0
            assert tuple(a[20, g]) == (tiles.MAJOR if heavy else tiles.MINOR), (c, r, g)
            heavy = (r * SIZE + g) % 512 == 0
            assert tuple(a[g, 20]) == (tiles.MAJOR if heavy else tiles.MINOR), (c, r, g)


def test_north_arrow_follows_the_camera():
    cam = projection.IsoCamera(0, 45, 0.3)       # looking north: north is straight up the screen
    assert tiles.north_on_screen(cam) == pytest.approx((0.0, -1.0), abs=1e-9)
    cam = projection.IsoCamera(90, 45, 0.3)      # looking east: north is to the left
    assert tiles.north_on_screen(cam) == pytest.approx((-1.0, 0.0), abs=1e-9)
    dx, dy = tiles.north_on_screen(projection.IsoCamera.from_config(CFG))   # Media's camera looks north-east
    assert dx < 0 and dy < 0 and math.hypot(dx, dy) == pytest.approx(1.0)
    assert dx / dy == pytest.approx(math.tan(math.radians(54)) / math.sin(math.radians(45)))


def test_synthetic_lines_run_on_across_frame_edges(town):
    # The frames are cut from one drawing in map pixels. Put side by side they
    # show the boundary exactly where one canvas the size of the map would:
    # no frame draws a boundary pixel anywhere else, and only the frames' own
    # borders, names and labels hide a little of it
    _, _, u = lattice()
    scene = tiles.synthetic_scene([CFG], u)
    origin = (u["x0"], u["y0"])
    h, w = u["rows"] * SIZE, u["cols"] * SIZE
    mosaic = np.zeros((h, w, 3), np.uint8)
    covered = np.zeros((h, w), bool)
    for (c, r), (_, f) in u["cells"].items():
        mosaic[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] = np.asarray(tiles.synthetic_frame(f, origin, scene))
        covered[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] = True
    whole = np.zeros((h, w, 3), np.uint8)
    for color, width, pixels in scene["lines"]:
        if color == tiles.OUTLINE:
            tiles.stamp(whole, pixels, width, (255, 255, 255))
    want = whole.any(axis=2) & covered
    got = (mosaic == tiles.OUTLINE).all(axis=2)
    assert want.sum() > 3000
    assert not (got & ~want).any()
    assert (got & want).sum() > 0.9 * want.sum()
    # Just inside the frames' borders, on both sides of every shared edge, nothing hides it
    edges = np.zeros((h, w), bool)
    for x in range(SIZE, w, SIZE):
        edges[:, [x - 4, x + 3]] = True
    for y in range(SIZE, h, SIZE):
        edges[[y - 4, y + 3], :] = True
    hidden = np.zeros((h, w), bool)                         # the frames' own 3 px borders...
    for x in range(0, w + 1, SIZE):
        hidden[:, max(0, x - 3):x + 3] = True
    for y in range(0, h + 1, SIZE):
        hidden[max(0, y - 3):y + 3, :] = True
    mx, my = map(round, scene["marks"][0][:2])              # ...and the landmark's label
    hidden[my - 40:my + 40, mx - 40:mx + 200] = True
    check = edges & want & ~hidden
    assert check.sum() > 40 and got[check].all()


def test_line_pixels_do_not_depend_on_where_the_frame_is():
    pts = [(-700.4, 13.2), (-3.5, 250.5), (260.49, 255.5), (300.0, -90.0), (300.0, -90.0), (-2.5, -1.5)]
    pixels = tiles.line_pixels(pts)
    assert pixels.dtype.kind == "i" and tuple(pixels[0]) == (-700, 13) and tuple(pixels[-1]) == (-2, -2)
    # One pixel per step along the longer axis: no gaps, no repeats within a segment
    step = np.abs(np.diff(pixels, axis=0)).max(axis=1)
    assert set(step.tolist()) <= {0, 1}
    # Drawn on one canvas, or on four quarters placed side by side: the same pixels
    whole = np.zeros((400, 1100, 3), np.uint8)
    tiles.stamp(whole, pixels, 5, (9, 9, 9), -750, -120)
    parts = np.zeros_like(whole)
    for oy in (0, 200):
        for ox in (0, 550):
            tiles.stamp(parts[oy:oy + 200, ox:ox + 550], pixels, 5, (9, 9, 9), -750 + ox, -120 + oy)
    assert whole.any() and (whole == parts).all()
    # A shifted polyline is the shifted pixels
    shifted = tiles.line_pixels([(x + 1024, y - 2048) for x, y in pts])
    assert (shifted == pixels + [1024, -2048]).all()


def test_synthetic_marks_sit_on_the_projected_ground_point(town):
    _, _, u = lattice()
    scene = tiles.synthetic_scene([CFG], u)
    assert [m[2] for m in scene["marks"]] == ["Town hall"]          # the far-away mark is dropped
    x, y = ground_px(*INSIDE)
    assert scene["marks"][0][:2] == pytest.approx((x, y))
    c, r = int(x) // SIZE, int(y) // SIZE
    a = np.asarray(tiles.synthetic_frame(u["cells"][(c, r)][1], (u["x0"], u["y0"]), scene))
    assert tuple(a[round(y) - r * SIZE, round(x) - c * SIZE]) == tiles.MARK


# --- one area through the union path ---------------------------------------------------------

def test_one_area_union_writes_map_json_the_viewer_can_use(town):
    meta = build(town, stage="synthetic", version="v0-synthetic")
    out = town / "output" / "testmap" / "tiles" / "v0-synthetic"
    assert json.loads((out / "map.json").read_text()) == meta
    assert leftovers(town) == ["v0-synthetic"]
    assert sorted(p.name for p in out.iterdir()) == ["map.dzi", "map.json", "map_files"]

    assert meta["area"] == "testmap" and meta["version"] == "v0-synthetic"
    assert meta["areas"] == [{"area": "testville", "label": "Testville, Nowhere", "cells": 10}]
    assert meta["lattice_origin_px"] == [-512, -512]
    assert (meta["width"], meta["height"], meta["tile_size"]) == (5 * SIZE, 3 * SIZE, 512)
    assert meta["dzi"] == "map.dzi" and meta["layers"] == {"illustration": "map.dzi"}
    assert meta["background"] == "#ccd6e3"
    assert meta["band_overrides"] == {}
    assert meta["frames"]["count"] == 10 and len(meta["frames"]["sha256"]) == 64
    for key in ("lon0", "lat0", "su", "sv", "cx", "cy", "max_error_px", "bounds_wgs84"):
        assert key in meta["fit"]
    assert len(meta["fit"]["cx"]) == len(meta["fit"]["cy"]) == 10
    assert meta["fit"]["max_error_px"] < 0.01

    dzi = ET.parse(out / "map.dzi").getroot()
    ns = "{http://schemas.microsoft.com/deepzoom/2008}"
    assert dzi.tag == ns + "Image"
    assert (dzi.get("TileSize"), dzi.get("Overlap"), dzi.get("Format")) == ("512", "0", "webp")
    size = dzi.find(ns + "Size")
    assert (int(size.get("Width")), int(size.get("Height"))) == (meta["width"], meta["height"])

    # Every level is there, halving down to one pixel, and nothing but tiles
    top = math.ceil(math.log2(max(meta["width"], meta["height"])))
    assert sorted(int(p.name) for p in (out / "map_files").iterdir()) == list(range(top + 1))
    assert {p.suffix for p in (out / "map_files").rglob("*") if p.is_file()} == {".webp"}
    assert sorted(p.name for p in (out / "map_files" / str(top)).iterdir()) == [
        f"{c}_{r}.webp" for c in range(3) for r in range(2)]
    assert level_pixels(out, top - 1).shape == (384, 640, 3)


def test_top_level_is_the_frames_pixel_for_pixel(town):
    # Lossless, each frame in its own cell, background where the union has no frame
    build(town, stage="synthetic", version="v0-synthetic")
    out = town / "output" / "testmap" / "tiles" / "v0-synthetic"
    _, _, u = lattice()
    sources = {cell: town / "output" / "testville" / "synthetic" / f"{f.name}.png" for cell, (_, f) in u["cells"].items()}
    got = level_pixels(out)
    assert (got == expected_mosaic(u, sources)).all()
    empty = [(c, r) for c in range(u["cols"]) for r in range(u["rows"]) if (c, r) not in u["cells"]]
    assert len(empty) == 5
    for c, r in empty:
        assert (got[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] == tiles.BACKGROUND).all()


def test_fit_puts_a_pin_on_the_landmark_drawn_in_the_tiles(town):
    # End to end, as the viewer's address search does it: lon/lat through
    # map.json's fit gives the pixel where the tiles show that landmark's cross
    meta = build(town, stage="synthetic", version="v0-synthetic")
    got = level_pixels(town / "output" / "testmap" / "tiles" / "v0-synthetic")
    x, y = lonlat_to_px(meta["fit"], *INSIDE)
    assert (float(x), float(y)) == pytest.approx(ground_px(*INSIDE), abs=0.01)
    assert tuple(got[round(float(y)), round(float(x))]) == tiles.MARK
    # ...and a pin that is off by a few pixels would not be on it
    assert tuple(got[round(float(y)) + 7, round(float(x)) + 7]) != tiles.MARK


def test_fit_matches_the_projection_over_the_whole_map(town):
    meta = build(town, dry_run=True)
    rng = np.random.default_rng(3)
    w, s, e, n = meta["fit"]["bounds_wgs84"]
    lon, lat = rng.uniform(w, e, 200), rng.uniform(s, n, 200)
    frame, cam, u = lattice()
    le, ln = frame.to_local(lon, lat)
    sx, sy = cam.world_to_screen(le, ln, 0.0)
    fx, fy = lonlat_to_px(meta["fit"], lon, lat)
    assert np.max(np.hypot(fx - (sx - u["x0"]), fy - (sy - u["y0"]))) < 0.01
    # The fit's box holds everything the frames show: every map corner is inside it
    for px, py in ((0, 0), (meta["width"], 0), (0, meta["height"]), (meta["width"], meta["height"])):
        ce, cn = cam.screen_to_ground(px + u["x0"], py + u["y0"], 0.0)
        clon, clat = frame.to_wgs84(float(ce), float(cn))
        if (px // SIZE - (px == meta["width"]), py // SIZE - (py == meta["height"])) in u["cells"]:
            assert w <= clon <= e and s <= clat <= n


def test_boundary_is_the_town_not_its_box(town):
    from shapely.geometry import Point, Polygon

    meta = build(town, dry_run=True)
    rings = meta["boundary"]["rings"]
    assert len(rings) == 1 and len(rings[0]) == 2 * (len(TOWN) - 1)     # six corners, not closed
    assert point_in_rings(rings, *ground_px(*INSIDE))
    assert not point_in_rings(rings, *ground_px(*NOTCH))
    w, s, e, n = meta["fit"]["bounds_wgs84"]
    assert w <= NOTCH[0] <= e and s <= NOTCH[1] <= n                    # the box test would have let it in
    shape = Polygon(TOWN)
    rng = np.random.default_rng(5)
    checked = 0
    for lon, lat in zip(rng.uniform(w, e, 400), rng.uniform(s, n, 400)):
        p = Point(lon, lat)
        if shape.exterior.distance(p) < 2e-5:      # within about 2 m of the line: rounding to 0.1 px may differ
            continue
        assert point_in_rings(rings, *ground_px(lon, lat)) == shape.contains(p)
        checked += 1
    assert checked > 300
    xs, ys = rings[0][0::2], rings[0][1::2]
    assert meta["boundary"]["bounds_px"] == [min(xs), min(ys), max(xs), max(ys)]


def test_boundary_without_a_clip_is_the_box(town):
    cfg = {k: v for k, v in CFG.items() if k != "clip_to_city"}
    plan = tiles.plan_map([cfg], "testmap", "r1", stage="render", root=town, manifest=MANIFEST)
    rings = plan["meta"]["boundary"]["rings"]
    assert len(rings) == 1 and len(rings[0]) == 8
    u = plan["u"]
    frame, cam, _ = area_setup(cfg)
    e, n = frame.to_local(*NOTCH)
    sx, sy = cam.world_to_screen(e, n, 0.0)
    assert point_in_rings(rings, float(sx) - u["x0"], float(sy) - u["y0"])


def test_rings_with_a_hole_use_the_even_odd_rule():
    from shapely.geometry import Polygon

    from pixelmedia.viewer_geo import ground_rings_px

    cfg = {k: v for k, v in CFG.items() if k != "clip_to_city"}
    frame, cam, _ = area_setup(cfg)
    outer = [(-75.392, 39.919), (-75.386, 39.919), (-75.386, 39.923), (-75.392, 39.923)]
    hole = [(-75.390, 39.920), (-75.388, 39.920), (-75.388, 39.922), (-75.390, 39.922)]
    rings = ground_rings_px(Polygon(outer, [hole]), frame, cam, 0.0, 0.0)
    assert len(rings) == 2

    def px(lon, lat):
        e, n = frame.to_local(lon, lat)
        sx, sy = cam.world_to_screen(e, n, 0.0)
        return float(sx), float(sy)

    assert point_in_rings(rings, *px(-75.391, 39.9195))
    assert not point_in_rings(rings, *px(-75.389, 39.921))       # in the hole
    assert not point_in_rings(rings, *px(-75.395, 39.921))       # outside


# --- preview of the raw render frames -------------------------------------------------------------

def test_render_stage_builds_from_raw_frames_and_says_it_is_a_preview(town):
    u, sources = write_renders(town)
    # What 06_render.py leaves beside the frames must not confuse the build
    Image.new("RGB", (640, 384), (9, 9, 9)).save(sources[(0, 1)].parent / "mosaic.png")
    Image.new("RGB", (160, 96), (9, 9, 9)).save(sources[(0, 1)].parent / "mosaic_preview.jpg")
    meta = build(town, stage="render", version="r1")
    out = town / "output" / "testmap" / "tiles" / "r1"

    assert meta["stage"] == "render" and meta["preview"] is True and meta["source"] == "renders"
    assert meta["label"] == "Testville, Nowhere (3D render preview)"
    assert meta["description"].startswith("Preview of the untouched 3D render")
    assert meta["credits"].startswith(meta["description"])
    assert meta["areas"][0]["cells"] == 10 and meta["lattice_origin_px"] == [-512, -512]
    assert (level_pixels(out) == expected_mosaic(u, sources)).all()
    # No drawing, repaint or other stage folder is needed, and none appears
    assert sorted(p.name for p in (town / "output" / "testville").iterdir()) == ["renders"]


def test_drawn_stage_is_not_a_preview(town):
    u, raw = write_renders(town)
    folder = town / "output" / "testville" / "postprocessed" / "run7" / "water"
    folder.mkdir(parents=True)
    sources = {}
    for cell, p in raw.items():
        sources[cell] = folder / p.name
        p.rename(sources[cell])
    meta = build(town, stage="water", prompt="run7", version="v1")
    assert meta["stage"] == "water" and meta["preview"] is False and meta["source"] == "run7/water"
    assert meta["label"] == "Testville, Nowhere"
    assert "preview" not in meta["credits"].lower() and "test pattern" not in meta["credits"].lower()
    assert (level_pixels(town / "output" / "testmap" / "tiles" / "v1") == expected_mosaic(u, sources)).all()


def test_drawn_stage_refuses_frames_older_than_their_drawing(town):
    u, raw = write_renders(town)
    folder = town / "output" / "testville" / "postprocessed" / "run7" / "water"
    folder.mkdir(parents=True)
    for p in raw.values():
        p.rename(folder / p.name)
    name = u["cells"][(0, 1)][1].name
    drawn = town / "output" / "testville" / "redraws" / "run7" / f"{name}.png"
    drawn.parent.mkdir(parents=True)
    drawn.write_bytes(b"newer drawing")
    old = (folder / f"{name}.png").stat().st_mtime
    os.utime(drawn, (old + 60, old + 60))
    with pytest.raises(SystemExit, match="older than their drawings"):
        build(town, stage="water", prompt="run7", version="v1")
    assert leftovers(town) == []


# --- what a drawn map says about itself: its note, and the drawing run's own record ------------------

SETTINGS = {"steps": 8, "cfg": 1.0, "seed": 3, "lightning": "8", "style": None}
PROMPT = "Redraw this render as a test."
NOTE = "test drawing, plain model, no style file"


def write_drawn(root, run="run7", stage="water", area="testville"):
    """Drawn frames for the town: noise in output/<area>/postprocessed/<run>/<stage>/."""
    u, raw = write_renders(root, area=area)
    folder = root / "output" / area / "postprocessed" / run / stage
    folder.mkdir(parents=True)
    sources = {}
    for cell, p in raw.items():
        sources[cell] = folder / p.name
        p.rename(sources[cell])
    return u, sources


def write_run_records(root, run="run7", area="testville", settings=SETTINGS, result=True, call=True, **more):
    """What the drawing script leaves about a run in output/<area>/joint/<run>/: call.json when the run is
    launched, result.json when it is collected. Both hold more than a map may tell."""
    folder = root / "output" / area / "joint" / run
    folder.mkdir(parents=True, exist_ok=True)
    if call:
        (folder / "call.json").write_text(json.dumps({
            "call_id": "fc-NOBODYS-BUSINESS", "volume": True, "prompt": PROMPT, "settings": settings,
            "started_at": "2026-01-01T00:00:00+00:00"}))
    if result:
        (folder / "result.json").write_text(json.dumps({
            "area": area, "settings": settings, "prompt": PROMPT, "name": run, "frames": 10, "windows": 12,
            "peak_gb": 60.1, "total_seconds": 300.0, **more}))
    return folder


def test_a_drawn_map_carries_the_record_of_its_drawing_run(town):
    # R-prod-06: the page could not say how a map was drawn, because map.json had no field for it
    write_drawn(town)
    write_run_records(town)
    lines = []
    meta = build(town, stage="water", prompt="run7", version="t1", log=lines.append)
    assert meta["drawing"] == [{"areas": ["testville"], "run": "run7", "lightning": "8", "steps": 8, "cfg": 1.0,
                                "style": None, "seed": 3, "prompt": PROMPT}]
    # neither the model nor the sampler's window layout is in a record of that day: none is made up
    assert list(meta["drawing"][0]) == ["areas", "run", *(k for k in tiles.RUN_FACTS
                                                        if k not in ("model", "window_layout"))]
    out = town / "output" / "testmap" / "tiles" / "t1" / "map.json"
    assert json.loads(out.read_text())["drawing"] == meta["drawing"]
    # nothing else of the records is published: not the cloud call's id, not the timings
    for private in ("NOBODYS-BUSINESS", "call_id", "started_at", "peak_gb", "total_seconds", "windows"):
        assert private not in out.read_text(), private
    # the records written today do not name the model, and the log says so where the cut is made
    said = [ln for ln in lines if ln.startswith("drawing (testville): ")]
    assert len(said) == 1 and "run run7" in said[0] and "model NOT NAMED" in said[0] and "no style file" in said[0]

    # --model fills that gap, and the map says that it was told, not read
    told = build(town, stage="water", prompt="run7", version="t2", model="  Test-Model  1 ")["drawing"][0]
    assert told["model"] == "Test-Model 1" and told["given"] == ["model"]
    assert list(told)[:3] == ["areas", "run", "model"]
    # a record that names the model is believed, and never contradicted
    write_run_records(town, settings={**SETTINGS, "model": "Recorded-Model"})
    named = build(town, stage="water", prompt="run7", version="t3")["drawing"][0]
    assert named["model"] == "Recorded-Model" and "given" not in named
    assert "given" not in build(town, stage="water", prompt="run7", version="t4", model="Recorded-Model")["drawing"][0]
    with pytest.raises(SystemExit, match="names the model 'Recorded-Model', not 'Another-Model'"):
        build(town, stage="water", prompt="run7", version="t5", model="Another-Model")
    assert leftovers(town) == ["t1", "t2", "t3", "t4"]

    # a run collected from a GPU job that names its model and its window layout: both are on the map, in
    # the order of RUN_FACTS, and the log's line says them
    write_run_records(town, model="Job/Model-9", window_layout="inside")
    lines = []
    full = build(town, stage="water", prompt="run7", version="t6", log=lines.append)["drawing"][0]
    assert list(full) == ["areas", "run", *tiles.RUN_FACTS] and "given" not in full
    assert (full["model"], full["window_layout"]) == ("Job/Model-9", "inside")
    said = [ln for ln in lines if ln.startswith("drawing (testville): ")]
    assert len(said) == 1 and "model Job/Model-9;" in said[0] and "windows inside" in said[0]


def test_run_facts_are_what_the_records_state_and_no_more(tmp_path):
    folder = write_run_records(tmp_path, settings={
        **SETTINGS, "lightning": None, "steps": 40, "style": {"path": "/runs/lora/town_r16/town_r16.safetensors",
                                                              "scale": 0.8}})
    facts = tiles.run_facts(folder)
    assert facts == {"lightning": None, "steps": 40, "cfg": 1.0, "seed": 3, "prompt": PROMPT,
                     "style": {"file": "town_r16.safetensors", "scale": 0.8}}
    assert "/runs/" not in json.dumps(facts), "the style file's name, not where it lay on the machine that drew"
    # a run that was launched and never collected has its call record alone
    (folder / "result.json").unlink()
    assert tiles.run_facts(folder) == facts
    # where the two records differ, the later one (the collect's) is believed
    (folder / "result.json").write_text(json.dumps({"settings": {"steps": 8}, "model": "Recorded-Model"}))
    both = tiles.run_facts(folder)
    assert (both["steps"], both["model"], both["seed"]) == (8, "Recorded-Model", 3)
    assert "window_layout" not in both, "records from before the sampler's layouts existed name none"
    # the sampler's window layout stands beside the settings in both records; the collect's is believed
    (folder / "result.json").write_text(json.dumps({"settings": {"steps": 8}, "window_layout": " inside "}))
    assert tiles.run_facts(folder)["window_layout"] == "inside"
    call = json.loads((folder / "call.json").read_text())
    (folder / "call.json").write_text(json.dumps({**call, "window_layout": "touching"}))
    assert tiles.run_facts(folder)["window_layout"] == "inside"
    (folder / "result.json").unlink()
    assert tiles.run_facts(folder)["window_layout"] == "touching"
    for odd in (7, True, None, "  ", ["inside"]):
        (folder / "call.json").write_text(json.dumps({**call, "window_layout": odd}))
        assert "window_layout" not in tiles.run_facts(folder), odd
    (folder / "result.json").write_text(json.dumps({"settings": {"steps": 8}, "model": "Recorded-Model"}))
    # a setting of the wrong kind is not a fact; one that is not there is not made up
    (folder / "call.json").unlink()
    (folder / "result.json").write_text(json.dumps({"settings": {"steps": "many", "seed": True, "cfg": None,
                                                                 "lightning": [8], "style": 5}, "prompt": "  "}))
    assert tiles.run_facts(folder) == {}
    assert tiles.run_facts(tmp_path / "no-such-run") is None and tiles.run_facts(folder.parent) is None


def test_areas_drawn_alike_share_an_entry(tmp_path):
    for area, seed in (("north", 3), ("south", 3), ("east", 4)):
        write_run_records(tmp_path, area=area, settings={**SETTINGS, "seed": seed})
    got = tiles.drawing_facts(tmp_path, ["north", "west", "south", "east"], "run7")
    assert [(g["areas"], g["seed"]) for g in got] == [(["north", "south"], 3), (["east"], 4)], "west has no record"
    assert tiles.drawing_facts(tmp_path, ["west"], "run7") is None
    assert tiles.drawing_facts(tmp_path, ["north"], "another-run") is None


def test_a_map_without_a_run_record_says_nothing_about_the_method(town):
    write_drawn(town)
    lines = []
    meta = build(town, stage="water", prompt="run7", version="t1", log=lines.append)
    assert meta["drawing"] is None and meta["note"] is None and meta["label"] == "Testville, Nowhere"
    assert any(ln.startswith("drawing: no record of run run7 for testville") and "not recorded" in ln for ln in lines)
    # a model cannot be named for a run that left no record: the page would have one fact and no source
    with pytest.raises(SystemExit, match="no area has a record of run run7"):
        build(town, stage="water", prompt="run7", version="t2", model="Test-Model")
    # a preview is not drawn at all
    lines.clear()
    write_renders(town)
    preview = build(town, stage="render", version="r1", log=lines.append)
    assert preview["drawing"] is None and not [ln for ln in lines if ln.startswith("drawing")]
    with pytest.raises(SystemExit, match="a preview .render. is not drawn by one"):
        build(town, stage="render", version="r2", model="Test-Model")
    assert leftovers(town) == ["r1", "t1"]


@pytest.mark.parametrize("text", ["{broken", "", "[1, 2]", '"a string"'])
def test_a_damaged_run_record_stops_the_cut(town, text):
    # "Not recorded" must not be said of a run whose record is merely damaged
    write_drawn(town)
    folder = write_run_records(town)
    (folder / "result.json").write_text(text)
    with pytest.raises(SystemExit) as stopped:
        build(town, stage="water", prompt="run7", version="t1")
    assert str(folder / "result.json") in str(stopped.value) and "cannot be read" in str(stopped.value)
    assert leftovers(town) == []


def test_a_note_ends_the_label_and_is_kept_by_itself(town):
    write_drawn(town)
    meta = build(town, stage="water", prompt="run7", version="t1", note="  test drawing,\n plain model,\tno style file ")
    assert meta["note"] == NOTE and meta["label"] == f"Testville, Nowhere ({NOTE})"
    assert list(meta)[:3] == ["area", "label", "note"]
    assert build(town, stage="water", prompt="run7", version="t2", note="   ")["note"] is None
    # with a label of one's own, and on a preview, the note comes last
    own = build(town, stage="water", prompt="run7", version="t3", label="Testville", note="trial")
    assert own["label"] == "Testville (trial)"
    write_renders(town)
    assert build(town, stage="render", version="r1", note="trial")["label"] == "Testville, Nowhere (3D render preview) (trial)"
    # the pages show it as a badge beside their title: a line, not a paragraph
    assert tiles.note_text("x" * tiles.NOTE_MAX) == "x" * tiles.NOTE_MAX
    with pytest.raises(SystemExit, match="a note is at most 80 characters"):
        build(town, stage="water", prompt="run7", version="t4", note="x" * (tiles.NOTE_MAX + 1))
    assert leftovers(town) == ["r1", "t1", "t2", "t3"]


def test_transparent_and_grey_frames_become_rgb(town):
    u, sources = write_renders(town)
    rng = np.random.default_rng(9)
    rgba = rng.integers(0, 256, (SIZE, SIZE, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    rgba[:40, :, 3] = 0                                          # a clear strip shows the map background
    Image.fromarray(rgba).save(sources[(0, 1)])
    grey = rng.integers(0, 256, (SIZE, SIZE), dtype=np.uint8)
    Image.fromarray(grey).save(sources[(1, 1)])
    build(town)
    got = level_pixels(town / "output" / "testmap" / "tiles" / "r1")
    cell = got[SIZE:2 * SIZE, 0:SIZE]
    assert (cell[:40] == tiles.BACKGROUND).all()
    assert (cell[40:] == rgba[40:, :, :3]).all()
    assert (got[SIZE:2 * SIZE, SIZE:2 * SIZE] == grey[..., None]).all()


@pytest.mark.parametrize("damage, message", [
    ("missing", "1 of 10 frames are missing"),
    ("small", "is 128 x 128 px, not 256 x 256"),
    ("text", "cannot be read"),
    ("truncated", "could not be decoded"),
])
def test_bad_frames_stop_the_build_and_nothing_is_written(town, damage, message):
    u, sources = write_renders(town)
    victim = sources[(2, 1)]
    if damage == "missing":
        victim.unlink()
    elif damage == "small":
        Image.new("RGB", (128, 128)).save(victim)
    elif damage == "text":
        victim.write_text("not an image")
    else:                                   # a frame the renderer is still writing
        data = victim.read_bytes()
        victim.write_bytes(data[: len(data) // 2])
    with pytest.raises(SystemExit, match=message):
        build(town)
    assert leftovers(town) == []


def test_frames_rewritten_during_the_build_stop_it(town, monkeypatch):
    u, sources = write_renders(town)
    real = tiles.save_layer

    def save_then_rerender(*a, **k):
        n = real(*a, **k)
        Image.new("RGB", (SIZE, SIZE), (1, 2, 3)).save(sources[(3, 1)])   # the renderer finishes a frame
        return n

    monkeypatch.setattr(tiles, "save_layer", save_then_rerender)
    with pytest.raises(SystemExit, match="frames changed while the pyramid was being cut"):
        build(town)
    assert leftovers(town) == []


def test_stray_frames_are_reported_not_fatal(town):
    u, sources = write_renders(town)
    Image.new("RGB", (SIZE, SIZE)).save(sources[(0, 1)].parent / "frame_09_09.png")     # from another lattice
    lines = []
    build(town, log=lines.append)
    assert any("frame_09_09.png" in ln and "another lattice" in ln for ln in lines)
    assert leftovers(town) == ["r1"]


@pytest.mark.parametrize("kw", [
    {"version": "../../escape"}, {"version": "v 1"}, {"version": ""}, {"version": "a/b"}, {"version": ".hidden"},
    {"version": "x" * 41}, {"name": "../media"}, {"name": "me dia"},
    {"stage": "../renders", "prompt": "run"}, {"stage": "water", "prompt": "../x"}, {"stage": "water", "prompt": ""},
])
def test_names_that_are_not_plain_folder_names_are_refused(town, kw):
    write_renders(town)
    with pytest.raises(SystemExit, match="cannot be used|plain folder names"):
        build(town, **kw)
    assert sorted(p.name for p in (town / "output").iterdir()) == ["testville"]
    assert not (town.parent / "escape").exists()


@pytest.mark.parametrize("stage", ["render", "synthetic"])
def test_a_preview_never_takes_a_finished_maps_name(town, stage):
    write_renders(town)
    for version in ("v1", "v2", "v18"):
        with pytest.raises(SystemExit, match="is a finished map's name"):
            build(town, stage=stage, version=version)
    assert leftovers(town) == []
    build(town, stage=stage, version="v0-anything")              # v0... is not a finished map's name
    assert tiles.is_finished_version("v7") and not tiles.is_finished_version("v0-synthetic")
    assert not tiles.is_finished_version("r1") and not tiles.is_finished_version("v1b")


def test_names_the_viewer_can_address_are_accepted():
    for good in ("r1", "v0-synthetic", "v1", "media", "media_borough", "2026.11.24", "A"):
        assert tiles.safe_name(good), good
    for bad in ("", ".", "..", "a..b", "-v1", "_x", "a b", "a/b", "a\\b", "é", None, 3):
        assert not tiles.safe_name(bad), bad


def test_dry_run_reports_and_writes_nothing(town):
    lines = []
    meta = build(town, dry_run=True, log=lines.append)
    assert meta["frames"] is None and meta["build_id"] is None and meta["width"] == 5 * SIZE
    assert any("frames missing: 10 of 10" in ln for ln in lines)
    assert not (town / "output").exists()
    build(town, stage="synthetic", dry_run=True, log=lines.append)
    assert not (town / "output").exists()


def test_dry_run_says_whether_a_version_is_still_up_to_date(town):
    write_renders(town, seed=0)
    build(town)
    lines = []
    build(town, dry_run=True, log=lines.append)
    assert any("r1 (built 20" in ln and "was cut from these very frames" in ln for ln in lines)
    assert any("a real run would refuse" in ln for ln in lines)
    write_renders(town, seed=1)                                   # rendered again since
    lines.clear()
    build(town, dry_run=True, force=True, log=lines.append)
    assert any("was cut from other frames: they have changed since" in ln for ln in lines)
    assert not any("would refuse" in ln for ln in lines)          # with --force it would be replaced


def test_tiles_carry_no_metadata_from_the_frames(town):
    from PIL import PngImagePlugin

    u, sources = write_renders(town)
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "made on a machine called secret-host by /home/someone")
    Image.open(sources[(0, 1)]).save(sources[(0, 1)], pnginfo=info)
    build(town)
    out = town / "output" / "testmap" / "tiles" / "r1"
    assert not list(out.rglob("*.xml"))
    for p in list(out.rglob("*.webp")) + [out / "map.dzi", out / "map.json"]:
        data = p.read_bytes()
        assert b"secret-host" not in data and b"someone" not in data and str(town).encode() not in data, p
    for p in out.rglob("*.webp"):
        assert not {"exif", "xmp", "icc_profile"} & set(Image.open(p).info), p


def test_map_json_names_no_local_path(town):
    write_renders(town)
    meta = build(town)
    text = json.dumps(meta)
    assert str(town) not in text and str(REPO_ROOT) not in text and "/Users/" not in text and "/home/" not in text


def test_lossy_quality_is_an_option_not_the_default(town):
    u, sources = write_renders(town)
    one = build(town, version="lossless")
    two = build(town, version="lossy", quality=60)
    assert one["frames"] == two["frames"] and one["build_id"] != two["build_id"]     # same frames, another build
    a = level_pixels(town / "output" / "testmap" / "tiles" / "lossless")
    b = level_pixels(town / "output" / "testmap" / "tiles" / "lossy")
    want = expected_mosaic(u, sources)
    assert (a == want).all() and not (b == want).all()


def test_overlap_is_an_option_and_tiles_then_repeat_their_neighbours_edges(town):
    u, sources = write_renders(town)
    plain = build(town, version="o0")
    lapped = build(town, version="o1", overlap=1)
    assert plain["overlap"] == 0 and lapped["overlap"] == 1
    out = town / "output" / "testmap" / "tiles" / "o1"
    ns = "{http://schemas.microsoft.com/deepzoom/2008}"
    assert ET.parse(out / "map.dzi").getroot().get("Overlap") == "1"
    assert ET.parse(out.parent / "o0" / "map.dzi").getroot().get("Overlap") == "0"
    assert ET.parse(out / "map.dzi").getroot().find(ns + "Size").get("Width") == str(5 * SIZE)
    top = math.ceil(math.log2(5 * SIZE))
    # 1,280 x 768 px in 512 px tiles: the first tile gains one pixel on its right and bottom,
    # a middle one on both sides
    assert Image.open(out / "map_files" / str(top) / "0_0.webp").size == (513, 513)
    assert Image.open(out / "map_files" / str(top) / "1_0.webp").size == (514, 513)
    assert Image.open(out / "map_files" / str(top) / "2_1.webp").size == (257, 257)
    # Put back together (level_pixels checks that overlapping tiles agree): the same picture
    assert (level_pixels(out) == expected_mosaic(u, sources)).all()
    with pytest.raises(SystemExit, match="overlap is 0 to 8"):
        build(town, version="o9", overlap=9)


def test_stray_frames_know_each_areas_own_lattice(town):
    # Two areas that share cells: the second area's frames for cells the first one won
    # are part of its lattice, not strays; a frame neither lattice has is one
    from pixelmedia.projection import Frame

    a = [Frame(col=c, row=0, x0=c * 8, y0=0, size=8) for c in range(2)]
    b = [Frame(col=c, row=0, x0=(c + 1) * 8, y0=0, size=8) for c in range(2)]     # b's first frame is a's second cell
    u = union_lattice([("a", a), ("b", b)])
    sources = {cell: town / "output" / area / "renders" / f"{f.name}.png" for cell, (area, f) in u["cells"].items()}
    for area, frames in (("a", a), ("b", b)):
        for f in frames:
            p = town / "output" / area / "renders" / f"{f.name}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8)).save(p)
    assert tiles.stray_frames(u, sources, {"a": a, "b": b}) == []
    odd = town / "output" / "b" / "renders" / "frame_07_07.png"
    Image.new("RGB", (8, 8)).save(odd)
    assert tiles.stray_frames(u, sources, {"a": a, "b": b}) == [str(odd)]


def test_synthetic_folder_holds_only_this_lattices_frames(town):
    folder = town / "output" / "testville" / "synthetic"
    folder.mkdir(parents=True)
    Image.new("RGB", (SIZE, SIZE)).save(folder / "frame_09_09.png")      # left by an earlier lattice
    (folder / "notes.txt").write_text("kept: not a frame")
    lines = []
    build(town, stage="synthetic", version="v0-synthetic", log=lines.append)
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [f"{f.name}.png" for _, f in lattice()[2]["cells"].values()] + ["notes.txt"])
    assert not any("another lattice" in ln for ln in lines)


def test_with_photo_adds_the_render_as_a_second_layer(town):
    u, renders = write_renders(town, seed=1)
    rng = np.random.default_rng(2)
    for p in renders.values():                  # coarse blocks: a lossy codec keeps those (it cannot keep noise)
        blocks = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
        Image.fromarray(blocks).resize((SIZE, SIZE), Image.NEAREST).save(p)
    folder = town / "output" / "testville" / "postprocessed" / "run7" / "water"
    folder.mkdir(parents=True)
    drawn = {}
    for cell, p in renders.items():
        drawn[cell] = folder / p.name
        Image.fromarray(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)).save(drawn[cell])
    meta = build(town, stage="water", prompt="run7", version="v1", with_photo=True)
    out = town / "output" / "testmap" / "tiles" / "v1"
    assert meta["layers"] == {"illustration": "map.dzi", "photo": "photo.dzi"}
    assert "photo_credits" in meta and (out / "photo.dzi").exists()
    assert (level_pixels(out) == expected_mosaic(u, drawn)).all()
    # The render layer is lossy but lines up: it is the render, cell for cell, not the drawing
    photo = level_pixels(out, stem="photo").astype(int)
    assert np.abs(photo - expected_mosaic(u, renders)).mean() < 4
    assert np.abs(photo - expected_mosaic(u, drawn)).mean() > 30


# --- versions are immutable ---------------------------------------------------------------------

def test_a_version_is_never_overwritten_unless_forced(town):
    u, sources = write_renders(town, seed=0)
    build(town)
    out = town / "output" / "testmap" / "tiles" / "r1"
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    write_renders(town, seed=1)                                   # the frames were rendered again
    with pytest.raises(SystemExit, match="already exists; versions are immutable"):
        build(town)
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()} == before

    first = json.loads((out / "map.json").read_text())
    meta = build(town, force=True)
    assert leftovers(town) == ["r1"]
    # A replaced build has a new name, so a page can keep its tiles apart from the old ones
    assert len(meta["build_id"]) == 12 and meta["build_id"] != first["build_id"]
    assert all(c in "0123456789abcdef" for c in meta["build_id"])
    assert len(meta["built_at"]) == 20 and meta["built_at"][10] == "T" and meta["built_at"].endswith("Z")
    u, sources = lattice()[2], {c: town / "output" / "testville" / "renders" / f"{f.name}.png"
                                for c, (_, f) in lattice()[2]["cells"].items()}
    assert (level_pixels(out) == expected_mosaic(u, sources)).all()
    assert meta["frames"]["sha256"] == json.loads((out / "map.json").read_text())["frames"]["sha256"]


def test_a_folder_that_is_not_a_version_is_not_replaced_unasked(town):
    write_renders(town)
    out = town / "output" / "testmap" / "tiles" / "r1"
    out.mkdir(parents=True)
    build(town)                                                   # an empty folder is no version: built into
    assert (out / "map.json").exists()
    other = town / "output" / "testmap" / "tiles" / "r2"
    other.mkdir()
    (other / "notes.txt").write_text("something somebody put here")
    with pytest.raises(SystemExit, match="already exists"):
        build(town, version="r2")
    assert (other / "notes.txt").exists() and not (other / "map.json").exists()


def test_a_frozen_version_is_never_replaced(town):
    write_renders(town)
    build(town)
    (town / "output" / "testmap" / "FROZEN_r1.json").write_text("{}")
    with pytest.raises(SystemExit, match="is frozen"):
        build(town, force=True)
    assert leftovers(town) == ["r1"]


def test_synthetic_frames_are_not_redrawn_when_the_build_is_refused(town):
    build(town, stage="synthetic", version="v0-synthetic")
    frames = sorted((town / "output" / "testville" / "synthetic").glob("*.png"))
    before = [p.stat().st_mtime_ns for p in frames]
    with pytest.raises(SystemExit, match="already exists"):
        build(town, stage="synthetic", version="v0-synthetic")
    assert [p.stat().st_mtime_ns for p in frames] == before


def test_a_failed_build_keeps_the_version_that_was_there(town, monkeypatch):
    u, sources = write_renders(town)
    build(town)
    out = town / "output" / "testmap" / "tiles" / "r1"
    before = (out / "map.json").read_bytes()

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(tiles, "save_layer", boom)
    with pytest.raises(RuntimeError):
        build(town, force=True)
    assert leftovers(town) == ["r1"] and (out / "map.json").read_bytes() == before


def test_what_a_dead_build_left_behind_is_tidied(town):
    write_renders(town)
    build(town)
    folder = town / "output" / "testmap" / "tiles"
    work = town / "output" / "testmap" / ".tiles-work"
    assert not work.exists()                                       # a finished build leaves no work folder
    dead = 2 ** 22 + 12345                                         # no such process
    assert not tiles._alive(dead) and tiles._alive(os.getpid())
    (work / f"r1.building-{dead}" / "map_files").mkdir(parents=True)
    (work / f"r2.building-{dead}").mkdir()                          # another version's: not ours to touch
    (work / f"r1.building-{os.getpid()}x").mkdir()                  # not a work folder's name
    build(town, force=True)
    assert sorted(p.name for p in work.iterdir()) == sorted([f"r1.building-{os.getpid()}x", f"r2.building-{dead}"])
    assert sorted(p.name for p in folder.iterdir()) == ["r1"]

    # A version moved aside by a build that died before its replacement arrived comes back
    (folder / "r1").rename(work / f"r1.replaced-{dead}")
    tiles.recover(folder / "r1")
    assert (folder / "r1" / "map.json").exists() and not (work / f"r1.replaced-{dead}").exists()
    # ...and one whose replacement did arrive is just removed
    shutil.copytree(folder / "r1", work / f"r1.replaced-{dead}")
    tiles.recover(folder / "r1")
    assert (folder / "r1" / "map.json").exists() and not (work / f"r1.replaced-{dead}").exists()


def test_tiles_folder_lists_finished_versions_only_while_a_build_runs(town, monkeypatch):
    # Whatever lists output/<map>/tiles/*/map.json (the viewer's tests, the freeze
    # script) must never see a half-built or a half-deleted version
    u, sources = write_renders(town)
    build(town)
    folder = town / "output" / "testmap" / "tiles"
    seen = []
    real = tiles.save_layer

    def watch(*a, **k):
        n = real(*a, **k)
        seen.append(sorted(str(p.relative_to(folder)) for p in folder.glob("*/map.json")))
        seen.append(sorted(p.name for p in folder.iterdir()))
        return n

    monkeypatch.setattr(tiles, "save_layer", watch)
    build(town, force=True)
    build(town, version="r2")
    assert seen == [["r1/map.json"], ["r1"], ["r1/map.json"], ["r1"]]
    assert sorted(p.name for p in folder.iterdir()) == ["r1", "r2"]


# --- credits ------------------------------------------------------------------------------------

def test_area_manifest_keys_take_the_areas_files_only():
    keys = tiles.area_manifest_keys(MANIFEST, CFG, known_areas=["testville", "otherville"])
    assert keys == ["city_limits.geojson", "testville_buildings.geojson", "testville_streets_overpass.json",
                    "testville_streets.geojson", "imagery/testville/AERIAL_2021/19", "lidar/testville_tiles.txt",
                    "testville_trees.geojson"]
    unclipped = {k: v for k, v in CFG.items() if k != "clip_to_city"}
    assert "city_limits.geojson" not in tiles.area_manifest_keys(MANIFEST, unclipped)


def test_area_names_that_start_alike_do_not_share_files():
    manifest = {"media_x.json": {}, "media_borough_x.json": {}, "imagery/media_borough/a/19": {},
                "imagery/media/a/19": {}, "media.json": {}, "mediaeval_x.json": {}}
    known = ["media", "media_borough"]
    assert tiles.area_manifest_keys(manifest, {"name": "media"}, known) == ["media_x.json", "imagery/media/a/19", "media.json"]
    assert tiles.area_manifest_keys(manifest, {"name": "media_borough"}, known) == [
        "media_borough_x.json", "imagery/media_borough/a/19"]


def test_credits_are_distinct_sorted_and_independent_of_manifest_order():
    keys = tiles.area_manifest_keys(MANIFEST, CFG)
    want = ["Aerial imagery: State Survey, 2021", "Boundary Office", "Footprints: Rooftop Survey",
            "Lidar: National Survey", "© OpenStreetMap contributors"]
    assert tiles.data_credits(MANIFEST, keys) == want
    for seed in range(5):
        items = list(MANIFEST.items())
        random.Random(seed).shuffle(items)
        shuffled = dict(items)
        assert tiles.data_credits(shuffled, tiles.area_manifest_keys(shuffled, CFG)) == want
    sources = tiles.data_sources(MANIFEST, keys)
    assert [s["credit"] for s in sources] == want
    osm = sources[-1]
    assert osm["files"] == ["testville_streets.geojson", "testville_streets_overpass.json"]
    assert osm["licenses"] == ["Open Database License (ODbL) 1.0"]


def test_credit_spelling_differences_do_not_repeat_a_credit():
    manifest = {"a_1.json": {"credit": "Lidar:  National Survey"}, "a_2.json": {"credit": "lidar: national survey "},
                "a_3.json": {"credit": ""}, "a_4.json": {"credit": None}, "a_5.json": {}, "a_6.json": "not an entry"}
    assert tiles.data_credits(manifest, list(manifest)) == ["Lidar: National Survey"]


@pytest.mark.parametrize("entry", [
    {"credit": "Streets: County GIS", "license": "Open Database License (ODbL) 1.0"},        # by licence
    {"credit": "Streets: County GIS", "derived_from": {"file": "raw_overpass.json"}},        # by parentage
    {"credit": "Streets: County GIS", "osm_base": "2026-11-01T00:00:00Z"},                   # an Overpass reply
])
def test_openstreetmap_is_named_whenever_an_osm_derived_file_is_used(entry):
    manifest = {"town_streets.geojson": entry, "raw_overpass.json": {"credit": None}}
    got = tiles.data_sources(manifest, ["town_streets.geojson"])
    assert [s["credit"] for s in got] == ["Streets: County GIS", tiles.OSM_CREDIT]
    assert got[1]["files"] == ["town_streets.geojson"] and got[1]["licenses"] == [tiles.OSM_LICENSE]


def test_openstreetmap_is_named_once_and_only_when_used():
    manifest = {"a_streets.geojson": {"credit": "Street names © OpenStreetMap contributors (ODbL)"},
                "a_more_overpass.json": {"credit": None},
                "a_lidar.txt": {"credit": "Lidar: National Survey", "license": "Public domain"}}
    assert tiles.data_credits(manifest, list(manifest)) == [
        "Lidar: National Survey", "Street names © OpenStreetMap contributors (ODbL)"]
    assert tiles.data_credits(manifest, ["a_lidar.txt"]) == ["Lidar: National Survey"]
    assert not tiles.is_osm(manifest, "a_lidar.txt") and not tiles.is_osm(manifest, "missing")
    loop = {"x": {"derived_from": {"file": "y"}}, "y": {"derived_from": {"file": "x"}}}
    assert not tiles.is_osm(loop, "x")                                      # a cycle ends


def test_an_area_config_can_leave_unused_files_out_of_the_credits():
    cfg = {k: v for k, v in CFG.items() if k != "clip_to_city"}
    cfg["credit_skip"] = ["lidar/*", "*_streets*"]
    meta = tiles.plan_map([cfg], "testmap", "r1", stage="render", root=REPO_ROOT / "does-not-exist",
                          manifest=MANIFEST)["meta"]
    assert meta["data_credits"] == ["Aerial imagery: State Survey, 2021", "Footprints: Rooftop Survey"]


def test_build_log_names_the_credits_it_leaves_out(town):
    lines = []
    build(town, dry_run=True, log=lines.append)
    note = [ln for ln in lines if "does not show" in ln]
    assert len(note) == 1 and "Footprints: Somewhere Else" in note[0] and "Rooftop Survey" not in note[0]
    lines.clear()
    build(town, dry_run=True, log=lines.append,
          manifest={k: v for k, v in MANIFEST.items() if not k.startswith("otherville")})
    assert not [ln for ln in lines if "does not show" in ln]


def test_credit_patterns_narrow_the_files():
    keys = tiles.area_manifest_keys(MANIFEST, CFG)
    assert tiles.select_keys(keys, skip=["*_streets*", "lidar/*"]) == [
        "city_limits.geojson", "testville_buildings.geojson", "imagery/testville/AERIAL_2021/19",
        "testville_trees.geojson"]
    assert tiles.select_keys(keys, only=["*buildings*", "city_limits.geojson"]) == [
        "city_limits.geojson", "testville_buildings.geojson"]
    meta = build_plan_meta(credit_skip=["*_streets*"])
    assert tiles.OSM_CREDIT not in meta["data_credits"]


def build_plan_meta(**kw):
    cfg = {k: v for k, v in CFG.items() if k != "clip_to_city"}
    return tiles.plan_map([cfg], "testmap", "r1", stage="render", root=REPO_ROOT / "does-not-exist",
                          manifest=MANIFEST, known_areas=["testville", "otherville"], **kw)["meta"]


def test_map_json_credits_come_from_the_manifest_plus_the_origin_line():
    meta = build_plan_meta()
    assert meta["data_credits"] == ["Aerial imagery: State Survey, 2021", "Footprints: Rooftop Survey",
                                    "Lidar: National Survey", "© OpenStreetMap contributors"]
    assert [s["credit"] for s in meta["data_sources"]] == meta["data_credits"]
    assert meta["origin_credit"] == tiles.ORIGIN_CREDIT
    for part in ("Pixel Philly", "Stephen Stirling", "MIT", "isometric-nyc", "tiny.london"):
        assert part in meta["origin_credit"]
    line = meta["credits"]
    assert line.endswith(tiles.ORIGIN_CREDIT)
    for credit in meta["data_credits"]:
        assert credit in line
    assert "Somewhere Else" not in line
    # One line, in order: what this is, whose data, where the code comes from
    assert line.index(meta["description"]) < line.index("Data: ") < line.index(tiles.ORIGIN_CREDIT)
    assert "\n" not in line


def test_the_test_pattern_does_not_claim_the_data_as_its_own(town):
    meta = build(town, stage="synthetic", dry_run=True)
    assert "Data credits of the map it stands in for: " in meta["credits"]
    assert " Data: " not in meta["credits"]
    assert meta["label"].endswith("(synthetic test pattern)") and meta["preview"] is True


def test_no_text_about_the_original_city_remains():
    # The only mention left is the credit to the project this code comes from
    meta = build_plan_meta()
    for text in (json.dumps(meta, ensure_ascii=False),
                 (REPO_ROOT / "scripts" / "16_build_tiles.py").read_text(),
                 (REPO_ROOT / "src" / "pixelmedia" / "tiles.py").read_text(),
                 (REPO_ROOT / "src" / "pixelmedia" / "viewer_geo.py").read_text()):
        rest = text.replace("Pixel Philly", "")
        for word in ("phil", "septa", "opa", "qwen", "gemini"):
            assert word not in rest.lower().replace("opaque", "").replace("propag", ""), word


def test_no_personal_or_machine_names_in_the_builder():
    import re

    for path in ("scripts/16_build_tiles.py", "src/pixelmedia/tiles.py", "src/pixelmedia/viewer_geo.py"):
        text = (REPO_ROOT / path).read_text()
        assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text), path            # no e-mail address
        assert "/Users/" not in text and "/home/" not in text, path
        # The only addresses: the loopback preview in the usage text, and the ODbL licence text
        hosts = set(re.findall(r"https?://([^/\s\"']+)", text))
        assert hosts <= {"127.0.0.1:8000", "opendatacommons.org"}, (path, hosts)
        # Nothing here talks to the network
        assert not re.search(r"\b(requests|urllib|urlopen|socket|httpx|aiohttp)\b", text), path


# --- the script ------------------------------------------------------------------------------------

@pytest.fixture
def cli(town):
    (town / "config").mkdir()
    (town / "config" / "testville.json").write_text(json.dumps(CFG))
    (town / "config" / "otherville.json").write_text(json.dumps({**CFG, "name": "otherville"}))
    (town / "manifest.json").write_text(json.dumps(MANIFEST))
    script = _script()

    def run(*args):
        return script.main(["--root", str(town), "--config-dir", str(town / "config"),
                            "--manifest", str(town / "manifest.json"), *args])

    return run


def test_script_builds_the_synthetic_pyramid(cli, town, capsys):
    cli("--areas", "testville", "--name", "testmap", "--stage", "synthetic", "--version", "v0-synthetic")
    meta = json.loads((town / "output" / "testmap" / "tiles" / "v0-synthetic" / "map.json").read_text())
    assert meta["stage"] == "synthetic" and meta["areas"][0]["area"] == "testville"
    assert meta["data_credits"][-1] == tiles.OSM_CREDIT and "Somewhere Else" not in meta["credits"]
    out = capsys.readouterr().out
    assert "union: 5 x 3 cells = 1,280 x 768 px; 10 cells" in out and "lattice corner (-512, -512)" in out


def test_script_builds_the_render_preview_and_refuses_to_overwrite(cli, town):
    write_renders(town)
    cli("--areas", "testville", "--name", "testmap", "--stage", "render", "--version", "r1")
    assert json.loads((town / "output" / "testmap" / "tiles" / "r1" / "map.json").read_text())["preview"] is True
    with pytest.raises(SystemExit, match="immutable"):
        cli("--areas", "testville", "--name", "testmap", "--stage", "render", "--version", "r1")
    cli("--areas", "testville", "--name", "testmap", "--stage", "render", "--version", "r1", "--force")
    cli("--areas", "testville", "--name", "testmap", "--stage", "render", "--version", "r2", "--dry-run")
    assert leftovers(town) == ["r1"]


def test_script_credit_options(cli, town):
    write_renders(town)
    cli("--areas", "testville", "--name", "testmap", "--stage", "render", "--version", "r1",
        "--credit-skip", "*streets*", "--credit-skip", "lidar/*")
    meta = json.loads((town / "output" / "testmap" / "tiles" / "r1" / "map.json").read_text())
    assert meta["data_credits"] == ["Aerial imagery: State Survey, 2021", "Boundary Office", "Footprints: Rooftop Survey"]


@pytest.mark.parametrize("args, message", [
    (["--areas", "testville", "--stage", "render"], "--name is needed"),
    (["--areas", "testville", "--name", "m"], "needs --prompt"),
    (["--areas", "testville", "--name", "m", "--stage", "render", "--with-photo"], "adds nothing"),
    (["--areas", "testville", "--name", "m", "--stage", "render", "--quality", "0"], "1 to 100"),
    (["--areas", "nowhere", "--name", "m", "--stage", "render"], "no config for"),
])
def test_script_refuses_unclear_requests(cli, town, capsys, args, message):
    with pytest.raises(SystemExit) as e:
        cli(*args)
    assert e.value.code == 2 and message in capsys.readouterr().err
    assert not (town / "output").exists()


def test_script_needs_the_manifest(town):
    (town / "config").mkdir()
    (town / "config" / "testville.json").write_text(json.dumps(CFG))
    with pytest.raises(SystemExit, match="credits are read from it"):
        _script().main(["--root", str(town), "--config-dir", str(town / "config"), "--manifest",
                        str(town / "nope.json"), "--areas", "testville", "--name", "m", "--stage", "render"])


def test_script_defaults_are_media(monkeypatch):
    # No --areas and no --name: Media Borough, cut into the map "media"; the
    # version follows the stage, so the short command is the whole command
    script = _script()
    seen = {}
    monkeypatch.setattr(tiles, "build_map", lambda cfgs, name, version, **kw: seen.update(
        areas=[c["name"] for c in cfgs], name=name, version=version, **kw))
    monkeypatch.delenv("PM_AREA", raising=False)
    script.main(["--stage", "render", "--dry-run"])
    assert seen["areas"] == ["media_borough"] and seen["name"] == "media" and seen["stage"] == "render"
    assert seen["version"] == "r1" and seen["force"] is False
    assert seen["root"] == REPO_ROOT and seen["dry_run"] is True and "media_borough" in seen["known_areas"]
    script.main(["--stage", "synthetic", "--force"])
    assert seen["version"] == "v0-synthetic" and seen["force"] is True
    script.main(["--prompt", "run7"])
    assert (seen["stage"], seen["prompt"], seen["version"]) == ("water", "run7", "v1")
    script.main(["--stage", "render", "--version", "r2"])
    assert seen["version"] == "r2"


def test_script_note_and_model_options(cli, town, capsys):
    write_drawn(town)
    write_run_records(town)
    cli("--areas", "testville", "--name", "testmap", "--prompt", "run7", "--version", "t1", "--note", NOTE,
        "--model", "Test-Model")
    meta = json.loads((town / "output" / "testmap" / "tiles" / "t1" / "map.json").read_text())
    assert meta["note"] == NOTE and meta["label"] == f"Testville, Nowhere ({NOTE})"
    assert meta["drawing"][0]["model"] == "Test-Model" and meta["drawing"][0]["given"] == ["model"]
    out = capsys.readouterr().out
    assert f"note: {NOTE}" in out and "drawing (testville): run run7; model Test-Model (as given" in out
    # without them: no note, and what the run recorded and no more
    cli("--areas", "testville", "--name", "testmap", "--prompt", "run7", "--version", "t2")
    plain = json.loads((town / "output" / "testmap" / "tiles" / "t2" / "map.json").read_text())
    assert plain["note"] is None and plain["label"] == "Testville, Nowhere" and "model" not in plain["drawing"][0]
    assert "model NOT NAMED" in capsys.readouterr().out


def test_script_refuses_a_model_for_a_preview(cli, town, capsys):
    with pytest.raises(SystemExit) as e:
        cli("--areas", "testville", "--name", "m", "--stage", "render", "--model", "Test-Model")
    assert e.value.code == 2 and "is not drawn by one" in capsys.readouterr().err
    assert not (town / "output").exists()


# --- the pages say what a map.json says about itself (viewer/, headless Chromium, loopback only) ----------

# How the project this code comes from drew its own map: words the about page used to print under every map
PARENTS_METHOD = ("Gemini", "LoRA", "drew its map", "style add-on")
# ... and the one sentence of the page's own text that says how the PUBLISHED map's look came about (the
# owner's decision of Nov. 28, 2026; tests/test_viewer.py holds its words). It names that map and stands
# under every copy alike. No other word of the page may say how a map was drawn that the page was not given
PUBLISHED_STYLE = ("The published map\u2019s look comes from a style file, a small add-on model trained for this town "
                   "on pairs of the borough\u2019s own renders and redraws of them made by Google\u2019s Gemini 3 Pro Image.")


def parents_method_in(text):
    """The words of PARENTS_METHOD in a page's text, the sentence on the published map's style left out; that
    sentence must stand there exactly once."""
    assert text.count(PUBLISHED_STYLE) == 1, "the sentence on the published map's style stands once on the page"
    rest = text.replace(PUBLISHED_STYLE, "")
    return [w for w in PARENTS_METHOD if w in rest]
NOT_RECORDED = ["The drawing method of this copy was not recorded when its tiles were cut."]


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = vs.launch(p)                # a browser that can resolve no host but 127.0.0.1
        yield b
        b.close()


@contextlib.contextmanager
def visit(browser, url, map_json=None, **options):
    """A page at `url` -> (page, seen): seen.urls is every address it asked for, seen.errors every page
    error and console error. map_json: the request for map.json is answered with this, not with the file."""
    options.setdefault("viewport", {"width": 1280, "height": 800})
    ctx = browser.new_context(reduced_motion="reduce", **options)
    seen = SimpleNamespace(urls=[], errors=[])
    ctx.on("request", lambda r: seen.urls.append(r.url))
    if map_json is not None:
        ctx.route("**/map.json", lambda route: route.fulfill(status=200, content_type="application/json",
                                                              body=json.dumps(map_json)))
    page = ctx.new_page()
    page.on("pageerror", lambda e: seen.errors.append(str(e)))
    page.on("console", lambda m: seen.errors.append(m.text) if m.type == "error" else None)
    page.goto(url)
    try:
        yield page, seen
    finally:
        ctx.close()


def method_lines(page):
    """The about page's "Drawing method" entry, once about.js has filled it from map.json."""
    page.wait_for_function("!document.querySelector('#drawing-method .what').textContent.startsWith('How a copy')")
    return page.locator("#drawing-method .what").all_text_contents()


def test_the_pages_show_a_new_cuts_note_and_its_drawing_record(browser, town):
    # R-prod-06, end to end: the builder's map.json, the pages as a visitor gets them
    write_drawn(town)
    write_run_records(town)
    meta = build(town, stage="water", prompt="run7", version="t1", note=NOTE, model="Test-Model 1")
    vs.link_viewer(town)
    with vs.serve(town) as base:
        host = urllib.parse.urlparse(base).netloc
        with visit(browser, f"{base}/viewer/about.html?area=testmap&v=t1") as (page, seen):
            assert method_lines(page) == [
                "From the record of the run that drew this copy:", "Run: run7",
                # what was told at the cut is not passed off as the record's
                "Model: Test-Model 1 (named when the tiles were cut; the run’s record does not name it)",
                "Steps: 8, with the 8-step Lightning speed-up add-on", "Style file: none", "Seed: 3",
                f"Prompt: “{PROMPT}”"]
            assert page.locator("#map-what").inner_text() == f"Testville, Nowhere ({NOTE}). {meta['description']}"
            assert page.locator("#kind").inner_text().lower() == "ai-generated illustration"
            text = page.locator("main").inner_text()
            assert not parents_method_in(text)
            assert "Pixel Philly" in text and "MIT licence" in text, "the credit stands where it stood"
            assert {urllib.parse.urlparse(u).netloc for u in seen.urls} == {host} and seen.errors == []

        with visit(browser, f"{base}/viewer/index.html?area=testmap&v=t1") as (page, seen):
            vs.wait_for_map(page)
            assert page.locator("#note").is_visible() and page.locator("#note").text_content() == NOTE
            assert page.locator("#kind").is_hidden(), "a drawn map is no preview: the note is its only badge"
            assert page.title() == f"Pixel Media: Testville, Nowhere ({NOTE})"
            asked = [u for u in seen.urls if u.split("?")[0].endswith("/map.json")]
            assert len(asked) == 1, "the page describes the map, its note included, from one request for it"
            assert {urllib.parse.urlparse(u).netloc for u in seen.urls} == {host} and seen.errors == []

        # a phone's bar is narrow: the note wraps inside it and pushes nothing off the screen
        phone = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
        with visit(browser, f"{base}/viewer/index.html?area=testmap&v=t1", **phone) as (page, seen):
            vs.wait_for_map(page)
            bar, badge = page.locator(".bar").bounding_box(), page.locator("#note").bounding_box()
            assert bar["x"] >= 0 and bar["x"] + bar["width"] <= 390 and bar["y"] + bar["height"] < 844 / 3
            assert bar["x"] <= badge["x"] and badge["x"] + badge["width"] <= bar["x"] + bar["width"]
            assert bar["y"] <= badge["y"] and badge["y"] + badge["height"] <= bar["y"] + bar["height"]
            assert page.evaluate("document.documentElement.scrollWidth") <= 390 and seen.errors == []


def test_the_about_page_never_borrows_a_method_it_was_not_given(browser, town):
    # R-prod-06: under every map the page told how the project this code comes from drew its own.
    # A map.json says how its map was drawn, or the page says that this was not recorded
    write_drawn(town)
    old = build(town, stage="water", prompt="run7", version="old")       # a run that left no record
    assert old["drawing"] is None and old["note"] is None
    vs.link_viewer(town)
    record = {"areas": ["testville"], "run": "run7", "steps": 40, "lightning": None, "seed": 0,
              "style": {"file": "town_r16.safetensors", "scale": 0.8}}
    inside = "Windows: inside (every drawing window stays on the map’s frames)"
    touching = "Windows: touching (drawing windows may reach past the edge of the map’s frames)"
    context = "Windows: context (the map is drawn together with a ring of mirrored surroundings, which is thrown away)"
    recorded = ["Run: run7", "Model: not named in the run’s record", "Steps: 40, with no speed-up add-on",
                "Style file: town_r16.safetensors, at strength 0.8", "Seed: 0"]
    ends = [{"area": a, "label": f"{a.title()} End"} for a in ("north", "south", "west")]
    cases = [
        (old, NOT_RECORDED),
        ({k: v for k, v in old.items() if k not in ("note", "drawing")}, NOT_RECORDED),      # cut before this
        ({**old, "stage": "render", "preview": True},
         ["This copy is a preview that no image model has drawn, so no drawing method is recorded for it."]),
        ({**old, "stage": "synthetic", "preview": True},
         ["This copy is a test pattern, not a drawing, so no drawing method is recorded for it."]),
        # a map.json made by hand, or damaged: what is not a record is not shown as one
        ({**old, "drawing": "by hand", "note": 7}, NOT_RECORDED),
        ({**old, "drawing": [None, 5, {"areas": ["testville"]}, {"run": "  "}]}, NOT_RECORDED),
        # a record states what it states: the model's name is missing from those written today
        ({**old, "drawing": [record]}, ["From the record of the run that drew this copy:", *recorded]),
        # the sampler's window layout, where the record names one: in a visitor's words for the two the
        # sampler knows, as written (and as text) for any other, no line for what is no name
        ({**old, "drawing": [{**record, "window_layout": "inside"}]},
         ["From the record of the run that drew this copy:", *recorded, inside]),
        ({**old, "drawing": [{**record, "window_layout": "touching"}]},
         ["From the record of the run that drew this copy:", *recorded, touching]),
        ({**old, "drawing": [{**record, "window_layout": "context"}]},
         ["From the record of the run that drew this copy:", *recorded, context]),
        ({**old, "drawing": [{**record, "window_layout": "<b>constructor</b>"}]},
         ["From the record of the run that drew this copy:", *recorded, "Windows: <b>constructor</b>"]),
        # a name every object has is still only a name: the page looks layouts up in a Map
        ({**old, "drawing": [{**record, "window_layout": "constructor"}]},
         ["From the record of the run that drew this copy:", *recorded, "Windows: constructor"]),
        ({**old, "drawing": [{**record, "window_layout": 7}]},
         ["From the record of the run that drew this copy:", *recorded]),
        # areas drawn in different runs, and one that left no record
        ({**old, "areas": ends, "drawing": [{**record, "areas": ["north"]},
                                           {"areas": ["south"], "run": "run8", "model": "Test-Model"}]},
         ["From the record of the run that drew this copy:", "Areas: North End", *recorded, "Areas: South End",
          "Run: run8", "Model: Test-Model", "For the other areas the drawing method was not recorded."]),
    ]
    with vs.serve(town) as base:
        for meta, want in cases:
            with visit(browser, f"{base}/viewer/about.html?area=testmap&v=old", map_json=meta) as (page, seen):
                assert method_lines(page) == want
                text = page.locator("main").inner_text()
                assert not parents_method_in(text) and seen.errors == []
        # the map page: where there is no note there is no badge for one
        for meta in (old, {k: v for k, v in old.items() if k != "note"}, {**old, "note": 7}, {**old, "note": "  "}):
            with visit(browser, f"{base}/viewer/index.html?area=testmap&v=old", map_json=meta) as (page, seen):
                vs.wait_for_map(page)
                assert page.locator("#note").is_hidden() and page.locator("#note").text_content() == ""
                assert seen.errors == []
        # a note written by hand is one line, cut at the builder's length
        long = {**old, "note": "a  note\nby hand " + "x" * 200}
        with visit(browser, f"{base}/viewer/index.html?area=testmap&v=old", map_json=long) as (page, seen):
            vs.wait_for_map(page)
            shown = page.locator("#note").text_content()
            assert shown.startswith("a note by hand xxx") and len(shown) == tiles.NOTE_MAX


def test_what_the_page_files_say_of_the_map_and_of_a_search():
    import html
    import re

    viewer = REPO_ROOT / "viewer"
    # R-prod-09: a link preview shows these, so they say what the finished map is
    for name in ("index.html", "about.html"):
        said = re.findall(r'<meta (?:name="description"|property="og:description") content="([^"]*)"',
                          (viewer / name).read_text())
        assert len(said) == 2 and all("AI-generated" in s and "Media Borough" in s for s in said), (name, said)
    about = (viewer / "about.html").read_text()
    # R-prod-12: the request names neither page nor site, but the script that answers runs in a frame, and
    # a frame can be told which site it stands in (viewer/geocode.js, at FRAME_DOC)
    answer = re.search(r'<span id="search-answer">(.*?)</span>', about).group(1)
    assert "in a sealed frame" in answer and "which site" in answer and "not which page" in answer
    assert "The request does not say which page or site it comes from." in about
    # R-prod-06: no word of how another map was drawn; the credit to that project stands where it stood
    assert not parents_method_in(html.unescape(about))
    author = re.search(r"Pixel Philly by (.+?) \(MIT", tiles.ORIGIN_CREDIT).group(1)
    assert "Pixel Philly" in about and author in about and "MIT licence" in about
    assert tiles.ORIGIN_CREDIT.replace('"', "") in (viewer / "mapfile.js").read_text().replace('"\n  + "', "")


# --- Media itself (needs the fetched borough boundary) ----------------------------------------------

needs_boundary = pytest.mark.skipif(not projection.CITY_LIMITS.exists(),
                                    reason="data/raw/city_limits.geojson has not been fetched")


@needs_boundary
def test_media_is_28_frames_on_an_8_by_5_union(tmp_path):
    cfg = projection.load_config("media_borough")
    manifest = json.loads((REPO_ROOT / "data" / "raw" / "MANIFEST.json").read_text())
    plan = tiles.plan_map([cfg], "media", "r1", stage="render", root=tmp_path, manifest=manifest)
    u, meta = plan["u"], plan["meta"]
    frames = [f for _, f in u["cells"].values()]
    assert len(frames) == 28
    assert (min(f.col for f in frames), max(f.col for f in frames)) == (2, 9)
    assert (min(f.row for f in frames), max(f.row for f in frames)) == (2, 6)
    assert (u["cols"], u["rows"]) == (8, 5) and (meta["width"], meta["height"]) == (8192, 5120)
    assert meta["lattice_origin_px"] == [-3072, -2048]
    assert u["cells"][(0, 0)][1].name == "frame_02_02"
    assert plan["sources"][(0, 0)] == tmp_path / "output" / "media_borough" / "renders" / "frame_02_02.png"
    assert meta["areas"] == [{"area": "media_borough", "label": cfg["label"], "cells": 28}]
    assert meta["fit"]["max_error_px"] < 0.01

    # The courthouse and State Street are on the map and inside the borough line;
    # a point across the line in the next township is on the tiles but outside it
    rings = meta["boundary"]["rings"]
    for lon, lat in ((-75.3917, 39.9197), (-75.3889, 39.9180)):
        x, y = lonlat_to_px(meta["fit"], lon, lat)
        assert 0 < x < meta["width"] and 0 < y < meta["height"]
        assert point_in_rings(rings, float(x), float(y))
    w, s, e, n = meta["fit"]["bounds_wgs84"]
    lon, lat = -75.4010, 39.9200                                  # west of the borough's western edge
    assert w <= lon <= e and s <= lat <= n
    assert not point_in_rings(rings, *map(float, lonlat_to_px(meta["fit"], lon, lat)))


@needs_boundary
def test_media_credits_come_from_the_real_manifest(tmp_path):
    cfg = projection.load_config("media_borough")
    manifest = json.loads((REPO_ROOT / "data" / "raw" / "MANIFEST.json").read_text())
    known = sorted(p.stem for p in (REPO_ROOT / "config").glob("*.json"))
    plan = tiles.plan_map([cfg], "media", "r1", stage="render", root=tmp_path, manifest=manifest, known_areas=known)
    meta = plan["meta"]
    credited = {manifest[k]["credit"] for k in plan["credit_files"] if manifest[k].get("credit")}
    assert set(meta["data_credits"]) == credited and len(credited) >= 5
    assert meta["data_credits"] == sorted(meta["data_credits"], key=str.casefold)
    assert tiles.OSM_CREDIT in meta["data_credits"]
    assert all(k.startswith("media_borough_") or "/media_borough" in k or k == "city_limits.geojson"
               for k in plan["credit_files"])
    assert "phil" not in meta["credits"].replace("Pixel Philly", "").lower()
    assert meta["credits"].endswith(tiles.ORIGIN_CREDIT)
