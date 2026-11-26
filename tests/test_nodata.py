"""Bug (reported Oct. 21): on the New Jersey side of downtown the city's
aerial imagery ends; the scene builder filled those tiles with flat grey and
the model invented a scene there (a seaplane, a bridge, buildings and a large
cartoon person). Wherever there is no source imagery, the finished map must
show only the background, never generated content."""

import json

import numpy as np
import pytest
from PIL import Image

from pixelmedia.projection import area_dir, area_setup, load_config


def _imagery_on_this_machine(cfg) -> bool:
    """Is the area's imagery here: its manifest entry and its tile folder?
    (The logic itself is tested on made-up tiles in tests/test_imagery.py;
    the tests below look at real downloads.)"""
    from pixelmedia import imagery
    from pixelmedia.nodata import RAW

    manifest = RAW / "MANIFEST.json"
    listed = manifest.exists() and imagery.manifest_key(cfg) in json.loads(manifest.read_text())
    return listed and (RAW / "imagery" / imagery.service(cfg) / str(cfg["imagery_zoom"])).is_dir()


def test_missing_imagery_is_located():
    from pixelmedia.nodata import missing_tile_boxes

    cfg = load_config("downtown")
    if not _imagery_on_this_machine(cfg) or not _imagery_on_this_machine(load_config("oldcity")):
        pytest.skip("Philadelphia's imagery (downtown, oldcity) is not on this machine")
    assert len(missing_tile_boxes(cfg)) > 0  # downtown has 350 no-coverage tiles
    assert missing_tile_boxes(load_config("oldcity")) == []


def test_media_has_imagery_wherever_its_frames_look():
    from pixelmedia.nodata import missing_tile_boxes

    cfg = load_config("media_borough")
    if not _imagery_on_this_machine(cfg):
        pytest.skip("Media's imagery tiles are not on this machine (scripts/03_fetch_imagery.py)")
    # The four PEMA files cover the whole map: nothing for the repaint to clear
    assert missing_tile_boxes(cfg) == []


def test_no_generated_content_where_source_imagery_is_missing():
    from pixelmedia.nodata import BACKGROUND, NODATA_MARGIN_PX, nodata_geometry
    from pixelmedia.waterpaint import rasterize_view

    cfg = load_config("downtown")
    frame, cam, frames = area_setup(cfg)
    size = cfg["camera"]["frame_px"]
    out = area_dir(cfg, "postprocessed", "qwen_joint_light8", "water")
    if not out.exists():
        return  # pipeline outputs not on this machine
    x_origin = min(f.x0 - f.col * size for f in frames)
    y_origin = min(f.y0 - f.row * size for f in frames)
    geom = nodata_geometry(cfg, frame, cam, x_origin, y_origin)
    checked = 0
    for f in frames:
        mask = rasterize_view(geom, f.col * size, f.row * size, 1.0, size, size)
        if mask.sum() < 1000:
            continue
        img = np.asarray(Image.open(out / f"{f.name}.png").convert("RGB"))
        assert (img[mask] == np.array(BACKGROUND, np.uint8)).all(), f"generated content in {f.name}"
        checked += 1
    assert checked > 0, "no frame overlaps the missing imagery; test would be vacuous"
    assert NODATA_MARGIN_PX >= 8
