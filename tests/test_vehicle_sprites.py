"""scripts/37_vehicle_sprites.py: boxes drawn with the map's own camera."""

import importlib.util
import json
import math

import numpy as np
import pytest

from pixelmedia.projection import REPO_ROOT, IsoCamera, load_config

_spec = importlib.util.spec_from_file_location("sprites", REPO_ROOT / "scripts" / "37_vehicle_sprites.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

# The default area's camera: the one Media's frames are rendered with
CAM = IsoCamera.from_config(load_config("media_borough"))


@pytest.mark.parametrize("bearing", [0, 90, 202.5])
def test_sprite_points_where_the_camera_puts_that_compass_direction(bearing):
    _, _, angle, length = sp.draw_vehicle(CAM, "bus", bearing)
    b = math.radians(bearing)
    sx, sy = CAM.world_to_screen(math.sin(b), math.cos(b), 0.0)
    assert angle == pytest.approx(math.atan2(sy, sx), abs=1e-9)
    # 12.2 m bus, foreshortened by the 45° tilt but never longer than true size
    assert 12.2 / CAM.meters_per_pixel * 0.7 < length <= 12.2 / CAM.meters_per_pixel + 1e-6


def test_sheet_has_every_kind_and_heading():
    sheet, meta = sp.build(CAM)
    # No "el": the original project's fourth kind was the Market-Frankford El's car (decision D2)
    assert list(meta["kinds"]) == ["bus", "trolley", "rail"]
    assert sheet.width == sp.SHEET_WIDTH
    for kind in meta["kinds"].values():
        assert len(kind["sprites"]) == sp.HEADINGS
        for s in kind["sprites"]:
            cell = np.asarray(sheet.crop((s["x"], s["y"], s["x"] + s["w"], s["y"] + s["h"])))
            assert cell[..., 3].any()  # something was drawn
            assert 0 <= s["ax"] < s["w"] and 0 <= s["ay"] < s["h"]
            # The ground center is covered by the vehicle (it sits on its own footprint)
            assert cell[int(round(s["ay"])), int(round(s["ax"])), 3] > 0


def test_ground_matrix_is_the_camera():
    _, meta = sp.build(CAM)
    A = np.array(meta["ground_to_px"])
    for e, n in [(1, 0), (0, 1), (3.5, -2)]:
        sx, sy = CAM.world_to_screen(e, n, 0.0)
        assert A @ [e, n] == pytest.approx([sx, sy], abs=1e-9)
    assert meta["kinds"]["rail"]["trucks"] == [0.15, 0.85] and meta["kinds"]["rail"]["cars"] == 4
    # The matrix the viewer measures meters with (tests/test_transit_viewer.py holds the same numbers)
    assert A == pytest.approx(np.array([[2.00609301, -2.76115015], [-1.952428, -1.41852197]]), abs=1e-8)


def test_trolley_is_the_original_city_car_left_as_it_came():
    # Its size and colors are the original project's (15.2 x 2.6 x 3.4 m, cream, a blue and a red band).
    # The cars on Media's line are another model; nobody has looked its look up, so nothing was changed
    v = sp.VEHICLES["trolley"]
    assert v["size"] == (15.2, 2.6, 3.4) and v["cars"] == 1 and v["body"] == (232, 226, 206)
    assert [band[2] for band in v["bands"]] == [(34, 84, 160), (200, 16, 46)]


def test_main_uses_the_default_areas_camera_and_gives_the_same_files_twice(tmp_path, monkeypatch):
    asked = []
    real = sp.load_config
    monkeypatch.setattr(sp, "load_config", lambda *names: asked.append(names) or real(*names))
    sp.main(tmp_path / "a")
    sp.main(tmp_path / "b")
    # No area is named: the default one (PM_AREA, else Media Borough), not another city's
    assert asked == [(), ()]
    for name in ("sprites.png", "sprites.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    meta = json.loads((tmp_path / "a" / "sprites.json").read_text())
    assert meta["meters_per_pixel"] == 0.293 and len(meta["kinds"]["trolley"]["sprites"]) == 72
