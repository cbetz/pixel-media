"""scripts/36_build_occlusion.py: the building-mask pyramid of one cut of the map.

The cut, its mask frames and the pyramid are all made under tmp_path: a
map.json on Media's lattice (tests/viewer_site.py) and 28 mask frames with a
known pattern. Nothing of output/ is read or written.

(tests/test_occlusion.py is the original project's test of the same script.
It reads output/media/overlays/v18 and FROZEN_v18.json, which this map never
has, so it is always skipped here.)"""

import importlib.util
import json

import numpy as np
import pytest
from PIL import Image

import viewer_site as vs
from pixelmedia import projection
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT

needs_boundary = pytest.mark.skipif(not projection.CITY_LIMITS.exists(),
                                    reason="the borough boundary is not on this machine (04l)")

_spec = importlib.util.spec_from_file_location("build_occlusion", REPO_ROOT / "scripts" / "36_build_occlusion.py")
occ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(occ)


def _lattice():
    """What tr.map_lattice gives for Media, made from the viewer tests' frame list, so that the
    tests need no borough line on disk (the real one clips the lattice to it)."""
    cells = {(c - vs.COL0, r - vs.ROW0): ("media_borough", projection.Frame(
        c, r, vs.RECT_ORIGIN[0] + c * vs.CELL, vs.RECT_ORIGIN[1] + r * vs.CELL, vs.CELL)) for c, r in vs.MEDIA_FRAMES}
    return {"cells": cells, "cols": vs.COLS, "rows": vs.ROWS, "counts": {"media_borough": len(cells)},
            "x0": vs.ORIGIN[0], "y0": vs.ORIGIN[1]}, vs.CELL


def _mask(col, row):
    """One mask frame: a white block whose place and size depend on the frame, a one-pixel
    white dot, and an antialiased edge (127 is not a building, 128 is)."""
    a = np.zeros((vs.CELL, vs.CELL), np.uint8)
    x, y = 100 + 60 * col, 80 + 90 * row
    a[y:y + 200 + 10 * col, x:x + 300] = 255
    a[y:y + 200 + 10 * col, x + 300] = 128
    a[y:y + 200 + 10 * col, x + 301] = 127
    a[900, 40 + col] = 255
    return a


@pytest.fixture
def cut(tmp_path, monkeypatch):
    """A root with one cut (t9) and its 28 mask frames."""
    monkeypatch.setattr(tr, "map_lattice", lambda meta: _lattice())
    tiles = tmp_path / "output" / "media" / "tiles" / "t9"
    tiles.mkdir(parents=True)
    (tiles / "map.json").write_text(json.dumps({
        "version": "t9", "width": vs.WIDTH, "height": vs.HEIGHT, "lattice_origin_px": list(vs.ORIGIN),
        "areas": [{"area": "media_borough", "label": "Media Borough, Pennsylvania", "cells": len(vs.MEDIA_FRAMES)}]}))
    masks = tmp_path / "output" / "media_borough" / "masks"
    masks.mkdir(parents=True)
    for c, r in vs.MEDIA_FRAMES:
        Image.fromarray(_mask(c, r)).convert("RGB").save(masks / f"frame_{c:02d}_{r:02d}.png")
    return tmp_path


def _files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def _level(out, level, width, height):
    """One level of the pyramid as a boolean array (True = white)."""
    got = np.zeros((height, width), bool)
    for ty in range(-(-height // 512)):
        for tx in range(-(-width // 512)):
            t = np.asarray(Image.open(out / "occlusion_files" / str(level) / f"{tx}_{ty}.png").convert("L")) > 127
            got[ty * 512:ty * 512 + t.shape[0], tx * 512:tx * 512 + t.shape[1]] = t
    return got


def _expected():
    want = np.zeros((vs.HEIGHT, vs.WIDTH), bool)
    for c, r in vs.MEDIA_FRAMES:
        x, y = (c - vs.COL0) * vs.CELL, (r - vs.ROW0) * vs.CELL
        want[y:y + vs.CELL, x:x + vs.CELL] = _mask(c, r) > 127
    return want


def test_pyramid_is_the_mask_frames_on_the_cuts_canvas(cut, capsys):
    occ.main(["--version", "t9", "--root", str(cut)])
    # Stored by the cut's version as map.json names it: no version of another map anywhere
    out = cut / "output" / "media" / "overlays" / "t9"
    assert [p.name for p in (cut / "output" / "media" / "overlays").iterdir()] == ["t9"]
    assert sorted(p.name for p in out.iterdir()) == ["occlusion.dzi", "occlusion.json", "occlusion_files"]
    info = json.loads((out / "occlusion.json").read_text())
    assert info["map_version"] == "t9" and info["levels"] == [11, 12, 13] and info["dzi"] == "occlusion.dzi"
    assert (info["tile_size"], info["width"], info["height"]) == (512, vs.WIDTH, vs.HEIGHT)
    assert info["masks"]["count"] == 28 and len(info["masks"]["sha256"]) == 64
    assert "v18" not in json.dumps(info)
    # Every tile of the three levels is there, also over the cells no frame covers: the viewer asks for
    # whatever is in view, and no request may fail. Lower levels and libvips's own notes are not kept
    names = sorted(p.relative_to(out / "occlusion_files").as_posix() for p in (out / "occlusion_files").rglob("*"))
    want = [str(lv) for lv in (11, 12, 13)]
    for lv, (cols, rows) in ((11, (4, 3)), (12, (8, 5)), (13, (16, 10))):
        want += [f"{lv}/{x}_{y}.png" for x in range(cols) for y in range(rows)]
    assert names == sorted(want) and len(want) == 3 + 212
    for p in (out / "occlusion_files" / "13").iterdir():
        assert Image.open(p).mode == "1" and Image.open(p).size == (512, 512)
    # Full size: each mask frame, cut at 50%, on its own cell; black where there is no frame
    full = _level(out, 13, vs.WIDTH, vs.HEIGHT)
    assert (full == _expected()).all()
    assert full.any() and not full[:vs.CELL, 6 * vs.CELL:].any()  # the bare corner (cells 6 and 7 of row 0)
    # Half size: white where all four pixels are white, black where all four are black
    half = _level(out, 12, vs.WIDTH // 2, vs.HEIGHT // 2)
    quads = _expected().reshape(vs.HEIGHT // 2, 2, vs.WIDTH // 2, 2).sum(axis=(1, 3))
    assert half[quads == 4].all() and not half[quads == 0].any()
    assert "levels [11, 12, 13], 212 tiles" in capsys.readouterr().out


def test_a_second_build_replaces_the_pyramid_and_gives_the_same_bytes(cut):
    occ.main(["--version", "t9", "--root", str(cut)])
    out = cut / "output" / "media" / "overlays" / "t9"
    first = _files(out)
    # A tile and a description left by an earlier build, and a neighbour that is not the pyramid's
    (out / "occlusion_files" / "13" / "99_99.png").write_bytes(b"old")
    (out / "occlusion.json").write_text("{}")
    (out / "trees").mkdir()
    (out / "trees" / "trees.json").write_text("{}")
    occ.main(["--version", "t9", "--root", str(cut)])  # the original refused: "already built"
    second = _files(out)
    assert second.pop("trees/trees.json") == b"{}"   # the tree mask's folder is not this script's to clear
    assert second == first
    # Another scene: one mask frame changes, and the pyramid and its note of the frames follow
    frame = cut / "output" / "media_borough" / "masks" / "frame_04_04.png"
    Image.fromarray(np.full((vs.CELL, vs.CELL), 255, np.uint8)).convert("RGB").save(frame)
    occ.main(["--version", "t9", "--root", str(cut)])
    third = _files(out)
    changed = sorted(name for name in first if third[name] != first[name])
    assert "occlusion.json" in changed and "occlusion_files/13/4_4.png" in changed and "occlusion.dzi" not in changed
    assert json.loads(third["occlusion.json"])["masks"]["sha256"] != json.loads(first["occlusion.json"])["masks"]["sha256"]
    # Cell (2, 2) of the canvas, and nothing outside it at full size
    assert all(name.startswith(("occlusion_files/11/", "occlusion_files/12/")) or name == "occlusion.json"
               or name in {f"occlusion_files/13/{x}_{y}.png" for x in (4, 5) for y in (4, 5)} for name in changed)


def test_dry_run_checks_and_writes_nothing(cut, capsys):
    occ.main(["--version", "t9", "--root", str(cut), "--dry-run"])
    assert "28 cells; masks missing: 0" in capsys.readouterr().out
    assert not (cut / "output" / "media" / "overlays").exists()


def test_missing_or_misshapen_masks_are_refused(cut):
    masks = cut / "output" / "media_borough" / "masks"
    (masks / "frame_04_04.png").rename(masks / "kept.png")
    with pytest.raises(SystemExit, match="missing masks.*frame_04_04"):
        occ.main(["--version", "t9", "--root", str(cut)])
    # A frame of another size would be padded and push the masks after it out of place
    Image.new("RGB", (512, 512)).save(masks / "frame_04_04.png")
    with pytest.raises(SystemExit, match="not 1024 x 1024 px.*frame_04_04"):
        occ.main(["--version", "t9", "--root", str(cut)])
    assert not (cut / "output" / "media" / "overlays").exists()


def test_the_cut_is_an_argument_and_must_exist(cut):
    with pytest.raises(SystemExit, match="tiles/v18/map.json is missing"):
        occ.main(["--version", "v18", "--root", str(cut)])
    with pytest.raises(SystemExit):  # no cut of another map is assumed
        occ.main(["--root", str(cut)])


def test_a_cut_of_another_lattice_is_refused(cut, monkeypatch):
    def changed(meta):
        raise ValueError("the areas' lattice is 9216 x 5120 px, but map version t9 is 8192 x 5120")

    monkeypatch.setattr(tr, "map_lattice", changed)
    with pytest.raises(SystemExit, match="9216 x 5120"):
        occ.main(["--version", "t9", "--root", str(cut)])
    assert not (cut / "output" / "media" / "overlays").exists()


@needs_boundary
def test_real_lattice_puts_each_mask_on_its_frame(cut, monkeypatch):
    # With the lattice the area's own config gives (not this file's stand-in): the same pyramid
    monkeypatch.undo()
    occ.main(["--version", "t9", "--root", str(cut)])
    out = cut / "output" / "media" / "overlays" / "t9"
    assert (_level(out, 13, vs.WIDTH, vs.HEIGHT) == _expected()).all()
