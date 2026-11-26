"""scripts/15b_first_look.py: the first look after a drawing must fail a frame
the model did not redraw, which the shift and the seams alone let through
(the first Media drawing), a frame that came back black or off its
neighbours, which the median over all borders lets through, and a frame file
that cannot be read; and must change nothing it reads.

The area is a made-up lattice of eight frames cut from one picture, so that
neighbouring frames continue each other as real ones do. test_qa.py builds the
pictures: a render with photo grain, its redraw, and the render handed back.
The redraw's fills are flat and in tones of their own, so a border shows here
at a smaller step than in a real drawing (3 levels come to 0.5 over the
renders' as 6 do in the first drawing), and a part left as the render shows
where it ends at a drawn neighbour.

That lattice has no frame with all eight neighbours, so the section "rim
against middle" cannot be made on it and says so. The section itself is run
on test_rim_gate.py's made-up town of 21 frames: it must name each fault at
the rim, stay quiet about a fault that is everywhere and say that it is
everywhere, and leave PASS, FAIL and the exit code alone.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image
from test_qa import handed_back, redraw_of, render_like
from test_rim_gate import (EVERYWHERE, FOUR, MIDDLE, OPEN_SIDES, RIM, TOWN, between, drawing_of, even, frames_mask,
                           gate, open_px, side_strip, strike)
from test_rim_gate import DRAWN as TOWN_TONES
from test_rim_gate import PARTS as TOWN_PARTS
from test_rim_gate import PX as TOWN_PX
from test_rim_gate import RENDER as TOWN_RENDER

from pixelmedia.projection import REPO_ROOT, Frame

SCRIPT = REPO_ROOT / "scripts" / "15b_first_look.py"
spec = importlib.util.spec_from_file_location("first_look", SCRIPT)
fl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fl)

SIZE = 160
# Three rows of three frames without the one at the lower right: 10 borders
CELLS = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2)]
# The frames are cut where no wall or road edge runs along a frame border. A
# seam ratio moves with what lies on its line, and these pictures' edges are
# upright where a real frame's are slanted
WHOLE, PARTS = render_like(3 * SIZE + 60, seed=6)
RENDER, DRAWN, BACK = (p[56 : 56 + 3 * SIZE, 28 : 28 + 3 * SIZE] for p in (WHOLE, redraw_of(PARTS), handed_back(WHOLE)))


def cut(picture, cell, size=SIZE):
    c, r = cell
    return picture[r * size : (r + 1) * size, c * size : (c + 1) * size].copy()


def name_of(cell):
    return f"frame_{cell[0]:02d}_{cell[1]:02d}"


@pytest.fixture
def area(tmp_path, monkeypatch):
    """The area under tmp_path as the render step and a collected run leave
    it, and the script pointed there. Returns (the area's output folder,
    write); write(cell, picture) replaces one drawn frame."""
    out = tmp_path / "output" / "t"
    for folder in (out / "renders", out / "redraws" / "run1"):
        folder.mkdir(parents=True)
    for cell in CELLS:
        Image.fromarray(cut(RENDER, cell)).save(out / "renders" / f"{name_of(cell)}.png")
        Image.fromarray(cut(DRAWN, cell)).save(out / "redraws" / "run1" / f"{name_of(cell)}.png")
    frames = [Frame(c, r, c * SIZE, r * SIZE, SIZE) for c, r in CELLS]
    monkeypatch.setattr(fl, "load_config", lambda *a: {"name": "t"})
    monkeypatch.setattr(fl, "area_setup", lambda cfg: (None, None, frames))
    monkeypatch.setattr(fl, "area_dir", lambda cfg, *parts: tmp_path.joinpath("output", cfg["name"], *parts))
    monkeypatch.setattr(fl, "REPO_ROOT", tmp_path)

    def write(cell, picture, folder="redraws/run1"):
        Image.fromarray(picture).save(out / folder / f"{name_of(cell)}.png")

    return out, write


def run(tmp_path, *more):
    """(exit code, report) of the script on run1, its files in tmp_path/look."""
    code = fl.main(["--name", "run1", "--out", str(tmp_path / "look"), *more])
    return code, json.loads((tmp_path / "look" / "first_look.json").read_text())


def above_the_rim_section(printed):
    """(the lines printed above the section "rim against middle", the section's lines) of the last run in
    `printed`. The table's verdict is the last line above; the "->" line after the section is neither."""
    lines = printed.rstrip().splitlines()
    assert lines[-1].startswith("-> ")
    first = max((i + 1 for i, line in enumerate(lines[:-1]) if line.startswith("-> ")), default=0)
    start = max(i for i, line in enumerate(lines) if line.startswith("rim against middle"))
    return lines[first:start], lines[start:-1]


def marked(line):
    """A row of the section: its value and its mark, as words."""
    return line[40:64].split()


# The section's lines: five of header, the zones, six rows, then the line for the cause (where still render is
# within), the control frames' own numbers and the word
HEADER = [
    "rim against middle: a reason to look, not a verdict. PASS or FAIL above and the exit code stand as they are. The "
    "limits were set on",
    "   Media's two paid drawings by the plain model. The one fault here that is a verdict, a frame that is copy, "
    "fails above.",
    "   Colour rules set on those two, to be looked at again for a drawing made with a style file: in the drawing, "
    "green (G over R and B by more than 25 levels),",
    "   dark (luma under 100), a small thing kept (30 levels off its ground) and still render (within 4 levels); in "
    "the render, and moved by the renders alone,",
    '   neutral gray (saturation under 0.08) and pale (luma over 165). The raw shares behind every ratio are in '
    'first_look.json ("shares").']
ZONES, ROWS = 5, slice(6, 12)
STILL, PALE, PALE_SIDES, LAWN, LAWN_SIDES, THINGS = range(6, 12)

NO_CONTROL_WHY = "no frame has all eight neighbours, so there are no control frames to hold the rim against"
NO_CONTROL = f"rim against middle: cannot be made ({NO_CONTROL_WHY})"


def state(folder):
    return {str(p.relative_to(folder)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def own_borders(row, count, name="frame_01_01"):
    """The reason a frame fails by its own borders, from its row of the report."""
    return (f"{name}: its {'one border shows' if count == 1 else f'{count} borders show'}: border by border the seam "
            f"ratio lies {row['seam_over']:.2f} above the renders' own at the median ({row['seam']:.2f} against "
            f"{row['seam_render']:.2f})")


def lifted(picture, levels):
    return np.clip(picture.astype(int) + levels, 0, 255).astype(np.uint8)


def test_a_drawing_redrawn_throughout_passes_and_nothing_it_read_is_changed(area, tmp_path, capsys):
    out, _ = area
    before = state(out)
    code, report = run(tmp_path)
    assert code == 0 and report["verdict"] == "PASS" and report["fails"] == [] and report["look"] == []
    assert report["frames_expected"] == report["frames_checked"] == report["shift_zero"] == report["copied_none"] == 8
    assert all(r["copied"] == 0.0 and r["shift"] == [0, 0] for r in report["frames"].values())
    # every border with the renders' own number beside the drawing's, and the verdict on the two together
    assert report["seams"]["borders"] == len(report["borders"]) == 10 and report["seams"]["judged"]
    assert abs(report["seams"]["over_render_median"]) < 0.15
    assert {n: r["open_sides"] for n, r in report["frames"].items()} == {
        "frame_00_00": "LU", "frame_01_00": "U", "frame_02_00": "RU", "frame_00_01": "L", "frame_01_01": "",
        "frame_02_01": "RD", "frame_00_02": "LD", "frame_01_02": "RD"}
    assert state(out) == before
    assert sorted(p.name for p in (tmp_path / "look").iterdir()) == ["first_look.json", "first_look_copied.png"]
    assert Image.open(tmp_path / "look" / "first_look_copied.png").size == (3 * 128, 3 * 128)
    printed = capsys.readouterr().out
    above, section = above_the_rim_section(printed)
    assert above[-1] == "PASS" and above[2:] == fl.table(report)
    assert "no result.json" in printed
    # the lattice of eight has no control frames: the section says that it cannot be made, and the report too
    assert section == [NO_CONTROL]
    assert report["rim_against_middle"] == {"made": False, "why": NO_CONTROL_WHY}


def test_a_frame_left_half_as_the_render_fails_though_shift_and_seams_pass(area, tmp_path, capsys):
    """The first Media drawing: frame_03_05 more than half render, shift
    (0, 0), no seam. (Here the half that is render ends hard at drawn
    neighbours, so this frame's own borders show too; the first drawing's
    copied frames did not show at theirs.)"""
    out, write = area
    half = cut(DRAWN, (1, 1))
    half[:, :80] = cut(BACK, (1, 1))[:, :80]
    write((1, 1), half)
    code, report = run(tmp_path)
    row = report["frames"]["frame_01_01"]
    assert code == 1 and report["verdict"] == "FAIL"
    assert report["fails"] == ["frame_01_01: 50.00% is still the render (within x 0..80, y 0..160)",
                               own_borders(row, 4)]
    assert row["copied"] == 0.5 and row["copied_box"] == [0, 0, 80, 160] and row["fail"] and not row["look"]
    # what the first look had before: every frame sits on its render, and the seams are the renders'
    assert row["shift"] == [0, 0] and report["shift_zero"] == 8
    assert report["seams"]["judged"] and report["seams"]["over_render_median"] < 0.15
    above, section = above_the_rim_section(capsys.readouterr().out)
    assert above[-1] == "FAIL: " + "; ".join(report["fails"]) and section == [NO_CONTROL]
    # the limits are the caller's: with half a frame allowed it passes, and the frame is named to look at
    code, report = run(tmp_path, "--max-copied", "0.5", "--max-frame-seam-over", "100")
    assert code == 0 and report["look"] == ["frame_01_01: 50.00% is still the render (within x 0..80, y 0..160)"]
    assert run(tmp_path, "--max-copied", "0.5")[1]["fails"] == [own_borders(row, 4)]


def test_a_missing_frame_another_size_and_a_frame_off_its_render_fail(area, tmp_path):
    out, write = area
    (out / "redraws" / "run1" / "frame_00_00.png").unlink()
    (out / "renders" / "frame_00_01.png").unlink()
    write((1, 0), cut(DRAWN, (1, 0))[:144, :144])
    write((2, 0), np.roll(cut(DRAWN, (2, 0)), 5, axis=1))
    code, report = run(tmp_path)
    assert code == 1
    # a frame off its place breaks every line that crosses its border: its one border left to judge shows too
    assert report["fails"] == ["frame_00_00: not drawn (no file)", "frame_00_01: its render is missing",
                               "frame_01_00: 144 x 144 px, its render 160 x 160",
                               "frame_02_00: sits (-5, 0) px off its render",
                               own_borders(report["frames"]["frame_02_00"], 1, "frame_02_00")]
    assert report["frames_checked"] == 5 and report["shift_zero"] == 4
    # 2 px off is within the limit, and 5 px with --max-shift 5
    write((2, 0), np.roll(cut(DRAWN, (2, 0)), 2, axis=1))
    assert [f for f in run(tmp_path)[1]["fails"] if "frame_02_00: sits" in f] == []
    write((2, 0), np.roll(cut(DRAWN, (2, 0)), 5, axis=1))
    assert [f for f in run(tmp_path, "--max-shift", "5")[1]["fails"] if "frame_02_00: sits" in f] == []


def test_frames_drawn_each_by_itself_fail_on_seams(area, tmp_path):
    out, write = area
    for i, cell in enumerate(CELLS):
        write(cell, np.clip(cut(DRAWN, cell).astype(int) + 14 * (i % 3) - 14, 0, 255).astype(np.uint8))
    code, report = run(tmp_path)
    seams = report["seams"]
    assert code == 1 and seams["over_render_median"] > 1.0
    whole = (f"seams: border by border the seam ratio lies {seams['over_render_median']:.2f} above the renders' own "
             f"at the median ({seams['drawing_median']:.2f} against {seams['render_median']:.2f})")
    # ... and frame by frame. The three columns are 14 levels apart: the middle one shows on both sides, the
    # right one has no frame beside it that does not show, and of the left one frame_00_01 does not show (two
    # of its three borders are with its own column), which lets the two beside it off
    by_frame = [f for f in report["fails"] if "borders show" in f]
    assert report["fails"] == [*by_frame, whole]
    assert [f.split(":")[0] for f in by_frame] == ["frame_01_00", "frame_01_01", "frame_01_02", "frame_02_00",
                                                   "frame_02_01"]
    assert report["look"] == [f"frame_00_0{r}: its borders show beside frame_01_0{r}, which fails, and not beside the "
                              "others" for r in (0, 2)]
    # each of the two limits is the caller's
    assert run(tmp_path, "--max-seam-over", "100")[1]["fails"] == by_frame
    assert run(tmp_path, "--max-frame-seam-over", "100")[1]["fails"] == [whole]
    assert run(tmp_path, "--max-seam-over", "100", "--max-frame-seam-over", "100")[0] == 0


def test_a_copy_that_slid_two_pixels_is_found_at_its_shift(area, tmp_path):
    """Two pixels off is within the shift's limit, and in place the grain no
    longer matches: without the shift this frame would pass as redrawn."""
    out, write = area
    slid = np.roll(cut(BACK, (1, 1)), 2, axis=1)
    write((1, 1), slid)
    assert fl.qa.copied_share(cut(RENDER, (1, 1)), slid) == 0.0
    code, report = run(tmp_path)
    row = report["frames"]["frame_01_01"]
    assert code == 1 and row["shift"] == [-2, 0] and row["copied_at_shift"] == [-2, 0] and row["copied"] > 0.85
    # (the render among drawn neighbours: its own borders show as well)
    assert "found at shift (-2, 0)" in report["fails"][0] and report["fails"][1:] == [own_borders(row, 4)]


def test_small_and_scattered_copy_is_named_to_look_at_and_passes(area, tmp_path):
    out, write = area
    # 4 x 4 blocks left as the render: the 4 in the middle make an area, 4 % of the frame
    patch = cut(DRAWN, (0, 1))
    patch[48:112, 48:112] = cut(BACK, (0, 1))[48:112, 48:112]
    write((0, 1), patch)
    # 6 lone blocks left as the render: no area, 6 % of the blocks
    dots, back = cut(DRAWN, (1, 0)), cut(BACK, (1, 0))
    for by, bx in ((1, 1), (1, 5), (4, 8), (5, 3), (8, 1), (8, 6)):
        block = (slice(by * 16, by * 16 + 16), slice(bx * 16, bx * 16 + 16))
        dots[block] = back[block]
    write((1, 0), dots)
    code, report = run(tmp_path)
    assert code == 0 and report["verdict"] == "PASS"
    assert report["look"] == ["frame_00_01: 4.00% is still the render (within x 64..96, y 64..96)",
                              "frame_01_00: 6.00% of its blocks are still the render, scattered"]
    assert report["frames"]["frame_00_01"]["copied_alone"] == 0.16 and report["frames"]["frame_01_00"]["copied"] == 0.0


def test_the_runs_own_record_says_which_frames_it_drew_and_where_the_report_goes(area, tmp_path, capsys):
    out, _ = area
    (out / "joint" / "run1").mkdir(parents=True)
    drew = ["frame_00_00", "frame_01_00"]
    (out / "joint" / "run1" / "result.json").write_text(json.dumps(
        {"decoded_frames": drew, "frames": 2, "windows": 9, "window_layout": "inside", "forwards": 72, "sigmas": [1, 0],
         "settings": {"steps": 8}, "prompt": "p"}))
    for cell in CELLS[2:]:  # a run beside a known band: the other frames are not its own
        (out / "redraws" / "run1" / f"{name_of(cell)}.png").unlink()
    assert fl.main(["--name", "run1"]) == 0
    report = json.loads((out / "joint" / "run1" / "first_look.json").read_text())
    assert sorted(report["frames"]) == drew and report["frames_expected"] == 2
    assert report["run_facts"] == {"frames": 2, "windows": 9, "window_layout": "inside", "forwards": 72,
                                   "settings": {"steps": 8}, "prompt": "p", "sigmas": 2}
    assert report["frames_dir"] == "output/t/redraws/run1" and report["area"] == "t" and report["run"] == "run1"
    assert (out / "joint" / "run1" / "first_look_copied.png").exists()
    assert "'window_layout': 'inside'" in capsys.readouterr().out
    # one border says too little for a verdict on seams: it is listed, and nothing fails on it
    assert report["seams"]["borders"] == 1 and not report["seams"]["judged"]
    assert report["look"] == ["seams: 1 border(s) are too few for a verdict (8 needed)"]
    # the open side of a frame is the lattice's, not the run's: frame_01_00 has frame_02_00 beside it
    assert report["frames"]["frame_01_00"]["open_sides"] == "U"


def test_few_borders_are_not_judged_as_a_whole_and_a_frame_with_one_border_on_that_one(area, tmp_path):
    out, write = area
    (out / "joint" / "run1").mkdir(parents=True)
    (out / "joint" / "run1" / "result.json").write_text(json.dumps({"decoded_frames": ["frame_00_00", "frame_01_00"]}))
    # a step over the limit for a whole drawing and within a frame's own: one border is no verdict on the whole
    write((1, 0), lifted(cut(DRAWN, (1, 0)), 2))
    code, report = run(tmp_path)
    assert code == 0 and 0.15 < report["seams"]["over_render_median"] <= 0.5 and report["fails"] == []
    assert report["look"] == ["seams: 1 border(s) are too few for a verdict (8 needed)"]
    # 30 levels: both frames fail on their one border, which cannot say which of the two is off
    write((1, 0), lifted(cut(DRAWN, (1, 0)), 30))
    code, report = run(tmp_path)
    rows = report["frames"]
    assert code == 1 and report["seams"]["over_render_median"] > 1.0 and not report["seams"]["judged"]
    assert report["fails"] == [own_borders(rows["frame_00_00"], 1, "frame_00_00"),
                               own_borders(rows["frame_01_00"], 1, "frame_01_00")]
    assert rows["frame_00_00"]["seam_over"] == rows["frame_01_00"]["seam_over"] == report["seams"]["over_render_median"]
    assert run(tmp_path, "--max-frame-seam-over", "100")[0] == 0


def test_a_frame_that_came_back_black_or_in_one_colour_fails_outright(area, tmp_path, capsys):
    """A decode that failed. Black registers at (0, 0) with nothing copied,
    and one frame's four borders do not move the median of all of them."""
    out, write = area
    as_drawn = run(tmp_path)[1]
    spread = np.asarray(Image.fromarray(cut(RENDER, (1, 1))).convert("L"), float).std()
    why = f"without content: its tones spread over 0.0 levels, its render's over {spread:.1f}"
    for picture in (np.zeros((SIZE, SIZE, 3), np.uint8), np.full((SIZE, SIZE, 3), 128, np.uint8)):
        write((1, 1), picture)
        code, report = run(tmp_path)
        assert code == 1 and report["fails"] == ["frame_01_01: " + why]
        # no numbers for it, and its neighbours are judged without it, as beside a frame that is not there
        assert report["frames"]["frame_01_01"] == {"open_sides": "", "fail": [why], "look": []}
        assert report["frames_checked"] == 7 and report["seams"]["borders"] == 6
        assert all(b in as_drawn["borders"] for b in report["borders"])
        assert report["look"] == ["seams: 6 border(s) are too few for a verdict (8 needed)"]
        assert (report["limits"]["flat_below"], report["limits"]["flat_render_min"]) == (0.25, 10.0)
    printed = capsys.readouterr().out
    assert f"frame_01_01  -     FAIL {why}" in printed
    above, section = above_the_rim_section(printed)
    assert above[-1] == "FAIL: frame_01_01: " + why
    assert section == ["rim against middle: cannot be made (1 of 8 frames has no picture to measure (frame_01_01: see "
                       "the table))"]
    assert Image.open(tmp_path / "look" / "first_look_copied.png").size == (3 * 128, 3 * 128)


def test_a_frame_is_without_content_by_its_tones_against_its_renders():
    render = cut(RENDER, (1, 1))
    grey = float(np.asarray(Image.fromarray(render).convert("L"), float).mean())

    def faded(share):
        return np.clip(np.rint(grey + share * (render.astype(float) - grey)), 0, 255).astype(np.uint8)

    assert fl.without_content(cut(DRAWN, (1, 1)), render) is None and fl.without_content(render, render) is None
    # a quarter of the render's spread is the limit
    assert fl.without_content(faded(0.3), render) is None
    assert fl.without_content(faded(0.2), render).startswith("without content: its tones spread over ")
    # a render with little on it (open water): a frame in one colour can be right there
    water = np.random.default_rng(0).integers(96, 104, (SIZE, SIZE, 3)).astype(np.uint8)
    assert fl.without_content(np.full((SIZE, SIZE, 3), 100, np.uint8), water) is None


def test_a_frame_off_its_neighbours_fails_on_its_own_borders(area, tmp_path):
    """A frame decoded by itself or from another run, 14 levels brighter: on
    its render, nothing copied, and four borders of ten leave the median of
    all of them where it was."""
    out, write = area
    as_drawn = run(tmp_path)[1]["frames"]["frame_01_01"]
    write((1, 1), lifted(cut(DRAWN, (1, 1)), 14))
    code, report = run(tmp_path)
    row = report["frames"]["frame_01_01"]
    assert code == 1 and report["fails"] == [own_borders(row, 4)]
    assert row["seam_over"] > 1.0 and row["shift"] == [0, 0] and row["copied"] == 0.0
    # the table's two columns: the drawing's borders moved, the renders' on the same lines did not
    assert row["seam"] > as_drawn["seam"] + 1.0 and row["seam_render"] == as_drawn["seam_render"] < row["seam"] - 1.0
    assert report["seams"]["judged"] and report["seams"]["over_render_median"] < 0.15
    assert report["seams"]["frame_furthest_over_its_renders"] == {"frame": "frame_01_01", "over": row["seam_over"],
                                                                  "borders": 4}
    assert report["limits"]["max_frame_seam_over_render"] == 0.5
    # the two frames beside it that have one other border are not failed with it, and say why they look so
    assert report["look"] == [f"{name}: its borders show beside frame_01_01, which fails, and not beside the others"
                              for name in ("frame_01_02", "frame_02_01")]
    assert all(report["frames"][name]["seam_over"] > 0.5 for name in ("frame_01_02", "frame_02_01"))
    # the limit is the caller's
    code, report = run(tmp_path, "--max-frame-seam-over", "100")
    assert code == 0 and report["look"] == [] and report["limits"]["max_frame_seam_over_render"] == 100
    # a frame at the corner of the map, with two borders
    write((1, 1), cut(DRAWN, (1, 1)))
    write((0, 0), lifted(cut(DRAWN, (0, 0)), 14))
    code, report = run(tmp_path)
    assert code == 1 and report["fails"] == [own_borders(report["frames"]["frame_00_00"], 2, "frame_00_00")]
    assert report["look"] == []


def test_two_frames_off_and_the_frames_beside_both(area, tmp_path):
    out, write = area
    for cell in ((1, 0), (0, 1)):
        write(cell, lifted(cut(DRAWN, cell), 14))
    code, report = run(tmp_path)
    rows = report["frames"]
    # frame_00_00 in the corner has its two borders with the two, and nothing else to be judged by: it fails too
    assert code == 1 and report["fails"][:3] == [own_borders(rows[name], count, name) for name, count in (
        ("frame_00_00", 2), ("frame_00_01", 3), ("frame_01_00", 3))]
    # six of the ten borders show, which is the whole drawing's verdict as well
    assert len(report["fails"]) == 4 and report["fails"][3].startswith("seams: border by border")
    # frame_01_01 between them has two more borders, which do not show
    assert report["look"] == [
        "frame_00_02: its borders show beside frame_00_01, which fails, and not beside the others",
        "frame_01_01: its borders show beside frame_00_01 and frame_01_00, which fail, and not beside the others",
        "frame_02_00: its borders show beside frame_01_00, which fails, and not beside the others"]


def test_a_border_that_shows_is_laid_to_the_frame_that_is_off():
    quiet, loud = 0.02, 1.5
    # b is off: a has that one border and fails on it; c and d have a second one that does not show
    over = {"a": {"b": loud}, "b": {"a": loud, "c": loud, "d": loud}, "c": {"b": loud, "e": quiet},
            "d": {"b": loud, "e": quiet}, "e": {"c": quiet, "d": quiet, "f": quiet}, "f": {"e": quiet}}
    assert fl.off_their_neighbours(over, 0.5) == ({"a", "b"}, {"c": ["b"], "d": ["b"]})
    # one border that shows between two frames whose other borders do not: neither is off beside the rest,
    # so neither explains the other, and both fail
    over = {"a": {"b": loud, "c": quiet}, "b": {"a": loud, "d": quiet}, "c": {"a": quiet}, "d": {"b": quiet}}
    assert fl.off_their_neighbours(over, 0.5) == ({"a", "b"}, {})
    # m between two frames that are off: two of its four borders show, which is over the limit at the median
    over = {"a": {"m": loud, "p": loud}, "b": {"m": loud, "q": loud},
            "m": {"a": loud, "b": loud, "p": quiet, "q": quiet}, "p": {"a": loud, "m": quiet, "r": quiet},
            "q": {"b": loud, "m": quiet, "r": quiet}, "r": {"p": quiet, "q": quiet}}
    assert fl.off_their_neighbours(over, 0.5) == ({"a", "b"}, {"m": ["a", "b"]})
    # at the limit a frame passes, and nothing shows where no border lies over it
    assert fl.off_their_neighbours({"a": {"b": 0.5}, "b": {"a": 0.5}}, 0.5) == (set(), {})
    assert fl.off_their_neighbours({"a": {"b": 0.501}, "b": {"a": 0.501}}, 0.5) == ({"a", "b"}, {})
    assert fl.off_their_neighbours({}, 0.5) == (set(), {})


def test_a_frame_file_cut_short_or_empty_fails_that_frame_and_the_others_are_judged(area, tmp_path, capsys):
    """A download that broke off. The script used to end in Pillow's
    traceback, which does not name the frame, with no table and no report."""
    out, write = area
    whole = (out / "redraws" / "run1" / "frame_01_01.png").read_bytes()
    (out / "redraws" / "run1" / "frame_01_01.png").write_bytes(whole[: len(whole) // 2])
    (out / "redraws" / "run1" / "frame_00_00.png").write_bytes(b"")
    (out / "renders" / "frame_02_00.png").write_bytes(b"no picture")
    code, report = run(tmp_path)
    assert code == 1 and report["verdict"] == "FAIL"
    assert report["fails"] == ["frame_00_00: cannot be read", "frame_01_01: cannot be read",
                               "frame_02_00: its render cannot be read"]
    assert report["frames_checked"] == 5 and report["frames_expected"] == 8 and report["shift_zero"] == 5
    assert report["frames"]["frame_01_01"] == {"open_sides": "", "fail": ["cannot be read"], "look": []}
    assert all(r["copied"] == 0.0 for n, r in report["frames"].items() if not r["fail"])
    printed = capsys.readouterr().out
    assert "frame_01_01  -     FAIL cannot be read" in printed
    above, section = above_the_rim_section(printed)
    assert above[-1] == "FAIL: " + "; ".join(report["fails"])
    assert section == ["rim against middle: cannot be made (3 of 8 frames have no picture to measure (frame_00_00, "
                       "frame_01_01, frame_02_00: see the table))"]
    assert (tmp_path / "look" / "first_look_copied.png").exists()
    # drawing and render both: each is named
    (out / "renders" / "frame_01_01.png").write_bytes(whole[:100])
    assert run(tmp_path)[1]["frames"]["frame_01_01"]["fail"] == ["cannot be read", "its render cannot be read"]


def test_just_over_a_limit_fails(area, tmp_path):
    """6 % copied for the limit of 5 %, 3 px off for the limit of 2."""
    out, write = area
    # a strip at the open side of a frame at the rim, where the first drawing's copied areas lay: 16 blocks,
    # the 6 at the frame's edge with enough of them around
    strip = cut(DRAWN, (0, 0))
    strip[:128, :32] = cut(BACK, (0, 0))[:128, :32]
    write((0, 0), strip)
    code, report = run(tmp_path)
    row = report["frames"]["frame_00_00"]
    assert row["copied"] == 0.06 and row["copied_alone"] == 0.16
    # ... and the copy check alone sees it: the frame sits on its render, and no border shows
    assert code == 1 and report["fails"] == ["frame_00_00: 6.00% is still the render (within x 0..16, y 0..96)"]
    assert row["shift"] == [0, 0] and report["look"] == []
    write((0, 0), cut(DRAWN, (0, 0)))
    write((2, 0), np.roll(cut(DRAWN, (2, 0)), 3, axis=1))
    code, report = run(tmp_path)
    assert code == 1 and report["frames"]["frame_02_00"]["shift"] == [-3, 0]
    assert report["fails"][0] == "frame_02_00: sits (-3, 0) px off its render"
    assert all(f.startswith("frame_02_00: ") for f in report["fails"])


def test_other_frames_of_the_run_and_other_renders(area, tmp_path):
    out, write = area
    for folder in (out / "postprocessed" / "run1" / "water", out / "renders_v1"):
        folder.mkdir(parents=True)
    for cell in CELLS:
        write(cell, cut(BACK, cell), "postprocessed/run1/water")
        write(cell, cut(RENDER, cell), "renders_v1")
    code, report = run(tmp_path, "--frames", str(out / "postprocessed" / "run1" / "water"), "--renders", "renders_v1")
    assert code == 1 and report["copied_mean"] == 1.0
    assert sum("100.00% is still the render" in f for f in report["fails"]) == 8
    assert report["frames_dir"] == "output/t/postprocessed/run1/water"
    assert report["renders_dir"] == "output/t/renders_v1"


@pytest.mark.parametrize("case, message", [("started", "started but not collected"), ("stranger", "not on t's lattice"),
                                           ("no folder", "is not a folder")])
def test_what_cannot_be_checked_is_an_error_and_no_verdict(area, tmp_path, capsys, case, message):
    out, _ = area
    (out / "joint" / "run1").mkdir(parents=True)
    if case == "started":
        (out / "joint" / "run1" / "call.json").write_text("{}")
    elif case == "stranger":
        (out / "joint" / "run1" / "result.json").write_text(json.dumps({"decoded_frames": ["frame_09_09"]}))
    name = "run2" if case == "no folder" else "run1"
    with pytest.raises(SystemExit) as stop:
        fl.main(["--name", name, "--out", str(tmp_path / "look")])
    assert stop.value.code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "look").exists()


# The section "rim against middle", on test_rim_gate.py's town


@pytest.fixture
def town(tmp_path, monkeypatch):
    """The made-up town as an area under tmp_path, and the script pointed
    there. Returns (the area's output folder, draw); draw(**faults) writes
    the town's drawing with those faults as the run "run1"."""
    out = tmp_path / "output" / "town"
    for folder in (out / "renders", out / "redraws" / "run1"):
        folder.mkdir(parents=True)
    for cell in TOWN:
        Image.fromarray(cut(TOWN_RENDER, cell, TOWN_PX)).save(out / "renders" / f"{name_of(cell)}.png")
    frames = [Frame(c, r, c * TOWN_PX, r * TOWN_PX, TOWN_PX) for c, r in TOWN]
    monkeypatch.setattr(fl, "load_config", lambda *a: {"name": "town"})
    monkeypatch.setattr(fl, "area_setup", lambda cfg: (None, None, frames))
    monkeypatch.setattr(fl, "area_dir", lambda cfg, *parts: tmp_path.joinpath("output", cfg["name"], *parts))
    monkeypatch.setattr(fl, "REPO_ROOT", tmp_path)

    def draw(folder="redraws/run1", change=None, **faults):
        drawing = drawing_of(TOWN_RENDER, TOWN_PARTS, **faults)
        if change:
            drawing = change(drawing)
        (out / folder).mkdir(parents=True, exist_ok=True)
        for cell in TOWN:
            Image.fromarray(cut(drawing, cell, TOWN_PX)).save(out / folder / f"{name_of(cell)}.png")

    return out, draw


CONTROL_LINE = ("  the control frames' own numbers: lawn on pavement 4.28% (4.0% to 4.6% in the paid drawings), pale "
                "drawn dark 1.43% (1.0% to 1.6%), small things kept 0.75 (0.68 to 0.78): as in the paid drawings, so "
                "the comparison with them is fair")


def test_the_rim_section_follows_the_table_and_is_no_part_of_the_verdict(town, tmp_path, capsys):
    out, draw = town
    draw()
    before = state(out)
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    # the table as it has always been printed, its verdict last, and what it says of a sound drawing
    assert code == 0 and report["verdict"] == "PASS" and report["fails"] == [] and report["look"] == []
    assert above[2:] == fl.table(report) and above[-1] == "PASS"
    assert report["frames_checked"] == report["shift_zero"] == report["copied_none"] == 21
    # the section: its header, the zones, six rows, the cause, the control frames, the word. The header names the
    # colour rules that were set on the plain model's drawings, for a drawing made with a style file
    assert section[:5] == HEADER
    assert section[ZONES] == ("  5 control frames, with all eight neighbours (01_02 02_01 02_02 02_03 03_02), against "
                              "the other 16: rim within 96 px of a cell without a frame, band 192 to 256 px, inner "
                              "from 192 px")
    assert [line[:40].rstrip() for line in section[ROWS]] == [
        "  still render in the rim", "  pale drawn dark in the rim", "    open sides over 4.0%",
        "  lawn on pavement, rim over band", "    open sides 0.25 over control strips",
        "  small things kept, rim over inner"]
    assert [marked(line) for line in section[ROWS]] == [["0.0%", "within"], ["1.5%", "within"],
                                                        ["0", "of", "18", "within"], ["1.01", "within"],
                                                        ["0", "of", "20", "within"], ["1.00", "within"]]
    assert section[STILL].endswith("at most 1.0%; control frames 0.0%")
    # the pale row says how many times the control frames' share the rim's is, whatever the mark
    assert section[PALE].endswith("at most 4.5%; inner 1.4%, control frames 1.4%; the rim is 1.0 times the control "
                                  "frames'")
    assert section[PALE_SIDES].endswith("at most 4")
    assert section[LAWN].endswith("at most 1.15; against the control frames: rim 1.01 (4.3% of its gray drawn green, "
                                  "4.3% expected), band 0.99; outermost 16 px over the next 48 px 1.03")
    assert section[LAWN_SIDES].endswith("at most 3 that lie 0.25 or more above 1.09, the highest of the control "
                                        "frames' 20 own strips (0 lie above it at all; under 0.25 apart says nothing)")
    assert section[THINGS].endswith("at least 0.85; rim 0.75 of 270, inner 0.75 of 124, control frames 0.75 of 128")
    assert section[12] == ("  for the cause, in a drawing whose windows do not end on the rim: lawn on pavement in the "
                           "rim is 1.01 of what the control frames do (at most 1.15: those windows made the second "
                           "drawing's lawn; 1.35 or more: they did not)")
    assert section[13] == CONTROL_LINE
    assert section[14:] == ["  QUIET: by these numbers the rim reads the ground as the middle does"]
    # the numbers in the report, under one key; all else as look() alone gives it
    rim = report.pop("rim_against_middle")
    assert rim["made"] is True and rim["word"] == "QUIET" and rim["look"] == [] and rim["control"]["outside"] == []
    assert rim["frames"] == 21 and len(rim["control_frames"]) == 5 and rim["frame_px"] == 256
    # ... with the raw shares behind every ratio and the colour rules they were counted by, for a reader who would
    # judge a drawing made with a style file without the limits
    assert set(rim["shares"]) == {"still_render", "pale_drawn_dark", "lawn_on_pavement", "small_things_kept"}
    lawn = rim["shares"]["lawn_on_pavement"]
    assert rim["lawn_on_pavement"]["rim_over_band"] == (lawn["rim"]["against_control"]
                                                        / lawn["band"]["against_control"])
    assert lawn["rim"]["share"] == lawn["rim"]["drawn_green_px"] / lawn["rim"]["gray_px"]
    assert len(lawn["control_strips"]) == 20 and len(lawn["kinds"]) == 15
    assert rim["colour_rules"]["read_in_the_drawing"] == {"green_over": 25, "dark_luma": 100, "thing_kept_levels": 30,
                                                          "still_levels": 4.0}
    assert sorted(rim["colour_rules"]["read_in_the_render"]) == ["gray_luma", "gray_red_blue", "gray_saturation",
                                                                 "pale_luma", "pale_saturation"]
    alone, _ = fl.look(sorted(report["frames"]), {name_of(c): c for c in TOWN}, out / "redraws" / "run1",
                       out / "renders")
    assert {k: report[k] for k in alone} == json.loads(json.dumps(alone))
    assert sorted(set(report) - set(alone)) == ["area", "frames_dir", "renders_dir", "run"]
    assert state(out) == before


@pytest.mark.parametrize("fault, word", [
    ("green", "  LOOK: lawn on pavement (5.28 and 20 sides)"),
    ("dark", "  LOOK: pale drawn dark (48.5% and 14 sides)"),
    ("gone", "  LOOK: small things kept (0.33)")])
def test_a_fault_at_the_rim_says_look_and_leaves_pass_and_the_exit_code_alone(town, tmp_path, capsys, fault, word):
    out, draw = town
    draw(**{fault: RIM})
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    # the first look's own checks see nothing of it: redrawn throughout, on its render, no border shows
    assert code == 0 and report["verdict"] == "PASS" and report["fails"] == [] and above[-1] == "PASS"
    assert section[-1] == word and section[13] == CONTROL_LINE
    rim = report["rim_against_middle"]
    key = {"green": "lawn_on_pavement", "dark": "pale_drawn_dark", "gone": "small_things_kept"}[fault]
    assert rim["word"] == "LOOK" and rim["look"] == [key] and rim["control"]["outside"] == []
    rows = {"green": (LAWN, LAWN_SIDES), "dark": (PALE, PALE_SIDES), "gone": (THINGS,)}[fault]
    assert [i for i, line in enumerate(section[ROWS], ROWS.start) if marked(line)[-1] != "within"] == list(rows)
    # the raised sides are named with their numbers, the furthest first
    if fault == "dark":
        assert section[PALE_SIDES].endswith(
            "at most 4 (above and below 8 of 8, left and right 6 of 10): 03_04 R 100.0%, 03_04 D 100.0%, 04_03 R "
            "80.4%, 01_00 U 67.1%, 01_04 L 63.7%, 01_00 L 60.6%, 04_01 R 52.4%, 04_02 R 51.0%, 02_00 U 48.7%, 04_01 U "
            "46.4%, 02_04 D 39.8%, 01_04 D 38.4%, 04_03 D 38.4%, 00_03 D 38.3%")
        # 34 times the control frames' share, where the everywhere case below has 0.9 times
        assert section[PALE].endswith("; inner 1.4%, control frames 1.4%; the rim is 33.9 times the control frames'")
    if fault == "green":
        assert (" own strips (20 lie above it at all; under 0.25 apart says nothing) (above and below 10 of 10, left "
                "and right 10 of 10): 0") in section[LAWN_SIDES]
        # all twenty, each by name
        assert section[LAWN_SIDES].split("): ")[1].count(", ") == 19 and "04_01 R" in section[LAWN_SIDES]


def test_the_same_faults_everywhere_are_quiet_for_the_rim_and_said_to_be_everywhere(town, tmp_path, capsys):
    out, draw = town
    draw(green=EVERYWHERE, dark=EVERYWHERE, gone=EVERYWHERE)
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    assert code == 0 and above[-1] == "PASS"
    rim = report["rim_against_middle"]
    assert rim["word"] == "QUIET" and rim["control"]["outside"] == ["lawn_on_pavement", "pale_drawn_dark",
                                                                    "small_things_kept"]
    assert section[-1] == ("  QUIET: by these numbers the rim reads the ground as the middle does. The middle itself "
                           "is not as in the paid drawings (lawn on pavement, pale drawn dark, small things kept): a "
                           "fault that is everywhere is not seen by this comparison")
    assert section[13] == (
        "  the control frames' own numbers: lawn on pavement 23.39% (4.0% to 4.6% in the paid drawings), pale drawn "
        "dark 52.30% (1.0% to 1.6%), small things kept 0.25 (0.68 to 0.78): NOT as in the paid drawings in lawn on "
        "pavement, pale drawn dark, small things kept. The two ratios still hold this drawing's rim against its own "
        "middle; the limits that are shares (still render, pale drawn dark) and the colour bounds (green by 25 levels, "
        "dark under luma 100, neutral gray by saturation) were set on the plain model and are to be looked at again")
    # half the pale roofs are dark at the rim and in the middle alike: the rim is held against the middle, and
    # the row says that the rim is 0.9 times the middle
    assert marked(section[PALE]) == ["48.5%", "within"]
    assert section[PALE].endswith("at most 2.8 times the control frames' own 52.3%, which is over the limit of 4.5% "
                                  "and takes its place; inner 49.9%, control frames 52.3%; the rim is 0.9 times the "
                                  "control frames'")
    assert section[PALE_SIDES] == ("    open sides over 100.0%                0 of 18  within       at most 4; a side "
                                   "counts from 2.5 times the control frames' own share, not from 4.0%")
    assert [marked(line)[-1] for line in section[ROWS]] == ["within"] * 6


def test_a_rim_left_as_the_render_fails_by_the_copy_check_and_the_section_only_names_it(town, tmp_path, capsys):
    """The one fault of the four that is a verdict, and it is the table's: with
    the copy check's limit lifted the run passes, and the section says what
    it said."""
    out, draw = town
    draw(still=RIM, dark=RIM)
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    assert code == 1 and report["verdict"] == "FAIL" and above[-1].startswith("FAIL: frame_00_01: 68.75% is still the")
    assert len(report["fails"]) == 16 and all("is still the render" in f for f in report["fails"])
    word = ("  LOOK: still render in the rim 95.9%. A rim held near the render passes the other three numbers, so they "
            "say nothing here")
    assert section[-1] == word and report["rim_against_middle"]["look"] == ["still_render"]
    assert marked(section[STILL]) == ["95.9%", "over"]
    # no line for the cause: a rim held near the render lies under its first mark (the rim's gray has none of
    # the drawing's green) and would read as "those windows made the lawn", which it does not say
    assert report["rim_against_middle"]["lawn_on_pavement"]["rim_against_control"] < 1.15
    assert not any("for the cause" in line for line in section) and len(section) == 14
    code, report = run(tmp_path, "--max-copied", "1")
    assert code == 0 and report["verdict"] == "PASS"
    assert above_the_rim_section(capsys.readouterr().out)[1][-1] == word


def test_the_rim_section_is_made_of_the_frames_the_table_is_made_of(town, tmp_path, capsys):
    out, draw = town
    draw()
    draw("postprocessed/run1/water", gone=RIM)
    code, report = run(tmp_path, "--frames", str(out / "postprocessed" / "run1" / "water"))
    assert code == 0 and report["frames_dir"] == "output/town/postprocessed/run1/water"
    assert above_the_rim_section(capsys.readouterr().out)[1][-1] == "  LOOK: small things kept (0.33)"
    assert run(tmp_path)[1]["rim_against_middle"]["word"] == "QUIET"


@pytest.mark.parametrize("case, why", [
    ("some frames", "the run drew 20 of the lattice's 21 frames, and the zones are the whole lattice's"),
    ("a frame not there", "1 of 21 frames has no picture to measure (frame_02_02: see the table)"),
    ("four not there", "4 of 21 frames have no picture to measure (frame_00_01, frame_00_02, frame_00_03 ...: see the "
     "table)"),
    ("another size", "1 of 21 frames has no picture to measure (frame_02_02: see the table)")])
def test_where_the_rim_cannot_be_held_against_the_middle_the_section_says_why(town, tmp_path, capsys, case, why):
    out, draw = town
    draw()
    gone = {"some frames": ["frame_04_03"], "a frame not there": ["frame_02_02"],
            "four not there": ["frame_00_01", "frame_00_02", "frame_00_03", "frame_01_00"], "another size": []}[case]
    for name in gone:
        (out / "redraws" / "run1" / f"{name}.png").unlink()
    if case == "some frames":  # a run beside a known band: its record names the frames it drew
        (out / "joint" / "run1").mkdir(parents=True)
        (out / "joint" / "run1" / "result.json").write_text(json.dumps(
            {"decoded_frames": sorted({name_of(cell) for cell in TOWN} - set(gone))}))
    if case == "another size":
        Image.fromarray(cut(drawing_of(TOWN_RENDER, TOWN_PARTS), (2, 2), TOWN_PX)[:240, :240]).save(
            out / "redraws" / "run1" / "frame_02_02.png")
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    assert section == [f"rim against middle: cannot be made ({why})"]
    assert report["rim_against_middle"] == {"made": False, "why": why}
    # the verdict is the table's, with the section or without
    assert code == (0 if case == "some frames" else 1) and above[-1] == ("PASS" if code == 0 else "FAIL: " + "; ".join(
        report["fails"]))
    assert len(report["fails"]) == (0 if case == "some frames" else len(gone) or 1)


def test_a_fault_in_the_rim_section_leaves_the_first_look_standing(town, tmp_path, capsys, monkeypatch):
    """The section comes after the verdict: whatever goes wrong in it, the
    table's exit code and its two files are what they would have been."""
    out, draw = town
    draw()

    def broken(cells, counts):
        raise ZeroDivisionError("float division by zero")

    monkeypatch.setattr(fl.rim_gate, "rim_against_middle", broken)
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    assert code == 0 and report["verdict"] == "PASS" and above[-1] == "PASS"
    why = "it failed with ZeroDivisionError: float division by zero"
    assert section == [f"rim against middle: cannot be made ({why})"]
    assert report["rim_against_middle"] == {"made": False, "why": why}
    assert (tmp_path / "look" / "first_look_copied.png").exists()


@pytest.mark.parametrize("failing", [False, True], ids=["a drawing that passes", "a drawing that fails"])
def test_a_fault_in_the_printing_of_the_rim_section_leaves_the_first_look_standing(town, tmp_path, capsys, monkeypatch,
                                                                                   failing):
    """The numbers are made and their printing falls over: the script used
    to end in a traceback after the table's verdict, with neither file
    written. Now the section is one line that says so, and the verdict, the
    exit code and the two files are what they are without the fault."""
    out, draw = town
    draw(**({"still": RIM} if failing else {}))
    code_as_is, as_is = run(tmp_path)
    for name in ("first_look.json", "first_look_copied.png"):
        (tmp_path / "look" / name).unlink()
    capsys.readouterr()

    def broken(rim):
        raise RuntimeError("a number the printing expects\n   and the module did not give")

    monkeypatch.setattr(fl, "rim_lines", broken)
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    assert code == code_as_is == (1 if failing else 0)
    assert report["verdict"] == ("FAIL" if failing else "PASS") and report["fails"] == as_is["fails"]
    assert above[-1] == ("FAIL: " + "; ".join(report["fails"]) if failing else "PASS")
    # one line, whatever the fault's own text is broken into
    why = "its printing failed with RuntimeError: a number the printing expects and the module did not give"
    assert section == [f"rim against middle: cannot be made ({why})"]
    assert report["rim_against_middle"] == {"made": False, "why": why}
    assert Image.open(tmp_path / "look" / "first_look_copied.png").size == (5 * 128, 5 * 128)
    # all else in the report is the run's without the fault
    assert as_is["rim_against_middle"]["made"] is True
    assert {k: v for k, v in report.items() if k != "rim_against_middle"} == {
        k: v for k, v in as_is.items() if k != "rim_against_middle"}


def test_the_two_files_are_written_before_a_line_of_the_rim_section_is_printed(town, tmp_path, capsys, monkeypatch):
    """A reader that is gone after the verdict (a pipe that closes): what
    ends the printing of the section does not take the report and the
    picture with it."""
    out, draw = town
    draw()

    def closing(*args, **kwargs):
        if args and str(args[0]).startswith("rim against middle"):
            raise BrokenPipeError("the reader is gone")
        print(*args, **kwargs)

    monkeypatch.setattr(fl, "print", closing, raising=False)
    with pytest.raises(BrokenPipeError):
        fl.main(["--name", "run1", "--out", str(tmp_path / "look")])
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == "PASS"
    report = json.loads((tmp_path / "look" / "first_look.json").read_text())
    assert report["verdict"] == "PASS" and report["rim_against_middle"]["word"] == "QUIET"
    assert Image.open(tmp_path / "look" / "first_look_copied.png").size == (5 * 128, 5 * 128)


def test_numbers_the_report_cannot_hold_make_the_rim_section_one_line(town, tmp_path, capsys, monkeypatch):
    """first_look.json is strict JSON: a NaN among the section's numbers is a
    fault of the section, and not a file that other readers cannot parse."""
    out, draw = town
    draw()
    real = fl.rim_gate.rim_against_middle

    def with_nan(cells, counts):
        got = real(cells, counts)
        got["lawn_on_pavement"]["rim_over_band"] = float("nan")
        return got

    monkeypatch.setattr(fl.rim_gate, "rim_against_middle", with_nan)
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    assert code == 0 and above[-1] == "PASS" and len(section) == 1
    assert section[0].startswith("rim against middle: cannot be made (its record failed with ValueError: Out of range "
                                 "float values are not JSON compliant")
    assert report["rim_against_middle"]["made"] is False
    assert "NaN" not in (tmp_path / "look" / "first_look.json").read_text()


def cleaned(drawing, where):
    """The town's drawing with no gray drawn green within `where`: the sound
    drawing's dashes (test_rim_gate.drawing_of) painted as road again."""
    yy, xx = np.mgrid[0:drawing.shape[0], 0:drawing.shape[1]]
    out = drawing.copy()
    out[where & TOWN_PARTS["gray"] & (xx % 7 < 3) & (yy % 10 == 0)] = TOWN_TONES["road"]
    return out


@pytest.mark.parametrize("rim, word", [
    ("green", "  LOOK: lawn on pavement (22.4% of the rim's gray where none is expected and 20 sides)"),
    ("sound", "  QUIET: by these numbers the rim reads the ground as the middle does (not measured: lawn on "
     "pavement)")])
def test_control_frames_that_draw_no_gray_green_do_not_turn_a_green_rim_quiet(town, tmp_path, capsys, rim, word):
    """A clean middle gives nothing to expect, and a share cannot be divided
    by nothing. The section used to say "not measured" and QUIET for a rim
    whose pavement is a fifth lawn, and that a fault that is everywhere is
    not seen. The rim's own share is held against the most a middle shows
    in the paid drawings (4.6 %), and its sides are counted."""
    out, draw = town
    draw(change=lambda drawing: cleaned(drawing, MIDDLE), **({"green": RIM} if rim == "green" else {}))
    code, report = run(tmp_path)
    above, section = above_the_rim_section(capsys.readouterr().out)
    green = rim == "green"
    # redrawn throughout, on its render, no border shows: the table sees nothing of it
    assert code == 0 and report["verdict"] == "PASS" and above[-1] == "PASS"
    assert section[-1] == word and "a fault that is everywhere" not in section[-1]
    got = report["rim_against_middle"]
    lawn = got["lawn_on_pavement"]
    assert got["word"] == ("LOOK" if green else "QUIET") and got["look"] == (["lawn_on_pavement"] if green else [])
    assert got["not_measured"] == ([] if green else ["lawn_on_pavement"])
    assert lawn["control_share"] == 0.0 and lawn["rim_over_band"] is None and lawn["own_share_held"] is True
    assert marked(section[LAWN]) == (["-", "over"] if green else ["-", "not", "measured"])
    assert f"rim - ({'22.4' if green else '4.3'}% of its gray drawn green, 0.0% expected), band -" in section[LAWN]
    assert section[LAWN].endswith("; no ratio, as the control frames draw none of their gray green: the rim's own "
                                  "share is held against 4.6%, the top of the control frames' range in the paid "
                                  "drawings")
    # its sides are counted, each by its own share: two strips of the sound rim lie at 4.7 %
    assert marked(section[LAWN_SIDES]) == (["20", "of", "20", "over"] if green else ["2", "of", "20", "within"])
    assert ("at most 3 with over 4.6% of their gray drawn green, the top of the control frames' range in the paid "
            "drawings: the control frames have no strip to hold a side against") in section[LAWN_SIDES]
    assert section[LAWN_SIDES].endswith("03_04 D 18.3%, 00_01 U 18.2%" if green else ": 00_03 D 4.7%, 03_00 R 4.7%")
    # no line for the cause without a ratio against the control frames, and the middle is said to be another
    assert not any("for the cause" in line for line in section)
    assert "lawn on pavement 0.00% (4.0% to 4.6% in the paid drawings)" in section[-2]
    assert "NOT as in the paid drawings in lawn on pavement." in section[-2]


def lines_of(counts, lattice=TOWN):
    """The section as printed for counts made by hand (test_rim_gate.py's even drawing)."""
    return fl.rim_lines({"made": True, **gate(counts, lattice)})


def test_what_was_not_measured_is_no_reason_in_the_last_line():
    """No gray in the band, so no rim over band, and six sides raised: the
    sides are the reason, and the ratio is named as not measured (it used to
    stand in the line as a dash: "LOOK: lawn on pavement (- and 6 sides)")."""
    counts = strike(even(), between(192, 256), gray=0.0, gray_drawn_green=0.0)
    for cell, side in OPEN_SIDES:
        strike(counts, side_strip(cell, side, 64), gray_drawn_green=3.6)
    lines = lines_of(counts)
    assert lines[-1] == "  LOOK: lawn on pavement (6 sides; rim over band not measured)"
    assert marked(lines[LAWN]) == ["-", "not", "measured"] and marked(lines[LAWN_SIDES]) == ["6", "of", "20", "over"]
    assert lines[LAWN].endswith("; no ratio, as the band holds no neutral gray")
    assert not any(" (- " in line or "- and" in line for line in lines[-1:])
    # a band that draws none of its gray green is under any green of the rim's, and the line says what it is over
    lines = lines_of(strike(even(), between(192, 256), gray_drawn_green=0.0))
    assert marked(lines[LAWN]) == ["-", "over"]
    assert lines[LAWN].endswith("; no ratio, as the band draws none of its gray green: any green of the rim's is over "
                                "it")
    assert lines[-1] == "  LOOK: lawn on pavement (rim 1.00 against the control frames over a band without green)"
    # control strips with too little gray set no bar: the pooled number says LOOK, and its sides are named as that
    thin = strike(strike(even(), frames_mask(TOWN, [(2, 1), (1, 2), (2, 2), (3, 2), (2, 3)], at=8), gray=1.0,
                         gray_drawn_green=0.05), between(0, 96), gray_drawn_green=4.0)
    lines = lines_of(thin)
    assert marked(lines[LAWN_SIDES]) == ["0", "of", "20", "not", "measured"]
    assert lines[LAWN_SIDES].endswith("at most 3; the control frames have no strip with ground enough to hold a side "
                                      "against")
    assert lines[-1] == "  LOOK: lawn on pavement (2.00; its sides not measured)"


def test_with_few_control_frames_the_section_says_that_the_side_count_is_no_reason_to_look():
    """Four control frames, sixteen strips: five sides a third above the
    highest of them are counted and named, and the word stays QUIET."""
    sides = [((1, 0), "U"), ((2, 0), "U"), ((3, 0), "U"), ((0, 1), "L"), ((0, 2), "L")]

    def struck(lattice, control):
        counts = strike(even(lattice), side_strip(control, "U", 64), lattice, gray_drawn_green=2.2)
        for cell, side in sides:
            strike(counts, side_strip(cell, side, 64), lattice, gray_drawn_green=2.9)
        return lines_of(counts, lattice)

    lines = struck(FOUR, (1, 1))
    assert marked(lines[LAWN_SIDES]) == ["5", "of", "16", "not", "judged"]
    assert ("  not judged   no reason to look with 4 control frames, 5 are needed; at most 3 that lie 0.25 or more "
            "above 1.09, the highest of the control frames' 16 own strips (6 lie above it at all; under 0.25 apart "
            "says nothing) (above and below 3 of 8, left and right 2 of 8): ") in lines[LAWN_SIDES]
    assert lines[LAWN_SIDES].endswith(": 00_01 L 1.44, 00_02 L 1.44, 01_00 U 1.44, 02_00 U 1.44, 03_00 U 1.44; above "
                                      "the bar by less, and not counted: 03_00 R 1.11")
    assert lines[-1] == ("  QUIET: by these numbers the rim reads the ground as the middle does (the 5 raised sides of "
                         "lawn on pavement are no reason to look by themselves with 4 control frames). The middle "
                         "itself is not as in the paid drawings (lawn on pavement): a fault that is everywhere is not "
                         "seen by this comparison")
    # the same five on the town, which has five control frames
    lines = struck(TOWN, (2, 2))
    assert marked(lines[LAWN_SIDES]) == ["5", "of", "20", "over"] and "no reason to look" not in lines[LAWN_SIDES]
    assert lines[-1] == "  LOOK: lawn on pavement (5 sides)"
    # few control frames under a rim that is green throughout: the pooled number says LOOK whatever their count,
    # and the sides are said beside it
    rim = frames_mask(FOUR, FOUR, at=8) & (open_px(FOUR, at=8) < 96)
    lines = lines_of(strike(even(FOUR), rim, FOUR, gray_drawn_green=4.0), FOUR)
    assert marked(lines[LAWN]) == ["2.00", "over"] and marked(lines[LAWN_SIDES]) == ["16", "of", "16", "not", "judged"]
    assert lines[-1] == ("  LOOK: lawn on pavement (2.00). The 16 raised sides of lawn on pavement are no reason to "
                         "look by themselves with 4 control frames")


def test_the_pale_row_says_how_many_times_the_control_frames_share_the_rims_is():
    """The pale rule passes a rim up to 2.8 times a middle that is itself off:
    38.1 % in the rim against 21.0 % in the control frames is within, and
    the row says "1.8 times"."""
    everywhere = frames_mask(TOWN, TOWN, at=8)
    lines = lines_of(strike(strike(even(), everywhere, pale_drawn_dark=1.68), between(0, 96), pale_drawn_dark=3.048))
    assert marked(lines[PALE]) == ["38.1%", "within"]
    assert lines[PALE].endswith("at most 2.8 times the control frames' own 21.0%, which is over the limit of 4.5% and "
                                "takes its place; inner 21.0%, control frames 21.0%; the rim is 1.8 times the control "
                                "frames'")
    assert lines[-1].startswith("  QUIET: ")
    # nothing to be a multiple of where the control frames draw no pale ground dark
    lines = lines_of(strike(even(), everywhere, pale_drawn_dark=0.0))
    assert lines[PALE].endswith("at most 4.5%; inner 0.0%, control frames 0.0%")


def test_the_docstring_names_the_colour_rules_to_look_at_again_for_a_styled_drawing():
    said = " ".join(fl.__doc__.split())
    for words in ("For a drawing made with a style file, look again at the colour rules",
                  "set on the plain model's two drawings", "green is G over R and over B by more than 25 levels",
                  "dark is luma under 100", "a small thing is kept from 30 levels off its ground",
                  "still render within 4 levels", "neutral gray (saturation under 0.08, luma 70 to 200, R and B within "
                  "10)", "pale (luma over 165, saturation under 0.18)", "moved by other renders alone",
                  "the raw shares and px behind every ratio"):
        assert words in said, words
    # the numbers it names are the module's
    g = fl.rim_gate
    assert (g.GREEN_OVER, g.DARK_LUMA, g.THING_KEPT_LEVELS, g.STILL_LEVELS) == (25, 100, 30, 4.0)
    assert (g.GRAY_SATURATION, g.GRAY_LUMA, g.GRAY_RED_BLUE, g.PALE_LUMA, g.PALE_SATURATION) == (0.08, (70, 200), 10,
                                                                                                 165, 0.18)
    assert g.DRAWING_RULES == ("GREEN_OVER", "DARK_LUMA", "THING_KEPT_LEVELS", "STILL_LEVELS")


def test_frames_the_zones_are_not_cut_for(area, tmp_path, capsys, monkeypatch):
    """Nine frames of 160 px around a control frame: no multiple of 64 px."""
    out, write = area
    cells = [*CELLS, (2, 2)]
    for folder, picture in (("renders", RENDER), ("redraws/run1", DRAWN)):
        Image.fromarray(cut(picture, (2, 2))).save(out / folder / "frame_02_02.png")
    monkeypatch.setattr(fl, "area_setup", lambda cfg: (None, None, [Frame(c, r, c * SIZE, r * SIZE, SIZE)
                                                                    for c, r in cells]))
    # (a wall runs along the ninth frame's borders, which is why the lattice above goes without it)
    code, report = run(tmp_path, "--max-frame-seam-over", "100")
    assert code == 0 and report["frames_checked"] == 9
    why = "its frames are 160 px, and the zones are cut for a multiple of 64 px (1024 px in every area)"
    assert report["rim_against_middle"] == {"made": False, "why": why}
    assert above_the_rim_section(capsys.readouterr().out)[1] == [f"rim against middle: cannot be made ({why})"]


def test_the_script_runs_as_a_program():
    done = subprocess.run([sys.executable, "-B", str(SCRIPT), "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "exit code 1 on FAIL" in done.stdout
