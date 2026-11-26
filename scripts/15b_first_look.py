"""First look after a drawing: does it sit on the render, does a frame border
show, and was every frame drawn at all.

For a run name, every drawn frame (output/<area>/redraws/<name>/frame_CC_RR.png)
against its render, with pixelmedia.qa:
  shift    registration_shift: (0, 0) means the drawing sits on the render
  seam     seam_ratio_lines on the frame's borders with its drawn neighbours,
           the drawing's beside the renders' own on the same lines (a border
           scores by what happens to lie on it, so only the two together say
           anything)
  copied   copied_share: how much of the frame lies in areas that are still
           the render
  alone    the same blocks counted one by one, without their neighbourhood:
           crowns and roofs the model left standing in ground it painted over

Prints the table and PASS or FAIL with the reasons; exit code 1 on FAIL. FAIL:
a frame of the run is not there, cannot be read or is not the render's size; a
frame has no content (black, one colour: its tones spread over less than a
quarter of its render's); a frame sits more than --max-shift px off its
render; a frame's own borders show (border by border the seam ratio lies more
than --max-frame-seam-over above the renders' own at the median of its
borders; a frame with one border is judged on that one); over the whole
drawing, border by border the seam ratio lies more than --max-seam-over above
the renders' own at the median (judged from 8 borders on: fewer are only
listed); more than --max-copied of a frame is copy. Frames with less copy than
that are listed to look at from 1 % copied or 5 % alone. --max-shift decides
for a drawing that is off as a whole: one frame that sits 2 px off among
neighbours that sit on their renders is within it and fails by its borders.

What the border rules do not see: frames that are off together (a block of
frames a few levels brighter shows only at the block's edge, and a frame with
most of its borders inside the block passes), and grain laid over a drawn
frame. Look at first_look_copied.png and the mosaic as well.

Why the copy check: a frame the model hands back unchanged registers at (0, 0)
and has no seam. The first drawing of Media Borough passed the first two
checks with four frames a sixth to more than half render (the sampler's
windows at the rim of the map looked at empty cells). Its frames whose windows
saw no empty cell measure 0 % copied and at most 0.5 % alone.

Why each frame's own borders: one frame that came back black, or was decoded
by itself 14 to 30 levels off its neighbours, also registers at (0, 0) with
nothing copied, and its four borders hardly move the median of the drawing's
43. A frame beside one that is off shares a border that shows: where its
other borders do not show, it is named to look at and not failed.

After the table and its PASS or FAIL comes a section "rim against middle"
(pixelmedia.rim_gate): does the drawing read the ground at the rim of the map
as it does in the middle? Four numbers with their limits (still render in the
rim; pale drawn dark; lawn on pavement, rim over band; small things kept, rim
over inner), the open sides that are raised, the control frames' own numbers,
which say whether the comparison is fair, and one line LOOK or QUIET. It is a
reason to look and no verdict: PASS, FAIL and the exit code are what they are
without it. Its limits were set on Media's two paid drawings, both by the
plain model without a style file. The one fault among them that is a
verdict, a frame that is copy, fails by the copy check above. QUIET says that
the rim is like the middle, not that the middle is sound: a fault that is
everywhere shows in the control frames' numbers alone. The section needs
control frames (frames with all eight neighbours) and every frame of the
lattice drawn; where it cannot be made it says so and why, and a fault in its
numbers or in its printing is such a line too: the verdict, the exit code and
the two files stand without it.

For a drawing made with a style file, look again at the colour rules the
section counts by, which were set on the plain model's two drawings. Read in
the drawing, and so moved by a style: green is G over R and over B by more
than 25 levels (lawn on pavement), dark is luma under 100 (pale drawn dark),
a small thing is kept from 30 levels off its ground, a block is still render
within 4 levels. Read in the render, and so moved by other renders alone:
neutral gray (saturation under 0.08, luma 70 to 200, R and B within 10) and
pale (luma over 165, saturation under 0.18). The two ratios hold the rim
against the same drawing's middle and move less than the shares do; the
control frames' own numbers say how far the middle is from the paid
drawings'. first_look.json holds the raw shares and px behind every ratio
("rim_against_middle" / "shares") and the rules they were counted by
("colour_rules"), for a reader who would judge without the limits.

Writes first_look.json (the section's numbers under "rim_against_middle") and
first_look_copied.png (the frames on their lattice, copied areas red, lone
copied blocks yellow) to --out, by default beside the run's call.json and
result.json in output/<area>/joint/<name>/. It reads frames and renders and
changes none.

Usage: PM_AREA=media_borough .venv/bin/python scripts/15b_first_look.py --name <run>
       ... --name <run> --out <folder>   (a run whose own folder must stay as it is)
       ... --name <run> --frames output/<area>/postprocessed/<run>/water --out <folder>   (other frames of the run)

Always on the frames as collected or repainted, never on pixelized ones: a
render reduced to art pixels reads as redrawn.

When: after the collect (scripts/15_joint_sample.py --collect) and before the
water repaint. Nothing after the drawing mends a frame that is part render;
the repaint and the tiles would only carry it on.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pixelmedia import qa, rim_gate
from pixelmedia.projection import REPO_ROOT, area_dir, area_setup, load_config

# The trainset filter's limit for a drawing (docs/history.md: "registration shift > 2 px")
MAX_SHIFT_PX = 2
# scripts/15_joint_sample.py --test-crop: the joint drawing's seam ratio within 0.15 of the render's.
# A single border says little: of the first drawing's 43 borders, none of which shows, one in four lies
# 0.13 or more over its render (the worst 0.49: windows and tree trunks on the line). The median of
# 8 of them passes 0.15 three times in a thousand draws, the median of 3 one time in twelve
MAX_SEAM_OVER = 0.15
MIN_SEAM_BORDERS = 8
# One frame's own borders, border by border at their median: the first drawing's frames lie at most 0.16
# over their renders (frame_04_02). Its frame_04_04 made 6 levels brighter than its neighbours comes to
# 0.50, 14 levels to 1.45 (1.3 to 1.8 at each border). A frame with one border stands on that one, and
# a single border of the first drawing came to 0.49: there no margin is safe
MAX_FRAME_SEAM_OVER = 0.5
# A frame without content (a decode that failed: black, one colour) by the standard deviation of its grey
# picture against its render's: the first drawing's frames spread over 1.0 to 1.5 times their renders'
# tones, which spread over 20 to 46 levels. A render under 10 levels has little on it itself (open water,
# one field), and there a flat frame can be right
FLAT_BELOW = 0.25
FLAT_RENDER_MIN = 10.0
# Over 5 % of a frame in copied areas fails it (the rule of the first drawing's
# review). To look at: from 1 % (the review's aim for the next drawing is under
# 1 % in every frame), or from 5 % of the blocks alone (the first drawing: 7.0
# to 8.7 % in four frames at the rim with under 1 % in areas, at most 3.7 % in
# the fifteen frames that pass without a remark)
MAX_COPIED = 0.05
LOOK_COPIED = 0.01
LOOK_ALONE = 0.05
# A copy is looked for at the measured shift only this far out; a frame further
# off is no copy that slid, and its shift fails it anyway
MAX_COPY_SHIFT_PX = 8
PICTURE_PX = 128  # a frame in first_look_copied.png
SIDES = {"L": (-1, 0), "R": (1, 0), "U": (0, -1), "D": (0, 1)}
RUN_FACTS = ("frames", "canvas_px", "windows", "windows_per_grid", "window_layout", "forwards", "total_seconds",
             "peak_gb", "known_frames", "repair")


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def read(path):
    """load(path), or None for a file that holds no whole picture: cut short
    (a download that broke off), empty, or no image at all."""
    try:
        return load(path)
    except Exception:  # Pillow has many kinds of error for such a file (as tiles.check_frames catches them)
        return None


def without_content(drawing, render):
    """Why `drawing` is a frame without content, or None: its tones lie less
    than FLAT_BELOW as far apart as its render's (the standard deviation of
    the grey picture), where the render has tones to speak of."""
    tones, render_tones = (float(np.asarray(Image.fromarray(p).convert("L"), float).std()) for p in (drawing, render))
    if render_tones >= FLAT_RENDER_MIN and tones < FLAT_BELOW * render_tones:
        return f"without content: its tones spread over {tones:.1f} levels, its render's over {render_tones:.1f}"
    return None


def relative(path):
    path = Path(path)
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def border_seams(names, cells, frame_dir, render_dir):
    """The seam ratio at every border between two of the frames `names`, the
    drawing's and the renders' own on the same line: [{"a", "b", "side",
    "drawing", "render"}], b to the right of a or below it. Two frames are
    laid side by side and the one line between them is measured against all
    their other lines, as the lead's first look at the first drawing did."""
    at = {cells[name]: name for name in names}
    held = {}  # name: (drawing, render)

    def pictures(name):
        if name not in held:
            held[name] = (load(frame_dir / f"{name}.png"), load(render_dir / f"{name}.png"))
        return held[name]

    out = []
    for (c, r), a in sorted(at.items()):
        # Column by column, so that two columns of frames are in memory and not a whole city
        for name in [n for n in held if cells[n][0] < c]:
            del held[name]
        for side, (dc, dr) in (("right", (1, 0)), ("below", (0, 1))):
            b = at.get((c + dc, r + dr))
            if b is None or pictures(a)[0].shape != pictures(b)[0].shape:
                continue
            size = pictures(a)[0].shape[1 if dc else 0]
            row = {"a": a, "b": b, "side": side}
            for i, key in enumerate(("drawing", "render")):
                pair = np.concatenate([pictures(a)[i], pictures(b)[i]], axis=1 if dc else 0)
                row[key] = round(qa.seam_ratio_lines(pair, [size] if dc else [], [] if dc else [size]), 3)
            out.append(row)
    return out


def off_their_neighbours(over, limit):
    """The frames whose own borders show: (failing, let off). over: {name:
    {the frame across a border: how far that border's seam ratio lies above
    its render's}}; failing: the names; let off: {name: the failing frames
    beside it}.

    A frame's borders show when they lie more than `limit` over at their
    median; with one border that one decides. But a border that shows is two
    frames' border: beside one frame that is off, a frame with two borders
    would fail with it. So a frame is let off when its borders with the
    frames that do not show are within the limit at their median, and a
    frame beside it fails in its own right: one that shows beside such
    frames too, or has no such neighbour to be judged by. Whether any frame
    fails is not changed by this, only which are named."""

    def middle(values):
        return round(float(np.median(list(values))), 3)

    showing = {name for name, mine in over.items() if middle(mine.values()) > limit}
    own_right = set()
    for name in showing:
        quiet = [v for other, v in over[name].items() if other not in showing]
        if not quiet or middle(quiet) > limit:
            own_right.add(name)
    let_off = {name: sorted(set(over[name]) & own_right) for name in showing - own_right}
    let_off = {name: by for name, by in let_off.items() if by}
    return showing - set(let_off), let_off


def copy_of(render, drawing, shift):
    """(areas, alone, shift used): the map of copied areas, the map of blocks
    that are the render's own by themselves, and the shift they were found
    at. In place, and where the drawing sits a few pixels off also at its
    measured shift (a copy that slid is not seen in place); of the two, the
    one that finds more."""
    tries = [(0, 0)]
    if tuple(shift) != (0, 0) and max(abs(v) for v in shift) <= MAX_COPY_SHIFT_PX:
        tries.append(tuple(shift))
    best = None
    for s in tries:
        areas = qa.copied_blocks(render, drawing, shift=s)
        if best is None or areas.sum() > best[0].sum():
            best = (areas, qa.copied_blocks(render, drawing, shift=s, near=0), s)
    return best


def look(expected, cells, frame_dir, render_dir, max_shift=MAX_SHIFT_PX, max_seam_over=MAX_SEAM_OVER,
         max_copied=MAX_COPIED, max_frame_seam_over=MAX_FRAME_SEAM_OVER):
    """The whole check on one folder of drawn frames. expected: the frame
    names the run should have drawn; cells: {name: (col, row)} of the
    lattice. Returns (report, maps): the report as first_look.json holds it,
    and {name: (the drawing small and grey, copied areas, lone blocks)} for
    the picture. A frame that cannot be read or has no content fails with
    that alone and is left out of the borders, like one that is not there."""
    frame_dir, render_dir = Path(frame_dir), Path(render_dir)
    rows, maps = {}, {}
    lattice = set(cells.values())
    for name in expected:
        c, r = cells[name]
        # The sides that face a cell without a frame: where the first drawing was left undrawn
        open_sides = "".join(k for k, (dc, dr) in SIDES.items() if (c + dc, r + dr) not in lattice)
        row = rows[name] = {"open_sides": open_sides, "fail": [], "look": []}
        if not (frame_dir / f"{name}.png").exists():
            row["fail"].append("not drawn (no file)")
            continue
        if not (render_dir / f"{name}.png").exists():
            row["fail"].append("its render is missing")
            continue
        drawing, render = read(frame_dir / f"{name}.png"), read(render_dir / f"{name}.png")
        if drawing is None or render is None:
            row["fail"] += ["cannot be read"] * (drawing is None) + ["its render cannot be read"] * (render is None)
            continue
        if drawing.shape != render.shape:
            row["fail"].append(f"{drawing.shape[1]} x {drawing.shape[0]} px, its render {render.shape[1]} x "
                               f"{render.shape[0]}")
            continue
        flat = without_content(drawing, render)
        if flat:
            # No numbers for it: a flat frame's shift is chance, and its borders would speak against its neighbours
            row["fail"].append(flat)
            continue
        shift = qa.registration_shift(Image.fromarray(render), Image.fromarray(drawing))
        areas, alone, at = copy_of(render, drawing, shift)
        small = Image.fromarray(drawing).convert("L").resize((PICTURE_PX, PICTURE_PX), Image.LANCZOS)
        maps[name] = (np.asarray(small), areas, alone)
        copied, lone = float(areas.mean()), float(alone.mean())
        row.update(shift=list(shift), copied=round(copied, 4), copied_alone=round(lone, 4))
        if at != (0, 0):
            row["copied_at_shift"] = list(at)
        if areas.any():
            ys, xs = np.nonzero(areas)
            b = qa.COPY_BLOCK_PX
            row["copied_box"] = [int(xs.min()) * b, int(ys.min()) * b, (int(xs.max()) + 1) * b, (int(ys.max()) + 1) * b]
        if max(abs(v) for v in shift) > max_shift:
            row["fail"].append(f"sits {tuple(shift)} px off its render")
        where = ""
        if "copied_box" in row:
            x0, y0, x1, y1 = row["copied_box"]
            where = f" (within x {x0}..{x1}, y {y0}..{y1}" + (f"; found at shift {at})" if at != (0, 0) else ")")
        if copied > max_copied:
            row["fail"].append(f"{copied:.2%} is still the render{where}")
        elif copied >= LOOK_COPIED:
            row["look"].append(f"{copied:.2%} is still the render{where}")
        elif lone >= LOOK_ALONE:
            row["look"].append(f"{lone:.2%} of its blocks are still the render, scattered")
    borders = border_seams(maps, cells, frame_dir, render_dir)
    over = {}  # name: {the frame across a border: how far that border's seam ratio lies above its render's}
    for b in borders:
        over.setdefault(b["a"], {})[b["b"]] = over.setdefault(b["b"], {})[b["a"]] = b["drawing"] - b["render"]
    for name, across in over.items():
        mine = [b for b in borders if name in (b["a"], b["b"])]
        # seam_over is not the two medians' difference: each border is held against its own render first
        rows[name].update(seam=round(float(np.median([b["drawing"] for b in mine])), 3),
                          seam_render=round(float(np.median([b["render"] for b in mine])), 3),
                          seam_over=round(float(np.median(list(across.values()))), 3))
    failing, let_off = off_their_neighbours(over, max_frame_seam_over)
    for name in failing:
        row, n = rows[name], len(over[name])
        row["fail"].append(f"its {'one border shows' if n == 1 else f'{n} borders show'}: border by border the seam "
                           f"ratio lies {row['seam_over']:.2f} above the renders' own at the median "
                           f"({row['seam']:.2f} against {row['seam_render']:.2f})")
    for name, by in let_off.items():
        rows[name]["look"].append(f"its borders show beside {' and '.join(by)}, which fail{'s' if len(by) == 1 else ''}"
                                  ", and not beside the others")
    fails, looks = [], []
    for name, row in rows.items():
        fails += [f"{name}: {why}" for why in row["fail"]]
        looks += [f"{name}: {why}" for why in row["look"]]
    seams = None
    if borders:
        furthest = max(over, key=lambda name: rows[name]["seam_over"])
        seams = {"borders": len(borders),
                 "drawing_median": round(float(np.median([b["drawing"] for b in borders])), 3),
                 "render_median": round(float(np.median([b["render"] for b in borders])), 3),
                 # each border against its own render: the two share what lies on the line
                 "over_render_median": round(float(np.median([b["drawing"] - b["render"] for b in borders])), 3),
                 "judged": len(borders) >= MIN_SEAM_BORDERS,
                 "drawing_worst": max(b["drawing"] for b in borders), "render_worst": max(b["render"] for b in borders),
                 "furthest_over_its_render": max(borders, key=lambda b: b["drawing"] - b["render"]),
                 "frame_furthest_over_its_renders": {"frame": furthest, "over": rows[furthest]["seam_over"],
                                                     "borders": len(over[furthest])}}
        if not seams["judged"]:
            looks.append(f"seams: {len(borders)} border(s) are too few for a verdict ({MIN_SEAM_BORDERS} needed)")
        elif seams["over_render_median"] > max_seam_over:
            fails.append(f"seams: border by border the seam ratio lies {seams['over_render_median']:.2f} above the "
                         f"renders' own at the median ({seams['drawing_median']:.2f} against "
                         f"{seams['render_median']:.2f})")
    judged = [r for r in rows.values() if "copied" in r]
    report = {
        "verdict": "FAIL" if fails else "PASS", "fails": fails, "look": looks,
        "limits": {"max_shift_px": max_shift, "max_seam_over_render": max_seam_over,
                   "min_seam_borders": MIN_SEAM_BORDERS, "max_copied": max_copied, "look_copied": LOOK_COPIED,
                   "look_alone": LOOK_ALONE, "max_frame_seam_over_render": max_frame_seam_over,
                   "flat_below": FLAT_BELOW, "flat_render_min": FLAT_RENDER_MIN},
        "copy_rule": {k.lower(): getattr(qa, k) for k in dir(qa) if k.startswith("COPY_")},
        "frames_expected": len(expected), "frames_checked": len(judged),
        "shift_zero": sum(1 for r in judged if r["shift"] == [0, 0]),
        "seams": seams,
        "copied_mean": round(float(np.mean([r["copied"] for r in judged])), 4) if judged else None,
        "copied_over_limit": sum(1 for r in judged if r["copied"] > max_copied),
        "copied_none": sum(1 for r in judged if r["copied"] == 0),
        "frames": rows, "borders": borders,
    }
    return report, maps


def table(report):
    """The printed lines for look()'s report."""
    lines = [f"{'frame':12s} {'open':4s} {'shift':>9s}  {'seam':>5s} {'render':>6s}  {'copied':>7s} {'alone':>7s}"]
    for name, r in report["frames"].items():
        note = "".join(f"  FAIL {why}" for why in r["fail"]) + "".join(f"  look: {why}" for why in r["look"])
        if "copied" not in r:
            lines.append(f"{name:12s} {r['open_sides'] or '-':4s}{note}")
            continue
        seam = f"{r['seam']:5.2f} {r['seam_render']:6.2f}" if "seam" in r else f"{'-':>5s} {'-':>6s}"
        lines.append(f"{name:12s} {r['open_sides'] or '-':4s} {str(tuple(r['shift'])):>9s}  {seam}  "
                     f"{r['copied']:7.2%} {r['copied_alone']:7.2%}{note}")
    lines.append(f"{report['frames_checked']} of {report['frames_expected']} frames checked; shift (0, 0) in "
                 f"{report['shift_zero']}")
    s = report["seams"]
    if s:
        w = s["furthest_over_its_render"]
        lines.append(f"{s['borders']} borders: seam ratio median {s['drawing_median']:.2f} (renders "
                     f"{s['render_median']:.2f}), border by border {s['over_render_median']:+.2f} at the median; "
                     f"worst {s['drawing_worst']:.2f} (renders {s['render_worst']:.2f}); furthest over its render "
                     f"{w['a']} | {w['b']}: {w['drawing']:.2f} against {w['render']:.2f}")
    if report["copied_mean"] is not None:
        lines.append(f"copied: {report['copied_mean']:.2%} of the drawn frames; over "
                     f"{report['limits']['max_copied']:.0%} in {report['copied_over_limit']} frame(s), none in "
                     f"{report['copied_none']}")
    if report["look"]:
        lines.append("look at: " + "; ".join(report["look"]))
    lines.append("FAIL: " + "; ".join(report["fails"]) if report["fails"] else "PASS")
    return lines


def rim_against_middle(report, cells, frame_dir, render_dir):
    """What first_look.json holds under "rim_against_middle" for look()'s
    report: pixelmedia.rim_gate's numbers with "made": True, or {"made":
    False, "why": ...} where the rim cannot be held against the middle. That
    is a run that drew only some of the lattice's frames (beside a known
    band the rim of what was drawn is not the lattice's), a frame without a
    picture to measure, or a lattice without control frames."""
    frame_dir, render_dir = Path(frame_dir), Path(render_dir)
    rows = report["frames"]
    if len(rows) < len(cells):
        return {"made": False, "why": f"the run drew {len(rows)} of the lattice's {len(cells)} frames, and the zones "
                "are the whole lattice's"}
    unread = [name for name, row in rows.items() if "copied" not in row]
    if unread:
        return {"made": False, "why": f"{len(unread)} of {len(rows)} frames {'has' if len(unread) == 1 else 'have'} "
                f"no picture to measure ({', '.join(unread[:3])}{' ...' if len(unread) > 3 else ''}: see the table)"}
    sizes = sorted({Image.open(frame_dir / f"{name}.png").size for name in rows})
    if len(sizes) > 1 or sizes[0][0] != sizes[0][1]:
        return {"made": False, "why": "the frames are not all one size and square: "
                + ", ".join(f"{w} x {h}" for w, h in sizes[:3])}
    why = rim_gate.why_not(rim_gate.cell_map(cells.values())[0], sizes[0][0])
    if why:
        return {"made": False, "why": why}
    counts = {name: rim_gate.frame_counts(load(render_dir / f"{name}.png"), load(frame_dir / f"{name}.png"))
              for name in rows}
    return {"made": True, **rim_gate.rim_against_middle(cells, counts)}


RIM_NAMES = {"still_render": "still render in the rim", "pale_drawn_dark": "pale drawn dark",
             "lawn_on_pavement": "lawn on pavement", "small_things_kept": "small things kept"}
# What the last line calls a number's own value where it could not be measured and the sides say LOOK
RIM_VALUES = {"pale_drawn_dark": "the rim's share", "lawn_on_pavement": "rim over band",
              "small_things_kept": "rim over inner"}


def rim_not_made(why):
    """The section's one line where it cannot be made."""
    return f"rim against middle: cannot be made ({why})"


def rim_lines(rim):
    """The printed section "rim against middle" for rim_against_middle()'s answer."""
    if not rim["made"]:
        return [rim_not_made(rim["why"])]

    def pct(v):
        return "-" if v is None else f"{v:.1%}"

    def num(v):
        return "-" if v is None else f"{v:.2f}"

    def row(label, value, mark, rest):
        return f"  {label:38s}{value:>9s}  {mark:13s}{rest}"

    def named(sides, show):
        return ", ".join(f"{s['frame'][6:]} {s['side']} {show(s)}" for s in sides)

    def raised(part, by, show):
        """The raised sides, the furthest first, and how many of them lie above and below, where a mirrored
        town beyond the rim stands on its head, and how many to the left and right."""
        up = sorted((s for s in part["sides"] if s["raised"]), key=by)
        if not up:
            return ""
        (ud, ud_of), (lr, lr_of) = part["sides_by_axis"]["UD"], part["sides_by_axis"]["LR"]
        return f" (above and below {ud} of {ud_of}, left and right {lr} of {lr_of}): " + named(up, show)

    def lawn_side(s):
        """A lawn side as it is held: against the control frames, or by its own share where nothing is expected."""
        return num(s["against_control"]) if s["against_control"] is not None else pct(s["share"])

    still, pale, lawn, things = (rim[k] for k in rim_gate.MEASURES)
    px, own = rim["zones_px"], rim["control"]
    g = rim_gate
    lines = [
        "rim against middle: a reason to look, not a verdict. PASS or FAIL above and the exit code stand as they are. "
        "The limits were set on",
        "   Media's two paid drawings by the plain model. The one fault here that is a verdict, a frame that is copy, "
        "fails above.",
        "   Colour rules set on those two, to be looked at again for a drawing made with a style file: in the drawing, "
        f"green (G over R and B by more than {g.GREEN_OVER} levels),",
        f"   dark (luma under {g.DARK_LUMA}), a small thing kept ({g.THING_KEPT_LEVELS} levels off its ground) and "
        f"still render (within {g.STILL_LEVELS:.0f} levels); in the render, and moved by the renders alone,",
        f"   neutral gray (saturation under {g.GRAY_SATURATION}) and pale (luma over {g.PALE_LUMA}). The raw shares "
        'behind every ratio are in first_look.json ("shares").',
        f"  {len(rim['control_frames'])} control frames, with all eight neighbours ("
        f"{' '.join(n[6:] for n in rim['control_frames'])}), against the other "
        f"{rim['frames'] - len(rim['control_frames'])}: rim within {px['rim']:.0f} px of a cell without a frame, band "
        f"{px['band'][0]:.0f} to {px['band'][1]:.0f} px, inner from {px['inner_from']:.0f} px",
        row("still render in the rim", pct(still["rim"]), still["mark"],
            f"at most {still['limit']:.1%}; control frames {pct(still['control'])}")]
    # Where the middle draws pale things dark itself, the rim is held against that and no longer against the limit
    lifted = pale["bar"] > pale["limit"] * 1.001
    lines.append(row(
        "pale drawn dark in the rim", pct(pale["rim"]), pale["mark"],
        (f"at most {rim_gate.PALE_OVER_CONTROL:.1f} times the control frames' own {pct(pale['control'])}, which is "
         f"over the limit of {pale['limit']:.1%} and takes its place" if lifted
         else f"at most {pale['limit']:.1%}") + f"; inner {pct(pale['inner'])}, control frames {pct(pale['control'])}"
        # the rule above lets a rim pass that is some times its own middle: the multiple is said, whatever the mark
        + (f"; the rim is {pale['rim_over_control']:.1f} times the control frames'"
           if pale["rim_over_control"] is not None else "")))
    lines.append(row(
        f"  open sides over {min(pale['side_bar'], 1.0):.1%}", f"{pale['sides_raised']} of {pale['sides_judged']}",
        pale["sides_mark"], f"at most {pale['sides_limit']}"
        + (f"; a side counts from {rim_gate.PALE_SIDE_OVER_CONTROL:.1f} times the control frames' own share, not "
           f"from {pale['side_over']:.1%}" if lifted else "")
        + raised(pale, lambda s: -s["share"], lambda s: pct(s["share"]))))
    unmatched = lawn["rim_gray_unmatched"]
    without = ""
    if lawn["no_ratio"]:
        # A share that cannot be divided is said with what was done instead, never left as a dash alone
        without = f"; no ratio, as {lawn['no_ratio']}" + (
            f": the rim's own share is held against {lawn['top']:.1%}, the top of the control frames' range in the "
            "paid drawings" if lawn["own_share_held"]
            else ": any green of the rim's is over it" if lawn["mark"] == "over" else "")
    lines.append(row(
        "lawn on pavement, rim over band", num(lawn["rim_over_band"]), lawn["mark"],
        f"at most {lawn['limit']:.2f}; against the control frames: rim {num(lawn['rim_against_control'])} "
        f"({pct(lawn['rim_share'])} of its gray drawn green, {pct(lawn['rim_expected'])} expected), band "
        f"{num(lawn['band_against_control'])}; outermost {px['fringe'][0]:.0f} px over the next "
        f"{px['fringe'][1] - px['fringe'][0]:.0f} px {num(lawn['outer_64_over_next_192'])}"
        + (f"; {pct(unmatched)} of the rim's gray has no like ground in the control frames and is expected to stay gray"
           if unmatched > 0.05 else "") + without))
    bar, margin, limit = lawn["highest_control_strip"], lawn["side_margin"], lawn["sides_limit"]
    by_share = any(s["against_control"] is None for s in lawn["sides"])
    if bar is not None:
        above = lawn["sides_above_bar"]
        how = (f"at most {limit} that lie {margin} or more above {num(bar)}, the highest of the control frames' "
               f"{lawn['control_strips']} own strips ({above} {'lies' if above == 1 else 'lie'} above it at all; under "
               f"{margin} apart says nothing)"
               + (f"; a side of whose gray nothing is expected counts over {lawn['top']:.1%} of it drawn green"
                  if by_share else ""))
    elif by_share:
        how = (f"at most {limit} with over {lawn['top']:.1%} of their gray drawn green, the top of the control frames' "
               "range in the paid drawings: the control frames have no strip to hold a side against")
    else:
        how = f"at most {limit}; the control frames have no strip with ground enough to hold a side against"
    few = lawn["sides_mark"] == "not judged"
    if few:
        how = (f"no reason to look with {len(rim['control_frames'])} control frames, "
               f"{lawn['sides_min_control_frames']} are needed; ") + how
    near = sorted((s for s in lawn["sides"] if s["above_bar"] and not s["raised"]), key=lambda s: -s["against_control"])
    lines.append(row(
        f"  open sides {margin} over control strips", f"{lawn['sides_raised']} of {lawn['sides_judged']}",
        lawn["sides_mark"],
        how + raised(lawn, lambda s: (s["against_control"] is None, -(s["against_control"] or s["share"])), lawn_side)
        + (f"; above the bar by less, and not counted: {named(near, lawn_side)}" if near else "")))
    lines.append(row(
        "small things kept, rim over inner", num(things["rim_over_inner"]), things["mark"],
        f"at least {things['limit']:.2f}; rim {num(things['rim'])} of {things['rim_things']}, inner "
        f"{num(things['inner'])} of {things['inner_things']}, control frames {num(things['control'])} of "
        f"{things['control_things']}"))
    # cause-check's own condition: a rim held near the render lies under the first mark and confirms nothing
    if lawn["rim_against_control"] is not None and still["mark"] == "within":
        lines.append(
            f"  for the cause, in a drawing whose windows do not end on the rim: lawn on pavement in the rim is "
            f"{num(lawn['rim_against_control'])} of what the control frames do (at most {rim_gate.CAUSE_MARKS[0]}: "
            f"those windows made the second drawing's lawn; {rim_gate.CAUSE_MARKS[1]} or more: they did not)")
    ranges = own["ranges"]
    outside = [RIM_NAMES[k] for k in own["outside"]]

    def exact(v):  # two places: a share just outside its range must not read as the range's end
        return "-" if v is None else f"{v:.2%}"

    lines.append(
        f"  the control frames' own numbers: lawn on pavement {exact(own['lawn_on_pavement'])} "
        f"({ranges['lawn_on_pavement'][0]:.1%} to {ranges['lawn_on_pavement'][1]:.1%} in the paid drawings), pale "
        f"drawn dark {exact(own['pale_drawn_dark'])} ({ranges['pale_drawn_dark'][0]:.1%} to "
        f"{ranges['pale_drawn_dark'][1]:.1%}), small things kept {num(own['small_things_kept'])} "
        f"({ranges['small_things_kept'][0]:.2f} to {ranges['small_things_kept'][1]:.2f}): "
        + (f"NOT as in the paid drawings in {', '.join(outside)}. The two ratios still hold this drawing's rim "
           "against its own middle; the limits that are shares (still render, pale drawn dark) and the colour bounds "
           f"(green by {rim_gate.GREEN_OVER} levels, dark under luma {rim_gate.DARK_LUMA}, neutral gray by "
           "saturation) were set on the plain model and are to be looked at again" if outside
           else "as in the paid drawings, so the comparison with them is fair"))
    # Sides counted and not judged are said in the last line where they would have said LOOK
    unjudged = (f"the {lawn['sides_raised']} raised sides of lawn on pavement are no reason to look by themselves with "
                f"{len(rim['control_frames'])} control frames" if few and lawn["sides_raised"] > limit else "")
    if rim["look"] == ["still_render"]:
        lines.append(f"  LOOK: still render in the rim {pct(still['rim'])}. A rim held near the render passes the "
                     "other three numbers, so they say nothing here")
    elif rim["look"]:
        # Lawn on pavement without a ratio says what stood in for it
        if lawn["rim_over_band"] is not None:
            lawn_value = num(lawn["rim_over_band"])
        elif lawn["own_share_held"]:
            lawn_value = f"{pct(lawn['rim_share'])} of the rim's gray where none is expected"
        else:
            lawn_value = f"rim {num(lawn['rim_against_control'])} against the control frames over a band without green"
        said = {"pale_drawn_dark": (pct(pale["rim"]), pale), "lawn_on_pavement": (lawn_value, lawn),
                "small_things_kept": (num(things["rim_over_inner"]), things)}
        why = []
        for key in rim["look"]:
            value, part = said[key]
            # only what says LOOK is a reason; what could not be measured beside it is named as that, not as a dash
            marks = ([value] if part["mark"] in ("over", "under") else []) + (
                [f"{part['sides_raised']} sides"] if part.get("sides_mark") == "over" else [])
            notes = ([f"{RIM_VALUES[key]} not measured"] if part["mark"] == "not measured" else []) + (
                ["its sides not measured"] if part.get("sides_mark") == "not measured" else [])
            why.append(f"{RIM_NAMES[key]} ({'; '.join([' and '.join(marks), *notes])})")
        lines.append("  LOOK: " + "; ".join(why) + (f". T{unjudged[1:]}" if unjudged else ""))
    else:
        notes = ([f"not measured: {', '.join(RIM_NAMES[k] for k in rim['not_measured'])}"] if rim["not_measured"]
                 else []) + ([unjudged] if unjudged else [])
        # "everywhere" is said of the numbers that were measured and found like the middle: of one that was not
        # measured the comparison says nothing, and its row says why
        everywhere = [RIM_NAMES[k] for k in own["outside"] if k not in rim["not_measured"]]
        lines.append(
            "  QUIET: by these numbers the rim reads the ground as the middle does"
            + (f" ({'; '.join(notes)})" if notes else "")
            + (f". The middle itself is not as in the paid drawings ({', '.join(everywhere)}): a fault that is "
               "everywhere is not seen by this comparison" if everywhere else ""))
    return lines


def rim_section(report, cells, frame_dir, render_dir):
    """(what first_look.json holds under "rim_against_middle", the section's
    printed lines) for look()'s report. The section comes after the verdict
    and is no part of it, so nothing in it may end the first look: a fault
    in its numbers, in their printing, or numbers the report cannot hold
    (json.dumps is strict here: no NaN) make it the one line that says so,
    and the report holds that line's reason."""
    doing = "it"
    try:
        rim = rim_against_middle(report, cells, frame_dir, render_dir)
        doing = "its record"
        json.dumps(rim, allow_nan=False)
        doing = "its printing"
        return rim, rim_lines(rim)
    except Exception as fault:  # whatever it is: the first look stands without the section
        why = f"{doing} failed with {type(fault).__name__}: {' '.join(str(fault).split())}"
        return {"made": False, "why": why}, [rim_not_made(why)]


def picture(maps, cells, report):
    """The frames on their lattice, each PICTURE_PX wide and greyed, copied
    areas red and lone copied blocks yellow, each frame with its copied
    share."""
    px = PICTURE_PX
    c0, r0 = min(c for c, _ in cells.values()), min(r for _, r in cells.values())
    c1, r1 = max(c for c, _ in cells.values()), max(r for _, r in cells.values())
    sheet = Image.new("RGB", ((c1 - c0 + 1) * px, (r1 - r0 + 1) * px), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for name, (c, r) in cells.items():
        x, y = (c - c0) * px, (r - r0) * px
        if name in maps:
            grey, areas, alone = maps[name]
            tile = np.repeat((60 + 0.6 * grey.astype(float))[..., None], 3, axis=2)
            for mask, colour in ((alone & ~areas, (255, 220, 0)), (areas, (235, 30, 30))):
                m = np.asarray(Image.fromarray(mask).resize((px, px), Image.NEAREST))
                tile[m] = 0.35 * tile[m] + 0.65 * np.array(colour)
            sheet.paste(Image.fromarray(tile.astype(np.uint8)), (x, y))
        row = report["frames"].get(name)
        if row is not None:
            text = f"{name[6:]} {row['copied']:.1%}" if "copied" in row else f"{name[6:]} FAIL"
            draw.rectangle([x, y, x + px - 1, y + px - 1], outline=(235, 30, 30) if row["fail"] else (0, 0, 0))
            draw.rectangle([x + 1, y + 1, x + 6 * len(text) + 5, y + 12], fill=(0, 0, 0))
            draw.text((x + 3, y + 1), text, fill=(255, 255, 255))
    return sheet


def main(argv=None):
    ap = argparse.ArgumentParser(description="First look after a drawing: shift, seams and copied share of every "
                                 "drawn frame against its render. Reads only; exit code 1 on FAIL. After the verdict, "
                                 "and no part of it: the rim of the map against its middle, LOOK or QUIET.")
    ap.add_argument("--name", "--prompt", dest="name", required=True,
                    help="the run: output/<area>/redraws/<name>/ (the --name of 15_joint_sample.py, the --prompt of "
                    "10_repaint_water.py)")
    ap.add_argument("--frames", help="another folder of this run's frames, e.g. "
                    "output/<area>/postprocessed/<name>/water (default: output/<area>/redraws/<name>)")
    ap.add_argument("--renders", default="renders",
                    help="renders folder the drawing was made from, under output/<area>/ (default renders)")
    ap.add_argument("--out", help="folder for first_look.json and first_look_copied.png (default: "
                    "output/<area>/joint/<name>, beside the run's call.json and result.json)")
    ap.add_argument("--max-shift", type=int, default=MAX_SHIFT_PX,
                    help="px a frame may sit off its render (default %(default)s)")
    ap.add_argument("--max-seam-over", type=float, default=MAX_SEAM_OVER,
                    help="how far the seam ratio may lie above the renders' own, border by border, at the median "
                    "(default %(default)s)")
    ap.add_argument("--max-frame-seam-over", type=float, default=MAX_FRAME_SEAM_OVER,
                    help="the same for one frame's own borders, at their median (default %(default)s)")
    ap.add_argument("--max-copied", type=float, default=MAX_COPIED,
                    help="share of a frame that may lie in copied areas (default %(default)s, which is 5 %%)")
    args = ap.parse_args(argv)

    cfg = load_config()
    cells = {f.name: (f.col, f.row) for f in area_setup(cfg)[2]}
    frame_dir = Path(args.frames) if args.frames else area_dir(cfg, "redraws", args.name)
    render_dir = area_dir(cfg, args.renders)
    run_dir = area_dir(cfg, "joint", args.name)
    result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").exists() else None
    if result is None and (run_dir / "call.json").exists() and not args.frames:
        ap.error(f"{args.name} is started but not collected (no result.json in {relative(run_dir)}): run "
                 "scripts/15_joint_sample.py --collect first")
    if not frame_dir.is_dir():
        ap.error(f"no drawn frames: {relative(frame_dir)} is not a folder")
    # A run beside a known band draws only some of the lattice's frames, and its result says which
    expected = sorted((result or {}).get("decoded_frames") or cells)
    strangers = [n for n in expected if n not in cells]
    if strangers or not expected:
        ap.error(f"{len(strangers)} frame(s) of the run are not on {cfg['name']}'s lattice of {len(cells)}, e.g. "
                 f"{strangers[:3]}: is PM_AREA the run's area?")

    report, maps = look(expected, cells, frame_dir, render_dir, args.max_shift, args.max_seam_over, args.max_copied,
                        args.max_frame_seam_over)
    report = {"area": cfg["name"], "run": args.name, "frames_dir": relative(frame_dir),
              "renders_dir": relative(render_dir), **report}
    if result is not None:
        report["run_facts"] = {**{k: result[k] for k in RUN_FACTS if k in result}, "settings": result.get("settings"),
                               "prompt": result.get("prompt"), "sigmas": len(result.get("sigmas") or [])}
        print(f"{cfg['name']} / {args.name}: {report['run_facts']}")
    else:
        print(f"{cfg['name']} / {args.name}: no result.json in {relative(run_dir)}, so every frame of the lattice "
              "is expected")
    print(f"frames {report['frames_dir']}, renders {report['renders_dir']}")
    for line in table(report):
        print(line)
    # After the verdict, and no part of it: the exit code below reads report["fails"] alone. The section is made
    # under a guard, and the table's two files are written before a line of it is printed
    report["rim_against_middle"], section = rim_section(report, cells, frame_dir, render_dir)
    out = Path(args.out) if args.out else run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "first_look.json").write_text(json.dumps(report, indent=1) + "\n")
    picture(maps, {n: cells[n] for n in expected}, report).save(out / "first_look_copied.png")
    for line in section:
        print(line)
    print(f"-> {out / 'first_look.json'}, {out / 'first_look_copied.png'}")
    return 1 if report["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
