"""Continue a trolley's rails along its street on the finished frames.

The render has the trolley's two rails painted into the roadway (the scene
build's "rail_paint": pixelmedia.railpaint). The model draws them along
part of the street and can stop in mid-street: drawing 4 of Media (Nov. 26,
2026) drew State Street's rails along the eastern 718 m and left the
western 405 m to the line's end a plain street (review of round T4). This
step paints the missing rails onto the finished frames, as the water step
repaints water: nothing is drawn by a model. The rules and the look are in
src/pixelmedia/railrepaint.py: a rail is painted only where the rail paint
lays one in a roadway, the render shows it, the drawing shows roadway
there and does not show the rail already.

It reads the frames of one stage of a run and writes its own stage beside
it: output/<area>/postprocessed/<prompt>/<stage>/<frame>.png for every
frame the stage read has, a frame without a change byte for byte as it was
read; mosaic.png, pasted from those files as the water step pastes it (not
for a region run, whose known band has no frames here); and report.json,
which says what was painted where, stretch by stretch, and why the rest of
the planned rails was not.

Usage: PM_AREA=media_borough .venv/bin/python scripts/10c_repaint_rails.py --prompt <run>
           [--from-stage water] [--stage rails] [--way band] [--renders DIR]

--from-stage is the stage read (default water, the water step's), --stage
the one written (default rails). The stage read is never written, nor is
the water step's (water, water_band); a folder that is there already is
written again only when an earlier run of this script wrote it under the
same name (its report.json says so): a trial takes a name of its own, as
rails_trial_a. --way picks what is laid down (railrepaint.WAYS; the
default is the one chosen by looking). --renders names the folder of the
renders the drawing was made from when the area has been rendered again
since (default: the area's renders).

Places are in mosaic pixels as the water step has them: screen pixels less
the corner of the lattice rectangle (pixelmedia.regions.mosaic_origin).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from pixelmedia import railpaint, railrepaint, waterpaint
from pixelmedia.projection import REPO_ROOT, area_dir, area_setup, load_config
from pixelmedia.regions import mosaic_origin

STEP = "10c_repaint_rails"
DEFAULT_STAGE = "rails"
DEFAULT_FROM = "water"
# The stage folders of the water step: never written here, in any letters (a Mac's file system does not tell
# capitals from small letters, and Water would be the folder water/ itself)
WATER_STEPS = ("water", "water_band")
# What a window of the map holds round the samples of a stretch: more than the 8 px a sample's state reads
PAD = 16
# Where nothing is painted whatever the pictures show: the building masks grown as the water step grows them
# (waterpaint.grow: a window of 5 px, 2 px to each side), and the rendered canopies grown by a window of
# CANOPY_GROW px, 1 px to each side: the discs are rasterised from pixel centres, half a pixel to the lower
# right of where the camera puts a canopy, and a pixel of a canopy's upper left rim was left open
CANOPY_GROW = 3
# The layout's sizes among the options a config may give the rail paint (the others are colours and the bed's edge)
LAYOUT_SIZES = ("gauge_m", "tram_gauge_m", "rail_m", "sleeper_m", "pitch_m", "bed_half_m")


class Frames:
    """Any rectangle of the mosaic from per-frame PNGs, as the water step's
    FrameReader reads it: the frames that have a file in `folder`, each
    read once."""

    def __init__(self, folder, frames, size, mode="RGB"):
        self.folder, self.size, self.mode = Path(folder), size, mode
        self.by_cell = {(f.col, f.row): f for f in frames if (self.folder / f"{f.name}.png").exists()}
        self.cache = {}

    def frame(self, col, row):
        """The frame of a lattice cell as an array (None: no such frame)."""
        if (col, row) not in self.by_cell:
            return None
        if (col, row) not in self.cache:
            path = self.folder / f"{self.by_cell[(col, row)].name}.png"
            self.cache[(col, row)] = np.asarray(Image.open(path).convert(self.mode)).copy()
        return self.cache[(col, row)]

    def cells(self, x0, y0, w, h):
        """((col, row), window slices, frame slices) of every lattice cell a rectangle reaches into."""
        s = self.size
        for row in range(y0 // s, (y0 + h - 1) // s + 1):
            for col in range(x0 // s, (x0 + w - 1) // s + 1):
                ax, ay = max(x0, col * s), max(y0, row * s)
                bx, by = min(x0 + w, col * s + s), min(y0 + h, row * s + s)
                if ax < bx and ay < by:
                    yield ((col, row), (slice(ay - y0, by - y0), slice(ax - x0, bx - x0)),
                           (slice(ay - row * s, by - row * s), slice(ax - col * s, bx - col * s)))

    def region(self, x0, y0, w, h):
        """The rectangle's pixels; black where no frame is."""
        out = np.zeros((h, w, 3) if self.mode == "RGB" else (h, w), np.uint8)
        for cell, window, inside in self.cells(x0, y0, w, h):
            image = self.frame(*cell)
            if image is not None:
                out[window] = image[inside]
        return out

    def shown(self, x0, y0, w, h):
        """Which pixels of the rectangle lie in a frame that has a file."""
        out = np.zeros((h, w), bool)
        for cell, window, _ in self.cells(x0, y0, w, h):
            out[window] = cell in self.by_cell
        return out

    def put(self, x0, y0, pixels, where):
        """Write a rectangle's pixels back into the frames held in memory, where `where` says."""
        for cell, window, inside in self.cells(x0, y0, *pixels.shape[1::-1]):
            image = self.frame(*cell)
            if image is not None:
                image[inside][where[window]] = pixels[window][where[window]]


def scene_canopies(cfg, cam, x_origin, y_origin, size):
    """canopies(gx, gy, w, h) -> bool mask of the rendered tree canopies in
    a mosaic view, as the water step has them: the scene's trees as the
    discs the renderer draws (waterpaint.tree_discs), bucketed by lattice
    cell so a view only looks at its neighbourhood."""
    from pixelmedia.scenes import scene_paths

    seen, trees = set(), []
    for rel in scene_paths(cfg):
        for t in json.loads((REPO_ROOT / rel).read_text())["trees"]:
            if tuple(t) not in seen:
                seen.add(tuple(t))
                trees.append(t)
    buckets = {}
    for d in waterpaint.tree_discs(trees, cam, x_origin, y_origin):
        buckets.setdefault((int(d[0] // size), int(d[1] // size)), []).append(d)

    def canopies(gx, gy, w, h):
        near = [d for cx in range(int(gx // size) - 1, int((gx + w) // size) + 2)
                for cy in range(int(gy // size) - 1, int((gy + h) // size) + 2) for d in buckets.get((cx, cy), [])]
        return waterpaint.tree_mask(near, gx, gy, w, h)

    return canopies


def layout_sizes(cfg) -> dict:
    """The sizes the area's build gave the rail paint ("rail_paint": true,
    its own; or an object of its options, checked as the build checks
    them), as railpaint.layout takes them: the rails are planned where the
    build painted them. SystemExit for an area whose build paints no
    rails: the render shows none, and there is nothing to continue."""
    setting = cfg.get("rail_paint")
    if setting is None or setting is False:
        raise SystemExit(f'{cfg["name"]}: the area\'s build paints no rails ("rail_paint" is not set): the render shows '
                         "none in its streets, and there is nothing to continue")
    if setting is True:
        return {}
    if not isinstance(setting, dict):
        raise SystemExit(f'"rail_paint" must be true or an object of options, not {setting!r}')
    options = railpaint.checked(setting)
    return {name: options[name] for name in LAYOUT_SIZES}


def stage_problem(name, from_stage) -> str | None:
    """Why `name` cannot be the stage folder this script writes, or None
    when it can: it is the name of one folder under
    output/<area>/postprocessed/<prompt>/, it is not the stage that is
    read, and it is not a folder of the water step's, in any letters."""
    if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\\" in name or name != name.strip():
        return "it must be the name of one folder, without a path"
    if name.casefold() == str(from_stage).casefold():
        return "it is the stage that is read: the finished frames are not written over"
    if name.casefold() in WATER_STEPS:
        return f"{name} is a folder of the water step's (scripts/10_repaint_water.py), and the tile builder reads it as that"
    return None


def stage_taken(folder, name) -> str | None:
    """Why the stage folder `folder` cannot be written under the name
    `name`, or None when it can: a folder that is not there yet, an empty
    one, and one that an earlier run of this script wrote under this very
    name (its report.json says "step" and "stage"). Any other folder that
    is there belongs to another step and is not written over."""
    if not folder.exists():
        return None
    if not folder.is_dir():
        return f"{folder} is there and is no folder"
    if not any(folder.iterdir()):
        return None
    try:
        said = json.loads((folder / "report.json").read_text())
    except (OSError, ValueError):
        said = {}
    if isinstance(said, dict) and said.get("step") == STEP and said.get("stage") == name:
        return None
    return (f"{folder} is there already and is not an earlier run of this step under this name (no report.json in "
            f'it that says "step": "{STEP}", "stage": "{name}"): nothing is written over; take another name, or '
            "delete the folder if it is what a stopped run left")


def place(x, y, size) -> str:
    """'frame_cc_rr (x,y)': a mosaic pixel as a frame's own."""
    return f"frame_{int(x // size):02d}_{int(y // size):02d} ({int(x % size)},{int(y % size)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, help="the run whose finished frames are repainted")
    ap.add_argument("--from-stage", default=DEFAULT_FROM,
                    help=f"the stage folder read, output/<area>/postprocessed/<prompt>/<stage>/ (default {DEFAULT_FROM})")
    ap.add_argument("--stage", default=DEFAULT_STAGE,
                    help=f"the stage folder written beside it (default {DEFAULT_STAGE}); a folder that is there "
                    "already is written again only if an earlier run of this script wrote it under that name")
    ap.add_argument("--way", choices=list(railrepaint.WAYS), default=railrepaint.WAY,
                    help="what is laid down (pixelmedia.railrepaint.WAYS): the dots alone, the dots on their faint "
                    f"line, or those with the strip between the rails (default {railrepaint.WAY})")
    ap.add_argument("--renders", help="the folder of the renders the drawing was made from, when the area has been "
                    "rendered again since (default: the area's renders)")
    args = ap.parse_args()
    if stage_problem(args.stage, args.from_stage):
        ap.error(f"--stage {args.stage!r}: {stage_problem(args.stage, args.from_stage)}")

    cfg = load_config()
    from_dir = area_dir(cfg, "postprocessed", args.prompt, args.from_stage)
    out_dir = area_dir(cfg, "postprocessed", args.prompt, args.stage)
    taken = stage_taken(out_dir, args.stage)
    if taken:
        raise SystemExit(f"--stage {args.stage}: {taken}")  # before anything is written
    sizes = layout_sizes(cfg)
    frame, cam, frames = area_setup(cfg)
    size = cfg["camera"]["frame_px"]
    x_origin, y_origin = mosaic_origin(frames)
    drawing = Frames(from_dir, frames, size)
    todo = [f for f in frames if (f.col, f.row) in drawing.by_cell]
    if not todo:
        raise SystemExit(f"no frame of the area in {from_dir}: nothing to repaint (is --from-stage the stage's name?)")
    render_dir = Path(args.renders) if args.renders else area_dir(cfg, "renders")
    renders = Frames(render_dir, todo, size)
    masks = Frames(area_dir(cfg, "masks"), todo, size, "L")
    missing = [f.name for f in todo if (f.col, f.row) not in renders.by_cell or (f.col, f.row) not in masks.by_cell]
    if missing:
        raise SystemExit(f"{len(missing)} frames of {from_dir} have no render in {render_dir} or no building mask in "
                         f"{area_dir(cfg, 'masks')}, e.g. {missing[:3]}: without them nothing says where a rail shows")
    canopies = scene_canopies(cfg, cam, x_origin, y_origin, size)

    def to_px(e, n):
        sx, sy = cam.world_to_screen(e, n, 0.0)
        return np.asarray(sx) - x_origin, np.asarray(sy) - y_origin

    lines = railpaint.area_lines(cfg)
    stretches = railrepaint.street_rails(lines["tracks"], lines["roads"], to_px, **sizes)
    counts = {name: 0 for code, name in railrepaint.STATES.items() if code != railrepaint.OFF}
    painted, totals = [], {"pixels": 0, "band_px": 0, "line_px": 0, "dot_px": 0}
    for stretch in stretches:
        x, y = stretch["x"], stretch["y"]
        kept = np.zeros(x.shape, bool)
        for r in (0, 1):
            kept[r] = [(int(a // size), int(b // size)) in drawing.by_cell for a, b in zip(x[r], y[r])]
        kept &= stretch["road"]
        if not kept.any():
            continue  # a stretch no frame shows
        gx, gy = int(np.floor(x[kept].min())) - PAD, int(np.floor(y[kept].min())) - PAD
        w, h = int(np.ceil(x[kept].max())) + PAD + 1 - gx, int(np.ceil(y[kept].max())) + PAD + 1 - gy
        before = drawing.region(gx, gy, w, h)
        keep_out = waterpaint.grow(masks.region(gx, gy, w, h) > 127) | waterpaint.grow(canopies(gx, gy, w, h), CANOPY_GROW)
        after, states, report = railrepaint.repaint(stretch, renders.region(gx, gy, w, h), before, keep_out,
                                                    drawing.shown(gx, gy, w, h), (gx, gy), args.way)
        for code, name in railrepaint.STATES.items():
            if code != railrepaint.OFF:
                counts[name] += int((states == code).sum())
        if after is not before:
            drawing.put(gx, gy, after, (after != before).any(axis=2))
        for key in totals:
            totals[key] += report[key]
        for run in report["painted"]:
            r, a, b = run["rail"], run["from"], run["to"]
            painted.append({"route": stretch["route"], "rail": ("left", "right")[r],
                            "from": place(x[r][a], y[r][a], size), "to": place(x[r][b - 1], y[r][b - 1], size),
                            "px": run["px"], "m": round(float(stretch["m"][b - 1] - stretch["m"][a]), 1),
                            "dots": run["dots"]})

    out_dir.mkdir(parents=True, exist_ok=True)
    changed = {}
    for f in todo:
        source = from_dir / f"{f.name}.png"
        now = drawing.cache.get((f.col, f.row))
        px = 0 if now is None else int((now != np.asarray(Image.open(source).convert("RGB"))).any(axis=2).sum())
        if px:
            Image.fromarray(now).save(out_dir / f"{f.name}.png")
            changed[f.name] = px
        else:
            shutil.copyfile(source, out_dir / f"{f.name}.png")  # byte for byte as it was read
    whole = len(todo) == len(frames)
    if whole:
        # the mosaic as the water step pastes it, from the files this stage now holds
        cols = max(f.col for f in frames) + 1
        rows = max(f.row for f in frames) + 1
        mosaic = Image.new("RGB", (cols * size, rows * size))
        for f in frames:
            mosaic.paste(Image.open(out_dir / f"{f.name}.png"), (f.col * size, f.row * size))
        mosaic.save(out_dir / "mosaic.png")
    planned = sum(counts.values())
    report = {
        "step": STEP, "stage": args.stage, "from_stage": args.from_stage, "run": args.prompt, "way": args.way,
        "renders": str(render_dir.relative_to(REPO_ROOT)) if render_dir.is_relative_to(REPO_ROOT) else str(render_dir),
        "frames_written": len(todo), "frames_changed": changed, "frames_unchanged": len(todo) - len(changed),
        "pixels_changed": sum(changed.values()),
        "pixels_by_what": {"dots": totals["dot_px"], "line": totals["line_px"], "strip between the rails": totals["band_px"]},
        # every sample of a planned rail in a roadway that a frame shows (one map pixel of one rail), by what it is
        "rail_px": {"planned": planned, **counts},
        # what was painted where: every stretch of one rail, from its first sample to its last
        "stretches": painted,
        "rule": {name: getattr(railrepaint, name) for name in (
            "RENDER_CONTRAST", "RENDER_CHROMA", "RENDER_OUTSIDE_PX", "RENDER_VOTE", "DRAWN_CONTRAST", "DRAWN_ALONG",
            "DRAWN_REACH_PX", "DRAWN_BESIDE_PX", "ROAD_LUMA", "ROAD_CHROMA", "ROAD_FLAT", "ROAD_ALIKE", "MIN_RUN_PX",
            "DOT_PITCH_PX", "DOT_PX", "DOT_RGB", "DOT_MIN_COVER", "LINE_STRENGTH", "BAND_RGB", "BAND_STRENGTH",
            "BAND_INSET_PX")},
        "building_masks_grown_px": 2, "canopies_grown_px": CANOPY_GROW // 2, "layout_sizes": sizes,
        "mosaic_png": "pasted from this stage's frames" if whole else "skipped (frames without a file in the stage read)",
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("stretches", "rule")}, indent=2))
    print(f"{len(painted)} stretches of rail painted; the list is in {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
