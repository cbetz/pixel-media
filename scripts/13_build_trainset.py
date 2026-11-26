"""Build the training pairs (render -> pixel art) a style is taught from, with
Gemini 3 Pro Image as the teacher.

The area is PM_AREA's (pixelmedia.projection.load_config). What differs from
area to area stands in PROFILES below and can be given as arguments: the
prompt version (--prompt), the frames held out of the set (--held-out) and
the QA rule (--qa). The parent project built its set on Old City with prompt
redraw_v3, columns 4 and 5 held out and the flat-share rule; Media Borough
uses redraw_v5, four held-out frames and the copy rule. An area without a
profile is planned by the parent's in a dry run, which says so; a paid run
of it needs --prompt and --held-out. Every pair records its source and its
prompt version in the manifest, so that a style can be taught again on other
targets later. Training a model on Gemini's outputs
touches the Gemini API terms (see pixelmedia/gemini.py and the README): the
owner of the map decides that, not this script.

Views (pixelmedia.trainset_views.plan), all on drawn frames, none touching a
held-out frame:
  lattice  the area's frames. A frame that already has a redraw of this
           prompt version (scripts/07_redraw.py: output/<area>/redraws/
           <prompt>/) is taken from there and costs no call
  shift    1,024 px views every half frame, starting a quarter frame in
  zoom     the 4 quarters of each frame rendered at 2x detail (tiny.london's
           trick: on a quarter the model redraws rather than copies)
Views that are more than 85% water are skipped. Shifted and 2x views are
rendered afresh from the area's scene in headless Chromium (the scene files
in data/processed are read, nothing is built or written there).

The prompt of every view is the prompt file with one water sentence, from
the water the area's render shows (pixelmedia.teacher_prompt, as
scripts/07_redraw.py builds it). What a call sends is the view's control
picture and that prompt, and nothing else (pixelmedia.gemini.request).

Water. An area whose water repaint paints its river (the parent's areas)
has every target's water repainted (pixelmedia.waterpaint), so that the
style learns one water; its lattice targets are the repainted frames of
scripts/10_repaint_water.py. An area that leaves its river out
("repaint_river": false, Media) keeps the teacher's water in its targets.

QA of a target (pixelmedia.trainset_views.judge): "flat", the parent's
(registration shift <= 2 px, flat share >= 0.30), or "copy" (shift <= 2 px,
copied share <= 0.20, the answer at the frame's size and readable). A
failing target is redrawn once more; a second failure is rejected and kept
in rejected/ with the reason. Flags for the eye (trainset_views.pair_flags)
fail nothing: they are printed under each pair on the contact sheets, the
most-flagged pairs first. Every teacher picture has to be looked at before
it is taught; --strike drops a pair, --redo sends its view again.

Spending guards: --dry-run prints every view it would send (id, kind, box,
water share and sentence, cost; --prompts adds the full prompts) and the
total; it needs no key, sends nothing, renders nothing and writes no file.
--max-calls caps the calls of one run and is counted before each call,
second tries included (0: no call, no key; pictures on disk are still taken
up and the sheets built). A failure that would fail every later call (no
quota, a model name the service does not know, a key it refuses) stops the
run with one line, and so do --stop-after-rejects rejected tries in a row.
Every run that made a call appends one line to output/teacher_runs.jsonl:
the calls made and the dollars by this script's figure.

Writes output/<area>/trainset/{control,target,raw,rejected}/<id>.png,
manifest.jsonl, plan.json and contact sheets in sheets/ (--out names another
folder, for a try-out). Resumable: finished ids are skipped.

Usage:
  PM_AREA=media_borough .venv/bin/python -B scripts/13_build_trainset.py --dry-run
  PM_AREA=media_borough .venv/bin/python -B scripts/13_build_trainset.py [--workers 4] [--max-calls 160]
"""

import argparse
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from pixelmedia import gemini, teacher_prompt, waterpaint
from pixelmedia import trainset_views as tv
from pixelmedia.browser_render import frame_faults, frame_limits, texture_fault
from pixelmedia.projection import REPO_ROOT, area_dir, area_setup, load_config
from pixelmedia.qa import flat_share, registration_shift
from pixelmedia.regions import mosaic_origin
from pixelmedia.scenes import scene_paths
from pixelmedia.water import water_screen_geometry, water_share

MAX_WATER = 0.85
TRIES = 2  # a view is sent at most twice: a failing target is redrawn once

# What an area's set is made with unless the arguments say otherwise. The frames from column "held_out_from_col"
# on and the "held_out_frames" are kept out of the set with every view that touches them, and are never sent
# to the teacher.
PROFILES = {
    # The parent project's set (141 pairs, Nov. 2026): training columns 0-3 (nothing in the set reaches past
    # mosaic x 4,096); columns 4-5 (riverfront and Society Hill) held out for evaluation
    "oldcity": {"prompt": "redraw_v3", "held_out_from_col": 4, "qa": tv.QA_FLAT},
    "media_borough": {"prompt": "redraw_v5",
                      "held_out_frames": ["frame_04_03", "frame_07_04", "frame_02_03", "frame_05_06"],
                      "qa": tv.QA_COPY},
}
# What the script did for whatever area it was handed before areas had profiles. An area without a profile is
# shown with it in a dry run and by plan_views; a paid run of such an area needs --prompt and --held-out
PARENTS_PROFILE = PROFILES["oldcity"]

# The names this script always had for them (tests/test_repaint_water.py asks for the first by this name)
frustum = tv.frustum


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="print every view that would be sent (id, kind, box, water sentence, cost) and the total; "
                         "send nothing, read no key, render nothing, write no file")
    ap.add_argument("--prompts", action="store_true", help="with --dry-run: print each view's full prompt as well")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-calls", type=int, default=160,
                    help="most calls this run makes, counted before each call, second tries included")
    ap.add_argument("--prompt", help="prompt file name in prompts/, without .txt (default: the area's profile)")
    ap.add_argument("--held-out", nargs="*", default=None, metavar="FRAME",
                    help="frames kept out of the set with every view that touches them (default: the area's "
                         "profile; given without a name: nothing is held out)")
    ap.add_argument("--qa", choices=[tv.QA_FLAT, tv.QA_COPY], help="the QA rule (default: the area's profile)")
    ap.add_argument("--only", nargs="+", metavar="ID", help="only these views of the set")
    ap.add_argument("--kinds", nargs="+", choices=tv.KINDS, help="only views of these kinds")
    ap.add_argument("--out", help="folder for the set instead of output/<area>/trainset/ (for try-outs)")
    ap.add_argument("--run-log", help="file the run's line is appended to instead of output/teacher_runs.jsonl")
    ap.add_argument("--stop-after-rejects", type=int, default=6, metavar="N",
                    help="stop the run after N rejected tries in a row (0: never); every second try is a call")
    ap.add_argument("--sheets", action="store_true", help="only build the contact sheets again; no call")
    ap.add_argument("--strike", nargs="+", metavar="ID", help="drop these pairs from the set (kept in rejected/)")
    ap.add_argument("--redo", nargs="+", metavar="ID",
                    help="set these pairs aside (kept in rejected/) and send their views again")
    ap.add_argument("--reason", default="", help="why --strike or --redo pairs are set aside (logged)")
    return ap.parse_args(argv)


def shown(path) -> str:
    """A path as a person reads it: from the repository's root when it lies in it."""
    try:
        return str(Path(path).relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def area_profile(cfg, frames, args=None, parents_default=False) -> dict:
    """{"prompt", "held_out" (frame names), "qa", "note"} of an area: its
    entry in PROFILES, with the arguments in its place where they are given.

    An area without an entry needs --prompt and --held-out: a set with the
    wrong frames held out is not paid for by oversight. With
    parents_default (a dry run, plan_views) such an area is shown with
    PARENTS_PROFILE instead, and "note" says so."""
    entry = PROFILES.get(cfg["name"])
    prompt = getattr(args, "prompt", None)
    held = getattr(args, "held_out", None)
    rule = getattr(args, "qa", None)
    note = ""
    if entry is None and (prompt is None or held is None):
        missing = (f"{cfg['name']} has no training-set profile (PROFILES in scripts/13_build_trainset.py: "
                   f"{', '.join(PROFILES)})")
        if not parents_default:
            raise SystemExit(f"{missing}: give --prompt and --held-out (--held-out without a name holds nothing "
                             "out), or add a profile. Nothing was sent.")
        entry = PARENTS_PROFILE
        note = (f"{missing}: shown with the parent project's (prompt {entry['prompt']}, the frames from column "
                f"{entry['held_out_from_col']} on held out, QA rule {entry['qa']}) where no argument says otherwise; a "
                "paid run needs --prompt and --held-out")
    entry = entry or {}
    if held is None:
        names = entry.get("held_out_frames", ())
        first = entry.get("held_out_from_col")
        held = [f.name for f in frames if f.name in names or (first is not None and f.col >= first)]
        unknown = sorted(set(names) - {f.name for f in frames})
        if unknown:
            raise SystemExit(f"the profile of {cfg['name']} holds out {', '.join(unknown)}, which are not frames of "
                             "the area. Nothing was sent.")
    return {"prompt": prompt or entry["prompt"], "held_out": list(held), "qa": rule or entry.get("qa", tv.QA_FLAT),
            "note": note}


def plan_views(cfg, frames, held_out=None):
    """Every view of the set as (id, kind, gx0, gy0, span) in mosaic px; span
    is the view's width in mosaic px (1,024 at 1x, 512 for a 2x quarter).
    held_out: frame names (default: the area's profile, or the parent's for
    an area without one)."""
    if held_out is None:
        held_out = area_profile(cfg, frames, parents_default=True)["held_out"]
    return [v.as_tuple() for v in tv.plan(frames, cfg["camera"]["frame_px"], held_out).views]


def repaints_water(cfg) -> bool:
    """Does a target of this area get its water repainted? The repaint of a
    target is the river's (waterpaint.water_mask over the NHD polygons, with
    the colour model of scripts/10_repaint_water.py's report), so it follows
    the area's "repaint_river": true unless the config says false."""
    return cfg.get("repaint_river", True) is not False


def make_renderer(scene_rel: str, size: int):
    """The renderer of the area's scene (headless Chromium; tests put a stand-in here)."""
    return tv.ViewRenderer(scene_rel, size)


def read_manifest(path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def pair_states(rows) -> dict:
    """{id: {"ok": the row of its passing target or None, "rejections": n,
    "struck": bool, "set_aside": bool}} from the manifest's rows in order. A
    "set_aside" row (--redo) voids what came before it; a "struck" row
    (--strike) ends the pair. Rows of errors change nothing: such a view is
    tried again."""
    states = {}
    for r in rows:
        s = states.setdefault(r["id"], {"ok": None, "rejections": 0, "struck": False, "set_aside": False})
        status = r.get("status")
        if status == "ok":
            s["ok"] = r
        elif status == "rejected":
            s["rejections"] += 1
        elif status == "set_aside":
            s.update(ok=None, rejections=0, struck=False, set_aside=True)
        elif status == "struck":
            s.update(ok=None, struck=True)
    return states


def is_done(state) -> bool:
    """Finished = a passing target, TRIES QA rejections, or struck. Errored
    views (e.g. rate limits) are tried again on the next run."""
    return bool(state and (state["ok"] or state["struck"] or state["rejections"] >= TRIES))


def render_problem(src: Path) -> str | None:
    """Why a picture cannot be sent, or None (as scripts/07_redraw.py: the
    file is missing, is no PNG, or holds more than a picture)."""
    if not src.exists():
        return f"has no render ({shown(src)}): run scripts/06_render.py"
    try:
        extra = gemini.png_extra_chunks(src.read_bytes())
    except ValueError as exc:
        return f"has a render that cannot be read ({shown(src)}: {exc})"
    if extra:
        return f"has a render that holds more than a picture ({shown(src)}: {', '.join(extra)})"
    return None


def build_sheets(out: Path, rule: str, tile: int = tv.SHEET_TILE_PX) -> list:
    """The contact sheets of every passing pair in `out`, most-flagged first."""
    ok = [s["ok"] for s in pair_states(read_manifest(out / "manifest.jsonl")).values() if s["ok"]]
    ok.sort(key=lambda r: (-len(r.get("flags") or []), r["id"]))
    pairs = []
    for r in ok:
        flags = r.get("flags")
        numbers = [f"shift {tuple(r['registration_shift'])}" if r.get("registration_shift") is not None else "",
                   (f"copied {r['copied_share']}" if r.get("copied_share") is not None
                    else f"flat {r.get('flat_share')}"),
                   "flags not measured" if flags is None else f"{len(flags)} flag{'s' if len(flags) != 1 else ''}"]
        pairs.append({"id": r["id"], "control": out / "control" / f"{r['id']}.png",
                      "target": out / "target" / f"{r['id']}.png", "flags": flags or [],
                      "head": f"{r['id']}   render | target   " + "   ".join(n for n in numbers if n)})
    sheets = out / "sheets"
    if sheets.exists():
        for old in sheets.glob("sheet_*.jpg"):
            old.unlink()
    return tv.contact_sheets(pairs, sheets, tile) if pairs else []


def main(argv=None):
    args = parse_args(argv)
    dry = args.dry_run
    cfg = load_config()
    frame, cam, frames = area_setup(cfg)
    size = cfg["camera"]["frame_px"]
    mpp = cfg["camera"]["meters_per_pixel"]
    # Views are placed in mosaic px (col * size, row * size): their screen
    # origin is the corner of lattice cell (0, 0), kept or not
    x_origin, y_origin = mosaic_origin(frames)
    prof = area_profile(cfg, frames, args, parents_default=dry)
    prompt_version, rule = prof["prompt"], prof["qa"]
    try:
        plan = tv.plan(frames, size, prof["held_out"])
    except ValueError as exc:
        raise SystemExit(f"--held-out: {exc} (its frames are named like {frames[0].name}). Nothing was sent.") from None
    out = Path(args.out) if args.out else area_dir(cfg, "trainset")
    manifest_path = out / "manifest.jsonl"
    run_log = Path(args.run_log) if args.run_log else REPO_ROOT / "output" / "teacher_runs.jsonl"

    if args.sheets:
        written = build_sheets(out, rule)
        print(f"{len(written)} contact sheets in {shown(out / 'sheets')}; nothing was sent")
        return

    template_path = REPO_ROOT / "prompts" / f"{prompt_version}.txt"
    if not template_path.exists():
        raise SystemExit(f"no prompt file {shown(template_path)}: --prompt names a file in prompts/, without .txt")
    template = template_path.read_text()
    if "{water_sentence}" not in template:
        raise SystemExit(f"{shown(template_path)} has no {{water_sentence}} in it: it is no teacher prompt. "
                         "Nothing was sent.")
    try:
        # an area with a river: the fetched layer, by the function this script always read it with
        # (teacher_prompt.water_shapes calls the same); an area that paints its water: the build's bodies
        if teacher_prompt.water_kind(cfg) == teacher_prompt.RIVER:
            shapes, kind = water_screen_geometry(cfg, frame, cam), teacher_prompt.RIVER
        else:
            shapes, kind = teacher_prompt.water_shapes(cfg, frame, cam)
    except FileNotFoundError as exc:
        raise SystemExit(f"{exc}: the water sentence of {cfg['name']} needs {teacher_prompt.water_source(cfg)}. "
                         "Nothing was sent.") from None

    # The set: every planned view with its water share and sentence; mostly-water views are left out
    views, too_wet = [], []
    for v in plan.views:
        share = water_share(shapes, x_origin + v.gx, y_origin + v.gy, v.span)
        if v.kind != tv.LATTICE and share > MAX_WATER:
            too_wet.append(v)
            continue
        views.append((v, share, teacher_prompt.water_sentence(share, kind)))
    in_set = {v.id for v, _, _ in views}
    held_ids = {v.id for v in plan.held_out}

    def refuse(ids, what):
        held = sorted(set(ids) & held_ids)
        if held:
            raise SystemExit(f"{what}: {', '.join(held)} {'is' if len(held) == 1 else 'are'} held out and never "
                             "sent. Nothing was sent.")
        unknown = sorted(set(ids) - in_set)
        if unknown:
            raise SystemExit(f"{what}: not views of the set of {cfg['name']}: {', '.join(unknown)} (ids are like "
                             f"{views[0][0].id}). Nothing was sent.")

    for ids, what in ((args.only, "--only"), (args.strike, "--strike"), (args.redo, "--redo")):
        if ids:
            refuse(ids, what)

    states = pair_states(read_manifest(manifest_path))

    # Pairs the eye threw out: set aside (never deleted), with the reason in the manifest
    for ids, status in ((args.strike, "struck"), (args.redo, "set_aside")):
        for vid in ids or []:
            state = states.get(vid) or {}
            # a pair is struck; a view is sent again when it has a pair or was rejected (TRIES more tries)
            if not (state.get("ok") or (status == "set_aside" and state.get("rejections"))):
                raise SystemExit(f"{vid} has no passing target in {shown(out)}: nothing to set aside. "
                                 "Nothing was sent.")
            n = len(list((out / "rejected").glob(f"{vid}_*.png"))) + 1
            kept = f"rejected/{vid}_{status}{n}.png"
            if dry:
                print(f"{vid}: its target would be kept as {kept} and the pair "
                      + ("dropped from the set" if status == "struck" else "sent again"))
                continue
            (out / "rejected").mkdir(parents=True, exist_ok=True)
            if (out / "target" / f"{vid}.png").exists():
                (out / "target" / f"{vid}.png").rename(out / kept)
            with manifest_path.open("a") as fh:
                fh.write(json.dumps({"id": vid, "status": status, "rejected_file": kept, "reason": args.reason,
                                     "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
        if ids and not dry:
            states = pair_states(read_manifest(manifest_path))
    redo = set(args.redo or [])
    if args.redo:
        # as scripts/07_redraw.py: a run with --redo sends those views (and --only's), not the rest of the set
        args.only = list(args.only or []) + list(args.redo)
    elif args.strike:
        if not dry:
            written = build_sheets(out, rule)
            print(f"{len(args.strike)} pair{'s' if len(args.strike) != 1 else ''} dropped from the set; "
                  f"{len(written)} contact sheets in {shown(out / 'sheets')}; nothing was sent")
        return

    repaint = repaints_water(cfg)

    def lattice_source(v):
        """Where a lattice frame's picture lies when it was drawn before this run."""
        name = v.id.removeprefix("lattice_")
        if repaint:
            return area_dir(cfg, "postprocessed", prompt_version, "water", f"{name}.png")
        return area_dir(cfg, "redraws", prompt_version, f"{name}.png")

    chosen = [item for item in views
              if (not args.only or item[0].id in args.only) and (not args.kinds or item[0].kind in args.kinds)]
    todo = [item for item in chosen if item[0].id in redo or not is_done(states.get(item[0].id))]
    # A lattice frame drawn before this run is taken from disk: its first try, already paid for. Under the copy
    # rule it is judged like any target, and a picture that was rejected once is not taken a second time
    on_disk = {item[0].id for item in todo if item[0].kind == tv.LATTICE and item[0].id not in redo
               and not (states.get(item[0].id) or {}).get("rejections")
               and not (states.get(item[0].id) or {}).get("set_aside") and lattice_source(item[0]).exists()}
    # An area that repaints its river never sends a lattice frame from here: its lattice targets are the
    # repainted frames of scripts/07 and scripts/10, and a paid run waits for them
    missing = ([item[0].id for item in todo if item[0].kind == tv.LATTICE and item[0].id not in on_disk]
               if repaint else [])
    no_lattice = (f"{len(missing)} lattice frames of {cfg['name']} have no repainted redraw in "
                  f"{shown(area_dir(cfg, 'postprocessed', prompt_version, 'water'))} (first: {missing[0]}): "
                  "run scripts/07_redraw.py and scripts/10_repaint_water.py first") if missing else ""
    if missing and not dry:
        raise SystemExit(no_lattice + ". Nothing was sent.")
    to_call = [item for item in todo if item[0].id not in on_disk and item[0].id not in missing]
    cap = max(args.max_calls, 0)
    price = gemini.PRICE_PER_IMAGE

    counts = {k: sum(1 for v, _, _ in views if v.kind == k) for k in tv.KINDS}
    head = (f"{len(views)} pairs planned: " + ", ".join(f"{k} {counts[k]}" for k in tv.KINDS)
            + f"; {len(plan.held_out)} views held out with {len(plan.held_out_frames)} frames"
            + (f"; {len(too_wet)} left out as more than {MAX_WATER:.0%} water" if too_wet else "")
            + f"; {len(chosen) - len(todo)} done, {len(on_disk)} on disk; ~{len(to_call)} new Gemini calls "
              f"(~${len(to_call) * price:.2f}, plus second tries for QA failures)")

    if dry:
        print("DRY RUN: nothing is sent, no client is made, no key is read, nothing is rendered, no file is written.")
        print(f"area {cfg['name']}; prompt {prompt_version} ({shown(template_path)}); QA rule {rule}; "
              f"targets keep the teacher's water: {'no, repainted' if repaint else 'yes'}; "
              f"the set would go to {shown(out)}")
        print(f"water sentence from: {teacher_prompt.water_source(cfg)}")
        if prof["note"]:
            print(prof["note"])
        print(f"held out, never sent: {', '.join(plan.held_out_frames) or 'no frame'} "
              f"({len(plan.held_out)} views: " + ", ".join(f"{k} {n}" for k, n in plan.counts('held_out').items()
                                                           if k != "total") + ")")
        print(f"not planned: {len(plan.off_lattice)} positions on or over a lattice cell without a frame")
        print(head)
        if no_lattice:
            print(no_lattice + "; a paid run stops until they are there")
        for v, share, sentence in todo:
            if v.id in on_disk:
                print(f"{v.id}: on disk ({shown(lattice_source(v))}): no call"
                      + ("" if repaint else f"; judged by the {rule} rule when the set is built"))
        print()
        problems = [f"{v.id} {why}" for v, _, _ in to_call[:cap] if v.kind == tv.LATTICE
                    and (why := render_problem(area_dir(cfg, "renders", f"{v.id.removeprefix('lattice_')}.png")))]
        if problems:
            raise SystemExit("; ".join(problems) + ". Nothing was sent.")
        for n, (v, share, sentence) in enumerate(to_call[:cap], 1):
            print(f"call {n}: {v.id}  {v.kind}  box ({v.gx}, {v.gy}, {v.span}, {v.span}) mosaic px, {size // v.span}x  "
                  f"water {share * 100:.3f} %  ${price:.3f}  {sentence}")
            if args.prompts:
                control = (shown(area_dir(cfg, "renders", f"{v.id.removeprefix('lattice_')}.png"))
                           if v.kind == tv.LATTICE else "rendered from the area's scene when the set is built")
                print(f"  picture: {control}; model: {gemini.MODEL}; asked for: one image, aspect "
                      f"{gemini.ASPECT_RATIO}, size {gemini.IMAGE_SIZE}")
                prompt = template.replace("{water_sentence}", sentence)
                print(f"  prompt, {len(prompt):,} characters, as it would be sent:")
                print("<<<")
                print(prompt)
                print(">>>")
        left = len(to_call) - min(cap, len(to_call))
        if left:
            print(f"stopping at --max-calls {cap}: {left} more view{'s' if left != 1 else ''} would not be sent "
                  f"({to_call[cap][0].id} first)")
        n, worst = min(cap, len(to_call)), min(cap, TRIES * len(to_call))
        print(f"\n{n} call{'s' if n != 1 else ''} would be made: about ${n * price:.2f} at ${price:.3f} an image "
              f"(this script's figure: standard pricing as checked {gemini.PRICE_CHECKED}). A target that fails QA "
              f"is sent once more: at worst {worst} calls, ${worst * price:.2f}, under --max-calls {cap}. "
              "Nothing was sent.")
        return

    print(head)
    # A paid run makes its client first: without a key it stops here, before a folder is made. --max-calls 0
    # makes none (pictures on disk are still taken up, judged and put on the sheets)
    work_list = [item for item in todo if item[0].id in on_disk] + to_call[:cap]
    client = gemini.make_client() if cap > 0 and work_list else None

    # Every picture this run would send is looked at before the first call (as scripts/07_redraw.py does)
    problems = [f"{v.id} {why}" for v, _, _ in work_list if v.kind == tv.LATTICE
                and (why := render_problem(area_dir(cfg, "renders", f"{v.id.removeprefix('lattice_')}.png")))]
    if problems:
        raise SystemExit("; ".join(problems) + ". Nothing was sent.")

    # Water repaint inputs shared by every view (an area that repaints its river)
    masks = {}
    if repaint:
        report_path = area_dir(cfg, "postprocessed", prompt_version, "water", "report.json")
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        median, threshold = report.get("render_water_median_rgb"), report.get("color_threshold")
        if median is None or threshold is None:
            raise SystemExit(f"the water repaint of {cfg['name']} has no river colour model ({shown(report_path)}): "
                             "its targets cannot be repainted. Run scripts/10_repaint_water.py first, or leave the "
                             'river out in the config ("repaint_river": false). Nothing was sent.')
        nhd_geom = waterpaint.nhd_geometry(cfg, frame, cam, x_origin, y_origin)

    for d in ("control", "target", "raw", "rejected"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({
        "area": cfg["name"], "prompt_version": prompt_version, "qa_rule": rule, "water_repainted": repaint,
        "held_out_frames": list(plan.held_out_frames), "held_out_views": [v.id for v in plan.held_out],
        "pairs_planned": {**counts, "total": len(views)},
        "views": [{"id": v.id, "kind": v.kind, "mosaic_xywh": [v.gx, v.gy, v.span, v.span],
                   "water_share": round(share, 5)} for v, share, _ in views]}, indent=1) + "\n")

    # 1. The control picture of every view this run works on (and, for the repaint, its building mask)
    to_render = [v for v, _, _ in work_list if v.kind != tv.LATTICE
                 and (repaint or not (out / "control" / f"{v.id}.png").exists())]
    for v, _, _ in work_list:
        if v.kind == tv.LATTICE:
            name = v.id.removeprefix("lattice_")
            shutil.copyfile(area_dir(cfg, "renders", f"{name}.png"), out / "control" / f"{v.id}.png")
            if repaint:
                masks[v.id] = np.asarray(Image.open(area_dir(cfg, "masks", f"{name}.png")).convert("L")) > 127
    unsendable = {}
    if to_render:
        scenes = scene_paths(cfg)
        if len(scenes) != 1:
            raise SystemExit(f"{cfg['name']} is rendered in {len(scenes)} tiles: views across them are not built "
                             "here (--kinds lattice takes the frames alone). Nothing was sent.")
        fault = texture_fault(json.loads((REPO_ROOT / scenes[0]).read_text()), REPO_ROOT)
        if fault:
            raise SystemExit(f"{scenes[0]}: {fault}. Nothing was sent.")
        limits = frame_limits(cfg)
        with make_renderer(scenes[0], size) as r:
            for v in to_render:
                fr = tv.frustum(v.gx, v.gy, v.span, x_origin, y_origin, mpp)
                path = out / "control" / f"{v.id}.png"
                if not path.exists():
                    img = r.view(fr, "color")
                    faults = frame_faults(img, limits)
                    if faults:
                        unsendable[v.id] = "the render of this view is not in order: " + "; ".join(faults)
                        continue
                    img.save(path)
                if repaint:
                    masks[v.id] = np.asarray(r.view(fr, "mask").convert("L")) > 127
        print(f"rendered {len(to_render) - len(unsendable)} views")

    lock = threading.Lock()
    calls = {"n": 0, "ok": 0, "rejects_in_a_row": 0, "capped": 0}
    stop = threading.Event()
    stopped = {}

    def log(row):
        with lock, manifest_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def repainted(vid, render, raw, gx, gy, span):
        scale = span / size
        nhd = waterpaint.rasterize_view(nhd_geom, gx, gy, scale, size, size)
        water = waterpaint.water_mask(np.asarray(render), nhd, waterpaint.grow(masks[vid]), median, threshold)
        return Image.fromarray(waterpaint.apply(np.asarray(raw).copy(), water, gx, gy, scale)), int(water.sum())

    def flags_of(render, target, v, share):
        """The flags of a pair. They fail nothing, and neither does a fault in measuring them."""
        try:
            told = waterpaint.rasterize_view(shapes, x_origin + v.gx, y_origin + v.gy, v.span / size, size, size)
            found = tv.pair_flags(render, target, share, told)
            return {"flags": found["flags"], "measures": found["measures"]}
        except Exception as exc:
            return {"flags": None, "flags_error": f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"}

    def work(item):
        v, share, sentence = item
        vid = v.id
        base = {"id": vid, "kind": v.kind, "mosaic_xywh": [v.gx, v.gy, v.span, v.span], "zoom": size / v.span,
                "water_share": round(share, 5), "water_source": kind, "water_sentence": sentence,
                "target_source": gemini.MODEL, "prompt_version": prompt_version, "qa_rule": rule,
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if kind == teacher_prompt.RIVER:
            base["water_share_pwd"] = round(share, 3)
        if vid in unsendable:
            log({**base, "status": "error", "error": unsendable[vid]})
            print(f"{vid}: not sent ({unsendable[vid]})")
            return
        control = out / "control" / f"{vid}.png"
        why = render_problem(control)
        if why:
            log({**base, "status": "error", "error": f"{vid} {why}"})
            print(f"{vid}: not sent ({why})")
            return
        png = control.read_bytes()
        render = Image.open(control).convert("RGB")
        attempt = (states.get(vid) or {}).get("rejections", 0) + 1

        if vid in on_disk:
            src = lattice_source(v)
            origin = shown(src)
            if repaint:
                # The parent's lattice target: the mosaic-level water repaint of an existing frame, taken as it is
                tgt = Image.open(src).convert("RGB")
                tgt.save(out / "target" / f"{vid}.png")
                log({**base, "status": "ok", "origin": f"output/{cfg['name']}/redraws/{prompt_version}/"
                                                       f"{vid.removeprefix('lattice_')}.png",
                     "registration_shift": list(registration_shift(render, tgt)),
                     "flat_share": round(flat_share(np.asarray(tgt)), 3), **flags_of(render, tgt, v, share)})
                return
            tgt, unread = tv.open_picture(src)
            verdict = tv.judge(render, tgt, rule, unread)
            row = {**base, "attempt": attempt, "origin": origin, "on_disk": True,
                   **{k: verdict[k] for k in verdict if k not in ("ok", "reason")}}
            if verdict["ok"]:
                shutil.copyfile(src, out / "target" / f"{vid}.png")
                log({**row, "status": "ok", **flags_of(render, tgt, v, share)})
                measure = (f"copied {verdict.get('copied_share')}" if rule == tv.QA_COPY
                           else f"flat {verdict['flat_share']}")
                print(f"{vid}: ok (on disk, shift {tuple(verdict['registration_shift'])}, {measure})")
                return
            if src.exists():
                shutil.copyfile(src, out / "rejected" / f"{vid}_try{attempt}.png")
            log({**row, "status": "rejected", "reason": verdict["reason"]})
            print(f"{vid}: rejected try {attempt} (on disk: {verdict['reason']})")
            attempt += 1

        prompt = template.replace("{water_sentence}", sentence)
        while attempt <= TRIES:
            if stop.is_set():
                return
            with lock:
                if calls["n"] >= cap:
                    calls["capped"] += 1
                    return
                calls["n"] += 1
            t0 = time.time()
            try:
                raw, returned = gemini.redraw(client, png, prompt, size)
            except Exception as exc:
                # A failure that fails every later call the same way ends the run (no quota, a model name the
                # service does not know, a key it refuses); nothing of the key goes into the manifest
                ending = gemini.failure_kind(exc)
                if ending:
                    stopped.setdefault("kind", ending)
                    stop.set()
                log({**base, "status": "error", "attempt": attempt, "error": gemini.redact(str(exc))[:300]})
                print(f"{vid}: error (try {attempt}) {' '.join(gemini.redact(str(exc)).split())[:200]}")
                return
            with lock:
                calls["ok"] += 1
            raw.save(out / "raw" / f"{vid}_try{attempt}.png")
            tgt, wet = repainted(vid, render, raw, v.gx, v.gy, v.span) if repaint else (raw, None)
            verdict = tv.judge(render, tgt, rule, returned if rule == tv.QA_COPY else None)
            row = {**base, "attempt": attempt, "seconds": round(time.time() - t0, 1),
                   **{k: verdict[k] for k in verdict if k not in ("ok", "reason")}, "returned_size": returned}
            if wet is not None:
                row["water_px_repainted"] = wet
            numbers = (f"shift {tuple(verdict['registration_shift'])}, " if verdict["registration_shift"] else "") + (
                f"copied {verdict.get('copied_share')}" if rule == tv.QA_COPY else f"flat {verdict['flat_share']}")
            if verdict["ok"]:
                tgt.save(out / "target" / f"{vid}.png")
                log({**row, "status": "ok", "origin": shown(out / "raw" / f"{vid}_try{attempt}.png"),
                     **flags_of(render, tgt, v, share)})
                print(f"{vid}: ok (try {attempt}, {numbers})")
                with lock:
                    calls["rejects_in_a_row"] = 0
                return
            tgt.save(out / "rejected" / f"{vid}_try{attempt}.png")
            log({**row, "status": "rejected", "reason": verdict["reason"]})
            print(f"{vid}: rejected try {attempt} ({verdict['reason']})")
            with lock:
                calls["rejects_in_a_row"] += 1
                if args.stop_after_rejects > 0 and calls["rejects_in_a_row"] >= args.stop_after_rejects:
                    stopped.setdefault("rejects", calls["rejects_in_a_row"])
                    stop.set()
            attempt += 1

    try:
        with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
            list(pool.map(work, work_list))
    finally:
        # The run's line: the calls made and the dollars by this script's figure (returned images x price; a
        # call that fails returns no image). Written whatever ended the run, once a call was made
        rows = read_manifest(manifest_path)
        after = pair_states(rows)
        ok_total = sum(1 for s in after.values() if s["ok"])
        if calls["n"]:
            run_log.parent.mkdir(parents=True, exist_ok=True)
            with run_log.open("a") as fh:
                fh.write(json.dumps({
                    "run": f"13_build_trainset {cfg['name']} {prompt_version}", "model": gemini.MODEL,
                    "calls": calls["n"], "images": calls["ok"], "price_per_image_usd": price,
                    "estimated_cost_usd": round(calls["ok"] * price, 2), "max_calls": cap,
                    "pairs_ok_total": ok_total, "stopped": stopped.get("kind") or ("rejects" if stopped else None),
                    "stopped_at_max_calls": bool(calls["capped"]) or len(to_call) > cap,
                    "out": shown(out), "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")

    written = build_sheets(out, rule)
    unfinished = sum(1 for v, _, _ in chosen if not is_done(after.get(v.id)))
    print(f"{calls['n']} Gemini calls this run, {calls['ok']} images (~${calls['ok'] * price:.2f}); "
          f"{ok_total} pairs ok in total; "
          f"{sum(1 for r in rows if r.get('status') == 'rejected')} rejected tries; "
          f"{sum(1 for r in rows if r.get('status') == 'error')} errors; {unfinished} views not finished; "
          f"{len(written)} contact sheets in {shown(out / 'sheets')}"
          + (f"; the run's line is in {shown(run_log)}" if calls["n"] else "; no call, so no line in the run log")
          + (f"; stopped at --max-calls {cap}" if calls["capped"] or len(to_call) > cap else "")
          + ("; STOPPED on quota error" if stopped.get("kind") == gemini.QUOTA else ""))
    if stopped.get("kind"):
        raise SystemExit(gemini.what_to_do(stopped["kind"]))
    if stopped:
        raise SystemExit(f"Stopped: {stopped['rejects']} tries in a row were rejected by QA (--stop-after-rejects "
                         f"{args.stop_after_rejects}). Look at {shown(out / 'rejected')} and the reasons in "
                         f"{shown(manifest_path)} before spending more; the same command goes on where it stopped.")


if __name__ == "__main__":
    main()
