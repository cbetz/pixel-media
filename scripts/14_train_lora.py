"""Phase C: train a style LoRA on Qwen-Image-Edit-2511 (ai-toolkit on Modal).

Profiles (--profile), each one run under its own names:
  oldcity  the parent's run qe2511_oldcity_r16_v1 (the default, as it always
           was; its training set is not in this checkout)
  clean    the parent's Candidate B, qe2511_clean_r16_v1 (no Gemini targets)
  media    this town's: run qe2511_media_r16_v1, dataset media_v1, the pairs
           of output/media_borough/trainset (scripts/13_build_trainset.py),
           the parent's settings otherwise
  area     the area PM_AREA picks, as every other script reads it. For Old
           City and for Media Borough that is their profile above, name for
           name. Any other area gets a profile from its own name and from
           the plan of its training set (plan.json, which
           scripts/13_build_trainset.py writes): run qe2511_<area>_r16_v1,
           dataset <area>_v1, the caption "... in the pixel <area> style."
           (the area's name as it is written), the pairs of
           output/<area>/trainset, and as sample frames the first three the
           set held out, in the lattice's order (--samples names others);
           the parent's settings otherwise. A new town edits no code. Each
           command first says which area it took
--run-name NAME trains under another name than the profile's (a second style
of the same town). The run and its local folder take that name; its dataset
in the Volume is <NAME>_pairs and its local copy trainset/aitk_<NAME>, so
that nothing of the first style is replaced. Every command of that run is
given it. A name that is another profile's run is refused.

Subcommands:
  prepare  build the ai-toolkit dataset from the training set (target/,
           control/, one caption .txt per target), write the training config,
           and upload both to the pm-runs Volume. --dry-run builds the folder
           and the config and prints what would be uploaded; it uploads
           nothing and does not use Modal
  start    print what the run will cost and where its file will live, check
           the config on a CPU, then launch training on a Modal H100 and
           return (the run continues if this laptop sleeps); the call id is
           saved locally. --dry-run prints the same lines and launches nothing
  status   report whether the run is still going
  fetch    download checkpoints and sample images into output/lora/<run>/;
           once the run has ended, append its GPU time and estimated cost to
           output/gpu_runs.jsonl (one line per call, written once)

Which pairs are taught: those the set's manifest.jsonl holds a passing
target for, read as scripts/13_build_trainset.py reads it (an "ok" row; a
later "struck" row, its --strike, or "set_aside" row, its --redo, takes the
pair away again): the pairs its contact sheets show. --leave-out and
--leave-out-file (one id a line) leave further pairs out for this training
without touching the set. Every pair's two pictures must be there; a set
drawn with more than one prompt version is refused (--mixed-prompts takes
it).

The parent's targets were Gemini 3 Pro Image redraws, used by its author's
decision for internal use (see the README for the terms question). The media
profile's are this project's own redraws; what is said of them where the map
is shown is the owner's decision and is not made here.

Captions: one fixed instruction for every pair, with NO water sentence.
Phase A showed that naming water in the prompt ("WATER IN THIS VIEW: none")
made Qwen paint a river where there was none; the LoRA should learn water
from the images, and the same fixed caption is used at inference. Samples are
drawn every 500 steps on HELD-OUT frames, never in the training set: the
parent's columns 4-5; for the media profile three frames the set left out
(--samples names others), which `prepare` checks against every pair's place.

What a run can cost: the training job stops itself after 3 hours and nothing
starts it again (gpu/train_app.py; the parent's limit was 4 hours and one
retry). `start` refuses a deployed app that reports other limits, a Volume
that holds other pairs than were prepared, a set of fewer than 20 pairs, a
run that was started before (its launch is written down before it is made),
a training of this run that the job's own notes in the Volume show as begun
and not ended, and a Volume that already holds checkpoints of this run:
ai-toolkit goes on from the newest save it finds under the run's name.
--again is for exactly that, a run that failed or was stopped: it is refused
while the earlier call runs and after it ended well.

Usage (the parent's profile needs no --profile):
  .venv/bin/python scripts/14_train_lora.py prepare --profile media --dry-run
  .venv/bin/python scripts/14_train_lora.py start --profile media --dry-run
  .venv/bin/modal deploy gpu/train_app.py
  .venv/bin/python scripts/14_train_lora.py prepare --profile media
  .venv/bin/python scripts/14_train_lora.py start --profile media
  .venv/bin/python scripts/14_train_lora.py status --profile media
  .venv/bin/python scripts/14_train_lora.py fetch --profile media
  PM_AREA=<area> .venv/bin/python scripts/14_train_lora.py prepare --profile area --dry-run
  ... --trainset, --run-dir and --log point a try-out at folders of its own
"""

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from pixelmedia.projection import DEFAULT_AREA, REPO_ROOT, area_dir, area_setup, load_config

RUN = "qe2511_oldcity_r16_v1"
# The pinned Qwen-Image-Edit-2511 commit (BASE_REV in gpu/modal_app.py) as a
# local folder in the pm-weights Volume. A hub id like "Qwen/Qwen-Image-Edit-2511"
# fails offline because the pinned download stores only this snapshot, not
# the "main" ref; the explicit path also pins the version in the config.
BASE_SNAPSHOT = "/weights/hf/hub/models--Qwen--Qwen-Image-Edit-2511/snapshots/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9"
DATASET = "oldcity_v1"
CAPTION = "Redraw this render as isometric pixel art in the pixel philly style."
HELDOUT_SAMPLES = ["frame_04_03", "frame_05_02", "frame_04_02"]

# The training set is Old City's (13_build_trainset.py); the LoRA itself is
# cross-area, so its local folder stays directly under output/lora/
TRAINSET = REPO_ROOT / "output" / "oldcity" / "trainset"
LOCAL_DS = TRAINSET / "aitk"
LOCAL_RUN = REPO_ROOT / "output" / "lora" / RUN
# Held-out sample inputs as (area, frame); the old profile's are Old City's
# held-out columns 4-5
HELDOUT = [("oldcity", n) for n in HELDOUT_SAMPLES]
SAMPLE_EVERY = 500
TARGETS_NOTE = "gemini-3-pro-image redraw_v3, water repainted; internal use only"
# The profile in use, and the area on whose lattice its pairs lie when the
# set's manifest gives every pair's place (the media profile; else None)
PROFILE = "oldcity"
AREA = None

# The Modal names (gpu/train_app.py) and the figures the cost lines use
APP = "pixel-media-train"
VOLUME = "pm-runs"
H100_PER_HOUR = 3.95  # as scripts/15_joint_sample.py: Modal list price, Oct. 20, 2026; estimate only
# The parent's run of these settings: "About 98 min, ~$6.45" (CHANGELOG, Phase C). Steps set the time, not pairs
EXPECTED_MINUTES = 98
# The training job's limits as gpu/train_app.py states them (tests/test_train_lora.py keeps the two equal).
# The deployed app reports its own in its config check, and `start` refuses others
TRAIN_TIMEOUT_S = 3 * 3600
TRAIN_RETRIES = 0
# A set smaller than this is not uploaded and not trained on
MIN_PAIRS = 20
# The spend log, shared with the drawing scripts (one line per GPU run)
LOG = REPO_ROOT / "output" / "gpu_runs.jsonl"

# --profile clean: Candidate B, the self-distilled LoRA (no Gemini anywhere).
# Targets: prompt-only Qwen-Image-Edit-2511 redraws of our renders, filtered
# (scripts/23_build_clean_trainset.py). Samples are drawn on three comparison
# atlas spots, which the training set excludes. Samples every 1,000 steps
# instead of 500 to save ~$0.30 of H100 time.
#
# --profile media: this town's style, taught by its own teacher pictures
# (scripts/13_build_trainset.py). Everything the trainer is told is the
# parent's but the names, the caption, the three sample frames and the note:
# the note's {sources} and {prompts} are read from the manifest rows of the
# pairs taken (the prompt version is an argument of the set's build), and
# this town's targets keep the teacher's water (no repaint).
PROFILES = {
    "oldcity": {
        "RUN": RUN, "DATASET": DATASET, "CAPTION": CAPTION, "TRAINSET": TRAINSET, "HELDOUT": HELDOUT,
        "SAMPLE_EVERY": SAMPLE_EVERY, "TARGETS_NOTE": TARGETS_NOTE,
    },
    "clean": {
        "RUN": "qe2511_clean_r16_v1",
        "DATASET": "clean_v1",
        "CAPTION": "Redraw this render as isometric pixel art in the pixel philly clean style.",
        "TRAINSET": REPO_ROOT / "output" / "trainset_clean",
        "HELDOUT": [("atlas_passyunk_fac", "frame_01_01"), ("atlas_cityhall_fac", "frame_01_01"),
                    ("atlas_porch_fac", "frame_01_01")],
        "SAMPLE_EVERY": 1000,
        "TARGETS_NOTE": "Qwen-Image-Edit-2511 + Lightning-8, no style LoRA, prompt 'Redraw this render as "
                        "isometric pixel art.', on City open-data renders; filtered; see manifest.jsonl",
    },
    "media": {
        "RUN": "qe2511_media_r16_v1",
        "DATASET": "media_v1",
        "CAPTION": "Redraw this render as isometric pixel art in the pixel media style.",
        "TRAINSET": REPO_ROOT / "output" / "media_borough" / "trainset",
        "AREA": "media_borough",
        "HELDOUT": [("media_borough", "frame_04_03"), ("media_borough", "frame_07_04"),
                    ("media_borough", "frame_02_03")],
        "SAMPLE_EVERY": 500,
        "TARGETS_NOTE": "{sources} {prompts}; water as the teacher drew it",
    },
}

# --profile area: the profile of the area PM_AREA picks. The areas named here have one above, and theirs is
# taken name for name (on this town `--profile area` is `--profile media`). Any other area gets one made from
# its name and from the plan of its training set (area_profile below)
AREA_PROFILE = "area"
OWN_PROFILE = {"oldcity": "oldcity", "media_borough": "media"}
# How many of the frames a set held out are drawn as samples, as the profiles above name three
AREA_SAMPLES = 3
# A run's name is a folder in the Volume and on this machine, and the name of its config file
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
# Was the run named on the command line (--run-name)? The lines that say which command to run next name it then
RUN_GIVEN = False
# The area `--profile area` took (None under a profile that was asked for by its name)
PICKED_AREA = None


def set_plan(folder) -> dict:
    """What the build of a training set noted of its plan (plan.json of
    scripts/13_build_trainset.py: the area, the frames held out, whether the
    targets' water was repainted); {} for a set without one, or with one
    that cannot be read."""
    try:
        plan = json.loads((Path(folder) / "plan.json").read_text())
    except (OSError, ValueError):
        return {}
    return plan if isinstance(plan, dict) else {}


def area_profile(trainset=None):
    """(name, settings) of the profile of the area PM_AREA picks.

    An area of OWN_PROFILE has a profile above: that one, under its own
    name. Any other area gets one under the name "area", from the area's
    name and from its set's plan: the names of the run, of the dataset and
    in the caption (the area's name as it is written, so that a caption
    typed from the name is the caption taught); the first AREA_SAMPLES
    frames the set held out as the sample frames (none when the plan names
    none: `prepare` then asks for --samples); the note's words on the
    water. Everything else the trainer is told is the parent's.

    SystemExit when the set was planned for another area: a style is not
    taught another town's pairs under this one's name by oversight."""
    global PICKED_AREA
    cfg = load_config()
    area = PICKED_AREA = cfg["name"]
    if area in OWN_PROFILE:
        return OWN_PROFILE[area], PROFILES[OWN_PROFILE[area]]
    run = f"qe2511_{area}_r16_v1"
    if not RUN_NAME.fullmatch(run):
        raise SystemExit(f"the area's name ({area!r}) gives no name for a run: {bad_run_name(run)}")
    folder = Path(trainset) if trainset else area_dir(cfg, "trainset")
    plan = set_plan(folder)
    if plan.get("area") not in (None, area):
        raise SystemExit(f"the set in {shown(folder)} was planned for {plan['area']}, not for {area}, the area "
                         "PM_AREA picks: a style is taught its own area's pairs. Nothing was built, uploaded or "
                         "launched.")
    held = [n for n in plan.get("held_out_frames") or [] if isinstance(n, str)]
    repainted = plan.get("water_repainted")
    water = "; water repainted" if repainted is True else "; water as the teacher drew it" if repainted is False else ""
    return AREA_PROFILE, {
        "RUN": run,
        "DATASET": f"{area}_v1",
        "CAPTION": f"Redraw this render as isometric pixel art in the pixel {area} style.",
        "TRAINSET": folder,
        "AREA": area,
        "HELDOUT": [(area, n) for n in held[:AREA_SAMPLES]],
        "SAMPLE_EVERY": 500,
        "TARGETS_NOTE": "{sources} {prompts}" + water,
    }


def bad_run_name(run) -> str:
    """What is wrong with a run's name, in a line."""
    return (f"{run!r} is not letters, digits, '_', '.' and '-' (at most 80, a letter or a digit first), and a "
            "run's name is a folder in the Volume and on this machine. Nothing was built, uploaded or launched.")


def use_profile(name, trainset=None, run_dir=None, samples=None, run=None):
    """Switch the module settings to a profile (default: the original run).
    trainset and run_dir point a try-out at folders of its own; samples
    names other sample frames of the profile's area; run names the run
    instead of the profile's own name (--run-name).

    A run that is named has files of its own everywhere: its folder in the
    Volume and here, its config, its dataset in the Volume (<run>_pairs: a
    profile's own dataset ends in _v1, so the two never meet) and its local
    copy of the pairs (trainset/aitk_<run>). SystemExit for a name that is
    no folder's name, and for a run or a dataset that is another
    profile's: an area that is named like one, or a --run-name that is."""
    global PROFILE, AREA, RUN, DATASET, CAPTION, TRAINSET, LOCAL_DS, LOCAL_RUN, HELDOUT, SAMPLE_EVERY, TARGETS_NOTE
    global RUN_GIVEN, PICKED_AREA
    PICKED_AREA = None
    if name == AREA_PROFILE:
        name, p = area_profile(trainset)
    else:
        p = PROFILES[name]
    PROFILE, AREA = name, p.get("AREA")
    RUN, DATASET, CAPTION, TRAINSET = p["RUN"], p["DATASET"], p["CAPTION"], p["TRAINSET"]
    HELDOUT, SAMPLE_EVERY, TARGETS_NOTE = p["HELDOUT"], p["SAMPLE_EVERY"], p["TARGETS_NOTE"]
    if run is not None and not RUN_NAME.fullmatch(run):
        raise SystemExit(f"--run-name: {bad_run_name(run)}")
    RUN_GIVEN = run is not None and run != RUN  # the profile's own name is no other name
    if RUN_GIVEN:
        RUN, DATASET = run, f"{run}_pairs"
    for other, q in PROFILES.items():
        if other != name and (RUN == q["RUN"] or DATASET == q["DATASET"]):
            whose = (f"--run-name: {RUN} is" if RUN_GIVEN else
                     f"the area's name ({AREA}) gives the run {RUN} and the dataset {DATASET}, of which one is")
            raise SystemExit(f"{whose} the {other} profile's (run {q['RUN']}, dataset {q['DATASET']}): its files "
                             "would be replaced. Give this run a name of its own with --run-name. Nothing was "
                             "built, uploaded or launched.")
    if trainset:
        TRAINSET = Path(trainset)
    LOCAL_DS = TRAINSET / (f"aitk_{RUN}" if RUN_GIVEN else "aitk")
    LOCAL_RUN = Path(run_dir) if run_dir else REPO_ROOT / "output" / "lora" / RUN
    if samples:
        if AREA is None:
            raise SystemExit(f"--samples names frames of a profile's own area; the {name} profile has none")
        HELDOUT = [(AREA, n) for n in samples]


def named() -> str:
    """The options that name this profile and this run on a command line."""
    return f"--profile {PROFILE}" + (f" --run-name {RUN}" if RUN_GIVEN else "")


def shown(path) -> str:
    """A path as a person reads it: from the repository's root when it lies in it."""
    try:
        return str(Path(path).relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def config(n_pairs: int, targets_note: str | None = None) -> dict:
    ds = f"/runs/datasets/{DATASET}"
    samples = []
    for area, name in HELDOUT:
        samples.append({"prompt": open(LOCAL_DS / "heldout" / f"{area}__{name}.txt").read().strip(),
                        "ctrl_img_1": f"{ds}/heldout/{area}__{name}.png"})
    return {
        "job": "extension",
        "config": {
            "name": RUN,
            "process": [
                {
                    "type": "diffusion_trainer",
                    "training_folder": "/runs/lora",
                    "device": "cuda:0",
                    "network": {"type": "lora", "linear": 16, "linear_alpha": 16},
                    "save": {"dtype": "float16", "save_every": 250, "max_step_saves_to_keep": 8},
                    "datasets": [
                        {
                            "folder_path": f"{ds}/target",
                            "control_path": [f"{ds}/control"],
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            # All pairs are 1,024 px; 768 adds a cheaper scale
                            "resolution": [768, 1024],
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "cache_text_embeddings": True,
                        "steps": 2000,
                        "gradient_accumulation": 1,
                        "timestep_type": "weighted",
                        "train_unet": True,
                        "train_text_encoder": False,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "optimizer": "adamw8bit",
                        "lr": 1e-4,
                        "dtype": "bf16",
                    },
                    "model": {
                        # bf16 on an 80 GB H100, no quantization: the LoRA is
                        # trained against the same weights used at inference
                        "name_or_path": BASE_SNAPSHOT,
                        "arch": "qwen_image_edit_plus",
                        "quantize": False,
                        "quantize_te": True,
                        "qtype_te": "qfloat8",
                        "low_vram": False,
                    },
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": SAMPLE_EVERY,
                        "sample_start_step": 0,
                        "width": 1024,
                        "height": 1024,
                        "samples": samples,
                        "neg": " ",
                        "seed": 42,
                        "walk_seed": False,
                        "guidance_scale": 4,
                        "sample_steps": 30,
                    },
                }
            ],
        },
        "meta": {"name": RUN, "version": "1.0", "pairs": n_pairs,
                 "targets": TARGETS_NOTE if targets_note is None else targets_note},
    }


# --- prepare -------------------------------------------------------------------

def read_ids(path) -> list:
    """The pair ids of a --leave-out-file: one a line; blank lines and
    what follows a # are not ids."""
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as exc:
        raise SystemExit(f"--leave-out-file {path} cannot be read ({exc}). Nothing was built or uploaded.") from None
    return [word for line in lines for word in line.split("#")[0].split()]


def taken_pairs(rows, leave_out=()):
    """Which pairs of a manifest are taught: ({id: the row of its passing
    target}, {id: "struck" or "set_aside"} for the pairs a later row took
    away again), less `leave_out`.

    The rows are read as scripts/13_build_trainset.py reads them
    (pair_states; tests/test_train_lora.py keeps the two readings equal):
    an "ok" row is the pair's passing target; a later "struck" row
    (--strike) or "set_aside" row (--redo) takes it away; rows of rejected
    tries, of errors and of any other kind change nothing. The parent's
    manifests hold only ok, rejected and error rows, so for them this is
    what it always was: every id with an ok row.

    SystemExit for a leave_out id that is not such a pair: a misspelt id
    would leave its pair in the set."""
    ok, undone = {}, {}
    for r in rows:
        status = r.get("status")
        if status == "ok":
            ok[r["id"]] = r
            undone.pop(r["id"], None)
        elif status in ("struck", "set_aside") and ok.pop(r["id"], None) is not None:
            undone[r["id"]] = status
    unknown = sorted(set(leave_out) - set(ok))
    if unknown:
        raise SystemExit(f"--leave-out names {len(unknown)} id{'s' if len(unknown) != 1 else ''} that "
                         f"{'are' if len(unknown) != 1 else 'is'} not a pair of the set: "
                         f"{', '.join(unknown[:8])}{' ...' if len(unknown) > 8 else ''}. "
                         "Nothing was built or uploaded.")
    for vid in leave_out:
        ok.pop(vid, None)
    return ok, undone


def pair_problems(ok, size=None) -> list:
    """What is wrong with the pictures of the pairs to be taught, as lines:
    a target or control that is missing or cannot be read, a pair whose two
    pictures differ in size, a picture that is not `size` px square."""
    from PIL import Image

    problems = []
    for vid in ok:
        sizes = {}
        for kind in ("target", "control"):
            path = TRAINSET / kind / f"{vid}.png"
            if not path.exists():
                problems.append(f"{vid} has no {kind} ({shown(path)})")
                continue
            try:
                with Image.open(path) as im:
                    sizes[kind] = im.size
            except Exception as exc:
                problems.append(f"{vid}: its {kind} cannot be read ({shown(path)}: {exc})")
        if len(sizes) == 2 and sizes["target"] != sizes["control"]:
            problems.append(f"{vid}: target {sizes['target']} and control {sizes['control']} differ in size")
        elif size and any(s != (size, size) for s in sizes.values()):
            problems.append(f"{vid} is not {size} px square ({', '.join(f'{k} {v}' for k, v in sizes.items())})")
    return problems


def samples_in_set(ok, frames, size) -> dict:
    """{sample frame: [pair ids]} for the sample frames a pair of the set
    lies on: by the pair's place where its row gives one ("mosaic_xywh",
    px from the corner of lattice cell (0, 0)), and by its id (the frame
    itself, or one of its quarters). A sample must be ground the style
    was never taught."""
    by_name = {f.name: f for f in frames}
    found = {}
    for _, name in HELDOUT:
        f = by_name[name]
        fx, fy = f.col * size, f.row * size
        for vid, r in ok.items():
            box = r.get("mosaic_xywh")
            on_it = vid == f"lattice_{name}" or vid.startswith(f"zoom_{name}_")
            if not on_it and isinstance(box, (list, tuple)) and len(box) == 4:
                gx, gy, w, h = box
                on_it = gx < fx + size and gx + w > fx and gy < fy + size and gy + h > fy
            if on_it:
                found.setdefault(name, []).append(vid)
    return found


def prepare(dry_run=False, leave_out=(), mixed_prompts=False):
    manifest = TRAINSET / "manifest.jsonl"
    if not manifest.exists():
        builder = "scripts/23_build_clean_trainset.py" if PROFILE == "clean" else "scripts/13_build_trainset.py"
        raise SystemExit(f"no training set at {shown(TRAINSET)} (it has no manifest.jsonl): build the set first "
                         f"(the {PROFILE} profile's is made by {builder}). Nothing was built or uploaded.")
    if not HELDOUT:
        # only an area's own profile can come without: its sample frames are the ones its set held out
        raise SystemExit(f"no sample frame: the plan of the set ({shown(TRAINSET / 'plan.json')}) names no frame that "
                         "was held out. Name frames the set never saw with --samples: the trainer draws them as it "
                         "goes, and they show which checkpoint to take. Nothing was built or uploaded.")
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    ok, undone = taken_pairs(rows, leave_out)

    # Everything that can be wrong with the set is looked at before a folder is made or a file sent
    frame_px = None
    if AREA is not None:
        area_cfg = load_config(AREA)
        frame_px = area_cfg["camera"]["frame_px"]
        frames = area_setup(area_cfg)[2]
        unknown = [name for _, name in HELDOUT if name not in {f.name for f in frames}]
        if unknown:
            raise SystemExit(f"not frames of {AREA}: {', '.join(unknown)}. Nothing was built or uploaded.")
        taught = samples_in_set(ok, frames, frame_px)
        if taught:
            raise SystemExit("a sample frame must be ground the set never saw, but "
                             + "; ".join(f"{name} is in {len(ids)} pair{'s' if len(ids) != 1 else ''} "
                                         f"({', '.join(ids[:3])}{' ...' if len(ids) > 3 else ''})"
                                         for name, ids in taught.items())
                             + ": name other frames with --samples, or leave those pairs out. "
                               "Nothing was built or uploaded.")
    problems = pair_problems(ok, frame_px)
    if problems:
        raise SystemExit(f"{len(problems)} problem{'s' if len(problems) != 1 else ''} with the set's pictures: "
                         + "; ".join(problems[:5]) + (" ..." if len(problems) > 5 else "")
                         + ". Mend the set, or leave the pairs out (--leave-out). Nothing was built or uploaded.")
    versions = {}
    for r in ok.values():
        if r.get("prompt_version"):
            versions[r["prompt_version"]] = versions.get(r["prompt_version"], 0) + 1
    if len(versions) > 1 and not mixed_prompts:
        raise SystemExit("the pairs were drawn with more than one prompt version ("
                         + ", ".join(f"{k}: {n}" for k, n in sorted(versions.items()))
                         + "): one style is taught from one look. Leave the others out, or pass --mixed-prompts. "
                           "Nothing was built or uploaded.")
    if len(ok) < MIN_PAIRS and not dry_run:
        raise SystemExit(f"{len(ok)} pairs are too few to train on (at least {MIN_PAIRS}). "
                         "Nothing was built or uploaded.")
    sample_renders = []
    for area, name in HELDOUT:
        cfg = load_config(area)
        if area == "oldcity":
            f = {fr.name: fr for fr in area_setup(cfg)[2]}[name]
            assert f.col >= 4, f"{name} is not in the held-out columns"
        src = area_dir(cfg, "renders", f"{name}.png")
        if not src.exists():
            raise SystemExit(f"sample frame {name} has no render ({shown(src)}). Nothing was built or uploaded.")
        sample_renders.append((area, name, src))

    call_path = LOCAL_RUN / "call.json"
    if not dry_run and call_path.exists():
        # The upload replaces the dataset in the Volume: never under a job that is reading it
        import modal

        earlier = json.loads(call_path.read_text())
        if not earlier.get("call_id"):
            raise SystemExit(f"a launch of {RUN} was begun {earlier.get('started_at')} and its call id was not "
                             "written down. " + no_call_id(call_path) + " Nothing was built or uploaded.")
        if call_state(modal, earlier["call_id"])[0] == "running":
            raise SystemExit(f"{RUN} is training now (call {earlier['call_id']}): its dataset in the Volume is not "
                             "replaced under it. Nothing was built or uploaded.")

    if LOCAL_DS.exists():
        shutil.rmtree(LOCAL_DS)
    for d in ("target", "control", "heldout"):
        (LOCAL_DS / d).mkdir(parents=True)
    for vid, r in ok.items():
        shutil.copy(TRAINSET / "target" / f"{vid}.png", LOCAL_DS / "target" / f"{vid}.png")
        shutil.copy(TRAINSET / "control" / f"{vid}.png", LOCAL_DS / "control" / f"{vid}.png")
        (LOCAL_DS / "target" / f"{vid}.txt").write_text(f"{CAPTION}\n")

    # Held-out sample inputs (never in the training set), same fixed caption
    for area, name, src in sample_renders:
        shutil.copy(src, LOCAL_DS / "heldout" / f"{area}__{name}.png")
        (LOCAL_DS / "heldout" / f"{area}__{name}.txt").write_text(f"{CAPTION}\n")

    note = TARGETS_NOTE
    if "{sources}" in note or "{prompts}" in note:
        sources = sorted({r["target_source"] for r in ok.values() if r.get("target_source")})
        note = note.format(sources=", ".join(sources) or "(source not recorded)",
                           prompts=", ".join(sorted(versions)) or "(prompt version not recorded)")
    cfg_yaml = LOCAL_DS / f"{RUN}.yaml"
    cfg_yaml.write_text(yaml.safe_dump(config(len(ok), note), sort_keys=False))

    remote = {"volume": VOLUME, "dataset": f"/datasets/{DATASET}", "config": f"/configs/{RUN}.yaml"}
    files = [p for p in LOCAL_DS.rglob("*") if p.is_file()]
    prepared = {
        "run": RUN, "profile": PROFILE, "dataset": DATASET, "caption": CAPTION, "pairs": len(ok),
        # as gpu/train_app.py check_config counts them: the sorted target file names, joined by newlines
        "pairs_sha256": hashlib.sha256("\n".join(sorted(f"{vid}.png" for vid in ok)).encode()).hexdigest(),
        "samples": [f"{area}__{name}" for area, name in HELDOUT], "left_out": sorted(leave_out),
        "struck_or_set_aside": undone, "prompt_versions": versions, "targets": note,
        "trainset": str(TRAINSET), "folder": str(LOCAL_DS), "config": str(cfg_yaml),
        "config_sha256": hashlib.sha256(cfg_yaml.read_bytes()).hexdigest(),
        "files": len(files), "bytes": sum(p.stat().st_size for p in files), "remote": remote,
        "prepared_at": now(), "uploaded": False,
    }
    LOCAL_RUN.mkdir(parents=True, exist_ok=True)
    (LOCAL_RUN / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")

    kinds = {}
    for r in ok.values():
        kinds[r.get("kind", "pair")] = kinds.get(r.get("kind", "pair"), 0) + 1
    print(f"{PROFILE}: run {RUN}, dataset {DATASET}, from {shown(TRAINSET)}")
    print(f"pairs taken: {len(ok)} ({', '.join(f'{k} {n}' for k, n in sorted(kinds.items()))}); "
          f"left out by --leave-out: {len(leave_out)}"
          + (f" ({', '.join(sorted(leave_out)[:6])}{' ...' if len(leave_out) > 6 else ''})" if leave_out else "")
          + f"; struck or set aside in the manifest: {len(undone)}"
          + (f" ({', '.join(sorted(undone)[:6])}{' ...' if len(undone) > 6 else ''})" if undone else ""))
    print(f"caption of every pair: {CAPTION}")
    print(f"targets: {note}")
    print(f"sample inputs every {SAMPLE_EVERY} steps: " + ", ".join(name for _, name in HELDOUT))
    print(f"built {shown(LOCAL_DS)}: {len(files)} files, {prepared['bytes'] / 1e6:.1f} MB; config {shown(cfg_yaml)}")
    print(f"the upload: that folder to {remote['dataset']} and the config to {remote['config']} in the Modal Volume "
          f"{VOLUME}; an earlier copy of {remote['dataset']} there is removed first, so that the Volume holds "
          "these pairs and no others")
    if len(ok) < MIN_PAIRS:
        print(f"TOO FEW: {len(ok)} pairs; at least {MIN_PAIRS} are needed, and neither the upload nor `start` "
              "would go on")
    if dry_run:
        print("DRY RUN: nothing was uploaded and Modal was not used.")
        return

    import modal

    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    try:
        vol.remove_file(remote["dataset"], recursive=True)
        print(f"removed the earlier copy of {remote['dataset']} in the Volume")
    except FileNotFoundError:
        pass  # a first upload
    except Exception as exc:
        print(f"could not remove the earlier copy of {remote['dataset']} ({type(exc).__name__}: {exc}); files of "
              "an earlier upload may remain there: `start` compares the pairs and refuses if they differ")
    with vol.batch_upload(force=True) as batch:
        batch.put_directory(str(LOCAL_DS), remote["dataset"])
        batch.put_file(str(cfg_yaml), remote["config"])
    prepared.update(uploaded=True, uploaded_at=now())
    (LOCAL_RUN / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")
    print(f"uploaded {len(ok)} pairs + {len(HELDOUT)} held-out samples and config {RUN}.yaml")


# --- start, status, fetch ------------------------------------------------------

def read_prepared() -> dict:
    """What the last `prepare` of this run left (prepared.json), with the
    trainer's settings read from the config it wrote. SystemExit, in a
    line, when there is no prepared set or its config was changed since."""
    path = LOCAL_RUN / "prepared.json"
    if not path.exists():
        raise SystemExit(f"no prepared set for {RUN} ({shown(path)} is not there): run `prepare {named()}` "
                         "first. Nothing was launched.")
    prepared = json.loads(path.read_text())
    if prepared.get("run") != RUN:
        raise SystemExit(f"{shown(path)} is of another run ({prepared.get('run')}), not of {RUN}: run `prepare "
                         f"{named()}` first. Nothing was launched.")
    cfg_yaml = Path(prepared["config"])
    if not cfg_yaml.exists() or hashlib.sha256(cfg_yaml.read_bytes()).hexdigest() != prepared["config_sha256"]:
        raise SystemExit(f"the config of the prepared set ({shown(cfg_yaml)}) is gone or was changed after "
                         f"`prepare`: run `prepare {named()}` again. Nothing was launched.")
    trainer = yaml.safe_load(cfg_yaml.read_text())["config"]["process"][0]
    prepared["steps"] = trainer["train"]["steps"]
    prepared["rank"] = trainer["network"]["linear"]
    prepared["save_every"] = trainer["save"]["save_every"]
    return prepared


def style_file() -> str:
    """Where the trained file lives in the Volume, as scripts/15_joint_sample.py --style names it:
    ai-toolkit writes the finished file under the run's name, the checkpoints with their step after it."""
    return f"/runs/lora/{RUN}/{RUN}.safetensors"


def plan_lines(prepared) -> list:
    """What `start` says before it launches: the run, what it will cost by
    this script's figures, and where the style file will live."""
    usd = H100_PER_HOUR / 3600
    return [
        f"run {RUN} ({PROFILE}): {prepared['pairs']} pairs, {prepared['steps']:,} steps, rank {prepared['rank']}, "
        f"on one H100 of the Modal app {APP}",
        f"cost: about {EXPECTED_MINUTES} min, about ${EXPECTED_MINUTES * 60 * usd:.2f} at ${H100_PER_HOUR} an hour "
        "(the time the parent's run of these settings took; this script's figure, not a bill)",
        f"limit: the job stops itself after {TRAIN_TIMEOUT_S / 3600:g} h and is not started again "
        f"({TRAIN_RETRIES} retries): at most about ${TRAIN_TIMEOUT_S * usd:.2f}, the container's start-up aside",
        f"the style file: {style_file()} in the Modal Volume {VOLUME}, with a checkpoint every "
        f"{prepared['save_every']} steps beside it; `fetch` copies them to {shown(LOCAL_RUN)}",
    ]


def call_state(modal, call_id):
    """("running", None), ("finished", what the job returned), ("expired",
    why) when Modal no longer keeps the call's result, or ("failed", the
    error in a line): the state of a launched call."""
    try:
        return "finished", modal.FunctionCall.from_id(call_id).get(timeout=0)
    except TimeoutError:
        return "running", None
    except Exception as exc:
        said = f"{type(exc).__name__}: {' '.join(str(exc).split())[:300]}"
        return ("expired" if type(exc).__name__ == "OutputExpiredError" else "failed"), said


def is_not_found(exc) -> bool:
    """Is this Modal's answer for an app or function that is not deployed?"""
    return any(c.__name__ == "NotFoundError" for c in type(exc).__mro__)


def job_times(modal, call_id):
    """The attempts the training job noted for a call (gpu/train_app.py:
    /jobs/<run>.json in the Volume), or None when there is no such note."""
    try:
        raw = b"".join(modal.Volume.from_name(VOLUME).read_file(f"/jobs/{RUN}.json"))
        entry = json.loads(raw)["calls"][call_id]
        return entry if isinstance(entry.get("attempts"), list) else None
    except Exception:
        return None


def open_attempt(modal, known=()):
    """(call id, when it began in epoch seconds) of a call of this run that
    the job's notes show as begun and not ended within the job's limit, or
    None: a training that may be running, whoever launched it. `known`:
    call ids whose state Modal has told already."""
    try:
        raw = b"".join(modal.Volume.from_name(VOLUME).read_file(f"/jobs/{RUN}.json"))
        calls = json.loads(raw)["calls"]
        for call_id, entry in calls.items():
            last = (entry.get("attempts") or [None])[-1]
            if call_id not in known and last and last.get("seconds") is None \
                    and datetime.now(timezone.utc).timestamp() - last["started"] < TRAIN_TIMEOUT_S:
                return call_id, last["started"]
    except Exception:
        pass
    return None


def log_call(modal, info, state) -> dict | None:
    """Append one line to the spend log for a call that has ended, once:
    its GPU seconds by the job's own notes and the cost by this script's
    figure. Returns the line, or None when the call was logged before."""
    if info.get("logged"):
        return None
    entry = job_times(modal, info["call_id"])
    note = None
    if entry is None:
        # No note from the job: the time from the launch to now, and no more than the job's limit
        began = datetime.fromisoformat(info["started_at"])
        wall = min((datetime.now(timezone.utc) - began).total_seconds(), float(TRAIN_TIMEOUT_S))
        attempts = None
        note = "the job left no note of its time: counted from the launch to this entry, at most the job's limit"
    else:
        attempts, wall, open_ended = len(entry["attempts"]), 0.0, 0
        for a in entry["attempts"]:
            if isinstance(a.get("seconds"), (int, float)):
                wall += a["seconds"]
            else:  # an attempt that was cut off: it cannot have run past the call's limit
                wall += max(entry["first_started"] + TRAIN_TIMEOUT_S - a["started"], 0.0)
                open_ended += 1
        if open_ended:
            note = f"{open_ended} attempt{'s' if open_ended != 1 else ''} left no end time: counted to the call's limit"
    line = {"run": f"14_train_lora {RUN}", "gpu": "H100", "wall_seconds": round(wall, 1),
            "estimated_cost_usd": round(wall / 3600 * H100_PER_HOUR, 2), "call_id": info["call_id"],
            "outcome": state, **({"attempts": attempts} if attempts is not None else {}),
            **({"note": note} if note else {}), "at": now()}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(json.dumps(line) + "\n")
    info["logged"] = {"at": line["at"], "wall_seconds": line["wall_seconds"],
                      "estimated_cost_usd": line["estimated_cost_usd"], "log": str(LOG)}
    return line


def start(dry_run=False, again=False):
    prepared = read_prepared()
    if prepared["pairs"] < MIN_PAIRS:
        raise SystemExit(f"the prepared set has {prepared['pairs']} pairs: too few to train on (at least "
                         f"{MIN_PAIRS}). Nothing was launched.")
    call_path = LOCAL_RUN / "call.json"
    earlier = json.loads(call_path.read_text()) if call_path.exists() else None
    if not dry_run and not prepared.get("uploaded"):
        raise SystemExit(f"the set was prepared with --dry-run and is not in the Volume: run `prepare "
                         f"{named()}` without --dry-run first. Nothing was launched.")
    if not dry_run and earlier and not earlier.get("call_id"):
        raise SystemExit(f"a launch of {RUN} was begun {earlier.get('started_at')} and its call id was not written "
                         "down. " + no_call_id(call_path) + " Nothing was launched.")
    if not dry_run and earlier and not again:
        raise SystemExit(f"{RUN} was started before (call {earlier['call_id']}, {earlier['started_at']}; "
                         f"{shown(call_path)}): `status` says how it stands. A second launch would train and bill "
                         "again; --again goes on with a run that failed or was stopped. Nothing was launched.")
    for line in plan_lines(prepared):
        print(line)
    if dry_run:
        if not prepared.get("uploaded"):
            print(f"not uploaded yet: `start` would refuse until `prepare {named()}` has run without "
                  "--dry-run")
        if earlier:
            print(f"started before (call {earlier.get('call_id')}, {earlier['started_at']}): `start` would refuse "
                  "without --again")
        print(f"DRY RUN: nothing was launched and Modal was not used. `start` would check the config on a CPU "
              f"({APP} check_config), look for earlier checkpoints and an unfinished training of this run in the "
              f"Volume, and then launch {APP} train on /runs/configs/{RUN}.yaml.")
        return

    import modal

    state = None
    if earlier:
        state, said = call_state(modal, earlier["call_id"])
        if state == "running":
            raise SystemExit(f"the earlier call {earlier['call_id']} of {RUN} is still running: two jobs would "
                             "write into one folder. Nothing was launched.")
        if state == "finished":
            raise SystemExit(f"the earlier call {earlier['call_id']} of {RUN} ended well: the run is done, and "
                             "`fetch` copies it. Started again, ai-toolkit would go on from its last save and not "
                             "train anew. Nothing was launched.")

    # Cheap CPU check first: the model path must resolve offline and the
    # dataset must be complete, before any GPU time is spent
    try:
        answer = modal.Function.from_name(APP, "check_config").remote(f"/runs/configs/{RUN}.yaml")
    except Exception as exc:
        if is_not_found(exc):
            raise SystemExit(f"the training app {APP} is not deployed on Modal ({type(exc).__name__}): deploy it "
                             "first, with the owner's yes: .venv/bin/modal deploy gpu/train_app.py. "
                             "Nothing was launched.") from None
        raise SystemExit(f"the config check on Modal failed ({type(exc).__name__}: "
                         f"{' '.join(str(exc).split())[:300]}). Nothing was launched.") from None
    print("config check:", answer)
    limits = answer.get("limits") if isinstance(answer, dict) else None
    if limits != {"train_timeout_s": TRAIN_TIMEOUT_S, "train_retries": TRAIN_RETRIES}:
        raise SystemExit(f"the deployed {APP} does not report the limits this script counts on (a timeout of "
                         f"{TRAIN_TIMEOUT_S} s and {TRAIN_RETRIES} retries; it reports {limits}): it was deployed "
                         "from other code. Deploy gpu/train_app.py again. Nothing was launched.")
    if (answer.get("pairs"), answer.get("pairs_sha256")) != (prepared["pairs"], prepared["pairs_sha256"]):
        raise SystemExit(f"the Volume holds {answer.get('pairs')} pairs, and they are not the {prepared['pairs']} "
                         f"that were prepared: run `prepare {named()}` again. Nothing was launched.")
    # ai-toolkit goes on from the newest save it finds under the run's name: a run that is meant to start
    # from nothing must find none, and one whose finished file is there has nothing left to train
    saves = [f for f in modal.Function.from_name(APP, "list_run").remote(f"/runs/lora/{RUN}")
             if f.endswith(".safetensors")]
    going = open_attempt(modal, {earlier["call_id"]} if earlier else ())
    if going:
        began = datetime.fromtimestamp(going[1], timezone.utc)
        raise SystemExit(f"the job's own notes in the Volume show a training of {RUN} that began "
                         f"{began.isoformat(timespec='seconds')} and has not ended (call {going[0]}): it may be "
                         "running, launched from elsewhere or by a launch whose record was lost. Its limit ends "
                         f"{(began + timedelta(seconds=TRAIN_TIMEOUT_S)).isoformat(timespec='seconds')}. "
                         "Nothing was launched.")
    if style_file() in saves:
        raise SystemExit(f"the Volume already holds the finished style file {style_file()}: this run is done, and "
                         "`fetch` copies it. A new training needs that folder removed from the Volume first. "
                         "Nothing was launched.")
    if saves and not again:
        raise SystemExit(f"the Volume already holds {len(saves)} checkpoint{'s' if len(saves) != 1 else ''} of "
                         f"{RUN} (/runs/lora/{RUN}/): ai-toolkit would go on from the newest and not train from "
                         "the start. --again goes on from them (a run that failed or was stopped); a fresh run "
                         "needs that folder removed from the Volume first. Nothing was launched.")
    if saves:
        print(f"going on from the {len(saves)} checkpoint{'s' if len(saves) != 1 else ''} the Volume holds of {RUN} "
              "(ai-toolkit takes the newest)")
    if earlier:
        if log_call(modal, earlier, state):
            print(f"the earlier call {earlier['call_id']} ({state}) is in the spend log: "
                  f"{earlier['logged']['wall_seconds']} s, about ${earlier['logged']['estimated_cost_usd']:.2f}")
        kept = LOCAL_RUN / f"call_{len(list(LOCAL_RUN.glob('call_*.json'))) + 1}.json"
        kept.write_text(json.dumps(earlier, indent=2) + "\n")
        call_path.unlink()
        print(f"the earlier call's record is kept as {shown(kept)}")
    # The launch is written down before it is made: a start that is cut off between the two must not
    # leave a job running that the next start knows nothing of
    train = modal.Function.from_name(APP, "train")
    LOCAL_RUN.mkdir(parents=True, exist_ok=True)
    info = {"run": RUN, "profile": PROFILE, "call_id": None, "started_at": now(), "limits": limits}
    call_path.write_text(json.dumps(info, indent=2) + "\n")
    try:
        call = train.spawn(f"/runs/configs/{RUN}.yaml")
    except Exception as exc:
        raise SystemExit(f"the launch gave no call id ({type(exc).__name__}: {' '.join(str(exc).split())[:300]}). "
                         + no_call_id(call_path)) from None
    info["call_id"] = call.object_id
    call_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"started {RUN}: call {call.object_id}")


def no_call_id(call_path) -> str:
    """What to do about a launch whose call id was never written down."""
    return (f"Whether a job is running is not known here: look at the app {APP} on Modal's pages. "
            f"{shown(call_path)} holds the launch's record; remove it once you know that no job of it runs, "
            "and nothing is launched while it is there.")


def read_call() -> dict:
    path = LOCAL_RUN / "call.json"
    if not path.exists():
        raise SystemExit(f"no run of {RUN} was started from here ({shown(path)} is not there): "
                         f"`start {named()}` launches one.")
    info = json.loads(path.read_text())
    if not info.get("call_id"):
        raise SystemExit(f"a launch of {RUN} was begun {info.get('started_at')} and its call id was not written "
                         "down. " + no_call_id(path))
    return info


def status():
    info = read_call()

    import modal

    state, said = call_state(modal, info["call_id"])
    minutes = (datetime.now(timezone.utc) - datetime.fromisoformat(info["started_at"])).total_seconds() / 60
    if state == "finished":
        print("finished:", said)
    elif state == "running":
        print(f"{RUN} still running (started {info['started_at']}, {minutes:.0f} min ago: about "
              f"${minutes / 60 * H100_PER_HOUR:.2f} so far by this script's figure)")
    else:
        print(f"{RUN} {'ended; Modal no longer keeps its result' if state == 'expired' else 'FAILED'}: {said}")
    files = modal.Function.from_name(APP, "list_run").remote(f"/runs/lora/{RUN}")
    ckpts = [f for f in files if f.endswith(".safetensors")]
    samples = [f for f in files if "/samples/" in f]
    print(f"checkpoints: {len(ckpts)}  samples: {len(samples)}")
    for f in ckpts[-3:]:
        print("  ", f)
    if style_file() in ckpts:
        print(f"the finished style file is there: {style_file()}")
    if state != "running" and not info.get("logged"):
        print("not in the spend log yet: `fetch` writes its line")


def fetch():
    info = read_call()

    import modal

    vol = modal.Volume.from_name(VOLUME)
    files = modal.Function.from_name(APP, "list_run").remote(f"/runs/lora/{RUN}")
    LOCAL_RUN.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in files:
        if not (f.endswith(".safetensors") or "/samples/" in f or f.endswith((".yaml", ".json"))):
            continue
        if "optimizer" in f:
            continue
        rel = f.removeprefix(f"/runs/lora/{RUN}/")
        if rel.startswith("/") or ".." in Path(rel).parts:
            continue
        dest = LOCAL_RUN / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Written beside its place and moved there whole: a fetch that is cut off leaves no half file under the name
        part = dest.with_name(dest.name + ".part")
        with part.open("wb") as fh:
            for chunk in vol.read_file(f.removeprefix("/runs")):
                fh.write(chunk)
        part.replace(dest)
        n += 1
    print(f"fetched {n} files into {LOCAL_RUN}")

    state, said = call_state(modal, info["call_id"])
    if state == "running":
        print(f"{RUN} is still running: its line in the spend log is written by a `fetch` after it has ended")
        return
    line = log_call(modal, info, state)
    if line is None:
        print(f"already in the spend log ({info['logged']['at']}: {info['logged']['wall_seconds']} s, about "
              f"${info['logged']['estimated_cost_usd']:.2f})")
        return
    (LOCAL_RUN / "call.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{RUN} {state}{'' if state == 'finished' else ' (' + str(said) + ')'}: {line['wall_seconds']} s on the "
          f"GPU by the job's own count, about ${line['estimated_cost_usd']:.2f}; written to {shown(LOG)}"
          + (f" ({line['note']})" if line.get("note") else ""))


def main(argv=None):
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "start", "status", "fetch"])
    ap.add_argument("--profile", default="oldcity", choices=[*PROFILES, AREA_PROFILE],
                    help="oldcity: the original (Gemini-target) run; clean: Candidate B; media: this town's; "
                         "area: the area PM_AREA picks (Old City's and Media's are the ones named here; any other "
                         "area gets one made from its name and from the plan of its training set)")
    ap.add_argument("--run-name", metavar="NAME",
                    help="train under this name instead of the profile's (a second style of the same town); the run "
                         "has files of its own everywhere, and nothing of the first style is replaced. Give it to "
                         "every command of the run")
    ap.add_argument("--dry-run", action="store_true",
                    help="prepare: build the folder and the config, print what would be uploaded, upload nothing. "
                         "start: print the cost, the limit and where the file will live, launch nothing. "
                         "Neither uses Modal")
    ap.add_argument("--leave-out", nargs="*", default=[], metavar="ID",
                    help="prepare: pair ids not to teach (struck after a look at the contact sheets)")
    ap.add_argument("--leave-out-file", metavar="PATH", help="prepare: a file of such ids, one a line")
    ap.add_argument("--mixed-prompts", action="store_true",
                    help="prepare: take a set whose pairs were drawn with more than one prompt version")
    ap.add_argument("--samples", nargs="+", metavar="FRAME",
                    help="prepare: the sample frames instead of the profile's (frames the set never saw)")
    ap.add_argument("--again", action="store_true",
                    help="start: go on with a run that failed or was stopped (ai-toolkit takes its newest checkpoint); "
                         "refused while the earlier call runs and after it ended well")
    ap.add_argument("--trainset", metavar="DIR", help="the training set's folder instead of the profile's (try-outs)")
    ap.add_argument("--run-dir", metavar="DIR",
                    help="where this run's local records and fetched files go instead of output/lora/<run>/")
    ap.add_argument("--log", metavar="PATH", help="the spend log instead of output/gpu_runs.jsonl (try-outs)")
    a = ap.parse_args(argv)
    if a.command != "prepare" and (a.leave_out or a.leave_out_file or a.mixed_prompts or a.samples):
        ap.error("--leave-out, --leave-out-file, --mixed-prompts and --samples belong to prepare")
    if a.command != "start" and a.again:
        ap.error("--again belongs to start")
    if a.dry_run and a.command not in ("prepare", "start"):
        ap.error("--dry-run belongs to prepare and start")
    use_profile(a.profile, a.trainset, a.run_dir, a.samples, a.run_name)
    if a.profile == AREA_PROFILE:
        # said first, every time: a shell without PM_AREA would otherwise work on Media without a word
        print(f"area {PICKED_AREA} (the one PM_AREA names; {DEFAULT_AREA} when it is not set): profile {PROFILE}, "
              f"run {RUN}")
    if a.log:
        LOG = Path(a.log)
    if a.command == "prepare":
        leave_out = list(dict.fromkeys([*a.leave_out, *(read_ids(a.leave_out_file) if a.leave_out_file else [])]))
        prepare(a.dry_run, leave_out, a.mixed_prompts)
    elif a.command == "start":
        start(a.dry_run, a.again)
    else:
        {"status": status, "fetch": fetch}[a.command]()


if __name__ == "__main__":
    main()
