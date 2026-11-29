"""The training profile for this town (scripts/14_train_lora.py) and the
training app's limits (gpu/train_app.py).

What changed (Nov. 26, 2026): a "media" profile beside the parent's two (its
own run, dataset, caption, training set and sample frames; the parent's
settings otherwise); the training job stops itself after three hours and is
not retried (the parent's: four hours and one retry), and counts those
hours per call; `start` says what the run will cost and where its file will
live before it launches, and refuses a set that is not prepared, too small
or not the one in the Volume, an app that is not deployed or was deployed
with other limits, and a second launch; `fetch` writes the run's GPU time
into the spend log, once.

Nothing here reaches Modal or any other host. The script and the app are
loaded with stand-ins for the modal package that hold no network code; a
connection raises, a key file is never read, the real spend log and the real
output folders are left as they are.
"""

import hashlib
import importlib.util
import json
import re
import socket
import subprocess
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from PIL import Image

from pixelmedia.projection import REPO_ROOT, Frame

PX = 16  # the stand-in area's frame size
MEDIA_RUN = "qe2511_media_r16_v1"
MEDIA_CAPTION = "Redraw this render as isometric pixel art in the pixel media style."
MEDIA_SAMPLES = ["frame_04_03", "frame_07_04", "frame_02_03"]
CELLS = [(c, r) for r in range(2, 7) for c in range(2, 10)]  # a full rectangle, named like the town's lattice
SNAPSHOT = "/weights/hf/hub/models--Qwen--Qwen-Image-Edit-2511/snapshots/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9"


def load_script():
    spec = importlib.util.spec_from_file_location("train_lora_14", REPO_ROOT / "scripts" / "14_train_lora.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def nothing_leaves_and_nothing_real_is_written(monkeypatch):
    """Every test: a connection raises, no key file is read, and the real
    spend log, the real run folder and the town's training set folder are
    after the test what they were before it."""
    def no_network(*args, **kwargs):
        raise AssertionError("a test tried to reach the network")

    for name in ("create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)

    import dotenv

    def no_key_file(*args, **kwargs):
        raise AssertionError("a key file was asked for")

    monkeypatch.setattr(dotenv, "load_dotenv", no_key_file)

    def state(path):
        return (path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else None

    watched = [REPO_ROOT / "output" / "gpu_runs.jsonl", REPO_ROOT / "output" / "lora",
               REPO_ROOT / "output" / "media_borough" / "trainset"]
    before = [state(p) for p in watched]
    yield
    assert [state(p) for p in watched] == before, "a test wrote in the real output folders"


# --- a made-up area, a made-up set, a modal that reaches nothing ---------------------

def toy_area(script, monkeypatch, tmp_path):
    """Point the script at a made-up area in tmp_path: a full rectangle of
    16 px frames named like the town's, each with a render."""
    frames = [Frame(col=c, row=r, x0=c * PX, y0=r * PX, size=PX) for c, r in CELLS]
    monkeypatch.setattr(script, "load_config", lambda name=None: {"name": name, "camera": {"frame_px": PX}})
    monkeypatch.setattr(script, "area_setup", lambda cfg: (None, None, frames))
    monkeypatch.setattr(script, "area_dir", lambda cfg, *parts: tmp_path.joinpath("output", cfg["name"], *parts))
    renders = tmp_path / "output" / "media_borough" / "renders"
    renders.mkdir(parents=True)
    for f in frames:
        Image.new("RGB", (PX, PX), (f.col * 20, f.row * 30, 90)).save(renders / f"{f.name}.png")
    return frames


def lattice_ids(n, skip=("frame_04_03", "frame_07_04", "frame_02_03", "frame_05_06")):
    names = [f"frame_{c:02d}_{r:02d}" for c, r in CELLS if f"frame_{c:02d}_{r:02d}" not in skip]
    return [f"lattice_{name}" for name in names[:n]]


def row_of(vid, status="ok", prompt="redraw_v5", **more):
    """A manifest row as scripts/13_build_trainset.py writes one."""
    if vid.startswith("lattice_"):
        c, r = int(vid[-5:-3]), int(vid[-2:])
        kind, box = "lattice", [c * PX, r * PX, PX, PX]
    elif vid.startswith("zoom_"):
        c, r, qx, qy = int(vid[11:13]), int(vid[14:16]), int(vid[-2]), int(vid[-1])
        kind, box = "zoom", [c * PX + qx * PX // 2, r * PX + qy * PX // 2, PX // 2, PX // 2]
    else:
        kind, box = "shift", [int(vid[6:11]), int(vid[12:17]), PX, PX]
    return {"id": vid, "kind": kind, "mosaic_xywh": box, "zoom": PX / box[2], "target_source": "gemini-3-pro-image",
            "prompt_version": prompt, "status": status, **more}


def make_set(folder, rows, missing=()):
    """A training set as scripts/13 leaves one: control/, target/ and manifest.jsonl."""
    for kind, colour in (("control", (90, 120, 90)), ("target", (200, 180, 140))):
        (folder / kind).mkdir(parents=True, exist_ok=True)
        for r in rows:
            if r["status"] == "ok" and (r["id"], kind) not in missing:
                Image.new("RGB", (PX, PX), colour).save(folder / kind / f"{r['id']}.png")
    (folder / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


class NotFoundError(Exception):
    """Named as Modal's own answer for an app that is not deployed."""


class OutputExpiredError(Exception):
    """Named as Modal's own answer for a call whose result is no longer kept."""


def unreachable_modal():
    """A modal that fails the test if anything of it is used."""
    def reached(name):
        raise AssertionError(f"modal.{name} was reached")

    mod = types.ModuleType("modal")
    mod.__getattr__ = reached
    return mod


def stand_in_modal(*, deployed=True, answer=None, states=None, listing=(), files=None, remote_copy=False,
                   launched_before=0):
    """A modal for the launch script that holds no network code. `answer`
    is what check_config says (an exception is raised instead); `states`
    {call id: "running" | "finished" | "failed" | "expired"}; `listing`
    what list_run finds; `files` {Volume path: bytes}; `remote_copy`
    whether the dataset is in the Volume already; `launched_before` how
    many calls were launched earlier (a new call gets the next id).
    Returns (module, seen)."""
    seen = {"remote": [], "spawn": [], "uploads": [], "removed": [], "reads": [], "events": []}
    states, files = dict(states or {}), dict(files or {})

    class Batch:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def put_directory(self, local, remote):
            seen["uploads"].append(("dir", local, remote))
            seen["events"].append("upload")

        def put_file(self, local, remote):
            seen["uploads"].append(("file", local, remote))

    class Volume:
        def batch_upload(self, force=False):
            assert force is True
            return Batch()

        def remove_file(self, path, recursive=False):
            seen["removed"].append((path, recursive))
            seen["events"].append("remove")
            if not remote_copy:
                raise FileNotFoundError(path)

        def read_file(self, path):
            seen["reads"].append(path)
            if path not in files:
                raise FileNotFoundError(path)
            return [files[path][:5], files[path][5:]]

    class Function:
        def __init__(self, app, name):
            self.app, self.name = app, name

        def remote(self, *args):
            seen["remote"].append((self.app, self.name, args))
            if not deployed:
                raise NotFoundError(f"App '{self.app}' not found in environment 'main'")
            if self.name == "check_config":
                if isinstance(answer, Exception):
                    raise answer
                return answer
            return list(listing)

        def spawn(self, *args):
            print("<<the launch>>")
            seen["spawn"].append((self.app, self.name, args))
            return types.SimpleNamespace(object_id=f"fc-stand-in-{launched_before + len(seen['spawn'])}")

    class Call:
        def __init__(self, call_id):
            self.call_id = call_id

        def get(self, timeout=None):
            assert timeout == 0
            state = states.get(self.call_id, "running")
            if state == "running":
                raise TimeoutError()
            if state == "failed":
                raise RuntimeError("ai-toolkit exited with 1")
            if state == "expired":
                raise OutputExpiredError()
            return "ok"

    mod = types.ModuleType("modal")
    mod.Function = types.SimpleNamespace(from_name=Function)
    mod.Volume = types.SimpleNamespace(from_name=lambda name, **kw: (seen.setdefault("volume", name), Volume())[1])
    mod.FunctionCall = types.SimpleNamespace(from_id=Call)
    mod.exception = types.SimpleNamespace(NotFoundError=NotFoundError)
    return mod, seen


def good_answer(script, prepared, **over):
    """What the deployed app's check_config says of a set that is the prepared one."""
    return {"model": SNAPSHOT, "pairs": prepared["pairs"], "pairs_sha256": prepared["pairs_sha256"],
            "limits": {"train_timeout_s": 3 * 3600, "train_retries": 0}, **over}


@pytest.fixture
def media(monkeypatch, tmp_path):
    """The script on the media profile, pointed at a made-up area and at
    folders of the test's own. Returns a namespace: script, set, run, log."""
    script = load_script()
    toy_area(script, monkeypatch, tmp_path)
    box = types.SimpleNamespace(script=script, set=tmp_path / "trainset", run=tmp_path / "lora_run",
                                log=tmp_path / "gpu_runs.jsonl", tmp=tmp_path)
    script.use_profile("media", box.set, box.run)
    monkeypatch.setattr(script, "LOG", box.log)
    monkeypatch.setitem(sys.modules, "modal", unreachable_modal())
    return box


def prepared_and_uploaded(media, monkeypatch, n=24):
    """A set of n pairs, prepared and uploaded under a stand-in modal."""
    make_set(media.set, [row_of(v) for v in lattice_ids(n)])
    modal, seen = stand_in_modal()
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.prepare()
    monkeypatch.setitem(sys.modules, "modal", unreachable_modal())
    return json.loads((media.run / "prepared.json").read_text())


# --- the profiles ---------------------------------------------------------------------

def parents_config(run, dataset, caption, samples, sample_every, note, pairs):
    """What the trainer was told by the script as it was (HEAD 7b888a2), written out."""
    ds = f"/runs/datasets/{dataset}"
    return {
        "job": "extension",
        "config": {"name": run, "process": [{
            "type": "diffusion_trainer", "training_folder": "/runs/lora", "device": "cuda:0",
            "network": {"type": "lora", "linear": 16, "linear_alpha": 16},
            "save": {"dtype": "float16", "save_every": 250, "max_step_saves_to_keep": 8},
            "datasets": [{"folder_path": f"{ds}/target", "control_path": [f"{ds}/control"], "caption_ext": "txt",
                          "caption_dropout_rate": 0.05, "resolution": [768, 1024]}],
            "train": {"batch_size": 1, "cache_text_embeddings": True, "steps": 2000, "gradient_accumulation": 1,
                      "timestep_type": "weighted", "train_unet": True, "train_text_encoder": False,
                      "gradient_checkpointing": True, "noise_scheduler": "flowmatch", "optimizer": "adamw8bit",
                      "lr": 1e-4, "dtype": "bf16"},
            "model": {"name_or_path": SNAPSHOT, "arch": "qwen_image_edit_plus", "quantize": False,
                      "quantize_te": True, "qtype_te": "qfloat8", "low_vram": False},
            "sample": {"sampler": "flowmatch", "sample_every": sample_every, "sample_start_step": 0, "width": 1024,
                       "height": 1024,
                       "samples": [{"prompt": caption, "ctrl_img_1": f"{ds}/heldout/{area}__{name}.png"}
                                   for area, name in samples],
                       "neg": " ", "seed": 42, "walk_seed": False, "guidance_scale": 4, "sample_steps": 30},
        }]},
        "meta": {"name": run, "version": "1.0", "pairs": pairs, "targets": note},
    }


PARENTS = {
    "oldcity": ("qe2511_oldcity_r16_v1", "oldcity_v1",
                "Redraw this render as isometric pixel art in the pixel philly style.",
                [("oldcity", "frame_04_03"), ("oldcity", "frame_05_02"), ("oldcity", "frame_04_02")], 500,
                "gemini-3-pro-image redraw_v3, water repainted; internal use only",
                ("output", "oldcity", "trainset")),
    "clean": ("qe2511_clean_r16_v1", "clean_v1",
              "Redraw this render as isometric pixel art in the pixel philly clean style.",
              [("atlas_passyunk_fac", "frame_01_01"), ("atlas_cityhall_fac", "frame_01_01"),
               ("atlas_porch_fac", "frame_01_01")], 1000,
              "Qwen-Image-Edit-2511 + Lightning-8, no style LoRA, prompt 'Redraw this render as isometric pixel "
              "art.', on City open-data renders; filtered; see manifest.jsonl",
              ("output", "trainset_clean")),
}


def config_of(script, tmp_path, pairs):
    """script.config(pairs) with the sample captions where it reads them."""
    ds = tmp_path / f"aitk_{script.RUN}"
    (ds / "heldout").mkdir(parents=True)
    for area, name in script.HELDOUT:
        (ds / "heldout" / f"{area}__{name}.txt").write_text(f"{script.CAPTION}\n")
    script.LOCAL_DS = ds
    return script.config(pairs)


@pytest.mark.parametrize("profile", ["oldcity", "clean"])
def test_the_parents_profiles_tell_the_trainer_what_they_always_did(profile, tmp_path):
    # Pins what must not change: this passes on the script as it was
    run, dataset, caption, samples, every, note, trainset = PARENTS[profile]
    script = load_script()
    script.use_profile(profile)
    assert (script.RUN, script.DATASET, script.CAPTION, script.HELDOUT, script.SAMPLE_EVERY, script.TARGETS_NOTE) \
        == (run, dataset, caption, samples, every, note)
    assert script.TRAINSET == REPO_ROOT.joinpath(*trainset) and script.LOCAL_DS == script.TRAINSET / "aitk"
    assert script.LOCAL_RUN == REPO_ROOT / "output" / "lora" / run
    told = config_of(script, tmp_path, 141)
    expected = parents_config(run, dataset, caption, samples, every, note, 141)
    assert told == expected
    assert yaml.safe_dump(told, sort_keys=False) == yaml.safe_dump(expected, sort_keys=False)  # in the same order


def test_the_default_profile_is_still_the_parents():
    script = load_script()
    assert script.RUN == "qe2511_oldcity_r16_v1" and script.DATASET == "oldcity_v1"
    assert script.TRAINSET == REPO_ROOT / "output" / "oldcity" / "trainset"
    # ... and switching back from another profile gives it whole (as it was, "oldcity" left the other's settings)
    script.use_profile("clean")
    script.use_profile("oldcity")
    assert (script.RUN, script.SAMPLE_EVERY) == ("qe2511_oldcity_r16_v1", 500)
    assert script.TRAINSET == REPO_ROOT / "output" / "oldcity" / "trainset"


def test_the_media_profile_is_as_decided():
    script = load_script()
    script.use_profile("media")
    assert script.RUN == MEDIA_RUN and script.DATASET == "media_v1" and script.CAPTION == MEDIA_CAPTION
    assert script.TRAINSET == REPO_ROOT / "output" / "media_borough" / "trainset"
    assert script.LOCAL_DS == script.TRAINSET / "aitk"
    assert script.LOCAL_RUN == REPO_ROOT / "output" / "lora" / MEDIA_RUN
    assert script.HELDOUT == [("media_borough", n) for n in MEDIA_SAMPLES] and script.SAMPLE_EVERY == 500
    assert script.AREA == "media_borough"
    # a try-out is pointed at folders of its own, and other sample frames can be named
    script.use_profile("media", "/somewhere/set", "/somewhere/run", ["frame_05_06"])
    assert (script.TRAINSET, script.LOCAL_DS, script.LOCAL_RUN) \
        == (Path("/somewhere/set"), Path("/somewhere/set/aitk"), Path("/somewhere/run"))
    assert script.HELDOUT == [("media_borough", "frame_05_06")]
    with pytest.raises(SystemExit, match="the clean profile has none"):
        script.use_profile("clean", samples=["frame_01_01"])


def test_media_tells_the_trainer_the_parents_settings_under_its_own_names(tmp_path):
    script = load_script()
    script.use_profile("media")
    told = config_of(script, tmp_path, 140)
    samples = [("media_borough", n) for n in MEDIA_SAMPLES]
    note = "{sources} {prompts}; water as the teacher drew it"  # filled in by prepare, from the manifest
    assert told == parents_config(MEDIA_RUN, "media_v1", MEDIA_CAPTION, samples, 500, note, 140)
    trainer = told["config"]["process"][0]
    assert trainer["network"] == {"type": "lora", "linear": 16, "linear_alpha": 16}
    assert trainer["train"]["steps"] == 2000 and trainer["train"]["lr"] == 1e-4
    assert trainer["datasets"][0]["resolution"] == [768, 1024] and trainer["save"]["save_every"] == 250
    assert trainer["training_folder"] == "/runs/lora" and told["config"]["name"] == MEDIA_RUN
    assert "philly" not in yaml.safe_dump(told) and "oldcity" not in yaml.safe_dump(told)


# --- any town: the profile of the area PM_AREA picks, and a run under a name of its own ----

TOWN = "springfield"
TOWN_RUN = "qe2511_springfield_r16_v1"
TOWN_CAPTION = "Redraw this render as isometric pixel art in the pixel springfield style."
# the frames a set held out, in the order its plan.json names them (the lattice's)
TOWN_HELD = ["frame_02_03", "frame_04_03", "frame_07_04", "frame_05_06"]


def town_area(script, monkeypatch, tmp_path, name=TOWN):
    """Point the script at a made-up area that PM_AREA picks and that has no
    profile of its own: the toy area's frames under another name, each with
    a render. Returns the folder its training set is built in."""
    frames = [Frame(col=c, row=r, x0=c * PX, y0=r * PX, size=PX) for c, r in CELLS]
    monkeypatch.setattr(script, "load_config", lambda asked=None: {"name": asked or name, "camera": {"frame_px": PX}})
    monkeypatch.setattr(script, "area_setup", lambda cfg: (None, None, frames))
    monkeypatch.setattr(script, "area_dir", lambda cfg, *parts: tmp_path.joinpath("output", cfg["name"], *parts))
    renders = tmp_path / "output" / name / "renders"
    renders.mkdir(parents=True)
    for f in frames:
        Image.new("RGB", (PX, PX), (f.col * 20, f.row * 30, 90)).save(renders / f"{f.name}.png")
    return tmp_path / "output" / name / "trainset"


def write_plan(folder, area=TOWN, held=tuple(TOWN_HELD), repainted=False):
    """The plan.json scripts/13_build_trainset.py leaves beside a set (the keys the training script reads)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps({
        "area": area, "prompt_version": "redraw_v5", "qa_rule": "copy", "water_repainted": repainted,
        "held_out_frames": list(held), "held_out_views": [], "pairs_planned": {"total": 0}, "views": []}) + "\n")


@pytest.fixture
def town(monkeypatch, tmp_path):
    """The script on a made-up town without a profile, and folders of the
    test's own. Returns a namespace: script, set, run, log, argv (what a
    command line of this town carries after the command)."""
    script = load_script()
    folder = town_area(script, monkeypatch, tmp_path)
    box = types.SimpleNamespace(script=script, set=folder, run=tmp_path / "lora_run",
                                log=tmp_path / "gpu_runs.jsonl", tmp=tmp_path)
    box.argv = ["--profile", "area", "--run-dir", str(box.run), "--log", str(box.log)]
    monkeypatch.setattr(script, "LOG", box.log)
    monkeypatch.setitem(sys.modules, "modal", unreachable_modal())
    return box


def took_the_town(run=TOWN_RUN) -> str:
    """The line every command of `--profile area` says first: a shell without PM_AREA would otherwise work on
    Media without a word."""
    return f"area {TOWN} (the one PM_AREA names; media_borough when it is not set): profile area, run {run}"


def settings_of(script):
    return (script.PROFILE, script.AREA, script.RUN, script.DATASET, script.CAPTION, script.TRAINSET, script.LOCAL_DS,
            script.LOCAL_RUN, script.HELDOUT, script.SAMPLE_EVERY, script.TARGETS_NOTE)


def test_a_town_without_a_profile_gets_one_from_its_name_and_its_sets_plan(town, monkeypatch, tmp_path):
    make_set(town.set, [row_of(v) for v in lattice_ids(24)])
    write_plan(town.set)
    script = town.script
    script.use_profile("area", run_dir=town.run)
    assert (script.PROFILE, script.AREA) == ("area", TOWN)
    assert (script.RUN, script.DATASET, script.CAPTION) == (TOWN_RUN, "springfield_v1", TOWN_CAPTION)
    assert (script.TRAINSET, script.LOCAL_DS, script.LOCAL_RUN) == (town.set, town.set / "aitk", town.run)
    # three sample frames, as the profiles written out have: the first three the set held out
    assert script.HELDOUT == [(TOWN, n) for n in TOWN_HELD[:3]] and script.SAMPLE_EVERY == 500
    assert script.TARGETS_NOTE == "{sources} {prompts}; water as the teacher drew it"
    # ... and everything else the trainer is told is the parent's, as it is for this town
    told = config_of(script, tmp_path, 24)
    assert told == parents_config(TOWN_RUN, "springfield_v1", TOWN_CAPTION, [(TOWN, n) for n in TOWN_HELD[:3]], 500,
                                  "{sources} {prompts}; water as the teacher drew it", 24)
    assert "media" not in yaml.safe_dump(told) and "philly" not in yaml.safe_dump(told)
    # without --run-dir its files lie where every run's do
    script.use_profile("area")
    assert script.LOCAL_RUN == REPO_ROOT / "output" / "lora" / TOWN_RUN
    # a set whose river was repainted says so in the note; an area's name of two words stands in the caption as
    # it is written, so that a caption typed from the name is the caption that was taught
    other = town_area(script, monkeypatch, tmp_path, "new_hope")
    write_plan(other, area="new_hope", held=["frame_09_06"], repainted=True)
    script.use_profile("area", run_dir=town.run)
    assert (script.RUN, script.DATASET) == ("qe2511_new_hope_r16_v1", "new_hope_v1")
    assert script.CAPTION == "Redraw this render as isometric pixel art in the pixel new_hope style."
    assert script.HELDOUT == [("new_hope", "frame_09_06")]
    assert script.TARGETS_NOTE == "{sources} {prompts}; water repainted"
    assert script.TRAINSET == other
    # a set without a plan: no sample frame is guessed, and the note says nothing of the water
    (other / "plan.json").unlink()
    script.use_profile("area", run_dir=town.run)
    assert script.HELDOUT == [] and script.TARGETS_NOTE == "{sources} {prompts}"
    (other / "plan.json").write_text("not json")
    script.use_profile("area", run_dir=town.run)
    assert script.HELDOUT == []
    # an area whose name is no folder's name gets no run
    town_area(script, monkeypatch, tmp_path, "up/there")
    with pytest.raises(SystemExit, match="gives no name for a run"):
        script.use_profile("area", run_dir=town.run)


@pytest.mark.parametrize("area,profile", [("media_borough", "media"), ("oldcity", "oldcity")])
def test_on_an_area_with_a_profile_of_its_own_the_areas_profile_is_that_one(area, profile, monkeypatch):
    script = load_script()
    assert script.OWN_PROFILE[area] == profile and set(script.OWN_PROFILE.values()) <= set(script.PROFILES)
    monkeypatch.setattr(script, "load_config", lambda asked=None: {"name": asked or area})
    script.use_profile("area")
    as_area = settings_of(script)
    script.use_profile(profile)
    assert as_area == settings_of(script) and script.PROFILE == profile  # name for name, the profile's name too
    # every profile that says which area its pairs lie on is that area's own
    for name, p in script.PROFILES.items():
        if p.get("AREA"):
            assert script.OWN_PROFILE[p["AREA"]] == name


def test_the_area_is_the_one_every_script_reads(monkeypatch):
    # PM_AREA picks it, by the loader all scripts share; without it the area is this town
    script = load_script()
    monkeypatch.setenv("PM_AREA", "media_borough")
    script.use_profile("area")
    assert (script.PROFILE, script.RUN) == ("media", MEDIA_RUN)
    monkeypatch.delenv("PM_AREA")
    script.use_profile("area")
    assert (script.PROFILE, script.RUN) == ("media", MEDIA_RUN)
    monkeypatch.setenv("PM_AREA", "oldcity")
    script.use_profile("area")
    assert (script.PROFILE, script.RUN) == ("oldcity", "qe2511_oldcity_r16_v1")


def test_a_new_towns_style_is_prepared_launched_and_looked_at_from_the_command_line_alone(town, monkeypatch, capsys):
    ids = lattice_ids(24)
    make_set(town.set, [row_of(v) for v in ids])
    write_plan(town.set)
    script, ds = town.script, town.set / "aitk"
    script.main(["prepare", "--dry-run", *town.argv])
    assert sorted(p.name for p in ds.iterdir()) == ["control", "heldout", f"{TOWN_RUN}.yaml", "target"]
    assert {(ds / "target" / f"{v}.txt").read_text() for v in ids} == {TOWN_CAPTION + "\n"}
    held = sorted(p.name for p in (ds / "heldout").iterdir())
    assert held == sorted(f"{TOWN}__{n}.{ext}" for n in TOWN_HELD[:3] for ext in ("png", "txt"))
    told = yaml.safe_load((ds / f"{TOWN_RUN}.yaml").read_text())
    note = "gemini-3-pro-image redraw_v5; water as the teacher drew it"  # read from the manifest's rows
    assert told == parents_config(TOWN_RUN, "springfield_v1", TOWN_CAPTION, [(TOWN, n) for n in TOWN_HELD[:3]], 500,
                                  note, 24)
    said = capsys.readouterr().out
    # every command says first which area it took: a shell without PM_AREA would work on Media without a word
    assert said.splitlines()[0] == took_the_town()
    assert said.splitlines()[1] == f"area: run {TOWN_RUN}, dataset springfield_v1, from {town.set}"
    assert f"caption of every pair: {TOWN_CAPTION}" in said
    assert "sample inputs every 500 steps: frame_02_03, frame_04_03, frame_07_04" in said
    assert said.rstrip().endswith("DRY RUN: nothing was uploaded and Modal was not used.")

    modal, seen = stand_in_modal()
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main(["prepare", *town.argv])
    assert seen["uploads"] == [("dir", str(ds), "/datasets/springfield_v1"),
                               ("file", str(ds / f"{TOWN_RUN}.yaml"), f"/configs/{TOWN_RUN}.yaml")]
    prepared = json.loads((town.run / "prepared.json").read_text())
    assert (prepared["profile"], prepared["run"], prepared["caption"]) == ("area", TOWN_RUN, TOWN_CAPTION)
    assert prepared["samples"] == [f"{TOWN}__{n}" for n in TOWN_HELD[:3]] and prepared["uploaded"] is True

    modal, seen = stand_in_modal(answer=good_answer(script, prepared))
    monkeypatch.setitem(sys.modules, "modal", modal)
    capsys.readouterr()
    script.main(["start", *town.argv])
    said = capsys.readouterr().out
    assert said.splitlines()[0] == took_the_town()
    assert said.splitlines()[1] == (f"run {TOWN_RUN} (area): 24 pairs, 2,000 steps, rank 16, on one H100 of the Modal "
                                    "app pixel-media-train")
    assert f"the style file: /runs/lora/{TOWN_RUN}/{TOWN_RUN}.safetensors in the Modal Volume pm-runs" in said
    assert seen["remote"] == [("pixel-media-train", "check_config", (f"/runs/configs/{TOWN_RUN}.yaml",)),
                              ("pixel-media-train", "list_run", (f"/runs/lora/{TOWN_RUN}",))]
    assert seen["spawn"] == [("pixel-media-train", "train", (f"/runs/configs/{TOWN_RUN}.yaml",))]
    info = json.loads((town.run / "call.json").read_text())
    assert (info["run"], info["profile"], info["call_id"]) == (TOWN_RUN, "area", "fc-stand-in-1")

    modal, seen = stand_in_modal(states={"fc-stand-in-1": "running"},
                                 listing=[f"/runs/lora/{TOWN_RUN}/{TOWN_RUN}_000000250.safetensors"])
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main(["status", *town.argv])
    said = capsys.readouterr().out
    assert said.splitlines()[0] == took_the_town()
    assert said.splitlines()[1].startswith(f"{TOWN_RUN} still running") and "checkpoints: 1  samples: 0" in said
    assert seen["remote"] == [("pixel-media-train", "list_run", (f"/runs/lora/{TOWN_RUN}",))]
    assert not town.log.exists()


def test_a_town_whose_set_held_no_frame_out_is_asked_for_its_sample_frames(town, capsys):
    # the first 24 frames of the lattice (its rows 2 to 4), none held out: rows 5 and 6 are ground the set never saw
    make_set(town.set, [row_of(v) for v in lattice_ids(24, skip=())])
    write_plan(town.set, held=())
    for _ in range(2):  # ... and the same of a set that has no plan at all
        with pytest.raises(SystemExit) as stop:
            town.script.main(["prepare", "--dry-run", *town.argv])
        assert str(stop.value) == (f"no sample frame: the plan of the set ({town.set / 'plan.json'}) names no frame "
                                   "that was held out. Name frames the set never saw with --samples: the trainer "
                                   "draws them as it goes, and they show which checkpoint to take. Nothing was built "
                                   "or uploaded.")
        assert not (town.set / "aitk").exists() and not town.run.exists()
        (town.set / "plan.json").unlink(missing_ok=True)
    # a frame that is named is checked like any sample frame: not one the set was taught
    with pytest.raises(SystemExit, match="must be ground the set never saw, but frame_02_02 is in 1 pair"):
        town.script.main(["prepare", "--dry-run", *town.argv, "--samples", "frame_02_02"])
    with pytest.raises(SystemExit, match="not frames of springfield: frame_77_77"):
        town.script.main(["prepare", "--dry-run", *town.argv, "--samples", "frame_77_77"])
    capsys.readouterr()
    town.script.main(["prepare", "--dry-run", *town.argv, "--samples", "frame_05_06", "frame_09_05"])
    assert "sample inputs every 500 steps: frame_05_06, frame_09_05" in capsys.readouterr().out
    held = sorted(p.name for p in (town.set / "aitk" / "heldout").iterdir())
    assert held == sorted(f"{TOWN}__{n}.{ext}" for n in ("frame_05_06", "frame_09_05") for ext in ("png", "txt"))


def test_a_set_planned_for_another_town_is_not_taught_under_this_ones_name(town):
    make_set(town.set, [row_of(v) for v in lattice_ids(24)])
    write_plan(town.set, area="shelbyville")
    for command in ("prepare", "start", "status", "fetch"):
        with pytest.raises(SystemExit) as stop:
            town.script.main([command, *town.argv])
        assert str(stop.value) == (f"the set in {town.set} was planned for shelbyville, not for springfield, the area "
                                   "PM_AREA picks: a style is taught its own area's pairs. Nothing was built, "
                                   "uploaded or launched.")
    assert not (town.set / "aitk").exists() and not town.run.exists()
    # the same of a set that --trainset names
    elsewhere = town.tmp / "a_set"
    make_set(elsewhere, [row_of(v) for v in lattice_ids(24)])
    write_plan(elsewhere, area="shelbyville")
    with pytest.raises(SystemExit, match="was planned for shelbyville, not for springfield"):
        town.script.main(["prepare", "--dry-run", *town.argv, "--trainset", str(elsewhere)])
    write_plan(elsewhere)
    town.script.main(["prepare", "--dry-run", *town.argv, "--trainset", str(elsewhere)])
    assert (elsewhere / "aitk" / f"{TOWN_RUN}.yaml").exists()


def test_a_second_style_of_a_town_is_trained_under_a_name_of_its_own(town, monkeypatch, capsys):
    second = "qe2511_springfield_r16_v2"
    make_set(town.set, [row_of(v) for v in lattice_ids(24)])
    write_plan(town.set)
    script = town.script
    first_run, second_run = town.tmp / "run_1", town.tmp / "run_2"
    first = ["--profile", "area", "--run-dir", str(first_run), "--log", str(town.log)]
    argv = ["--profile", "area", "--run-name", second, "--run-dir", str(second_run), "--log", str(town.log)]

    # the first style is prepared and uploaded, and then the second
    modal, seen = stand_in_modal()
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main(["prepare", *first])
    first_config = town.set / "aitk" / f"{TOWN_RUN}.yaml"
    before = {p.relative_to(town.set): p.read_bytes() for p in (town.set / "aitk").rglob("*") if p.is_file()}
    before[Path("prepared.json")] = (first_run / "prepared.json").read_bytes()
    modal, seen = stand_in_modal(remote_copy=True)
    monkeypatch.setitem(sys.modules, "modal", modal)
    capsys.readouterr()
    script.main(["prepare", *argv])
    assert capsys.readouterr().out.splitlines()[0] == took_the_town(second)
    # everything of the second style is its own: the run, its config, its dataset in the Volume, its local copy
    prepared = json.loads((second_run / "prepared.json").read_text())
    assert (prepared["run"], prepared["dataset"], prepared["caption"]) == (second, f"{second}_pairs", TOWN_CAPTION)
    ds = town.set / f"aitk_{second}"
    assert prepared["folder"] == str(ds) and prepared["config"] == str(ds / f"{second}.yaml")
    assert seen["removed"] == [(f"/datasets/{second}_pairs", True)]  # only its own earlier copy is cleared
    assert seen["uploads"] == [("dir", str(ds), f"/datasets/{second}_pairs"),
                               ("file", str(ds / f"{second}.yaml"), f"/configs/{second}.yaml")]
    told = yaml.safe_load((ds / f"{second}.yaml").read_text())
    assert told["config"]["name"] == second and told["meta"]["name"] == second
    assert told["config"]["process"][0]["datasets"][0]["folder_path"] == f"/runs/datasets/{second}_pairs/target"
    assert script.style_file() == f"/runs/lora/{second}/{second}.safetensors"
    # ... and nothing of the first style was touched: its local copy and config, its record, its dataset's name
    after = {p.relative_to(town.set): p.read_bytes() for p in (town.set / "aitk").rglob("*") if p.is_file()}
    after[Path("prepared.json")] = (first_run / "prepared.json").read_bytes()
    assert after == before and first_config.exists()
    assert json.loads(before[Path("prepared.json")])["remote"]["dataset"] == "/datasets/springfield_v1"

    # the second style is launched on its own config; the first can still be launched afterwards
    modal, seen = stand_in_modal(answer=good_answer(script, prepared))
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main(["start", *argv])
    assert seen["remote"] == [("pixel-media-train", "check_config", (f"/runs/configs/{second}.yaml",)),
                              ("pixel-media-train", "list_run", (f"/runs/lora/{second}",))]
    assert seen["spawn"] == [("pixel-media-train", "train", (f"/runs/configs/{second}.yaml",))]
    assert json.loads((second_run / "call.json").read_text())["run"] == second
    modal, seen = stand_in_modal(answer=good_answer(script, json.loads(before[Path("prepared.json")])))
    monkeypatch.setitem(sys.modules, "modal", modal)
    script.main(["start", *first])
    assert seen["spawn"] == [("pixel-media-train", "train", (f"/runs/configs/{TOWN_RUN}.yaml",))]
    monkeypatch.setitem(sys.modules, "modal", unreachable_modal())

    # the lines that say what to run next name the run
    third = [*argv[:2], "--run-name", "qe2511_springfield_r16_v3", "--run-dir", str(town.tmp / "run_3")]
    script.main(["prepare", "--dry-run", *third])
    capsys.readouterr()
    script.main(["start", "--dry-run", *third])
    assert ("not uploaded yet: `start` would refuse until `prepare --profile area --run-name "
            "qe2511_springfield_r16_v3` has run without --dry-run") in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        script.main(["status", *third])
    assert str(stop.value).endswith("`start --profile area --run-name qe2511_springfield_r16_v3` launches one.")
    # ... and a command without the name is of the town's first run
    with pytest.raises(SystemExit, match=f"is of another run \\({second}\\), not of {TOWN_RUN}: run `prepare --profile "
                                         "area` first"):
        script.main(["start", "--dry-run", "--profile", "area", "--run-dir", str(second_run)])
    # without --run-dir the run's files lie under its own name
    script.use_profile("area", run=second)
    assert script.LOCAL_RUN == REPO_ROOT / "output" / "lora" / second and script.LOCAL_DS == town.set / f"aitk_{second}"


def test_a_run_is_named_so_that_it_takes_no_other_runs_place(town, monkeypatch):
    script = town.script
    # a profile that is written out takes a name the same way; its own name is no other name
    script.use_profile("media", run="qe2511_media_r16_v2")
    assert (script.RUN, script.DATASET, script.CAPTION) == ("qe2511_media_r16_v2", "qe2511_media_r16_v2_pairs",
                                                            MEDIA_CAPTION)
    assert script.LOCAL_DS == script.TRAINSET / "aitk_qe2511_media_r16_v2"
    assert script.named() == "--profile media --run-name qe2511_media_r16_v2"
    for run in (MEDIA_RUN, None):
        script.use_profile("media", run=run)
        assert (script.RUN, script.DATASET, script.named()) == (MEDIA_RUN, "media_v1", "--profile media")
        assert script.LOCAL_DS == script.TRAINSET / "aitk"
    # a name that is no folder's name is refused before anything is built; an empty one (a variable that was
    # never set) is not taken for "the first run"
    for bad in ("", "../elsewhere", "a/b", ".hidden", "two words", "x" * 81, "-rf"):
        with pytest.raises(SystemExit, match="--run-name: .* a run's name is a folder in the Volume"):
            script.use_profile("media", run=bad)
    with pytest.raises(SystemExit, match="--run-name: '' is not letters"):
        script.main(["status", *town.argv, "--run-name", ""])
    # the name of another profile's run is not taken: its config, its folder and its records would be replaced
    for profile, other, run in (("area", "media", MEDIA_RUN), ("media", "oldcity", "qe2511_oldcity_r16_v1"),
                                ("oldcity", "clean", "qe2511_clean_r16_v1")):
        with pytest.raises(SystemExit) as stop:
            script.use_profile(profile, run=run)
        assert str(stop.value).startswith(f"--run-name: {run} is the {other} profile's (run {run}, dataset ")
        assert str(stop.value).endswith("Nothing was built, uploaded or launched.")
    # a named run's dataset can never be a profile's own: those end in _v1, a named run's in _pairs
    for name in ("media_v1", "springfield_v1", "oldcity_v1"):
        script.use_profile("area", run=name)
        assert script.DATASET == f"{name}_pairs"
        assert script.DATASET not in {p["DATASET"] for p in script.PROFILES.values()} | {"springfield_v1"}
    assert all(p["DATASET"].endswith("_v1") for p in script.PROFILES.values())
    # an area that is named like a profile would be given that profile's run: it must name its own
    for area, other in (("media", "media"), ("clean", "clean")):
        town_area(script, monkeypatch, town.tmp, area)
        with pytest.raises(SystemExit) as stop:
            script.use_profile("area")
        assert str(stop.value).startswith(f"the area's name ({area}) gives the run qe2511_{area}_r16_v1 and the "
                                          f"dataset {area}_v1, of which one is the {other} profile's")
        assert "--run-name" in str(stop.value)
        script.use_profile("area", run=f"qe2511_{area}_town_r16_v1")
        assert (script.RUN, script.DATASET) == (f"qe2511_{area}_town_r16_v1", f"qe2511_{area}_town_r16_v1_pairs")
    # the option's name is no short form of --run-dir, and --run alone is no option: it could be either
    with pytest.raises(SystemExit) as stop:
        script.main(["status", "--profile", "media", "--run", "somewhere"])
    assert stop.value.code == 2


# --- the guide (docs/training.md): what it tells a reader to run is what the scripts take ----

GUIDE = REPO_ROOT / "docs" / "training.md"


def guide_commands() -> list:
    """The command lines of the guide's bash blocks, a continued line joined to its first."""
    lines = []
    for block in re.findall(r"```bash\n(.*?)```", GUIDE.read_text(), re.S):
        lines += [line.strip() for line in block.replace("\\\n", " ").splitlines() if line.strip()]
    return lines


def options_of(path) -> set:
    """Every option a script's parser is given, read from its source."""
    source = (REPO_ROOT / path).read_text()
    return {name for call in re.findall(r"add_argument\(((?:\s*\"--[\w-]+\",?)+)", source)
            for name in re.findall(r"--[\w-]+", call)}


def test_every_command_of_the_guide_is_one_its_script_takes():
    from pixelmedia import trainset_views as tv
    from pixelmedia.joint_canvas import LAYOUTS

    script = load_script()
    commands = guide_commands()
    assert len(commands) >= 15
    seen = set()
    for line in commands:
        words = line.split()
        if line.startswith("SET=("):
            # the options every call of the set's builder carries: checked as that script's
            path, words = "scripts/13_build_trainset.py", line[len("SET=("):].rstrip(")").split()
        else:
            found = [w for w in words if re.fullmatch(r"(scripts|gpu)/[\w.]+\.py", w)]
            assert len(found) == 1, f"a command of the guide names no script, or two: {line}"
            path = found[0]
            assert words[:2] == ["uv", "run"], line  # as the README's commands are run
        assert (REPO_ROOT / path).exists(), path
        seen.add(path)
        given = {w.split("=")[0] for w in words if w.startswith("--")}
        unknown = given - options_of(path)
        assert not unknown, f"{path} takes no {sorted(unknown)} (the guide: {line})"
        values = {w: words[i + 1] for i, w in enumerate(words[:-1]) if w.startswith("--")}
        if path == "scripts/14_train_lora.py":
            assert words[words.index(path) + 1] in ("prepare", "start", "status", "fetch"), line
            assert values["--profile"] == script.AREA_PROFILE, line
        if "--prompt" in values:
            prompt = (REPO_ROOT / "prompts" / f"{values['--prompt']}.txt").read_text()
            assert "{water_sentence}" in prompt, values["--prompt"]
        if "--qa" in values:
            assert values["--qa"] == tv.QA_COPY
        if "--windows" in values:
            assert values["--windows"] in LAYOUTS
    assert seen == {"scripts/07_redraw.py", "scripts/13_build_trainset.py", "scripts/14_train_lora.py",
                    "scripts/15_joint_sample.py", "scripts/15b_first_look.py", "gpu/train_app.py"}
    # the options the text names outside its commands are options too, of a script the guide names
    text = GUIDE.read_text()
    scripts = {p for p in seen if p.startswith("scripts/")} | set(re.findall(r"`(scripts/[\w.]+\.py)`", text))
    known = set().union(*(options_of(p) for p in scripts))
    named = set(re.findall(r"`(--[\w-]+)", text))
    assert named and not named - known, sorted(named - known)
    assert "--run-name" in named and "--run-name" in options_of("scripts/14_train_lora.py")


def test_the_guides_names_and_figures_are_the_codes(monkeypatch, tmp_path):
    from pixelmedia import gemini
    from pixelmedia import trainset_views as tv

    text = GUIDE.read_text()
    # every file it names is in the repository
    paths = set(re.findall(r"`((?:scripts|gpu|prompts|config|src|tests|docs)/[\w./-]+\.(?:py|txt|json|md))`", text))
    assert len(paths) >= 5
    for path in sorted(paths | {".env.example"}):
        assert (REPO_ROOT / path).exists(), path
    # the names a town without a profile gets are the ones the script makes for it
    script = load_script()
    # (an area whose name has two words: what the guide writes with <area> holds letter for letter, so that a
    # reader who puts the name in gets the run that was trained and the caption that was taught)
    folder = town_area(script, monkeypatch, tmp_path, "new_hope")
    write_plan(folder, area="new_hope")
    script.use_profile("area", run_dir=tmp_path / "run")
    for made in (script.RUN, script.CAPTION, script.style_file()):
        assert "new_hope" in made and made.replace("new_hope", "<area>") in text, made
    # ... wherever it writes them
    assert set(re.findall(r"qe2511_<area>\w*", text)) == {script.RUN.replace("new_hope", "<area>")}
    assert set(re.findall(r"Redraw this render as isometric pixel art[^.]*\.", text)) \
        == {script.CAPTION.replace("new_hope", "<area>")}
    assert "the first three the set held out" in text and script.AREA_SAMPLES == 3
    # the settings and the prices it quotes are the ones the scripts hold
    trainer = config_of(script, tmp_path, 24)["config"]["process"][0]
    assert f"rank {trainer['network']['linear']}, {trainer['train']['steps']:,} steps" in text
    assert trainer["train"]["lr"] == 1e-4 and "a learning rate of 1e-4" in text
    assert trainer["datasets"][0]["resolution"] == [768, 1024] and "at 768 and 1,024 px" in text
    assert f"a checkpoint every {trainer['save']['save_every']} steps" in text
    assert f"pictures of the sample frames every {trainer['sample']['sample_every']}" in text
    assert f"in {trainer['sample']['sample_steps']} steps without the Lightning add-on" in text
    assert script.TRAIN_TIMEOUT_S == 3 * 3600 and "stops itself after 3 hours" in text
    assert f"${gemini.PRICE_PER_IMAGE} a teacher picture" in text and f"${script.H100_PER_HOUR} an hour of H100" in text
    assert f"`{gemini.KEY_NAME}=`" in text
    assert f"a shift of at most {tv.MAX_SHIFT} px" in text and f"at most {tv.MAX_COPIED:.0%} copied" in text
    builder = (REPO_ROOT / "scripts" / "13_build_trainset.py").read_text()
    assert "MAX_WATER = 0.85" in builder and "more than 85% water" in text
    assert "--max-calls\", type=int, default=160" in builder  # the cap the guide's command carries is the script's own
    # what it says of Media's own set is what the set's builder holds for this town
    held = re.search(r"\"media_borough\": \{[^}]*\"held_out_frames\": \[([^\]]*)\]", builder).group(1)
    assert len(held.split(",")) == 4 and "Media held out 4 of its 28 frames" in text
    # nothing of the machine it was written on, and nobody's address
    assert not re.search(r"/Users/|/home/|[\w.+-]+@[\w-]+\.\w+|session_", text)


def test_the_readme_points_to_the_guide_and_does_not_call_it_pixel_phillys():
    readme = (REPO_ROOT / "README.md").read_text()
    assert "[`docs/training.md`](docs/training.md)" in readme
    last = readme.split("## What in this repository still describes Pixel Philly")[1]
    assert "`docs/history.md`, `docs/building_age_styles.md` and `data/README.md` are Pixel Philly's texts" in last
    assert "`docs/`" not in last
    # ... and those two are still all that lies beside the guide
    assert sorted(p.name for p in (REPO_ROOT / "docs").glob("*.md")) == ["building_age_styles.md", "history.md",
                                                                        "training.md"]


# --- the training app: its limits, its notes, its check --------------------------------

def fake_app_modal(call_id="fc-1"):
    """A stand-in for the modal package the app is declared with: it
    records what the app declares and can reach nothing."""
    declared = {"function": {}, "volumes": [], "image": [], "app": None, "commits": 0, "reloads": 0}

    class Chain:  # modal.Image: every builder call is recorded and gives the image back
        def __getattr__(self, name):
            def call(*a, **k):
                declared["image"].append((name, a, k))
                return self
            return call

    class App:
        def __init__(self, name):
            declared["app"] = name

        def function(self, **kw):
            def register(fn):
                declared["function"][fn.__name__] = kw
                return fn
            return register

    class Volume:
        def __init__(self, name):
            self.name = name

        def reload(self):
            declared["reloads"] += 1

        def commit(self):
            declared["commits"] += 1

    def volume(name, **kw):
        declared["volumes"].append((name, kw))
        return Volume(name)

    def debian_slim(**kw):
        declared["image"].append(("debian_slim", (), kw))
        return Chain()

    mod = types.ModuleType("modal")
    mod.App = App
    mod.Volume = types.SimpleNamespace(from_name=volume)
    mod.Image = types.SimpleNamespace(debian_slim=debian_slim)
    mod.current_function_call_id = lambda: declared.get("call_id", call_id)
    return mod, declared


def load_app(monkeypatch, tmp_path=None):
    modal, declared = fake_app_modal()
    monkeypatch.setitem(sys.modules, "modal", modal)
    spec = importlib.util.spec_from_file_location("train_app_under_test", REPO_ROOT / "gpu" / "train_app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    if tmp_path is not None:
        monkeypatch.setattr(app, "JOBS_DIR", str(tmp_path / "jobs"))
    return app, declared


def test_the_training_job_stops_after_three_hours_and_is_never_retried(monkeypatch):
    app, declared = load_app(monkeypatch)
    train = declared["function"]["train"]
    assert train["timeout"] == 3 * 3600 and train["retries"] == 0  # the parent's: 4 * 3600 and 1
    assert train["gpu"] == "H100"
    # no schedule, no warm container, nothing that would run the job without a launch
    assert set(train) == {"image", "gpu", "volumes", "timeout", "retries"}
    assert declared["app"] == "pixel-media-train"
    assert [name for name, _ in declared["volumes"]] == ["pm-weights", "pm-runs"]
    assert sorted(train["volumes"]) == ["/runs", "/weights"]
    # the launch script counts on the same limits, and its dollars on the drawing script's hourly figure
    script = load_script()
    assert (script.TRAIN_TIMEOUT_S, script.TRAIN_RETRIES) == (app.TRAIN_TIMEOUT_S, app.TRAIN_RETRIES) == (10800, 0)
    assert script.APP == declared["app"] and script.VOLUME == "pm-runs"
    rate = re.search(r"^H100_PER_HOUR = ([0-9.]+)", (REPO_ROOT / "scripts" / "15_joint_sample.py").read_text(), re.M)
    assert script.H100_PER_HOUR == float(rate.group(1))
    assert round(script.TRAIN_TIMEOUT_S / 3600 * script.H100_PER_HOUR, 2) == 11.85  # "about $12"
    # the two cheap functions are as they were
    assert declared["function"]["check_config"]["timeout"] == 600 and "gpu" not in declared["function"]["check_config"]
    assert declared["function"]["list_run"]["timeout"] == 600 and "gpu" not in declared["function"]["list_run"]


def test_the_image_build_fetches_from_the_addresses_it_names_and_no_others(monkeypatch):
    app, declared = load_app(monkeypatch)
    source = (REPO_ROOT / "gpu" / "train_app.py").read_text()
    assert set(re.findall(r"https?://[^\s\"'}]+", source)) == {
        "https://github.com/ostris/ai-toolkit.git", "https://download.pytorch.org/whl/cu130"}
    steps = {name: (a, k) for name, a, k in declared["image"]}
    assert steps["debian_slim"][1] == {"python_version": "3.11"}
    assert steps["apt_install"][0] == ("git", "libgl1", "libglib2.0-0", "ffmpeg")
    clone, torch, reqs = steps["run_commands"][0]
    assert clone == ("git clone https://github.com/ostris/ai-toolkit.git /root/ai-toolkit && cd /root/ai-toolkit "
                     "&& git checkout 04733873cf1da8060fce01316ec45daedbd4a918")
    assert torch == ("pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 "
                     "--index-url https://download.pytorch.org/whl/cu130")
    assert reqs == "cd /root/ai-toolkit && pip install --no-cache-dir -r requirements.txt"
    assert steps["env"][0] == ({"HF_HOME": "/weights/hf", "HF_HUB_OFFLINE": "1", "DISABLE_TELEMETRY": "YES"},)


class Trainer:
    """Stands in for ai-toolkit's process: records how it was started and takes `seconds` of the clock."""

    def __init__(self, clock, seconds=5880.0, returncode=0, hangs=False):
        self.clock, self.seconds, self.returncode, self.hangs, self.calls = clock, seconds, returncode, hangs, []

    def __call__(self, cmd, cwd=None, timeout=None):
        self.calls.append({"cmd": cmd, "cwd": cwd, "timeout": timeout})
        if self.hangs:
            self.clock[0] += timeout
            raise subprocess.TimeoutExpired(cmd, timeout)
        self.clock[0] += self.seconds
        return types.SimpleNamespace(returncode=self.returncode)


def run_train(app, monkeypatch, at, **trainer):
    clock = [float(at)]
    fake = Trainer(clock, **trainer)
    monkeypatch.setattr(app, "time", types.SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(app, "subprocess", types.SimpleNamespace(run=fake, TimeoutExpired=subprocess.TimeoutExpired))
    return fake


def notes_of(app, run=MEDIA_RUN):
    return json.loads(Path(app.JOBS_DIR, f"{run}.json").read_text())


def test_one_call_gets_three_hours_in_all_however_often_it_is_started(monkeypatch, tmp_path):
    app, declared = load_app(monkeypatch, tmp_path)
    config = f"/runs/configs/{MEDIA_RUN}.yaml"

    # a first start: ai-toolkit gets the three hours, less the minutes kept for saving
    first = run_train(app, monkeypatch, at=1000)
    assert app.train(config) == "ok"
    assert first.calls == [{"cmd": ["python", "run.py", config], "cwd": "/root/ai-toolkit", "timeout": 10800 - 180}]
    assert notes_of(app)["calls"]["fc-1"] == {"first_started": 1000.0, "attempts": [
        {"started": 1000.0, "seconds": 5880.0, "returncode": 0}]}

    # the same call started again by Modal an hour after its first start (its worker was taken away, so the
    # first attempt left no end): it gets what is left of the call's three hours, not three new ones
    Path(app.JOBS_DIR, f"{MEDIA_RUN}.json").write_text(json.dumps({"calls": {"fc-1": {
        "first_started": 1000.0, "attempts": [{"started": 1000.0, "seconds": None, "returncode": None}]}}}))
    again = run_train(app, monkeypatch, at=1000 + 3600)
    assert app.train(config) == "ok"
    assert again.calls[0]["timeout"] == 10800 - 3600 - 180
    assert [a["seconds"] for a in notes_of(app)["calls"]["fc-1"]["attempts"]] == [None, 5880.0]

    # ... and when the call's time is used up it is not started at all
    late = run_train(app, monkeypatch, at=1000 + 10800 - 599)
    with pytest.raises(RuntimeError, match="are used up .* not started again"):
        app.train(config)
    assert late.calls == []
    assert notes_of(app)["calls"]["fc-1"]["attempts"][-1] == {
        "started": 1000.0 + 10800 - 599, "seconds": 0.0, "returncode": None, "refused": True}

    # another call (a launch someone made on purpose) has its own three hours
    declared["call_id"] = "fc-2"
    other = run_train(app, monkeypatch, at=1000 + 10800 - 599)
    assert app.train(config) == "ok"
    assert other.calls[0]["timeout"] == 10800 - 180
    assert set(notes_of(app)["calls"]) == {"fc-1", "fc-2"}


def test_a_job_that_hangs_is_stopped_by_itself_and_what_it_saved_is_committed(monkeypatch, tmp_path):
    app, declared = load_app(monkeypatch, tmp_path)
    hung = run_train(app, monkeypatch, at=50, hangs=True)
    commits = declared["commits"]
    with pytest.raises(RuntimeError, match="stopped at the call's limit of 10800 s"):
        app.train(f"/runs/configs/{MEDIA_RUN}.yaml")
    assert hung.calls[0]["timeout"] == 10620
    assert declared["commits"] >= commits + 2  # the checkpoints, then the notes
    assert notes_of(app)["calls"]["fc-1"]["attempts"] == [{"started": 50.0, "seconds": 10620.0, "returncode": None}]


def test_a_failed_job_fails_as_it_did_and_its_time_is_noted(monkeypatch, tmp_path):
    app, _ = load_app(monkeypatch, tmp_path)
    run_train(app, monkeypatch, at=0, seconds=75.0, returncode=3)
    with pytest.raises(RuntimeError, match="ai-toolkit exited with 3"):
        app.train(f"/runs/configs/{MEDIA_RUN}.yaml")
    assert notes_of(app)["calls"]["fc-1"]["attempts"] == [{"started": 0.0, "seconds": 75.0, "returncode": 3}]


def test_the_notes_are_kept_out_of_the_trainers_folder_and_never_stop_a_training(monkeypatch, tmp_path):
    app, _ = load_app(monkeypatch)
    # ai-toolkit looks in /runs/lora/<run>/ for its newest save by the run's name: nothing else is put there
    assert app.JOBS_DIR == "/runs/jobs" and not app.JOBS_DIR.startswith("/runs/lora")
    # notes that cannot be written or read (here: the folder's place is taken by a file) stop nothing
    (tmp_path / "jobs").write_text("in the way")
    monkeypatch.setattr(app, "JOBS_DIR", str(tmp_path / "jobs"))
    ran = run_train(app, monkeypatch, at=10)
    assert app.train(f"/runs/configs/{MEDIA_RUN}.yaml") == "ok"
    assert ran.calls[0]["timeout"] == 10620
    # where Modal names no call, the limit is its own per attempt and no call is refused for another's time
    app, declared = load_app(monkeypatch, tmp_path / "other")
    declared["call_id"] = None
    Path(app.JOBS_DIR).mkdir(parents=True)
    Path(app.JOBS_DIR, f"{MEDIA_RUN}.json").write_text(json.dumps({"calls": {"unknown": {
        "first_started": 0.0, "attempts": []}}}))
    unnamed = run_train(app, monkeypatch, at=99999)
    assert app.train(f"/runs/configs/{MEDIA_RUN}.yaml") == "ok" and unnamed.calls[0]["timeout"] == 10620
    # notes of a shape nobody wrote (a hand edit, a torn write) are taken for none: the training runs,
    # and a clock that went backwards gives no call more than its three hours
    for odd in ({"calls": {"fc-1": {"first_started": "yesterday", "attempts": []}}},
                {"calls": {"fc-1": ["not", "an", "entry"]}}, {"calls": {"fc-1": {"first_started": 5.0}}},
                {"calls": {"fc-1": {"first_started": 99999.0, "attempts": []}}}):
        app, declared = load_app(monkeypatch, tmp_path / "odd")
        Path(app.JOBS_DIR).mkdir(parents=True, exist_ok=True)
        Path(app.JOBS_DIR, f"{MEDIA_RUN}.json").write_text(json.dumps(odd))
        ran = run_train(app, monkeypatch, at=500)
        assert app.train(f"/runs/configs/{MEDIA_RUN}.yaml") == "ok" and ran.calls[0]["timeout"] == 10620, odd


def remote_dataset(tmp_path, names, captions=None, controls=None):
    """A dataset as the Volume holds one, and its config; returns the config's path."""
    ds = tmp_path / "datasets" / "media_v1"
    for d in ("target", "control", "heldout"):
        (ds / d).mkdir(parents=True)
    for n in names:
        (ds / "target" / f"{n}.png").write_bytes(b"p")
    for n in names if controls is None else controls:
        (ds / "control" / f"{n}.png").write_bytes(b"p")
    for n in names if captions is None else captions:
        (ds / "target" / f"{n}.txt").write_text("caption\n")
    (ds / "heldout" / "s.png").write_bytes(b"p")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"config": {"process": [{
        "model": {"name_or_path": SNAPSHOT},
        "datasets": [{"folder_path": str(ds / "target"), "control_path": [str(ds / "control")]}],
        "sample": {"samples": [{"ctrl_img_1": str(ds / "heldout" / "s.png")}]}}]}}))
    return path


def fake_diffusers(monkeypatch):
    loaded = []
    mod = types.ModuleType("diffusers")
    mod.QwenImageTransformer2DModel = types.SimpleNamespace(
        load_config=lambda path, subfolder=None: loaded.append((path, subfolder)))
    monkeypatch.setitem(sys.modules, "diffusers", mod)
    return loaded


def test_the_config_check_names_the_pairs_and_the_limits_of_its_deploy(monkeypatch, tmp_path):
    app, _ = load_app(monkeypatch)
    loaded = fake_diffusers(monkeypatch)
    # (two names that sort one way with ".png" after them and the other way without)
    names = ["shift_00008_00008", "lattice_frame_03_02", "zoom_frame_03_02_q01", "ab", "ab-c"]
    assert app.check_config(str(remote_dataset(tmp_path / "five", names)))["pairs"] == 5
    names = names[:3]
    said = app.check_config(str(remote_dataset(tmp_path, names)))
    assert said == {"model": SNAPSHOT, "pairs": 3,
                    "pairs_sha256": hashlib.sha256("\n".join(sorted(f"{n}.png" for n in names)).encode()).hexdigest(),
                    "limits": {"train_timeout_s": 10800, "train_retries": 0}}
    assert loaded == [(SNAPSHOT, "transformer")] * 2  # the model's path was resolved at each check
    # a target without a caption would be taught without its instruction; a caption without a target is a leftover
    with pytest.raises(ValueError, match="a target has no caption file"):
        app.check_config(str(remote_dataset(tmp_path / "b", names, captions=names[:2])))
    with pytest.raises(ValueError, match="a caption file has no target"):
        app.check_config(str(remote_dataset(tmp_path / "c", names, captions=[*names, "struck_pair"])))
    with pytest.raises(ValueError, match="target and control file names differ"):  # as it always did
        app.check_config(str(remote_dataset(tmp_path / "d", names, controls=names[:2])))


# --- prepare ----------------------------------------------------------------------------

def test_a_dry_prepare_builds_the_folder_and_the_config_and_uses_no_modal(media, capsys):
    ids = lattice_ids(22) + ["shift_00040_00072", "zoom_frame_08_05_q10"]
    make_set(media.set, [row_of(v) for v in ids])
    media.script.main(["prepare", "--profile", "media", "--dry-run", "--trainset", str(media.set),
                       "--run-dir", str(media.run), "--log", str(media.log)])
    ds = media.set / "aitk"
    assert sorted(p.name for p in ds.iterdir()) == ["control", "heldout", "qe2511_media_r16_v1.yaml", "target"]
    assert sorted(p.name for p in (ds / "control").iterdir()) == sorted(f"{v}.png" for v in ids)
    assert sorted(p.name for p in (ds / "target").iterdir()) == sorted([f"{v}.png" for v in ids]
                                                                      + [f"{v}.txt" for v in ids])
    assert {(ds / "target" / f"{v}.txt").read_text() for v in ids} == {MEDIA_CAPTION + "\n"}  # no water sentence
    assert (ds / "target" / f"{ids[0]}.png").read_bytes() == (media.set / "target" / f"{ids[0]}.png").read_bytes()
    assert (ds / "control" / f"{ids[0]}.png").read_bytes() == (media.set / "control" / f"{ids[0]}.png").read_bytes()
    held = sorted(p.name for p in (ds / "heldout").iterdir())
    assert held == sorted(f"media_borough__{n}.{ext}" for n in MEDIA_SAMPLES for ext in ("png", "txt"))
    renders = media.tmp / "output" / "media_borough" / "renders"
    assert all((ds / "heldout" / f"media_borough__{n}.png").read_bytes() == (renders / f"{n}.png").read_bytes()
               for n in MEDIA_SAMPLES)
    told = yaml.safe_load((ds / "qe2511_media_r16_v1.yaml").read_text())
    note = "gemini-3-pro-image redraw_v5; water as the teacher drew it"  # read from the manifest's rows
    assert told == parents_config(MEDIA_RUN, "media_v1", MEDIA_CAPTION, [("media_borough", n) for n in MEDIA_SAMPLES],
                                  500, note, 24)
    prepared = json.loads((media.run / "prepared.json").read_text())
    assert prepared["uploaded"] is False and prepared["pairs"] == 24 and prepared["run"] == MEDIA_RUN
    assert prepared["pairs_sha256"] == hashlib.sha256("\n".join(sorted(f"{v}.png" for v in ids)).encode()).hexdigest()
    assert prepared["remote"] == {"volume": "pm-runs", "dataset": "/datasets/media_v1",
                                  "config": "/configs/qe2511_media_r16_v1.yaml"}
    said = capsys.readouterr().out
    assert "pairs taken: 24 (lattice 22, shift 1, zoom 1)" in said
    assert "/datasets/media_v1" in said and "/configs/qe2511_media_r16_v1.yaml" in said and "pm-runs" in said
    assert said.rstrip().endswith("DRY RUN: nothing was uploaded and Modal was not used.")
    assert not media.log.exists()


def test_what_prepare_builds_is_what_the_apps_check_counts(media, monkeypatch, tmp_path):
    # The launch compares the two digests: they must be made the same way
    make_set(media.set, [row_of(v) for v in lattice_ids(21)])
    media.script.prepare(dry_run=True)
    prepared = json.loads((media.run / "prepared.json").read_text())
    local = (media.set / "aitk" / "qe2511_media_r16_v1.yaml").read_text().replace(
        "/runs/datasets/media_v1", str(media.set / "aitk"))
    (tmp_path / "as_mounted.yaml").write_text(local)
    app, _ = load_app(monkeypatch)
    fake_diffusers(monkeypatch)
    said = app.check_config(str(tmp_path / "as_mounted.yaml"))
    assert (said["pairs"], said["pairs_sha256"]) == (prepared["pairs"], prepared["pairs_sha256"]) and said["pairs"] == 21


def test_prepare_uploads_the_folder_and_the_config_after_clearing_the_earlier_copy(media, monkeypatch, capsys):
    make_set(media.set, [row_of(v) for v in lattice_ids(24)])
    modal, seen = stand_in_modal(remote_copy=True)
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.prepare()
    assert seen["volume"] == "pm-runs"
    # pairs struck after an earlier upload must not stay in the Volume: its copy goes first
    assert seen["removed"] == [("/datasets/media_v1", True)] and seen["events"] == ["remove", "upload"]
    assert seen["uploads"] == [("dir", str(media.set / "aitk"), "/datasets/media_v1"),
                               ("file", str(media.set / "aitk" / "qe2511_media_r16_v1.yaml"),
                                "/configs/qe2511_media_r16_v1.yaml")]
    assert seen["spawn"] == [] and seen["remote"] == []  # an upload launches and checks nothing
    prepared = json.loads((media.run / "prepared.json").read_text())
    assert prepared["uploaded"] is True and "uploaded_at" in prepared
    said = capsys.readouterr().out
    assert "removed the earlier copy of /datasets/media_v1" in said
    assert said.rstrip().endswith("uploaded 24 pairs + 3 held-out samples and config qe2511_media_r16_v1.yaml")
    # a first upload finds no earlier copy and goes on
    modal, seen = stand_in_modal(remote_copy=False)
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.prepare()
    assert seen["events"] == ["remove", "upload"] and "removed the earlier copy" not in capsys.readouterr().out


def test_the_pairs_taken_are_the_sets_passing_ones_less_those_struck_and_those_named(media, capsys, tmp_path):
    ids = lattice_ids(27)
    rows = [row_of(ids[0], "rejected", reason="copy 0.56 > 0.2"), row_of(ids[0]),  # a second try that passed
            row_of(ids[1], "error", error="quota"), row_of(ids[1]),               # tried again on a later run
            *[row_of(v) for v in ids[2:]],
            {"id": ids[2], "status": "struck", "reason": "invented a building"},   # scripts/13 --strike
            {"id": ids[6], "status": "set_aside", "reason": "lost the infield"},   # scripts/13 --redo ...
            row_of(ids[6], "rejected", reason="shift (9, 0)"),                     # ... whose new try failed
            {"id": ids[7], "status": "set_aside"}, row_of(ids[7], origin="the redo")]  # ... and one that passed
    make_set(media.set, rows)
    for gone in (ids[2], ids[6]):  # scripts/13 moves a struck or set-aside target into rejected/
        (media.set / "target" / f"{gone}.png").unlink()
    (tmp_path / "leave.txt").write_text(f"# not for this training\n{ids[4]}  # misread roof\n\n{ids[5]}\n")
    media.script.main(["prepare", "--profile", "media", "--dry-run", "--trainset", str(media.set), "--run-dir",
                       str(media.run), "--leave-out", ids[3], "--leave-out-file", str(tmp_path / "leave.txt")])
    taken = sorted(p.stem for p in (media.set / "aitk" / "target").glob("*.png"))
    assert taken == sorted(set(ids) - {ids[2], ids[3], ids[4], ids[5], ids[6]}) and len(taken) == 22
    prepared = json.loads((media.run / "prepared.json").read_text())
    assert prepared["left_out"] == sorted(ids[3:6]) and prepared["pairs"] == 22
    assert prepared["struck_or_set_aside"] == {ids[2]: "struck", ids[6]: "set_aside"}
    said = capsys.readouterr().out
    assert "pairs taken: 22 (lattice 22); left out by --leave-out: 3" in said
    assert f"struck or set aside in the manifest: 2 ({ids[2]}, {ids[6]})" in said
    # an id that names no pair is refused: a misspelt id would leave its pair in the set
    with pytest.raises(SystemExit, match="--leave-out names 1 id that is not a pair of the set: "
                                         "lattice_frame_99_99. Nothing was built or uploaded."):
        media.script.prepare(dry_run=True, leave_out=["lattice_frame_99_99"])
    with pytest.raises(SystemExit, match="is not a pair of the set"):
        media.script.prepare(dry_run=True, leave_out=[ids[2]])  # struck already


def builders_pair_states():
    """pair_states of scripts/13_build_trainset.py, taken from its source alone (the function needs
    nothing of the script, whose imports reach for a browser and the teacher's client)."""
    import ast

    source = (REPO_ROOT / "scripts" / "13_build_trainset.py").read_text()
    found = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "pair_states"]
    assert found, ("scripts/13_build_trainset.py has no pair_states any more: scripts/14's reading of the manifest "
                   "(taken_pairs) must be set against the set builder's own reading again")
    scope = {}
    exec(compile(ast.Module(body=found, type_ignores=[]), "pair_states of scripts/13", "exec"), scope)
    return scope["pair_states"]


def test_prepare_reads_the_manifest_as_the_set_builder_does():
    # What the contact sheets show (scripts/13 build_sheets: the ids pair_states gives a passing target) must be
    # what is taught: every order of rows of two ids up to five rows long, each kind of row scripts/13 writes
    import itertools

    pair_states = builders_pair_states()
    script = load_script()
    kinds = ("ok", "rejected", "error", "struck", "set_aside")
    checked = 0
    for n in range(0, 6):
        for statuses in itertools.product(kinds, repeat=n):
            rows = [{"id": "ab"[i % 2], "status": status, "n": i} for i, status in enumerate(statuses)]
            theirs = {vid: s["ok"] for vid, s in pair_states(rows).items() if s["ok"]}
            mine, _ = script.taken_pairs(rows)
            assert mine == theirs, statuses
            checked += 1
    assert checked == sum(5 ** n for n in range(6))
    # the parent's manifests (ok, rejected and error rows only): every id with an ok row, as it always was
    rows = [{"id": "a", "status": "rejected"}, {"id": "a", "status": "ok"}, {"id": "b", "status": "error"},
            {"id": "c", "status": "ok"}, {"id": "c", "status": "error"}, {"id": "d", "status": "rejected"}]
    assert list(script.taken_pairs(rows)[0]) == list({r["id"]: r for r in rows if r["status"] == "ok"}) == ["a", "c"]


def test_a_set_with_a_missing_or_odd_picture_is_refused_before_anything_is_built(media):
    ids = lattice_ids(24)
    make_set(media.set, [row_of(v) for v in ids], missing={(ids[7], "target")})
    Image.new("RGB", (PX * 2, PX * 2)).save(media.set / "control" / f"{ids[8]}.png")
    (media.set / "target" / f"{ids[9]}.png").write_bytes(b"not a picture")
    Image.new("RGB", (8, 8)).save(media.set / "target" / f"{ids[10]}.png")
    Image.new("RGB", (8, 8)).save(media.set / "control" / f"{ids[10]}.png")
    with pytest.raises(SystemExit) as stop:
        media.script.prepare()  # modal is unreachable here: the refusal comes before it
    said = str(stop.value)
    assert said.startswith("4 problems with the set's pictures: ")
    assert f"{ids[7]} has no target" in said and f"{ids[8]}: target (16, 16) and control (32, 32) differ" in said
    assert f"{ids[9]}: its target cannot be read" in said and f"{ids[10]} is not 16 px square" in said
    assert said.endswith("Nothing was built or uploaded.")
    assert not (media.set / "aitk").exists() and not media.run.exists()
    # left out by name, the four no longer stand in the way
    media.script.prepare(dry_run=True, leave_out=ids[7:11])
    assert len(list((media.set / "aitk" / "target").glob("*.png"))) == 20


@pytest.mark.parametrize("pair,why", [
    ("lattice_frame_07_04", "frame_07_04 is in 1 pair (lattice_frame_07_04)"),       # the frame itself
    ("zoom_frame_02_03_q11", "frame_02_03 is in 1 pair (zoom_frame_02_03_q11)"),      # one of its quarters
    ("shift_00056_00040", "frame_04_03 is in 1 pair (shift_00056_00040)"),            # a shifted view over its corner
])
def test_a_sample_frame_must_be_ground_the_set_never_saw(media, pair, why):
    make_set(media.set, [row_of(v) for v in lattice_ids(24) + [pair]])
    with pytest.raises(SystemExit) as stop:
        media.script.prepare(dry_run=True)
    assert why in str(stop.value) and "Nothing was built or uploaded." in str(stop.value)
    assert not (media.set / "aitk").exists()
    # a shifted view that only touches the frame's edge is not on it
    make_set(media.set, [row_of(v) for v in lattice_ids(24) + ["shift_00048_00032"]])
    media.script.prepare(dry_run=True)
    assert (media.set / "aitk" / "target" / "shift_00048_00032.png").exists()


def test_other_sample_frames_can_be_named_and_are_checked_the_same_way(media, capsys):
    make_set(media.set, [row_of(v) for v in lattice_ids(24)])
    args = ["prepare", "--profile", "media", "--dry-run", "--trainset", str(media.set), "--run-dir", str(media.run)]
    media.script.main([*args, "--samples", "frame_05_06", "frame_04_03"])
    told = yaml.safe_load((media.set / "aitk" / "qe2511_media_r16_v1.yaml").read_text())
    assert [s["ctrl_img_1"] for s in told["config"]["process"][0]["sample"]["samples"]] == [
        "/runs/datasets/media_v1/heldout/media_borough__frame_05_06.png",
        "/runs/datasets/media_v1/heldout/media_borough__frame_04_03.png"]
    with pytest.raises(SystemExit, match="frame_03_02 is in 1 pair"):
        media.script.main([*args, "--samples", "frame_03_02"])  # a frame the set teaches
    with pytest.raises(SystemExit, match="not frames of media_borough: frame_40_40"):
        media.script.main([*args, "--samples", "frame_40_40"])


def test_a_set_drawn_with_two_prompt_versions_is_refused_unless_asked_for(media, capsys):
    ids = lattice_ids(24)
    make_set(media.set, [row_of(v, prompt="redraw_v4" if i < 2 else "redraw_v5") for i, v in enumerate(ids)])
    with pytest.raises(SystemExit, match=r"more than one prompt version \(redraw_v4: 2, redraw_v5: 22\)"):
        media.script.prepare(dry_run=True)
    assert not (media.set / "aitk").exists()
    media.script.prepare(dry_run=True, mixed_prompts=True)
    told = yaml.safe_load((media.set / "aitk" / "qe2511_media_r16_v1.yaml").read_text())
    assert told["meta"]["targets"] == "gemini-3-pro-image redraw_v4, redraw_v5; water as the teacher drew it"
    # left out, the two no longer mix the set
    media.script.prepare(dry_run=True, leave_out=ids[:2])
    assert json.loads((media.run / "prepared.json").read_text())["prompt_versions"] == {"redraw_v5": 22}


def test_fewer_than_twenty_pairs_are_not_uploaded(media, capsys):
    make_set(media.set, [row_of(v) for v in lattice_ids(19)])
    with pytest.raises(SystemExit, match=r"19 pairs are too few to train on \(at least 20\). Nothing was built"):
        media.script.prepare()  # modal is unreachable: the refusal comes before it
    assert not (media.set / "aitk").exists()
    media.script.prepare(dry_run=True)  # a dry run shows the folder and says so
    assert "TOO FEW: 19 pairs; at least 20 are needed" in capsys.readouterr().out


def test_the_dataset_is_not_replaced_under_a_run_that_is_training(media, monkeypatch, capsys):
    prepared_and_uploaded(media, monkeypatch)
    before = (media.run / "prepared.json").read_text()
    launched(media, monkeypatch)
    modal, seen = stand_in_modal(states={"fc-9": "running"}, remote_copy=True)
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit, match=r"qe2511_media_r16_v1 is training now \(call fc-9\): its dataset in the "
                                         "Volume is not replaced under it. Nothing was built or uploaded."):
        media.script.prepare()
    assert seen["removed"] == [] and seen["uploads"] == [] and (media.run / "prepared.json").read_text() == before
    media.script.prepare(dry_run=True)  # a dry run touches nothing in the Volume and needs no such look
    assert seen["removed"] == [] and seen["uploads"] == []
    # once the run has ended the set can be prepared anew
    modal, seen = stand_in_modal(states={"fc-9": "failed"}, remote_copy=True)
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.prepare()
    assert seen["events"] == ["remove", "upload"]


def test_prepare_without_a_set_says_so_in_a_line(media):
    with pytest.raises(SystemExit) as stop:
        media.script.prepare()
    assert str(stop.value) == (f"no training set at {media.set} (it has no manifest.jsonl): build the set first "
                               "(the media profile's is made by scripts/13_build_trainset.py). "
                               "Nothing was built or uploaded.")


# --- start ------------------------------------------------------------------------------

def test_start_says_the_cost_the_limit_and_the_files_place_before_it_launches(media, monkeypatch, capsys):
    prepared = prepared_and_uploaded(media, monkeypatch)
    capsys.readouterr()
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared))
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.main(["start", "--profile", "media", "--trainset", str(media.set), "--run-dir", str(media.run),
                       "--log", str(media.log)])
    said = capsys.readouterr().out
    before, after = said.split("<<the launch>>")
    lines = before.splitlines()
    assert lines[0] == ("run qe2511_media_r16_v1 (media): 24 pairs, 2,000 steps, rank 16, on one H100 of the Modal "
                        "app pixel-media-train")
    assert lines[1].startswith("cost: about 98 min, about $6.45 at $3.95 an hour")
    assert lines[2] == ("limit: the job stops itself after 3 h and is not started again (0 retries): at most about "
                        "$11.85, the container's start-up aside")
    assert lines[3] == ("the style file: /runs/lora/qe2511_media_r16_v1/qe2511_media_r16_v1.safetensors in the "
                        f"Modal Volume pm-runs, with a checkpoint every 250 steps beside it; `fetch` copies them to "
                        f"{media.run}")
    assert lines[4].startswith("config check: ")
    assert after.strip() == "started qe2511_media_r16_v1: call fc-stand-in-1"
    # one check on a CPU and one look into the run's folder, then one launch, each of the app by its name
    assert seen["remote"] == [("pixel-media-train", "check_config", ("/runs/configs/qe2511_media_r16_v1.yaml",)),
                              ("pixel-media-train", "list_run", ("/runs/lora/qe2511_media_r16_v1",))]
    assert seen["spawn"] == [("pixel-media-train", "train", ("/runs/configs/qe2511_media_r16_v1.yaml",))]
    assert seen["uploads"] == [] and seen["removed"] == []
    info = json.loads((media.run / "call.json").read_text())
    assert info["run"] == MEDIA_RUN and info["call_id"] == "fc-stand-in-1" and info["profile"] == "media"
    assert info["limits"] == {"train_timeout_s": 10800, "train_retries": 0}
    assert not media.log.exists()  # the spend log's line is written when the run is fetched


def test_a_dry_start_says_the_same_and_uses_no_modal(media, monkeypatch, capsys):
    make_set(media.set, [row_of(v) for v in lattice_ids(24)])
    media.script.prepare(dry_run=True)
    capsys.readouterr()
    media.script.start(dry_run=True)  # modal is unreachable
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("cost: about 98 min, about $6.45") and "at most about $11.85" in lines[2]
    assert "/runs/lora/qe2511_media_r16_v1/qe2511_media_r16_v1.safetensors" in lines[3]
    assert lines[4] == ("not uploaded yet: `start` would refuse until `prepare --profile media` has run without "
                        "--dry-run")
    assert lines[5].startswith("DRY RUN: nothing was launched and Modal was not used.")
    assert not (media.run / "call.json").exists()
    # the refusals that need no Modal come before the cost lines: lines about a launch that will not be made
    with pytest.raises(SystemExit, match="prepared with --dry-run and is not in the Volume"):
        media.script.start()
    assert capsys.readouterr().out == ""


def refused(media, monkeypatch, modal_kwargs, *messages):
    """start under such a modal: it must end in a line that holds `messages`, and launch nothing."""
    modal, seen = stand_in_modal(**modal_kwargs)
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit) as stop:
        media.script.start()
    said = str(stop.value)
    assert all(m in said for m in messages) and said.endswith("Nothing was launched.") and "\n" not in said, said
    assert seen["spawn"] == [] and not (media.run / "call.json").exists()
    return seen


def test_start_refuses_without_a_prepared_set_or_with_too_small_a_one(media, capsys):
    # modal is unreachable in all of these: each refusal comes before anything of it is used
    with pytest.raises(SystemExit) as stop:
        media.script.start()
    assert str(stop.value) == (f"no prepared set for qe2511_media_r16_v1 ({media.run / 'prepared.json'} is not "
                               "there): run `prepare --profile media` first. Nothing was launched.")
    # a set of fewer than 20 pairs (only a dry run prepares one)
    make_set(media.set, [row_of(v) for v in lattice_ids(12)])
    media.script.prepare(dry_run=True)
    for dry in (False, True):
        with pytest.raises(SystemExit) as stop:
            media.script.start(dry_run=dry)
        assert str(stop.value) == ("the prepared set has 12 pairs: too few to train on (at least 20). "
                                   "Nothing was launched.")
    # a set that was prepared with --dry-run only is not in the Volume
    make_set(media.set, [row_of(v) for v in lattice_ids(24)])
    media.script.prepare(dry_run=True)
    with pytest.raises(SystemExit, match="prepared with --dry-run and is not in the Volume: run `prepare --profile "
                                         "media` without --dry-run first. Nothing was launched."):
        media.script.start()
    # a config that was changed after prepare is not the one that was looked at
    path = media.set / "aitk" / "qe2511_media_r16_v1.yaml"
    path.write_text(path.read_text().replace("steps: 2000", "steps: 20000"))
    with pytest.raises(SystemExit, match="is gone or was changed after `prepare`"):
        media.script.start(dry_run=True)
    assert not (media.run / "call.json").exists()


def test_start_refuses_when_the_training_app_is_not_deployed(media, monkeypatch):
    prepared_and_uploaded(media, monkeypatch)
    seen = refused(media, monkeypatch, {"deployed": False},
                   "the training app pixel-media-train is not deployed on Modal (NotFoundError): deploy it first, "
                   "with the owner's yes: .venv/bin/modal deploy gpu/train_app.py.")
    assert [name for _, name, _ in seen["remote"]] == ["check_config"]


def test_start_refuses_an_app_deployed_with_other_limits(media, monkeypatch):
    prepared = prepared_and_uploaded(media, monkeypatch)
    # the parent's app answers without limits; one deployed with the parent's limits names them
    for answer, reports in (
            ({"model": SNAPSHOT, "pairs": 24}, "it reports None"),
            (good_answer(media.script, prepared, limits={"train_timeout_s": 14400, "train_retries": 1}),
             "it reports {'train_timeout_s': 14400, 'train_retries': 1}"),
            (good_answer(media.script, prepared, limits={"train_timeout_s": 10800, "train_retries": 1}),
             "'train_retries': 1"),
            (good_answer(media.script, prepared, limits={"train_timeout_s": 14400, "train_retries": 0}),
             "'train_timeout_s': 14400")):
        refused(media, monkeypatch, {"answer": answer}, reports,
                "does not report the limits this script counts on (a timeout of 10800 s and 0 retries",
                "Deploy gpu/train_app.py again.")


def test_start_refuses_a_volume_that_holds_other_pairs_than_were_prepared(media, monkeypatch):
    prepared = prepared_and_uploaded(media, monkeypatch)
    # two pairs more (struck after an earlier upload and still there), or the same count under other names
    refused(media, monkeypatch, {"answer": good_answer(media.script, prepared, pairs=26)},
            "the Volume holds 26 pairs, and they are not the 24 that were prepared: run `prepare --profile media` "
            "again.")
    refused(media, monkeypatch, {"answer": good_answer(media.script, prepared, pairs_sha256="0" * 64)},
            "the Volume holds 24 pairs, and they are not the 24 that were prepared")
    # what the check itself finds wrong ends the launch in a line too
    refused(media, monkeypatch, {"answer": ValueError("target and control file names differ")},
            "the config check on Modal failed (ValueError: target and control file names differ).")


def test_a_run_is_launched_once(media, monkeypatch, capsys):
    prepared = prepared_and_uploaded(media, monkeypatch)
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared))
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.start()
    first = json.loads((media.run / "call.json").read_text())

    # a second start: refused before anything of Modal is used
    monkeypatch.setitem(sys.modules, "modal", unreachable_modal())
    with pytest.raises(SystemExit) as stop:
        media.script.start()
    assert "was started before (call fc-stand-in-1" in str(stop.value)
    assert "A second launch would train and bill again" in str(stop.value)
    assert str(stop.value).endswith("Nothing was launched.")

    # --again while the earlier call still runs: refused, nothing checked and nothing launched
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared), states={"fc-stand-in-1": "running"})
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit, match="the earlier call fc-stand-in-1 of qe2511_media_r16_v1 is still running"):
        media.script.start(again=True)
    assert seen["spawn"] == [] and seen["remote"] == []
    assert json.loads((media.run / "call.json").read_text()) == first and not media.log.exists()

    # --again after it ended well: the run is done; started again it would not train anew
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared), states={"fc-stand-in-1": "finished"})
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit, match="the earlier call fc-stand-in-1 of qe2511_media_r16_v1 ended well: the run "
                                         "is done, and `fetch` copies it"):
        media.script.start(again=True)
    assert seen["spawn"] == [] and seen["remote"] == []
    assert json.loads((media.run / "call.json").read_text()) == first and not media.log.exists()

    # --again after it failed, while the app is gone: refused, and the earlier call's record stays where it was
    modal, seen = stand_in_modal(deployed=False, states={"fc-stand-in-1": "failed"})
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit, match="is not deployed on Modal"):
        media.script.start(again=True)
    assert json.loads((media.run / "call.json").read_text()) == first and not list(media.run.glob("call_*.json"))

    # --again after it failed: its time goes into the spend log, its record is kept, and one new call is launched
    notes = {"calls": {"fc-stand-in-1": {"first_started": 0.0, "attempts": [
        {"started": 0.0, "seconds": 240.0, "returncode": 1}]}}}
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared), states={"fc-stand-in-1": "failed"},
                                 files={"/jobs/qe2511_media_r16_v1.json": json.dumps(notes).encode()},
                                 listing=STEP_SAVES, launched_before=1)
    monkeypatch.setitem(sys.modules, "modal", modal)
    capsys.readouterr()
    media.script.main(["start", "--again", "--profile", "media", "--trainset", str(media.set), "--run-dir",
                       str(media.run), "--log", str(media.log)])
    assert len(seen["spawn"]) == 1
    logged = [json.loads(line) for line in media.log.read_text().splitlines()]
    assert len(logged) == 1 and logged[0]["call_id"] == "fc-stand-in-1" and logged[0]["outcome"] == "failed"
    assert logged[0]["wall_seconds"] == 240.0 and logged[0]["estimated_cost_usd"] == 0.26
    kept = json.loads((media.run / "call_1.json").read_text())
    assert kept["call_id"] == "fc-stand-in-1" and kept["logged"]["wall_seconds"] == 240.0
    assert json.loads((media.run / "call.json").read_text())["call_id"] == "fc-stand-in-2"
    assert "logged" not in json.loads((media.run / "call.json").read_text())
    said = capsys.readouterr().out
    assert "the earlier call fc-stand-in-1 (failed) is in the spend log: 240.0 s, about $0.26" in said
    assert "going on from the 2 checkpoints the Volume holds of qe2511_media_r16_v1" in said
    assert said.index("going on from") < said.index("<<the launch>>")


def test_a_fresh_run_is_not_launched_onto_checkpoints_of_an_earlier_one(media, monkeypatch):
    # ai-toolkit goes on from the newest save under the run's name: a first launch that found some would
    # not train from the start (records lost, a launch from another machine, a set prepared anew)
    prepared = prepared_and_uploaded(media, monkeypatch)
    seen = refused(media, monkeypatch, {"answer": good_answer(media.script, prepared), "listing": STEP_SAVES},
                   "the Volume already holds 2 checkpoints of qe2511_media_r16_v1 (/runs/lora/qe2511_media_r16_v1/)",
                   "a fresh run needs that folder removed from the Volume first.")
    assert [name for _, name, _ in seen["remote"]] == ["check_config", "list_run"]
    # the finished file there: the run is done, whatever the local records say, also with --again
    for again in (False, True):
        modal, seen = stand_in_modal(answer=good_answer(media.script, prepared), listing=RUN_FILES)
        monkeypatch.setitem(sys.modules, "modal", modal)
        with pytest.raises(SystemExit, match="already holds the finished style file /runs/lora/qe2511_media_r16_v1/"
                                             "qe2511_media_r16_v1.safetensors: this run is done"):
            media.script.start(again=again)
        assert seen["spawn"] == [] and not (media.run / "call.json").exists()
    # files that are no checkpoints (a config, a log) do not stand in the way
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared),
                                 listing=[f for f in RUN_FILES if not f.endswith(".safetensors")])
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.start()
    assert len(seen["spawn"]) == 1


def test_a_launch_is_written_down_before_it_is_made(media, monkeypatch, capsys):
    # A start that is cut off between the launch and its record must not leave a job that the next start
    # knows nothing of: the record is there first, and without a call id nothing more is launched
    prepared = prepared_and_uploaded(media, monkeypatch)
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared))
    at_launch = {}

    class Train:
        def spawn(self, *args):
            at_launch.update(json.loads((media.run / "call.json").read_text()))
            raise ConnectionError("the line dropped")

    real = modal.Function.from_name
    modal.Function = types.SimpleNamespace(from_name=lambda app, name: Train() if name == "train" else real(app, name))
    monkeypatch.setitem(sys.modules, "modal", modal)
    with pytest.raises(SystemExit) as stop:
        media.script.start()
    assert at_launch["call_id"] is None and at_launch["run"] == MEDIA_RUN  # written before the launch
    said = str(stop.value)
    assert said.startswith("the launch gave no call id (ConnectionError: the line dropped). Whether a job is running "
                           "is not known here: look at the app pixel-media-train on Modal's pages.")
    assert "nothing is launched while it is there" in said
    # the next start, with or without --again, launches nothing and uses nothing of Modal; status and fetch say why
    monkeypatch.setitem(sys.modules, "modal", unreachable_modal())
    for command in (lambda: media.script.start(), lambda: media.script.start(again=True), media.script.status,
                    media.script.fetch, media.script.prepare):  # nor is the dataset replaced under it
        with pytest.raises(SystemExit, match="a launch of qe2511_media_r16_v1 was begun .* and its call id was not "
                                             "written down"):
            command()
    # a launch that went well has its id in the record
    (media.run / "call.json").unlink()
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared))
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.start()
    assert json.loads((media.run / "call.json").read_text())["call_id"] == "fc-stand-in-1"


def test_nothing_is_launched_beside_a_training_the_jobs_notes_show_as_unfinished(media, monkeypatch):
    # The job notes each attempt's start and end in the Volume: a start without an end, within the job's
    # three hours, may be a training that runs (launched from another machine, or its local record lost)
    prepared = prepared_and_uploaded(media, monkeypatch)
    began = datetime.now(timezone.utc).timestamp() - 600

    def notes(started, seconds=None, call="fc-elsewhere"):
        return {"/jobs/qe2511_media_r16_v1.json": json.dumps({"calls": {call: {
            "first_started": started,
            "attempts": [{"started": started, "seconds": seconds, "returncode": None}]}}}).encode()}

    seen = refused(media, monkeypatch, {"answer": good_answer(media.script, prepared), "files": notes(began)},
                   "the job's own notes in the Volume show a training of qe2511_media_r16_v1 that began",
                   "and has not ended (call fc-elsewhere): it may be running")
    assert "/jobs/qe2511_media_r16_v1.json" in seen["reads"]
    # an attempt that ended, or one that began longer ago than the job can run, does not stand in the way;
    # nor do notes that cannot be read
    for files in (notes(began, seconds=240.0), notes(began - 4 * 3600), {"/jobs/qe2511_media_r16_v1.json": b"{torn"}):
        modal, seen = stand_in_modal(answer=good_answer(media.script, prepared), files=files)
        monkeypatch.setitem(sys.modules, "modal", modal)
        media.script.start()
        assert len(seen["spawn"]) == 1
        (media.run / "call.json").unlink()
    # the earlier call of this record, which Modal says has failed, is not taken for a running one
    launched(media, monkeypatch)
    modal, seen = stand_in_modal(answer=good_answer(media.script, prepared), states={"fc-9": "failed"},
                                 files=notes(began, call="fc-9"))
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.start(again=True)
    assert len(seen["spawn"]) == 1


# --- status and fetch -------------------------------------------------------------------

def launched(media, monkeypatch, started_minutes_ago=45):
    """A run that was launched: its call.json, as start leaves it."""
    media.run.mkdir(parents=True, exist_ok=True)
    began = datetime.now(timezone.utc) - timedelta(minutes=started_minutes_ago)
    info = {"run": MEDIA_RUN, "profile": "media", "call_id": "fc-9", "started_at": began.isoformat(timespec="seconds"),
            "limits": {"train_timeout_s": 10800, "train_retries": 0}}
    (media.run / "call.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


RUN_FILES = [f"/runs/lora/{MEDIA_RUN}/{name}" for name in (
    "config.yaml", "optimizer.pt", f"{MEDIA_RUN}.safetensors", f"{MEDIA_RUN}_000000250.safetensors",
    f"{MEDIA_RUN}_000000500.safetensors", "samples/1700000000__000000000_0.jpg", "samples/1700000000__000000500_2.jpg",
    "log.txt", "optimizer_state.json")]


STEP_SAVES = [f for f in RUN_FILES if "_0000" in f]  # checkpoints of a run that has not finished


def test_status_says_how_the_run_stands(media, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="no run of qe2511_media_r16_v1 was started from here"):
        media.script.status()  # modal is unreachable: nothing was asked
    launched(media, monkeypatch)
    for state, expected in (
            ("running", r"qe2511_media_r16_v1 still running \(started .*, 45 min ago: about \$2\.96 so far"),
            ("finished", r"finished: ok"),
            ("failed", r"qe2511_media_r16_v1 FAILED: RuntimeError: ai-toolkit exited with 1"),
            ("expired", r"qe2511_media_r16_v1 ended; Modal no longer keeps its result: OutputExpiredError")):
        modal, seen = stand_in_modal(states={"fc-9": state}, listing=RUN_FILES)
        monkeypatch.setitem(sys.modules, "modal", modal)
        media.script.status()
        lines = capsys.readouterr().out.splitlines()
        assert re.match(expected, lines[0]), lines[0]
        assert lines[1] == "checkpoints: 3  samples: 2"
        assert "the finished style file is there: /runs/lora/qe2511_media_r16_v1/qe2511_media_r16_v1.safetensors" in lines
        assert seen["remote"] == [("pixel-media-train", "list_run", ("/runs/lora/qe2511_media_r16_v1",))]
        assert seen["spawn"] == [] and not media.log.exists()  # status launches nothing and logs nothing
        assert (lines[-1] == "not in the spend log yet: `fetch` writes its line") == (state != "running")


def volume_files(notes=None):
    files = {name.removeprefix("/runs"): f"bytes of {name}".encode() for name in RUN_FILES}
    if notes is not None:
        files[f"/jobs/{MEDIA_RUN}.json"] = json.dumps(notes).encode()
    return files


def test_fetch_copies_the_run_and_writes_its_time_into_the_spend_log_once(media, monkeypatch, capsys):
    launched(media, monkeypatch)
    notes = {"calls": {"fc-9": {"first_started": 5.0, "attempts": [{"started": 5.0, "seconds": 5880.0,
                                                                     "returncode": 0}]},
                       "fc-other": {"first_started": 1.0, "attempts": [{"started": 1.0, "seconds": 9999.0,
                                                                        "returncode": 1}]}}}
    # while it runs: the files so far, and no line
    modal, seen = stand_in_modal(states={"fc-9": "running"}, listing=RUN_FILES, files=volume_files(notes))
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.fetch()
    got = sorted(str(p.relative_to(media.run)) for p in media.run.rglob("*") if p.is_file())
    assert got == sorted(["call.json", "config.yaml", f"{MEDIA_RUN}.safetensors", f"{MEDIA_RUN}_000000250.safetensors",
                          f"{MEDIA_RUN}_000000500.safetensors", "samples/1700000000__000000000_0.jpg",
                          "samples/1700000000__000000500_2.jpg"])  # no optimizer state, no log: as it always was
    assert (media.run / f"{MEDIA_RUN}.safetensors").read_bytes() == f"bytes of {RUN_FILES[2]}".encode()
    assert not [path for path in seen["reads"] if "optimizer" in path or path.endswith("log.txt")]
    assert not media.log.exists()
    assert "is still running: its line in the spend log is written by a `fetch` after it has ended" \
        in capsys.readouterr().out

    # when it has ended: one line, with the job's own seconds and the cost by the script's hourly figure
    modal, seen = stand_in_modal(states={"fc-9": "finished"}, listing=RUN_FILES, files=volume_files(notes))
    monkeypatch.setitem(sys.modules, "modal", modal)
    # --log names the spend log of a try-out: the line goes there and not into the log the script would use
    monkeypatch.setattr(media.script, "LOG", media.tmp / "the_log_it_would_use.jsonl")
    media.script.main(["fetch", "--profile", "media", "--run-dir", str(media.run), "--log", str(media.log)])
    assert not (media.tmp / "the_log_it_would_use.jsonl").exists() and media.script.LOG == media.log
    lines = [json.loads(line) for line in media.log.read_text().splitlines()]
    assert len(lines) == 1
    line = lines[0]
    assert list(line) == ["run", "gpu", "wall_seconds", "estimated_cost_usd", "call_id", "outcome", "attempts", "at"]
    assert (line["run"], line["gpu"], line["wall_seconds"], line["estimated_cost_usd"], line["call_id"],
            line["outcome"], line["attempts"]) == ("14_train_lora qe2511_media_r16_v1", "H100", 5880.0, 6.45,
                                                   "fc-9", "finished", 1)
    assert "/jobs/qe2511_media_r16_v1.json" in seen["reads"] and seen["spawn"] == []
    said = capsys.readouterr().out
    assert f"qe2511_media_r16_v1 finished: 5880.0 s on the GPU by the job's own count, about $6.45; written to " \
           f"{media.log}" in said
    assert json.loads((media.run / "call.json").read_text())["logged"]["estimated_cost_usd"] == 6.45

    # a later fetch copies again and adds no second line
    media.script.fetch()
    assert len(media.log.read_text().splitlines()) == 1
    assert "already in the spend log" in capsys.readouterr().out
    assert not list(media.run.rglob("*.part"))


def test_the_log_line_of_a_run_that_was_cut_off_or_left_no_note(media, monkeypatch, capsys):
    # an attempt that left no end time is counted to the call's limit, and the line says so
    launched(media, monkeypatch)
    notes = {"calls": {"fc-9": {"first_started": 100.0, "attempts": [
        {"started": 100.0, "seconds": None, "returncode": None},
        {"started": 4100.0, "seconds": 600.0, "returncode": 1}]}}}
    modal, _ = stand_in_modal(states={"fc-9": "failed"}, listing=[], files=volume_files(notes))
    monkeypatch.setitem(sys.modules, "modal", modal)
    media.script.fetch()
    line = json.loads(media.log.read_text().splitlines()[-1])
    assert line["wall_seconds"] == 10800.0 + 600.0 and line["estimated_cost_usd"] == 12.51
    assert line["outcome"] == "failed" and line["attempts"] == 2
    assert line["note"] == "1 attempt left no end time: counted to the call's limit"

    # no note at all (the Volume has none for this call): from the launch to now, at most the job's limit
    for minutes, seconds in ((45, 45 * 60), (600, 10800)):
        media.log.unlink()
        launched(media, monkeypatch, started_minutes_ago=minutes)
        modal, _ = stand_in_modal(states={"fc-9": "expired"}, listing=[], files={})
        monkeypatch.setitem(sys.modules, "modal", modal)
        media.script.fetch()
        line = json.loads(media.log.read_text().splitlines()[-1])
        assert abs(line["wall_seconds"] - seconds) < 5 and "attempts" not in line and line["outcome"] == "expired"
        assert line["note"].startswith("the job left no note of its time")


# --- the command line, and what the script never touches --------------------------------

@pytest.mark.parametrize("argv,message", [
    (["status", "--dry-run"], "--dry-run belongs to prepare and start"),
    (["fetch", "--again"], "--again belongs to start"),
    (["start", "--leave-out", "x"], "belong to prepare"),
    (["start", "--samples", "frame_05_06"], "belong to prepare"),
    (["prepare", "--profile", "philly"], "invalid choice"),
    (["launch"], "invalid choice"),
])
def test_an_option_given_to_the_wrong_command_is_refused(media, capsys, argv, message):
    with pytest.raises(SystemExit) as stop:
        media.script.main(argv)
    assert stop.value.code == 2 and message in capsys.readouterr().err


def test_the_modal_calls_made_here_exist_in_the_installed_package():
    # The stand-ins above answer the calls the script and the app make. That the installed modal package
    # has those calls under these names is read from its files; the package itself is not imported
    import importlib.machinery

    found = importlib.machinery.PathFinder.find_spec("modal")
    if found is None:
        pytest.skip("the modal package is not installed here")
    root = Path(found.submodule_search_locations[0])

    def text(name):
        return " ".join((root / name).read_text().split())

    functions, volume, app, exceptions = (text(n) for n in ("functions.pyi", "volume.pyi", "app.pyi", "exception.py"))
    assert "def from_name( cls: type[Function], app_name: str, name: str," in functions
    assert "remote: __remote_spec[" in functions and "spawn: __spawn_spec[" in functions
    call = functions.split("class FunctionCall(")[1]
    assert "from_id: typing.ClassVar[__from_id_spec]" in call
    assert "def __call__(self, /, timeout: typing.Optional[float] = None," in call  # get
    handle = volume.split("class Volume(modal.object.Object)")[1]
    assert "def __call__(self, /, path: str, recursive: bool = False) -> None:" in handle       # remove_file
    assert "class __batch_upload_spec(typing_extensions.Protocol): def __call__( self, /, force: bool = False )" in handle
    assert "def __call__(self, /, path: str) -> typing.Generator[bytes, None, None]:" in handle  # read_file
    assert "def put_file( self, local_file:" in handle and "def put_directory( self, local_path:" in handle
    # a missing path in a Volume is the built-in FileNotFoundError; an app that is not deployed a NotFoundError
    assert "except modal.exception.NotFoundError as exc: raise FileNotFoundError(exc.args[0])" in text("volume.py")
    assert "class NotFoundError(Error" in exceptions and "class OutputExpiredError(TimeoutError)" in exceptions
    # a call that has not ended raises the built-in TimeoutError (the package's own of that name is not imported there)
    source = (root / "_functions.py").read_text()
    assert "raise TimeoutError()" in source
    assert not re.search(r"^from \.exception import \([^)]*\bTimeoutError\b", source, re.M | re.S)
    # the app's decorator takes the two limits, and the job can ask for its call's id
    decorator = app.split("def function(")[1].split(") ->")[0]
    assert "retries: typing.Union[int, modal.retries.Retries, None] = None" in decorator
    assert "timeout: int = 300" in decorator
    assert "current_function_call_id" in (root / "__init__.py").read_text()


def test_the_script_reads_no_key_and_knows_no_host():
    for path in ("scripts/14_train_lora.py", "gpu/train_app.py"):
        source = (REPO_ROOT / path).read_text()
        assert not re.search(r"dotenv|os\.environ|getenv|import gemini|pixelmedia\.gemini|requests|urllib|httpx|socket",
                             source), path
        assert not re.search(r"^\s*(from|import)\s+\S*gemini", source, re.M), path
    source = (REPO_ROOT / "scripts" / "14_train_lora.py").read_text()
    assert not re.findall(r"https?://", source)
    # modal is imported only where a command is about to use it: a dry run never does
    script = load_script()
    assert "modal" not in vars(script)
