"""Modal app for Phase C: LoRA training with ostris/ai-toolkit.

Separate from gpu/modal_app.py because ai-toolkit pins its own versions of
torch, transformers and diffusers, which differ from the inference image.

- ai-toolkit is pinned to a commit checked on Oct. 20, 2026; its pinned
  diffusers commit (May 29, 2026) contains Qwen-Image-Edit-2511 support
  (zero_cond_t), and its qwen_image_edit_plus model passes control-image
  shapes to the transformer as 2511 requires.
- Base weights come from the pm-weights Volume filled by
  modal_app.download_weights (pinned commit). HF_HUB_OFFLINE=1 stops
  ai-toolkit from fetching a newer revision behind our backs.
- Runs, datasets, checkpoints and samples live in the pm-runs Volume.
  ai-toolkit resumes from the newest save in the same training folder, so a
  job that crashed or was stopped goes on from its last checkpoint when it
  is started again. Nothing here starts it again: see the limits.

The limits of the training job (scripts/14_train_lora.py prints them before
it launches, and refuses a deployed app that reports other ones):

- TRAIN_TIMEOUT_S, three hours, and TRAIN_RETRIES, none. The parent's were
  four hours and one retry, so a run that hung could have held an H100 for
  eight hours. A run of these settings took the parent about 98 minutes.
- The three hours are also counted inside the job, per call: the job notes
  when a call first started (JOBS_DIR in the Volume) and gives ai-toolkit
  only what is left of the call's three hours, less STOP_BEFORE_S in which
  what was saved is committed. Modal starts an input again by itself when
  its worker is taken away (a preemption), and that is no retry in the
  sense of `retries`; such a restart gets what is left, and none when the
  time is used up.
- The same notes hold each attempt's seconds, which is what the launch
  script's `fetch` writes into the spend log.

Driven by scripts/14_train_lora.py.
"""

import hashlib
import json
import os
import subprocess
import time

import modal

AITK_COMMIT = "04733873cf1da8060fce01316ec45daedbd4a918"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"

# The training job's limits (seconds of one call; retries by Modal)
TRAIN_TIMEOUT_S = 3 * 3600
TRAIN_RETRIES = 0
# A call with less than this left of its time is not started again: the model alone takes minutes to load
MIN_LEFT_S = 600
# The job stops ai-toolkit this long before the call's time ends, so that what was saved is committed to
# the Volume and the attempt's seconds are noted before Modal's own limit ends the container
STOP_BEFORE_S = 180
# The job's own notes, one file per run: when each call first started and how long each attempt ran.
# Not in /runs/lora/<run>/: that folder is ai-toolkit's own, where it resumes from the newest save it
# finds, so nothing else is written into it
JOBS_DIR = "/runs/jobs"

app = modal.App("pixel-media-train")
weights = modal.Volume.from_name("pm-weights", create_if_missing=True)
runs = modal.Volume.from_name("pm-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "ffmpeg")
    .run_commands(
        f"git clone https://github.com/ostris/ai-toolkit.git /root/ai-toolkit && cd /root/ai-toolkit && git checkout {AITK_COMMIT}",
        # Same torch build as ai-toolkit's README for this commit
        f"pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url {TORCH_INDEX}",
        "cd /root/ai-toolkit && pip install --no-cache-dir -r requirements.txt",
    )
    .env({"HF_HOME": "/weights/hf", "HF_HUB_OFFLINE": "1", "DISABLE_TELEMETRY": "YES"})
)


def _call_id() -> str | None:
    """The id of the call this container is working on (the one the launch
    script saved in call.json), or None where Modal does not tell."""
    try:
        return modal.current_function_call_id()
    except Exception:
        return None


def _read_times(path: str) -> dict:
    """The job's notes for one run, {"calls": {call id: {"first_started":
    epoch seconds, "attempts": [...]}}}; empty when there are none or they
    cannot be read (a call is then taken for a first start)."""
    try:
        with open(path) as fh:
            times = json.load(fh)
    except (OSError, ValueError):
        return {"calls": {}}
    return times if isinstance(times, dict) and isinstance(times.get("calls"), dict) else {"calls": {}}


def _note_times(path: str, times: dict) -> None:
    """Write the notes into the Volume. They serve the spend log and the
    per-call limit; a failure to write them never stops a training."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(times, fh, indent=2)
        runs.commit()
    except Exception as exc:
        print(f"could not note the job's times in {path}: {exc}")


@app.function(image=image, gpu="H100", volumes={"/weights": weights, "/runs": runs},
              timeout=TRAIN_TIMEOUT_S, retries=TRAIN_RETRIES)
def train(config_path: str) -> str:
    """Run one ai-toolkit job. config_path is inside the pm-runs Volume
    (/runs/configs/<run>.yaml).

    One call gets TRAIN_TIMEOUT_S in all, however often Modal starts it:
    an attempt runs ai-toolkit for what is left of the call's time less
    STOP_BEFORE_S and stops it there; an attempt that finds less than
    MIN_LEFT_S left does not start it. Each attempt's seconds are noted in
    JOBS_DIR/<run>.json."""
    runs.reload()
    name = os.path.splitext(os.path.basename(config_path))[0]
    times_path = os.path.join(JOBS_DIR, f"{name}.json")
    call = _call_id()
    started = time.time()
    times = _read_times(times_path)
    entry = times["calls"].get(call or "unknown")
    if not (isinstance(entry, dict) and isinstance(entry.get("first_started"), (int, float))
            and isinstance(entry.get("attempts"), list)):  # a first start, or notes that cannot be trusted
        entry = times["calls"][call or "unknown"] = {"first_started": started, "attempts": []}
    # Without the call's id every call would share one entry: the limit is then Modal's own, per attempt
    left = min(entry["first_started"] + TRAIN_TIMEOUT_S - started, TRAIN_TIMEOUT_S) if call else TRAIN_TIMEOUT_S
    attempt = {"started": started, "seconds": None, "returncode": None}
    entry["attempts"].append(attempt)
    if left < MIN_LEFT_S:
        attempt.update(seconds=0.0, refused=True)
        _note_times(times_path, times)
        raise RuntimeError(f"this call's {TRAIN_TIMEOUT_S} s are used up ({left:.0f} s left): not started again")
    _note_times(times_path, times)
    try:
        code = subprocess.run(["python", "run.py", config_path], cwd="/root/ai-toolkit",
                              timeout=left - STOP_BEFORE_S).returncode
    except subprocess.TimeoutExpired:
        code = None
    attempt.update(seconds=round(time.time() - started, 1), returncode=code)
    runs.commit()  # the training's files first; the notes after them
    _note_times(times_path, times)
    if code is None:
        raise RuntimeError(f"stopped at the call's limit of {TRAIN_TIMEOUT_S} s; the checkpoints so far are saved")
    if code != 0:
        raise RuntimeError(f"ai-toolkit exited with {code}")
    return "ok"


@app.function(image=image, volumes={"/weights": weights, "/runs": runs}, timeout=600, cpu=2, memory=8192)
def check_config(config_path: str) -> dict:
    """Cheap CPU check run before training: the model path in the config
    must resolve offline, and every dataset folder must exist and match.
    (It catches the failure where a hub id like "Qwen/..." can't resolve
    "main" because the pinned download only stored the commit snapshot.)

    Its answer names the pairs it found (their count and the SHA-256 of the
    sorted target file names joined by newlines) and the training job's
    limits as this deploy has them, so the launch can refuse a Volume that
    holds other pairs than were prepared, and an app deployed with other
    limits."""
    import yaml
    from diffusers import QwenImageTransformer2DModel

    runs.reload()
    cfg = yaml.safe_load(open(config_path))
    proc = cfg["config"]["process"][0]
    path = proc["model"]["name_or_path"]
    QwenImageTransformer2DModel.load_config(path, subfolder="transformer")
    ds = proc["datasets"][0]
    targets = sorted(f for f in os.listdir(ds["folder_path"]) if f.endswith(".png"))
    controls = sorted(f for f in os.listdir(ds["control_path"][0]) if f.endswith(".png"))
    if targets != controls:
        raise ValueError("target and control file names differ")
    captions = sorted(f[:-4] for f in os.listdir(ds["folder_path"]) if f.endswith(".txt"))
    if captions != sorted(t[:-4] for t in targets):
        raise ValueError("a target has no caption file, or a caption file has no target")
    for s in proc["sample"]["samples"]:
        if not os.path.exists(s["ctrl_img_1"]):
            raise FileNotFoundError(s["ctrl_img_1"])
    return {"model": path, "pairs": len(targets),
            "pairs_sha256": hashlib.sha256("\n".join(targets).encode()).hexdigest(),
            "limits": {"train_timeout_s": TRAIN_TIMEOUT_S, "train_retries": TRAIN_RETRIES}}


@app.function(image=image, volumes={"/runs": runs}, timeout=600)
def list_run(folder: str) -> list[str]:
    runs.reload()
    out = []
    for root, _, files in os.walk(folder):
        out += [os.path.join(root, f) for f in files]
    return sorted(out)
