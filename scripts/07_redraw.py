"""Redraw render frames as pixel art with Gemini 3 Pro Image.

Each frame in output/<area>/renders/ is sent with a versioned prompt from
prompts/ (plus a per-frame water sentence) and the result saved to
output/<area>/redraws/<prompt version>/. Every call is appended to log.jsonl
in that folder. Frames that already have a redraw are skipped, so the script
can be stopped and rerun. Keeping each prompt version in its own folder lets
versions be compared side by side.

These outputs are AI-generated illustrations, not photographs or survey data.

Cost: see pixelmedia/gemini.py. --max-calls caps spending per run: it is
counted before each call, failed calls included.

The water sentence says how much of the frame is water, from the shapes that
show water in the area's render (pixelmedia.teacher_prompt): the fetched
water layer for an area with a river, the scene build's water bodies less
the tree crowns over them for an area that paints its water (Media).

What a call sends is the render's file and the prompt, and nothing else
(pixelmedia.gemini.request): no frame name, no coordinates, no path. A
render whose file holds more than a picture (text, a time, a profile) is
not sent; the renderer writes none.

--dry-run prints, for every frame the same command would send, its name, its
water share, the full prompt as it would be sent, the model, the size asked
for and the cost by this script's figure. It sends nothing, creates no
client, reads no key and writes no file: read it before a paid run.

--out names another folder for the results and their log (a try-out); the
default stays output/<area>/redraws/<prompt version>/.

A run that cannot go on says why in one line and what to do: no key, a key
the service refuses, a key without quota (a free key's quota for this model
is 0) and a model name the service no longer knows.

Usage:
  uv run python scripts/07_redraw.py --prompt redraw_v3 --frames frame_02_02 frame_03_02 --dry-run
  uv run python scripts/07_redraw.py --prompt redraw_v3 --frames frame_02_02 frame_03_02
  uv run python scripts/07_redraw.py --prompt redraw_v3 --max-calls 30
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from pixelmedia import gemini, teacher_prompt
from pixelmedia.projection import REPO_ROOT, area_dir, area_setup, load_config


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="*", help="frame names to redraw (default: all)")
    ap.add_argument("--max-calls", type=int, default=30)
    ap.add_argument("--prompt", default="redraw_v3", help="prompt file name in prompts/, without .txt")
    ap.add_argument("--redo", nargs="*", default=[],
                    help="frames to redraw again; the old output is kept in rejected/, not overwritten")
    ap.add_argument("--reason", default="", help="why --redo frames were rejected (logged)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print every frame that would be sent with its water share and full prompt, the model, the "
                         "size asked for and the cost; send nothing, read no key, write no file")
    ap.add_argument("--out", help="folder for the results and log.jsonl instead of "
                                  "output/<area>/redraws/<prompt>/ (for try-outs)")
    return ap.parse_args(argv)


def shown(path) -> str:
    """A path as a person reads it: from the repository's root when it lies in it."""
    try:
        return str(Path(path).relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def render_problem(src: Path) -> str | None:
    """Why a frame's render cannot be sent, or None: the file is missing, is
    no PNG, or holds more than a picture (gemini.png_extra_chunks: text, a
    time, a profile). The request is to carry the render's pixels and the
    prompt and nothing else."""
    if not src.exists():
        return f"has no render ({shown(src)}): run scripts/06_render.py"
    try:
        extra = gemini.png_extra_chunks(src.read_bytes())
    except ValueError as exc:
        return f"has a render that cannot be read ({shown(src)}: {exc})"
    if extra:
        return (f"has a render that holds more than a picture ({shown(src)}: {', '.join(extra)}); "
                "render it again with scripts/06_render.py")
    return None


def print_call(call: dict, nth: int, size: int) -> None:
    """One frame of a dry run: everything its call would send and cost."""
    png = call["png"]
    width, height = gemini.png_size(png)
    print(f"\n=== {call['name']} (call {nth}) ===")
    print(f"picture: {shown(call['src'])}, {len(png):,} bytes, PNG {width} x {height}, "
          "pixels only (no text in the file)")
    print(f"model: {gemini.MODEL}; asked for: one image, aspect {gemini.ASPECT_RATIO}, size {gemini.IMAGE_SIZE} "
          f"(an answer of another size is resized to {size} x {size} px)")
    print(f"cost: ${gemini.PRICE_PER_IMAGE:.3f} by this script's figure")
    print(f"water share: {call['share'] * 100:.3f} % of the view")
    print("the request: this picture and the prompt below, nothing else")
    print(f"prompt, {len(call['prompt']):,} characters, as it would be sent:")
    print("<<<")
    print(call["prompt"])
    print(">>>")


def main(argv=None):
    args = parse_args(argv)
    dry = args.dry_run

    # A paid run makes its client first, as it always did: without a key it stops here, before a folder is
    # made or a rejected picture is moved. A dry run makes none, and so reads no key.
    client = None if dry else gemini.make_client()

    cfg = load_config()
    frame, cam, frames = area_setup(cfg)
    size = cfg["camera"]["frame_px"]
    try:
        shapes, kind = teacher_prompt.water_shapes(cfg, frame, cam)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None
    template_path = REPO_ROOT / "prompts" / f"{args.prompt}.txt"
    if not template_path.exists():
        raise SystemExit(f"no prompt file {shown(template_path)}: --prompt names a file in prompts/, without .txt")
    template = template_path.read_text()

    render_dir = area_dir(cfg, "renders")
    out_dir = Path(args.out) if args.out else area_dir(cfg, "redraws", args.prompt)
    log_path = out_dir / "log.jsonl"

    asked = list(args.frames or []) + list(args.redo)
    unknown = sorted(set(asked) - {f.name for f in frames})
    if unknown:
        raise SystemExit(f"not frames of {cfg['name']}: {', '.join(unknown)} (its frames are named like "
                         f"{frames[0].name}). Nothing was sent.")

    if dry:
        print("DRY RUN: nothing is sent, no client is made, no key is read, no file is written.")
        print(f"area {cfg['name']}; prompt {args.prompt} ({shown(template_path)}); "
              f"results would go to {shown(out_dir)}")
        print(f"water sentence from: {teacher_prompt.water_source(cfg)}")

    # The frames to send, in lattice order: those asked for that have no redraw, and the --redo frames,
    # whose redraw is set aside below
    if args.redo:
        args.frames = (args.frames or []) + args.redo
    wanted = set(args.frames) if args.frames else None
    todo = []
    for f in frames:
        if wanted and f.name not in wanted:
            continue
        if (out_dir / f"{f.name}.png").exists() and f.name not in args.redo:
            if dry:
                print(f"{f.name}: has a redraw ({shown(out_dir / f'{f.name}.png')}), would be skipped")
            continue
        todo.append(f)

    # Every render this run would send is looked at before the first call, and before a folder is made or
    # a picture moved: a frame that cannot be sent stops the run while nothing has been spent or changed
    problems = [f"{f.name} {why}" for f in todo[:max(args.max_calls, 0)]
                if (why := render_problem(render_dir / f"{f.name}.png"))]
    if problems:
        raise SystemExit("; ".join(problems) + ". Nothing was sent.")

    if not dry:
        out_dir.mkdir(parents=True, exist_ok=True)
    # Move rejected outputs aside (never delete them) and record why, so the
    # log shows every image that was made and which ones were thrown out.
    rejected_dir = out_dir / "rejected"
    for name in args.redo:
        old = out_dir / f"{name}.png"
        if not old.exists():
            continue
        n = len(list(rejected_dir.glob(f"{name}_try*.png"))) + 1
        if dry:
            print(f"{name}: its redraw would be set aside as rejected/{name}_try{n}.png and the frame sent again")
            continue
        rejected_dir.mkdir(exist_ok=True)
        old.rename(rejected_dir / f"{name}_try{n}.png")
        with log_path.open("a") as fh:
            fh.write(json.dumps({"frame": name, "status": "rejected", "rejected_file": f"rejected/{name}_try{n}.png",
                                 "reason": args.reason,
                                 "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")

    calls = succeeded = 0
    stopped = None
    for f in todo:
        if calls >= args.max_calls:
            left = len(todo) - calls
            more = f": {left} more frame{'s' if left != 1 else ''} would not be sent ({f.name} first)" if dry else ""
            print(f"stopping at --max-calls {args.max_calls}{more}")
            break

        src = render_dir / f"{f.name}.png"
        share = teacher_prompt.water_share(shapes, f.x0, f.y0, size)
        sentence = teacher_prompt.water_sentence(share, kind)
        prompt = template.replace("{water_sentence}", sentence)
        png = src.read_bytes()
        calls += 1
        if dry:
            print_call({"name": f.name, "src": src, "png": png, "share": share, "prompt": prompt}, calls, size)
            continue

        out = out_dir / f"{f.name}.png"
        entry = {
            "frame": f.name,
            "model": gemini.MODEL,
            "prompt_version": args.prompt,
            "water_share": round(share, 5),
            "water_source": kind,
            "water_sentence": sentence,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        t0 = time.time()
        try:
            img, returned = gemini.redraw(client, png, prompt, size)
            if returned:
                entry["returned_size"] = returned
            img.save(out)
            entry["status"] = "ok"
        except Exception as exc:
            entry["status"] = "error"
            # Nothing of the key goes into the log or onto the screen, whatever the error quotes
            entry["error"] = gemini.redact(str(exc))[:500]
            # Failures that fail every later call the same way end the run (no quota: on a free-tier key
            # this model's quota is 0 and billing must be enabled on the key's project; a model name the
            # service does not know; a key it refuses)
            stopped = gemini.failure_kind(exc)
        entry["seconds"] = round(time.time() - t0, 1)
        with log_path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        if entry["status"] == "ok":
            succeeded += 1
        print(f"{f.name}: {entry['status']} ({entry['seconds']} s)"
              f"{' ' + ' '.join(entry.get('error', '').split()) if entry['status'] != 'ok' else ''}")
        if stopped:
            break

    if dry:
        print(f"\n{calls} call{'s' if calls != 1 else ''} would be made: about ${calls * gemini.PRICE_PER_IMAGE:.2f} "
              f"at ${gemini.PRICE_PER_IMAGE:.3f} an image (this script's figure: standard pricing as checked "
              f"{gemini.PRICE_CHECKED}; a call that returns no image is not billed). Nothing was sent.")
        return

    # Failed calls return no image and are not billed for output.
    print(f"{calls} calls this run, {succeeded} images "
          f"(~${succeeded * gemini.PRICE_PER_IMAGE:.2f} at standard pricing)")
    if stopped:
        raise SystemExit(gemini.what_to_do(stopped))


if __name__ == "__main__":
    main()
