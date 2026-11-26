"""Run one region end to end: fetch, build, render, check, gate, draw,
collect, repaint, report. Resumable: rerun the same command after any stop
and finished steps are skipped (pixelmedia.region_runner).

Steps (each is the existing script, run with PM_AREA=<area> by the same
Python that runs this one):
  fetch    04l (the boundary, shared), 01 and 01b (three building downloads,
           merged into one footprint file), 02, 03, 04s and 04 (land cover,
           then the open water traced from it), 04b (12 retries, a minute
           apart), 04c (LiDAR configs; skipped once the grid is cached),
           04d-04k
  build    05 scene, 06 color render, 06 mask render
  check    09 alignment, 18 QA scan
  gates    stop before any GPU spend on: alignment FAIL, a needle not in
           config/qa_exceptions.json, facade match rate < 0.95, or the
           drawing's estimated cost over --budget-usd: the sampler's passes
           over the whole canvas (windows x steps at 0.68 s on an H100;
           every frame in the run counts, known band included). --plan
           prints the estimate
  draw     15_joint_sample.py --full --volume --detach (with --known areas),
           then --collect every --poll-s seconds until the result is in
  post     10_repaint_water.py --invented-water fix, then the
           10b_scan_invented_water.py dry-run report for review
Writes output/<area>/region_report.json at every stop.

Usage:
  uv run python scripts/22_run_region.py media_borough --plan     # list steps and what's done; runs nothing
  uv run python scripts/22_run_region.py media_borough --stop-before-gpu
  uv run python scripts/22_run_region.py media_borough --run-name <run> \\
      --prompt-text "Redraw this render as isometric pixel art." [--style /runs/lora/...safetensors] \\
      [--budget-usd 15] [--no-wait]
A region drawn beside finished ones names them, earlier-drawn first:
  --known <area>[,<area>] [--known-run <the known areas' run>]
"""

import argparse
import json
import os
import subprocess
import sys

from pixelmedia.projection import REPO_ROOT, area_setup, load_config, local_frame
from pixelmedia.region_runner import (CITY_REGIONS, Options, fetch_steps, fresh, plan, run_estimate, run_region,
                                      run_steps)


def execute(step) -> int:
    env = dict(os.environ)
    if step.area_env:
        env["PM_AREA"] = AREA[0]
    else:
        env.pop("PM_AREA", None)
    print(f"$ {'PM_AREA=' + AREA[0] + ' ' if step.area_env else ''}python {' '.join(step.cmd)}", flush=True)
    # The interpreter running this script rather than `uv run python`: every
    # step then sees the environment the runner was started in, and nothing
    # re-syncs that environment between (or under) running steps
    return subprocess.run([sys.executable, *step.cmd], cwd=REPO_ROOT, env=env).returncode


AREA = [""]


def _short(text: str) -> str:
    """A step's command or reason with paths shown from the repository root."""
    return text.replace(f"{REPO_ROOT}{os.sep}", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("area")
    ap.add_argument("--known", default="", help="areas already drawn next to this one, comma list in precedence "
                    "order (earlier-drawn first)")
    ap.add_argument("--known-run", help="the known areas' run name (default: --run-name)")
    ap.add_argument("--run-name", help="this drawing's run name (output/<area>/redraws/<run>/)")
    ap.add_argument("--style", help="LoRA path inside the pm-runs Volume (omit for no style LoRA)")
    ap.add_argument("--prompt-text")
    ap.add_argument("--lightning", default="8", choices=["4", "8", "none"])
    ap.add_argument("--budget-usd", type=float, default=15.0)
    ap.add_argument("--stop-before-gpu", action="store_true")
    ap.add_argument("--no-wait", action="store_true", help="start the drawing, collect once, and exit")
    ap.add_argument("--poll-s", type=float, default=120.0)
    ap.add_argument("--plan", action="store_true", help="print the steps and which are done; run nothing")
    args = ap.parse_args()

    AREA[0] = args.area
    cfg = load_config(args.area)
    known = [k.strip() for k in args.known.split(",") if k.strip()]
    # --plan lists the drawing steps even without a run name, under a placeholder
    run_name = args.run_name or ("<run>" if args.plan else None)
    opts = Options(run_name=run_name, known=known, known_run=args.known_run, style=args.style,
                   prompt_text=args.prompt_text, lightning=args.lightning, budget_usd=args.budget_usd,
                   stop_before_gpu=args.stop_before_gpu or args.plan, no_wait=args.no_wait, poll_s=args.poll_s)

    # The boundary comes first: the frames of a clip_to_city area depend on it
    boundary = next(s for s in fetch_steps(cfg, REPO_ROOT) if s.name == "04l")
    if not args.plan:
        run_steps([boundary], execute)
    _, _, frames = area_setup(cfg)
    names = [f.name for f in frames]
    from pixelmedia.regions import shared_frames

    shared = {}
    for k in known:
        for name in shared_frames(frames, area_setup(load_config(k))[2]):
            shared.setdefault(name, k)
    # Areas sharing cells with this one but not given as known: they'd be
    # drawn over twice. Warn (the merge gives a cell to the first-listed area).
    xy = {(f.x0, f.y0) for f in frames}
    for other in CITY_REGIONS:
        if other in (args.area, *known) or not (REPO_ROOT / "config" / f"{other}.json").exists():
            continue
        n = sum((f.x0, f.y0) in xy for f in area_setup(load_config(other))[2])
        drawn = args.run_name and (REPO_ROOT / "output" / other / "redraws" / args.run_name).exists()
        if n and drawn:
            print(f"WARNING: {other} already has run {args.run_name} and shares {n} frames with {args.area}, "
                  "but isn't in --known", flush=True)
    print(f"{args.area}: {len(names)} frames, {len(shared)} known "
          f"({', '.join(f'{k} {sum(v == k for v in shared.values())}' for k in known) or 'none'}), "
          f"{len(names) - len(shared)} new", flush=True)

    if args.plan:
        for s in plan(cfg, REPO_ROOT, names, opts):
            ok, why = fresh(s)
            if not args.run_name and s.phase in ("gpu", "collect", "post"):
                # their commands and folders carry the run name
                ok, why = False, "needs --run-name"
            print(f"  {'done' if ok else 'todo'}  {s.name:11s} {s.phase:7s} {_short(' '.join(s.cmd))[:110]}  "
                  f"({_short(why)})")
        est = run_estimate(cfg, names, opts)
        if est:
            print(f"estimate: {est['forwards']} forward passes ({' + '.join(map(str, est['windows_per_grid']))} "
                  f"windows, {est['steps']} steps), about ${est['usd']:.2f} and {est['gpu_min']} GPU min, start-up "
                  f"not counted (budget ${args.budget_usd:.2f})")
        return

    lf = local_frame(cfg)
    exceptions = json.loads((REPO_ROOT / "config" / "qa_exceptions.json").read_text())
    report = run_region(cfg, REPO_ROOT, names, new_frames=len(names) - len(shared), opts=opts, execute=execute,
                        to_lonlat=lambda xy: tuple(float(v) for v in lf.to_wgs84(*xy)), exceptions=exceptions)
    sys.exit(0 if report["status"] in ("done", "ready_for_gpu", "drawing") else 2)


if __name__ == "__main__":
    main()
