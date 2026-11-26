"""Cut a map into a Deep Zoom (DZI) tile pyramid for the viewer.

Output: output/<name>/tiles/<version>/map.dzi + map_files/<level>/<col>_<row>.webp
        output/<name>/tiles/<version>/map.json  (size, lon/lat fit, boundary, credits)

- 512 px tiles, lossless WebP: pixel art bleeds color under lossy codecs.
- Lattice cells no area has (clipped corners) are filled with a soft
  background color instead of black.
- Each version gets its own folder and is never overwritten (tiny.london's
  lesson: CDNs keep serving stale tiles that were overwritten in place).

A first look at the 3D render, before any drawing exists (Media today):

  .venv/bin/python scripts/16_build_tiles.py --stage render --force
  .venv/bin/python -m http.server 8000 --bind 127.0.0.1    # from the repo root, loopback only
  open http://127.0.0.1:8000/viewer/?area=media&v=r1

(That is --areas media_borough --name media --version r1. --force so the command
can be run again after every new render; see below.)

--stage says where the frames come from (pixelmedia.tiles):
  render      output/<area>/renders/<frame>.png: the untouched 3D render. map.json
              says so ("preview": true, the label and the credits line).
  synthetic   stand-in frames drawn here (a grid, frame names, a north arrow and
              landmarks on the map's real frame lattice): a test pattern for the
              viewer, cut into version v0-synthetic.
A preview is never cut into v1, v2, ...: those names are for finished maps.
  <other>     output/<area>/postprocessed/<prompt>/<other>/<frame>.png, the finished
              drawing (default: water, the repainted frames; needs --prompt, the
              run's name).
--force replaces an existing version; that is for local previews, never for a
version that was published (a frozen version is refused). The new pyramid is
built beside the old one and swapped in when complete, so a viewer that is
open never sees half a version, and a build that fails changes nothing. A
browser may still hold the replaced tiles in its cache: reload without the
cache, or have the page add map.json's "build_id" to the tile address
(pixelmedia.tiles).

The build stops, and writes nothing, when a frame is missing, is not a frame_px
square, cannot be decoded (still being written) or changes while the pyramid
is cut (a render still running).

The map is always built as a union, also for one area: map pixel (0, 0) is the
corner of the union's frame lattice, and map.json has `areas`,
`lattice_origin_px`, the lon/lat -> pixel fit and the boundary in map pixels.
--areas defaults to PM_AREA (default media_borough) and --name to "media" for
that area.

One map from several areas drawn as regions (they must share a projection
origin and camera; pixelmedia.regions):
  .venv/bin/python scripts/16_build_tiles.py --areas media_borough,<next area> --name media \
      --prompt <run> --version v2 [--with-photo] [--dry-run]
Where two areas have a frame at the same cell the FIRST listed wins, except
cells a later region run re-repainted in its water_band/ folder
(pixelmedia.regions.cell_sources). Frames are read one PNG per cell and joined
by pyvips without loading the whole map into memory. --dry-run reports the
union, the fit, the credits and what is missing, and writes nothing.

Credits in map.json come from data/raw/MANIFEST.json: the distinct `credit`
values of the manifest entries that belong to the map's areas, plus one fixed
line for the project this code comes from. --credit-only / --credit-skip
narrow the entries with shell patterns (e.g. --credit-skip '*_wetlands*').

A drawn map says how it was drawn: map.json "drawing" is copied from the
records the drawing run left in output/<area>/joint/<run>/ (result.json,
call.json: steps, speed-up add-on, style file or none, seed, prompt), and the
about page prints it. Where a run left no record the page says that the method
was not recorded. The records written so far do not name the image model:
--model "<its name>" adds it (a record that names another one is not
contradicted: the cut is refused). --note "test drawing, plain model, no style
file" is a remark the pages show beside their title and the label carries in
brackets.

--root builds somewhere else (frames from <root>/output/<area>/..., tiles to
<root>/output/<name>/tiles/<version>/): tests and trials use it so nothing
lands in the repository's output/.
"""

import argparse
import json
import os
from pathlib import Path

from pixelmedia import tiles
from pixelmedia.projection import DEFAULT_AREA, REPO_ROOT
# Other scripts and tests load this file as a module for these three
# (36_build_occlusion.py joins the mask frames with union_layer)
from pixelmedia.regions import cell_sources  # noqa: F401
from pixelmedia.tiles import union_layer, union_mask  # noqa: F401


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--areas", help="comma-separated areas, merged into one map (first wins); "
                                    "default: PM_AREA, else " + DEFAULT_AREA)
    ap.add_argument("--name", help=f"the map's name (output/<name>/tiles/<version>/); default "
                                   f"{tiles.DEFAULT_MAP!r} for {DEFAULT_AREA}")
    ap.add_argument("--version", help="the version's folder name (default: r1 for --stage render, v0-synthetic "
                                      "for --stage synthetic, else v1; v1, v2, ... are for finished maps only)")
    ap.add_argument("--stage", default="water",
                    help="render (preview of the 3D render), synthetic (test pattern) or a folder of "
                         "postprocessed/<prompt>/ (default: water)")
    ap.add_argument("--prompt", default="", help="the drawing run's name (folder under postprocessed/); "
                                                 "needed for drawn stages")
    ap.add_argument("--label", help="the viewer title (default: the areas' labels)")
    ap.add_argument("--note", help="a remark on this cut, at most 80 characters, that the pages show beside their "
                                   "title (e.g. 'test drawing, plain model, no style file')")
    ap.add_argument("--model", help="drawn stages: the image model's name, where the run's own record does not name it")
    ap.add_argument("--with-photo", action="store_true",
                    help="also cut the render as a second, aligned layer (photo.dzi)")
    ap.add_argument("--quality", type=int, help="lossy WebP at this quality (1-100) instead of lossless")
    ap.add_argument("--overlap", type=int, default=0,
                    help="pixels each tile repeats of its neighbours (default 0, as the tools that read tiles "
                         "expect; 1 lets OpenSeadragon's canvas drawer, used on iPhones and iPads, draw tiles "
                         "at their true size)")
    ap.add_argument("--dry-run", action="store_true", help="report the union, fit and credits; write nothing")
    ap.add_argument("--force", action="store_true",
                    help="replace this version if it exists (local previews only; never a published version)")
    ap.add_argument("--credit-only", action="append", metavar="PATTERN",
                    help="credit only manifest entries matching this shell pattern (repeatable)")
    ap.add_argument("--credit-skip", action="append", metavar="PATTERN",
                    help="leave out manifest entries matching this shell pattern (repeatable)")
    ap.add_argument("--root", type=Path, default=REPO_ROOT,
                    help="the folder that holds output/ (frames in, tiles out); default: the repository")
    ap.add_argument("--config-dir", type=Path, default=REPO_ROOT / "config", help="where <area>.json configs are")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "raw" / "MANIFEST.json",
                    help="the raw-data manifest the credits are read from")
    args = ap.parse_args(argv)

    names = [a.strip() for a in (args.areas or os.environ.get("PM_AREA") or DEFAULT_AREA).split(",") if a.strip()]
    name = args.name or (tiles.DEFAULT_MAP if names == [DEFAULT_AREA] else None)
    if not name:
        ap.error("--name is needed (the map's name) for areas other than " + DEFAULT_AREA)
    if args.stage not in tiles.PREVIEW_STAGES and not args.prompt:
        ap.error(f"--stage {args.stage} is a drawn stage and needs --prompt (the run's name); for a first look "
                 "at the 3D render use --stage render")
    if args.stage == tiles.RENDER_STAGE and args.with_photo:
        ap.error("--stage render already shows the render; --with-photo adds nothing")
    if args.stage in tiles.PREVIEW_STAGES and args.model:
        ap.error(f"--model names the image model of a drawing; --stage {args.stage} is not drawn by one")
    if args.quality is not None and not 1 <= args.quality <= 100:
        ap.error("--quality is 1 to 100")
    if not 0 <= args.overlap <= 8:
        ap.error("--overlap is 0 to 8")
    missing = [n for n in names if not (args.config_dir / f"{n}.json").exists()]
    if missing:
        ap.error(f"no config for {missing} in {args.config_dir}")
    cfgs = [json.loads((args.config_dir / f"{n}.json").read_text()) for n in names]
    known = sorted(p.stem for p in args.config_dir.glob("*.json"))
    if not args.manifest.exists():
        raise SystemExit(f"{args.manifest} is missing: the map's data credits are read from it")
    manifest = json.loads(args.manifest.read_text())

    version = args.version or tiles.DEFAULT_VERSION.get(args.stage, tiles.DEFAULT_VERSION[None])
    tiles.build_map(cfgs, name, version, stage=args.stage, prompt=args.prompt, root=args.root,
                    label=args.label, manifest=manifest, known_areas=known, credit_only=args.credit_only,
                    credit_skip=args.credit_skip, with_photo=args.with_photo, quality=args.quality,
                    overlap=args.overlap, dry_run=args.dry_run, force=args.force, note=args.note, model=args.model)


if __name__ == "__main__":
    main()
