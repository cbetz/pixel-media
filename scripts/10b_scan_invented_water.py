"""Dry run: find water the drawing model invented on land, write nothing in output/.

Scans each area's finished frames (output/<area>/postprocessed/<prompt>/water/,
else the redraws) with the same rules 10_repaint_water.py --invented-water fix
uses (pixelmedia.invented_water), and writes, to --out only:
  blobs.json        every blob: area, frame(s), bbox in mosaic px, exemption, kind
  contact_sheet.png the --top largest flagged blobs: drawing | render | blob outline
  exempted_sheet.png the --top largest blobs exempted as wetland or missing roof (to check both directions)
  settings.json     the color band and least area the scan looked with

With --hue, --sat, --value (lo,hi) or --min-area the finder looks with another
band or least area, for this run only (pixelmedia.invented_water.scan_settings):
the repaint keeps the parent's. That is for a report on a model whose water
lies outside the band (Media's plain model: a teal pool at hue 184, pools at
S 0.9, a pale one at V 0.98, and blue toy cars come with them), every hit to
be looked at before anything is repaired by it.

Usage: uv run python scripts/10b_scan_invented_water.py --areas south_lidar,atlas_cityhall_fac \\
           --prompt qwen_joint_light8 --out /tmp/scan
       uv run python scripts/10b_scan_invented_water.py --areas media_borough --prompt <run> --out /tmp/wide \\
           --hue 178,215 --value 0.44,0.92 --min-area 150 --top 60
"""

import argparse
import importlib.util
import json

from shapely.ops import unary_union
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pixelmedia import invented_water as iw
from pixelmedia.projection import REPO_ROOT, area_dir, area_setup, load_config

spec = importlib.util.spec_from_file_location("repaint", REPO_ROOT / "scripts" / "10_repaint_water.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


RENDERS = ["renders"]


def renders_dir(cfg, name):
    d = area_dir(cfg, name)
    return d if d.exists() else area_dir(cfg, "renders")


def sheet(blobs, path):
    """Contact sheet: per blob, drawing | render | drawing with the blob outlined."""
    tiles = []
    for b in blobs:
        cfg = load_config(b["area"])
        _, _, frames = area_setup(cfg)
        size = cfg["camera"]["frame_px"]
        x0, y0, x1, y1 = b["bbox"]
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        half = max(80, (max(x1 - x0, y1 - y0) // 2) + 60)
        gx, gy = cx - half, cy - half
        src = REPO_ROOT / b["source"]
        # Region runs draw only their new frames: a blob beside the known
        # band must not ask for a band frame this area has no drawing of
        drawn = [f for f in frames if (src / f"{f.name}.png").exists()]
        d = rp.FrameReader(src, drawn, size).region(gx, gy, 2 * half, 2 * half)
        r = rp.FrameReader(renders_dir(cfg, RENDERS[0]), frames, size).region(gx, gy, 2 * half, 2 * half)
        outline = Image.fromarray(d).copy()
        ImageDraw.Draw(outline).rectangle([x0 - gx, y0 - gy, x1 - gx, y1 - gy], outline=(255, 0, 255), width=3)
        row = Image.new("RGB", (3 * 260 + 20, 286), "white")
        for i, im in enumerate((Image.fromarray(d), Image.fromarray(r), outline)):
            row.paste(im.resize((260, 260)), (i * 270, 0))
        label = f"{b['area']} {','.join(b['frames'][:3])} {b['area_px']} px bbox {b['bbox']}"
        if b.get("kind") == iw.PAVING_CAST:
            label += f" ({b['kind']})"  # repair takes the cast out and leaves the paving
        if b["exempt"]:
            label += f" EXEMPT: {b['exempt']}"
        ImageDraw.Draw(row).text((4, 266), label, fill=(0, 0, 0))
        tiles.append(row)
    if not tiles:
        return
    cols = 2
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * tiles[0].width + 20, rows * tiles[0].height), "white")
    for i, t in enumerate(tiles):
        img.paste(t, ((i % cols) * (tiles[0].width + 20), (i // cols) * tiles[0].height))
    img.save(path)


def band_of(args):
    """The bands given on the command line, as scan_settings takes them:
    {"h": (lo, hi), ...} with only the keys given, None when none is."""
    band = {}
    for key, text in (("h", args.hue), ("s", args.sat), ("v", args.value)):
        if text:
            try:
                lo, hi = (float(v) for v in text.split(","))
            except ValueError:  # one number, three, or a word
                lo = hi = float("nan")
            if not lo < hi:
                raise SystemExit(f"a band is lo,hi with lo below hi, not {text!r}")
            band[key] = (lo, hi)
    return band or None


def scan_area(name, args):
    """Every blob of one area, as the repaint's own scan finds it."""
    cfg = load_config(name)
    frame, cam, frames = area_setup(cfg)
    size = cfg["camera"]["frame_px"]
    post = area_dir(cfg, "postprocessed", args.prompt, "water")
    # --from-redraws: the drawings as the model made them, before the
    # repaint and its invented-water fix (what the fix repaired)
    src = post if post.exists() and not args.from_redraws else area_dir(cfg, "redraws", args.prompt)
    done = [f for f in frames if (src / f"{f.name}.png").exists()]
    x_origin = min(f.x0 - f.col * size for f in frames)
    y_origin = min(f.y0 - f.row * size for f in frames)
    water_geom, pools, wetlands = rp.invented_water_context(cfg, frame, cam, x_origin, y_origin)
    blobs, _ = rp.scan_invented_water(
        cfg, done, size, rp.FrameReader(src, done, size), rp.FrameReader(renders_dir(cfg, args.renders), frames, size),
        rp.FrameReader(area_dir(cfg, "masks"), frames, size, "L"), water_geom, pools, wetlands,
        holds=rp.load_holds(cfg), courtyards_geom=rp.courtyard_geometry(cfg, frame, cam, x_origin, y_origin),
        protect_geom=unary_union([rp.protect_for(cfg, frame, cam, x_origin, y_origin),
                                  rp.bridges_for(cfg, frame, cam, x_origin, y_origin)]))
    flagged = [b for b in blobs if not b["exempt"]]
    reasons = {}
    for b in blobs:
        if b["exempt"]:
            reasons[b["exempt"]] = reasons.get(b["exempt"], 0) + 1
    casts = sum(b.get("kind") == iw.PAVING_CAST for b in flagged)
    print(f"{name}: {len(done)} frames from {src.relative_to(REPO_ROOT)}; {len(flagged)} flagged blobs "
          f"({sum(b['area_px'] for b in flagged):,} px{f'; {casts} of them a {iw.PAVING_CAST}' if casts else ''}); "
          f"exempt {reasons or '-'}; pools {len(pools)}; "
          f"wetland polygons {'yes' if not wetlands.is_empty else 'none'}", flush=True)
    return [{"area": name, "source": str(src.relative_to(REPO_ROOT)), **b} for b in blobs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", required=True)
    ap.add_argument("--prompt", default="qwen_joint_light8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--renders", default="renders",
                    help="renders folder the drawings were made from (e.g. renders_v1 after a re-render), "
                    "used when it exists, else renders")
    ap.add_argument("--sheet-reasons", default="NWI wetland,roof-like (building missing)",
                    help="also draw a sheet of blobs exempted for these reasons (to check the exemptions)")
    ap.add_argument("--from-redraws", action="store_true",
                    help="scan output/<area>/redraws/<prompt>/ (before repaint and fix) even when postprocessed exists")
    ap.add_argument("--hue", help="look with another hue band, degrees lo,hi (the repaint's: 185,215)")
    ap.add_argument("--sat", help="look with another saturation band, lo,hi (the repaint's: 0.18,0.60)")
    ap.add_argument("--value", help="look with another value band, lo,hi (the repaint's: 0.44,0.85)")
    ap.add_argument("--min-area", type=int, help="look for blobs from this many px (the repaint's: 400)")
    args = ap.parse_args()
    RENDERS[0] = args.renders
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allblobs = []
    with iw.scan_settings(band=band_of(args), min_area=args.min_area):
        settings = {"band": {k: list(v) for k, v in iw.WATER_BAND.items()}, "min_area_px": iw.MIN_AREA_PX}
        for name in [a.strip() for a in args.areas.split(",")]:
            allblobs += scan_area(name, args)
    (out / "settings.json").write_text(json.dumps({**settings, "prompt": args.prompt, "areas": args.areas,
                                                   "from_redraws": args.from_redraws}, indent=1) + "\n")
    if band_of(args) or args.min_area:
        print(f"looked with hue {settings['band']['h']}, saturation {settings['band']['s']}, value "
              f"{settings['band']['v']}, blobs from {settings['min_area_px']} px (the repaint keeps its own)")
    (out / "blobs.json").write_text(json.dumps(allblobs, indent=1))
    top = sorted([b for b in allblobs if not b["exempt"]], key=lambda b: -b["area_px"])[:args.top]
    sheet(top, out / "contact_sheet.png")
    reasons = {r.strip() for r in args.sheet_reasons.split(",") if r.strip()}
    sheet(sorted([b for b in allblobs if b["exempt"] in reasons], key=lambda b: -b["area_px"])[:args.top],
          out / "exempted_sheet.png")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
