"""Build the building-occlusion pyramid the live transit layer uses to hide
vehicles behind buildings (viewer/transit.js).

Every frame was also rendered in "mask" mode (scripts/06_render.py --mode
mask): buildings white, everything else black, with the map's own camera.
Vehicles run at street level, so wherever a building pixel covers the spot a
vehicle is on, that building is in front of it: the viewer draws the
vehicles, then erases them wherever this mask is white.

--version names the cut the pyramid is for. Its map.json says which areas
the map was cut from; their mask frames are joined on the same lattice in
the same order (first listed wins), and the canvas is checked against
map.json, so a mask pixel lines up with the map pixel it describes. The
masks come from the 3D scene, not from a drawing: they fit a cut as long as
its frames were rendered from the scene the masks were rendered from.

Output: output/media/overlays/<version>/ (the version as map.json names it)
  occlusion.json, occlusion.dzi and occlusion_files/<level>/<col>_<row>.png:
  1-bit PNG, 512 px tiles, every tile of the top KEEP_LEVELS levels (also the
  all-black ones over cells no frame covers, so no request for a tile fails).
  Below those levels vehicles are a few pixels long and aren't hidden.
The cut's own tiles are not touched. A second run replaces the pyramid and
gives the same bytes.

Usage: .venv/bin/python scripts/36_build_occlusion.py --version t2-inside [--dry-run]
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import pyvips

from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT
from pixelmedia.tiles import union_layer

KEEP_LEVELS = 3  # full, 1/2 and 1/4 resolution
PARTS = ("occlusion_files", "occlusion.dzi", "occlusion.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True,
                    help="the cut the pyramid is for (a folder of output/media/tiles/)")
    ap.add_argument("--dry-run", action="store_true", help="check the lattice and the mask frames; write nothing")
    ap.add_argument("--root", type=Path, default=REPO_ROOT,
                    help="the folder that holds output/ (map.json and mask frames in, pyramid out); "
                         "default: the repository")
    args = ap.parse_args(argv)

    try:
        meta = tr.read_map(args.version, args.root)
        u, size = tr.map_lattice(meta)
    except ValueError as e:
        raise SystemExit(str(e))
    width, height = meta["width"], meta["height"]

    def mask_path(area, frame):
        return args.root / "output" / area / "masks" / f"{frame.name}.png"

    cells = sorted(u["cells"].values(), key=lambda af: (af[0], af[1].name))
    missing = [(a, f.name) for a, f in cells if not mask_path(a, f).exists()]
    print(f"map version {meta['version']}: {width:,} x {height:,} px, {len(cells)} cells; masks missing: {len(missing)}")
    if missing:
        raise SystemExit(f"missing masks, e.g. {missing[:3]}; render them with 06_render.py --mode mask")
    # A frame of another size would be padded by the join and put every mask after it out of place
    wrong = []
    for a, f in cells:
        im = pyvips.Image.new_from_file(str(mask_path(a, f)))
        if (im.width, im.height) != (size, size):
            wrong.append((a, f.name))
    if wrong:
        raise SystemExit(f"mask frames that are not {size} x {size} px, e.g. {wrong[:3]}")
    if args.dry_run:
        return

    t0 = time.time()
    out = args.root / "output" / "media" / "overlays" / meta["version"]
    work = out / ".occlusion-work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    # Mask frames are antialiased on their edges; 50% is the boundary the
    # alignment check uses too. Cells no area provides stay black (no building).
    img = union_layer(u, size, mask_path).extract_band(0)
    binary = (img > 127).ifthenelse(255, 0).cast("uchar")
    strip = {"keep": "none"} if pyvips.at_least_libvips(8, 15) else {"strip": True}
    binary.dzsave(str(work / "occlusion"), tile_size=512, overlap=0, layout="dz",
                  suffix=".png[bitdepth=1,compression=9]", **strip)
    # libvips's own note of when and with what it ran: nothing reads it, and with it no two runs would agree
    (work / "occlusion_files" / "vips-properties.xml").unlink(missing_ok=True)
    levels = sorted(int(p.name) for p in (work / "occlusion_files").iterdir() if p.name.isdigit())
    top = levels[-1]
    for lv in levels:
        if lv <= top - KEEP_LEVELS:
            shutil.rmtree(work / "occlusion_files" / str(lv))
    files = list((work / "occlusion_files").rglob("*.png"))
    masks = hashlib.sha256()
    for a, f in cells:
        masks.update(f"{a}/{f.name} {hashlib.sha256(mask_path(a, f).read_bytes()).hexdigest()}\n".encode())
    info = {"map_version": meta["version"], "dzi": "occlusion.dzi",
            "levels": list(range(top - KEEP_LEVELS + 1, top + 1)),
            "tile_size": 512, "width": width, "height": height,
            "meaning": "white = a building is drawn here; vehicles under white are hidden",
            "source": "output/<area>/masks/<frame>.png (06_render.py --mode mask) of the areas the map's map.json "
                      "names, joined on its lattice",
            # Which mask frames these tiles are: render the scene again and this no longer matches them
            "masks": {"count": len(cells), "sha256": masks.hexdigest()}}
    (work / "occlusion.json").write_text(json.dumps(info, indent=1) + "\n")
    # The description last: it is what the viewer asks for first, so it is never there without its tiles
    for name in PARTS:
        old = out / name
        if old.is_dir():
            shutil.rmtree(old)
        else:
            old.unlink(missing_ok=True)
        (work / name).replace(old)
    work.rmdir()
    print(f"occlusion: levels {info['levels']}, {len(files)} tiles, "
          f"{sum(f.stat().st_size for f in (out / 'occlusion_files').rglob('*.png')) / 1e3:.0f} kB in {out} "
          f"({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
