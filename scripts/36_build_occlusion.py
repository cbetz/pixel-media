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

Under a bridge (pixelmedia.decks). A road bridge over a track is no building:
a train passes under its deck, a bus drives on it. Where the mapped data has
a track under a street's bridge, the drawn roadway there is read from the
cut's own tiles and written into the mask tiles it falls on as a second
colour (blue: those few tiles are 2-bit PNGs with three colours), and
occlusion.json names the place and the kinds of vehicle that pass under it
("under"). The page erases those kinds there and no other; a page that knows
white only draws as before. No file is added. The build stops when the
picture does not show what the data says (no roadway over the track, or one
that runs out along it), when the mapped data is not all there (a file of
data/raw missing: that is not a town without a bridge), and when the masks
it would replace cover a place that it does not cover again, whatever the
reason: a page with the new masks would draw trains across that roadway
again. A cut without tiles on disk, or whose map.json has no fit, gets no
cover, and the script says so; --no-under leaves the covers out on purpose.
A track on a bridge of its own over a road is listed and nothing is covered:
no route of the timetable runs under one on this map, and the day one does
its vehicles would be drawn over the track's bridge, not hidden.

The stamp. A site sends the mask tiles to be kept for a day, and their names
do not change when they do. occlusion.json, which the page asks the server
about every time, carries a stamp of every tile written with it, of the
tiles' own bytes as they are served, the decks painted in
(pixelmedia.transit.stamp), and the page asks for each tile as
occlusion_files/<level>/<col>_<row>.png?v=<stamp>: a browser that has an
earlier build's tiles asks for these the first time it reads this
occlusion.json. The site's assembly refuses tiles that do not hash to it
(scripts/45_build_site.py).

Usage: .venv/bin/python scripts/36_build_occlusion.py --version t2-inside [--dry-run] [--no-under]
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import pyvips

from pixelmedia import decks
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT, load_config
from pixelmedia.tiles import union_layer

KEEP_LEVELS = 3  # full, 1/2 and 1/4 resolution
PARTS = ("occlusion_files", "occlusion.dzi", "occlusion.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True,
                    help="the cut the pyramid is for (a folder of output/media/tiles/)")
    ap.add_argument("--dry-run", action="store_true", help="check the lattice and the mask frames; write nothing")
    ap.add_argument("--no-under", action="store_true",
                    help="leave out the covers of bridges a track passes under (pixelmedia.decks), also those "
                         "the masks being replaced hold")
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
    # Where a track passes under a street's bridge: the drawn roadway there, from the cut's own tiles
    covers, tiles = [], args.root / "output" / "media" / "tiles" / args.version
    out = args.root / "output" / "media" / "overlays" / meta["version"]
    try:  # what the masks being replaced cover: a build that covered less would lose it without a word
        before = json.loads((out / "occlusion.json").read_text())["under"]["places"]
    except (OSError, ValueError, KeyError, TypeError):
        before = []
    if args.no_under:
        print("under: left out (--no-under)")
    elif "fit" not in meta or decks.picture_tiles(tiles, meta) is None:
        print("under: no deck is covered (the cut's map.json has no fit, or its tiles are not on disk to read the "
              "roadway from)")
    else:
        try:
            cfgs = [load_config(a["area"]) for a in meta["areas"]]
            covers = decks.covers(meta, tiles, cfgs)
            on_top = [t for cfg in cfgs for t in decks.places(cfg)["on_top"]]
        except ValueError as e:
            raise SystemExit(f"under: {e}")
        for c in covers:
            print(f"under: {c['name'] or 'a bridge'} (ways {', '.join(str(w) for w in c['ways'])}): {c['px']:,} px of "
                  f"roadway in map px x {c['box'][0]}..{c['box'][2]}, y {c['box'][1]}..{c['box'][3]}, hides "
                  f"{', '.join(c['kinds'])}; under it "
                  + ", ".join(f"{t['px']} px of track way {t['way']}" for t in c["tracks"]))
        for t in on_top:
            print(f"under: track way {t['way']} is on a bridge of its own over {', '.join(t['over']) or 'no road'}: "
                  "nothing is covered there")
        if not covers:
            print("under: no track passes under a street's bridge by the mapped data")
    lost = decks.lost(before, covers)
    if lost and not args.no_under:
        raise SystemExit("under: the masks being replaced cover "
                         + "; ".join(f"{decks.said(p)} in map px x {p['box'][0]}..{p['box'][2]}, "
                                     f"y {p['box'][1]}..{p['box'][3]}" for p in lost)
                         + ", and this build does not: with its masks the page would draw the vehicles that pass "
                           "under across the roadway again. Nothing is written. Is a file of data/raw new or "
                           "changed, or are the cut's tiles gone? (--no-under builds without covers on purpose.)")
    for p in lost:
        print(f"under: {decks.said(p)}, which the masks being replaced cover, is covered no longer")
    if args.dry_run:
        return

    t0 = time.time()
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
    if covers:
        painted = decks.paint(work / "occlusion_files", info["levels"], info["tile_size"], covers)
        info["under"] = {
            "meaning": "blue (0, 0, 255) in a mask tile = a deck is drawn here over a path; only vehicles of the "
                       "place's kinds, which pass under it, are hidden there",
            "places": [{"name": c["name"], "ways": c["ways"], "kinds": c["kinds"], "box": c["box"], "px": c["px"]}
                       for c in covers],
            "tiles": painted,
            "source": "the cut's own tiles: the roadway drawn at each street bridge the mapped data puts over a "
                      "track (pixelmedia.decks)"}
    # Of the tiles as they are written (the decks are painted by now), by their names beside this file
    info["stamp"] = tr.stamp({f.relative_to(work).as_posix(): f for f in files})
    info["stamp_about"] = ("Of every tile under occlusion_files/ written with this file, by their bytes: the page "
                           "asks for each as occlusion_files/<level>/<col>_<row>.png?v=<stamp>.")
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
    if covers:
        print(f"under: written into {len(info['under']['tiles'])} mask tiles: {', '.join(info['under']['tiles'])}")
    print(f"occlusion: levels {info['levels']}, {len(files)} tiles, "
          f"{sum(f.stat().st_size for f in (out / 'occlusion_files').rglob('*.png')) / 1e3:.0f} kB in {out} "
          f"({time.time() - t0:.1f} s)")
    print(f"stamp of the {len(files)} mask tiles (occlusion.json \"stamp\"): {info['stamp']}")


if __name__ == "__main__":
    main()
