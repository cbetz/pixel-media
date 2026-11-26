"""Delete raw LiDAR tiles that no area needs any more. DRY RUN by default.

After scripts/05_build_scene.py has gridded an area, its cached grid
(data/processed/<area>_lidar_grid.npz, with the class-1 "struct" grid) is
all a rebuild reads, so the raw tiles can go: .laz files of 60-100 MB each
for Media's 2024 collection (1.3 GB for the borough), .las files of up to
1.7 GB each for Philadelphia's. A tile is deleted only when EVERY config
that lists it (data/raw/lidar/<area>_tiles.txt) reads the LiDAR
(lidar_tiles.uses_lidar: shapes, trees, a photo step or the water) and has
a grid the build will go on using: one that records what it was made from
and is still the grid of today's config, tile list and gridding code
(pixelmedia.lidar.grid_status: keyed and current). Tiles are kept when they
are in no list, when a listing area has no config, isn't a LiDAR config, has
no valid grid, has a grid made before grids recorded what they were made
from (it cannot be judged) or one that is no longer current (the build
refuses it and grids again, from the tiles), and when a LiDAR config that
hasn't fetched yet (no list, no grid: a new region) will need them by its
collection's tile index. Rules and tests: src/pixelmedia/lidar_tiles.py,
tests/test_lidar_prune.py.

A grid can only be made again from the tiles. A grid that is keyed today
stops being current with the next edit of the gridding code
(pixelmedia.lidar.grid_las and what it calls), and the build then asks for
the tiles: prune when that code has settled, not before.

--apply names the areas whose tiles may go: a tile is deleted only when
every area that lists it was named. Each deleted tile is marked in
data/raw/MANIFEST.json (path, bytes, deleted_at, the re-download URL, the
grids that replaced it). To get a tile back, delete the area's grid and run
04c_fetch_lidar.py, or download the URL.

Writes output/lidar_prune.json (the full plan: every tile, why it's kept).

Usage:
  uv run python scripts/04m_prune_lidar.py                        # dry run: what would be freed
  uv run python scripts/04m_prune_lidar.py --apply media_borough  # delete that area's tiles
"""

import argparse
import json
from collections import Counter

from pixelmedia.lidar_tiles import (apply_prune, collection, collection_of, grid_valid, is_tile, plan_prune,
                                    read_tile_lists, tiles_in_index, uses_lidar)
from pixelmedia.projection import REPO_ROOT
from pixelmedia.sources import MANIFEST, RAW

LIDAR = RAW / "lidar"
PROCESSED = REPO_ROOT / "data" / "processed"


def load_configs() -> dict:
    out = {}
    for p in sorted((REPO_ROOT / "config").glob("*.json")):
        cfg = json.loads(p.read_text())
        if isinstance(cfg, dict) and "bbox_wgs84" in cfg and "name" in cfg:
            out[cfg["name"]] = cfg
    return out


def extra_needs(configs: dict) -> dict:
    """Tiles each LiDAR config without a tile list (not fetched yet) will
    need, from its collection's tile index (04c downloads it).

    An area can only need tiles of its own collection, so a config whose
    collection has no tile on disk has nothing here to protect and is left
    out; the index is asked for only when it could change the answer."""
    lists = read_tile_lists(LIDAR)
    todo = {a: c for a, c in configs.items() if uses_lidar(c) and a not in lists
            and not grid_valid(PROCESSED / f"{a}_lidar_grid.npz")}
    on_disk = {collection_of(p.name) for p in LIDAR.iterdir() if p.is_file() and is_tile(p)} if LIDAR.is_dir() \
        else set()
    todo = {a: c for a, c in todo.items() if collection(c) in on_disk}
    missing = sorted({collection(c).index_shp for c in todo.values()
                      if not (LIDAR / "index" / collection(c).index_shp).exists()})
    if missing:
        raise SystemExit(f"tile index missing ({', '.join(str(LIDAR / 'index' / m) for m in missing)}): can't tell "
                         f"which tiles {', '.join(sorted(todo))} will need. Run 04c_fetch_lidar.py for any area "
                         "of that collection first.")
    return {a: tiles_in_index(c, LIDAR / "index") for a, c in todo.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", nargs="+", metavar="AREA",
                    help="delete the tiles of these areas (default: dry run). A tile goes only when every area "
                         "that lists it is named")
    args = ap.parse_args()

    configs = load_configs()
    if args.apply:
        lists = read_tile_lists(LIDAR)
        unknown = [a for a in args.apply if a not in configs or a not in lists]
        if unknown:
            raise SystemExit(f"--apply {' '.join(unknown)}: not an area with a config and a LiDAR tile list "
                             f"(those are: {', '.join(sorted(a for a in lists if a in configs)) or 'none'})")
    needs = extra_needs(configs)
    plan = plan_prune(LIDAR, PROCESSED, configs, needs)
    result = apply_prune(plan, LIDAR, MANIFEST, dry_run=not args.apply, areas=args.apply, configs=configs)

    on_disk = sum(p["bytes"] for p in plan)
    keep = [p for p in plan if not p["delete"]]
    reasons = Counter()
    by_area = Counter()
    for p in keep:
        for b in p["blockers"]:
            reasons[b["reason"]] += 1
            by_area[(b["area"], b["reason"])] += 1
    print(f"{len(plan)} LiDAR tiles on disk, {on_disk / 1e9:.1f} GB")
    print(f"{'DRY RUN: would delete' if not args.apply else 'deleted'} "
          f"{len(result['would_delete'] if not args.apply else result['deleted'])} tiles, "
          f"{(result['would_free_bytes'] if not args.apply else result['freed_bytes']) / 1e9:.1f} GB")
    if result["skipped"]:
        print(f"skipped (grid changed since planning): {', '.join(result['skipped'])}")
    if result["not_named"]:
        others = sorted({a for p in plan if p["tile"] in result["not_named"] for a in p["areas"]} - set(args.apply))
        print(f"{len(result['not_named'])} tile(s) not deleted: an area that lists them was not named "
              f"({', '.join(others)})")
    print(f"kept {len(keep)} tiles, {sum(p['bytes'] for p in keep) / 1e9:.1f} GB; blockers (a tile can have several):")
    for (area, reason), n in sorted(by_area.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        print(f"  {n:4d} tiles  {area or '-'}: {reason}")
    if needs:
        print("not fetched yet (tiles kept for them): "
              + ", ".join(f"{a} {len(t)} tiles ({sum(1 for x in t if (LIDAR / x).exists())} on disk)"
                          for a, t in sorted(needs.items())))
    out = REPO_ROOT / "output" / "lidar_prune.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"result": result, "on_disk_bytes": on_disk, "reasons": dict(reasons),
                               "extra_needs": needs, "plan": plan}, indent=1) + "\n")
    print(f"-> {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
