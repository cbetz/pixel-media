"""Download the land cover for the area: where the tree canopy, lawns,
pavement and open water are, at 1 m.

Source: U.S. EPA EnviroAtlas, High-Resolution (1 Meter) Land Cover,
Pennsylvania 2022 (mapped by the University of Vermont Spatial Analysis
Laboratory from leaf-on 2022 NAIP imagery and LiDAR), the Delaware County
file. U.S. public domain; credit "Land cover: U.S. EPA EnviroAtlas (2022)".

The county file (45 MB) sits inside a 3.9 GB zip of 98 counties. Only the
zip's directory and that one entry are downloaded, with HTTP range requests
(pixelmedia.landcover explains how); the entry is found by name in the
directory, not by a byte offset written down here.

Writes, and records in data/raw/MANIFEST.json:
- data/raw/cache/landcover/dela_42045_landcover_2022.tif: the county file,
  checked against the zip directory's size and CRC-32. Kept, so cutting the
  clip again for another extent needs no download.
- data/raw/<area>_landcover.tif: the clip over the fetch extent plus 100 m.
  Same projection (ESRI:102039, Albers on NAD83), same 1 m grid, same class
  codes (1 water, 3 tree canopy, 4 scrub/shrub, 5 low vegetation, 6 barren,
  7 structures, 8 other impervious, 9 roads, 10-12 canopy over structures,
  other impervious, roads; 15 no data).

Then prints the class shares (the clip, the ground the frames see, the
borough) and writes a north-up picture for checking by eye to
output/<area>/audit/landcover.png. The picture is redrawn on every run;
the raw files are written once.

scripts/04_fetch_water.py reads the clip, so this runs first.

Usage: PM_AREA=media_borough .venv/bin/python scripts/04s_fetch_landcover.py
"""

from pixelmedia import landcover
from pixelmedia.projection import CITY_LIMITS, area_dir, city_polygon, load_config, render_ground_polygon


def report(cfg: dict, lc) -> list:
    """Print each class's share of the clip, of the ground the frames see
    and of the borough. Returns the outlines for the picture."""
    ground = render_ground_polygon(cfg)
    regions = [("clip", None), ("frames' ground", ground)]
    outlines = [("ground the frames see", ground, (255, 214, 10), 3)]
    if CITY_LIMITS.exists():
        borough = city_polygon()
        regions.append(("borough", borough))
        # First in the list: the picture's legend gives the shares inside it
        outlines.insert(0, ("borough line", borough, (255, 255, 255), 5))
    counts = [landcover.class_counts(lc, region) for _, region in regions]
    part = [landcover.shares(c, lc.nodata) for c in counts]
    print(f"{'class':<42}" + "".join(f"{name:>16}" for name, _ in regions))
    for code, name in landcover.CLASSES.items():
        print(f"{code:>2} {name:<39}" + "".join(f"{100 * p.get(code, 0.0):>15.2f}%" for p in part))
    print(f"{'   all tree canopy (3, 10, 11, 12)':<42}"
          + "".join(f"{100 * sum(p.get(c, 0.0) for c in landcover.CANOPY):>15.2f}%" for p in part))
    nodata = landcover.NODATA if lc.nodata is None else lc.nodata
    print(f"{'   cells (1 m2 each)':<42}" + "".join(f"{sum(c.values()):>16,}" for c in counts))
    print(f"{'   of them without data':<42}" + "".join(f"{c.get(nodata, 0):>16,}" for c in counts))
    return outlines


def main():
    cfg = load_config()
    lc = landcover.read(landcover.fetch(cfg))
    outlines = report(cfg, lc)
    picture = area_dir(cfg, "audit", "landcover.png")
    picture.parent.mkdir(parents=True, exist_ok=True)
    landcover.quicklook(cfg, outlines=outlines, lc=lc).save(picture, optimize=True)
    print(f"wrote {picture}")


if __name__ == "__main__":
    main()
