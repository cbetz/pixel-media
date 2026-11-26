"""Cut a site's favicon, touch icon and link-preview image from a cut of the map.

No drawing and no GPU: every image is a crop of the finished Deep Zoom tiles
(<root>/output/<area>/tiles/<version>/map_files), so the icons show the map
itself, not a separate logo. The repository's viewer/ keeps its generated
placeholders (tests/viewer_site_images.py, held by a test); this script writes
to the folder it is told and refuses viewer/. scripts/45_build_site.py calls
images() for the folder it assembles.

Where the crops are. Each crop is centred on one point of the map, given as
lon/lat of the ground point (turned into map pixels by the cut's OWN map.json
"fit", the same fit the viewer's address search uses, so a point keeps its
place on a later cut of another lattice) or directly in map pixels:

- Link preview (og-image.jpg, 1200 x 630, the size chat and social sites use
  for large link cards): the county courthouse and the blocks of State Street
  east of it, at 1 map px per image px. At that scale every pixel of the
  drawing is a pixel of the card; at 2 map px the same card shows twice as
  much of the centre and the outlines turn soft. Chosen by eye from the two,
  Nov. 26, 2026.
- Favicon (favicon.ico, 16/32/48 px): the white cupola east of the centre, 48
  map px across. A street scene turns to mush at 16 px; a pale tower on green
  is the one shape that still reads.
- Touch icon (apple-touch-icon.png, 180 px): the building under that cupola,
  at 1 map px per px.

The images carry pixels only: no EXIF, no XMP, no text chunk, no colour
profile (Pillow writes none unless handed one, and the tiles hold none).

Usage:
  .venv/bin/python scripts/34_site_images.py --version v1 --out <folder>
  .venv/bin/python scripts/34_site_images.py --version v1 --out <folder> --social-px 3230,2760 --social-scale 2
  .venv/bin/python scripts/34_site_images.py --version v1 --out <folder> --social-lonlat=-75.3914,39.9189
      (with the equals sign: a value that begins with a minus sign is otherwise taken for an option)
  .venv/bin/python scripts/34_site_images.py --version v1 --root <where output/ lies> --out <folder>
Writes <folder>/og-image.jpg, <folder>/favicon.ico and <folder>/apple-touch-icon.png.
"""

import argparse
import io
import json
import math
from pathlib import Path

from PIL import Image

from pixelmedia.projection import REPO_ROOT
from pixelmedia.viewer_geo import lonlat_to_px

# The three files, by the names the pages link (viewer/index.html, viewer/about.html)
NAMES = ("og-image.jpg", "favicon.ico", "apple-touch-icon.png")
SOCIAL_SIZE = (1200, 630)
FAVICON_SIZES = (16, 32, 48)
TOUCH_SIZE = 180

# This map's crops (see the module docstring). lonlat: the ground point at the
# crop's centre. scale: map px per image px, a whole number. span: map px
# across, for the icon, which is cut once and shrunk to each of its sizes.
SOCIAL = {"lonlat": (-75.391374, 39.918901), "scale": 1}
# What that card shows, in words, for a reader who cannot see it (the pages' og:image:alt, written
# by scripts/45_build_site.py). It belongs to the crop: a card aimed elsewhere needs other words.
SOCIAL_ALT = ("Pixel Media: the Delaware County courthouse and the blocks around State Street in Media Borough, "
              "Pennsylvania, drawn as isometric pixel art.")
FAVICON = {"lonlat": (-75.388683, 39.916583), "span": 48}
TOUCH = {"lonlat": (-75.388850, 39.916480), "scale": 1}


class Cut:
    """One cut of the map, read from its folder: map.json and the tiles of
    its finest level. Tiles are read as the Deep Zoom layout stores them, so
    a cut made with --overlap 1 is read as rightly as one made with 0."""

    def __init__(self, tiles_dir):
        self.dir = Path(tiles_dir)
        if not (self.dir / "map.json").is_file():
            raise SystemExit(f"{self.dir / 'map.json'} is missing: there is no such cut")
        self.meta = json.loads((self.dir / "map.json").read_text())
        self.width, self.height = int(self.meta["width"]), int(self.meta["height"])
        self.tile = int(self.meta.get("tile_size", 512))
        self.overlap = int(self.meta.get("overlap", 0))
        self.background = tuple(int(self.meta["background"][i:i + 2], 16) for i in (1, 3, 5))
        stem = Path(self.meta.get("layers", {}).get("illustration") or self.meta["dzi"]).stem
        # Deep Zoom: the finest level is the one whose longer side fits 2 ** level
        self.files = self.dir / f"{stem}_files" / str(math.ceil(math.log2(max(self.width, self.height))))
        if not self.files.is_dir():
            raise SystemExit(f"{self.files} is missing: the cut has no full-resolution tiles")

    def px(self, lon, lat):
        """Map pixel of a lon/lat ground point, by this cut's own fit, to the whole pixel."""
        fit = self.meta.get("fit")
        if not isinstance(fit, dict):
            raise SystemExit(f"{self.dir / 'map.json'} has no lon/lat fit: give the crops in map pixels")
        x, y = lonlat_to_px(fit, lon, lat)
        return round(float(x)), round(float(y))

    def region(self, x0, y0, width, height):
        """Map pixels [x0, x0 + width) x [y0, y0 + height) at full resolution;
        the map's background colour where the box leaves the map."""
        out = Image.new("RGB", (width, height), self.background)
        t, o = self.tile, self.overlap
        for ty in range(max(0, y0 // t), min((self.height - 1) // t, (y0 + height - 1) // t) + 1):
            for tx in range(max(0, x0 // t), min((self.width - 1) // t, (x0 + width - 1) // t) + 1):
                f = self.files / f"{tx}_{ty}.webp"
                if not f.exists():
                    raise SystemExit(f"{f} is missing: the cut is not whole")
                # A tile starts `overlap` pixels early on every side that has a neighbour
                with Image.open(f) as im:
                    out.paste(im.convert("RGB"), (tx * t - (o if tx else 0) - x0, ty * t - (o if ty else 0) - y0))
        return out

    def window(self, cx, cy, scale, width, height):
        """The width x height view centred on map pixel (cx, cy) at `scale`
        map px per image px (a whole number): pixel for pixel at 1, a box
        average above it, which keeps flat colours flat."""
        scale = int(scale)
        if scale < 1:
            raise SystemExit("a crop's scale is a whole number of map px per image px, 1 or more")
        box = self.region(round(cx - width * scale / 2), round(cy - height * scale / 2), width * scale, height * scale)
        return box if scale == 1 else box.reduce(scale)


def centre(cut, crop):
    """A crop's centre in map pixels: its "px" as given, else its "lonlat" through the cut's fit."""
    if crop.get("px") is not None:
        return int(crop["px"][0]), int(crop["px"][1])
    return cut.px(*crop["lonlat"])


def on_map(cut, crop, half_w, half_h, what):
    """The crop's centre, refused unless the whole crop lies on the map: a
    card half made of background is a crop aimed at another map."""
    cx, cy = centre(cut, crop)
    if not (half_w <= cx <= cut.width - half_w and half_h <= cy <= cut.height - half_h):
        raise SystemExit(f"the {what} crop, centred on map px ({cx}, {cy}), does not lie inside the "
                         f"{cut.width} x {cut.height} px map: aim it with --{what}-px or --{what}-lonlat")
    return cx, cy


def pictures(cut, social=None, favicon=None, touch=None):
    """(the card, the icon's frames at 16, 32 and 48 px, the touch icon) as
    images, for a look before anything is encoded."""
    social, favicon, touch = social or SOCIAL, favicon or FAVICON, touch or TOUCH
    w, h = SOCIAL_SIZE
    s = int(social.get("scale", 1))
    card = cut.window(*on_map(cut, social, w * s / 2, h * s / 2, "social"), s, w, h)
    span = int(favicon.get("span", FAVICON["span"]))
    cx, cy = on_map(cut, favicon, span / 2, span / 2, "icon")
    base = cut.region(round(cx - span / 2), round(cy - span / 2), span, span)
    # Every size from the one crop, so the three are one picture: as it is where the sizes agree, a box
    # average where the crop is larger, whole pixels where it is smaller
    frames = [base if size == span else base.resize((size, size), Image.BOX if span > size else Image.NEAREST)
              for size in FAVICON_SIZES]
    s = int(touch.get("scale", 1))
    icon = cut.window(*on_map(cut, touch, TOUCH_SIZE * s / 2, TOUCH_SIZE * s / 2, "touch"), s, TOUCH_SIZE, TOUCH_SIZE)
    return card, frames, icon


def images(tiles_dir, social=None, favicon=None, touch=None) -> dict:
    """{file name: bytes} of the three site images cut from the cut in
    `tiles_dir`. The same cut and the same crops give the same bytes."""
    card, frames, icon = pictures(Cut(tiles_dir), social, favicon, touch)
    out = {}
    buf = io.BytesIO()
    card.save(buf, format="JPEG", quality=90, optimize=True, progressive=True)
    out["og-image.jpg"] = buf.getvalue()
    buf = io.BytesIO()
    rgba = [f.convert("RGBA") for f in frames]
    rgba[-1].save(buf, format="ICO", sizes=[(s, s) for s in FAVICON_SIZES], append_images=rgba[:-1])
    out["favicon.ico"] = buf.getvalue()
    buf = io.BytesIO()
    icon.save(buf, format="PNG", optimize=True)
    out["apple-touch-icon.png"] = buf.getvalue()
    return out


def _pair(text, kind):
    try:
        a, b = (kind(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not two numbers with a comma between them")
    return a, b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--area", default="media", help="the map's name (output/<area>/tiles/<version>/)")
    ap.add_argument("--version", required=True, help="the cut to crop, e.g. v1")
    ap.add_argument("--root", type=Path, default=REPO_ROOT,
                    help="the folder that holds output/; default: the repository")
    ap.add_argument("--out", type=Path, required=True,
                    help="the folder the three images are written to (never the repository's viewer/)")
    for name, default in (("social", SOCIAL), ("icon", FAVICON), ("touch", TOUCH)):
        ap.add_argument(f"--{name}-px", type=lambda t: _pair(t, int), metavar="X,Y",
                        help=f"centre of the {name} crop in map pixels")
        ap.add_argument(f"--{name}-lonlat", type=lambda t: _pair(t, float), metavar="LON,LAT",
                        help=f"centre of the {name} crop as a ground point (default {default['lonlat'][0]},"
                             f"{default['lonlat'][1]}), through the cut's own fit")
    ap.add_argument("--social-scale", type=int, default=SOCIAL["scale"], help="map px per image px of the card")
    ap.add_argument("--icon-span", type=int, default=FAVICON["span"], help="map px across the icon's crop")
    ap.add_argument("--touch-scale", type=int, default=TOUCH["scale"], help="map px per image px of the touch icon")
    args = ap.parse_args(argv)

    out = args.out.resolve()
    if out == (REPO_ROOT / "viewer").resolve():
        raise SystemExit("viewer/ keeps the generated placeholders (a test holds them); a site's images are "
                         "written elsewhere, and scripts/45_build_site.py puts them into the folder it assembles")

    def crop(name, default, **more):
        px, lonlat = getattr(args, f"{name}_px"), getattr(args, f"{name}_lonlat")
        if px and lonlat:
            ap.error(f"--{name}-px and --{name}-lonlat both name the {name} crop's centre: give one")
        return {**({"px": px} if px else {"lonlat": lonlat or default["lonlat"]}), **more}

    files = images(args.root / "output" / args.area / "tiles" / args.version,
                   crop("social", SOCIAL, scale=args.social_scale), crop("icon", FAVICON, span=args.icon_span),
                   crop("touch", TOUCH, scale=args.touch_scale))
    out.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        (out / name).write_bytes(files[name])
        print(f"{out / name}  {len(files[name]) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
