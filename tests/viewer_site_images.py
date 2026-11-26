"""The viewer's icon and link-preview images, as neutral placeholders.

Pixel Philly's were crops of its map (City Hall's tower, the Center City
skyline). Media's map is not drawn yet, so until its own crops can be cut
(scripts/34_site_images.py) these files hold a generated picture of nothing
in particular: one isometric block, and the project's name set in a bitmap
font defined here. No photograph, no map data, no font file: every pixel
comes from this module, so there is nothing to license.

    .venv/bin/python tests/viewer_site_images.py --write    # (re)writes the three files in viewer/

tests/test_viewer.py checks that the files in viewer/ are still these.

  viewer/favicon.ico           16, 32 and 48 px, transparent around the block
  viewer/apple-touch-icon.png  180 px, on the map's background colour
  viewer/og-image.jpg          1200 x 630, the size link previews use
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw

VIEWER = Path(__file__).resolve().parents[1] / "viewer"

BACKGROUND = (204, 214, 227)   # the viewer's backdrop, #ccd6e3 (map.json "background")
GRID = (190, 202, 218)         # faint isometric grid on the preview card
OUTLINE = (36, 52, 84)
ROOF = (232, 226, 210)
WALL_LIT = (176, 104, 80)      # brick, the side facing the light
WALL_SHADE = (128, 70, 56)
WINDOW = (240, 222, 170)
INK = (24, 32, 48)
MUTED = (72, 84, 108)

# A 5 x 7 bitmap font, capitals and the little punctuation the card needs.
# Each glyph is seven rows of five cells; "#" is ink.
FONT = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"),
    "J": ("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    " ": (".....",) * 7,
    ",": (".....", ".....", ".....", ".....", ".....", "..#..", ".#..."),
    ".": (".....", ".....", ".....", ".....", ".....", ".....", "..#.."),
    "-": (".....", ".....", ".....", ".###.", ".....", ".....", "....."),
}


def text_width(text: str, scale: int) -> int:
    return (6 * len(text) - 1) * scale


def draw_text(draw: ImageDraw.ImageDraw, xy, text: str, scale: int, fill) -> None:
    """`text` in the bitmap font, each cell `scale` px, top-left at `xy`. A
    character the font lacks raises: a silent gap would misspell the name."""
    x0, y0 = xy
    for i, ch in enumerate(text):
        for row, line in enumerate(FONT[ch]):
            for col, cell in enumerate(line):
                if cell == "#":
                    x, y = x0 + (6 * i + col) * scale, y0 + row * scale
                    draw.rectangle([x, y, x + scale - 1, y + scale - 1], fill=fill)


def block(cells: int = 16) -> Image.Image:
    """One isometric block on a `cells` x `cells` transparent canvas, drawn
    without anti-aliasing so it stays pixel art when scaled up by whole
    numbers: a pale roof, a lit wall on the left and a shaded wall on the
    right, each wall with one window when there is room."""
    img = Image.new("RGBA", (cells, cells), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = cells - 1
    mid = c / 2
    top, rise, wall = 0.06 * c, 0.24 * c, 0.42 * c   # the roof's top corner, half its height, the wall's height
    apex, left, right, front = (mid, top), (0, top + rise), (c, top + rise), (mid, top + 2 * rise)
    down = lambda p: (p[0], p[1] + wall)  # noqa: E731
    d.polygon([left, front, down(front), down(left)], fill=WALL_LIT + (255,))
    d.polygon([front, right, down(right), down(front)], fill=WALL_SHADE + (255,))
    d.polygon([apex, right, front, left], fill=ROOF + (255,))
    d.line([left, apex, right, down(right), down(front), down(left), left], fill=OUTLINE + (255,), width=1)
    d.line([left, front, right], fill=OUTLINE + (255,), width=1)
    d.line([front, down(front)], fill=OUTLINE + (255,), width=1)
    if cells >= 32:
        # A window in the middle of each wall, skewed with it
        for x0, x1, slope in ((0.18, 0.34, 1), (0.66, 0.82, -1)):
            xa, xb = x0 * c, x1 * c
            ya = top + rise + (rise / mid) * (xa if slope > 0 else c - xa)
            yb = top + rise + (rise / mid) * (xb if slope > 0 else c - xb)
            d.polygon([(xa, ya + 0.12 * c), (xb, yb + 0.12 * c), (xb, yb + 0.26 * c), (xa, ya + 0.26 * c)],
                      fill=WINDOW + (255,), outline=OUTLINE + (255,))
    return img


def favicon_frames() -> list[Image.Image]:
    """16, 32 and 48 px, all from the 16 px drawing so they are one picture."""
    base = block(16)
    return [base.resize((s, s), Image.NEAREST) for s in (16, 32, 48)]


def touch_icon() -> Image.Image:
    """180 px, opaque (a phone fills a transparent icon with black)."""
    img = Image.new("RGB", (180, 180), BACKGROUND)
    art = block(36).resize((144, 144), Image.NEAREST)
    img.paste(art, (18, 18), art)
    return img


def social_card() -> Image.Image:
    """1200 x 630: the block and the project's name on the map's backdrop."""
    w, h = 1200, 630
    img = Image.new("RGB", (w, h), BACKGROUND)
    d = ImageDraw.Draw(img)
    # A faint isometric grid: lines at the two diagonals of a 2:1 rhombus
    for k in range(-h * 2, w + h * 2, 80):
        d.line([(k, 0), (k + 2 * h, h)], fill=GRID, width=2)
        d.line([(k, 0), (k - 2 * h, h)], fill=GRID, width=2)
    art = block(48).resize((336, 336), Image.NEAREST)
    img.paste(art, (72, 138), art)
    title, sub1, sub2 = "PIXEL MEDIA", "AN ISOMETRIC PIXEL-ART MAP", "OF MEDIA BOROUGH, PENNSYLVANIA"
    x = 470
    draw_text(d, (x, 214), title, 10, INK)
    draw_text(d, (x, 318), sub1, 3, MUTED)
    draw_text(d, (x, 352), sub2, 3, MUTED)
    assert x + max(text_width(title, 10), text_width(sub1, 3), text_width(sub2, 3)) < w - 40
    return img


def encoded() -> dict[str, bytes]:
    """{file name: bytes} for the three files."""
    out = {}
    buf = io.BytesIO()
    frames = favicon_frames()
    frames[-1].save(buf, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)], append_images=frames[:-1])
    out["favicon.ico"] = buf.getvalue()
    buf = io.BytesIO()
    touch_icon().save(buf, format="PNG", optimize=True)
    out["apple-touch-icon.png"] = buf.getvalue()
    buf = io.BytesIO()
    social_card().save(buf, format="JPEG", quality=90, optimize=True, progressive=True)
    out["og-image.jpg"] = buf.getvalue()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="write the files into viewer/")
    ap.add_argument("--out", type=Path, default=VIEWER, help="write somewhere else (to look at them first)")
    args = ap.parse_args()
    files = encoded()
    for name, data in files.items():
        if args.write or args.out != VIEWER:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / name).write_bytes(data)
        print(f"{name}: {len(data) / 1024:.1f} KB" + ("" if args.write or args.out != VIEWER else "  (not written; pass --write)"))


if __name__ == "__main__":
    main()
