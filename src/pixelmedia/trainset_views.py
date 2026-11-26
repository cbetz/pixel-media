"""The views of a training set (scripts/13_build_trainset.py): which views an
area has, what a teacher picture must pass to become a target, and what the
eye should look at before a pair is taught.

Views. A pair is a render (the control) and the teacher's redraw of it (the
target). Three kinds, placed in mosaic px (column * frame, row * frame):
  lattice  the area's frames as rendered
  shift    frame-sized views every half frame, starting a quarter frame in,
           so that none coincides with a frame and every street is seen in
           several framings
  zoom     the four quarters of each frame, rendered at twice the detail
A view is planned only where every lattice cell it touches holds a drawn
frame: an area cut along a boundary (Media: 28 frames on a 10 x 7 lattice)
has empty cells, and a view on or over one would be rendered, sent and paid
for (152 of them on Media's lattice). A view that touches a held-out frame
is not in the set either: it is never sent to the teacher. For an area
whose lattice is full and whose held-out frames are its last columns (the
parent's Old City: columns 4 and 5) this is the plan the script always made.

QA. Two rules (judge):
  "flat"  the parent's: within 2 px of the render (registration) and a flat
          share of at least 0.30.
  "copy"  within 2 px of the render; not a copy of the render (qa.copied_share
          at most 0.20: a wood the teacher left as rendered was at 0.56, the
          same wood redrawn at 0.067); the answer at the frame's own size; a
          picture that cannot be read fails. For an area whose renders are
          flatter than 0.30 already (Media: 0.325 to 0.491), where the flat
          share cannot tell a redraw from a copy.

Flags (pair_flags) fail nothing. They are measures of render against target
that point at misreadings neither rule sees, for the contact sheets
(contact_sheets): pavement drawn green, pale things drawn dark and small
things lost (pixelmedia.rim_gate's measures, used on one pair), earth or red
ground drawn green (a ball field's dirt infield, a clay court: here, because
no measure of rim_gate looks at ground that is neither gray nor pale), and
water drawn against water told.

The limits of the flags come from ten pilot pictures of Media (Nov. 25,
2026): they say where to look first, and nothing about a pair they do not
name.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import browser_render, qa
from .projection import REPO_ROOT

LATTICE, SHIFT, ZOOM = "lattice", "shift", "zoom"
KINDS = (LATTICE, SHIFT, ZOOM)


# --------------------------------------------------------------------------- the plan

@dataclass(frozen=True)
class View:
    """One view: its id, kind and square in mosaic px (span is 1,024 for a
    view at the render's scale, 512 for a quarter drawn at twice the detail)."""
    id: str
    kind: str
    gx: int
    gy: int
    span: int

    def as_tuple(self):
        return (self.id, self.kind, self.gx, self.gy, self.span)


@dataclass(frozen=True)
class Plan:
    views: tuple  # the set: every cell drawn, none held out
    held_out: tuple  # on drawn cells, but touching a held-out frame: never sent
    off_lattice: tuple  # on or over a cell without a frame: never rendered
    held_out_frames: tuple

    def counts(self, which="views") -> dict:
        views = getattr(self, which)
        return {**{k: sum(1 for v in views if v.kind == k) for k in KINDS}, "total": len(views)}


def cells_touched(gx: int, gy: int, span: int, size: int) -> set:
    """The lattice cells (col, row) a square of mosaic px lies on."""
    return {(c, r) for c in range(gx // size, (gx + span - 1) // size + 1)
            for r in range(gy // size, (gy + span - 1) // size + 1)}


def plan(frames, size: int, held_out=()) -> Plan:
    """Every view of an area's lattice, sorted into the set, the held-out
    views and the views that would lie on or over an empty cell.

    frames: the area's drawn frames (projection.Frame: .col, .row, .name);
    held_out: names of frames kept out of the set. ValueError for a name
    that is no frame of the area. Order within each list: the lattice
    frames, the shifted views row by row, the quarters frame by frame."""
    drawn = {(f.col, f.row): f.name for f in frames}
    unknown = sorted(set(held_out) - set(drawn.values()))
    if unknown:
        raise ValueError(f"not frames of the area: {', '.join(unknown)}")
    held = {cell for cell, name in drawn.items() if name in set(held_out)}
    cols = max(c for c, _ in drawn) + 1
    rows = max(r for _, r in drawn) + 1
    half = size // 2
    every = [View(f"lattice_{f.name}", LATTICE, f.col * size, f.row * size, size) for f in frames]
    for gy in range(half // 2, rows * size - size + 1, half):
        for gx in range(half // 2, cols * size - size + 1, half):
            every.append(View(f"shift_{gx:05d}_{gy:05d}", SHIFT, gx, gy, size))
    for f in frames:
        for qy in (0, 1):
            for qx in (0, 1):
                every.append(View(f"zoom_{f.name}_q{qx}{qy}", ZOOM, f.col * size + qx * half,
                                  f.row * size + qy * half, half))
    views, held_views, off = [], [], []
    for v in every:
        cells = cells_touched(v.gx, v.gy, v.span, size)
        if not cells <= set(drawn):
            off.append(v)
        elif cells & held:
            held_views.append(v)
        else:
            views.append(v)
    return Plan(tuple(views), tuple(held_views), tuple(off), tuple(n for n in drawn.values() if n in set(held_out)))


def frustum(gx: int, gy: int, span: int, x_origin: int, y_origin: int, mpp: float) -> dict:
    """The orthographic frustum of a view in view-space metres, as
    projection.Frame.frustum gives a frame's (x_origin, y_origin: screen px
    of mosaic px (0, 0), regions.mosaic_origin)."""
    sx, sy = x_origin + gx, y_origin + gy
    return {"left": sx * mpp, "right": (sx + span) * mpp, "top": -sy * mpp, "bottom": -(sy + span) * mpp}


# --------------------------------------------------------------------------- rendering a view

def web_path_served(path, root=None) -> bool:
    """Does the renderer's web server hand out this file? Only the
    renderer's page (render/) and the scene's files (data/processed/): the
    page asks for nothing else (index.html, render.js, three.js, the scene
    and its ground texture), and the folder it is served from is the whole
    repository, key file included."""
    root = Path(REPO_ROOT if root is None else root).resolve()
    path = Path(path).resolve()
    return any(base in path.parents for base in (root / "render", root / "data" / "processed"))


class _SceneFilesOnly(browser_render._QuietHandler):
    def send_head(self):
        if not web_path_served(self.translate_path(self.path), self.directory):
            self.send_error(404, "not served")
            return None
        return super().send_head()


class ViewRenderer(browser_render.Renderer):
    """browser_render.Renderer (headless Chromium on the area's scene; its
    .view(frustum, mode) draws any view of the same camera), with its web
    server on 127.0.0.1 narrowed to the files the page needs
    (web_path_served). Reads render/ and data/processed/; writes nothing."""

    def __enter__(self):
        real = browser_render._QuietHandler
        browser_render._QuietHandler = _SceneFilesOnly  # the class the server is built with, read when it starts
        try:
            return super().__enter__()
        finally:
            browser_render._QuietHandler = real


# --------------------------------------------------------------------------- QA of a target

QA_FLAT, QA_COPY = "flat", "copy"
MAX_SHIFT = 2  # px, both rules
MIN_FLAT = 0.30  # the parent's rule
MAX_COPIED = 0.20  # the copy rule: v5's wood 0.067, v4's copied wood 0.56


def open_picture(path):
    """(picture as RGB, None), or (None, why it cannot be read)."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.convert("RGB"), None
    except Exception as exc:  # a missing file, a file cut short, no picture at all
        return None, f"cannot be read ({type(exc).__name__}: {' '.join(str(exc).split())[:120]})"


def judge(render, target, rule: str, returned=None) -> dict:
    """The verdict of `rule` on a target: {"ok", "reason" (None when ok),
    "registration_shift", "flat_share", and under the copy rule
    "copied_share"}.

    render, target: PIL pictures; target may be None with `returned` a
    string saying why it could not be read (open_picture). returned: the
    size the teacher's answer came at when it was not the frame's own
    (gemini.redraw resizes such an answer; under the copy rule it fails,
    because a resized picture no longer lines up pixel for pixel)."""
    if rule not in (QA_FLAT, QA_COPY):
        raise ValueError(f"the QA rule is {QA_FLAT!r} or {QA_COPY!r}, not {rule!r}")
    out = {"ok": False, "reason": None, "registration_shift": None, "flat_share": None}
    if target is None:
        out["reason"] = str(returned or "cannot be read")
        return out
    if rule == QA_COPY and returned:
        out["reason"] = f"the answer came at {returned[0]} x {returned[1]} px, not {render.size[0]} x {render.size[1]}"
        return out
    if target.size != render.size:  # under either rule: a target of another size than its control is no pair
        out["reason"] = f"is {target.size[0]} x {target.size[1]} px, not {render.size[0]} x {render.size[1]}"
        return out
    shift = qa.registration_shift(render, target)
    out["registration_shift"] = [int(shift[0]), int(shift[1])]
    out["flat_share"] = round(qa.flat_share(np.asarray(target)), 3)
    off = max(abs(s) for s in shift) > MAX_SHIFT
    if rule == QA_FLAT:
        if off:
            out["reason"] = f"shift {tuple(shift)}"
        elif out["flat_share"] < MIN_FLAT:
            out["reason"] = f"flat {out['flat_share']} < {MIN_FLAT}"
    else:
        out["copied_share"] = round(qa.copied_share(np.asarray(render), np.asarray(target), shift), 4)
        if off:
            out["reason"] = f"shift {tuple(shift)}"
        elif out["copied_share"] > MAX_COPIED:
            out["reason"] = f"copied {out['copied_share']} > {MAX_COPIED}"
    out["ok"] = out["reason"] is None
    return out


# --------------------------------------------------------------------------- flags for the eye

PATCH_BLOCK_PX = 16
# Where a measure becomes a flag. From the ten pilot pictures (see the module's note): pavement drawn green was
# 0 to 5.1 % with no patch over one block; pale drawn dark 1.2 to 4.7 % (rim_gate's limit is 4.5 %); small things
# kept 50 to 68 % on streets and 19 to 23 % on a car park (the prompt asks for cars to be left out, so this one
# says "look", never "wrong"); the lost infield and clay courts of frame_06_03 are patches of 14 to 28 blocks,
# and the largest patch of a frame that kept them is 6
FLAG_LIMITS = {
    "pavement_drawn_green": 0.04, "pavement_drawn_green_px": 2000, "pavement_patch_blocks": 4,
    "pale_drawn_dark": 0.045, "pale_px": 3000,
    "small_things_kept": 0.30, "small_things": 20,
    "warm_patch_blocks": 8,
    "water_elsewhere_blocks": 2, "water_told_px": 200, "water_drawn_in_told": 0.5,
}
# The render's earth and red tones: hue from red through orange to tan, some colour, neither deep shade nor glare
WARM_HUE = (335.0, 55.0)
WARM_SATURATION = 0.12
WARM_LUMA = (50.0, 225.0)
# A green of the drawing: lawn and tree greens (hue 70 to 170 degrees, saturation from 0.18)
DRAWN_GREEN_HUE = (70.0, 170.0)
DRAWN_GREEN_SATURATION = 0.18
WATER_NEAR_PX = 8  # water drawn this near to told or shown water is that water's edge


def patches(mask, block: int = PATCH_BLOCK_PX, share: float = 0.5) -> list:
    """The connected areas of a pixel mask, by block: [(blocks, [x0, y0, x1,
    y1])], largest first. A block counts when at least `share` of its pixels
    are set; blocks that touch, corners included, are one area."""
    mask = np.asarray(mask, bool)
    rows, cols = mask.shape[0] // block, mask.shape[1] // block
    cells = mask[: rows * block, : cols * block].reshape(rows, block, cols, block).mean((1, 3)) >= share
    seen = np.zeros_like(cells)
    out = []
    for r0, c0 in zip(*np.nonzero(cells)):
        if seen[r0, c0]:
            continue
        stack, part = [(int(r0), int(c0))], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            part.append((r, c))
            for rr in range(max(r - 1, 0), min(r + 2, rows)):
                for cc in range(max(c - 1, 0), min(c + 2, cols)):
                    if cells[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        stack.append((rr, cc))
        rs, cs = [p[0] for p in part], [p[1] for p in part]
        out.append((len(part), [min(cs) * block, min(rs) * block, (max(cs) + 1) * block, (max(rs) + 1) * block]))
    return sorted(out, key=lambda p: (-p[0], p[1]))


def warm_ground_drawn_green(render, target):
    """(warm, green): the render's earth and red tones (bare earth, clay, a
    tan path, brick paving), and those of them the target paints green."""
    from . import invented_water, rim_gate

    hue, saturation, _ = invented_water._hsv(np.asarray(render)[..., :3])
    luma = rim_gate.tones(render)[0]
    warm = (((hue >= WARM_HUE[0]) | (hue <= WARM_HUE[1])) & (saturation >= WARM_SATURATION)
            & (luma > WARM_LUMA[0]) & (luma < WARM_LUMA[1]))
    hue_t, saturation_t, _ = invented_water._hsv(np.asarray(target)[..., :3])
    green = (hue_t >= DRAWN_GREEN_HUE[0]) & (hue_t <= DRAWN_GREEN_HUE[1]) & (saturation_t >= DRAWN_GREEN_SATURATION)
    return warm, warm & green


def _box(b) -> str:
    return f"({b[0]}, {b[1]}, {b[2]}, {b[3]})"


def pair_flags(render, target, told_share=None, told_mask=None) -> dict:
    """{"measures": {...}, "flags": [sentence, ...]} for one pair: what the
    eye should look at. Fails nothing.

    render, target: RGB pictures of one size (a multiple of 16 px).
    told_share: the water share the prompt's sentence was built from;
    told_mask: where that water lies in the view (bool, the picture's size).
    Boxes are (x0, y0, x1, y1) in the picture's px."""
    from . import invented_water, rim_gate, waterpaint

    r, t = np.asarray(render)[..., :3], np.asarray(target)[..., :3]
    if r.shape != t.shape:
        raise ValueError(f"render {r.shape} and target {t.shape} differ in size")
    lim = FLAG_LIMITS
    measures, flags = {}, []

    gray, green = rim_gate.lawn_on_pavement(r, t)
    share = float(green.sum() / gray.sum()) if gray.any() else None
    found = patches(green)
    measures["pavement_drawn_green"] = None if share is None else round(share, 4)
    if share is not None and ((share > lim["pavement_drawn_green"] and green.sum() >= lim["pavement_drawn_green_px"])
                              or (found and found[0][0] >= lim["pavement_patch_blocks"])):
        where = f", largest patch at {_box(found[0][1])}" if found else ""
        flags.append(f"pavement drawn green: {100 * share:.1f} % of the render's neutral gray{where}")

    pale, dark = rim_gate.pale_drawn_dark(r, t)
    share = float(dark.sum() / pale.sum()) if pale.any() else None
    measures["pale_drawn_dark"] = None if share is None else round(share, 4)
    if share is not None and share > lim["pale_drawn_dark"] and pale.sum() >= lim["pale_px"]:
        found = patches(dark)
        where = f", largest patch at {_box(found[0][1])}" if found else ""
        flags.append(f"pale drawn dark: {100 * share:.1f} % of the render's pale roofs and concrete{where}")

    things = rim_gate.small_things(r, t)
    kept = sum(1 for _, _, k in things if k) / len(things) if things else None
    measures["small_things"] = len(things)
    measures["small_things_kept"] = None if kept is None else round(kept, 3)
    if kept is not None and len(things) >= lim["small_things"] and kept < lim["small_things_kept"]:
        flags.append(f"small things lost: {100 * kept:.0f} % of {len(things)} small things on pavement are still "
                     "drawn (the prompt leaves out cars; look for other things gone)")

    warm, turned = warm_ground_drawn_green(r, t)
    found = patches(turned)
    measures["warm_ground_drawn_green"] = round(float(turned.sum() / warm.sum()), 4) if warm.any() else None
    measures["warm_ground_patches"] = [[n, b] for n, b in found[:3]]
    big = [(n, b) for n, b in found if n >= lim["warm_patch_blocks"]]
    if big:
        flags.append("earth or red ground drawn green (a dirt infield, a clay court, a path): "
                     + "; ".join(f"{n * PATCH_BLOCK_PX ** 2:,} px at {_box(b)}" for n, b in big[:3]))

    water_r, water_t = invented_water.water_like(r), invented_water.water_like(t)
    measures["water_told"] = None if told_share is None else round(float(told_share), 5)
    measures["water_shown"] = round(float(water_r.mean()), 5)
    measures["water_drawn"] = round(float(water_t.mean()), 5)
    known = waterpaint.spread(water_r, WATER_NEAR_PX)
    if told_mask is not None:
        told_mask = np.asarray(told_mask, bool)
        known |= waterpaint.spread(told_mask, WATER_NEAR_PX)
        if told_mask.sum() >= lim["water_told_px"]:
            inside = float(water_t[told_mask].mean())
            measures["water_drawn_in_told"] = round(inside, 3)
            if inside < lim["water_drawn_in_told"]:
                flags.append(f"told water not drawn as water: {100 * float(told_mask.mean()):.2f} % of the view is "
                             f"told as water, and {100 * inside:.0f} % of that place is in a water colour")
    found = patches(water_t & ~known)
    measures["water_elsewhere_patches"] = [[n, b] for n, b in found[:3]]
    big = [(n, b) for n, b in found if n >= lim["water_elsewhere_blocks"]]
    if big:
        flags.append("water colour drawn where no water is told or shown: "
                     + "; ".join(f"{n * PATCH_BLOCK_PX ** 2:,} px at {_box(b)}" for n, b in big[:3]))

    measures["still_render"] = round(float(rim_gate.still_render(r, t).mean()), 4)
    return {"measures": measures, "flags": flags}


# --------------------------------------------------------------------------- contact sheets

SHEET_TILE_PX = 512
SHEET_PAIRS_A_ROW = 2
SHEET_ROWS = 3
SHEET_LINES = 6  # lines of flags under a pair; more are cut with a count
_INK, _PAPER, _FLAG_INK = (20, 20, 20), (245, 245, 242), (150, 30, 20)


def _font(px: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=px)
    except Exception:  # a Pillow without the scalable default font
        return ImageFont.load_default()


def _wrap(draw, text: str, font, width: int) -> list:
    words, lines, line = text.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if line and draw.textlength(trial, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def contact_sheets(pairs, out_dir, tile: int = SHEET_TILE_PX, per_row: int = SHEET_PAIRS_A_ROW,
                   rows: int = SHEET_ROWS) -> list:
    """Sheets of render | target, side by side, `per_row` pairs a row and
    `rows` rows a sheet, with each pair's head line above it and its flags
    under it. Returns the files written (sheet_00.jpg, ...), in `out_dir`.

    pairs: [{"id", "control": path, "target": path, "head": str, "flags":
    [str, ...]}], in the order to show them: the caller puts the
    most-flagged first. A picture that cannot be read leaves its place
    empty with the reason in it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    head_font, flag_font = _font(17), _font(15)
    gap, head_h, line_h = 16, 26, 19
    cell_w = 2 * tile + gap
    cell_h = head_h + tile + SHEET_LINES * line_h + gap
    per_sheet = per_row * rows
    written = []
    for s in range(0, len(pairs), per_sheet):
        chunk = pairs[s: s + per_sheet]
        sheet = Image.new("RGB", (gap + per_row * cell_w, gap + -(-len(chunk) // per_row) * cell_h), _PAPER)
        d = ImageDraw.Draw(sheet)
        for i, pair in enumerate(chunk):
            x, y = gap + (i % per_row) * cell_w, gap + (i // per_row) * cell_h
            d.text((x, y), pair.get("head") or pair["id"], fill=_INK, font=head_font)
            for k, key in enumerate(("control", "target")):
                im, why = open_picture(pair[key])
                if im is None:
                    d.text((x + k * tile + 8, y + head_h + 8), f"{key} {why}", fill=_FLAG_INK, font=flag_font)
                else:
                    sheet.paste(im.resize((tile, tile), Image.LANCZOS), (x + k * tile, y + head_h))
            lines = []
            for flag in pair.get("flags") or []:
                lines += _wrap(d, "! " + flag, flag_font, 2 * tile - 8)
            if not lines:
                lines = ["no flags"]
            if len(lines) > SHEET_LINES:
                more = len(lines) - SHEET_LINES + 1
                lines = lines[: SHEET_LINES - 1] + [f"... and {more} more lines (manifest.jsonl)"]
            for k, line in enumerate(lines):
                d.text((x, y + head_h + tile + 4 + k * line_h), line,
                       fill=_FLAG_INK if pair.get("flags") else _INK, font=flag_font)
        path = out_dir / f"sheet_{s // per_sheet:02d}.jpg"
        sheet.save(path, quality=88)
        written.append(path)
    return written
