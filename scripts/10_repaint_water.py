"""Repaint open water in the stitched AI redraws with one consistent style.

Gemini picks its own river color in every frame (blue, brown, olive, tan),
which leaves the Delaware as a patchwork, and it sometimes invents objects on
open water. tiny.london fixed the same problems with a water check against
OpenStreetMap and a local repair. This does the deterministic equivalent on
the whole mosaic; the rules and style are in src/pixelmedia/waterpaint.py.

It then clears everything where the city has no aerial imagery (the New
Jersey side of the river on the downtown map) to the viewer's background
color. The scene is flat grey there, and the model invents content on
featureless input; see src/pixelmedia/nodata.py.

Writes output/<area>/postprocessed/<prompt>/water/<frame>.png, mosaic.png
and report.json (including the render's water color model, which
13_build_trainset.py reuses for training targets).

Two ways through, chosen by frame_by_frame(cfg):
- frame by frame (main_tiled), for a scene built in render tiles and for an
  area clipped to the city line (Media): each frame with a halo of its
  neighbors, mapped water bodies besides the river (the fetched water file,
  golf hazards, and the bodies the scene build wrote to
  data/processed/<area>_water_bodies.geojson), nothing held whole. With
  "repaint_river": false in the config the river's own polygons are left
  out (a creek under trees) and only the bodies are repainted. With
  "water_paint" (the build paints its confirmed water into the ground
  photo) every pixel of a body in the painted colours is water, and the
  invented-water pass takes painted water in the render for water the map
  has (waterpaint.painted_test). Two more keys of an area, each without
  effect when it is absent (repaints_bodies, round_plain):
  "repaint_bodies": "grow" also repaints the water the drawing drew in a
  body and round it (the model draws a pond its own size, and the render's
  water alone left a ring of the model's blue); "repaint_bodies": false
  leaves the bodies as the model drew them (a town without a river has no
  colour to keep from frame to frame) and says in the report what the
  drawing made of each; "repaint_bodies": "lost" leaves them so too, all
  but the bodies the drawing lost: one of which the drawing drew under half
  as water (DRAWN_BODY_MIN_SHARE) is repainted where the render shows its
  water, in the base colour alone, and the report names it (lost_bodies;
  where the build paints its water a body's water is the painted water the
  render shows of it, by_the_paint, and a body without a colour model, a
  small pool, is judged by that water too where the render shows it as an
  area: lost_without_model; a brook, a line the render shows painted
  water along in crumbs, is repainted where the drawing drew one
  continuous line in its place: drawn_line, one_line; of each repainted
  body the report also says
  how much of its water the drawing drew in any blue tint, and the run
  names those to look at, which may be water drawn in a blue the test
  does not take: TINT);
  "repaint_round_plain": true paints small round
  tanks in the base colour alone, without shore band and ripples. The
  mosaic is pasted last, from the frames as the invented-water pass left
  them;
- as one stitched mosaic, for every other area: also writes water_mask.png
  and prints seam ratios before and after.
Both place the water in mosaic pixels: screen pixels minus the corner of the
lattice rectangle (pixelmedia.regions.mosaic_origin), the grid 06's
mosaic.png, the per-frame files and 10b's blobs.json share. That corner is
cell (0, 0) whether or not its frame is kept: Media's first kept frame is
column 2, row 2.

Usage: uv run python scripts/10_repaint_water.py --prompt redraw_v3

A trial that edits no config and leaves the finished stage alone:
--repaint-bodies true|false|grow|lost takes the place of the area's
"repaint_bodies" for this run, and --stage NAME writes
output/<area>/postprocessed/<prompt>/NAME/ instead of water/ (the stage the
tile builder, the pixelizer and the training set read). The report of such
a run says so under "command_line". A region run takes no other stage than
water: it also repaints the known band into water_band/, which the tile
builder reads. A stage folder that is there already is written again only
when it is an earlier trial of the same name (stage_taken): another step's
folder beside water/ is not written over.

Regions (an area drawn next to one already finished, 15_joint_sample.py
--known-area): only frames with a redraw are repainted and written; the
known band's frames belong to the known area. Their FINISHED frames
(output/<known>/postprocessed/<prompt>/<stage>/) give the halo context, and
ripples are placed in the known area's mosaic coordinates so they continue
across the join. The known area comes from the run's result.json, or from
--known-area. The mosaic.png is skipped for regions: 16_build_tiles.py
--areas reads per-frame files.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from pixelmedia import bridges, footprints, nodata, waterpaint
from pixelmedia.projection import REPO_ROOT, area_dir, area_setup, load_config
from pixelmedia.qa import seam_ratio
from pixelmedia.regions import PlacedFrame, known_sources, mosaic_origin, place_frames, ripple_offset, ripple_root


def load_mosaic(frames, size, folder, cols, rows, mode="RGB"):
    m = Image.new(mode, (cols * size, rows * size))
    for f in frames:
        m.paste(Image.open(folder / f"{f.name}.png").convert(mode), (f.col * size, f.row * size))
    return m


HALO = 32  # px of neighboring frames read around each frame in the tiled path


def existing_only(paths: dict) -> dict:
    """{frame name: path} without the paths that don't exist."""
    return {n: p for n, p in paths.items() if Path(p).exists()}


class FrameReader:
    """Read any mosaic-coordinate rectangle from per-frame PNGs, without ever
    assembling the whole mosaic (a downtown mosaic is ~570 MP)."""

    def __init__(self, folder, frames, size, mode="RGB", paths=None):
        """paths: optional {frame name: file} overriding folder/<name>.png;
        frames missing from it read as empty (regions: redraws_paths)."""
        self.folder, self.size, self.mode, self.paths = folder, size, mode, paths
        self.by_cell = {(f.col, f.row): f for f in frames if paths is None or f.name in paths}
        self.cache = {}

    def frame(self, col, row):
        if (col, row) not in self.by_cell:
            return None
        if (col, row) not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            f = self.by_cell[(col, row)]
            path = self.folder / f"{f.name}.png" if self.paths is None else self.paths[f.name]
            self.cache[(col, row)] = np.asarray(Image.open(path).convert(self.mode))
        return self.cache[(col, row)]

    def region(self, x0, y0, w, h):
        chans = 3 if self.mode == "RGB" else 1
        out = np.zeros((h, w, chans), np.uint8) if chans == 3 else np.zeros((h, w), np.uint8)
        s = self.size
        for row in range(y0 // s, (y0 + h - 1) // s + 1):
            for col in range(x0 // s, (x0 + w - 1) // s + 1):
                img = self.frame(col, row)
                if img is None:
                    continue
                fx0, fy0 = col * s, row * s
                ax, ay = max(x0, fx0), max(y0, fy0)
                bx, by = min(x0 + w, fx0 + s), min(y0 + h, fy0 + s)
                if ax < bx and ay < by:
                    out[ay - y0:by - y0, ax - x0:bx - x0] = img[ay - fy0:by - fy0, ax - fx0:bx - fx0]
        return out

    def shown(self, x0, y0, w, h):
        """Which pixels of a mosaic rectangle lie in a frame this reader
        has. region() gives every other pixel as black, though no picture
        shows it. No file is opened for this."""
        out = np.zeros((h, w), bool)
        s = self.size
        for row in range(y0 // s, (y0 + h - 1) // s + 1):
            for col in range(x0 // s, (x0 + w - 1) // s + 1):
                if (col, row) in self.by_cell:
                    ax, ay = max(x0, col * s), max(y0, row * s)
                    bx, by = min(x0 + w, col * s + s), min(y0 + h, row * s + s)
                    if ax < bx and ay < by:
                        out[ay - y0:by - y0, ax - x0:bx - x0] = True
        return out


def frames_to_write(frames, redraw_dir):
    """Frames with a redraw. A region run leaves its known band undrawn
    (South's frames); every frame of a single-area run has one."""
    return [f for f in frames if (redraw_dir / f"{f.name}.png").exists()]


def redraw_paths(frames, redraw_dir, shared=None, known_dir=None, known_paths=None):
    """{frame name: PNG} for the redraw reader: this run's redraw where there
    is one, else, for a known-band frame, the known areas' finished pixel
    for that cell (known_paths: {frame name: PNG}, from
    regions.known_sources, i.e. the merged map's pixels; or, one known area,
    shared + known_dir), so halos at the join see the neighbors' pixels."""
    paths = {}
    for f in frames:
        own = redraw_dir / f"{f.name}.png"
        if own.exists():
            paths[f.name] = own
        elif known_paths and f.name in known_paths:
            paths[f.name] = known_paths[f.name]
        elif shared and f.name in shared:
            paths[f.name] = known_dir / f"{shared[f.name]}.png"
    return paths


class BandContext:
    """Frames and files for repainting the known band in this area's mosaic
    (frames: this area's lattice plus the known areas' frames beyond it,
    placed by screen position; paths: {frame name: PNG})."""

    def __init__(self, frames, paths):
        self.frames, self.paths = frames, paths


def band_context_multi(frames, known, owners, own_path, known_path):
    """Per-cell sources for the band repaint with any number of known areas.

    known: [(area, frames)] in precedence order. owners: {this frame name:
    (owning area, its frame name)} for band cells. own_path(f) and
    known_path(area, frame name) give the files. Cells of this lattice: the
    owner's file for band cells, this area's otherwise. Cells beyond this
    lattice: the first known area that has them (placed by screen position,
    named "known:<area>:<frame>" since lattice names repeat between areas)."""
    out, paths, taken = [], {}, set()
    for f in frames:
        out.append(f)
        taken.add((f.x0, f.y0))
        paths[f.name] = known_path(*owners[f.name]) if f.name in owners else own_path(f)
    for area, kframes in known:
        for p in place_frames(kframes, frames):
            if (p.x0, p.y0) in taken:
                continue
            taken.add((p.x0, p.y0))
            q = PlacedFrame(col=p.col, row=p.row, x0=p.x0, y0=p.y0, size=p.size, name=f"known:{area}:{p.name}")
            out.append(q)
            paths[q.name] = known_path(area, p.name)
    return BandContext(out, paths)


def band_context(frames, kframes, shared, own_dir, known_dir, known_only_dir=None):
    """band_context_multi for one known area: shared {this frame name: known
    frame name}; known_dir for band cells, known_only_dir (default
    known_dir) beyond this lattice."""
    known_only_dir = known_only_dir or known_dir
    owners = {n: ("known", k) for n, k in shared.items()}
    ctx = band_context_multi(frames, [("known", kframes)], owners, lambda f: own_dir / f"{f.name}.png",
                             lambda area, name: known_dir / f"{name}.png")
    for name in list(ctx.paths):
        if name.startswith("known:"):
            ctx.paths[name] = known_only_dir / f"{name.split(':')[-1]}.png"
    return ctx


def repaint_band(cfg, args, frame, cam, frames, known, sources, ripple, x_origin, y_origin, bank=None):
    """Repaint the known band (frames this area shares with known areas) from
    each owning area's PRE-repaint redraws, with context from all areas.

    When a known area (South) was repainted, the frames beyond its lattice
    (now this area's) didn't exist: its water mask stopped at its edge and
    the repaint drew a shore band along that frame edge, now the join (a
    hard dark 4 px line in open water across the Schuylkill, seam ratio
    7.6). Repainting the band with both sides present removes it. Each
    owner's own color model is used, and ripples are placed in the root
    area's coordinates (ripple), so water comes out the same wherever
    nothing else changed. Written to water_band/<owner>/<owner's frame
    name>.png (owners' frame names repeat) with report.json "owners";
    16_build_tiles.py --areas (regions.cell_sources) uses them in place of
    the owners' finished frames."""
    size = cfg["camera"]["frame_px"]
    owners = {n: (o, k) for n, (o, k, _) in sources.items()}
    kmap = {k["cfg"]["name"]: k for k in known}
    models = {}
    for area, k in kmap.items():
        rep = json.loads((REPO_ROOT / "output" / area / "postprocessed" / k["prompt"] / "water" / "report.json").read_text())
        # null in a report: that area gave no river color (main_tiled)
        models[area] = (None, None) if rep["render_water_median_rgb"] is None else (
            np.asarray(rep["render_water_median_rgb"], float), float(rep["color_threshold"]))
    kframes = [(a, k["frames"]) for a, k in kmap.items()]
    root = lambda area: REPO_ROOT / "output" / area  # noqa: E731
    rctx = band_context_multi(frames, kframes, {}, lambda f: area_dir(cfg, "renders", f"{f.name}.png"),
                              lambda a, n: root(a) / "renders" / f"{n}.png")
    mctx = band_context_multi(frames, kframes, {}, lambda f: area_dir(cfg, "masks", f"{f.name}.png"),
                              lambda a, n: root(a) / "masks" / f"{n}.png")
    dctx = band_context_multi(frames, kframes, owners, lambda f: area_dir(cfg, "redraws", args.prompt, f"{f.name}.png"),
                              lambda a, n: root(a) / "redraws" / kmap[a]["prompt"] / f"{n}.png")
    renders = FrameReader(None, rctx.frames, size, paths=rctx.paths)
    masks = FrameReader(None, mctx.frames, size, "L", paths=mctx.paths)
    # A known area's halo can reach a cell it never drew (its own band, owned
    # by a third area); read those as empty context (lower_northeast, Nov. 4)
    redraws = FrameReader(None, dctx.frames, size, paths=existing_only(dctx.paths))
    cfgs = [cfg] + [k["cfg"] for k in known]
    nhd_geom = unary_union([waterpaint.nhd_geometry(c, frame, cam, x_origin, y_origin) for c in cfgs
                            if repaints_river(c)])
    nd_geom = unary_union([nodata.nodata_geometry(c, frame, cam, x_origin, y_origin) for c in cfgs])
    protect_geom = unary_union([protect_for(c, frame, cam, x_origin, y_origin) for c in cfgs])
    bridge_geom = unary_union([bridges_for(c, frame, cam, x_origin, y_origin) for c in cfgs])
    deck_geom = unary_union([decks_for(c, frame, cam, x_origin, y_origin) for c in cfgs])
    zones = [structure_zones_for(c, frame, cam, x_origin, y_origin) for c in cfgs]
    struct_geom = unary_union([z[0] for z in zones])
    members_geom = unary_union([z[1] for z in zones]).difference(struct_geom)
    ox, oy = ripple
    out_dir = area_dir(cfg, "postprocessed", args.prompt, "water_band")
    band = [f for f in frames if f.name in owners]
    repainted = 0
    # Frames whose river lies wholly inside bridge bands: repainted last,
    # with colors from the nearest frames (main_tiled's bank plus this pass)
    bank = bank if bank is not None else bridges.SampleBank()
    deferred, no_sample = [], []

    def repaint_frame(f, defer_ok):
        nonlocal repainted
        owner, kname = owners[f.name]
        median, threshold = models[owner]
        gx, gy = f.col * size - HALO, f.row * size - HALO
        span = size + 2 * HALO
        render = renders.region(gx, gy, span, span)
        bmask = never_repaint(masks.region(gx, gy, span, span) > 127, protect_geom, struct_geom, gx, gy, span,
                              members_geom)
        nhd = waterpaint.rasterize_view(nhd_geom, gx, gy, 1.0, span, span)
        water = river_water(render, nhd, bmask, median, threshold)
        raw = redraws.region(gx, gy, span, span)
        bband = protected(bridge_geom, gx, gy, span)
        members = protected(members_geom, gx, gy, span)
        sample = None
        if (bband | members).any() and water.any():
            ring = bridges.ring_sample(water, raw, bband | members)
            if ring is None:
                if defer_ok:
                    return False
                sample = bank.near((f.col, f.row))
                if sample is None:
                    no_sample.append(f.name)
            else:
                bank.add((f.col, f.row), ring)
                sample = ring
        elif water.sum() >= 200:  # as ring_sample: too few px make a poor palette
            bank.add((f.col, f.row), raw[water][::7])  # no bridge here: all its water is drawn river
        water = bridge_water(water, raw, bband, protected(deck_geom, gx, gy, span), members, sample)
        out = paint_water(raw, water, members, gx + ox, gy + oy)
        if not nd_geom.is_empty:
            out[nodata.nodata_mask(nd_geom, gx, gy, span, span)] = nodata.BACKGROUND
        (out_dir / owner).mkdir(parents=True, exist_ok=True)
        Image.fromarray(out[HALO:HALO + size, HALO:HALO + size]).save(out_dir / owner / f"{kname}.png")
        repainted += int(water[HALO:HALO + size, HALO:HALO + size].sum())
        return True

    for f in band:
        if not repaint_frame(f, defer_ok=True):
            deferred.append(f)
    for f in deferred:
        repaint_frame(f, defer_ok=False)
    used = sorted({owners[f.name][0] for f in band}, key=list(kmap).index)
    report = {"owners": used,
              "frames_written": {a: sum(1 for f in band if owners[f.name][0] == a) for a in used},
              "color_models": {a: {"render_water_median_rgb": None if models[a][0] is None else models[a][0].tolist(),
                                   "color_threshold": models[a][1]} for a in used},
              "ripple_offset_px": [ox, oy], "water_px_repainted": repainted,
              "bridge_fallback": {"frames": [f.name for f in deferred], "no_nearby_sample": no_sample},
              "frames": {a: {owners[f.name][1]: f.name for f in band if owners[f.name][0] == a} for a in used}}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def known_for(cfg, args):
    """[{"cfg", "frames", "prompt", "stage"}] for a region run's known areas
    in precedence order, or []. --known-area (comma list) wins; otherwise
    the run's result.json (written by 15_joint_sample.py --collect) names
    them ("areas", or "area" for runs before several known areas)."""
    areas, prompt, stage = args.known_area, args.known_prompt or args.prompt, args.known_stage or "water"
    if areas:
        areas = [a.strip() for a in areas.split(",") if a.strip()]
    else:
        info = known_info(cfg["name"], args.prompt)
        if not info:
            return []
        areas = info.get("areas") or [info["area"]]
        prompt, stage = args.known_prompt or info["run"], args.known_stage or info.get("stage") or "water"
    out = []
    for a in areas:
        kcfg = load_config(a)
        out.append({"cfg": kcfg, "frames": area_setup(kcfg)[2], "prompt": prompt, "stage": stage})
    return out


def known_info(area, prompt):
    res = REPO_ROOT / "output" / area / "joint" / prompt / "result.json"
    return json.loads(res.read_text()).get("known") if res.exists() else None


def ripple_reference(cfg, args, known):
    """(root area name, offset px): ripples go in the root area's mosaic
    coordinates (regions.ripple_root: follow each run's first known area to
    the area drawn alone, South), the same reference for every region."""
    names = [k["cfg"]["name"] for k in known]

    def known_of(area):
        if area == cfg["name"]:
            return names
        info = known_info(area, args.prompt)
        return (info.get("areas") or [info["area"]]) if info else None

    root = ripple_root(cfg["name"], known_of)
    _, _, frames = area_setup(cfg)
    return root, ripple_offset(frames, area_setup(load_config(root))[2])


def scene_canopies(cfg, cam, x_origin, y_origin, size):
    """canopies(gx, gy, w, h) -> bool mask of the rendered tree canopies
    (scene trees, incl. woods_trees) in a mosaic view; discs bucketed by
    lattice cell so a view only checks its neighborhood."""
    from pixelmedia.scenes import scene_paths

    seen, trees = set(), []
    for rel in scene_paths(cfg):
        for t in json.loads((REPO_ROOT / rel).read_text())["trees"]:
            k = tuple(t)
            if k not in seen:
                seen.add(k)
                trees.append(t)
    buckets = {}
    for d in waterpaint.tree_discs(trees, cam, x_origin, y_origin):
        buckets.setdefault((int(d[0] // size), int(d[1] // size)), []).append(d)

    def canopies(gx, gy, w, h):
        near = [d for cx in range(int(gx // size) - 1, int((gx + w) // size) + 2)
                for cy in range(int(gy // size) - 1, int((gy + h) // size) + 2) for d in buckets.get((cx, cy), [])]
        return waterpaint.tree_mask(near, gx, gy, w, h)

    return canopies


def protect_for(cfg, frame, cam, x_origin, y_origin):
    """Vessels (config/vessels.json) and OSM piers (data/raw/<area>_piers.json)
    in mosaic px: never repainted as water (pixelmedia.vessels; Nov. 5, the
    color test had repainted hull sides, decks and a brick pier)."""
    from shapely.geometry import Polygon

    from pixelmedia import vessels

    if not cfg.get("vessels"):
        return Polygon()  # opt-in per area config ("vessels": true)
    return vessels.protect_geometry(cfg, frame, cam, x_origin, y_origin)


def bridges_for(cfg, frame, cam, x_origin, y_origin):
    """Bridge bands in mosaic px (pixelmedia.bridges): inside them the
    repaint only takes pixels the raw drawing drew as water (Nov. 5). Off
    with "bridge_bands": false."""
    from shapely.geometry import Polygon

    if cfg.get("bridge_bands") is False:
        return Polygon()
    return bridges.band_geometry(cfg, frame, cam, x_origin, y_origin)


def decks_for(cfg, frame, cam, x_origin, y_origin):
    """Bridge decks at water level (pixelmedia.bridges.deck_screen): never repainted."""
    from shapely.geometry import Polygon

    if cfg.get("bridge_bands") is False:
        return Polygon()
    return bridges.deck_screen(cfg, frame, cam, x_origin, y_origin)


def structures_for(cfg, frame, cam, x_origin, y_origin):
    """Whole screen region of the bridges modeled in 3D (pixelmedia.bridges
    .structure_protect_for; "bridge_structures": true), for the checks that
    treat a bridge as one object (invented-water scan, single-mosaic run).
    These bridges are clipped out of bridges_for and decks_for (Nov. 9)."""
    return bridges.structure_protect_for(cfg, frame, cam, x_origin, y_origin)


def structure_zones_for(cfg, frame, cam, x_origin, y_origin):
    """(solid, members) of the bridges modeled in 3D (pixelmedia.bridges
    .structure_zones_for), for the per-frame repaint: deck, approach, pier,
    anchorage and tower prisms never repainted; cables and the hanger zone
    repainted where the drawing drew river (bridge_water)."""
    return bridges.structure_zones_for(cfg, frame, cam, x_origin, y_origin)


# Render-mask growth near a modeled bridge's solid parts. The default grow (a
# 5 px window, 2 px) is for buildings; the drawn deck edge, piers and towers
# sit a few px off the render's, so mask pixels within this reach of the
# solid region grow this much
STRUCTURE_GROW_PX = 8
# Render-mask growth inside a modeled bridge's members zone (cables and the
# hanger zone). The drawn hangers sit on the render's tubes, and the WWB's
# green-gray hangers are within COLOR_TOL of its drawn olive river, so the
# color test alone painted them out (Nov. 9 scratch run, frame_33_12). Kept
# small: hangers are about 15 px apart, and 8 px kept the whole zone's raw
# river (the tan band)
MEMBER_GROW_PX = 1  # 2 left a 1-2 px rim of raw river along each hanger


def never_repaint(mask_view, protect_geom, struct_geom, gx, gy, span, members_geom=None):
    """Pixels of a span x span view at (gx, gy) the repaint must leave as
    drawn: the render mask grown (2 px; STRUCTURE_GROW_PX near a modeled
    bridge's solid parts), vessels and piers, and the solid region.

    members_geom: a modeled bridge's cables and hanger zone. The render mask
    has the tubes in it, and grown STRUCTURE_GROW_PX around hangers about
    15 px apart it kept the zone's raw river (Nov. 9 review: the tan band
    between cable and deck). Inside it the mask grows only MEMBER_GROW_PX,
    plus vessels and piers (and the solid region, where the rasters touch);
    bridge_water keeps the drawn strokes that lie off the render's tubes."""
    out = waterpaint.grow(mask_view) | protected(protect_geom, gx, gy, span)
    sv = protected(struct_geom, gx, gy, span)
    mv = protected(members_geom, gx, gy, span)
    if sv.any():
        k = 2 * STRUCTURE_GROW_PX + 1
        near = np.asarray(Image.fromarray(sv.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(k))) > 127
        # Cable and hanger tubes are left out: where a cable nears the deck,
        # their 8 px grow reached past the members zone and kept a sliver of
        # raw river above the cable (Nov. 9 scratch run, WWB mid-span)
        out |= waterpaint.grow(mask_view & near & ~mv, k) | sv
    if mv.any():
        # Solid wins where the two zones' rasters touch at a shared edge
        thin = waterpaint.grow(mask_view, 2 * MEMBER_GROW_PX + 1)
        out[mv] = (thin | protected(protect_geom, gx, gy, span) | sv)[mv]
    return out


def bridge_water(water, raw, band, deck, members, sample):
    """The water mask made drawing-aware on bridges: bridge bands through
    bridges.refine (closing over ripple dashes; the water-level deck never
    water), a modeled bridge's members zone through bridges.refine_members
    (no closing, so hangers survive). Both compare with the same drawn-river
    sample."""
    water = bridges.refine(water, raw, band, deck, sample=sample)
    return bridges.refine_members(water, raw, members, sample=sample)


def paint_water(raw, water, members, gx, gy, plain=None):
    """waterpaint.apply, with the drawn strokes kept inside a modeled
    bridge's members zone (the pixels there bridge_water left out of
    `water`) counted as water for the shore band, then put back as drawn.
    Otherwise every hanger gets a 4 px shore on each side, and the 12-15 px
    bays between hangers read as dark-framed windows (Nov. 9 scratch run).

    plain: optional mask of water that gets the base colour alone, neither
    shore band nor ripple dashes (the round tanks of round_bodies: a tank
    has a wall, not a shore, and a dash in it reads as a thing in the
    tank; and the bodies the drawing lost: the notes at lost_bodies)."""
    strokes = members & ~water
    if not strokes.any():
        out = waterpaint.apply(raw.copy(), water, gx, gy, 1.0)
    else:
        out = waterpaint.apply(raw.copy(), water | strokes, gx, gy, 1.0)
        out[strokes] = raw[strokes]
    if plain is not None:
        out[plain & water] = waterpaint.WATER_STYLE["base"]
    return out


def protected(geom, gx, gy, w, h=None):
    """Protection mask for a view (empty geometry: all False)."""
    h = w if h is None else h
    if geom is None or geom.is_empty:
        return np.zeros((h, w), bool)
    return waterpaint.rasterize_view(geom, gx, gy, 1.0, w, h)


def frame_by_frame(cfg) -> bool:
    """Is the area repainted frame by frame (main_tiled) instead of as one
    stitched mosaic? Yes for a scene built in render tiles, as always, and
    for an area clipped to the city line ("clip_to_city"): only the frames
    that see the city are kept, so most of the lattice rectangle is empty
    cells (Media keeps 28 of 70, the first at column 2, row 2), and the
    one-mosaic repaint would hold the whole rectangle in memory and measure
    seams across black cells. Also when the scene build wrote water bodies
    for the area (waterpaint.water_bodies_path): only the frame-by-frame
    repaint models water besides the river, and when the river itself is
    left out ("repaint_river": false), or the bodies are to be grown into
    the drawn water, the lost ones repainted, or the round ones painted
    plain (repaints_bodies, round_plain): settings of the bodies would do
    nothing in a repaint that has none. Every other area is repainted as
    one mosaic, as before."""
    return bool(cfg.get("render_tile_frames") or cfg.get("clip_to_city")
                or waterpaint.water_bodies_path(cfg).exists() or not repaints_river(cfg)
                or repaints_bodies(cfg) in ("grow", "lost") or round_plain(cfg))


def repaints_river(cfg) -> bool:
    """Are the river's polygons (NHD) repainted? Yes, as always, unless the
    config says "repaint_river": false. That is for a creek under trees:
    the river model learns the color of the render inside the polygon, and
    where rendered tree canopies cover most of it that color is theirs
    (Ridley Creek: 55/108/43, threshold 80, and 22,634 of the 32,957 px
    repainted were tree balls). The water bodies the scene build confirmed
    are repainted either way, each by its own color, and the invented-water
    scan still takes the river for mapped water. Any value but true or
    false is refused."""
    value = cfg.get("repaint_river", True)
    if value is True or value is False:
        return value
    raise ValueError(f'"repaint_river" must be true or false, not {value!r}')


# --- the bodies as the model drew them ----------------------------------------
# The rules of "repaint_bodies" and "repaint_round_plain" stand in this script
# and not in pixelmedia.waterpaint with the style: the scene build holds that
# module's code in the cache keys of three of its steps (shadows, lawns,
# water_paint), and a rule of the repaint added there would cost the area a
# cold build of its ground photo.


def repaints_bodies(cfg):
    """How the mapped water bodies are repainted ("repaint_bodies"): True,
    as always and without the key, where the render shows a body's water;
    "grow", there and where the drawing drew water that continues it;
    False, not at all; "lost", only the bodies the drawing did not draw as
    water, each where the render shows its water and in the base colour
    alone, the others not at all. Any other value is refused.

    The model draws a body in its own size and blue. Media's pool and pond
    came out 2 to 8 px wider than the render's water and bright, so the
    repaint left a slate body in a bright blue ring (review of Nov. 25).
    "grow" takes the ring with the body (grown_bodies; not a round tank's,
    whose water ends at its wall). False keeps the model's water, each body
    in one colour: the repaint is there to hold a river's colour from frame
    to frame, and a town without a river has none to hold. But nothing then
    restores a body the model drew as something else (a reach of a creek
    drawn as paving in the first styled drawing of Media, Nov. 26): "lost"
    keeps the model's water as False does and repaints those bodies alone
    (lost_bodies). A body without a colour model stays as drawn, as it
    always did, in every setting but "lost", which judges it too where the
    build paints its water and the render shows that water as an area, or
    along a line (lost_without_model; a lost line, a brook, is repainted
    where the drawing drew one continuous line in its place: drawn_line,
    one_line). In every case
    the invented-water pass runs and takes every mapped body for water the
    map has."""
    value = cfg.get("repaint_bodies", True)
    if value is True or value is False or (isinstance(value, str) and value in ("grow", "lost")):
        return value
    raise ValueError(f'"repaint_bodies" must be true, false, "grow" or "lost", not {value!r}')


def round_plain(cfg) -> bool:
    """Are small round tanks painted in the base colour alone, without the
    shore band and the ripple dashes ("repaint_round_plain": true;
    round_bodies has the rule)? No, as always, without the key.
    Any value but true or false is refused."""
    value = cfg.get("repaint_round_plain", False)
    if value is True or value is False:
        return value
    raise ValueError(f'"repaint_round_plain" must be true or false, not {value!r}')


def body_shapes(polys, nhd_geom) -> list:
    """The water polygons (mosaic coords) that are bodies of their own, as
    waterpaint.body_models takes them: each without its part in nhd_geom
    (the river's), those of waterpaint.BODY_MIN_SAMPLES px or more.
    body_models gives a colour model to those that read as one surface in
    the render; the others are here too, for a tank's other half and for
    "repaint_bodies": "lost", which judges them by the build's paint
    (lost_without_model)."""
    bodies = []
    for poly in polys:
        g = poly.difference(nhd_geom) if not nhd_geom.is_empty else poly
        if not g.is_empty and g.area >= waterpaint.BODY_MIN_SAMPLES:
            bodies.append(g)
    return bodies


def small_shapes(polys, nhd_geom) -> list:
    """The water polygons (mosaic coords) that are too small for bodies:
    each without its part in nhd_geom, those under
    waterpaint.BODY_MIN_SAMPLES px (the rest of body_shapes). No setting
    repaints or judges them; "repaint_bodies": "lost" names them in its
    report (bodies_not_judged)."""
    small = []
    for poly in polys:
        g = poly.difference(nhd_geom) if not nhd_geom.is_empty else poly
        if not g.is_empty and g.area < waterpaint.BODY_MIN_SAMPLES:
            small.append(g)
    return small


def body_pieces(models, render, buildings, gx, gy, painted=None) -> list:
    """waterpaint.body_water a body at a time: [(polygon, mask)] of the
    modeled bodies that reach into the view, for what is settled body by
    body. The masks together are body_water's."""
    h, w = render.shape[:2]
    view = box(gx, gy, gx + w, gy + h)
    return [(g, waterpaint.body_water([(g, median, threshold)], render, buildings, gx, gy, painted=painted))
            for g, median, threshold in models if g.intersects(view)]


# The water style is a river's: a darker band along the shore and ripple
# dashes. In a round clarifier tank, 21 m across and halved by its bridge,
# the band took seven tenths of the water (1,992 of the 2,761 px of Media's
# two tanks were band or dash) and the dashes read as things in the tank
# (review of Nov. 25, R-meas-05, R-art2-19). With "repaint_round_plain" such
# a body is painted in the base colour alone.
#
# The rule, on the ground: a body is a small round tank, or part of one,
# when it, alone or with a body right beside it (ROUND_GAP_M), fills at
# least ROUND_MIN_FILL of the smallest circle round it, and that circle is
# at most ROUND_MAX_ACROSS_M across. A disc fills 1.0 of its circle, a
# hexagon 0.83, a square 0.64, a rectangle twice as long as wide 0.51.
# Media's two tanks are mapped as two halves each, 0.5 to 0.7 m apart: a
# half alone fills 0.40 to 0.43 of its circle, the two together 0.75 and
# 0.77 of a circle 21.1 and 21.5 m across. The pool fills 0.39, the pond
# 0.30, the creek reaches under 0.13; the roundest other body of the area
# 0.68. Areas, not outlines: a body's polygon is traced from a raster, and
# its outline is as long as the raster's steps make it.
ROUND_MIN_FILL = 0.7
ROUND_MAX_ACROSS_M = 30.0
ROUND_GAP_M = 3.0


def round_bodies(polys, cam) -> list:
    """[bool] for water polygons (mosaic coords; body_shapes): is the body a
    small round tank, or part of one (the rule above)? cam: the area's
    IsoCamera; the screen squeezes the ground by the sine of its elevation,
    and that is undone before anything is measured."""
    import math

    from shapely import minimum_bounding_radius
    from shapely.affinity import affine_transform

    mpp = cam.meters_per_pixel
    ground = [affine_transform(p, [mpp, 0, 0, mpp / math.sin(math.radians(cam.elevation_deg)), 0, 0]) for p in polys]

    def tank(shape) -> bool:
        r = float(minimum_bounding_radius(shape))
        return 0 < 2 * r <= ROUND_MAX_ACROSS_M and shape.area >= ROUND_MIN_FILL * math.pi * r * r

    out = []
    for i, g in enumerate(ground):
        beside = [h for j, h in enumerate(ground) if j != i and g.distance(h) <= ROUND_GAP_M]
        groups = [[g]] + [[g, h] for h in beside] + ([[g, *beside]] if len(beside) > 1 else [])
        out.append(any(tank(unary_union(group)) for group in groups))
    return out


# The repaint paints where the render shows water. The model draws a body in
# its own size and its own blue: Media's pool and pond came out 2 to 8 px
# wider than the render's water and bright (92/164/211, 48/129/181), so a
# slate body lay in a bright blue ring (review of Nov. 25: R-meas-05,
# R-prod-02, R-art1-04). With "repaint_bodies": "grow" a body's water is
# also the water the drawing drew in the body's polygon and what continues
# it outside (grow_into_drawn). The render still says whether there is
# water: only a body with a colour model is grown.
#
# What the drawing drew as water is judged by the drawing: the main colours
# it uses in the body where it is blue at all (DRAWN_BLUE: wide, so that it
# holds for another model or style; a body drawn as lawn or paving has none
# and grows nowhere), and every blue pixel within GROW_TOL of one of them.
# The colours are sampled GROW_CORE_PX inside the render's water, off the
# antialiased edge, whose tones lead out of the body. The blue-grey the
# model gives shaded paving (98/117/129) is a blue too, and off a pool's
# water (92/164/211) by far more than GROW_TOL.
DRAWN_BLUE = {"h": (170.0, 250.0), "s_min": 0.15, "v_min": 0.25}
GROW_COLORS = 8  # the drawn water's main colours: of so many quantized ...
GROW_MIN_SHARE = 0.05  # ... those with this share of the sample (as bridges.refine's palette)
GROW_TOL = 24  # largest channel distance from one of them
GROW_CORE_PX = 2
GROW_MIN_SAMPLE = 50  # px of drawn blue in a body; under it the drawing shows no water there
# How far past its polygon a body grows: the margin the invented-water pass
# leaves to the repaint (WATER_MARGIN_PX below), so nothing that is
# repainted here is judged as invented there
GROW_REACH_PX = 24
# What the model draws on its water and at its edge goes with the body, or
# it stands in the repainted water as white boxes and a bright rim: glints
# (Media's pond: blocks of 227/247/253, up to 8 x 28 px), near-white pieces
# of at most GLINT_MAX_PX of whose outline at least GLINT_MIN_WET faces the
# body (a white deck beside a pool is larger, a ladder at its edge faces
# land; a tank's grey bridge, value 0.6, is no glint); the antialiased edge,
# any blue tint (FRINGE_S_MIN) within GROW_FRINGE_PX; and holes of at most
# GROW_HOLE_PX, the stray pixels between a glint and the water round it.
GLINT_MIN_V = 0.9
GLINT_MAX_PX = 300
GLINT_MIN_WET = 0.5
FRINGE_S_MIN = 0.06
GROW_FRINGE_PX = 1
GROW_HOLE_PX = 16


def _hsv(rgb):
    """(hue in degrees, saturation, value) of (..., 3) uint8."""
    a = np.asarray(rgb, np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    safe = np.where(d > 1e-9, d, 1.0)
    h = np.where(mx == r, ((g - b) / safe) % 6, np.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4))
    return np.where(d > 1e-9, h * 60.0, 0.0), np.where(mx > 0, d / np.maximum(mx, 1e-9), 0.0), mx


def drawn_blue(rgb, s_min=None) -> np.ndarray:
    """Which pixels are a blue a drawing may use for water (DRAWN_BLUE; with
    s_min, from that saturation on: a blue tint)."""
    h, s, v = _hsv(rgb)
    return ((h >= DRAWN_BLUE["h"][0]) & (h <= DRAWN_BLUE["h"][1])
            & (s >= (DRAWN_BLUE["s_min"] if s_min is None else s_min)) & (v >= DRAWN_BLUE["v_min"]))


def _main_colors(sample: np.ndarray) -> np.ndarray:
    """The main colours of an (N, 3) sample: GROW_COLORS quantized, those
    with at least GROW_MIN_SHARE of the pixels."""
    q = Image.fromarray(sample.reshape(-1, 1, 3).astype(np.uint8)).quantize(colors=GROW_COLORS)
    idx = np.asarray(q).ravel()
    n = int(idx.max()) + 1  # quantize can return fewer colours than asked
    colors = np.asarray(q.getpalette()[:n * 3], int).reshape(-1, 3)
    counts = np.bincount(idx, minlength=n)[:n]
    return colors[counts >= GROW_MIN_SHARE * counts.sum()]


def _through(start: np.ndarray, field: np.ndarray) -> np.ndarray:
    """`start` with every pixel of `field` joined to it through `field`
    (8-connected)."""
    body = start.copy()
    while True:
        more = waterpaint.grow(body, 3) & field & ~body
        if not more.any():
            return body
        body |= more


def _pieces(mask: np.ndarray):
    """(labels, sizes): the 8-connected pieces of a mask numbered from 1
    (0 off the mask), and the px of each by its number."""
    from rasterio.features import rasterize, shapes

    if not mask.any():
        return np.zeros(mask.shape, np.int32), np.zeros(1, np.int64)
    numbered = [(g, i + 1) for i, (g, _) in enumerate(shapes(mask.astype(np.uint8), mask=mask, connectivity=8))]
    labels = rasterize(numbered, out_shape=mask.shape, fill=0, dtype="int32")
    return labels, np.bincount(labels.ravel(), minlength=len(numbered) + 1)


def _glints(body: np.ndarray, light: np.ndarray) -> np.ndarray:
    """The pieces of `light` (near-white, off the body) that are glints on
    the body's water: small, and with most of their outline facing the
    body."""
    labels, sizes = _pieces(light)
    faces, wet = np.zeros(len(sizes)), np.zeros(len(sizes))
    lab, wat = np.pad(labels, 1), np.pad(body, 1)
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):  # the four neighbours, as offsets into the padded arrays
        beside = lab[dy:dy + labels.shape[0], dx:dx + labels.shape[1]]
        out = (labels > 0) & (beside != labels)
        faces += np.bincount(labels[out], minlength=len(sizes))
        wet += np.bincount(labels[out & wat[dy:dy + labels.shape[0], dx:dx + labels.shape[1]]], minlength=len(sizes))
    glint = (sizes <= GLINT_MAX_PX) & (wet >= GLINT_MIN_WET * np.maximum(faces, 1))
    glint[0] = False
    return glint[labels]


def _small_holes(body: np.ndarray) -> np.ndarray:
    """The enclosed holes of a mask of at most GROW_HOLE_PX each."""
    img = Image.fromarray(np.pad(body, 1).astype(np.uint8) * 255)
    ImageDraw.floodfill(img, (0, 0), 128)  # everything joined to the view's edge is no hole
    labels, sizes = _pieces((np.asarray(img) == 0)[1:-1, 1:-1])
    small = sizes <= GROW_HOLE_PX
    small[0] = False
    return small[labels]


def grow_into_drawn(seed, drawing, inside, zone, keep_out=None) -> np.ndarray:
    """One body's water with the water the drawing drew: `seed` (where the
    render shows the body's water) and the drawn water in `inside` (the
    body's polygon), with the drawn water that continues them, as far as
    `zone` (the polygon grown by GROW_REACH_PX) and never in `keep_out`
    (grown building silhouettes). Rendered tree canopies are not kept out:
    the model draws its trees where the render has them, and water it drew
    under a canopy's rim is water.

    All masks are of one view of the raw redraw `drawing`, which must hold
    the whole zone: a body is grown once, as one piece, not frame by frame.
    A body the drawing shows no water in comes back as `seed`."""
    free = zone if keep_out is None else zone & ~keep_out
    blue = drawn_blue(drawing) & free
    core = ~waterpaint.spread(~seed, GROW_CORE_PX)
    sample = drawing[blue & core]
    if len(sample) < GROW_MIN_SAMPLE:  # a sliver of render water has no inside: the blue the drawing has in the body
        sample = drawing[blue & (seed | inside)]
    if len(sample) < GROW_MIN_SAMPLE:
        return seed
    near = np.zeros(blue.shape, bool)
    d = drawing.astype(np.int16)
    for color in _main_colors(sample):
        near |= np.abs(d - color).max(axis=2) < GROW_TOL
    drawn = blue & near
    body = _through(seed | (drawn & inside), drawn)
    h, s, v = _hsv(drawing)
    tint = drawn_blue(drawing, FRINGE_S_MIN) & free
    body |= _glints(body, (v >= GLINT_MIN_V) & (tint | (s < FRINGE_S_MIN)) & free & ~body)
    body |= waterpaint.spread(body, GROW_FRINGE_PX) & tint
    return body | (_small_holes(body) & free)


def body_windows(models, renders, masks, never, canopies, painted):
    """Each modeled body in a square window of its own, which holds all of
    it, the reach it may grow by (GROW_REACH_PX) and HALO round
    that: yields (polygon, x0, y0, span, never-repaint mask, water), the
    water where the render shows the body's (waterpaint.body_water), the
    window at (x0, y0) in mosaic px.

    models: waterpaint.body_models; never(mask view, gx, gy, span):
    never_repaint of a square view; canopies, painted: as in main_tiled.

    A body is looked at whole here because what the drawing made of it is a
    matter of what is joined to what, and a frame's view cuts a body where
    the frame ends: two frames would not agree along their border."""
    for g, median, threshold in models:
        x0, y0, x1, y1 = g.buffer(GROW_REACH_PX).bounds
        x0, y0 = int(np.floor(x0)) - HALO, int(np.floor(y0)) - HALO
        span = max(int(np.ceil(x1)) + HALO - x0, int(np.ceil(y1)) + HALO - y0)
        keep = never(masks.region(x0, y0, span, span) > 127, x0, y0, span)
        water = waterpaint.body_water([(g, median, threshold)], renders.region(x0, y0, span, span),
                                      keep | canopies(x0, y0, span, span), x0, y0, painted=painted)
        yield g, x0, y0, span, keep, water


def grown_bodies(windows, redraws, walled=()):
    """The water of the modeled bodies for "repaint_bodies": "grow":
    [(polygon, x0, y0, mask, px of render water)], the mask at (x0, y0) in
    mosaic px: where the render shows the body's water, grown into the
    water the drawing drew (grow_into_drawn). windows:
    body_windows. walled: the WKB of bodies that are not grown, the round
    tanks (round_bodies): a tank's water ends at its wall, and
    the model draws that wall as a dark ring of blues, which the growth ate
    through in places."""
    out = []
    for g, x0, y0, span, keep, water in windows:
        mask = water
        if g.wkb not in walled:
            zone = g.buffer(GROW_REACH_PX)
            mask = grow_into_drawn(water, redraws.region(x0, y0, span, span),
                                              waterpaint.rasterize_view(g, x0, y0, 1.0, span, span),
                                              waterpaint.rasterize_view(zone, x0, y0, 1.0, span, span), keep)
        if mask.any():
            out.append((g, x0, y0, mask, int(water.sum())))
    return out


# A body of whose water the drawing drew less than this in a water blue is not water in the drawing: named when
# the bodies are left as drawn, repainted with "repaint_bodies": "lost"
DRAWN_BODY_MIN_SHARE = 0.5


def bodies_as_drawn(windows, redraws) -> list:
    """What the drawing made of the bodies that "repaint_bodies": false
    leaves to it, for the report: a body, its box in mosaic px, the px of
    water the render shows of it, and the share of those the drawing drew
    in a water blue (drawn_blue). Nothing restores a body the model drew as
    lawn when the bodies are not repainted, so the report must say when it
    did. Bodies the kept frames show nothing of are left out."""
    out = []
    for g, x0, y0, span, _, water in windows:
        if water.any():
            out.append(_as_drawn(g, water, redraws.region(x0, y0, span, span)))
    return out


def _as_drawn(g, water, drawing) -> dict:
    """One body's entry of bodies_as_drawn: `water` where the render shows
    the body's water, `drawing` the same view of the raw redraw."""
    blue = water & drawn_blue(drawing)
    return {"area_px": round(g.area), "bbox": [round(v) for v in g.bounds], "render_water_px": int(water.sum()),
            "drawn_as_water": round(float(blue.sum() / water.sum()), 3)}


# "repaint_bodies": "lost" (review of Nov. 26: a reach of a creek that the
# styled model drew as paving stayed paving, because Media leaves its bodies
# as drawn). The bodies are left as with false, all but those the drawing
# lost, and a lost body is repainted where true repaints it: where the
# render shows its water, inside its own polygon. Not as "grow" does: growing
# follows the blues of the drawing up to GROW_REACH_PX past the polygon, and
# of a lost body the drawing is no witness (what blue it has there is by the
# rule not the body's water, and drawn_blue is wide enough for the model's
# shaded paving), while the drawn water of the next body may lie within
# that reach (the model draws a body 2 to 8 px wider than rendered) and
# must stay as it is. So a body drawn in part, and wider than rendered,
# keeps the model's blue outside the render's water, as it does with true.
#
# Three things a lost body does not share with a body that true repaints
# (the round's second review, Nov. 26):
# - Where the build paints its water, the body's water is the painted water
#   the render shows of it, for the judging and for the paint (by_the_paint).
#   The lost reach's polygon is the fetched water file's, 34 px across; the
#   build confirmed and painted 11 px of that, and the body's colour model
#   is the photo's dark bank beside it (85/89/82, threshold 40). By that
#   model the reach had 2,485 px of water, 540 of them painted: the repaint
#   was a slate band three times as wide as the creek the render shows, and
#   had the model drawn the painted creek pixel for pixel, as it drew the
#   next reach, the share would have been 0.22 and the reach lost all the
#   same.
# - It is painted in the base colour alone, without shore band and ripple
#   dashes (as a round tank is with "repaint_round_plain"): the water the
#   drawing drew itself is flat, and on a creek 11 px across the 4 px band
#   takes most of the water (four fifths of the reach were band, 36 levels
#   darker than the creek's next reach as the model drew it).
# - In a bridge band, and in a modeled bridge's members zone, nothing of it
#   is painted: there the repaint keeps what the drawing drew as river, told
#   by the river's drawn colours round the band, and a lost body has none
#   (what the drawing has in its place is land, and a grey road beside grey
#   paving passed for river). Nor do its pixels count as drawn river for
#   the bands of other frames (the bank).


# A colour model's threshold that no colour is within: waterpaint.body_water
# then takes the pixels in the build's painted colours and no others
PAINT_ALONE = 0.0


def by_the_paint(models, windows_of) -> list:
    """The colour models as "repaint_bodies": "lost" takes them: a body of
    which the render shows water the build painted (waterpaint.painted_test,
    an area with "water_paint") is that painted water and no more, so its
    model comes back with the threshold PAINT_ALONE; a body the render
    shows no painted water of keeps its model, as does every body of an
    area that paints none. windows_of(models): body_windows of them.

    The build paints the water it confirmed, and that is what the render
    shows as water. A body's polygon can be wider (the fetched water file
    maps a creek with its bed), and its colour model then learns the bed:
    see the notes above."""
    alone = [(g, median, PAINT_ALONE) for g, median, _ in models]
    return [paint if water.any() else model
            for model, paint, (_, _, _, _, _, water) in zip(models, alone, windows_of(alone))]


# What a lost body's entry says of tints (review of round R2b, Nov. 26). DRAWN_BLUE is a test of water blues, and
# a water the drawing drew in a colour outside it is lost by the rule and painted over inside its own outline.
# Media's two pools, drawn into the styled drawing 2 px wider than rendered, were lost and repainted as a slate
# core in a ring of the drawn colour when drawn in the styled model's creek tone a little greyer (126/143/145,
# saturation 0.13), in a greenish teal (70/170/145, hue 165), a grey blue (150/163/172), a navy (22/34/60, value
# 0.24) or the model's glint white (227/247/253); and that model's own creek is at the test's border (124/145/148
# at a frame's edge: saturation 0.19 at the median, 18 of its 43 px outside the test). A wider test is not the
# answer without a trial of its own: with any blue tint taken for water, the reach that the drawing
# qwen_joint_light8_nolora_t2_inside drew as a dark road (83/84/89, saturation 0.07), and that "lost" rightly
# repaints, would count as drawn. So the judging is as it was, and the entry of every repainted body says what
# share of its water the drawing drew in any blue or teal tint (TINT: wider than DRAWN_BLUE in hue and
# saturation, and without its floor of value). main_tiled prints a line for the bodies of which that is
# DRAWN_BODY_MIN_SHARE or more, to be looked at before tiles are cut from the stage: a test that wide would have
# kept them. Not every one of them is a water the drawing drew (the dark road is tinted too), and a body drawn
# as paving or as lawn has no tint at all (Media's three lost waters: 0.0).
TINT = {"h": (150.0, 250.0), "s_min": FRINGE_S_MIN}


def tinted(rgb) -> np.ndarray:
    """Which pixels have any blue or teal tint (TINT): every blue a drawing
    may use for water (drawn_blue) and the paler, greener and darker ones
    beside them. No test of water: for the report of a lost body alone."""
    h, s, _ = _hsv(rgb)
    return (h >= TINT["h"][0]) & (h <= TINT["h"][1]) & (s >= TINT["s_min"])


def _in_a_tint(water, drawing) -> dict:
    """For a lost body's entry: {"drawn_in_a_tint": the share of its water
    (`water` and `drawing` as _as_drawn takes them) that the drawing drew
    in any blue or teal tint (tinted)}, rounded as "drawn_as_water" is and
    never under it."""
    return {"drawn_in_a_tint": round(float((water & tinted(drawing)).sum() / water.sum()), 3)}


def lost_bodies(windows, redraws, painted=()) -> list:
    """The bodies judged for "repaint_bodies": "lost": [(polygon, entry,
    lost)], the entry as bodies_as_drawn reports a body, with "water_by":
    "paint" for a body whose water is the build's painted water (its WKB
    in `painted`: by_the_paint) and "colour" for one told by its colour
    model; and lost: did the drawing draw less than DRAWN_BODY_MIN_SHARE of
    the body's water in a water blue? The share is the entry's, rounded as
    it is there, so that the report shows the number that was decided on.
    A lost body's entry also holds "drawn_in_a_tint" (_in_a_tint), which
    decides nothing.

    A body is judged whole, as it is reported: one drawn as water in one
    frame and as lawn in the next is lost, or kept, in both.

    Only pixels that a frame of the drawing shows are counted
    (FrameReader.shown). A body's window reaches past the kept frames,
    where the readers give black, and the colour model of a dark body takes
    black for its water: counted, a body half outside the frames and drawn
    as water in all that the frames show of it would be lost.
    (bodies_as_drawn, which only reports, does count them.)"""
    out = []
    for g, x0, y0, span, _, water in windows:
        water = water & redraws.shown(x0, y0, span, span)
        if water.any():
            drawing = redraws.region(x0, y0, span, span)
            entry = {**_as_drawn(g, water, drawing), "water_by": "paint" if g.wkb in painted else "colour"}
            lost = entry["drawn_as_water"] < DRAWN_BODY_MIN_SHARE
            out.append((g, {**entry, **_in_a_tint(water, drawing)} if lost else entry, lost))
    return out


# "lost" and the bodies without a colour model (round R2, Nov. 26). A body gets no colour model when it is too
# narrow or too small for one after waterpaint.BODY_ERODE_PX, or does not read as one surface, and such a body
# stayed as drawn in every setting, lost or not. In the first styled drawing of Media that left four mapped
# waters lost: a brook (243 px of painted water in the render, drawn as a grey path), two pools (273 and 162 px,
# drawn as paving and as lawn) and a pair of basins (45 px, drawn as a path). Where the build paints its water
# such a body has a water that can be told all the same: the painted water the render shows of it, which is all
# that a body with a model is taken by there (by_the_paint). With "lost" it is judged by that water, and one the
# drawing lost is repainted there as every lost body is: its colour model is the paint alone (paint_alone), and
# from there on main_tiled knows no difference (the base colour alone, nothing in a bridge band or a members
# zone, no witness of the river's colours, nothing under a canopy or on the never-repaint mask). An area that
# paints no water has nothing to tell such a body's water by and leaves it as drawn.
#
# Two rules are this body's own, both because its water is a few pixels across:
# - It is judged in its polygon, not pixel for pixel: lost when the water blue the drawing has anywhere in the
#   polygon, off buildings and canopies, comes to under DRAWN_BODY_MIN_SHARE of the painted water. (A body
#   that is drawn pixel for pixel is drawn by this rule too: its painted water lies in its polygon.) The model
#   does not place a thing to the pixel, it drew Media's pool and pond 2 to 8 px wider than rendered; a basin
#   5 px across that it draws 3 px beside the render's is under half drawn where the render shows it, and
#   would be painted a second time, half over the first. Of Media's five such bodies the four lost ones have
#   no blue pixel in their polygons; the fifth has 25 of its 43 px of water drawn blue and 30 blue px in its
#   polygon. A body with a colour model is judged as it was, pixel for pixel (lost_bodies): it is the larger
#   kind, with a core of some 200 px that lies 5 px inside its outline.
# - It is judged only when the render shows its painted water as an area: when a square of
#   waterpaint.PAINT_MIN_WIDTH_PX px fits into that water somewhere, the width from which the invented-water
#   pass takes painted water for an area (shown_as_area; the square stands along the pixel rows, so a water
#   that runs diagonally must be wider across than one along the rows: the note at NO_AREA). Otherwise it is
#   not judged, and the report says so: pixels in the paint's colours
#   that are nowhere an area are no water of which one could say that the drawing drew it or lost it, and none
#   to paint into a drawing. The paint's colours are told with a tolerance made for areas
#   (waterpaint.painted_water), and on a water a few pixels across the photo's JPEG and the renderer's
#   resampling take most of its pixels out of them. Of Media's brook, some 3 px across in the render, 243 px
#   are in the painted colours, in 29 pieces of at most 44 px into which no square of 3 px fits; of the basin
#   a sliver of 45 px, 3 to 5 px wide, beside a canopy. The round's first trial judged from 25 px of painted
#   water and repainted both: the brook was a row of slate specks along the grey path the drawing has in its
#   place, the basin a sliver at a tree's edge, and neither read as water (trial of Nov. 26). The two pools,
#   273 and 162 px, each one piece that a square of 9 and of 7 px fits into, are judged.


def shown_as_area(water) -> bool:
    """Does a mask of painted water hold an area: is it somewhere
    waterpaint.PAINT_MIN_WIDTH_PX wide in both directions (does a square of
    that side fit into it)? The test by which waterpaint.painted_areas
    keeps a piece of painted water: its opening starts with this erosion.
    Nothing beyond the mask's edge counts as water (the filter would repeat
    the edge's pixels there)."""
    k = waterpaint.PAINT_MIN_WIDTH_PX
    img = Image.fromarray(np.pad(np.asarray(water, bool), k // 2).astype(np.uint8) * 255)
    return bool((np.asarray(img.filter(ImageFilter.MinFilter(k))) > 127).any())


# Why a body without a colour model is not judged, for the report, in the words of what shown_as_area asks: a
# square that stands along the pixel rows. ("5 px wide" said less: a band that runs diagonally holds no such
# square until it is 9 px along the rows, 6.4 px across. Review of round R2b; Media's waters are far from that
# range: the brook's widest square is 1 px, the basins' 3, the pools' 7 and 9.)
NO_AREA = (f"no colour model, and no painted water in the render that a square of {waterpaint.PAINT_MIN_WIDTH_PX} px "
           "fits into")


# "lost" and a brook (round P2, Nov. 26). The rule of the area left Media's brook a grey path: mapped in the fetched
# water file, 4,444 px of polygon some 790 px long and 5.6 px across, shown by the render as a dark blue line
# 3 px across of which 243 px in 29 crumbs are in the painted colours, and drawn by the styled model as a path
# of one grey (122/123/122 at the median where the render has the painted water), some 6 px across, where the
# render has the brook. Three ways to give it back were tried on that drawing (trial of Nov. 26, the stages
# water_brook1 to water_brook3 of the run qwen_joint_light8_media_r16_v1_t4_inside):
# - the crumbs grown through a looser test of the paint's colours inside the polygon: 1,202 px in 11 dashes
#   at 16 counts off the paint's line, 3,001 px in 3 pieces at 32, in either case a blue line 3 to 4 px across
#   inside the grey path: dashes, or a brook with the path's grey beside it;
# - the polygon itself, off buildings and rendered canopies (4,012 px): one brook, with the polygon's outline
#   where the drawing has the path's, so slivers of the grey path beside the blue, an arm of blue over the open
#   ground where the drawing has none, and one along the edge of a road;
# - what the drawing drew in the brook's place, recoloured: one brook of 3,714 px in the model's own hand.
# The third is built. A body without a colour model whose painted water is no area is judged all the same when
# it is a line the render shows painted water along:
# - a line (is_line): nowhere LINE_MAX_WIDTH_PX across (no square of that side fits into its polygon), and at
#   least LINE_MIN_LENGTH_PX long (the smallest circle round it is that much across). Media's brook: no square
#   of 13 px fits into it, and its circle is 411 px across. The right basin of the pair (224 px on the map,
#   a circle of 21 px, a sliver of 45 px of painted water beside a canopy) is no line and stays as it was,
#   not judged, and the left one (183 px) is no body: a basin is no brook, and a stretch of some 20 px of
#   whatever the drawing has in its place, recoloured, would be a mark;
# - painted water along it (along_line): at least LINE_MIN_ALONG of the polygon, where a frame shows it off
#   the never-repaint mask and the rendered canopies, lies within LINE_EVIDENCE_PX of painted water. The
#   brook: 0.972 within 16 px (0.605 within 4, 0.793 within 8), so its crumbs are nowhere 32 px apart. A bed
#   with one painted pool at its end has water there and not along it.
# Such a body is lost by the rule of every body without a colour model (the water blue the drawing has in its
# polygon is under DRAWN_BODY_MIN_SHARE of the painted water: the brook has none; a drawing that drew the
# brook blue keeps it as drawn). A lost one is not repainted where the render shows its painted water, which
# is the crumbs, but where the drawing drew a line in its place (drawn_line):
# - the colour the drawing has where the render shows the painted water (the median: a line's colour as long
#   as half of that water lies on the line; 208 of the brook's 243 px do) is the colour of what it drew there,
#   and a pixel within LINE_TOL of it is of that thing. Beside Media's path the road it runs into (128 to 130)
#   is 8 counts off, the shaded ground (143/127/101) 21 and the open ground (157/131/106) 35. From 12 to 20
#   counts the brook comes out as one piece (3,177 to 4,248 px, the path's antialiased edge more or less with
#   it) and nothing of the road. Below that the path breaks up: at 10 a second piece of 144 px lies at the
#   road (it is no part of the one line and is not painted; the line has 2,811 px), and at 8 there are four
#   pieces, of which the one that runs along most runs along 0.52 of the brook: nothing is repainted (before
#   the rule of the one line, below, all 2,689 px were, 398 of them in one piece on and beside the road).
#   Above it the ground comes in: at 22 the shaded ground beside the line joins it, 533 px in one piece, and
#   the line still passes, along 0.81; at 24 the line breaks down (it runs along 0.47 of the brook, and
#   nothing is repainted). The room above the built 16 is 4 counts, the room below it 6 (measured again with
#   the rule as it stands, Nov. 26, after the review of round P2);
# - not where that colour is an area and no line: where a square of LINE_MAX_WIDTH_PX fits into the pixels of
#   that colour, and within LINE_AREA_REACH_PX of such a place. The brook's last 60 px run along a road that
#   the model drew in the path's grey, 25 px across and more, with the brook as a lobe of it some 19 px long:
#   recoloured as far as the polygon reaches, it was a blue blot on the road with the polygon's outline
#   (stage water_brook3a). The pool at the brook's head, the widest the drawn line is (a square of 13 px
#   fits into it), is the brook's. The open ground, where a drawing drew that in the brook's place, is an
#   area everywhere and gives nothing;
# - joined to the painted water through such pixels, inside the polygon grown by LINE_REACH_PX (the model
#   draws a thing wider than the map has it and a few px beside; 800 of the brook's 3,714 px lie outside its
#   polygon), and never on the never-repaint mask. Rendered canopies are not kept out, as in grow_into_drawn:
#   what the drawing shows as the path under a canopy's rim is the path (14 px of the brook);
# - of the pieces only those that hold an area (shown_as_area): a sliver left at a cut is no brook.
# And only when that line runs along the body as the painted water must (along_line again, of the drawn line:
# LINE_MIN_ALONG; the brook 0.915: its last arm, at the road, and its first 60 px, towards the wood, the
# drawing did not draw as a line): a drawing that has a line along a quarter of the brook has a dash to
# recolour, and one that drew open ground in the brook's place has nothing. Then the body is named as not
# judged, with the reason and both shares, and stays as drawn. A line is painted in the base colour alone, as
# every lost body is, and nothing of it in a bridge band or a members zone. It is found once, in a window that
# holds all of it, and each frame is given its part (pieces_in_view): a frame's view would cut the line where
# the frame ends.
#
# ONE line (review of round P2, Nov. 26). What the drawing drew is taken as one continuous piece: of the
# pieces drawn_line gives, the one that runs along most of the body (one_line) must run along LINE_MIN_ALONG
# of it by itself, and it alone is painted. Where a drawing has a lawn or tree canopies at the crumbs, the
# pixels of the median colour that the rule of the area leaves are a scatter, and several pieces of it
# together came to the 0.75: the real brook's polygon and crumbs, laid over 655 other places of drawing 4 on
# a grid of 192 px, were repainted in two of them, and in two more on a finer grid: 1,213 to 3,322 px of
# blue speckle in 2 to 6 pieces on a lawn and on drawn canopies, their shares 0.80 to 0.95 together and
# 0.16 to 0.51 for the piece that ran along most. The brook itself is one piece, along 0.915.
#
# A line with one wide crumb (the same review). A line whose painted water held an area anywhere (one pool
# of 5 x 5 px on a brook of crumbs) went by the rule of the area and was repainted at its painted water:
# the specks again, with the path left grey beside them. A line goes by the rule of the area only when the
# painted water that is an area (its opening by waterpaint.PAINT_MIN_WIDTH_PX) runs along LINE_MIN_ALONG of
# it by itself, a canal the render shows painted from end to end; otherwise by the rules of the line above.
# Media's brook holds no such water (the widest square in its painted water is 2 px).
LINE_MAX_WIDTH_PX = 15
LINE_MIN_LENGTH_PX = 60
LINE_EVIDENCE_PX = 16
LINE_MIN_ALONG = 0.75
LINE_TOL = 16
LINE_AREA_REACH_PX = 16
LINE_REACH_PX = 8
# Why a line is not judged, for the report (the share that decided stands in the entry under "line")
NO_WATER_ALONG = f"no colour model, a line, and painted water in the render along under {LINE_MIN_ALONG:.0%} of it"
NO_LINE_DRAWN = ("no colour model, a line with painted water along it in the render, and no line in the drawing "
                 f"along {LINE_MIN_ALONG:.0%} of it")


def _opened(mask, k) -> np.ndarray:
    """The places of a mask that a square of k px (odd) fits into: its
    opening by that square. Nothing beyond the mask's edge counts as part
    of it, as in shown_as_area, which asks whether there is such a place."""
    img = Image.fromarray(np.pad(np.asarray(mask, bool), k // 2).astype(np.uint8) * 255)
    out = np.asarray(img.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))) > 127
    return out[k // 2:out.shape[0] - k // 2, k // 2:out.shape[1] - k // 2]


def is_line(g) -> bool:
    """Is a mapped water (a polygon in mosaic px) a line, a brook: nowhere
    LINE_MAX_WIDTH_PX across and at least LINE_MIN_LENGTH_PX long (the
    notes above)? Across: does a square of that side fit into the polygon,
    rastered as the repaint rasters it. Long: the smallest circle round
    it, which a winding brook fills as little as a straight one."""
    from shapely import minimum_bounding_radius

    if 2 * float(minimum_bounding_radius(g)) < LINE_MIN_LENGTH_PX:
        return False
    x0, y0, x1, y1 = g.bounds
    x0, y0 = int(np.floor(x0)), int(np.floor(y0))
    inside = waterpaint.rasterize_view(g, x0, y0, 1.0, int(np.ceil(x1)) - x0, int(np.ceil(y1)) - y0)
    return not _opened(inside, LINE_MAX_WIDTH_PX).any()


def along_line(mask, free) -> float:
    """How much of a line a mask runs along: the share of `free` (the
    line's polygon where a frame shows it, off the never-repaint mask and
    the rendered canopies) that lies within LINE_EVIDENCE_PX of `mask`,
    rounded as the report shows it. 0.0 for a line of which the frames
    show nothing free."""
    n = int(free.sum())
    return round(float((waterpaint.spread(mask, LINE_EVIDENCE_PX) & free).sum() / n), 3) if n else 0.0


def drawn_line(water, drawing, zone, keep_out) -> np.ndarray:
    """What the drawing drew in a line's place (the notes above): the
    pixels of `drawing` within LINE_TOL of the colour it has where the
    render shows the line's painted water (`water`; the median), without
    the places where that colour is an area, joined to that water inside
    `zone` (the polygon grown by LINE_REACH_PX) and never in `keep_out`
    (the never-repaint mask, and what no frame shows); of the pieces those
    that hold an area. All masks are of one view of the raw redraw, which
    holds the whole zone and LINE_AREA_REACH_PX + LINE_MAX_WIDTH_PX round
    it. Empty when the drawing has no line there."""
    if not water.any():
        return np.zeros(water.shape, bool)
    colour = np.median(drawing[water], axis=0)
    near = (np.abs(drawing.astype(np.int16) - colour).max(axis=2) < LINE_TOL) & ~keep_out
    line = near & ~waterpaint.spread(_opened(near, LINE_MAX_WIDTH_PX), LINE_AREA_REACH_PX)
    line = _through(water & line, line & zone)
    labels, _ = _pieces(line)
    kept = np.unique(labels[_opened(line, waterpaint.PAINT_MIN_WIDTH_PX)])
    return line & np.isin(labels, kept[kept > 0])


def one_line(mask, free) -> tuple:
    """Of what the drawing drew in a line's place (drawn_line, which may give
    several pieces) the ONE piece that runs along most of the line, and the
    share it runs along (along_line, with `free` as there): (that piece,
    the share). Of two that run along the same share the one with more
    pixels. (An empty mask, 0.0) when there is no piece, or none that runs
    along any of the line."""
    labels, sizes = _pieces(mask)
    best, share = np.zeros(mask.shape, bool), 0.0
    for i in np.argsort(-sizes[1:], kind="stable") + 1:
        piece = labels == i
        along = along_line(piece, free)
        if along > share:
            best, share = piece, along
    return best, share


def paint_alone(shapes) -> list:
    """Colour models for bodies that have none, in an area that paints its
    water: [(polygon, no colour, PAINT_ALONE)], by which
    waterpaint.body_water takes a body's pixels in the painted colours and
    no others (nothing is within the threshold, so the colour is never
    compared)."""
    return [(g, np.zeros(3), PAINT_ALONE) for g in shapes]


def lost_without_model(shapes, windows_of, redraws, canopies) -> tuple:
    """The bodies without a colour model as "repaint_bodies": "lost" judges
    them where the build paints its water (the notes above): ([(polygon,
    entry, lost)], [the entries of those that are not judged], [the lost
    lines, each with its water: below]). shapes: body_shapes without the
    bodies that have a model; windows_of: as by_the_paint; canopies: as in
    main_tiled.

    A body's water is the painted water the kept frames show of it. Its
    entry is as lost_bodies gives one, "water_by": "paint", with
    "colour_model": false and "drawn_in_polygon_px": the px of water blue
    (drawn_blue) the drawing has in the body's polygon where a frame shows
    it, off the never-repaint mask and the rendered canopies. lost: is that
    under DRAWN_BODY_MIN_SHARE of "render_water_px"? Both numbers of the
    decision are whole and stand in the entry. A lost body's entry also
    holds "drawn_in_a_tint", as lost_bodies gives it.

    Not judged, with the reason under "why" (_not_judged): a body of which
    the frames show no painted water that is an area (shown_as_area), in
    crumbs or none at all. Bodies no kept frame shows are left out, as
    everywhere.

    A line whose painted water is no area but lies along it (the notes at
    LINE_MAX_WIDTH_PX) is judged too, by the same rule, and its entry
    holds "line": {"painted_along": the share of along_line}. So is a line
    whose painted water is an area somewhere and not along it: a line goes
    by the rule of the area only when the painted water that is an area
    runs along LINE_MIN_ALONG of it by itself. A lost one comes third:
    [(polygon, x0, y0, mask, px of painted water)], the mask at (x0, y0)
    in mosaic px the one piece of what the drawing drew in its place that
    runs along most of it (drawn_line, one_line), as pieces_in_view takes
    the grown bodies; its entry's "line" also holds "drawn_along", the
    share that one piece runs along. A line with painted water along too
    little of it, or with no one such line in the drawing, is not judged,
    with its own reason and the shares."""
    judged, few, lines = [], [], []
    for g, x0, y0, span, keep, water in windows_of(paint_alone(shapes)):
        shown = redraws.shown(x0, y0, span, span)
        inside = waterpaint.rasterize_view(g, x0, y0, 1.0, span, span) & shown
        if not inside.any():
            continue
        water, drawing = water & shown, redraws.region(x0, y0, span, span)
        area = shown_as_area(water)
        line = bool(water.any()) and is_line(g)
        if not area and not line:
            few.append(_not_judged(g, water, drawing, NO_AREA))
            continue
        free = inside & ~keep & ~canopies(x0, y0, span, span)
        if area and line:
            # one wide crumb does not make a brook of crumbs an area: the painted water that is one must run along it
            area = along_line(_opened(water, waterpaint.PAINT_MIN_WIDTH_PX), free) >= LINE_MIN_ALONG
        told = None if area else {"painted_along": along_line(water, free)}
        if told and told["painted_along"] < LINE_MIN_ALONG:
            few.append({**_not_judged(g, water, drawing, NO_WATER_ALONG), "line": told})
            continue
        blue = free & drawn_blue(drawing)
        entry = {**_as_drawn(g, water, drawing), "water_by": "paint", "colour_model": False,
                 "drawn_in_polygon_px": int(blue.sum())}
        lost = entry["drawn_in_polygon_px"] < DRAWN_BODY_MIN_SHARE * entry["render_water_px"]
        if told and lost:
            zone = waterpaint.rasterize_view(g.buffer(LINE_REACH_PX), x0, y0, 1.0, span, span)
            mask, told["drawn_along"] = one_line(drawn_line(water, drawing, zone, keep | ~shown), free)
            if told["drawn_along"] < LINE_MIN_ALONG:
                few.append({**_not_judged(g, water, drawing, NO_LINE_DRAWN), "line": told})
                continue
            lines.append((g, x0, y0, mask, int(water.sum())))
        if told:
            entry["line"] = told
        judged.append((g, {**entry, **_in_a_tint(water, drawing)} if lost else entry, lost))
    return judged, few, lines


def _not_judged(g, water, drawing, why) -> dict:
    """One entry of the report's "not_judged": a mapped water, the px of
    painted water the kept frames show of it (`water`; with the share of
    them the drawing drew blue when there are any), and why "lost" does not
    judge it."""
    if water.any():
        return {**_as_drawn(g, water, drawing), "why": why}
    return {"area_px": round(g.area), "bbox": [round(v) for v in g.bounds], "render_water_px": 0, "why": why}


def bodies_not_judged(shapes, windows_of, redraws, why) -> list:
    """The report's entries (_not_judged) for mapped water that
    "repaint_bodies": "lost" cannot judge at all, for the one reason `why`:
    the polygons too small for bodies (small_shapes), and, in an area that
    paints no water, the bodies without a colour model, of whose water the
    render then shows nothing this script can tell. Each stays as drawn in
    every setting, lost or not, and the report of the bodies must not read
    as if it held all the mapped water (Media, Nov. 26). windows_of: as
    by_the_paint; "render_water_px" is the painted water the kept frames
    show, none in an area that paints none. Those no kept frame shows are
    left out."""
    out = []
    for g, x0, y0, span, _, water in windows_of(paint_alone(shapes)):
        shown = redraws.shown(x0, y0, span, span)
        if (waterpaint.rasterize_view(g, x0, y0, 1.0, span, span) & shown).any():
            out.append(_not_judged(g, water & shown, redraws.region(x0, y0, span, span), why))
    return out


def pieces_in_view(grown, gx, gy, span) -> list:
    """[(polygon, mask)] of the grown bodies (grown_bodies) that reach into
    a span x span view at (gx, gy), as body_pieces gives them."""
    out = []
    for g, x0, y0, mask, _ in grown:
        h, w = mask.shape
        ax, ay, bx, by = max(gx, x0), max(gy, y0), min(gx + span, x0 + w), min(gy + span, y0 + h)
        if ax < bx and ay < by and mask[ay - y0:by - y0, ax - x0:bx - x0].any():
            piece = np.zeros((span, span), bool)
            piece[ay - gy:by - gy, ax - gx:bx - gx] = mask[ay - y0:by - y0, ax - x0:bx - x0]
            out.append((g, piece))
    return out


def river_water(render, nhd, bmask, median, threshold):
    """waterpaint.water_mask, or no water at all when the area gave no river
    color (median None: no frame shows enough river to sample)."""
    if median is None:
        return np.zeros(nhd.shape, bool)
    return waterpaint.water_mask(render, nhd, bmask, median, threshold)


def main_tiled(cfg, args, frame, cam, frames):
    """Frame-by-frame repaint for large areas. Each frame is processed with a
    HALO of its neighbors so shore bands and ripples continue across frame
    edges; the color model is sampled from all frames first."""
    size = cfg["camera"]["frame_px"]
    x_origin, y_origin = mosaic_origin(frames)
    out_dir = area_dir(cfg, "postprocessed", args.prompt, args.stage)
    renders = FrameReader(area_dir(cfg, "renders"), frames, size)
    masks = FrameReader(area_dir(cfg, "masks"), frames, size, "L")
    redraw_dir = area_dir(cfg, "redraws", args.prompt)
    known = known_for(cfg, args)
    if known and args.stage != DEFAULT_STAGE:
        # Before anything is written: the band repaint below has one folder, whatever the stage is called
        raise SystemExit(f"--stage {args.stage}: a region run also repaints the known band into water_band/, which "
                         f"the tile builder reads; only the stage {DEFAULT_STAGE} is written for a region run")
    out_dir.mkdir(parents=True, exist_ok=True)
    if known:
        names = [k["cfg"]["name"] for k in known]
        prompt = known[0]["prompt"]
        found = sorted(p.parts[-5] for p in (REPO_ROOT / "output").glob(f"*/postprocessed/{prompt}/water_band/report.json"))
        sources = known_sources(frames, [(k["cfg"]["name"], k["frames"]) for k in known], prompt, known[0]["stage"],
                                REPO_ROOT, override_from=names + [a for a in found if a not in names + [cfg["name"]]])
        missing = [str(p) for _, _, p in sources.values() if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} finished known frames missing, e.g. {missing[:3]}")
        redraws = FrameReader(redraw_dir, frames, size,
                              paths=redraw_paths(frames, redraw_dir, known_paths={n: p for n, (_, _, p) in sources.items()}))
        root, (ox, oy) = ripple_reference(cfg, args, known)
        todo = frames_to_write(frames, redraw_dir)
        per_area = {a: sum(1 for o, _, _ in sources.values() if o == a) for a in names}
        print(f"region run next to {', '.join(names)}: {len(todo)} frames to repaint, {len(sources)} known-band frames "
              f"({per_area}); ripples in {root}'s coordinates, offset ({ox}, {oy}) px")
    else:
        redraws = FrameReader(redraw_dir, frames, size)
        ox, oy = 0, 0
        todo = frames
    river = repaints_river(cfg)
    nhd_geom = waterpaint.nhd_geometry(cfg, frame, cam, x_origin, y_origin) if river else Polygon()
    nd_geom = nodata.nodata_geometry(cfg, frame, cam, x_origin, y_origin)
    protect_geom = protect_for(cfg, frame, cam, x_origin, y_origin)
    bridge_geom = bridges_for(cfg, frame, cam, x_origin, y_origin)
    deck_geom = decks_for(cfg, frame, cam, x_origin, y_origin)
    struct_geom, members_geom = structure_zones_for(cfg, frame, cam, x_origin, y_origin)

    # Color model of open water from the render, sampled across all frames
    samples = []
    for f in frames:
        gx, gy = f.col * size, f.row * size
        nhd = waterpaint.rasterize_view(nhd_geom, gx, gy, 1.0, size, size)
        if nhd.sum() < 5000:
            continue
        core = np.asarray(Image.fromarray(nhd.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(31))) > 127
        b = waterpaint.grow(masks.frame(f.col, f.row) > 127)
        samples.append(renders.frame(f.col, f.row)[core & ~b][::7])
    if sum(len(s) for s in samples):
        sample = np.concatenate(samples).astype(int)
        median = np.median(sample, axis=0)
        typical = np.median(np.abs(sample - median).max(axis=1))
        threshold = max(30.0, 4.0 * float(typical))
    else:
        # No frame shows 5,000 px of river (a town with a brook, or no NHD
        # file): there is no river color to learn, and none is repainted
        median = threshold = None
    # Mapped water outside NHD (City PWD polygons, e.g. the Manayunk Canal),
    # each with its own color model (pixelmedia.waterpaint.body_models)
    pwd = waterpaint.water_geometry(cfg, frame, cam, x_origin, y_origin, "water")
    # Golf water hazards (OSM) count as water bodies too: the body model's
    # uniform-surface test keeps only those the 2024 aerial shows as water
    hz = waterpaint.golf_hazard_geometry(cfg, frame, cam, x_origin, y_origin)
    pwd = unary_union([pwd, hz]) if not hz.is_empty else pwd
    # Open water the scene build found and confirmed (Media: a pond, a pool,
    # clarifier tanks; data/processed/<area>_water_bodies.geojson). The build
    # paints them a water color in the ground photo, so each reads as one
    # surface and gets its own model like any other body
    built = waterpaint.water_bodies_geometry(cfg, frame, cam, x_origin, y_origin)
    pwd = unary_union([pwd, built]) if not built.is_empty else pwd
    how, plain_on = repaints_bodies(cfg), round_plain(cfg)  # the area's settings of the bodies
    pwd_polys = [] if pwd.is_empty else list(getattr(pwd, "geoms", [pwd]))
    canopies = scene_canopies(cfg, cam, x_origin, y_origin, size) if pwd_polys else None
    # The colours the build painted its water with, for an area that paints it ("water_paint"): inside a
    # body they are water whatever the body's own model says
    painted = waterpaint.painted_test(cfg)

    def no_water(gx, gy, w, h):
        """Buildings (grown) and rendered tree canopies: never body water."""
        return waterpaint.grow(masks.region(gx, gy, w, h) > 127) | canopies(gx, gy, w, h)

    bodies = waterpaint.body_models(
        pwd_polys, nhd_geom,
        ((f.col * size, f.row * size, renders.frame(f.col, f.row), no_water(f.col * size, f.row * size, size, size))
         for f in frames), painted=painted) if pwd_polys else []
    # The round tanks, found among every mapped body, with a colour model or without: a tank is round
    # together with its other half, whether or not that half got a model (and with "lost" a body without
    # one can be repainted, so the tanks are looked for also where no body has a model)
    shapes = body_shapes(pwd_polys, nhd_geom) if (bodies or how == "lost") and how is not False \
        and (how == "grow" or plain_on) else []
    tanks = {g.wkb for g, tank in zip(shapes, round_bodies(shapes, cam)) if tank}
    plain_shapes = tanks if plain_on else set()
    grown = as_drawn = restored = not_judged = None
    no_model = set()  # with "lost": the WKB of the lost bodies that have no colour model, for the report
    lines = []  # with "lost": the lost lines (a brook), each with what the drawing drew in its place (drawn_line)

    def windows_of(models):
        """body_windows of colour models, with this area's never-repaint rule, canopies and painted colours."""
        return body_windows(models, renders, masks,
                            lambda view, gx, gy, span: never_repaint(view, protect_geom, struct_geom, gx, gy, span,
                                                                     members_geom),
                            canopies, painted)

    if how == "lost" and pwd_polys:
        # Left as the model drew them, all but the bodies it lost: only those keep their colour model
        # (where the build paints its water: the painted water alone, by_the_paint), and are repainted
        # below where any body is when the bodies are repainted. restored: their report entries by
        # polygon, each with the px painted and the frames they were painted in
        modeled = {g.wkb for g, _, _ in bodies}
        rest = [g for g in body_shapes(pwd_polys, nhd_geom) if g.wkb not in modeled]
        bodies = by_the_paint(bodies, windows_of)
        judged = lost_bodies(windows_of(bodies), redraws, {g.wkb for g, _, t in bodies if t == PAINT_ALONE})
        # The mapped water without a colour model. Where the build paints its water the bodies among it are
        # judged by that paint, after the others, and the lost ones join `bodies` with the paint alone for
        # their model (lost_without_model). What cannot be judged is named in the report, each with why.
        # A lost line is no body of `bodies`: its water is not the painted water the render shows, but what
        # the drawing drew in its place, kept whole in `lines` and cut to each frame's view below
        if painted is not None:
            more, not_judged, lines = lost_without_model(rest, windows_of, redraws, canopies)
            judged += more
            no_model = {g.wkb for g, _, gone in more if gone}
            as_line = {g.wkb for g, _, _, _, _ in lines}
            bodies += paint_alone([g for g, _, gone in more if gone and g.wkb not in as_line])
        else:
            not_judged = bodies_not_judged(rest, windows_of, redraws,
                                           "no colour model, and the area's build paints no water")
        not_judged += bodies_not_judged(small_shapes(pwd_polys, nhd_geom), windows_of, redraws,
                                        f"under {waterpaint.BODY_MIN_SAMPLES} px on the map: no body for the repaint")
        as_drawn = [entry for _, entry, gone in judged if not gone]
        restored = {g.wkb: {**entry, "repainted_px": 0, "frames": []} for g, entry, gone in judged if gone}
        bodies = [model for model in bodies if model[0].wkb in restored]
    elif bodies and how is not True:
        if how == "grow":
            grown = grown_bodies(windows_of(bodies), redraws, walled=tanks)
        else:
            # Left as the model drew them: nothing below repaints a body, and the report says what the
            # drawing shows where the render has their water
            as_drawn, bodies = bodies_as_drawn(windows_of(bodies), redraws), []

    repainted = cleared = 0
    # Drawn-river samples by frame, for frames whose river lies wholly inside
    # bridge bands (pixelmedia.bridges.SampleBank; Nov. 8): those are set
    # aside and repainted last, with colors from the nearest frames
    bank = bridges.SampleBank()
    deferred, no_sample = [], []

    def repaint_frame(f, defer_ok):
        """Repaint one frame and write it; returns False (nothing written)
        when defer_ok and its bridge bands have no drawn river nearby."""
        nonlocal repainted, cleared
        gx, gy = f.col * size - HALO, f.row * size - HALO
        span = size + 2 * HALO
        render = renders.region(gx, gy, span, span)
        bmask = never_repaint(masks.region(gx, gy, span, span) > 127, protect_geom, struct_geom, gx, gy, span,
                              members_geom)
        nhd = waterpaint.rasterize_view(nhd_geom, gx, gy, 1.0, span, span)
        water = river_water(render, nhd, bmask, median, threshold)
        plain, pieces = None, []
        if grown is not None or ((bodies or lines) and (plain_shapes or restored is not None)):
            # The bodies' water a body at a time (together waterpaint.body_water's): the grown bodies, the
            # round tanks that are painted plain, and the lost bodies, which are counted one by one and
            # painted plain too (when the lost are repainted, `bodies` holds no others), the lost lines
            # among them by what the drawing drew in their place (`lines`; none in any other setting)
            pieces = pieces_in_view(grown, gx, gy, span) if grown is not None else \
                body_pieces(bodies, render, bmask | canopies(gx, gy, span, span), gx, gy, painted) \
                + pieces_in_view(lines, gx, gy, span)
            for g, piece in pieces:
                water |= piece
                if restored is not None or g.wkb in plain_shapes:
                    plain = piece if plain is None else plain | piece
        elif bodies:
            water |= waterpaint.body_water(bodies, render, bmask | canopies(gx, gy, span, span), gx, gy,
                                           painted=painted)
        raw = redraws.region(gx, gy, span, span)
        band = protected(bridge_geom, gx, gy, span)
        members = protected(members_geom, gx, gy, span)
        # The water the drawing drew as water: all of it, but for the lost bodies', which the drawing drew
        # as land. Only that says in which colours the drawing drew the river (the ring, the bank), and
        # in a band or a members zone nothing of a lost body is painted (the notes at lost_bodies)
        gone = plain if restored is not None else None
        drawn = water if gone is None else water & ~gone
        if gone is not None:
            water = water & ~(gone & (band | members))
        sample = None
        if (band | members).any() and drawn.any():
            ring = bridges.ring_sample(drawn, raw, band | members)
            if ring is None:
                if defer_ok:
                    return False
                sample = bank.near((f.col, f.row))
                if sample is None:
                    no_sample.append(f.name)
            else:
                bank.add((f.col, f.row), ring)
                sample = ring  # the same sample refine() would take itself
        elif drawn.sum() >= 200:  # as ring_sample: too few px make a poor palette
            bank.add((f.col, f.row), raw[drawn][::7])  # no bridge here: all its water is drawn river
        water = bridge_water(water, raw, band, protected(deck_geom, gx, gy, span), members, sample)
        out = paint_water(raw, water, members, gx + ox, gy + oy, plain)
        if not nd_geom.is_empty:
            # Mask over the haloed region, so growth reaches in from neighbors
            nd = nodata.nodata_mask(nd_geom, gx, gy, span, span)
            out[nd] = nodata.BACKGROUND
            cleared += int(nd[HALO:HALO + size, HALO:HALO + size].sum())
        Image.fromarray(out[HALO:HALO + size, HALO:HALO + size]).save(out_dir / f"{f.name}.png")
        repainted += int(water[HALO:HALO + size, HALO:HALO + size].sum())
        if restored is not None:
            # What of each lost body this frame's file now shows as water (the frame without its halo, and
            # after the bridge rules above, which can take pixels back)
            for g, piece in pieces:
                px = int((piece & water)[HALO:HALO + size, HALO:HALO + size].sum())
                if px:
                    restored[g.wkb]["repainted_px"] += px
                    restored[g.wkb]["frames"].append(f.name)
        return True

    for f in todo:
        if not repaint_frame(f, defer_ok=True):
            deferred.append(f)
    for f in deferred:
        repaint_frame(f, defer_ok=False)
    if deferred:
        print(f"bridge bands: {len(deferred)} frames repainted with nearby river colors: "
              f"{[f.name for f in deferred]}; no nearby sample: {no_sample}")
    # The bodies left as drawn of whose water under half is drawn blue. With false they are the bodies that
    # are not water in the drawing; with "lost" only a body without a colour model can be among them, kept
    # by the water blue the drawing has beside its water (lost_without_model), and that is said in its own line
    low = [b for b in as_drawn or [] if b["drawn_as_water"] < DRAWN_BODY_MIN_SHARE]
    lost = [b["bbox"] for b in low if "drawn_in_polygon_px" not in b]
    if lost:
        print(f"bodies left as drawn: {len(lost)} of {len(as_drawn)} are not water in the drawing (under "
              f"{DRAWN_BODY_MIN_SHARE:.0%} of the render's water is drawn blue), mosaic px: {lost}")
    beside = [b["bbox"] for b in low if "drawn_in_polygon_px" in b]
    if beside:
        print(f"bodies without a colour model left as drawn: of {len(beside)} under {DRAWN_BODY_MIN_SHARE:.0%} of "
              "the render's water is drawn blue, and the drawing has that much water blue or more in the body's "
              f"polygon, mosaic px: {beside}")
    if restored:
        # ... a line among them (a brook the render shows in crumbs) not where the render shows its water, but
        # where the drawing drew a line in its place (the notes at LINE_MAX_WIDTH_PX): the first line says so
        # of the others only, the second names the lines
        brooks = [b["bbox"] for b in restored.values() if "line" in b]
        where = ("where the render shows their water" if not brooks else
                 "the lines among them as the next line says, the others where the render shows their water")
        print(f"bodies the drawing lost: {len(restored)} of {len(restored) + len(as_drawn)} repainted {where} "
              f"(under {DRAWN_BODY_MIN_SHARE:.0%} of it was drawn blue), mosaic px: "
              f"{[b['bbox'] for b in restored.values()]}")
        if brooks:
            print(f"bodies the drawing lost: {len(brooks)} of them a line the render shows painted water along, "
                  f"repainted where the drawing drew a line in its place, mosaic px: {brooks}")
        # ... and those among them that the drawing may have drawn after all, in a blue the test does not take
        # (the notes at TINT): painted over like the others, and named here to be looked at
        tint = [b["bbox"] for b in restored.values() if b["drawn_in_a_tint"] >= DRAWN_BODY_MIN_SHARE]
        if tint:
            print(f"bodies the drawing lost, to look at before tiles are cut: {len(tint)} of {len(restored)} have "
                  f"{DRAWN_BODY_MIN_SHARE:.0%} or more of their water in a blue or teal tint in the drawing that is "
                  "no water blue by the test (\"drawn_in_a_tint\"): water the drawing drew may be painted over "
                  f"there, mosaic px: {tint}")
    if not_judged:
        whys = {}
        for b in not_judged:
            whys[b["why"]] = whys.get(b["why"], 0) + 1
        unseen = [b["bbox"] for b in not_judged if b.get("drawn_as_water", 1.0) < DRAWN_BODY_MIN_SHARE]
        print(f"mapped water not judged and left as drawn: {len(not_judged)} "
              f"({'; '.join(f'{n}: {why}' for why, n in whys.items())}). Of {len(unseen)} of them the render shows "
              f"painted water that is not water in the drawing, mosaic px: {unseen}")

    # ("water_bodies": a lost body without a colour model has no median; its model is the paint alone)
    report = {"render_water_median_rgb": None if median is None else [round(v, 1) for v in median.tolist()],
              "color_threshold": None if median is None else round(float(threshold), 1),
              "water_px_repainted": repainted,
              "nodata_px_cleared": cleared, "mode": "per-frame with halo", "halo_px": HALO,
              "water_bodies": [{"median_rgb": None if g.wkb in no_model else [round(v, 1) for v in m.tolist()],
                                "threshold": round(float(t), 1), "area_px": round(g.area)} for g, m, t in bodies]}
    report["bridge_fallback"] = {"frames": [f.name for f in deferred], "no_nearby_sample": no_sample}
    if not river:
        report["river"] = "left out (repaint_river: false)"
    if how is False:
        report["bodies"] = {"repaint_bodies": False, "left_as_drawn": as_drawn or []}
    elif how == "lost":
        # "repainted": the lost bodies, each as it was judged and with what was painted of it (their colour
        # models are "water_bodies" above, with a threshold of 0 for a body taken by the build's paint alone),
        # and with "drawn_in_a_tint": the share of its water the drawing drew in any blue or teal tint (TINT);
        # "left_as_drawn": the others, as false reports them, each with "water_by" as the lost have it. In
        # either list a body without a colour model has "colour_model": false and "drawn_in_polygon_px"
        # (lost_without_model), and one told as a line "line": {"painted_along"}, with "drawn_along" when it
        # is repainted, which is then where the drawing drew a line in its place: it has no colour model
        # under "water_bodies". "not_judged": the mapped water the kept frames show that this setting could
        # not judge, each with "why" (lost_without_model, bodies_not_judged); [] says that there is none
        report["bodies"] = {"repaint_bodies": "lost", "min_share": DRAWN_BODY_MIN_SHARE,
                            "repainted": list((restored or {}).values()), "left_as_drawn": as_drawn or [],
                            "not_judged": not_judged or []}
    elif how == "grow":
        report["bodies"] = {"repaint_bodies": "grow", "reach_px": GROW_REACH_PX, "grown": [
            {"area_px": round(g.area), "bbox": [round(v) for v in g.bounds], "render_water_px": seen,
             "repainted_px": int(mask.sum()), "round_tank": g.wkb in tanks} for g, _, _, mask, seen in grown or []]}
    if plain_on:
        report["round_plain_bodies"] = sum(1 for g, _, _ in bodies if g.wkb in tanks)
    if painted is not None:
        color = [round(v) if float(v).is_integer() else v for v in painted.keywords["color"]]
        report["painted_water"] = {"color": color, "texture": painted.keywords["texture"]}
    if command_line(args):
        report["command_line"] = command_line(args)
    if known:
        band_report = repaint_band(cfg, args, frame, cam, frames, known, sources, (ox, oy), x_origin, y_origin, bank)
        report["known_band_repaint"] = {k: v for k, v in band_report.items() if k != "frames"}
    if known:
        report["region"] = {"known_areas": names, "known_band_frames": per_area, "frames_written": len(todo),
                            "ripple_root": root, "ripple_offset_px": [ox, oy],
                            "mosaic_png": "skipped (16_build_tiles.py --areas)"}
    if args.invented_water == "fix":
        report["invented_water"] = fix_invented_water(cfg, frame, cam, frames, args, out_dir)
    if not known:
        # Pasted from the files after the invented-water pass, which rewrites frames: a mosaic made before
        # it showed the 28 frames of Media without the two repairs their own files had (review of Nov. 25)
        cols = max(f.col for f in frames) + 1
        rows = max(f.row for f in frames) + 1
        mosaic = Image.new("RGB", (cols * size, rows * size))
        for f in frames:
            mosaic.paste(Image.open(out_dir / f"{f.name}.png"), (f.col * size, f.row * size))
        mosaic.save(out_dir / "mosaic.png")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


# --- invented water on land (pixelmedia.invented_water) ----------------------
INVENTED_HALO = 128  # px of context around each frame when looking for blobs
WATER_MARGIN_PX = 24  # mapped water (NHD, PWD) grown by ~7 m: shores and piers stay the repaint's business
POOL_RADIUS_PX = 85  # ~25 m: a blob this close to a City pool point is that pool


def invented_water_context(cfg, frame, cam, x_origin, y_origin):
    """(mapped water grown by WATER_MARGIN_PX, City pool points, NWI wetlands)
    in mosaic px. Mapped water is NHD, the fetched water file, golf hazards
    and the scene build's own water bodies (waterpaint.water_bodies_geometry)."""
    from shapely.geometry import shape

    water = unary_union([waterpaint.water_geometry(cfg, frame, cam, x_origin, y_origin, s)
                         for s in ("water_nhd", "water")]
                        + [waterpaint.golf_hazard_geometry(cfg, frame, cam, x_origin, y_origin),
                           waterpaint.water_bodies_geometry(cfg, frame, cam, x_origin, y_origin)]
                        ).buffer(WATER_MARGIN_PX)
    pools = []
    path = REPO_ROOT / "data" / "raw" / f"{cfg['name']}_pools.geojson"
    if path.exists():
        for feat in json.loads(path.read_text())["features"]:
            if feat.get("geometry"):
                g = shape(feat["geometry"]).centroid
                e, n = frame.to_local([g.x], [g.y])
                sx, sy = cam.world_to_screen(np.asarray(e), np.asarray(n), 0.0)
                pools.append((float(sx[0]) - x_origin, float(sy[0]) - y_origin))
    wetlands = waterpaint.water_geometry(cfg, frame, cam, x_origin, y_origin, "wetlands")
    return water, pools, wetlands


def courtyard_geometry(cfg, frame, cam, x_origin, y_origin):
    """Courtyard holes of the area's building footprints, in mosaic px at
    ground level (pixelmedia.invented_water.courtyard_lawn).

    The footprints are the file the scene build reads
    (pixelmedia.footprints.buildings_path): the composite for a config with
    "footprints", else the one downloaded layer in data/raw. Only the
    polygons' inner rings are used. In the composite a hole is not always
    open ground: Media's has five, and each is filled by another footprint
    (the courthouse's four light wells are footprints of their own inside
    the courthouse's holes; one ring-shaped DVRPC outline holds a Microsoft
    building). That is settled downstream: courtyard_lawn only looks at the
    part of a hole the rendered building mask leaves open, so a light well
    the scene build drops is a courtyard and a building it keeps is not."""
    from shapely.geometry import Polygon, shape

    path = footprints.buildings_path(cfg)
    holes = []
    if path.exists():
        for feat in json.loads(path.read_text())["features"]:
            if not feat.get("geometry"):
                continue
            g = shape(feat["geometry"])
            for poly in getattr(g, "geoms", [g]):
                for ring in getattr(poly, "interiors", []):
                    lon, lat = np.asarray(ring.coords).T[:2]
                    e, n = frame.to_local(lon, lat)
                    sx, sy = cam.world_to_screen(np.asarray(e), np.asarray(n), 0.0)
                    p = Polygon(np.column_stack([sx - x_origin, sy - y_origin])).buffer(0)
                    if not p.is_empty:
                        holes.append(p)
    return unary_union(holes) if holes else Polygon()


def scan_invented_water(cfg, frames, size, drawing, renders, masks, water_geom, pools, wetlands_geom=None,
                        holds=(), courtyards_geom=None, protect_geom=None):
    """Look for invented water frame by frame, each with INVENTED_HALO of
    context. Returns (blobs, repaired): blobs as logged in report.json
    (frame, area_px, bbox in mosaic px, exempt), merged across frames;
    repaired: {frame name: repaired frame array} for frames with a
    non-exempt blob (nothing is written here).

    For an area whose build paints its water ("water_paint"), water the
    render shows in the painted colours is mapped water too, grown by the
    same margin: the build confirmed it, whether or not the water-bodies
    file reaches it, and the scan's own colour band leaves out the dark end
    of the painted range (waterpaint.painted_test)."""
    from pixelmedia import invented_water as iw

    painted = waterpaint.painted_test(cfg)
    found, repaired = [], {}
    for f in frames:
        gx, gy = f.col * size - INVENTED_HALO, f.row * size - INVENTED_HALO
        span = size + 2 * INVENTED_HALO
        d = drawing.region(gx, gy, span, span)
        r = renders.region(gx, gy, span, span)
        bmask = waterpaint.grow(masks.region(gx, gy, span, span) > 127, 9) | protected(protect_geom, gx, gy, span)
        ok = waterpaint.rasterize_view(water_geom, gx, gy, 1.0, span, span) if not water_geom.is_empty else \
            np.zeros((span, span), bool)
        if painted is not None:
            ok = ok | waterpaint.spread(waterpaint.painted_areas(r, painted, bmask), WATER_MARGIN_PX)
        local_pools = [(x - gx, y - gy) for x, y in pools if -500 < x - gx < span + 500 and -500 < y - gy < span + 500]
        wet = (waterpaint.rasterize_view(wetlands_geom, gx, gy, 1.0, span, span)
               if wetlands_geom is not None and not wetlands_geom.is_empty else None)
        blobs = iw.find_blobs(d, r, ok, bmask, pools_px=local_pools, pool_radius_px=POOL_RADIUS_PX, wetlands=wet)
        # Lawn the model invented in a paved courtyard (City Hall, v5); the
        # silhouettes are used ungrown so courtyards stay open
        if courtyards_geom is not None and not courtyards_geom.is_empty:
            holes = waterpaint.rasterize_view(courtyards_geom, gx, gy, 1.0, span, span)
            blobs += iw.courtyard_lawn(d, r, masks.region(gx, gy, span, span) > 127, holes)
        blobs = iw.apply_holds(blobs, gx, gy, holds)
        h0, h1 = INVENTED_HALO, INVENTED_HALO + size
        mine = [b for b in blobs if b["bbox"][0] < h1 and b["bbox"][2] > h0 and b["bbox"][1] < h1 and b["bbox"][3] > h0]
        for b in mine:
            x0, y0, x1, y1 = b["bbox"]
            found.append({"frame": f.name, "area_px": b["area_px"], "bbox": [x0 + gx, y0 + gy, x1 + gx, y1 + gy],
                          "exempt": b["exempt"], "kind": b.get("kind", "invented water")})
        if any(not b["exempt"] for b in mine):
            repaired[f.name] = iw.repair(d, r, mine)[h0:h1, h0:h1]
    # One entry per blob: frames that saw the same blob share an overlapping bbox
    merged = []
    for b in sorted(found, key=lambda b: -b["area_px"]):
        x0, y0, x1, y1 = b["bbox"]
        hit = next((m for m in merged if x0 < m["bbox"][2] and x1 > m["bbox"][0] and y0 < m["bbox"][3]
                    and y1 > m["bbox"][1] and m["exempt"] == b["exempt"] and m["kind"] == b["kind"]), None)
        if hit:
            hit["frames"].append(b["frame"])
            hit["bbox"] = [min(x0, hit["bbox"][0]), min(y0, hit["bbox"][1]), max(x1, hit["bbox"][2]),
                           max(y1, hit["bbox"][3])]
        else:
            merged.append({"frames": [b["frame"]], "area_px": b["area_px"], "bbox": list(b["bbox"]),
                           "exempt": b["exempt"], "kind": b["kind"]})
    return merged, repaired


def load_holds(cfg):
    """Reviewed hold list for this area (config/invented_water_holds.json):
    flags a person couldn't confirm as invented, left as drawn.

    A hold's box is in mosaic px: screen px minus regions.mosaic_origin, the
    grid of renders/mosaic.png, of this repaint and of 10b's blobs.json. It
    is not the pixel grid of the tile map or the viewer, whose corner is the
    kept cells' (for Media 2,048 px right and down of the mosaic's): a box
    read off the viewer has to be moved by that much first."""
    path = REPO_ROOT / "config" / "invented_water_holds.json"
    if not path.exists():
        return []
    return json.loads(path.read_text()).get(cfg["name"], [])


def fix_invented_water(cfg, frame, cam, frames, args, out_dir):
    """--invented-water fix: after the repaint, scan the finished frames and
    rewrite those with invented water. Returns the report entry."""
    size = cfg["camera"]["frame_px"]
    x_origin, y_origin = mosaic_origin(frames)
    done = [f for f in frames if (out_dir / f"{f.name}.png").exists()]
    water_geom, pools, wetlands = invented_water_context(cfg, frame, cam, x_origin, y_origin)
    blobs, repaired = scan_invented_water(
        cfg, done, size, FrameReader(out_dir, done, size), FrameReader(area_dir(cfg, "renders"), frames, size),
        FrameReader(area_dir(cfg, "masks"), frames, size, "L"), water_geom, pools, wetlands,
        holds=load_holds(cfg), courtyards_geom=courtyard_geometry(cfg, frame, cam, x_origin, y_origin),
        protect_geom=unary_union([protect_for(cfg, frame, cam, x_origin, y_origin),
                                  bridges_for(cfg, frame, cam, x_origin, y_origin),
                                  structures_for(cfg, frame, cam, x_origin, y_origin)]))
    for name, img in repaired.items():
        Image.fromarray(img).save(out_dir / f"{name}.png")
    # Counted by kind: paving that lost a blue cast, or a lawn taken out of a courtyard, was no water
    kinds = [b["kind"] for b in blobs if not b["exempt"] and b["kind"] != "invented water"]
    by_kind = ", ".join(f"{kinds.count(k)} of them a {k}" for k in sorted(set(kinds)))
    print(f"invented water: {sum(not b['exempt'] for b in blobs)} blobs repaired in {len(repaired)} frames"
          f"{f' ({by_kind})' if by_kind else ''}, {sum(bool(b['exempt']) for b in blobs)} exempt")
    from pixelmedia.invented_water import MIN_AREA_PX

    return {"blobs": blobs, "frames_rewritten": sorted(repaired), "min_area_px": MIN_AREA_PX}


# --- a trial beside the finished stage (--repaint-bodies, --stage) ------------
# The stage folder every later step reads (16_build_tiles.py, 11_pixelize.py, 13_build_trainset.py, the
# region runner's report): what this script writes unless --stage names another
DEFAULT_STAGE = "water"
# --repaint-bodies: what each word stands for under the config key "repaint_bodies" (repaints_bodies)
BODIES_ON_COMMAND_LINE = {"true": True, "false": False, "grow": "grow", "lost": "lost"}


def stage_problem(name) -> str | None:
    """Why `name` cannot be the stage folder this script writes (--stage),
    or None when it can. It is the name of one folder under
    output/<area>/postprocessed/<prompt>/: with a path in it the frames
    would land somewhere else. And not water_band: a region run writes the
    known band's frames there, and 16_build_tiles.py takes every such
    folder with a report.json for that. Nor either name in other letters
    (Water, WATER_BAND): on a file system that does not tell capitals from
    small letters, a Mac's, that is the folder water/ itself, and a trial
    would be written into the finished stage."""
    if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\\" in name or name != name.strip():
        return "it must be the name of one folder, without a path"
    if name.casefold() == "water_band":
        return "water_band holds the known band's frames of a region run, and the tile builder reads it as that"
    if name != DEFAULT_STAGE and name.casefold() == DEFAULT_STAGE:
        return (f"where capitals and small letters are one, it is the folder {DEFAULT_STAGE}/ itself, the finished "
                "stage: write that name as it is, or another")
    return None


def stage_taken(folder, name) -> str | None:
    """Why the stage folder `folder` cannot be written under the name
    `name` (--stage), or None when it can: the default stage always can, as
    ever, and so can a folder that is not there yet, an empty one, and one
    that an earlier run of this script wrote under this very name (its
    report.json says so under "command_line"). Any other folder that is
    there belongs to something else, another step's frames (px2c96 beside
    water/) or a stage written under another name, and is not written
    over."""
    if name == DEFAULT_STAGE or not folder.exists():
        return None
    if not folder.is_dir():
        return f"{folder} is there and is no folder"
    if not any(folder.iterdir()):
        return None
    try:
        said = json.loads((folder / "report.json").read_text()).get("command_line") or {}
    except (OSError, ValueError, AttributeError):
        said = {}
    if isinstance(said, dict) and said.get("stage") == name:
        return None
    return (f"{folder} is there already and is not an earlier trial under this name (no report.json in it that "
            f'says "stage": "{name}"): nothing is written over; take another name, or delete the folder if it '
            "is what a stopped trial left")


def command_line(args) -> dict:
    """What the command line put in place of the area's config and of the
    usual stage folder, for the report: {} for a run without --repaint-bodies
    and --stage (or with the default stage), whose report is as it always
    was."""
    said = {}
    if args.repaint_bodies is not None:
        said["repaint_bodies"] = args.repaint_bodies
    if args.stage != DEFAULT_STAGE:
        said["stage"] = args.stage
    return said


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="redraw_v3")
    ap.add_argument("--known-area", help="region runs: areas already drawn next to this one, comma list in "
                    "precedence order (default: from the "
                    "run's result.json)")
    ap.add_argument("--known-prompt", help="the known area's run (default: --prompt, or result.json's)")
    ap.add_argument("--known-stage", help="the known area's finished stage (default water)")
    ap.add_argument("--invented-water", choices=["off", "fix"], default="off",
                    help="fix: after the repaint, find water the model drew on open ground and repaint it from "
                    "the render (pixelmedia.invented_water; every blob logged in report.json). Dry run: "
                    "scripts/10b_scan_invented_water.py")
    ap.add_argument("--repaint-bodies", choices=list(BODIES_ON_COMMAND_LINE),
                    help='how the mapped water bodies are repainted in this run, in place of "repaint_bodies" in the '
                    "area's config (repaints_bodies; lost: only the bodies the drawing did not draw as water). The "
                    "config is not changed. grow and lost send the area through the frame-by-frame repaint, the "
                    "only one that has bodies; true and false change nothing where it is repainted as one mosaic")
    ap.add_argument("--stage", default=DEFAULT_STAGE,
                    help="the name of the stage folder to write, output/<area>/postprocessed/<prompt>/<stage>/ "
                    f"(default {DEFAULT_STAGE}, the one the tile builder, the pixelizer and the training set read): "
                    "another name writes a trial beside it and leaves it alone (a folder that is there already is "
                    "written again only if it is an earlier trial of that name). A region run takes the default only")
    args = ap.parse_args()
    if stage_problem(args.stage):
        ap.error(f"--stage {args.stage!r}: {stage_problem(args.stage)}")

    cfg = load_config()
    taken = stage_taken(area_dir(cfg, "postprocessed", args.prompt, args.stage), args.stage)
    if taken:
        raise SystemExit(f"--stage {args.stage}: {taken}")  # before anything is written
    if args.repaint_bodies is not None:
        cfg = {**cfg, "repaint_bodies": BODIES_ON_COMMAND_LINE[args.repaint_bodies]}  # this run's; nothing is saved
    frame, cam, frames = area_setup(cfg)
    if frame_by_frame(cfg):
        main_tiled(cfg, args, frame, cam, frames)
        return
    size = cfg["camera"]["frame_px"]
    cols = max(f.col for f in frames) + 1
    rows = max(f.row for f in frames) + 1
    # The corner of the lattice rectangle, where 06 pastes frame (col 0,
    # row 0) of mosaic.png, kept or not: not the corner of the first kept
    # frame (the two differ when a lattice's first column or row is empty)
    x_origin, y_origin = mosaic_origin(frames)
    W, H = cols * size, rows * size

    redraw_dir = area_dir(cfg, "redraws", args.prompt)
    out_dir = area_dir(cfg, "postprocessed", args.prompt, args.stage)
    out_dir.mkdir(parents=True, exist_ok=True)

    redraw = np.asarray(load_mosaic(frames, size, redraw_dir, cols, rows)).copy()
    render = np.asarray(Image.open(area_dir(cfg, "renders", "mosaic.png")).convert("RGB"))
    buildings = waterpaint.grow(np.asarray(load_mosaic(frames, size, area_dir(cfg, "masks"), cols, rows, "L")) > 127)

    nhd_geom = waterpaint.nhd_geometry(cfg, frame, cam, x_origin, y_origin)
    buildings |= protected(protect_for(cfg, frame, cam, x_origin, y_origin), 0, 0, W, H)
    buildings |= protected(structures_for(cfg, frame, cam, x_origin, y_origin), 0, 0, W, H)
    nhd = waterpaint.rasterize_view(nhd_geom, 0, 0, 1.0, W, H)
    median, threshold = waterpaint.color_model(render, nhd, buildings)
    water = waterpaint.water_mask(render, nhd, buildings, median, threshold)

    before = seam_ratio(redraw, size)
    out = waterpaint.apply(redraw, water)
    nd_geom = nodata.nodata_geometry(cfg, frame, cam, x_origin, y_origin)
    cleared = 0
    if not nd_geom.is_empty:
        nd = nodata.nodata_mask(nd_geom, 0, 0, W, H)
        out[nd] = nodata.BACKGROUND
        cleared = int(nd.sum())
    after = seam_ratio(out, size)

    Image.fromarray(out).save(out_dir / "mosaic.png")
    Image.fromarray((water * 255).astype(np.uint8)).save(out_dir / "water_mask.png")
    for f in frames:
        Image.fromarray(out[f.row * size : (f.row + 1) * size, f.col * size : (f.col + 1) * size]).save(
            out_dir / f"{f.name}.png"
        )

    report = {
        "render_water_median_rgb": [round(v, 1) for v in median.tolist()],
        "color_threshold": round(float(threshold), 1),
        "water_px_repainted": int(water.sum()),
        "nhd_px": int(nhd.sum()),
        "nhd_px_kept_not_water": int((nhd & ~water).sum()),
        "nodata_px_cleared": cleared,
        "seam_ratio_before": round(before, 3),
        "seam_ratio_after": round(after, 3),
    }
    if command_line(args):
        report["command_line"] = command_line(args)
    if args.invented_water == "fix":
        report["invented_water"] = fix_invented_water(cfg, frame, cam, frames, args, out_dir)
        if report["invented_water"]["frames_rewritten"]:
            mosaic = Image.open(out_dir / "mosaic.png").convert("RGB")
            for f in frames:
                if f.name in report["invented_water"]["frames_rewritten"]:
                    mosaic.paste(Image.open(out_dir / f"{f.name}.png"), (f.col * size, f.row * size))
            mosaic.save(out_dir / "mosaic.png")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
