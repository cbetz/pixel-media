"""Deep Zoom pyramids for the viewer: the library behind scripts/16_build_tiles.py.

One map is the union of one or more areas that share a screen space
(regions.check_same_space). Media has one area, and that goes through the same
union path: map pixel (0, 0) is the corner of the union lattice, and map.json
carries `areas`, `lattice_origin_px` and the lon/lat -> pixel fit.

Where the frames come from is the *stage*:

  render      output/<area>/renders/<frame>.png, the untouched 3D render.
              A preview: no drawing and no water repaint has happened.
  synthetic   output/<area>/synthetic/<frame>.png, stand-in frames this module
              draws itself (a grid, frame names, a north arrow, landmarks):
              a test pattern for the viewer, not a map.
  <other>     output/<area>/postprocessed/<prompt>/<other>/<frame>.png, the
              finished drawing (regions.cell_sources, water_band overrides
              included).

Everything takes `root` (the folder that holds output/), so tests build a
whole pyramid in a temporary folder from synthetic frames.

map.json, in the order written (the viewer reads label, note, drawing, credits,
layers, dzi, background, fit and boundary; the freeze and overlay scripts read
areas, lattice_origin_px, width, height, band_overrides and built):

  area, label, note, areas, version, stage, preview, description, dzi, layers,
  width, height, tile_size, overlap, background, fit, lattice_origin_px, boundary,
  source, drawing, frames, band_overrides, built, built_at, build_id, credits,
  data_credits, data_sources, origin_credit [, photo_credits]

build_id is new with every build, also when --force replaces a version: a page
that loads "map.dzi?b=<build_id>" makes OpenSeadragon add the same query to
every tile address, so a replaced build's tiles never come from a browser cache.

note and drawing let the pages say what they show. note is a remark the cut was
given ("test drawing, plain model, no style file"), None for none: it also ends
the label, in brackets, and the pages show it beside the title. drawing is how
the frames of a drawn map were drawn, copied from the records the drawing run
left (drawing_facts), None where there are none (a preview, an older run): the
about page prints it, and says that the method was not recorded where it is None.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import shutil
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from .projection import REPO_ROOT, area_setup, city_ground
from .regions import cell_sources, check_same_space, stale_known, union_lattice
from .viewer_geo import fit_lonlat_to_px_union, ground_rings_px

# The viewer's haze blue-grey behind the map. pixelmedia.nodata.BACKGROUND is
# the same colour (10_repaint_water.py clears ground without imagery to it);
# it is repeated here so the tile builder does not import the imagery stack,
# and tests/test_tiles.py keeps the two equal.
BACKGROUND = (204, 214, 227)

# Media's map: the default area (projection.DEFAULT_AREA) is cut into this map
DEFAULT_MAP = "media"

RENDER_STAGE = "render"
SYNTHETIC_STAGE = "synthetic"
PREVIEW_STAGES = (RENDER_STAGE, SYNTHETIC_STAGE)
TILE_SIZE = 512

# What each kind of map is, in words: the start of the credits line, and
# map.json "description"
DESCRIPTIONS = {
    RENDER_STAGE: ("Preview of the untouched 3D render: aerial imagery on building shapes from open data, "
                   "before any drawing or water repaint. Not the finished map."),
    SYNTHETIC_STAGE: ("Synthetic test pattern: stand-in frames on the map's real frame lattice (a grid, frame "
                      "names, a north arrow and landmarks). Not a map."),
    None: "AI-generated illustration, drawn by an image model from a 3D render of open data.",
}
LABEL_SUFFIX = {RENDER_STAGE: " (3D render preview)", SYNTHETIC_STAGE: " (synthetic test pattern)"}
# The version a stage is cut into when none is named. v1, v2, ... are finished
# maps (the viewer opens v1 by default); a preview never takes such a name.
DEFAULT_VERSION = {RENDER_STAGE: "r1", SYNTHETIC_STAGE: "v0-synthetic", None: "v1"}

# Credit is part of the product: this line is on every map, whatever its data
ORIGIN_CREDIT = ("Code and method: Pixel Philly by Stephen Stirling (MIT licence), "
                 "which in turn credits isometric-nyc and tiny.london.")
OSM_CREDIT = "© OpenStreetMap contributors"
OSM_LICENSE = "Open Database License (ODbL) 1.0, https://opendatacommons.org/licenses/odbl/"
PHOTO_CREDITS = ("Render layer: the aerial imagery draped over building shapes from open data and drawn with "
                 "the same camera as the map. Building walls and tree shapes are stylised.")


def safe_name(text) -> bool:
    """Can this be a folder name in output/ and a ?area= or ?v= value in the
    viewer's address? Letters, digits, dot, dash and underscore, starting
    with a letter or digit, at most 40 long, no "..": the viewer accepts
    exactly these, and nothing else can point outside output/."""
    import re

    return isinstance(text, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}", text)) and ".." not in text


def is_finished_version(version: str) -> bool:
    """v1, v2, ...: the names finished maps go by."""
    import re

    return bool(re.fullmatch(r"v[1-9][0-9]*", version))


# --- credits -----------------------------------------------------------------

def _parent(entry: dict):
    """The manifest key a file was derived from, if its entry says so."""
    for field in ("derived_from", "input"):
        v = entry.get(field)
        if isinstance(v, dict) and isinstance(v.get("file"), str):
            return v["file"]
        if isinstance(v, str):
            return v
    return None


def is_osm(manifest: dict, key: str) -> bool:
    """Is this manifest entry OpenStreetMap data, or derived from it? Told by
    its credit or licence (ODbL), by being an Overpass reply, or by the file
    it says it was derived from (followed as far as the manifest goes)."""
    seen = set()
    while key is not None and key not in seen:
        seen.add(key)
        entry = manifest.get(key)
        if not isinstance(entry, dict):
            return False
        text = f"{entry.get('credit') or ''} {entry.get('license') or ''}".lower()
        tokens = key.lower().replace("/", "_").replace(".", "_").split("_")
        if ("openstreetmap" in text or "odbl" in text or "open database license" in text
                or "overpass" in tokens or "osm" in tokens or "osm_base" in entry):
            return True
        key = _parent(entry)
    return False


def area_manifest_keys(manifest: dict, cfg: dict, known_areas=()) -> list[str]:
    """The manifest entries that belong to one area, in manifest order: files
    named <area>_..., anything in a folder named <area>, and the map boundary
    when the config clips to it. `known_areas` (every config name) settles
    names that start alike: media_borough_x.json belongs to "media_borough",
    not to an area called "media".

    These are the files fetched for the area, which is the nearest the
    manifest comes to "the files the map uses": the scene build does not
    record which of them it read. Crediting a source that was fetched but
    not drawn is harmless; leaving out one that was drawn is not. A file
    that is known to be unused is left out with "credit_skip" in the area's
    config or --credit-skip (plan_map)."""
    from .projection import CITY_LIMITS

    name = cfg["name"]
    longer = [a for a in known_areas if a != name and a.startswith(name + "_")]
    keys = []
    for key in manifest:
        parts = key.split("/")
        base = parts[-1]
        mine = name in parts[:-1] or base.startswith(name + "_") or base.startswith(name + ".")
        if mine and any(a in parts[:-1] or base.startswith(a + "_") or base.startswith(a + ".") for a in longer):
            mine = False
        if not mine and cfg.get("clip_to_city") and key == Path(CITY_LIMITS).name:
            mine = True
        if mine:
            keys.append(key)
    return keys


def select_keys(keys, only=None, skip=None) -> list[str]:
    """`keys` narrowed by shell-style patterns: kept when it matches one of
    `only` (if given) and none of `skip`."""
    out = []
    for k in keys:
        if only and not any(fnmatch.fnmatchcase(k, p) for p in only):
            continue
        if skip and any(fnmatch.fnmatchcase(k, p) for p in skip):
            continue
        out.append(k)
    return out


def data_sources(manifest: dict, keys) -> list[dict]:
    """Whose data these manifest entries are: one {"credit", "licenses",
    "files"} per distinct `credit` value, sorted by credit so the result does
    not depend on the order files were fetched in. `licenses` are the
    entries' distinct `license` values and `files` their manifest keys, both
    sorted. Entries without a credit (nothing was downloaded) add nothing.

    OpenStreetMap is always named when any entry is OpenStreetMap data or
    derived from it (is_osm), even if that entry's own credit does not say
    so: such entries are then also listed under OSM_CREDIT."""
    groups: dict[str, dict] = {}

    def add(credit, key, entry):
        g = groups.setdefault(credit.casefold(), {"credit": credit, "licenses": set(), "files": set()})
        g["files"].add(key)
        if entry.get("license"):
            g["licenses"].add(" ".join(str(entry["license"]).split()))

    unnamed = []
    for key in keys:
        entry = manifest.get(key)
        if not isinstance(entry, dict):
            continue
        credit = " ".join(str(entry.get("credit") or "").split())
        if credit:
            add(credit, key, entry)
        if is_osm(manifest, key) and "openstreetmap" not in credit.lower():
            unnamed.append((key, entry))
    if unnamed and not any("openstreetmap" in c for c in groups):
        for key, entry in unnamed:
            add(OSM_CREDIT, key, {})
        groups[OSM_CREDIT.casefold()]["licenses"].add(OSM_LICENSE)
    return [{"credit": g["credit"], "licenses": sorted(g["licenses"]), "files": sorted(g["files"])}
            for _, g in sorted(groups.items())]


def data_credits(manifest: dict, keys) -> list[str]:
    """The distinct credits of these manifest entries, in data_sources() order."""
    return [g["credit"] for g in data_sources(manifest, keys)]


def credits_line(description: str, credits: list[str], stage=None) -> str:
    """The one-line credit the viewer shows under the map: what the map is,
    whose data it shows, and where the code comes from. The test pattern
    shows no data, so its line says whose credits it carries."""
    lead = "Data credits of the map it stands in for" if stage == SYNTHETIC_STAGE else "Data"
    data = f" {lead}: " + " · ".join(credits) + "." if credits else ""
    return f"{description}{data} {ORIGIN_CREDIT}"


# --- what a drawn map says about itself -------------------------------------------

# The pages show a note as a badge beside their title: one short line
NOTE_MAX = 80
# What a drawing run leaves about itself in output/<area>/joint/<run>/, the later
# one first: scripts/15_joint_sample.py writes call.json when it launches a run
# and result.json when it collects it, both with the run's settings and prompt
RUN_RECORDS = ("result.json", "call.json")
# The facts map.json takes from them, in the order written (run_facts)
RUN_FACTS = ("model", "lightning", "steps", "cfg", "style", "seed", "window_layout", "prompt")


def note_text(note) -> str | None:
    """A cut's note as map.json carries it: one line, None for none.
    ValueError when it is longer than NOTE_MAX characters."""
    text = " ".join(str(note or "").split())
    if len(text) > NOTE_MAX:
        raise ValueError(f"a note is at most {NOTE_MAX} characters (the pages show it beside their title), "
                         f"not {len(text)}")
    return text or None


def _stated(record: dict) -> dict:
    """The RUN_FACTS one run record states (run_facts). A value of a kind
    that is not expected counts as not stated."""
    settings = record.get("settings") if isinstance(record.get("settings"), dict) else {}

    def number(v, whole=False):
        return isinstance(v, int if whole else (int, float)) and not isinstance(v, bool)

    out = {}
    model = settings.get("model", record.get("model"))
    if isinstance(model, str) and model.strip():
        out["model"] = " ".join(model.split())
    if "lightning" in settings:
        light = settings["lightning"]
        if light is None or isinstance(light, str) or number(light, whole=True):
            out["lightning"] = None if light is None else str(light)
    for key, whole in (("steps", True), ("cfg", False), ("seed", True)):
        if number(settings.get(key), whole):
            out[key] = settings[key]
    if "style" in settings:
        style = settings["style"]
        path = style.get("path") if isinstance(style, dict) else style
        if style is None:
            out["style"] = None
        elif isinstance(path, str) and path.strip():
            # The file's name only: where it lies on the machine that drew is not the map's to tell
            scale = style.get("scale") if isinstance(style, dict) else None
            out["style"] = {"file": path.strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1],
                            "scale": scale if number(scale) else None}
    # The joint sampler's window layout stands beside the settings, not among them
    layout = record.get("window_layout")
    if isinstance(layout, str) and layout.strip():
        out["window_layout"] = " ".join(layout.split())
    if isinstance(record.get("prompt"), str) and record["prompt"].strip():
        out["prompt"] = record["prompt"].strip()
    return out


def run_facts(folder) -> dict | None:
    """How a drawing run drew, by its own records in `folder`
    (RUN_RECORDS), or None when the folder holds neither. Only these are
    taken, each only where a record states it, the later record first:

      "model"      the image model's name (a record written before the
                   GPU job named its model has none)
      "lightning"  the speed-up add-on, by its step count ("8"); None: none
      "steps"      denoising steps
      "cfg"        guidance scale
      "style"      the style file, {"file": its name, "scale"}; None: none
      "seed"
      "window_layout"  the joint sampler's windows: "touching" or "inside"
                   (a record from before the choice existed has none)
      "prompt"     the prompt's text

    A record holds more (the cloud call's id, timings, the frames): none
    of that is copied. A record that is there and cannot be read is a
    ValueError that names it: a map must not say "not recorded" of a run
    whose record is merely damaged."""
    facts, found = {}, False
    for name in RUN_RECORDS:
        path = Path(folder) / name
        if not path.exists():
            continue
        try:
            record = json.loads(path.read_text())
            if not isinstance(record, dict):
                raise ValueError("it is not a JSON object")
        except ValueError as e:
            raise ValueError(f"the drawing run's record {path} cannot be read ({e}); repair it, or move it away "
                             "to cut a map that says its drawing method was not recorded") from e
        found = True
        for key, value in _stated(record).items():
            facts.setdefault(key, value)
    return facts if found else None


def drawing_facts(root, areas, run, model=None) -> list | None:
    """map.json "drawing": how the frames of a drawn map were drawn, from the
    record each area's run left in <root>/output/<area>/joint/<run>/
    (run_facts). One entry per group of areas whose records state the
    same, in the areas' order: {"areas": [...], "run": run, then the
    RUN_FACTS stated}. None when no area has a record.

    model: the image model's name, for records that do not name it. It is
    added to each entry that lacks one, and that entry says so ("given":
    ["model"]): what was told at the cut stays apart from what the run
    recorded. ValueError when a record names another model, or when there
    is no record to add it to."""
    model = " ".join(str(model or "").split()) or None
    groups = []
    for area in areas:
        facts = run_facts(Path(root) / "output" / area / "joint" / run)
        if facts is None:
            continue
        given = []
        if model and facts.get("model") not in (None, model):
            raise ValueError(f"the record of run {run} for {area} names the model {facts['model']!r}, not "
                             f"{model!r}: the map says what the record says")
        if model and "model" not in facts:
            facts["model"], given = model, ["model"]
        entry = {"run": run, **{k: facts[k] for k in RUN_FACTS if k in facts}, **({"given": given} if given else {})}
        same = next((g for g in groups if {k: v for k, v in g.items() if k != "areas"} == entry), None)
        if same is None:
            groups.append({"areas": [area], **entry})
        else:
            same["areas"].append(area)
    if model and not groups:
        raise ValueError(f"a model was named ({model!r}), but no area has a record of run {run} "
                         f"(output/<area>/joint/{run}/{RUN_RECORDS[0]} or {RUN_RECORDS[1]}) to add it to")
    return groups or None


def drawing_words(entry: dict) -> str:
    """One entry of drawing_facts() as a line for the build log."""
    parts = [f"run {entry['run']}"]
    if "model" in entry:
        parts.append(f"model {entry['model']}" + (" (as given: the record does not name it)"
                                                    if "model" in entry.get("given", ()) else ""))
    else:
        parts.append("model NOT NAMED by the run's record (name it at the cut)")
    if "steps" in entry:
        parts.append(f"{entry['steps']} steps")
    if "lightning" in entry:
        parts.append(f"lightning {entry['lightning']}" if entry["lightning"] else "no speed-up add-on")
    if "style" in entry:
        parts.append(f"style file {entry['style']['file']}" if entry["style"] else "no style file")
    if "seed" in entry:
        parts.append(f"seed {entry['seed']}")
    if "window_layout" in entry:
        parts.append(f"windows {entry['window_layout']}")
    if "prompt" in entry:
        parts.append(f"prompt {entry['prompt']!r}")
    return "; ".join(parts)


# --- frames --------------------------------------------------------------------

def frame_sources(u, names, stage, prompt, root):
    """({cell: PNG path}, band overrides) for a union's cells at this stage
    (see the module docstring)."""
    root = Path(root)
    if stage in PREVIEW_STAGES:
        folder = "renders" if stage == RENDER_STAGE else "synthetic"
        return {cell: root / "output" / a / folder / f"{f.name}.png" for cell, (a, f) in u["cells"].items()}, {}
    return cell_sources(u, names, prompt, stage, root)


def check_frames(u, sources, size) -> dict:
    """What is wrong with the frame files, before anything is written:
    {"missing": [...], "bad": [(path, why)]}. A frame must be a size x size
    image file."""
    from PIL import Image

    missing, bad = [], []
    for cell in sorted(u["cells"], key=lambda c: (c[1], c[0])):
        p = Path(sources[cell])
        if not p.exists():
            missing.append(str(p))
            continue
        try:
            with Image.open(p) as im:
                if im.size != (size, size):
                    bad.append((str(p), f"is {im.size[0]} x {im.size[1]} px, not {size} x {size}"))
        except Exception as e:  # unreadable or not an image
            bad.append((str(p), f"cannot be read ({type(e).__name__})"))
    return {"missing": missing, "bad": bad}


def stray_frames(u, sources, lattices) -> list[str]:
    """frame_*.png files lying beside the frames that their area's lattice
    (lattices: {area: frames}) has no frame for: a sign the frames were made
    for a different lattice, so worth a warning. A frame of a cell that
    another area won is not stray."""
    folders: dict[Path, set] = {}
    for cell, (area, _) in u["cells"].items():
        folders.setdefault(Path(sources[cell]).parent, set()).add(area)
    out = []
    for folder, areas in folders.items():
        if folder.is_dir():
            names = {f.name for a in areas for f in lattices[a]}
            out += [str(p) for p in folder.glob("frame_*.png") if p.stem not in names]
    return sorted(out)


def frames_state(u, sources) -> list:
    """(size, modification time) of every frame file, in row order: compared
    before and after a build to notice frames rewritten while it ran."""
    out = []
    for cell in sorted(u["cells"], key=lambda c: (c[1], c[0])):
        st = Path(sources[cell]).stat()
        out.append((st.st_size, st.st_mtime_ns))
    return out


def frames_record(u, sources) -> dict:
    """Which input files a pyramid was cut from: their count, the oldest and
    newest modification time (UTC) and one SHA-256 over all of them in row
    order, so a pyramid can be matched to a set of renders later."""
    h = hashlib.sha256()
    times = []
    for cell in sorted(u["cells"], key=lambda c: (c[1], c[0])):
        p = Path(sources[cell])
        h.update(hashlib.sha256(p.read_bytes()).digest())
        times.append(p.stat().st_mtime)

    def iso(t):
        return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {"count": len(times), "oldest": iso(min(times)), "newest": iso(max(times)), "sha256": h.hexdigest()}


# --- the synthetic test pattern ----------------------------------------------------

# Public landmarks marked on the test pattern (lon, lat, label), so a pin
# dropped by the viewer's address search can be compared with the mark.
# The street corner is where the two streets' lines cross in the OpenStreetMap
# extract (data/raw/media_borough_streets.geojson: -75.38945, 39.91792, the
# middle of its two crossing points, which the geocoder answers within 4 m).
# The port spec's rough figure for it, (-75.3889, 39.9180), is on State Street
# 48 m east of that crossing.
SYNTHETIC_MARKS = [
    (-75.3917, 39.9197, "Delaware County Courthouse"),
    (-75.38945, 39.91792, "State St & Jackson St"),
]
GRATICULE_DEG = 0.005

PAPER = ((236, 240, 244), (220, 227, 236))  # the two cell tones, checkerboard
MINOR = (196, 204, 214)      # grid every 128 map px
MAJOR = (132, 142, 158)      # grid every 512 map px (the tile edges)
EDGE = (36, 52, 84)          # frame borders
INK = (24, 32, 48)           # text
GRAT = (20, 120, 130)        # lon/lat lines
OUTLINE = (196, 30, 120)     # the map boundary
MARK = (214, 40, 40)         # landmark crosses


def _font(size):
    """Pillow's built-in scalable font (needs Pillow 10.1 or later with FreeType, as its wheels have)."""
    from PIL import ImageFont

    return ImageFont.load_default(size=size)


def north_on_screen(cam) -> tuple[float, float]:
    """Unit vector (dx, dy), in screen pixels (y down), of true north on the ground."""
    x0, y0 = cam.world_to_screen(0.0, 0.0, 0.0)
    x1, y1 = cam.world_to_screen(0.0, 1.0, 0.0)
    dx, dy = float(x1 - x0), float(y1 - y0)
    n = math.hypot(dx, dy)
    return dx / n, dy / n


def line_pixels(pts) -> np.ndarray:
    """The whole map pixels a 1 px line through these points touches, [N, 2]
    integers. Vertices are rounded first and the steps between them are
    integer arithmetic, so the result does not depend on which frame draws
    it: a line is the same pixels on both sides of a frame edge. (PIL's wide
    lines round toward zero and shift by a pixel left of or above a frame.)"""
    p = np.rint(np.asarray(pts, float)).astype(np.int64).reshape(-1, 2)
    out = [p[:1]]
    for (x0, y0), (x1, y1) in zip(p[:-1], p[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0)))
        if n:
            t = np.arange(1, n + 1)
            out.append(np.column_stack([x0 + (2 * (x1 - x0) * t + n) // (2 * n),
                                        y0 + (2 * (y1 - y0) * t + n) // (2 * n)]))
    return np.concatenate(out)


def stamp(canvas: np.ndarray, pixels: np.ndarray, width: int, color, ox: int = 0, oy: int = 0) -> None:
    """Paint line_pixels() onto canvas [H, W, 3] whose top-left corner is map
    pixel (ox, oy), with a square brush `width` px wide."""
    h, w = canvas.shape[:2]
    lo = -(width // 2)
    x, y = pixels[:, 0] - ox, pixels[:, 1] - oy
    near = (x >= lo - width) & (x < w + width) & (y >= lo - width) & (y < h + width)
    x, y = x[near], y[near]
    for dy in range(lo, lo + width):
        for dx in range(lo, lo + width):
            xx, yy = x + dx, y + dy
            ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            canvas[yy[ok], xx[ok]] = color


def synthetic_scene(cfgs, u) -> dict:
    """What the test pattern shows, in map pixels at ground level, from the
    real projection (not from the fit, so the two check each other):
    {"north": (dx, dy), "lines": [(color, width, line_pixels())],
     "labels": [(x, y, text, color)], "marks": [(x, y, text)]}."""
    from shapely.ops import unary_union

    from .projection import render_ground_polygon

    frame, cam, _ = area_setup(cfgs[0])

    def px(lon, lat):
        e, n = frame.to_local(np.asarray(lon, float), np.asarray(lat, float))
        sx, sy = cam.world_to_screen(e, n, 0.0)
        return sx - u["x0"], sy - u["y0"]

    lines, labels = [], []
    west, south, east, north = unary_union([render_ground_polygon(c) for c in cfgs]).bounds
    step = GRATICULE_DEG
    for lon in np.arange(math.ceil(west / step), math.floor(east / step) + 1) * step:
        x, y = px(np.full(60, lon), np.linspace(south, north, 60))
        lines.append((GRAT, 2, line_pixels(np.column_stack([x, y]))))
        for i in range(4, 60, 6):
            labels.append((float(x[i]) + 8, float(y[i]) - 6, f"{lon:.3f}", GRAT))
    for lat in np.arange(math.ceil(south / step), math.floor(north / step) + 1) * step:
        x, y = px(np.linspace(west, east, 60), np.full(60, lat))
        lines.append((GRAT, 2, line_pixels(np.column_stack([x, y]))))
        for i in range(1, 60, 6):
            labels.append((float(x[i]) + 8, float(y[i]) + 8, f"{lat:.3f}", GRAT))
    for ring in boundary_rings(cfgs, u, simplify_px=0.0):
        pts = list(zip(ring[0::2], ring[1::2]))
        lines.append((OUTLINE, 5, line_pixels(pts + pts[:1])))
    marks = []
    for lon, lat, text in SYNTHETIC_MARKS:
        if west <= lon <= east and south <= lat <= north:
            x, y = px(lon, lat)
            marks.append((float(x), float(y), text))
    return {"north": north_on_screen(cam), "lines": lines, "labels": labels, "marks": marks}


def synthetic_frame(f, origin, scene=None):
    """One stand-in frame (PIL RGB, f.size square). Everything is placed in
    map pixels (screen pixels minus `origin`, the union lattice's corner), so
    grid lines, the boundary and labels run on across frame edges and any
    frame put in the wrong cell shows at once.

    Drawn, back to front: a checkerboard tone per cell; a grid every 128 map
    px, heavier every 512 (the tile edges) with the map pixel written at each
    heavy crossing; the scene's lon/lat lines, boundary and landmark crosses;
    the frame's border, name and map position; a north arrow. Text and arrow
    are sized for 1,024 px frames and shrink with smaller ones."""
    from PIL import Image, ImageDraw

    size = f.size
    k = size / 1024
    ox, oy = f.x0 - origin[0], f.y0 - origin[1]  # this frame's corner in map px
    col, row = ox // size, oy // size
    img = Image.new("RGB", (size, size), PAPER[(col + row) % 2])
    d = ImageDraw.Draw(img)
    for g in range(-ox % 128, size, 128):
        heavy = (ox + g) % 512 == 0
        d.rectangle([g, 0, g + heavy, size - 1], fill=MAJOR if heavy else MINOR)
    for g in range(-oy % 128, size, 128):
        heavy = (oy + g) % 512 == 0
        d.rectangle([0, g, size - 1, g + heavy], fill=MAJOR if heavy else MINOR)
    small, mid, big = _font(max(10, round(22 * k))), _font(max(12, round(34 * k))), _font(max(16, round(104 * k)))
    for gx in range(-ox % 512, size, 512):
        for gy in range(-oy % 512, size, 512):
            d.text((gx + 8, gy + 6), f"{ox + gx},{oy + gy}", fill=MAJOR, font=small)

    scene = scene or {}

    def seen(x0, y0, x1, y1, margin=8):
        """Does this box (frame pixels) touch the frame? PIL clips the rest,
        so a label that crosses a frame edge is drawn in both frames."""
        return x1 >= -margin and x0 <= size + margin and y1 >= -margin and y0 <= size + margin

    if scene.get("lines"):
        canvas = np.array(img)
        for color, width, pixels in scene["lines"]:
            stamp(canvas, pixels, width, color, ox, oy)
        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
    for x, y, text, color in scene.get("labels", []):
        # Whole pixels: a fractional text origin could rasterize differently in two frames
        at = (round(x) - ox, round(y) - oy)
        if seen(*d.textbbox(at, text, font=small)):
            d.text(at, text, fill=color, font=small)

    d.rectangle([0, 0, size - 1, size - 1], outline=EDGE, width=3)
    d.text((size / 2, size / 2 - 40 * k), f.name, fill=INK, font=big, anchor="mm")
    d.text((size / 2, size / 2 + 50 * k), f"cell {col},{row}   map px {ox},{oy}", fill=INK, font=mid, anchor="mm")

    north = scene.get("north")
    if north:
        cx, cy, length, head, half = size - 150 * k, 150 * k, 90 * k, 34 * k, 18 * k
        tip = (cx + north[0] * length, cy + north[1] * length)
        tail = (cx - north[0] * length * 0.6, cy - north[1] * length * 0.6)
        d.line([tail, tip], fill=INK, width=max(2, round(7 * k)))
        side = (-north[1], north[0])
        d.polygon([tip, (tip[0] - north[0] * head + side[0] * half, tip[1] - north[1] * head + side[1] * half),
                   (tip[0] - north[0] * head - side[0] * half, tip[1] - north[1] * head - side[1] * half)], fill=INK)
        d.text((tip[0] + north[0] * 30 * k, tip[1] + north[1] * 30 * k), "N", fill=INK, font=mid, anchor="mm")

    arm, ring = max(12, round(34 * k)), max(7, round(22 * k))
    for x, y, text in scene.get("marks", []):
        # The cross's centre pixel is the landmark's map pixel, rounded
        mx, my = round(x) - ox, round(y) - oy
        at = (mx + ring + 8, my - arm)
        tx0, ty0, tx1, ty1 = d.textbbox(at, text, font=mid)
        if seen(min(mx - arm, tx0), min(my - arm, ty0), max(mx + arm, tx1), max(my + arm, ty1)):
            d.ellipse([mx - ring, my - ring, mx + ring, my + ring], outline=MARK, width=max(1, round(3 * k)))
            d.line([(mx - arm, my), (mx + arm, my)], fill=MARK, width=1)
            d.line([(mx, my - arm), (mx, my + arm)], fill=MARK, width=1)
            d.text(at, text, fill=MARK, font=mid)
    return img


def write_synthetic_frames(cfgs, u, sources) -> int:
    """Draw every cell's stand-in frame to its `sources` path, and remove
    stand-in frames left there from another lattice (the folder is this
    stage's own). Returns the count."""
    scene = synthetic_scene(cfgs, u)
    origin = (u["x0"], u["y0"])
    wanted = {Path(p) for p in sources.values()}
    for cell, (_, f) in u["cells"].items():
        path = Path(sources[cell])
        path.parent.mkdir(parents=True, exist_ok=True)
        synthetic_frame(f, origin, scene).save(path, compress_level=6)
    for folder in {p.parent for p in wanted}:
        for old in folder.glob("frame_*.png"):
            if old not in wanted:
                old.unlink()
    return len(u["cells"])


# --- the map boundary, for the viewer ---------------------------------------------

def boundary_rings(cfgs, u, simplify_px: float = 0.5) -> list[list[float]]:
    """The ground the map is about, as rings in map pixels at ground level:
    each area's box cut to the map boundary when its config says
    "clip_to_city" (for Media, the borough), else its whole box. One flat
    list [x0, y0, x1, y1, ...] per ring, outer rings and holes alike, not
    closed: a point is inside when it is inside an odd number of rings."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    frame, cam, _ = area_setup(cfgs[0])
    parts = []
    for c in cfgs:
        clipped = city_ground(c)
        parts.append(box(*c["bbox_wgs84"]) if clipped is None else clipped)
    ground = unary_union(parts)
    return ground_rings_px(ground, frame, cam, u["x0"], u["y0"], simplify_px)


# --- the pyramid ----------------------------------------------------------------------

def _rgb(im):
    """A pyvips image as 8-bit RGB: transparency shows the map background."""
    if im.hasalpha():
        im = im.flatten(background=list(BACKGROUND))
    if im.bands != 3 or im.interpretation != "srgb":
        im = im.colourspace("srgb")
    if im.bands > 3:
        im = im[0:3]
    return im if im.format == "uchar" else im.cast("uchar")


def union_layer(u, size, sources):
    """The union as one lazy pyvips image (8-bit RGB): one PNG per cell, black
    where no area has a frame (masked to the background later). `sources` is
    {cell: path}, or a function (area, frame) -> path (36_build_occlusion.py
    joins the mask frames that way). Sequential access: dzsave walks top to
    bottom, so each PNG is decoded once. A truncated PNG (a frame still being
    written) is an error: by default libvips would load it and leave the
    missing rows black."""
    import pyvips

    strict = {"fail_on": "truncated"} if pyvips.at_least_libvips(8, 12) else {"fail": True}
    blank = pyvips.Image.black(size, size, bands=3).copy(interpretation="srgb")
    tiles = []
    for r in range(u["rows"]):
        for c in range(u["cols"]):
            if (c, r) not in u["cells"]:
                tiles.append(blank)
                continue
            path = sources(*u["cells"][(c, r)]) if callable(sources) else sources[(c, r)]
            tiles.append(_rgb(pyvips.Image.new_from_file(str(path), access="sequential", **strict)))
    return pyvips.Image.arrayjoin(tiles, across=u["cols"])


def union_mask(u, size, nodata=None):
    """255 on cells some area provides, 0 elsewhere; with nodata (shapely
    geometry in union pixels), also 0 where the source imagery is missing.
    Built cell by cell, so only cells that touch missing imagery are
    rasterized (a large union is too big for one in-memory mask)."""
    import pyvips
    from PIL import Image, ImageDraw
    from shapely.geometry import box

    off = pyvips.Image.black(size, size)
    on = (off + 255).cast("uchar")
    off = off.cast("uchar")
    tiles = []
    for r in range(u["rows"]):
        for c in range(u["cols"]):
            if (c, r) not in u["cells"]:
                tiles.append(off)
                continue
            cell = box(c * size, r * size, (c + 1) * size, (r + 1) * size)
            if nodata is None or nodata.is_empty or not nodata.intersects(cell):
                tiles.append(on)
                continue
            img = Image.new("L", (size, size), 255)
            d = ImageDraw.Draw(img)
            part = nodata.intersection(cell)
            for poly in [part] if part.geom_type == "Polygon" else list(getattr(part, "geoms", [])):
                if poly.geom_type == "Polygon" and not poly.is_empty:
                    d.polygon([(x - c * size, y - r * size) for x, y in poly.exterior.coords], fill=0)
                    for hole in poly.interiors:
                        d.polygon([(x - c * size, y - r * size) for x, y in hole.coords], fill=255)
            arr = np.asarray(img)
            tiles.append(pyvips.Image.new_from_memory(arr.tobytes(), size, size, 1, "uchar"))
    return pyvips.Image.arrayjoin(tiles, across=u["cols"])


def save_layer(img, mask, out, stem, suffix, log=print, overlap=0) -> int:
    """Cut one layer: <out>/<stem>.dzi and <stem>_files/<level>/<col>_<row>.webp.
    Returns the number of tiles. `overlap`: pixels each tile repeats of its
    neighbours on every inner side (Deep Zoom "Overlap").

    Tiles carry pixels only: metadata of the source PNGs (text chunks, EXIF,
    XMP, colour profiles) is dropped, and so is libvips's own properties file,
    so nothing about the machine or the tools that made a frame is published
    with the map."""
    import pyvips

    bg = img.new_from_image(list(BACKGROUND)).cast("uchar")
    t0 = time.time()
    strip = {"keep": "none"} if pyvips.at_least_libvips(8, 15) else {"strip": True}
    mask.ifthenelse(img, bg).dzsave(str(Path(out) / stem), tile_size=TILE_SIZE, overlap=overlap, layout="dz",
                                     suffix=suffix, **strip)
    (Path(out) / f"{stem}_files" / "vips-properties.xml").unlink(missing_ok=True)
    files = list((Path(out) / f"{stem}_files").rglob("*.webp"))
    log(f"{stem}: {len(files)} tiles, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB, "
        f"{time.time() - t0:.1f} s")
    return len(files)


def photo_nodata(cfgs, setups, u, size, manifest):
    """Missing aerial imagery in union pixels, kept only on the cells each
    area provides (None when no area has any). An area whose imagery is not
    in the manifest is skipped: nothing is known to be missing there."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    from .imagery import manifest_key
    from .nodata import nodata_geometry

    parts = []
    for cfg in cfgs:
        try:
            listed = manifest_key(cfg) in manifest
        except Exception:
            listed = False
        if not listed:
            continue
        frame, cam, _ = setups[cfg["name"]]
        geom = nodata_geometry(cfg, frame, cam, u["x0"], u["y0"])
        own = unary_union([box(c * size, r * size, (c + 1) * size, (r + 1) * size)
                           for (c, r), (a, _) in u["cells"].items() if a == cfg["name"]])
        if not geom.is_empty:
            parts.append(geom.intersection(own))
    return unary_union(parts) if parts else None


def _alive(pid: int) -> bool:
    if os.name != "posix":
        return True  # no safe way to ask; leave the folder alone
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def work_folder(out) -> Path:
    """Where a version is built before it is moved into place, and where a
    replaced version waits to be deleted: output/<name>/.tiles-work/, beside
    tiles/ (the same disk, so the moves are renames) and not inside it, so
    anything that lists tiles/*/ sees finished versions only."""
    return Path(out).parent.parent / ".tiles-work"


def recover(out) -> None:
    """Tidy what a build that died left in the work folder for this version:
    its unfinished pyramid is removed, and a version it had moved aside to
    replace is put back if the replacement never arrived. Folders of builds
    that are still running are left alone."""
    out = Path(out)
    work = work_folder(out)
    if not work.is_dir():
        return
    for p in sorted(work.iterdir()):
        for kind in ("building", "replaced"):
            prefix = f"{out.name}.{kind}-"
            pid = p.name[len(prefix):]
            if not p.name.startswith(prefix) or not pid.isdigit() or _alive(int(pid)):
                continue
            if kind == "replaced" and not out.exists() and (p / "map.json").exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                p.rename(out)
            else:
                shutil.rmtree(p)
    if not any(work.iterdir()):
        work.rmdir()


def plan_map(cfgs, name, version, *, stage, prompt="", root=REPO_ROOT, label=None, manifest=None,
             known_areas=(), credit_only=None, credit_skip=None, overlap=0, note=None, model=None) -> dict:
    """Everything about a map that needs no pixels: the union lattice, the
    frame paths, the fit, the boundary, the credits and the map.json that
    would be written (without "frames", which needs the files). Raises
    ValueError when the areas do not share a screen space.

    note: a remark on this cut for the pages to show (note_text). model:
    the image model's name, for a drawn stage whose run records do not
    name it (drawing_facts); a preview has no model, so naming one there
    is a ValueError."""
    root = Path(root)
    note = note_text(note)
    names = [c["name"] for c in cfgs]
    if len(set(names)) != len(names):
        raise ValueError(f"an area is listed twice: {names}")
    for what, value in [("map name", name), ("version", version), *(("area name", n) for n in names)]:
        if not safe_name(value):
            raise ValueError(f"{what} {value!r} cannot be used: letters, digits, '.', '-' and '_' only, starting "
                             "with a letter or digit, at most 40 characters")
    if stage not in PREVIEW_STAGES and not (safe_name(stage) and safe_name(prompt)):
        raise ValueError(f"stage {stage!r} and run name {prompt!r} must be plain folder names")
    if stage in PREVIEW_STAGES and is_finished_version(version):
        raise ValueError(f"{version} is a finished map's name; a preview ({stage}) takes another, "
                         f"e.g. {DEFAULT_VERSION[stage]}")
    drawing = None
    if stage not in PREVIEW_STAGES:
        drawing = drawing_facts(root, names, prompt, model)
    elif model:
        raise ValueError(f"a model was named ({model!r}), but a preview ({stage}) is not drawn by one")
    check_same_space(cfgs)
    setups = {c["name"]: area_setup(c) for c in cfgs}
    u = union_lattice([(n, setups[n][2]) for n in names])
    size = cfgs[0]["camera"]["frame_px"]
    width, height = u["cols"] * size, u["rows"] * size
    fit = fit_lonlat_to_px_union(cfgs, u["x0"], u["y0"])
    sources, overrides = frame_sources(u, names, stage, prompt, root)

    manifest = manifest or {}
    keys = []
    for c in cfgs:
        # An area's config may name files of its own that the map does not use
        # ("credit_skip": shell patterns), so the choice is kept with the area
        keys += select_keys(area_manifest_keys(manifest, c, known_areas), skip=c.get("credit_skip"))
    keys = select_keys(list(dict.fromkeys(keys)), credit_only, credit_skip)
    sources_of_data = data_sources(manifest, keys)
    credits = [g["credit"] for g in sources_of_data]
    description = DESCRIPTIONS.get(stage, DESCRIPTIONS[None])
    rings = boundary_rings(cfgs, u)
    xs = [x for r in rings for x in r[0::2]]
    ys = [y for r in rings for y in r[1::2]]
    meta = {
        "area": name,
        "label": ((label or " + ".join(c["label"] for c in cfgs)) + LABEL_SUFFIX.get(stage, "")
                  + (f" ({note})" if note else "")),
        "note": note,
        "areas": [{"area": c["name"], "label": c["label"], "cells": u["counts"][c["name"]]} for c in cfgs],
        "version": version,
        "stage": stage,
        "preview": stage in PREVIEW_STAGES,
        "description": description,
        "dzi": "map.dzi",
        "layers": {"illustration": "map.dzi"},
        "width": width,
        "height": height,
        "tile_size": TILE_SIZE,
        "overlap": overlap,
        "background": "#%02x%02x%02x" % BACKGROUND,
        "fit": fit,
        "lattice_origin_px": [u["x0"], u["y0"]],
        "boundary": {
            "about": ("The ground this map is about, in map pixels at ground level. rings: one flat list "
                      "[x0, y0, x1, y1, ...] per ring, not closed; a point is inside when it is inside an "
                      "odd number of rings."),
            "rings": rings,
            "bounds_px": [min(xs), min(ys), max(xs), max(ys)],
        },
        "source": {RENDER_STAGE: "renders", SYNTHETIC_STAGE: "synthetic"}.get(stage, f"{prompt}/{stage}"),
        "drawing": drawing,
        "frames": None,  # frames_record(), filled in by the build
        "band_overrides": overrides,
        "built": date.today().isoformat(),
        "built_at": None,  # filled in by the build, with build_id
        "build_id": None,
        "credits": credits_line(description, credits, stage),
        "data_credits": credits,
        "data_sources": sources_of_data,
        "origin_credit": ORIGIN_CREDIT,
    }
    return {"u": u, "size": size, "setups": setups, "sources": sources, "names": names, "meta": meta,
            "credit_files": keys}


def build_map(cfgs, name, version, *, stage, prompt="", root=REPO_ROOT, label=None, manifest=None,
              known_areas=(), credit_only=None, credit_skip=None, with_photo=False, quality=None,
              overlap=0, dry_run=False, force=False, log=print, note=None, model=None) -> dict:
    """Cut one map into <root>/output/<name>/tiles/<version>/ and return its
    map.json (see the module docstring). Raises SystemExit with a plain
    message when it refuses: a frame is missing, unreadable or the wrong
    size, a drawing is newer than its repaint, or the version exists.

    note, model: what the pages say about this cut (plan_map). How a drawn
    stage was drawn is read from the run's own records and logged; where
    there are none the log says so, and the about page will.

    The pyramid is written to a work folder (output/<name>/.tiles-work/) and
    renamed into tiles/ when complete, so a failed build leaves nothing
    behind and the viewer never sees half a version. A version is never
    overwritten unless `force`, which is for local previews only: it is
    refused when the version has been frozen
    (output/<name>/FROZEN_<version>.json).
    quality: None for lossless WebP (pixel art bleeds under lossy codecs),
    or 1-100 for lossy.
    overlap: 0 as the original maps and the tools that read tiles directly
    (overlays, prints, flyover) expect. With 0, OpenSeadragon's 2D canvas
    drawer, which it picks on iPhones and iPads, draws every tile one pixel
    larger to hide seams, so at 1:1 the picture is stretched by 1/512 within
    each tile; with 1 it draws tiles at their true size. Its WebGL drawer
    (everywhere else) is exact either way."""
    root = Path(root)
    if not 0 <= int(overlap) <= 8:
        raise SystemExit(f"overlap is 0 to 8 pixels, not {overlap}")
    try:
        plan = plan_map(cfgs, name, version, stage=stage, prompt=prompt, root=root, label=label,
                        manifest=manifest, known_areas=known_areas, credit_only=credit_only,
                        credit_skip=credit_skip, overlap=int(overlap), note=note, model=model)
    except ValueError as e:
        raise SystemExit(str(e))
    u, size, sources, names, meta = plan["u"], plan["size"], plan["sources"], plan["names"], plan["meta"]
    per_area = ", ".join(f"{n} {u['counts'][n]}" for n in names)
    log(f"union: {u['cols']} x {u['rows']} cells = {meta['width']:,} x {meta['height']:,} px; "
        f"{len(u['cells'])} cells ({per_area}); lattice corner ({u['x0']}, {u['y0']}) px; "
        f"fit max error {meta['fit']['max_error_px']:.2e} px")
    log(f"stage {stage}: frames from {sorted({str(Path(p).parent) for p in sources.values()})}"
        f"{'; band overrides (water_band/): ' + str(meta['band_overrides']) if meta['band_overrides'] else ''}")
    if meta["note"]:
        log(f"note: {meta['note']}")
    if stage not in PREVIEW_STAGES:
        for entry in meta["drawing"] or []:
            log(f"drawing ({', '.join(entry['areas'])}): {drawing_words(entry)}")
        unrecorded = [n for n in names if n not in {a for e in meta["drawing"] or [] for a in e["areas"]}]
        if unrecorded:
            log(f"drawing: no record of run {prompt} for {', '.join(unrecorded)} (output/<area>/joint/{prompt}/"
                f"{RUN_RECORDS[0]} or {RUN_RECORDS[1]}): the about page will say that the method was not recorded")
    log(f"credits ({len(plan['credit_files'])} manifest entries): {meta['credits']}")
    shown = {c.casefold() for c in meta["data_credits"]}
    left_out = sorted({" ".join(str(e["credit"]).split()) for e in (manifest or {}).values()
                       if isinstance(e, dict) and e.get("credit")
                       and " ".join(str(e["credit"]).split()).casefold() not in shown})
    if left_out:
        log(f"credits in the manifest that this map does not show (other areas' files, or left out on "
            f"request): {left_out}")

    out = root / "output" / name / "tiles" / version
    frozen = root / "output" / name / f"FROZEN_{version}.json"
    exists = out.is_dir() and any(out.iterdir())      # whatever is there, it is not replaced unasked
    refused = None
    if exists and not force:
        refused = f"{out} already exists; versions are immutable, pick a new --version"
    elif exists and frozen.exists():
        refused = f"{out} is frozen ({frozen.name}); it is never replaced, pick a new --version"
    if stage == SYNTHETIC_STAGE and not dry_run and not refused:
        # Drawn before the checks, so they run on the real files
        log(f"synthetic: drew {write_synthetic_frames(cfgs, u, sources)} stand-in frames")

    problems = check_frames(u, sources, size)
    photo_sources = {cell: root / "output" / a / "renders" / f"{f.name}.png" for cell, (a, f) in u["cells"].items()}
    photo_problems = check_frames(u, photo_sources, size) if with_photo else {"missing": [], "bad": []}
    stale = []
    if stage not in PREVIEW_STAGES:
        # A cell's PNG older than its owner's drawing (a redraw merged, its
        # repaint or a later area's water_band re-repaint not rerun) would put
        # a superseded drawing in the map
        stale = stale_known({c: (a, f.name, sources[c]) for c, (a, f) in u["cells"].items()}, prompt, root)
    if stage == SYNTHETIC_STAGE and dry_run:
        log("synthetic: the stand-in frames are drawn by the real run")
    else:
        log(f"frames missing: {len(problems['missing'])} of {len(u['cells'])}; wrong size or unreadable: "
            f"{len(problems['bad'])}" + (f"; render layer missing {len(photo_problems['missing'])}, bad "
                                         f"{len(photo_problems['bad'])}" if with_photo else ""))
    stray = stray_frames(u, sources, {n: plan["setups"][n][2] for n in names})
    if stray:
        log(f"warning: {len(stray)} frame files the lattice has no frame for, e.g. {stray[:3]}: "
            "were the frames made for another lattice?")
    if dry_run:
        if exists and (out / "map.json").exists() and not problems["missing"] and not problems["bad"]:
            # Is the version that is there still what these frames would give?
            there = json.loads((out / "map.json").read_text())
            same = (there.get("frames") or {}).get("sha256") == frames_record(u, sources)["sha256"]
            log(f"{version} (built {there.get('built_at') or there.get('built')}) was cut from "
                + ("these very frames" if same else "other frames: they have changed since"))
        if refused:
            log(f"a real run would refuse: {refused}")
        return meta
    if refused:
        raise SystemExit(refused)
    if stale:
        raise SystemExit(f"{len(stale)} cells are older than their drawings, e.g. "
                         f"{[(u['cells'][c][0], u['cells'][c][1].name, str(sources[c])) for c in stale[:3]]}; "
                         "repaint those areas (and the later areas whose water_band/ covers them) first")
    for what, p in (("", problems), ("render layer: ", photo_problems)):
        if p["missing"]:
            raise SystemExit(f"{what}{len(p['missing'])} of {len(u['cells'])} frames are missing, e.g. "
                             f"{p['missing'][:3]}; nothing written")
        if p["bad"]:
            raise SystemExit(f"{what}{len(p['bad'])} frames cannot be used, e.g. "
                             f"{[f'{a} {b}' for a, b in p['bad'][:3]]}; nothing written")
    import pyvips

    suffix = ".webp[lossless]" if quality is None else f".webp[Q={int(quality)}]"
    recover(out)
    work = work_folder(out) / f"{version}.building-{os.getpid()}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    try:
        used = [sources, photo_sources] if with_photo else [sources]
        before = [frames_state(u, src) for src in used]
        meta["frames"] = frames_record(u, sources)
        # A name for this build: it changes whenever a version is cut again, so a
        # viewer can add it to tile addresses and never show a replaced build's
        # tiles from the browser cache
        now = datetime.now(timezone.utc)
        meta["built_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        meta["build_id"] = hashlib.sha256(json.dumps(
            [meta["frames"]["sha256"], stage, prompt, int(overlap), quality, bool(with_photo), now.isoformat()]
        ).encode()).hexdigest()[:12]
        try:
            save_layer(union_layer(u, size, sources), union_mask(u, size), work, "map", suffix, log, int(overlap))
            if with_photo:
                nodata = photo_nodata(cfgs, plan["setups"], u, size, manifest or {})
                # Photos tolerate lossy compression; about 4x smaller than lossless
                save_layer(union_layer(u, size, photo_sources), union_mask(u, size, nodata), work, "photo",
                           ".webp[Q=82]", log, int(overlap))
                meta["layers"]["photo"] = "photo.dzi"
                meta["photo_credits"] = PHOTO_CREDITS
        except pyvips.Error as e:
            raise SystemExit("the pyramid could not be cut: a frame could not be decoded (is it still being "
                             f"written?) or the tiles could not be saved; nothing written: "
                             f"{str(e).strip().splitlines()[-1].strip()}")
        if [frames_state(u, src) for src in used] != before:
            raise SystemExit("frames changed while the pyramid was being cut (is a render still running?); "
                             "nothing written, run again when they are complete")
        # map.json is written last: a folder with a map.json is a whole version
        (work / "map.json").write_text(json.dumps(meta, indent=2) + "\n")
        out.parent.mkdir(parents=True, exist_ok=True)
        old = None
        if out.exists():
            old = work_folder(out) / f"{version}.replaced-{os.getpid()}"
            out.rename(old)
        work.rename(out)
        if old is not None:
            shutil.rmtree(old)
    finally:
        if work.exists():
            shutil.rmtree(work)
        if work_folder(out).is_dir() and not any(work_folder(out).iterdir()):
            work_folder(out).rmdir()
    log(f"-> {out}")
    return meta
