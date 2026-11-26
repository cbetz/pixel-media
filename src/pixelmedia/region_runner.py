"""One command per region: fetch, build, render, check, gate, draw, collect,
repaint, report (scripts/22_run_region.py).

The runner calls the existing scripts as they are; this module plans the
steps, decides which are already done, applies the stop gates before any
GPU spend and runs the loop. Everything here takes its I/O as arguments
(paths, an `execute` function, a clock), so tests/test_region_runner.py
covers it without network, GPU or subprocesses.

Resumable: a step is skipped when its outputs exist and are newer than its
inputs. A fetch is skipped when its raw files exist and were fetched for the
extent of today's frames (the box each file's manifest entry records): raw
files are immutable, and a file fetched for another box, after the camera
or the frames were edited, is one the fetch script refuses to reuse. The
runner then stops and says which file to delete (_fetched_for).

The inputs of the steps before the GPU include their code (code_inputs: the
script and every module of the package it reaches, the renderer's page for
the renders) and the reviewed lists the scene build reads (the landmark
entries a machine keeps out of git among them), so an edit of either redoes
the step: the scene build's own caches then decide how much of it is
computed again. The GPU launch is never repeated once its
call.json exists; collecting is repeated until the result arrives. The
repaint after the drawing is redone when the area config or the reviewed
holds change, as well as its water-bodies file.

The data steps (fetch_steps) are Media's: the boundary, then one step per
fetch script, in an order that respects what each reads. Three of them are
not judged by raw files alone:
  01b  the footprint merge writes a derived file (data/processed/
       <area>_buildings.geojson, the one the scene build reads). It is done
       when that file is the merge the config asks for of the downloads on
       disk: the file records each input's checksum, the merge parameters,
       the datum shift and the ground it was cut to (_merge_done). File
       times say nothing here: an edit elsewhere in the config must not
       start the merge, whose output feeds every cached step of the scene
       build
  03   imagery is done when the manifest has the area's imagery entry
       (pixelmedia.imagery.manifest_key), written for today's frames, and
       every tile the area needs (imagery.area_tiles) is on disk
       (_imagery_done); the tile folder is shared by areas
  04c  LiDAR (configs whose scene reads it: shapes, trees, a photo step
       or the water, see lidar_tiles.uses_lidar) is done when the grid is
       cached or every tile in the area's list is on disk
The original pipeline's other fetchers (04n golf, 04o piers, 04p and 04q
bridges, 04r transit) are not planned: Media's config sets none of the
options that read their files ("golf_correct", "vessels", "bridge_*"), and
a config that did would have to fetch them by hand first.

Gates (all reported together; any one stops the run before the GPU):
  alignment  a frame failing the 09 rule (pixelmedia.qa.alignment_failed)
             that isn't a reviewed exception, or no alignment report
  needles    a needle (18_qa_scan.py) not in config/qa_exceptions.json
  facades    facade match rate under FACADE_MIN_MATCH (configs with
             "facades"): "facade_match_rate" in the scene QA file, whatever
             the facade mode means by a match. In Philadelphia it was the
             share of footprints joined to a property record; a mode without
             records has to write its own share under the same key, or the
             gate stops the run with "no facade match rate"
  budget     the drawing's estimated cost over --budget-usd: the passes the
             sampler will make over the canvas (windows x steps,
             drawing_estimate) at SECONDS_PER_FORWARD on an H100; run
             frames x USD_PER_FRAME when the canvas is not known
"""

from __future__ import annotations

import ast
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# Whether a config's scene reads the LiDAR grid: one rule, shared with the
# prune of raw tiles (the fetch is planned and the grid watched by it)
from .lidar_tiles import uses_lidar  # noqa: F401  (also this module's own name for it)

# GPU cost per frame drawn in one joint run, measured on the original
# pipeline's Philadelphia regions, Oct. 27: South 672 frames in 113 min for
# $7.42 = $0.011 and 0.17 min a frame. Known-band frames are not decoded but
# still go through every denoising window, so time follows the whole canvas
# (West: 158 frames, 132 new, 28.1 min = 0.18 min per canvas frame), and the
# budget counts every frame in the run. An estimate; it has not been measured
# on a region as small as Media's 28 frames, where the job's start-up (not in
# these figures) is a larger share.
USD_PER_FRAME = 0.011
GPU_MIN_PER_FRAME = 0.17
H100_PER_HOUR = 3.95  # Modal list price, as in 15_joint_sample.py
# One pass of the model over one window, with everything else a run does
# spread over the passes: the original pipeline's Old City drawing made 476
# passes in 5.4 min (0.68 s), a larger one 4,860 in 54.3 min (0.67 s;
# CHANGELOG). Start-up of the job (1 to 3 min) is not in it
SECONDS_PER_FORWARD = 0.68
# Denoising steps by --lightning, as scripts/15_joint_sample.py sets them
LIGHTNING_STEPS = {"4": 4, "8": 8, "none": 40}
FACADE_MIN_MATCH = 0.95

# Every region of the map in draw order (earlier-drawn first: the precedence
# for known bands and for the merged map). Media Borough is the only region.
# A neighbouring township becomes one by adding its boundary
# (scripts/04l_fetch_city_limits.py), its config (config/<name>.json with
# "clip_to_city": true and the same "projection_origin") and its name here.
# The name is the original pipeline's, where the regions tiled a city.
CITY_REGIONS = ["media_borough"]


class StepFailed(RuntimeError):
    pass


@dataclass(frozen=True)
class Status:
    """What a step's own `done` check found. Truthy when the step is done;
    `why` says what is there or what is missing, for the log and --plan.
    `stop`: the step is not done and running it cannot make it so (a raw
    file that must be deleted by hand first): the run stops there, with
    `why`, instead of running and retrying the step."""
    ok: bool
    why: str
    stop: bool = False

    def __bool__(self) -> bool:
        return self.ok


@dataclass
class Options:
    run_name: str | None
    known: list[str]
    known_run: str | None = None
    style: str | None = None
    prompt_text: str | None = None
    lightning: str = "8"
    budget_usd: float = 15.0
    stop_before_gpu: bool = False
    no_wait: bool = False
    poll_s: float = 120.0
    max_wait_s: float = 5 * 3600.0  # the GPU job's own cap is 4 h


@dataclass
class Step:
    name: str
    cmd: list[str]  # the script and its arguments, run with the runner's Python
    outputs: list[Path]
    inputs: list[Path] = field(default_factory=list)
    phase: str = "build"  # fetch | build | check | gpu | collect | post
    area_env: bool = True  # run with PM_AREA=<area>
    retries: int = 0
    retry_wait_s: float = 0.0
    ok_codes: tuple = (0,)
    done: Callable[[], bool | Status] | None = None  # replaces the outputs check
    launch_once: bool = False  # never rerun once outputs exist


def fresh(step: Step) -> tuple[bool, str]:
    """(done?, why) for a step. Done means: its own check passes, or every
    output exists and (unless launch_once) none is older than any input."""
    if step.done is not None:
        found = step.done()
        ok = bool(found)
        return ok, getattr(found, "why", "") or ("done" if ok else "not done")
    missing = [p for p in step.outputs if not Path(p).exists()]
    if missing:
        return False, f"{len(missing)} output(s) missing, e.g. {missing[0]}"
    if step.launch_once or not step.inputs:
        return True, "outputs exist"
    oldest = min(Path(p).stat().st_mtime for p in step.outputs)
    newer = [p for p in step.inputs if Path(p).exists() and Path(p).stat().st_mtime > oldest]
    if newer:
        return False, f"input newer than outputs: {newer[0]}"
    return True, "outputs newer than inputs"


def blocked(step: Step) -> str | None:
    """Why running a step that is not done would not repair it (its check
    answered with `stop`), or None for a step that is done or can be run."""
    if step.done is None:
        return None
    found = step.done()
    return getattr(found, "why", None) if not found and getattr(found, "stop", False) else None


def _raw(root: Path, *names: str) -> list[Path]:
    return [root / "data" / "raw" / n for n in names]


def _same_extent(a, b) -> bool:
    """Two boxes [west, south, east, north] as the fetch scripts compare
    them (sources.already_fetched): to seven decimals."""
    return [round(float(v), 7) for v in a] == [round(float(v), 7) for v in b]


def _fetched_for(root: Path, cfg: dict, outputs: list[Path]) -> Callable[[], Status]:
    """A fetch step is done when its raw files exist and each was fetched
    for the extent the config asks for now: the box its manifest entry
    records (data/raw/MANIFEST.json, "bbox_wgs84") equals
    projection.render_extent_wgs84(cfg), the box every fetch script of the
    plan hands to sources.already_fetched.

    A file fetched for another box cannot be made current by running its
    script, which refuses to reuse it and never overwrites a raw file: the
    check answers with `stop`, naming the file to delete. Before, the
    script was not even run, because its file existed, and the scene was
    built from data cut to the ground of other frames.

    Taken as they were (on disk is done): a file the manifest does not
    know, an entry without a box, and a config whose frames cannot be
    computed (a boundary that is not fetched yet)."""
    def check():
        missing = [p for p in outputs if not Path(p).exists()]
        if missing:
            return Status(False, f"{len(missing)} output(s) missing, e.g. {missing[0]}")
        m = root / "data" / "raw" / "MANIFEST.json"
        try:
            manifest = json.loads(m.read_text()) if m.exists() else {}
        except (ValueError, OSError):
            manifest = {}
        recorded = [(p, (manifest.get(Path(p).name) or {}).get("bbox_wgs84")) for p in outputs]
        recorded = [(p, box) for p, box in recorded if isinstance(box, list) and len(box) == 4]
        if not recorded:
            return Status(True, "outputs exist")
        from .projection import render_extent_wgs84

        try:
            extent = render_extent_wgs84(cfg)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            return Status(True, f"outputs exist (extent not compared: {type(exc).__name__} {exc})")
        for p, box in recorded:
            if not _same_extent(box, extent):
                return Status(False, f"{Path(p).name} was fetched for bbox {box}; the config's frames now show "
                                     f"{[round(v, 7) for v in extent]}. Delete the file to fetch it again (a raw "
                                     "file is never overwritten), or put the config back", stop=True)
        return Status(True, "outputs exist, fetched for the extent of today's frames")

    return check


def _imagery_done(root: Path, cfg: dict) -> Callable[[], Status]:
    """03 is done when the manifest has the area's imagery entry, the entry
    was written for today's frames, and every tile the area needs is on
    disk. The entry (scripts/03_fetch_imagery.py) gives the tile range and
    "tile_count"; the tiles are data/raw/imagery/<service>/<zoom>/
    <y>_<x>.jpg, in the folder of the config's zoom.

    The tiles the area needs are imagery.area_tiles(cfg), the list 03 cuts
    from: for a clipped area the tiles that touch the ground the kept
    frames show, not every tile of the range's box (Media: 1,279 of 1,936).
    Each must be there as a picture of more than 0 bytes, or as the empty
    <y>_<x>.none 03 leaves for a tile its source does not cover. A tile
    that is missing is not an error anywhere else: the readers take it for
    ground outside the fetch and draw it grey. A count of the pictures
    inside the box, which this check made before, let any other area's tile
    in the shared folder stand in for a missing one, and took a file of no
    bytes for a picture.

    An entry whose range or count is not today's (imagery.tile_range, the
    number of tiles needed) was written for other frames: the scene build
    reads the range from it, so 03 has to write it again. An entry without
    a count or a range (the original pipeline's tile-server downloads) is
    taken at its word, as before. Where the tiles cannot be listed (a
    boundary that is not fetched yet) the step is not done."""
    from . import imagery

    key = imagery.manifest_key(cfg)
    folder = Path("data") / "raw" / "imagery" / imagery.service(cfg) / str(cfg.get("imagery_zoom",
                                                                               imagery.DEFAULT_ZOOM))

    def check():
        m = root / "data" / "raw" / "MANIFEST.json"
        entry = json.loads(m.read_text()).get(key) if m.exists() else None
        if entry is None:
            return Status(False, f"no {key} in data/raw/MANIFEST.json")
        count, xs, ys = entry.get("tile_count"), entry.get("tile_x_range"), entry.get("tile_y_range")
        if not isinstance(count, int) or not xs or not ys:
            return Status(True, f"manifest has {key}")
        try:
            needed = imagery.area_tiles(cfg)
            x0, x1, y0, y1 = imagery.tile_range(cfg)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            return Status(False, f"the tiles the area needs cannot be listed ({type(exc).__name__} {exc})")
        if list(xs) != [x0, x1] or list(ys) != [y0, y1] or count != len(needed):
            return Status(False, f"{key} in the manifest is for other frames ({count} tiles, x {list(xs)}, y "
                                 f"{list(ys)}); today's need {len(needed)} (x {[x0, x1]}, y {[y0, y1]})")
        try:
            with os.scandir(root / folder) as found:
                sizes = {f.name: f.stat().st_size for f in found if f.is_file()}
        except OSError:
            sizes = {}
        have = sum(sizes.get(f"{y}_{x}.jpg", 0) > 0 or f"{y}_{x}.none" in sizes for x, y in needed)
        if have < len(needed):
            return Status(False, f"{have} of {len(needed)} imagery tiles on disk ({folder.as_posix()})")
        return Status(True, f"manifest has {key} and the {len(needed)} tiles the area needs are on disk")

    return check


def _lidar_done(root: Path, area: str) -> Callable[[], Status]:
    """04c is done when the grid is cached (raw tiles may be pruned after
    gridding) or when every tile in the area's list is on disk. The list
    (data/raw/lidar/<area>_tiles.txt, written by 04c) holds file names, .laz
    for the 2024 tiles Media uses and .las for uncompressed ones; each must
    be there under the name listed, because that is the name the scene build
    opens. A download in progress is a .part file and does not count, and
    neither does an empty list: a LiDAR area with no tiles cannot be gridded."""
    from .lidar_tiles import grid_valid

    def check():
        if grid_valid(root / "data" / "processed" / f"{area}_lidar_grid.npz"):
            return Status(True, "LiDAR grid cached")
        lst = root / "data" / "raw" / "lidar" / f"{area}_tiles.txt"
        if not lst.exists():
            return Status(False, f"no LiDAR grid and no tile list (data/raw/lidar/{lst.name})")
        tiles = lst.read_text().split()
        if not tiles:
            return Status(False, f"no LiDAR grid and data/raw/lidar/{lst.name} lists no tiles")
        missing = [t for t in tiles if not (lst.parent / t).is_file()]
        if missing:
            return Status(False, f"{len(missing)} of {len(tiles)} listed LiDAR tile(s) not on disk, e.g. {missing[0]}")
        return Status(True, f"all {len(tiles)} listed LiDAR tile(s) on disk")

    return check


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_inputs(cfg: dict) -> list[str]:
    """The files scripts/01b_merge_footprints.py reads for a config, from
    the repository root and in its order: one download per name under
    "footprints"."sources", then the OpenStreetMap buildings when
    "split_with_osm" is set."""
    settings = cfg.get("footprints") or {}
    a = cfg["name"]
    files = [f"data/raw/{a}_buildings_{name}.geojson" for name in settings.get("sources") or []]
    return files + ([f"data/raw/{a}_buildings_osm.json"] if settings.get("split_with_osm") else [])


def _merge_done(root: Path, cfg: dict) -> Callable[[], Status]:
    """01b is done when the footprint file is the merge the config asks for
    of the files on disk. The file's "metadata" says what it was made from:
    every input with its SHA-256, the merge parameters and the datum shift
    (scripts/01b_merge_footprints.py; the same inputs give the same file,
    byte for byte). Compared with: merge_inputs(cfg) and the checksums of
    those files now, footprints.parameters(cfg) and cfg["wgs84_to_nad83_m"].

    The ground the merge was cut to (the ground the kept frames show, which
    follows from the bbox, the camera, the frame size, max_height_m, the
    clip switches, the origin and the city line) is compared when the file
    records it: "ground_sha256" against sources.ground_sha256 of
    projection.render_ground_polygon(cfg) now. A file merged before the
    record existed is judged without it, as it was."""
    def check():
        out = root / "data" / "processed" / f"{cfg['name']}_buildings.geojson"
        if not out.exists():
            return Status(False, f"no footprint file (data/processed/{out.name})")
        try:
            meta = json.loads(out.read_text()).get("metadata")
        except (ValueError, OSError, AttributeError):
            meta = None
        recorded = meta.get("inputs") if isinstance(meta, dict) else None
        if not isinstance(recorded, list) or not all(isinstance(i, dict) and i.get("file") for i in recorded):
            return Status(False, f"data/processed/{out.name} records no inputs: merged again")
        wanted, had = merge_inputs(cfg), [i["file"] for i in recorded]
        if had != wanted:
            return Status(False, f"the footprint file was merged from {had}; the config asks for {wanted}")
        for i in recorded:
            path = root / i["file"]
            if not path.is_file():
                return Status(False, f"input missing: {i['file']}")
            if _sha256(path) != i.get("sha256"):
                return Status(False, f"input changed since the merge: {i['file']}")
        from .footprints import parameters

        try:
            params = parameters(cfg)
        except ValueError as exc:  # a misspelt parameter: the merge itself will say so
            return Status(False, str(exc))
        if meta.get("parameters") != params:
            old = meta.get("parameters") if isinstance(meta.get("parameters"), dict) else {}
            changed = sorted(k for k in {*old, *params} if old.get(k) != params.get(k))
            return Status(False, "merge parameters changed: " + ", ".join(changed))
        if meta.get("wgs84_to_nad83_m") != cfg.get("wgs84_to_nad83_m"):
            return Status(False, f"datum shift changed: merged with {meta.get('wgs84_to_nad83_m')}, the config "
                                 f"has {cfg.get('wgs84_to_nad83_m')}")
        matches = f"footprint file matches its {len(recorded)} inputs, the merge parameters"
        if meta.get("ground_sha256") is None:
            return Status(True, f"{matches} and the datum shift")
        from .projection import render_ground_polygon
        from .sources import ground_sha256

        try:
            now = ground_sha256(render_ground_polygon(cfg))
        except (KeyError, ValueError, TypeError, OSError) as exc:
            return Status(False, f"the ground of the frames cannot be computed ({type(exc).__name__} {exc})")
        if meta["ground_sha256"] != now:
            return Status(False, "the footprint file was cut to other ground than the frames show now")
        return Status(True, f"{matches}, the datum shift and the ground of the frames")

    return check


def fetch_steps(cfg: dict, root: Path) -> list[Step]:
    """The data steps for one area, in running order: the boundary, then
    every fetch script with the files it must leave in data/raw/
    (<area>_<layer>), plus the footprint merge that turns the three building
    downloads into the file the scene build reads. An order that works:
    01b needs 01's files and 04 traces open water from 04s's land cover; the
    rest are independent."""
    root = Path(root)
    a = cfg["name"]
    s = []

    def add(name, script, outputs, **kw):
        # A fetch that leaves files and has no check of its own is judged by them and by the extent they
        # were fetched for. Not the boundary: it is fetched for a box of its own, the same for every area
        if kw.get("phase", "fetch") == "fetch" and outputs and "done" not in kw and kw.get("area_env", True):
            kw["done"] = _fetched_for(root, cfg, outputs)
        s.append(Step(name=name, cmd=[f"scripts/{script}.py"], outputs=outputs, phase=kw.pop("phase", "fetch"),
                      retries=kw.pop("retries", 3), retry_wait_s=kw.pop("retry_wait_s", 30.0), **kw))

    # The boundary first: with clip_to_city every extent depends on it
    add("04l", "04l_fetch_city_limits", _raw(root, "city_limits.geojson"), area_env=False)
    # Building outlines as published: Microsoft, DVRPC and OpenStreetMap
    buildings = _raw(root, f"{a}_buildings_microsoft.geojson", f"{a}_buildings_dvrpc.geojson",
                     f"{a}_buildings_osm.json")
    add("01", "01_fetch_buildings", buildings)
    # ...merged into one footprint file. It is derived, not downloaded, and
    # is done when it is the merge the config asks for of the downloads on
    # disk (_merge_done: checksums, parameters and datum shift, as the file
    # records them). A config without a "footprints" block has nothing to
    # compare: there the build rule stands (redone when a source file or the
    # area config is newer). Not retried: a failure here is not a network
    # hiccup
    add("01b", "01b_merge_footprints", [root / "data" / "processed" / f"{a}_buildings.geojson"],
        inputs=[root / "config" / f"{a}.json", *buildings], phase="build", retries=0,
        done=_merge_done(root, cfg) if cfg.get("footprints") else None)
    add("02", "02_fetch_trees", _raw(root, f"{a}_trees.geojson"))
    add("03", "03_fetch_imagery", [], done=_imagery_done(root, cfg))
    # Land cover before water: 04 traces its open-water polygons from this file
    add("04s", "04s_fetch_landcover", _raw(root, f"{a}_landcover.tif"))
    add("04", "04_fetch_water", _raw(root, f"{a}_water.geojson"))
    # The USGS NHD server answers 504 for minutes at a time (Philadelphia's
    # North region, Oct. 24: 12 one-minute retries)
    add("04b", "04b_fetch_water_nhd", _raw(root, f"{a}_water_nhd.geojson"), retries=12, retry_wait_s=60.0)
    if uses_lidar(cfg):
        add("04c", "04c_fetch_lidar", [], done=_lidar_done(root, a))
    add("04d", "04d_fetch_highways", _raw(root, f"{a}_highways.geojson"))
    add("04e", "04e_fetch_rail", _raw(root, f"{a}_rail.geojson"))
    # Land use, zoning and the two structure inventories: physical attributes
    # only, no owner or value fields (the fetcher asks for explicit fields)
    add("04f", "04f_fetch_property", _raw(root, f"{a}_landuse.geojson", f"{a}_zoning.geojson", f"{a}_nsi.geojson",
                                          f"{a}_structures_usa.geojson"))
    add("04g", "04g_fetch_osm", _raw(root, f"{a}_osm.json"))
    add("04h", "04h_fetch_streets", _raw(root, f"{a}_streets.geojson"))
    add("04i", "04i_fetch_pools", _raw(root, f"{a}_pools.geojson"))
    add("04j", "04j_fetch_parks", _raw(root, f"{a}_parks.geojson", f"{a}_parks_osm.geojson"))
    add("04k", "04k_fetch_wetlands", _raw(root, f"{a}_wetlands.geojson"))
    return s


PACKAGE = "pixelmedia"


def code_inputs(root: Path, script: str) -> list[Path]:
    """The code a step runs: the script (a path from the repository root)
    and every module of the package it imports, directly or through other
    modules, wherever in the file the import stands (several are inside
    functions). Read from the source with ast, nothing is imported. []
    if the script is not there; a file that does not parse is listed and
    not followed.

    Only src/pixelmedia is followed: installed libraries change with the
    environment, not with an edit, and a script that another script loads
    by path is not seen."""
    root = Path(root)
    package = root / "src" / PACKAGE
    init = package / "__init__.py"
    start = root / script
    if not start.is_file():
        return []
    seen, todo = set(), [start]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, OSError, UnicodeDecodeError):
            continue
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                inside = path.parent == package
                if node.level == 0:
                    base = node.module or ""
                elif node.level == 1 and inside:
                    base = PACKAGE + ("." + node.module if node.module else "")
                else:
                    continue
                names += [base] + [f"{base}.{a.name}" for a in node.names]
        for name in names:
            if name != PACKAGE and not name.startswith(PACKAGE + "."):
                continue
            rel = name.split(".")[1:]
            found = package.joinpath(*rel).with_suffix(".py") if rel else init
            if found.is_file():
                todo += [found, init] if init.is_file() else [found]
    return [start] + sorted(seen - {start})


def _run_dirs(root: Path, area: str, run: str | None):
    out = root / "output" / area
    return out / "joint" / str(run), out / "postprocessed" / str(run) / "water"


def plan(cfg: dict, root: Path, frames: list[str], opts: Options) -> list[Step]:
    """Every step for one region, in order. `frames`: the area's frame
    names (projection.area_setup)."""
    if not opts.stop_before_gpu:
        if not opts.run_name:
            raise ValueError("--run-name is needed to draw (or use --stop-before-gpu)")
        if not opts.prompt_text:
            raise ValueError("--prompt-text is needed to draw (or use --stop-before-gpu)")
    root = Path(root)
    a = cfg["name"]
    proc = root / "data" / "processed"
    out = root / "output" / a
    steps = fetch_steps(cfg, root)
    # Everything the data steps leave behind feeds the scene, the merged
    # footprint file (01b) and the land cover (04s) included. The boundary is
    # left out: it is one file shared by every area
    data_inputs = [p for s in steps if s.name != "04l" for p in s.outputs]
    config_path = root / "config" / f"{a}.json"

    scene_index = [proc / f"{a}_tiles.json"] if cfg.get("render_tile_frames") else [proc / f"{a}_scene.json"]
    qa = proc / f"{a}_qa.json"
    grid = [proc / f"{a}_lidar_grid.npz"] if uses_lidar(cfg) else []
    # What the scene build opens besides the data steps' files: the reviewed
    # corrections and places (pixelmedia.reviewed), the reviewed facade
    # records a config names, the manifest (the imagery's tile range), and
    # for an area clipped to it the boundary, from which the frames follow
    landmarks = (cfg.get("facade_attrs") or {}).get("landmarks")
    marks = [root / landmarks] if landmarks else []
    if marks:
        # The build reads one list from two files: the tracked one, then the
        # entries kept out of git beside it, where this machine has any
        # (facade_attrs.load_landmarks). An edit of either changes the scene
        from .facade_attrs import local_landmark_file

        beside = local_landmark_file(marks[0])
        if beside.exists():
            marks.append(beside)
    reviewed = [root / "config" / name for name in (
        "height_overrides.json", "stadium_exclusions.json", "structure_exclusions.json", "part_caps.json",
        "roof_shapes.json", "ground_fills.json", "photo_overrides.json", "golf.json")]
    steps.append(Step(name="05", cmd=["scripts/05_build_scene.py"], outputs=scene_index + [qa],
                      inputs=[config_path, *data_inputs, *grid, *reviewed,
                              *([root / "config" / "vessels.json"] if cfg.get("vessels") else []),
                              *marks,
                              root / "data" / "raw" / "MANIFEST.json",
                              *([root / "data" / "raw" / "city_limits.geojson"] if cfg.get("clip_to_city") else []),
                              *code_inputs(root, "scripts/05_build_scene.py")]))
    renders = [out / "renders" / f"{f}.png" for f in frames]
    masks = [out / "masks" / f"{f}.png" for f in frames]
    # The renderer is the script, the modules it reaches and the page it drives (render/, three.js
    # included; not the hidden files a file manager leaves there)
    page = sorted(p for p in (root / "render").rglob("*") if p.is_file() and not p.name.startswith("."))
    render_code = [*code_inputs(root, "scripts/06_render.py"), *page]
    steps.append(Step(name="06_color", cmd=["scripts/06_render.py"], outputs=renders + [out / "renders" / "mosaic.png"],
                      inputs=scene_index + render_code))
    steps.append(Step(name="06_mask", cmd=["scripts/06_render.py", "--mode", "mask"], outputs=masks,
                      inputs=scene_index + render_code))
    align = out / "masks" / "alignment_report.json"
    steps.append(Step(name="09", cmd=["scripts/09_check_alignment.py"], outputs=[align],
                      inputs=scene_index + masks + code_inputs(root, "scripts/09_check_alignment.py"),
                      phase="check", ok_codes=(0, 1)))
    # The scan's thresholds are in the area config ("qa")
    steps.append(Step(name="18", cmd=["scripts/18_qa_scan.py"], outputs=[out / "qa_scan.json"],
                      inputs=scene_index + [qa, config_path] + code_inputs(root, "scripts/18_qa_scan.py"),
                      phase="check"))

    run = opts.run_name
    known_run = opts.known_run or run
    joint, water = _run_dirs(root, a, run)
    known = ",".join(opts.known)
    draw = ["scripts/15_joint_sample.py", "--full", "--volume", "--detach", "--name", str(run),
            "--lightning", opts.lightning]
    if opts.known:
        draw += ["--known-area", known, "--known-name", str(known_run)]
    if opts.style:
        draw += ["--style", opts.style]
    if opts.prompt_text:
        draw += ["--prompt-text", opts.prompt_text]
    steps.append(Step(name="15_launch", cmd=draw, outputs=[joint / "call.json"], inputs=renders, phase="gpu",
                      launch_once=True))
    steps.append(Step(name="15_collect", cmd=["scripts/15_joint_sample.py", "--collect", "--name", str(run)],
                      outputs=[joint / "result.json"], phase="collect", launch_once=True))
    repaint = ["scripts/10_repaint_water.py", "--prompt", str(run), "--invented-water", "fix"]
    if opts.known:
        repaint += ["--known-area", known, "--known-prompt", str(known_run)]
    # The repaint reads the water bodies the scene build writes, where it writes any
    # (waterpaint.water_bodies_path), the area config ("repaint_river", "repaint_bodies",
    # "repaint_round_plain", and what decides how it goes through the frames) and the reviewed holds of the
    # invented-water pass
    steps.append(Step(name="10", cmd=repaint, outputs=[water / "report.json"],
                      inputs=[joint / "result.json", proc / f"{a}_water_bodies.geojson", config_path,
                              root / "config" / "invented_water_holds.json"], phase="post"))
    scan = out / "invented_water_scan" / str(run)
    steps.append(Step(name="10b", cmd=["scripts/10b_scan_invented_water.py", "--areas", a, "--prompt", str(run),
                                       "--out", str(scan)],
                      outputs=[scan / "blobs.json"], inputs=[water / "report.json"], phase="post"))
    return steps


def run_steps(steps: list[Step], execute: Callable[[Step], int], sleep=time.sleep, log=print) -> list[dict]:
    """Run each step that isn't fresh, retrying failures. Raises StepFailed
    when a step's last attempt fails or it leaves outputs missing, and,
    without running it, at a step whose check says that running cannot
    repair it (Status.stop)."""
    records = []
    for step in steps:
        ok, why = fresh(step)
        if ok:
            log(f"[{step.name}] skip ({why})")
            records.append({"step": step.name, "status": "skipped", "why": why})
            continue
        stop = blocked(step)
        if stop:
            raise StepFailed(f"step {step.name} cannot be made current by running it: {stop}")
        log(f"[{step.name}] run ({why})")
        t0 = time.monotonic()
        for attempt in range(1, step.retries + 2):
            code = execute(step)
            if code in step.ok_codes:
                break
            if attempt <= step.retries:
                log(f"[{step.name}] exit {code}; retry {attempt}/{step.retries} in {step.retry_wait_s:.0f} s")
                sleep(step.retry_wait_s)
        else:
            raise StepFailed(f"step {step.name} failed (exit {code}) after {step.retries + 1} attempt(s): "
                             f"{' '.join(step.cmd)}")
        if step.phase != "collect" and not fresh(step)[0]:
            raise StepFailed(f"step {step.name} finished but {fresh(step)[1]}")
        records.append({"step": step.name, "status": "ran", "attempts": attempt, "exit": code,
                        "seconds": round(time.monotonic() - t0, 1)})
    return records


def _meters(lonlat_a, lonlat_b) -> float:
    """Distance between two nearby lon/lat points (equirectangular)."""
    lat = math.radians((lonlat_a[1] + lonlat_b[1]) / 2)
    dx = (lonlat_a[0] - lonlat_b[0]) * 111_320.0 * math.cos(lat)
    dy = (lonlat_a[1] - lonlat_b[1]) * 110_574.0
    return math.hypot(dx, dy)


def frame_cells(names) -> list[tuple[int, int]] | None:
    """(col, row) of each frame named "frame_<col>_<row>" (projection.Frame
    .name), or None if there are no names or one is not of that form."""
    import re

    cells = []
    for name in names:
        m = re.fullmatch(r"frame_(\d+)_(\d+)", str(name))
        if not m:
            return None
        cells.append((int(m.group(1)), int(m.group(2))))
    return cells or None


def drawing_estimate(cells, frame_px: int = 1024, steps: int = 8) -> dict:
    """What one joint drawing of these frames costs, from what the sampler
    does (gpu/modal_app.py, pixelmedia.windows): the canvas is the lattice
    rectangle of the frames' cells [(col, row)]; windows of 1,024 px on a
    768 px stride cover it in two grids that take turns over the denoising
    steps; a window runs if it touches a frame. Every pass costs
    SECONDS_PER_FORWARD on an H100 at H100_PER_HOUR.

    Frames times a per-frame rate (USD_PER_FRAME, measured on large compact
    regions) underestimates a small or ragged area, where more windows hang
    over the edge: Media's 28 frames on a 10 x 7 canvas take 564 passes,
    20 a frame against 15 to 16 (review of Nov. 24, D-10).

    Not in the estimate: the job's start-up, and the repair pass of a region
    drawn beside known areas. Raises ValueError for no cells or a canvas
    smaller than one window."""
    import numpy as np

    from .windows import active_grids, two_grids

    cells = list(cells)
    if not cells:
        raise ValueError("no frames to estimate a drawing for")
    cols = max(c for c, _ in cells) + 1
    rows = max(r for _, r in cells) + 1
    cell = int(frame_px) // 8  # latent cells per frame side
    active = np.zeros((rows * cell, cols * cell), bool)
    for c, r in cells:
        active[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = True
    grids = active_grids(two_grids(rows * cell, cols * cell), active)
    forwards = sum(len(grids[i % len(grids)]) for i in range(int(steps)))
    seconds = forwards * SECONDS_PER_FORWARD
    return {"basis": "windows x steps", "canvas_frames": [cols, rows], "windows_per_grid": [len(g) for g in grids],
            "steps": int(steps), "forwards": forwards, "seconds_per_forward": SECONDS_PER_FORWARD,
            "gpu_min": round(seconds / 60, 1), "usd": round(seconds / 3600 * H100_PER_HOUR, 2)}


def needle_reviewed(needle: dict, area: str, lonlat, exceptions: dict) -> dict | None:
    """The exceptions entry that covers this needle, or None: the same id
    in one of the entry's areas, or (any area) within match_m meters and
    match_h_m of height."""
    match_m = exceptions.get("match_m", 3.0)
    match_h = exceptions.get("match_h_m", 2.0)
    for e in exceptions.get("needles", []):
        if e.get("id") == str(needle["id"]) and area in e.get("areas", []):
            return e
        if (e.get("lonlat") and lonlat is not None and _meters(e["lonlat"], lonlat) <= match_m
                and abs(e.get("h_m", -1e9) - needle["h_m"]) <= match_h):
            return e
    return None


def evaluate_gates(area: str, alignment_rows, needles, scene_qa: dict, exceptions: dict, to_lonlat,
                   run_frames: int, new_frames: int, budget_usd: float, facades_required: bool,
                   estimate: dict | None = None) -> dict:
    """Every stop gate before GPU spend. alignment_rows: the alignment
    report's rows (None if missing); needles: qa_scan.json's; to_lonlat:
    local_xy -> (lon, lat) in this area's frame. estimate: the drawing's
    cost by its windows (drawing_estimate), which the budget gate then
    uses; without it the budget is run_frames x USD_PER_FRAME, as before."""
    from .qa import alignment_failed

    failures, details = [], {}
    if alignment_rows is None:
        failures.append({"gate": "alignment", "message": "no alignment report (09_check_alignment.py didn't run)"})
    else:
        reviewed = {e["frame"] for e in exceptions.get("alignment", []) if e.get("area") == area}
        bad = [r for r in alignment_rows if alignment_failed(r)]
        details["alignment_failed_frames"] = [r["frame"] for r in bad]
        unreviewed = [r for r in bad if r["frame"] not in reviewed]
        if unreviewed:
            failures.append({"gate": "alignment", "message": f"{len(unreviewed)} frame(s) FAIL alignment: " + ", ".join(
                f"{r['frame']} (IoU 1px {r['iou_1px']}, shift {r['best_shift_px']})" for r in unreviewed[:10])})
    hits = []
    for n in needles or []:
        ll = to_lonlat(n["local_xy"]) if n.get("local_xy") is not None else None
        entry = needle_reviewed(n, area, ll, exceptions)
        hits.append({"id": n["id"], "h_m": n["h_m"], "lonlat": ll, "reviewed": entry.get("id") if entry else None})
    details["needles"] = hits
    new_needles = [h for h in hits if h["reviewed"] is None]
    if new_needles:
        failures.append({"gate": "needles", "message": f"{len(new_needles)} needle(s) not in config/qa_exceptions.json "
                         "(check each on the aerial): " + ", ".join(
                             f"{h['id']} {h['h_m']:.1f} m at {tuple(round(v, 6) for v in h['lonlat'] or ())}"
                             for h in new_needles[:10])})
    rate = scene_qa.get("facade_match_rate") if scene_qa else None
    details["facade_match_rate"] = rate
    if facades_required and (rate is None or rate < FACADE_MIN_MATCH):
        failures.append({"gate": "facades", "message": f"facade match rate {rate} under {FACADE_MIN_MATCH}"
                         if rate is not None else "no facade match rate in the scene QA (facades not applied?)"})
    if estimate:
        est, gpu_min = estimate["usd"], estimate["gpu_min"]
        cost = (f"{estimate['forwards']} forward passes ({' + '.join(str(n) for n in estimate['windows_per_grid'])} "
                f"windows, {estimate['steps']} steps) x {estimate['seconds_per_forward']} s at ${H100_PER_HOUR}/h")
        details["estimate"] = estimate
    else:
        est, gpu_min = round(run_frames * USD_PER_FRAME, 2), round(run_frames * GPU_MIN_PER_FRAME, 1)
        cost = f"{run_frames} frames x ${USD_PER_FRAME}"
    if est > budget_usd:
        failures.append({"gate": "budget", "message": f"{cost} = ${est:.2f} exceeds the ${budget_usd:.2f} budget"})
    return {"pass": not failures, "failures": failures, "run_frames": run_frames, "new_frames": new_frames,
            "estimated_usd": est, "estimated_gpu_min": gpu_min, "budget_usd": budget_usd, **details}


def _load(path: Path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def run_estimate(cfg: dict, frames: list[str], opts: Options) -> dict | None:
    """drawing_estimate for a run: the canvas from the frame names, the frame
    size from the config (1,024 px without one) and the steps from
    --lightning. None when the names do not say where the frames are, or the
    canvas is smaller than a window: the budget gate then counts frames."""
    cells = frame_cells(frames)
    if cells is None:
        return None
    try:
        return drawing_estimate(cells, int((cfg.get("camera") or {}).get("frame_px", 1024)),
                                LIGHTNING_STEPS.get(str(opts.lightning), 8))
    except ValueError:
        return None


def run_region(cfg: dict, root: Path, frames: list[str], new_frames: int, opts: Options, execute, to_lonlat,
               exceptions: dict, sleep=time.sleep, clock=time.monotonic, log=print) -> dict:
    """The whole region run. Returns (and writes) output/<area>/region_report.json;
    status is one of stopped_at_gates, ready_for_gpu, drawing, done."""
    root = Path(root)
    a = cfg["name"]
    steps = plan(cfg, root, frames, opts)
    by = {s.name: s for s in steps}
    report = {"area": a, "run": opts.run_name, "known": opts.known, "known_run": opts.known_run or opts.run_name,
              "frames": len(frames), "new_frames": new_frames, "steps": [],
              "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out_path = root / "output" / a / "region_report.json"

    def finish(status, **extra):
        report.update(status=status, finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        log(f"{a}: {status} -> {out_path}")
        return report

    pre = [s for s in steps if s.phase in ("fetch", "build", "check")]
    report["steps"] += run_steps(pre, execute, sleep, log)

    scan = _load(root / "output" / a / "qa_scan.json") or {}
    gates = evaluate_gates(a, _load(by["09"].outputs[0]), scan.get("needles", []),
                           _load(root / "data" / "processed" / f"{a}_qa.json") or {}, exceptions, to_lonlat,
                           run_frames=len(frames), new_frames=new_frames, budget_usd=opts.budget_usd,
                           facades_required=bool(cfg.get("facades")), estimate=run_estimate(cfg, frames, opts))
    report["gates"] = gates
    if not gates["pass"]:
        for f in gates["failures"]:
            log(f"STOP [{f['gate']}] {f['message']}")
        return finish("stopped_at_gates")
    log(f"gates pass: {len(frames)} frames ({new_frames} new), est. ${gates['estimated_usd']:.2f} "
        f"(~{gates['estimated_gpu_min']:.0f} GPU min)")
    if opts.stop_before_gpu:
        return finish("ready_for_gpu")

    launch, collect = by["15_launch"], by["15_collect"]
    renders_newer = fresh(Step(name="x", cmd=[], outputs=launch.outputs, inputs=launch.inputs))
    if launch.outputs[0].exists() and not renders_newer[0]:
        log(f"WARNING: renders changed after {launch.name} started ({renders_newer[1]}); not relaunching")
    report["steps"] += run_steps([launch], execute, sleep, log)

    t0 = clock()
    while not fresh(collect)[0]:
        report["steps"] += run_steps([collect], execute, sleep, log)
        if fresh(collect)[0]:
            break
        if opts.no_wait or clock() - t0 >= opts.max_wait_s:
            return finish("drawing", note="drawing still running on Modal; rerun the same command to collect")
        sleep(opts.poll_s)
    result = _load(collect.outputs[0]) or {}
    secs = result.get("total_seconds") or result.get("wall_seconds")
    report["gpu"] = {"total_seconds": secs,
                     "estimated_cost_usd": round(secs / 3600 * H100_PER_HOUR, 2) if secs else None}

    report["steps"] += run_steps([by["10"], by["10b"]], execute, sleep, log)
    water = _load(by["10"].outputs[0]) or {}
    report["invented_water"] = water.get("invented_water")
    blobs = _load(by["10b"].outputs[0])
    if blobs is not None:
        flagged = [b for b in blobs if not b.get("exempt")]
        report["invented_water_scan"] = {"flagged_blobs": len(flagged),
                                         "flagged_px": sum(b.get("area_px", 0) for b in flagged),
                                         "review": str(by["10b"].outputs[0].parent)}
    return finish("done")
