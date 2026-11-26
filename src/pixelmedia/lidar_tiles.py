"""Which raw LiDAR tiles an area needs, where they come from, and which can
be deleted.

Tiles come from a *collection*: one published point cloud with its tile
index, naming scheme and download folder (COLLECTIONS). An area picks its
collection with the config key {"lidar": {"collection": ...}}; configs
without the key get the City of Philadelphia's 2022 flight, which the
pipeline was first built on.

- "pa17_2024_south" (Media): USGS 3DEP project PA_17County_D24, flown over
  Media on Dec. 13, 2024 (leaf-off), quality level 1, about 20 returns per
  m². The PASDA copy (dataset 2996): LAZ 1.4 tiles of 2,500 x 2,500 ft
  (60-100 MB each), NAD83(2011) / Pennsylvania South in US survey feet
  (EPSG:6565) with NAVD88 heights in US survey feet; every file carries
  that CRS as a WKT record. License: no restrictions (the quoted terms are
  in the table). Credit: "Lidar: U.S. Geological Survey 3D Elevation Program
  (2024), via PASDA".
- "philadelphia_2022": PASDA dataset 7154, uncompressed LAS 1.4 tiles of
  3,000 x 3,000 ft (up to 1.7 GB each), same CRS and units but with no CRS
  record in the files. Credit: "City of Philadelphia via PASDA".

scripts/05_build_scene.py reads the tiles once to build
data/processed/<area>_lidar_grid.npz (pixelmedia.lidar.load_grid) and
afterwards uses only that grid, provided the grid holds the class-1 "struct"
grid (older grids without it are rebuilt from the tiles) and, for a grid
that records what it was made from, provided it is still the grid of
today's config, tile list and gridding code (pixelmedia.lidar.grid_status:
a keyed grid that is no longer current is refused by the build and made
again, from the tiles). So a tile can go once every area that needs it has
a grid the build will go on using.

A tile is deleted only when every area listing it
(data/raw/lidar/<area>_tiles.txt, written by scripts/04c_fetch_lidar.py) has
a config whose scene reads the LiDAR (uses_lidar) and a grid that is keyed
and current (grid_blocker). It is kept when any listing area has no config,
isn't a LiDAR config (its list may be from an earlier experiment; we don't
guess), has no valid grid, has a grid made before grids recorded what they
were made from (it cannot be judged), or has a grid the config, the tile
list or the code has left behind; when no list names it; and when a LiDAR
area that hasn't fetched yet (no list, no grid) will need it (extra_needs,
from the tile index). Deleting names its areas (apply_prune): only tiles
whose listing areas were all named go. Deleted tiles can be re-downloaded
(las_url); each deletion is recorded in data/raw/MANIFEST.json. A grid can
only be built again from the tiles: keep them while the gridding code may
still change.

uses_lidar is the one rule for "this config reads the LiDAR": the region
runner plans the LiDAR fetch and watches the grid by it
(pixelmedia.region_runner), and the prune (here and in
scripts/04m_prune_lidar.py) reads a tile's area by it.

Pure apart from the file system paths it is given; tested in
tests/test_lidar_tiles.py and tests/test_lidar_prune.py.
"""

from __future__ import annotations

import fcntl
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Point-cloud files: uncompressed LAS, or LAZ (read through laspy's laszip backend)
TILE_SUFFIXES = (".las", ".laz")


@dataclass(frozen=True)
class Collection:
    """One published point cloud: its tile index and where its tiles are."""

    key: str
    title: str  # what a tile is, for manifest descriptions
    index_base: str  # URL folder of the tile index shapefile
    index_stem: str  # the shapefile's name without extension
    id_field: str  # index field that names a tile
    tile_base: str  # URL folder of the tiles
    tile_template: str  # tile file name for an index id
    tile_pattern: str  # what a tile file name must look like (the index is downloaded data)
    numeric_id: bool  # the id is a number in the index (Philadelphia: 455.0 -> 455)
    crs: str  # CRS of the index polygons
    license: str  # the license name or the quoted terms
    credit: str  # attribution line for the map
    landing: str  # the dataset's page, where the terms can be read

    @property
    def index_files(self) -> list[str]:
        return [f"{self.index_stem}{ext}" for ext in (".shp", ".shx", ".dbf", ".prj")]

    @property
    def index_shp(self) -> str:
        return f"{self.index_stem}.shp"

    def index_url(self, name: str) -> str:
        return f"{self.index_base}/{name}"

    def matches(self, name: str) -> bool:
        """Is `name` a tile file name of this collection?"""
        return re.fullmatch(self.tile_pattern, name) is not None

    def tile_name(self, tile_id) -> str:
        """The tile's file name for an id from the index. The index is
        downloaded data and the name becomes a path and a URL, so anything
        that doesn't look like a tile name is refused."""
        if self.numeric_id:
            number = float(tile_id)
            if number != int(number):
                raise ValueError(f"{self.key}: tile id {tile_id!r} is not a whole number")
            tile_id = int(number)
        name = self.tile_template.format(id=str(tile_id).strip())
        if not self.matches(name):
            raise ValueError(f"{self.key}: index id {tile_id!r} does not make a tile name ({name!r})")
        return name

    def tile_url(self, name: str) -> str:
        if not self.matches(name):
            raise ValueError(f"{name!r} is not a tile of the {self.key} collection")
        return f"{self.tile_base}/{name}"


_PASDA = "https://www.pasda.psu.edu/download"

COLLECTIONS = {c.key: c for c in (
    Collection(
        key="philadelphia_2022",
        title="City of Philadelphia 2022 classified LiDAR (LAS 1.4), PASDA dataset 7154",
        index_base=f"{_PASDA}/phillyLiDAR/2022/Metadata_and_Reports/ESRI_shapefiles",
        index_stem="Philadelphia_Tiles",
        id_field="Id",
        tile_base=f"{_PASDA}/phillyLiDAR/2022/LAS/Classified_LAS",
        tile_template="Philadelphia_{id}.las",
        tile_pattern=r"Philadelphia_\d+\.las",
        numeric_id=True,
        crs="EPSG:6565",
        license='PASDA metadata lists "Use_Constraints: None"',
        credit="City of Philadelphia via PASDA",
        landing="https://www.pasda.psu.edu/uci/DataSummary.aspx?dataset=7154",
    ),
    Collection(
        key="pa17_2024_south",
        title=("USGS 3DEP PA_17County_D24 classified lidar point cloud (LAZ 1.4; flown over Media 2024-12-13), "
               "PASDA dataset 2996, PA State Plane South tiles"),
        index_base=(f"{_PASDA}/usgs/PA_17County_2024/PA_State_Plane_South/metadata/spatial_metadata/"
                    "contractor_provided"),
        index_stem="PA_17County_PA_StPl_South_2500ft_Point_Cloud_Tiles",
        id_field="TILEID",
        tile_base=f"{_PASDA}/usgs/PA_17County_2024/PA_State_Plane_South/point_cloud/tilecls",
        tile_template="{id}.laz",
        # <10,000 ft PAMAP block>_<quarter>_<quarter of that>, e.g. 23002630PAS_SW_SW
        tile_pattern=r"\d{8}PA[NS]_[NS][EW]_[NS][EW]\.laz",
        numeric_id=False,
        crs="EPSG:6565",
        license=('No restrictions. PASDA metadata: "Access_Constraints: No restrictions apply to these data." '
                 '"Use_Constraints: None. However, users should be aware that temporal changes may have occurred '
                 "since this dataset was collected and that some parts of these data may no longer represent "
                 "actual surface conditions. Users should not use these data for critical applications without a "
                 "full awareness of their limitations. Acknowledgement of the organization providing these data "
                 'to the public would be appreciated for products derived from these data." The underlying USGS '
                 "data are in the U.S. public domain."),
        credit="Lidar: U.S. Geological Survey 3D Elevation Program (2024), via PASDA",
        landing="https://www.pasda.psu.edu/uci/DataSummary.aspx?dataset=2996",
    ),
)}
DEFAULT_COLLECTION = "philadelphia_2022"


def collection(cfg=None) -> Collection:
    """The collection for an area config ({"lidar": {"collection": ...}};
    DEFAULT_COLLECTION without the key), for a collection key, or the
    default for None."""
    if isinstance(cfg, Collection):
        return cfg
    key = cfg if isinstance(cfg, str) else ((cfg or {}).get("lidar") or {}).get("collection") or DEFAULT_COLLECTION
    try:
        return COLLECTIONS[key]
    except KeyError:
        raise ValueError(f"unknown LiDAR collection {key!r}; known: {', '.join(COLLECTIONS)}") from None


def collection_of(name: str) -> Collection | None:
    """The collection a tile file name belongs to, by its naming scheme
    (the two schemes can't be confused), or None."""
    return next((c for c in COLLECTIONS.values() if c.matches(name)), None)


def las_url(name: str, col=None) -> str:
    """Where scripts/04c_fetch_lidar.py downloads tile `name` from. The
    collection is taken from the name unless given (a config, a key or a
    Collection)."""
    c = collection(col) if col is not None else collection_of(name)
    if c is None:
        raise ValueError(f"{name!r} is not a tile of any known LiDAR collection")
    return c.tile_url(name)


def index_url(name: str, col=None) -> str:
    """Where a tile index file (one of Collection.index_files) is downloaded
    from; the collection is taken from the file name unless given."""
    c = collection(col) if col is not None else next(
        (c for c in COLLECTIONS.values() if name in c.index_files), None)
    if c is None or name not in c.index_files:
        raise ValueError(f"{name!r} is not a tile index file of {'any known' if c is None else 'the ' + c.key} "
                         "LiDAR collection")
    return c.index_url(name)


def is_tile(path) -> bool:
    """A point-cloud file by its name (.las or .laz; a ".part" download isn't one)."""
    return Path(path).suffix.lower() in TILE_SUFFIXES


def tiles_in_index(cfg: dict, index_dir: Path) -> list[str]:
    """Tile file names of the config's collection whose index footprint
    meets the area's LiDAR region (lidar.lidar_region_local), in index
    order. The index (Collection.index_files) must already be in index_dir."""
    import numpy as np
    import shapefile
    import shapely
    from shapely.geometry import box, shape

    from . import datum
    from .lidar import lidar_region_local

    col = collection(cfg)
    fr, region = lidar_region_local(cfg)

    def local_to_index(c):
        # The index is in a NAD83 State Plane CRS: a projection of the
        # working frame's lon/lat, no datum operation (pixelmedia.datum)
        lon, lat = fr.to_wgs84(c[:, 0], c[:, 1])
        return np.column_stack(datum.from_lonlat(lon, lat, col.crs))

    area = shapely.transform(region, local_to_index)
    names = []
    with shapefile.Reader(str(Path(index_dir) / col.index_shp)) as reader:
        fields = [f[0] for f in reader.fields[1:]]
        key = fields.index(next(f for f in fields if f.lower() == col.id_field.lower()))
        for i, shp in enumerate(reader.iterShapes()):
            if shp.shapeType == shapefile.NULL:
                continue
            # Tens of thousands of tiles statewide: look at the outline only where the boxes meet
            if not box(*shp.bbox).intersects(area) or not shape(shp.__geo_interface__).intersects(area):
                continue
            names.append(col.tile_name(reader.record(i)[key]))
    return names


def uses_lidar(cfg: dict) -> bool:
    """Does the area's scene build (scripts/05_build_scene.py) read the
    LiDAR grid? It does when
      - the buildings are shaped from it: "building_shapes": "lidar", or
        "roofs" (pixelmedia.roofs);
      - the trees are found in it: "trees": "lidar", or woods canopies with
        "woods_trees" (true or "lidar");
      - a photo step works on it: "true_ortho", "shadow_correct", or the
        woods of "lawn_skip_woods";
      - open water is found in it: "lidar_water_min_m2".
    Any one is enough. Media sets five of them; before there was one rule,
    the runner knew two and the prune one, so the borough's tiles could
    never be pruned and its LiDAR fetch hung on "trees" alone. A "lidar"
    block by itself (where tiles come from) reads nothing. A step that
    starts reading the grid belongs in this list."""
    return bool(cfg.get("building_shapes") in ("lidar", "roofs")
                or cfg.get("trees") == "lidar"
                or cfg.get("woods_trees") in (True, "lidar")
                or cfg.get("lawn_skip_woods")
                or cfg.get("true_ortho") or cfg.get("shadow_correct") or cfg.get("lidar_water_min_m2"))


def grid_valid(path: Path) -> bool:
    """True if the cached grid would be used as-is by 05_build_scene.py
    (an .npz holding "struct"); a missing, unreadable or pre-structure grid
    makes 05 regrid from the raw tiles."""
    try:
        with zipfile.ZipFile(path) as z:
            names = {n.removesuffix(".npy") for n in z.namelist()}
    except (OSError, zipfile.BadZipFile):
        return False
    return {"dsm", "ground", "origin", "struct"} <= names


def read_tile_lists(lidar_dir: Path) -> dict[str, list[str]]:
    """{area: tiles} from every data/raw/lidar/<area>_tiles.txt."""
    return {p.name.removesuffix("_tiles.txt"): p.read_text().split()
            for p in sorted(Path(lidar_dir).glob("*_tiles.txt"))}


GRID_NOT_KEYED = "grid not keyed: it does not say what it was made from"


def grid_blocker(area: str, cfg: dict, processed_dir: Path, raw_dir: Path) -> str | None:
    """Why the raw tiles of a LiDAR area must stay, or None when its grid
    stands for them: the grid is readable (grid_valid), records what it was
    made from, and that is still today's config, tile list and gridding
    code (pixelmedia.lidar.grid_status says keyed and current).

    "no valid grid"                the build would grid from the tiles
    GRID_NOT_KEYED                 a grid made before the record existed: the
                                   build uses it as it is, and nothing says
                                   whether today's code would make the same
    "grid not current: ..."        the build refuses it and grids again
    "grid cannot be judged (...)"  its status could not be read (a config
                                   without a box, a boundary file missing)
    raw_dir: data/raw, where the tile list the grid is compared with lies."""
    if not grid_valid(Path(processed_dir) / f"{area}_lidar_grid.npz"):
        return "no valid grid"
    from .lidar import grid_status

    try:
        status = grid_status({**cfg, "name": area}, raw=raw_dir, processed=processed_dir)
    except Exception as exc:  # noqa: BLE001  (whatever went wrong, nothing speaks for the grid: the tiles stay)
        return f"grid cannot be judged ({type(exc).__name__}: {exc})"
    if not status.get("exists"):
        return "no valid grid"
    if not status.get("keyed"):
        return GRID_NOT_KEYED
    if not status.get("current"):
        return "grid not current: " + "; ".join(status.get("differs") or ["it differs from today's"])
    return None


def plan_prune(lidar_dir: Path, processed_dir: Path, configs: dict, extra_needs: dict) -> list[dict]:
    """One entry per tile (.las or .laz) on disk: {"tile", "bytes", "areas"
    (listing it), "grids" (their grid paths), "delete", "blockers":
    [{"area", "reason"}]}.

    configs: {area: config dict} for every config in config/ (an area with
    a tile list but no entry has "no config"). extra_needs: {area: tiles}
    for LiDAR areas without a tile list or grid yet. A listing area's grid
    must be keyed and current (grid_blocker); the tile lists are read from
    lidar_dir and the grids' records compared with them."""
    lidar_dir, processed_dir = Path(lidar_dir), Path(processed_dir)
    lists = read_tile_lists(lidar_dir)
    verdicts: dict[str, str | None] = {}  # one look at each area's grid, however many tiles it lists

    def blocker(area, cfg):
        if area not in verdicts:
            verdicts[area] = grid_blocker(area, cfg, processed_dir, lidar_dir.parent)
        return verdicts[area]

    plan = []
    tiles = sorted(p for p in lidar_dir.iterdir() if p.is_file() and is_tile(p)) if lidar_dir.is_dir() else []
    for tile in tiles:
        name = tile.name
        areas = sorted(a for a, ts in lists.items() if name in ts)
        blockers = []
        if not areas:
            blockers.append({"area": None, "reason": "in no tile list"})
        for a in areas:
            cfg = configs.get(a)
            if cfg is None:
                blockers.append({"area": a, "reason": "no config"})
            elif not uses_lidar(cfg):
                blockers.append({"area": a, "reason": "not a LiDAR config"})
            elif blocker(a, cfg):
                blockers.append({"area": a, "reason": blocker(a, cfg)})
        for a, need in sorted(extra_needs.items()):
            if a not in lists and name in need and not grid_valid(processed_dir / f"{a}_lidar_grid.npz"):
                blockers.append({"area": a, "reason": "needed, no grid yet (no tile list)"})
        plan.append({"tile": name, "bytes": tile.stat().st_size, "areas": areas,
                     "grids": [str(processed_dir / f"{a}_lidar_grid.npz") for a in areas],
                     "delete": not blockers, "blockers": blockers})
    return plan


def _record_deletion(manifest: Path, name: str, nbytes: int, areas: list[str]) -> None:
    """Mark the tile's manifest entry deleted. The manifest is re-read under
    the same lock sources.record takes, so other writers' entries survive.
    04c re-downloading the tile replaces the entry with a fresh one."""
    manifest = Path(manifest)
    with open(manifest.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        m = json.loads(manifest.read_text()) if manifest.exists() else {}
        key = f"lidar/{name}"
        entry = {**m.get(key, {}), "path": f"data/raw/lidar/{name}", "bytes": nbytes,
                 "deleted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "deleted_reason": "raw LiDAR tile pruned after gridding (scripts/04m_prune_lidar.py); "
                                   "re-download from url",
                 "grids": areas}
        if collection_of(name) is not None:
            entry["url"] = las_url(name)
        m[key] = entry
        tmp = manifest.with_name(manifest.name + ".part")
        tmp.write_text(json.dumps(m, indent=2) + "\n")
        tmp.replace(manifest)


def apply_prune(plan: list[dict], lidar_dir: Path, manifest: Path, dry_run: bool = True, *, areas=None,
                configs: dict | None = None) -> dict:
    """Delete the tiles the plan marks (dry_run: only report what could go).

    Deleting needs `areas`, the areas whose tiles are meant, and `configs`
    ({area: config}, as plan_prune had them): a tile goes only when every
    area that lists it was named, and each of those grids is looked at
    again just before its tiles go (grid_blocker), in case it changed since
    planning. Without names, or without the configs to judge the grids by,
    nothing is deleted and ValueError says so: the tiles are the only copy
    until they are fetched again.

    Returns {"dry_run", "would_delete", "would_free_bytes", "deleted",
    "freed_bytes", "skipped" (a grid changed since planning), "not_named"
    (deletable, but a listing area was not named)}."""
    lidar_dir = Path(lidar_dir)
    todo = [p for p in plan if p["delete"]]
    out = {"dry_run": dry_run, "would_delete": [p["tile"] for p in todo],
           "would_free_bytes": sum(p["bytes"] for p in todo), "deleted": [], "freed_bytes": 0, "skipped": [],
           "not_named": []}
    if dry_run:
        return out
    named = set() if areas is None or isinstance(areas, str) else set(areas)
    if not named:
        raise ValueError("nothing is deleted unless the call names the areas whose tiles may go (areas=[...])")
    if configs is None:
        raise ValueError("nothing is deleted without the areas' configs: each grid is judged again before its "
                         "tiles go (configs={area: config})")
    verdicts: dict[tuple, str | None] = {}
    for p in todo:
        if not set(p["areas"]) <= named:
            out["not_named"].append(p["tile"])
            continue
        blocked = False
        for area, grid in zip(p["areas"], p["grids"]):
            key = (area, grid)
            if key not in verdicts:
                cfg = configs.get(area)
                verdicts[key] = "no config" if cfg is None else grid_blocker(area, cfg, Path(grid).parent,
                                                                             lidar_dir.parent)
            blocked = blocked or verdicts[key] is not None
        if blocked:
            out["skipped"].append(p["tile"])
            continue
        path = lidar_dir / p["tile"]
        nbytes = path.stat().st_size
        path.unlink()
        _record_deletion(Path(manifest), p["tile"], nbytes, p["areas"])
        out["deleted"].append(p["tile"])
        out["freed_bytes"] += nbytes
    return out
