"""Deleting raw LiDAR tiles once every area that needs them has a cached
height grid that says what it was made from and is still the grid of today's
config, tiles and code (scripts/04m_prune_lidar.py, pixelmedia.lidar_tiles,
pixelmedia.lidar.grid_status).

Tiles are .las (Philadelphia's 2022 collection) or .laz (Media's 2024 one).
Fake tile lists, fake tiles of a few bytes and fake grids; nothing real is
touched. One test reads the real disk (read only, the plan in memory):
whatever state Media's grid is in, the plan must follow from it, so that
test holds for every state of the data and asserts like the others."""

import importlib.util
import json

import numpy as np
import pytest

from pixelmedia import lidar, lidar_tiles
from pixelmedia.lidar_tiles import apply_prune, grid_valid, las_url, plan_prune
from pixelmedia.projection import REPO_ROOT

# A small area: what a grid's record of itself is computed from (its box, its LiDAR block)
BASE = {"bbox_wgs84": [-75.3920, 39.9190, -75.3860, 39.9226]}
LIDAR_CFG = {**BASE, "building_shapes": "lidar"}
PLAIN_CFG = {**BASE}
NOT_KEYED = "grid not keyed: it does not say what it was made from"
MEDIA_TILE = "23002630PAS_SW_SW.laz"
PA17_TILES = "https://www.pasda.psu.edu/download/usgs/PA_17County_2024/PA_State_Plane_South/point_cloud/tilecls"


@pytest.fixture
def tree(tmp_path):
    """data/raw/lidar and data/processed in a temp dir, with helpers."""
    lidar_dir = tmp_path / "raw" / "lidar"
    processed = tmp_path / "processed"
    lidar_dir.mkdir(parents=True)
    processed.mkdir()

    class T:
        pass

    t = T()
    t.lidar, t.processed, t.manifest = lidar_dir, processed, tmp_path / "raw" / "MANIFEST.json"

    def tile(name, nbytes=10):
        (lidar_dir / name).write_bytes(b"x" * nbytes)

    def lists(area, names):
        (lidar_dir / f"{area}_tiles.txt").write_text("\n".join(names) + "\n")

    def grid(area, struct=True, cfg=LIDAR_CFG, keyed=True):
        """A grid for the area. keyed: with the record lidar.load_grid writes of what the grid was made
        from (the config's LiDAR block and box, the tile list as it is on disk now, the gridding code), so
        that lidar.grid_status calls it current; a grid without the record is one made before it existed."""
        arrays = {"dsm": np.zeros((2, 2)), "ground": np.zeros((2, 2)), "origin": np.zeros(2)}
        if struct:
            arrays["struct"] = np.zeros((2, 2))
        if keyed:
            parts = lidar.grid_key_parts({**cfg, "name": area}, raw=tmp_path / "raw")
            sizes = {name: (lidar_dir / name).stat().st_size for name in parts["tiles"] or []
                     if (lidar_dir / name).exists()}
            arrays["meta"] = np.array(json.dumps({"key": lidar.grid_key(parts), "key_parts": parts,
                                                  "tile_bytes": sizes}))
        np.savez_compressed(processed / f"{area}_lidar_grid.npz", **arrays)

    t.tile, t.lists, t.grid = tile, lists, grid
    return t


def _plan(t, configs, extra_needs=None):
    return {p["tile"]: p for p in plan_prune(t.lidar, t.processed, configs, extra_needs or {})}


def test_grid_needs_struct(tree):
    tree.grid("a", struct=True)
    tree.grid("b", struct=False)
    (tree.processed / "c_lidar_grid.npz").write_bytes(b"not a zip")
    assert grid_valid(tree.processed / "a_lidar_grid.npz")
    assert not grid_valid(tree.processed / "b_lidar_grid.npz")  # 05 would regrid from LAS
    assert not grid_valid(tree.processed / "c_lidar_grid.npz")
    assert not grid_valid(tree.processed / "missing_lidar_grid.npz")


def test_tile_shared_by_two_gridded_areas_is_deleted(tree):
    tree.tile("Philadelphia_1.las", 100)
    tree.lists("a", ["Philadelphia_1.las"])
    tree.lists("b", ["Philadelphia_1.las"])
    tree.grid("a")
    tree.grid("b")
    p = _plan(tree, {"a": LIDAR_CFG, "b": LIDAR_CFG})["Philadelphia_1.las"]
    assert p["delete"] and p["bytes"] == 100 and p["blockers"] == []
    assert p["areas"] == ["a", "b"]


@pytest.mark.parametrize("case,reason", [
    ("no_grid", "no valid grid"),
    ("grid_without_struct", "no valid grid"),
    ("not_lidar", "not a LiDAR config"),
    ("no_config", "no config"),
])
def test_one_unready_area_keeps_a_shared_tile(tree, case, reason):
    tree.tile("Philadelphia_1.las")
    tree.lists("done", ["Philadelphia_1.las"])
    tree.lists("other", ["Philadelphia_1.las"])
    tree.grid("done")
    configs = {"done": LIDAR_CFG, "other": LIDAR_CFG}
    if case == "grid_without_struct":
        tree.grid("other", struct=False)
    elif case == "not_lidar":
        tree.grid("other")
        configs["other"] = PLAIN_CFG
    elif case == "no_config":
        tree.grid("other")
        del configs["other"]
    p = _plan(tree, configs)["Philadelphia_1.las"]
    assert not p["delete"]
    assert p["blockers"] == [{"area": "other", "reason": reason}]


def test_tile_in_no_list_is_kept(tree):
    tree.tile("Philadelphia_9.las")
    p = _plan(tree, {})["Philadelphia_9.las"]
    assert not p["delete"] and p["blockers"][0]["reason"] == "in no tile list"


def test_area_without_a_list_yet_keeps_the_tiles_it_will_need(tree):
    # A new region (no 04c run yet, no grid) whose box covers tile 1
    tree.tile("Philadelphia_1.las")
    tree.tile("Philadelphia_2.las")
    tree.lists("a", ["Philadelphia_1.las", "Philadelphia_2.las"])
    tree.grid("a")
    plan = _plan(tree, {"a": LIDAR_CFG, "new": LIDAR_CFG}, extra_needs={"new": ["Philadelphia_1.las"]})
    assert not plan["Philadelphia_1.las"]["delete"]
    assert plan["Philadelphia_1.las"]["blockers"] == [{"area": "new", "reason": "needed, no grid yet (no tile list)"}]
    assert plan["Philadelphia_2.las"]["delete"]


def test_listed_tiles_not_on_disk_are_ignored(tree):
    tree.lists("a", ["Philadelphia_1.las"])
    tree.grid("a")
    assert _plan(tree, {"a": LIDAR_CFG}) == {}


def test_dry_run_changes_nothing_and_apply_records_the_deletions(tree):
    tree.tile("Philadelphia_1.las", 100)
    tree.tile("Philadelphia_2.las", 50)
    tree.lists("a", ["Philadelphia_1.las"])
    tree.lists("b", ["Philadelphia_2.las"])
    tree.grid("a")
    tree.manifest.write_text(json.dumps({"other.geojson": {"feature_count": 3},
                                         "lidar/Philadelphia_1.las": {"url": "u", "bytes": 100}}))
    plan = plan_prune(tree.lidar, tree.processed, {"a": LIDAR_CFG, "b": LIDAR_CFG}, {})
    before = tree.manifest.read_text()
    out = apply_prune(plan, tree.lidar, tree.manifest, dry_run=True)
    assert out["deleted"] == [] and out["would_delete"] == ["Philadelphia_1.las"] and out["would_free_bytes"] == 100
    assert (tree.lidar / "Philadelphia_1.las").exists() and tree.manifest.read_text() == before

    out = apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=["a"],
                      configs={"a": LIDAR_CFG, "b": LIDAR_CFG})
    assert out["deleted"] == ["Philadelphia_1.las"] and out["freed_bytes"] == 100
    assert not (tree.lidar / "Philadelphia_1.las").exists()
    assert (tree.lidar / "Philadelphia_2.las").exists()
    m = json.loads(tree.manifest.read_text())
    assert m["other.geojson"] == {"feature_count": 3}
    e = m["lidar/Philadelphia_1.las"]
    assert e["path"] == "data/raw/lidar/Philadelphia_1.las" and e["bytes"] == 100
    assert e["url"] == las_url("Philadelphia_1.las") and e["deleted_at"]
    assert e["grids"] == ["a"]
    assert "lidar/Philadelphia_2.las" not in m


def test_apply_rechecks_grids_before_deleting(tree):
    # A grid that disappears between planning and applying blocks deletion
    tree.tile("Philadelphia_1.las")
    tree.lists("a", ["Philadelphia_1.las"])
    tree.grid("a")
    plan = plan_prune(tree.lidar, tree.processed, {"a": LIDAR_CFG}, {})
    assert [p["delete"] for p in plan] == [True]
    (tree.processed / "a_lidar_grid.npz").unlink()
    out = apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=["a"], configs={"a": LIDAR_CFG})
    assert out["deleted"] == [] and out["skipped"] == ["Philadelphia_1.las"]
    assert (tree.lidar / "Philadelphia_1.las").exists()
    # ... and so does a grid that was replaced by one that cannot be judged, or that the config has left behind
    tree.grid("a", keyed=False)
    out = apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=["a"], configs={"a": LIDAR_CFG})
    assert out["deleted"] == [] and out["skipped"] == ["Philadelphia_1.las"]
    tree.grid("a")
    moved = {**LIDAR_CFG, "bbox_wgs84": [-75.40, 39.91, -75.39, 39.92]}
    out = apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=["a"], configs={"a": moved})
    assert out["deleted"] == [] and out["skipped"] == ["Philadelphia_1.las"]
    out = apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=["a"], configs={"a": LIDAR_CFG})
    assert out["deleted"] == ["Philadelphia_1.las"] and out["skipped"] == []


# --- a grid is trusted only when it says what it was made from, and that is still so (R-infra-04) ---


def test_a_grid_that_cannot_be_judged_keeps_its_tiles(tree):
    # Media's grid was made before grids recorded what they were made from: lidar.grid_status says keyed False.
    # With the one uses_lidar rule the prune offered all 16 of its tiles (1.30 GB) on the word of that grid
    tree.tile(MEDIA_TILE, 100)
    tree.lists("media", [MEDIA_TILE])
    tree.grid("media", keyed=False)
    assert grid_valid(tree.processed / "media_lidar_grid.npz")
    p = _plan(tree, {"media": LIDAR_CFG})[MEDIA_TILE]
    assert not p["delete"] and p["blockers"] == [{"area": "media", "reason": NOT_KEYED}]
    tree.grid("media")  # gridded again by today's code: the grid says what it is
    assert _plan(tree, {"media": LIDAR_CFG})[MEDIA_TILE]["delete"]


@pytest.mark.parametrize("change, said", [
    ({"bbox_wgs84": [-75.40, 39.91, -75.39, 39.92]}, "grid not current: frame"),         # the area was moved
    ({"lidar": {"collection": "pa17_2024_south"}}, "grid not current: lidar"),           # another LiDAR block
])
def test_a_grid_the_config_has_left_behind_keeps_its_tiles(tree, change, said):
    # The scene build refuses a keyed grid that is no longer current and grids again: from the tiles
    tree.tile(MEDIA_TILE)
    tree.lists("media", [MEDIA_TILE])
    tree.grid("media")
    assert _plan(tree, {"media": LIDAR_CFG})[MEDIA_TILE]["delete"]
    p = _plan(tree, {"media": {**LIDAR_CFG, **change}})[MEDIA_TILE]
    assert not p["delete"] and len(p["blockers"]) == 1 and p["blockers"][0]["reason"].startswith(said), p["blockers"]


def test_a_grid_made_from_another_tile_list_or_other_code_keeps_its_tiles(tree, monkeypatch):
    tree.tile(MEDIA_TILE)
    tree.tile("23002630PAS_SW_SE.laz")
    tree.lists("media", [MEDIA_TILE])
    tree.grid("media")
    tree.lists("media", [MEDIA_TILE, "23002630PAS_SW_SE.laz"])  # 04c listed one more tile since
    plan = _plan(tree, {"media": LIDAR_CFG})
    assert [p["delete"] for p in plan.values()] == [False, False]
    assert plan[MEDIA_TILE]["blockers"][0]["reason"].startswith("grid not current: tiles")
    tree.grid("media")
    assert all(p["delete"] for p in _plan(tree, {"media": LIDAR_CFG}).values())
    # the gridding code was edited: the next build grids again, and needs the tiles
    monkeypatch.setattr(lidar, "_grid_code", lambda: {"lidar.grid_las": "another digest"})
    reasons = {p["blockers"][0]["reason"] for p in _plan(tree, {"media": LIDAR_CFG}).values()}
    assert len(reasons) == 1 and reasons.pop().startswith("grid not current: code")


def test_a_grid_whose_status_cannot_be_read_keeps_its_tiles(tree):
    # A config without what the grid's box is computed from: nothing can be said for the grid, the tiles stay
    tree.tile(MEDIA_TILE)
    tree.lists("media", [MEDIA_TILE])
    tree.grid("media")
    p = _plan(tree, {"media": {"building_shapes": "lidar"}})[MEDIA_TILE]
    assert not p["delete"] and p["blockers"][0]["reason"].startswith("grid cannot be judged (KeyError")
    assert lidar_tiles.grid_blocker("media", LIDAR_CFG, tree.processed, tree.lidar.parent) is None
    assert lidar_tiles.grid_blocker("other", LIDAR_CFG, tree.processed, tree.lidar.parent) == "no valid grid"


def test_deleting_needs_the_areas_named(tree):
    # One flag stood between a typed command and the only copies: deleting now names its areas, and takes
    # only tiles that belong to named areas alone
    for name, size in (("Philadelphia_1.las", 100), ("Philadelphia_2.las", 50), ("Philadelphia_3.las", 20)):
        tree.tile(name, size)
    tree.lists("a", ["Philadelphia_1.las", "Philadelphia_3.las"])
    tree.lists("b", ["Philadelphia_2.las", "Philadelphia_3.las"])
    tree.grid("a")
    tree.grid("b")
    configs = {"a": LIDAR_CFG, "b": LIDAR_CFG}
    plan = plan_prune(tree.lidar, tree.processed, configs, {})
    assert [p["delete"] for p in plan] == [True, True, True]
    for areas in (None, [], (), "a"):  # a name by itself is not a list of names: "ab" would mean a and b
        with pytest.raises(ValueError, match="names the areas"):
            apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=areas, configs=configs)
    with pytest.raises(ValueError, match="configs"):
        apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=["a"])
    assert sorted(p.name for p in tree.lidar.glob("*.las")) == ["Philadelphia_1.las", "Philadelphia_2.las",
                                                                "Philadelphia_3.las"]
    out = apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=["a"], configs=configs)
    # a's own tile goes; the tile it shares with b stays until b is named too
    assert out["deleted"] == ["Philadelphia_1.las"] and out["freed_bytes"] == 100
    assert out["not_named"] == ["Philadelphia_2.las", "Philadelphia_3.las"] and out["skipped"] == []
    out = apply_prune(plan_prune(tree.lidar, tree.processed, configs, {}), tree.lidar, tree.manifest, dry_run=False,
                      areas=["a", "b"], configs=configs)
    assert out["deleted"] == ["Philadelphia_2.las", "Philadelphia_3.las"] and out["not_named"] == []
    # a dry run needs no names and says what could go
    tree.tile("Philadelphia_1.las", 100)
    dry = apply_prune(plan_prune(tree.lidar, tree.processed, configs, {}), tree.lidar, tree.manifest)
    assert dry["would_delete"] == ["Philadelphia_1.las"] and dry["deleted"] == [] and dry["dry_run"] is True


def test_las_url_is_04c_download_url():
    assert las_url("Philadelphia_455.las") == (
        "https://www.pasda.psu.edu/download/phillyLiDAR/2022/LAS/Classified_LAS/Philadelphia_455.las")
    assert las_url(MEDIA_TILE) == f"{PA17_TILES}/{MEDIA_TILE}"


# --- .laz tiles (Media's 2024 collection) follow the same rules ---

def test_laz_tiles_are_planned_like_las_tiles(tree):
    tree.tile(MEDIA_TILE, 100)
    tree.tile("23002630PAS_SW_SE.laz", 70)
    tree.tile("Philadelphia_1.las", 50)
    tree.lists("media", [MEDIA_TILE, "23002630PAS_SW_SE.laz"])
    tree.lists("philly", ["Philadelphia_1.las"])
    tree.grid("media")
    plan = _plan(tree, {"media": LIDAR_CFG, "philly": LIDAR_CFG})
    assert sorted(plan) == ["23002630PAS_SW_SE.laz", MEDIA_TILE, "Philadelphia_1.las"]
    assert plan[MEDIA_TILE]["delete"] and plan[MEDIA_TILE]["bytes"] == 100 and plan[MEDIA_TILE]["areas"] == ["media"]
    assert plan["23002630PAS_SW_SE.laz"]["delete"]
    assert plan["Philadelphia_1.las"]["blockers"] == [{"area": "philly", "reason": "no valid grid"}]


def test_a_config_without_building_shapes_keeps_its_laz_tiles(tree):
    # config/media_borough.json has a "lidar" block but no "building_shapes": "lidar" yet
    tree.tile(MEDIA_TILE)
    tree.lists("media", [MEDIA_TILE])
    tree.grid("media")
    p = _plan(tree, {"media": {**BASE, "lidar": {"collection": "pa17_2024_south", "region": "render"}}})[MEDIA_TILE]
    assert not p["delete"] and p["blockers"] == [{"area": "media", "reason": "not a LiDAR config"}]


@pytest.mark.parametrize("cfg", [
    {"building_shapes": "roofs"}, {"trees": "lidar"}, {"true_ortho": True}, {"shadow_correct": True},
    {"lidar_water_min_m2": 20}, {"woods_trees": True}, {"lawn_skip_woods": True},
    {"building_shapes": "roofs", "trees": "lidar", "true_ortho": True, "shadow_correct": True,
     "lidar_water_min_m2": 20},
])
def test_any_config_whose_scene_reads_the_grid_is_a_lidar_config(tree, cfg):
    # Media shapes its roofs, finds its trees, corrects its photo and finds
    # its water in the LiDAR grid, and sets "building_shapes": "roofs": its
    # 16 tiles (1.3 GB) were kept for ever as "not a LiDAR config" (review of
    # Nov. 24, RI-14). One rule now, the runner's (lidar_tiles.uses_lidar)
    cfg = {**BASE, **cfg}
    tree.tile(MEDIA_TILE, 100)
    tree.lists("media", [MEDIA_TILE])
    p = _plan(tree, {"media": cfg})[MEDIA_TILE]
    assert not p["delete"] and p["blockers"] == [{"area": "media", "reason": "no valid grid"}]
    tree.grid("media", cfg=cfg)
    p = _plan(tree, {"media": cfg})[MEDIA_TILE]
    assert p["delete"] and p["blockers"] == []


def test_only_point_cloud_files_are_tiles(tree):
    # A download in progress, the tile lists, the index folder and stray files are never planned (or deleted)
    for name in (f"{MEDIA_TILE}.part", "Philadelphia_1.las.part", "notes.txt", "media_tiles.txt"):
        tree.tile(name)
    (tree.lidar / "index").mkdir()
    (tree.lidar / "index" / "Tiles.shp").write_bytes(b"x")
    (tree.lidar / "folder.laz").mkdir()
    tree.tile("UPPER.LAZ")
    assert sorted(_plan(tree, {})) == ["UPPER.LAZ"]


def test_plan_is_empty_when_nothing_was_ever_fetched(tmp_path):
    assert plan_prune(tmp_path / "raw" / "lidar", tmp_path / "processed", {"a": LIDAR_CFG}, {}) == []


def test_apply_deletes_a_laz_tile_and_records_where_to_get_it_back(tree):
    tree.tile(MEDIA_TILE, 100)
    tree.tile("oddly_named.las", 30)
    tree.lists("media", [MEDIA_TILE, "oddly_named.las"])
    tree.grid("media")
    tree.manifest.write_text(json.dumps({
        f"lidar/{MEDIA_TILE}": {"url": f"{PA17_TILES}/{MEDIA_TILE}", "bytes": 100, "sha256": "abc",
                                "crs": "from the file", "credit": "USGS"},
        "lidar/oddly_named.las": {"url": "https://example.org/oddly_named.las", "bytes": 30}}))
    plan = plan_prune(tree.lidar, tree.processed, {"media": LIDAR_CFG}, {})
    out = apply_prune(plan, tree.lidar, tree.manifest, dry_run=False, areas=["media"], configs={"media": LIDAR_CFG})
    assert out["deleted"] == [MEDIA_TILE, "oddly_named.las"] and out["freed_bytes"] == 130
    assert not (tree.lidar / MEDIA_TILE).exists()
    m = json.loads(tree.manifest.read_text())
    e = m[f"lidar/{MEDIA_TILE}"]
    assert e["url"] == f"{PA17_TILES}/{MEDIA_TILE}" and e["path"] == f"data/raw/lidar/{MEDIA_TILE}"
    assert e["deleted_at"] and e["grids"] == ["media"] and "pruned after gridding" in e["deleted_reason"]
    assert e["sha256"] == "abc" and e["crs"] == "from the file" and e["credit"] == "USGS"  # what 04c recorded stays
    # A tile of no known collection keeps the URL it was recorded with
    assert m["lidar/oddly_named.las"]["url"] == "https://example.org/oddly_named.las"
    assert not (tree.manifest.parent / "MANIFEST.json.part").exists()


# --- scripts/04m_prune_lidar.py: which tiles un-fetched areas will need ---

def _prune_script(tree, monkeypatch):
    spec = importlib.util.spec_from_file_location("prune_lidar", REPO_ROOT / "scripts" / "04m_prune_lidar.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "LIDAR", tree.lidar)
    monkeypatch.setattr(mod, "PROCESSED", tree.processed)
    return mod


def test_unfetched_areas_only_matter_for_collections_with_tiles_on_disk(tree, monkeypatch):
    mod = _prune_script(tree, monkeypatch)
    philly = {"name": "new_philly", "bbox_wgs84": [-75.17, 39.95, -75.16, 39.96], "building_shapes": "lidar"}
    media = {"name": "new_media", "bbox_wgs84": [-75.392, 39.917, -75.388, 39.920], "building_shapes": "lidar",
             "lidar": {"collection": "pa17_2024_south"}}
    configs = {"new_philly": philly, "new_media": media}
    # Nothing on disk: no index is needed to know that nothing has to be kept
    assert mod.extra_needs(configs) == {}
    # Only Media tiles on disk: the Philadelphia configs can't need any of them, so their index isn't asked for
    tree.tile(MEDIA_TILE)
    with pytest.raises(SystemExit, match="PA_17County_PA_StPl_South_2500ft_Point_Cloud_Tiles.shp.*new_media"):
        mod.extra_needs(configs)
    # With that collection's index on disk, the area's future tiles are found
    calls = []
    monkeypatch.setattr(mod, "tiles_in_index", lambda cfg, idx: calls.append((cfg["name"], idx)) or [MEDIA_TILE])
    (tree.lidar / "index").mkdir()
    (tree.lidar / "index" / "PA_17County_PA_StPl_South_2500ft_Point_Cloud_Tiles.shp").write_bytes(b"x")
    assert mod.extra_needs(configs) == {"new_media": [MEDIA_TILE]}
    assert calls == [("new_media", tree.lidar / "index")]
    # An area that already has a tile list or a grid is not "un-fetched"
    tree.lists("new_media", [MEDIA_TILE])
    assert mod.extra_needs(configs) == {}


def test_an_unfetched_area_that_reads_the_grid_any_way_keeps_the_tiles_it_will_need(tree, monkeypatch):
    # A new township configured like Media ("building_shapes": "roofs", trees
    # from the LiDAR): its future tiles were not protected, because the
    # script asked for "building_shapes": "lidar" by itself
    mod = _prune_script(tree, monkeypatch)
    tree.tile(MEDIA_TILE)
    (tree.lidar / "index").mkdir()
    (tree.lidar / "index" / "PA_17County_PA_StPl_South_2500ft_Point_Cloud_Tiles.shp").write_bytes(b"x")
    monkeypatch.setattr(mod, "tiles_in_index", lambda cfg, idx: [MEDIA_TILE])
    base = {"bbox_wgs84": [-75.392, 39.917, -75.388, 39.920], "lidar": {"collection": "pa17_2024_south"}}
    configs = {"roofs": {**base, "name": "roofs", "building_shapes": "roofs"},
               "trees": {**base, "name": "trees", "trees": "lidar"},
               "photo": {**base, "name": "photo", "true_ortho": True},
               "plain": {**base, "name": "plain"}}  # a "lidar" block alone reads nothing
    assert mod.extra_needs(configs) == {"roofs": [MEDIA_TILE], "trees": [MEDIA_TILE], "photo": [MEDIA_TILE]}


# --- scripts/04m_prune_lidar.py: --apply names its areas ---

def _prune_main(tree, monkeypatch, tmp_path, *argv):
    """main() of the script on the temp tree, with these configs under its config folder."""
    mod = _prune_script(tree, monkeypatch)
    monkeypatch.setattr(mod, "MANIFEST", tree.manifest)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["04m_prune_lidar.py", *argv])
    return mod


def test_the_script_deletes_nothing_without_apply_and_only_the_named_areas_with_it(tree, monkeypatch, tmp_path, capsys):
    # two areas, a tile of each and one they share
    (tmp_path / "config").mkdir()
    own = {"media": "Philadelphia_1.las", "other": "Philadelphia_2.las"}
    shared = "Philadelphia_3.las"
    for name in (*own.values(), shared):
        tree.tile(name, 100)
    for area in own:
        (tmp_path / "config" / f"{area}.json").write_text(json.dumps({**LIDAR_CFG, "name": area}))
        tree.lists(area, [own[area], shared])
        tree.grid(area)

    def on_disk():
        return sorted(p.name for p in tree.lidar.glob("*.las"))

    _prune_main(tree, monkeypatch, tmp_path).main()
    said = capsys.readouterr().out
    assert "DRY RUN: would delete 3 tiles" in said and len(on_disk()) == 3
    assert json.loads((tmp_path / "output" / "lidar_prune.json").read_text())["result"]["dry_run"] is True
    # --apply without an area is refused before anything is read
    with pytest.raises(SystemExit):
        _prune_main(tree, monkeypatch, tmp_path, "--apply").main()
    assert "expected at least one argument" in capsys.readouterr().err
    # an area that is not there is refused, and nothing goes
    with pytest.raises(SystemExit, match="media_boro"):
        _prune_main(tree, monkeypatch, tmp_path, "--apply", "media", "media_boro").main()
    assert len(on_disk()) == 3
    # one area named: its own tile goes, the tile it shares with the other area stays
    _prune_main(tree, monkeypatch, tmp_path, "--apply", "other").main()
    said = capsys.readouterr().out
    assert "deleted 1 tiles" in said
    assert "2 tile(s) not deleted: an area that lists them was not named (media)" in said
    assert on_disk() == [own["media"], shared]
    _prune_main(tree, monkeypatch, tmp_path, "--apply", "media", "other").main()
    assert on_disk() == []
    manifest = json.loads(tree.manifest.read_text())
    assert sorted(manifest) == [f"lidar/{name}" for name in sorted([*own.values(), shared])]
    assert manifest[f"lidar/{shared}"]["grids"] == ["media", "other"]


def test_the_script_keeps_the_tiles_of_a_grid_that_cannot_be_judged(tree, monkeypatch, tmp_path, capsys):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "media.json").write_text(json.dumps({**LIDAR_CFG, "name": "media"}))
    tree.tile(MEDIA_TILE, 100)
    tree.lists("media", [MEDIA_TILE])
    tree.grid("media", keyed=False)
    _prune_main(tree, monkeypatch, tmp_path, "--apply", "media").main()
    said = capsys.readouterr().out
    assert "deleted 0 tiles" in said and f"media: {NOT_KEYED}" in said and (tree.lidar / MEDIA_TILE).exists()


def test_medias_tiles_stay_while_its_grid_cannot_be_judged():
    # The real disk, read only: the plan in memory, as the dry run makes it. Media's tiles stay while its
    # grid cannot be judged, and may go once it is keyed and current: true of the code whatever the data
    from pixelmedia.projection import load_config

    lidar_dir, processed = REPO_ROOT / "data" / "raw" / "lidar", REPO_ROOT / "data" / "processed"
    cfg = load_config("media_borough")
    try:
        status = lidar.grid_status(cfg)
    except FileNotFoundError:
        pytest.skip("the borough boundary is not on this machine (04l)")
    if not status.get("exists") or not (lidar_dir / "media_borough_tiles.txt").exists():
        pytest.skip("Media's LiDAR grid or tile list is not on this machine")
    plan = lidar_tiles.plan_prune(lidar_dir, processed, {"media_borough": cfg}, {})
    mine = [p for p in plan if "media_borough" in p["areas"]]
    offered = [p["tile"] for p in mine if p["delete"]]
    if status["keyed"] and status["current"]:
        assert len(offered) == sum(p["areas"] == ["media_borough"] for p in mine)
    else:
        assert offered == [], f"{len(offered)} tiles offered for deletion on the word of a grid that is {status}"
