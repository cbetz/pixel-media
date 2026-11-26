"""Which LiDAR tiles an area needs and how they are read: the collection
table (pixelmedia.lidar_tiles), the LiDAR region, the LAS/LAZ reader and the
grid cache (pixelmedia.lidar), and scripts/04c_fetch_lidar.py.

Tile indexes and point clouds are small synthetic files written to a temp
dir; nothing is downloaded and data/ is never touched."""

import importlib.util
import json
import shutil

import numpy as np
import pytest
from pyproj import CRS, Transformer

from pixelmedia import datum, lidar, lidar_tiles, projection, sources
from pixelmedia.lidar_tiles import COLLECTIONS, collection, collection_of, index_url, las_url, tiles_in_index
from pixelmedia.projection import REPO_ROOT, LocalFrame, load_config

PA17 = COLLECTIONS["pa17_2024_south"]
PHILLY = COLLECTIONS["philadelphia_2022"]
FT_US = 1200 / 3937

# A small area in Media. Without a "lidar" key it is a Philadelphia-style
# config: the default collection, bbox + 100 m
BBOX = [-75.3920, 39.9170, -75.3880, 39.9200]
PLAIN = {"name": "t_plain", "bbox_wgs84": BBOX}
RENDER = {"name": "t_render", "bbox_wgs84": BBOX, "max_height_m": 60, "clip_frames_to_area": True,
          "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024},
          "lidar": {"collection": "pa17_2024_south", "region": "render"}}


def _script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ collections


def test_default_collection_is_philadelphia_and_the_config_picks_another():
    assert collection({}) is PHILLY and collection(None) is PHILLY and collection(PLAIN) is PHILLY
    assert collection({"lidar": {}}) is PHILLY
    assert collection(RENDER) is PA17 and collection("pa17_2024_south") is PA17 and collection(PA17) is PA17
    with pytest.raises(ValueError, match="unknown LiDAR collection 'pa16'.*philadelphia_2022, pa17_2024_south"):
        collection({"lidar": {"collection": "pa16"}})


def test_media_config_uses_the_2024_collection_over_everything_its_frames_show():
    cfg = load_config("media_borough")
    assert collection(cfg) is PA17
    assert cfg["lidar"]["region"] == "render"


def test_philadelphia_collection_is_what_the_pipeline_always_downloaded():
    base = "https://www.pasda.psu.edu/download/phillyLiDAR/2022"
    assert PHILLY.index_files == ["Philadelphia_Tiles.shp", "Philadelphia_Tiles.shx", "Philadelphia_Tiles.dbf",
                                  "Philadelphia_Tiles.prj"]
    assert index_url("Philadelphia_Tiles.shp") == f"{base}/Metadata_and_Reports/ESRI_shapefiles/Philadelphia_Tiles.shp"
    assert las_url("Philadelphia_455.las") == f"{base}/LAS/Classified_LAS/Philadelphia_455.las"
    assert PHILLY.tile_name(455.0) == PHILLY.tile_name("455") == "Philadelphia_455.las"  # the index stores a number
    assert PHILLY.crs == "EPSG:6565" and PHILLY.id_field == "Id"


def test_pa17_collection_urls_and_names():
    folder = "https://www.pasda.psu.edu/download/usgs/PA_17County_2024/PA_State_Plane_South"
    stem = "PA_17County_PA_StPl_South_2500ft_Point_Cloud_Tiles"
    assert PA17.index_files == [f"{stem}{ext}" for ext in (".shp", ".shx", ".dbf", ".prj")]
    assert index_url(f"{stem}.dbf") == f"{folder}/metadata/spatial_metadata/contractor_provided/{stem}.dbf"
    assert PA17.tile_name("23002630PAS_SW_SW") == "23002630PAS_SW_SW.laz"
    assert las_url("23002630PAS_SW_SW.laz") == f"{folder}/point_cloud/tilecls/23002630PAS_SW_SW.laz"
    assert PA17.id_field == "TILEID" and PA17.crs == "EPSG:6565"
    assert "No restrictions" in PA17.license and "U.S. Geological Survey 3D Elevation Program" in PA17.credit


def test_a_tile_name_says_which_collection_it_is_from():
    assert collection_of("Philadelphia_1.las") is PHILLY
    assert collection_of("22002630PAS_NW_NE.laz") is PA17
    for name in ("Philadelphia_1.laz", "22002630PAS_NW_NE.las", "notes.txt", "22002630PAS_NW_NE.laz.part"):
        assert collection_of(name) is None, name
    assert las_url("22002630PAS_NW_NE.laz", "pa17_2024_south").endswith("/tilecls/22002630PAS_NW_NE.laz")
    with pytest.raises(ValueError, match="not a tile of the philadelphia_2022"):
        las_url("22002630PAS_NW_NE.laz", "philadelphia_2022")
    with pytest.raises(ValueError, match="not a tile of any known"):
        las_url("mystery.las")
    with pytest.raises(ValueError, match="not a tile index file"):
        index_url("Other_Tiles.shp")
    with pytest.raises(ValueError, match="not a tile index file of the pa17_2024_south"):
        index_url("Philadelphia_Tiles.shp", PA17)


@pytest.mark.parametrize("bad", ["../../etc/passwd", "23002630PAS_SW_SW/../x", "23002630PAS_SW", "", "a b",
                                 "https://example.org/x"])
def test_an_index_id_that_is_not_a_tile_name_is_refused(bad):
    # The index is downloaded data, and the id becomes a file name and a URL
    with pytest.raises(ValueError, match="does not make a tile name"):
        PA17.tile_name(bad)


def test_a_fractional_philadelphia_id_is_refused():
    with pytest.raises(ValueError, match="not a whole number"):
        PHILLY.tile_name(455.5)
    with pytest.raises(ValueError):
        PHILLY.tile_name("../1")


# ----------------------------------------------------------------------- region


def _bbox_plus_margin(cfg):
    fr = LocalFrame(cfg["bbox_wgs84"], cfg.get("projection_origin"))
    w, s, e, n = cfg["bbox_wgs84"]
    ee, nn = fr.to_local([w, e], [s, n])
    return (ee[0] - 100.0, nn[0] - 100.0, ee[1] + 100.0, nn[1] + 100.0)


def test_region_defaults_to_the_bbox_plus_100_m():
    assert lidar.LIDAR_MARGIN_M == 100.0
    for cfg in (PLAIN, {**PLAIN, "lidar": {"region": "bbox"}}, {**PLAIN, "lidar": {"collection": "pa17_2024_south"}},
                load_config("oldcity")):
        fr, region = lidar.lidar_region_local(cfg)
        assert region.bounds == pytest.approx(_bbox_plus_margin(cfg), abs=1e-9)
        assert isinstance(fr, LocalFrame)


def test_render_region_is_the_bounds_of_the_ground_the_frames_show():
    import shapely

    fr, region = lidar.lidar_region_local(RENDER)
    ground = shapely.transform(projection.render_ground_polygon(RENDER),
                               lambda c: np.column_stack(fr.to_local(c[:, 0], c[:, 1])))
    assert region.bounds == pytest.approx(ground.bounds, abs=1e-9)
    assert region.area == pytest.approx((region.bounds[2] - region.bounds[0]) * (region.bounds[3] - region.bounds[1]))
    # It reaches well past the bbox + 100 m box: frames seen at 45 degrees show ground beyond the area
    inner = _bbox_plus_margin(RENDER)
    assert region.bounds[0] < inner[0] - 100 and region.bounds[2] > inner[2] + 100
    assert region.bounds[1] < inner[1] - 100 and region.bounds[3] > inner[3] + 100


def test_unknown_region_mode_is_an_error_not_a_silent_default():
    with pytest.raises(ValueError, match="lidar.region must be 'bbox' or 'render', not 'rendered'"):
        lidar.lidar_region_local({**PLAIN, "lidar": {"region": "rendered"}})


@pytest.mark.skipif(not projection.CITY_LIMITS.exists(), reason="the borough boundary is not on this machine (04l)")
def test_media_region_is_the_grid_the_scene_build_expects():
    _, region = lidar.lidar_region_local(load_config("media_borough"))
    e0, n0, e1, n1 = region.bounds
    assert (e1 - e0, n1 - n0) == pytest.approx((2531.1, 2553.9), abs=1.0)
    assert (int(np.ceil((e1 - e0) / lidar.RES_M)), int(np.ceil((n1 - n0) / lidar.RES_M))) == (5063, 5108)


# ------------------------------------------------------------------- tile index


def _write_index(folder, col, tiles, field=None):
    """An index shapefile for `col`: tiles = [(id, (x0, y0, x1, y1))] in the collection's CRS."""
    import shapefile

    folder.mkdir(parents=True, exist_ok=True)
    w = shapefile.Writer(str(folder / col.index_stem), shapeType=shapefile.POLYGON)
    if col.numeric_id:
        w.field(field or col.id_field, "N", 10, 0)
    else:
        w.field(field or col.id_field, "C", 40)
    for tile_id, (x0, y0, x1, y1) in tiles:
        w.poly([[(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]])
        w.record(tile_id)
    w.close()
    (folder / f"{col.index_stem}.prj").write_text(CRS.from_user_input(col.crs).to_wkt("WKT1_ESRI"))


def _lattice(ids):
    """2,500 ft squares around the test area's center: the first id holds the
    center, the second is its east neighbor, the third lies 10 miles away."""
    lon, lat = (BBOX[0] + BBOX[2]) / 2, (BBOX[1] + BBOX[3]) / 2
    cx, cy = datum.from_lonlat(lon, lat, "EPSG:6565")
    home = (cx - 1250, cy - 1250, cx + 1250, cy + 1250)
    east = (cx + 1250, cy - 1250, cx + 3750, cy + 1250)
    far = (cx + 52800, cy - 1250, cx + 55300, cy + 1250)
    return list(zip(ids, (home, east, far)))


def test_tiles_meeting_the_region_are_named_by_the_collection_in_index_order(tmp_path):
    ids = ["23002630PAS_SW_SW", "23002630PAS_SW_SE", "23002640PAS_SW_SW"]
    home, east, far = _lattice(ids)
    _write_index(tmp_path, PA17, [far, east, home])
    # bbox + 100 m is about 540 m wide: inside the home tile (762 m) alone
    assert tiles_in_index({**PLAIN, "lidar": {"collection": "pa17_2024_south"}}, tmp_path) == ["23002630PAS_SW_SW.laz"]
    # The render region is wider and takes the neighbor too; never the far tile. Index order is kept
    assert tiles_in_index(RENDER, tmp_path) == ["23002630PAS_SW_SE.laz", "23002630PAS_SW_SW.laz"]


def test_philadelphia_index_names_tiles_by_number(tmp_path):
    _write_index(tmp_path, PHILLY, _lattice([455, 456, 999]), field="ID")  # the field's case doesn't matter
    assert tiles_in_index(PLAIN, tmp_path) == ["Philadelphia_455.las"]
    assert tiles_in_index({**RENDER, "lidar": {"region": "render"}}, tmp_path) == ["Philadelphia_455.las",
                                                                                 "Philadelphia_456.las"]


def test_a_malformed_id_on_a_needed_tile_stops_the_selection(tmp_path):
    home, east, far = _lattice(["../../outside", "23002630PAS_SW_SE", "also/bad"])
    _write_index(tmp_path, PA17, [home, east, far])
    with pytest.raises(ValueError, match="does not make a tile name"):
        tiles_in_index(RENDER, tmp_path)
    # A bad id on a tile the area doesn't need is none of its business
    _write_index(tmp_path / "ok", PA17, _lattice(["23002630PAS_SW_SW", "23002630PAS_SW_SE", "also/bad"]))
    assert len(tiles_in_index(RENDER, tmp_path / "ok")) == 2


# ---------------------------------------------------------------- reading tiles

FRAME = LocalFrame(BBOX)
BOUNDS = (-10.0, -10.0, 10.0, 10.0)
RES = 0.5
# east, north (local m), height (m), class
SCENE = [
    (0.2, 0.2, 30.0, 1),  # a roof ...
    (0.3, 0.3, 12.0, 1),  # ... a lower class-1 return in the same cell ...
    (0.25, 0.25, 9.0, 2),  # ... and the ground under them
    (5.2, 0.2, 9.5, 2),  # ground on its own
    (5.3, 0.3, 80.0, 7),  # low noise over it: never gridded
    (5.3, 0.2, 95.0, 18),  # high noise: never gridded
    (-5.2, 0.2, 9.1, 9),  # water
    (-5.2, -5.2, 14.0, 17),  # bridge deck
    (2000.0, 2000.0, 99.0, 1),  # far outside the box
]


def _cell(e, n):
    return int((BOUNDS[3] - n) / RES), int((e - BOUNDS[0]) / RES)


def _write_cloud(path, points, xy_crs="EPSG:6565", z_unit=FT_US, crs=None, withheld=None, frame=FRAME):
    """Write local-meter points as a LAS/LAZ file in `xy_crs` with heights
    in `z_unit` meters, and the CRS record `crs` (None: no record)."""
    import laspy

    pts = np.asarray(points, dtype=float)
    lon, lat = frame.to_wgs84(pts[:, 0], pts[:, 1])
    x, y = datum.from_lonlat(lon, lat, xy_crs)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = [float(np.floor(x.min())), float(np.floor(y.min())), 0.0]
    if crs is not None:
        header.add_crs(CRS.from_user_input(crs))
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, pts[:, 2] / z_unit
    las.classification = pts[:, 3].astype(np.uint8)
    if withheld is not None:
        las.withheld = np.asarray(withheld, dtype=np.uint8)
    las.write(str(path), **({"laz_backend": laspy.LazBackend.Laszip} if path.suffix == ".laz" else {}))
    return path


def _grid(paths, members=lidar.GRID_MEMBERS, log=None, bounds=BOUNDS):
    lines = []
    grids, origin, stats = lidar.grid_las(paths, FRAME, bounds, RES, members, log=lines.append if log is None else log)
    return grids, origin, stats, lines


CASES = {
    # name: (x/y CRS, meters per z unit, CRS record written to the file)
    "state plane feet, heights in US feet, with a CRS record (PASDA 2024)": ("EPSG:6565", FT_US, "EPSG:6565+6360"),
    "the same numbers with no CRS record (Philadelphia 2022)": ("EPSG:6565", FT_US, None),
    "UTM meters, heights in meters (the USGS copy)": ("EPSG:6347", 1.0, "EPSG:6347+5703"),
    "feet in x/y but international feet in z": ("EPSG:6565", 0.3048, "EPSG:6565+8228"),
    "feet in x/y and meters in z": ("EPSG:6565", 1.0, "EPSG:6565+5703"),
    "a record without a vertical part: z in the horizontal unit": ("EPSG:6565", FT_US, "EPSG:6565"),
    "meters without a vertical part": ("EPSG:6347", 1.0, "EPSG:6347"),
}


@pytest.mark.parametrize("case", CASES)
def test_units_and_crs_come_from_each_file(tmp_path, case):
    xy_crs, z_unit, record = CASES[case]
    path = _write_cloud(tmp_path / "t.las", SCENE, xy_crs, z_unit, record)
    grids, origin, stats, _ = _grid([path])
    assert origin == (BOUNDS[0], BOUNDS[3])
    assert all(g.shape == (40, 40) and g.dtype == np.float32 for g in grids.values())
    roof, lone, water, deck = _cell(0.2, 0.2), _cell(5.2, 0.2), _cell(-5.2, 0.2), _cell(-5.2, -5.2)
    close = dict(abs=0.002)  # the file stores millimeters of a foot
    assert grids["dsm"][roof] == pytest.approx(30.0, **close)
    assert grids["ground"][roof] == pytest.approx(9.0, **close)
    assert grids["struct"][roof] == pytest.approx(30.0, **close)
    assert grids["low"][roof] == pytest.approx(12.0, **close)
    assert grids["dsm"][lone] == pytest.approx(9.5, **close), "noise above the ground return is not gridded"
    assert grids["ground"][lone] == pytest.approx(9.5, **close)
    assert np.isnan(grids["struct"][lone]) and np.isnan(grids["low"][lone])
    assert grids["dsm"][water] == pytest.approx(9.1, **close) and np.isnan(grids["ground"][water])
    assert grids["dsm"][deck] == pytest.approx(14.0, **close) and np.isnan(grids["struct"][deck])
    assert np.isfinite(grids["dsm"]).sum() == 4, "the far point and the noise put nothing in the grid"
    assert stats["tiles"][0]["crs_source"] == ("file" if record else "assumed")
    assert stats["tiles"][0]["z_to_m"] == pytest.approx(z_unit, rel=1e-12)


def test_georef_says_where_the_crs_and_units_came_from(tmp_path):
    import laspy

    def georef(record):
        path = _write_cloud(tmp_path / "g.las", SCENE[:3], "EPSG:6565", FT_US, record)
        with lidar.open_las(path) as f:
            return lidar.las_georef(f.header)

    file = georef("EPSG:6565+6360")
    assert file["source"] == "file" and file["epsg"] == [6565, 6360] and file["nad83"]
    assert (file["xy_unit"], file["z_unit"], file["z_unit_source"]) == ("US survey foot", "US survey foot", "file")
    assert file["z_to_m"] == pytest.approx(FT_US, rel=1e-12)
    assert "from the file's CRS record" in file["label"] and "EPSG:6565 + EPSG:6360" in file["label"]

    none = georef(None)
    assert none["source"] == "assumed" and none["crs"] == lidar.LAS_CRS == "EPSG:6565"
    assert none["z_to_m"] == lidar.US_FT_TO_M == FT_US and none["epsg"] == [6565, None]
    assert "no CRS record" in none["label"] and none["nad83"]

    flat = georef("EPSG:6565")
    assert flat["z_to_m"] == pytest.approx(FT_US, rel=1e-12) and flat["z_unit_source"].startswith("assumed")
    assert "no vertical part" in flat["label"]

    header = laspy.LasHeader(point_format=6, version="1.4")
    header.add_crs(CRS.from_user_input("EPSG:32618+5703"))  # WGS84 UTM: not the working frame
    assert lidar.las_georef(header)["nad83"] is False


def test_a_crs_record_that_cannot_be_read_is_an_error_not_a_guess(tmp_path):
    import laspy
    from laspy.vlrs.known import WktCoordinateSystemVlr

    header = laspy.LasHeader(point_format=6, version="1.4")
    header.vlrs.append(WktCoordinateSystemVlr("this is not WKT"))
    header.global_encoding.wkt = True
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.array([1.0]), np.array([2.0]), np.array([3.0])
    las.classification = np.array([1], dtype=np.uint8)
    path = tmp_path / "bad_crs.las"
    las.write(str(path))
    with lidar.open_las(path) as f:
        with pytest.raises(ValueError, match="CRS record that could not be understood"):
            lidar.las_georef(f.header)
    with pytest.raises(ValueError, match="bad_crs.las.*could not be understood"):
        _grid([path])


def test_laz_is_read_through_laszip_and_matches_las(tmp_path):
    import laspy

    assert laspy.LazBackend.Laszip.is_available(), "laspy[laszip] is a dependency: PASDA's LAZ needs it"
    las = _write_cloud(tmp_path / "t.las", SCENE, crs="EPSG:6565+6360")
    laz = _write_cloud(tmp_path / "t.laz", SCENE, crs="EPSG:6565+6360")
    with lidar.open_las(laz) as f:
        assert f.header.are_points_compressed and f.header.point_count == len(SCENE)
    a, _, sa, _ = _grid([las])
    b, _, sb, _ = _grid([laz])
    for m in lidar.GRID_MEMBERS:
        assert np.array_equal(a[m], b[m], equal_nan=True), m
    assert sa["classes"] == sb["classes"] == {1: 3, 2: 2, 7: 1, 9: 1, 17: 1, 18: 1}


def test_histogram_counts_every_class_and_flags_the_unexpected_ones(tmp_path):
    scene = SCENE + [(1.2, 1.2, 25.0, 5), (1.3, 1.3, 26.0, 5), (2.2, 2.2, 20.0, 20)]
    path = _write_cloud(tmp_path / "t.las", scene, crs="EPSG:6565+6360")
    grids, _, stats, lines = _grid([path])
    assert stats["classes"] == {1: 3, 2: 2, 5: 2, 7: 1, 9: 1, 17: 1, 18: 1, 20: 1}
    assert stats["points_read"] == 12 and stats["points_kept"] == 7 and stats["points_in_region"] == 6
    assert stats["keep_classes"] == [1, 2, 9, 17] == list(lidar.KEEP_CLASSES)
    assert stats["unexpected_classes"] == [5, 20]
    assert np.isnan(grids["dsm"][_cell(1.2, 1.2)]), "classes outside KEEP_CLASSES are not gridded"
    text = "\n".join(lines)
    assert "class   5 high vegetation" in text and "DROPPED" in text
    warning = next(line for line in lines if "WARNING" in line)
    assert "5 high vegetation (2 points)" in warning and "20 ignored ground (1 points)" in warning
    assert "low noise" not in warning  # the vendor's noise classes are dropped on purpose, without a warning
    assert json.dumps(stats)  # the statistics go into the grid cache as JSON

    # With only the usual classes there is no warning
    _, _, clean, lines = _grid([_write_cloud(tmp_path / "u.las", SCENE, crs="EPSG:6565+6360")])
    assert clean["unexpected_classes"] == [] and not any("WARNING" in line for line in lines)


def test_withheld_points_of_kept_classes_are_counted_and_still_gridded(tmp_path):
    flags = [1] + [0] * (len(SCENE) - 1)  # the roof return
    path = _write_cloud(tmp_path / "t.las", SCENE, crs="EPSG:6565+6360", withheld=flags)
    grids, _, stats, lines = _grid([path])
    assert stats["withheld_kept"] == 1 and any("withheld" in line for line in lines)
    assert grids["dsm"][_cell(0.2, 0.2)] == pytest.approx(30.0, abs=0.002)


def test_a_tile_with_nothing_in_the_grid_is_reported_and_harmless(tmp_path):
    inside = _write_cloud(tmp_path / "inside.las", SCENE, crs="EPSG:6565+6360")
    outside = _write_cloud(tmp_path / "outside.las", [(3000.0, 3000.0, 10.0, 1), (3001.0, 3001.0, 20.0, 2)],
                           crs="EPSG:6565+6360")
    grids, _, stats, lines = _grid([outside, inside])
    assert [t["in_region"] for t in stats["tiles"]] == [0, 6]
    assert any("outside.las put no point in the grid" in line for line in lines)
    alone, _, _, _ = _grid([inside])
    assert all(np.array_equal(grids[m], alone[m], equal_nan=True) for m in lidar.GRID_MEMBERS)


def test_files_in_different_crs_and_units_land_on_one_grid(tmp_path):
    feet = _write_cloud(tmp_path / "feet.laz", SCENE[:3], "EPSG:6565", FT_US, "EPSG:6565+6360")
    meters = _write_cloud(tmp_path / "meters.las", SCENE[3:], "EPSG:6347", 1.0, "EPSG:6347+5703")
    grids, _, stats, lines = _grid([feet, meters])
    whole, _, _, _ = _grid([_write_cloud(tmp_path / "whole.las", SCENE, crs="EPSG:6565+6360")])
    for m in lidar.GRID_MEMBERS:
        assert np.allclose(grids[m], whole[m], atol=0.002, equal_nan=True), m
    assert sum("CRS of 1 tile" in line for line in lines) == 2


def test_asking_for_low_changes_none_of_the_other_grids(tmp_path):
    rng = np.random.default_rng(3)
    n = 4000
    cloud = np.column_stack([rng.uniform(-12, 12, n), rng.uniform(-12, 12, n), rng.uniform(5, 60, n),
                             rng.choice([1, 1, 1, 2, 2, 7, 9, 17, 18], n)])
    path = _write_cloud(tmp_path / "t.laz", cloud, crs="EPSG:6565+6360")
    three, _, _, _ = _grid([path], ("dsm", "ground", "struct"))
    four, _, _, _ = _grid([path], lidar.GRID_MEMBERS)
    for m in ("dsm", "ground", "struct"):
        assert np.array_equal(three[m], four[m], equal_nan=True), m
    low, struct = four["low"], four["struct"]
    assert np.array_equal(np.isnan(low), np.isnan(struct)), "both come from class 1"
    assert (low[np.isfinite(low)] <= struct[np.isfinite(low)]).all() and (low < struct).any()
    with pytest.raises(ValueError, match="unknown grid member"):
        _grid([path], ("dsm", "canopy"))


def test_dsm_from_las_keeps_its_return_shapes(tmp_path, capsys):
    path = _write_cloud(tmp_path / "t.las", SCENE)  # no CRS record
    dsm, ground, origin = lidar.dsm_from_las([path], FRAME, BOUNDS, RES)
    dsm2, ground2, origin2, struct = lidar.dsm_from_las([path], FRAME, BOUNDS, RES, with_struct=True)
    assert origin == origin2 == (BOUNDS[0], BOUNDS[3])
    assert np.array_equal(dsm, dsm2, equal_nan=True) and np.array_equal(ground, ground2, equal_nan=True)
    assert struct[_cell(0.2, 0.2)] == pytest.approx(30.0, abs=0.002)
    printed = capsys.readouterr().out
    assert "class   1 unclassified" in printed and "points: 9 read, 7 kept" in printed
    assert "assumed: the file has no CRS record" in printed


def _gridded_as_before_the_port(path, frame, bounds, res):
    """The three grids as lidar.dsm_from_las built them for Philadelphia:
    EPSG:6565 assigned to the file, PROJ's EPSG:6565 -> EPSG:4326, z in US
    survey feet; written here independently of the module."""
    import laspy

    las = laspy.read(str(path))
    cls = np.asarray(las.classification)
    keep = np.isin(cls, (1, 2, 9, 17))
    lon, lat = Transformer.from_crs("EPSG:6565", "EPSG:4326", always_xy=True).transform(
        np.asarray(las.x)[keep], np.asarray(las.y)[keep])
    z = (np.asarray(las.z)[keep] * (1200 / 3937)).astype(np.float32)
    cls = cls[keep]
    e, n = frame.to_local(lon, lat)
    e0, n0, e1, n1 = bounds
    w, h = int(np.ceil((e1 - e0) / res)), int(np.ceil((n1 - n0) / res))
    col, row = ((np.asarray(e) - e0) / res).astype(np.int64), ((n1 - np.asarray(n)) / res).astype(np.int64)
    ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    dsm, struct = np.full((h, w), -np.inf, np.float32), np.full((h, w), -np.inf, np.float32)
    ground = np.full((h, w), np.inf, np.float32)
    np.maximum.at(dsm, (row[ok], col[ok]), z[ok])
    g, c1 = ok & (cls == 2), ok & (cls == 1)
    np.minimum.at(ground, (row[g], col[g]), z[g])
    np.maximum.at(struct, (row[c1], col[c1]), z[c1])
    for a in (dsm, ground, struct):
        a[~np.isfinite(a)] = np.nan
    return dsm, ground, struct


def test_a_philadelphia_style_tile_grids_exactly_as_before(tmp_path):
    rng = np.random.default_rng(11)
    n = 30000
    cloud = np.column_stack([rng.uniform(-60, 60, n), rng.uniform(-60, 60, n), rng.uniform(2, 180, n),
                             rng.choice([1, 1, 1, 2, 2, 2, 7, 9, 17, 18], n)])
    path = _write_cloud(tmp_path / "Philadelphia_1.las", cloud)  # uncompressed, no CRS record
    bounds = (-50.0, -50.0, 50.0, 50.0)
    want = _gridded_as_before_the_port(path, FRAME, bounds, RES)
    got = lidar.dsm_from_las([path], FRAME, bounds, RES, with_struct=True)
    for name, a, b in zip(("dsm", "ground", "struct"), (got[0], got[1], got[3]), want):
        assert np.array_equal(a, b, equal_nan=True), name
    assert np.isfinite(got[0]).mean() > 0.3


# ------------------------------------------------------------------- grid cache


@pytest.fixture
def tree(tmp_path):
    """data/raw and data/processed in a temp dir, with one small tile listed for PLAIN."""
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    (raw / "lidar").mkdir(parents=True)
    processed.mkdir()
    rng = np.random.default_rng(5)
    n = 20000
    cloud = np.column_stack([rng.uniform(-300, 300, n), rng.uniform(-300, 300, n), rng.uniform(60, 90, n),
                             rng.choice([1, 2, 2, 7], n)])
    _write_cloud(raw / "lidar" / "23002630PAS_SW_SW.laz", cloud, crs="EPSG:6565+6360", frame=LocalFrame(BBOX))
    (raw / "lidar" / "t_plain_tiles.txt").write_text("23002630PAS_SW_SW.laz\n")
    return raw, processed


def test_load_grid_builds_caches_and_then_reads_the_cache(tree, capsys):
    raw, processed = tree
    dsm, ground, origin, struct = lidar.load_grid(PLAIN, raw=raw, processed=processed)
    _, region = lidar.lidar_region_local(PLAIN)
    e0, n0, e1, n1 = region.bounds
    assert origin == (e0, n1)
    assert dsm.shape == ground.shape == struct.shape == (int(np.ceil((n1 - n0) / 0.5)), int(np.ceil((e1 - e0) / 0.5)))
    assert np.isfinite(dsm).any() and np.isfinite(ground).any() and np.isfinite(struct).any()
    assert "points: 20,000 read" in capsys.readouterr().out

    cache = processed / "t_plain_lidar_grid.npz"
    assert cache == lidar.grid_cache_path(PLAIN, processed) and lidar_tiles.grid_valid(cache)
    assert [p.name for p in processed.iterdir()] == [cache.name], "no temporary file is left behind"
    with np.load(cache) as z:
        assert set(z.files) == {"dsm", "ground", "origin", "struct", "low", "meta"}
        assert np.array_equal(z["dsm"], dsm, equal_nan=True) and tuple(z["origin"]) == origin
        assert z["low"].shape == dsm.shape
    meta = lidar.grid_meta(cache)
    assert meta["area"] == "t_plain" and meta["points_read"] == 20000 and meta["region"] == "bbox"
    assert [t["file"] for t in meta["tiles"]] == ["23002630PAS_SW_SW.laz"] and meta["tiles"][0]["crs_source"] == "file"
    assert set(meta["classes"]) == {"1", "2", "7"} and meta["members"] == list(lidar.GRID_MEMBERS)

    # From now on the tiles are not needed (they may be pruned)
    shutil.rmtree(raw / "lidar")
    again = lidar.load_grid(PLAIN, raw=raw, processed=processed)
    assert np.array_equal(again[0], dsm, equal_nan=True) and np.array_equal(again[3], struct, equal_nan=True)
    assert tuple(again[2]) == origin
    assert capsys.readouterr().out == ""


def test_a_cache_without_the_structure_grid_is_rebuilt(tree, capsys):
    raw, processed = tree
    cache = processed / "t_plain_lidar_grid.npz"
    np.savez_compressed(cache, dsm=np.zeros((2, 2)), ground=np.zeros((2, 2)), origin=np.zeros(2))
    dsm, _, _, struct = lidar.load_grid(PLAIN, raw=raw, processed=processed)
    assert dsm.shape != (2, 2) and struct.shape == dsm.shape and lidar_tiles.grid_valid(cache)
    assert "no class-1 structure grid" in capsys.readouterr().out


def test_an_old_cache_without_the_extras_is_used_as_it_is(tree, capsys):
    raw, processed = tree
    _, region = lidar.lidar_region_local(PLAIN)
    e0, n0, e1, n1 = region.bounds
    shape = (int(np.ceil((n1 - n0) / 0.5)), int(np.ceil((e1 - e0) / 0.5)))
    cache = processed / "t_plain_lidar_grid.npz"
    np.savez_compressed(cache, dsm=np.full(shape, 7.0, np.float32), ground=np.zeros(shape, np.float32),
                        origin=np.array([e0, n1]), struct=np.ones(shape, np.float32))
    dsm, ground, origin, struct = lidar.load_grid(PLAIN, raw=raw, processed=processed)
    assert (dsm == 7.0).all() and (struct == 1.0).all() and tuple(origin) == (e0, n1)
    assert lidar.grid_meta(cache) is None
    assert capsys.readouterr().out == ""


def test_a_cache_gridded_for_another_region_is_used_with_a_warning(tree, capsys):
    raw, processed = tree
    lidar.load_grid(PLAIN, raw=raw, processed=processed)
    capsys.readouterr()
    moved = {**PLAIN, "bbox_wgs84": [BBOX[0] - 0.002, BBOX[1], BBOX[2] + 0.002, BBOX[3]]}
    dsm, _, origin, _ = lidar.load_grid(moved, raw=raw, processed=processed)
    out = capsys.readouterr().out
    assert "WARNING" in out and "gridded for another region" in out and "delete it to regrid" in out
    _, region = lidar.lidar_region_local(PLAIN)
    assert tuple(origin) == (region.bounds[0], region.bounds[3]), "the cached grid is returned unchanged"


def test_missing_tiles_are_named_before_any_gridding(tree):
    raw, processed = tree
    (raw / "lidar" / "t_plain_tiles.txt").write_text("23002630PAS_SW_SW.laz\n23002630PAS_SW_SE.laz\n")
    with pytest.raises(FileNotFoundError, match="1 of 2 LiDAR tiles.*23002630PAS_SW_SE.laz.*04c_fetch_lidar"):
        lidar.load_grid(PLAIN, raw=raw, processed=processed)
    (raw / "lidar" / "t_plain_tiles.txt").unlink()
    with pytest.raises(FileNotFoundError, match="t_plain_tiles.txt is missing: run scripts/04c_fetch_lidar.py"):
        lidar.load_grid(PLAIN, raw=raw, processed=processed)
    assert list(processed.iterdir()) == []


def test_scene_build_gets_its_grid_from_load_grid(tree, monkeypatch):
    raw, processed = tree
    build_scene = _script("05_build_scene.py")
    monkeypatch.setattr(build_scene, "RAW", raw)
    monkeypatch.setattr(build_scene, "PROCESSED", processed)
    frame = projection.local_frame(PLAIN)
    dsm, ground, origin, struct = build_scene.load_lidar_grid(PLAIN, frame)
    assert (processed / "t_plain_lidar_grid.npz").exists()
    direct = lidar.load_grid(PLAIN, frame, raw=raw, processed=processed)
    assert np.array_equal(dsm, direct[0], equal_nan=True) and np.array_equal(struct, direct[3], equal_nan=True)
    assert tuple(origin) == tuple(direct[2])


# ------------------------------------------------------------ 04c_fetch_lidar.py


@pytest.fixture
def fetcher(tmp_path, monkeypatch):
    """scripts/04c_fetch_lidar.py pointed at a temp data/ folder, with a fake
    PASDA: a dict of URL -> local file that `download` copies from."""
    mod = _script("04c_fetch_lidar.py")
    raw = tmp_path / "data" / "raw"
    served, calls = {}, []

    def download(url, dest, **kwargs):
        calls.append((url, kwargs))
        if dest.exists():
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(served[url], dest)
        return True

    monkeypatch.setattr(sources, "MANIFEST", raw / "MANIFEST.json")
    for name, value in {"RAW": raw, "LIDAR": raw / "lidar", "MANIFEST": raw / "MANIFEST.json",
                        "PROCESSED": tmp_path / "data" / "processed", "download": download,
                        "area_dir": lambda cfg, *parts: tmp_path.joinpath("output", cfg["name"], *parts)}.items():
        monkeypatch.setattr(mod, name, value)

    # The fake server: an index of three tiles and a small point cloud for each of the two near ones
    src = tmp_path / "server"
    ids = ["23002630PAS_SW_SW", "23002630PAS_SW_SE", "23002640PAS_SW_SW"]
    _write_index(src, PA17, _lattice(ids))
    for name in PA17.index_files:
        served[PA17.index_url(name)] = src / name
    frame, region = lidar.lidar_region_local(RENDER)
    rng = np.random.default_rng(9)
    for k, tile in enumerate(ids[:2]):
        n = 6000
        e = rng.uniform(-350, 350, n) + (700 if k else 0)
        cloud = np.column_stack([e, rng.uniform(-350, 350, n), rng.uniform(70, 100, n), rng.choice([1, 2, 2], n)])
        served[PA17.tile_url(f"{tile}.laz")] = _write_cloud(src / f"{tile}.laz", cloud, crs="EPSG:6565+6360",
                                                           frame=frame)
    mod.served, mod.calls = served, calls
    return mod


def _manifest(mod):
    return json.loads(mod.MANIFEST.read_text())


def test_fetch_downloads_the_index_and_tiles_and_records_what_the_files_say(fetcher, capsys):
    names = fetcher.fetch(RENDER)
    assert names == ["23002630PAS_SW_SW.laz", "23002630PAS_SW_SE.laz"]
    lidar_dir = fetcher.LIDAR
    assert sorted(p.name for p in lidar_dir.iterdir()) == ["23002630PAS_SW_SE.laz", "23002630PAS_SW_SW.laz", "index",
                                                           "t_render_tiles.txt"]
    assert (lidar_dir / "t_render_tiles.txt").read_text() == "23002630PAS_SW_SW.laz\n23002630PAS_SW_SE.laz\n"
    assert sorted(p.name for p in (lidar_dir / "index").iterdir()) == sorted(PA17.index_files)
    assert all(kw == {"expect_content_type": "application/octet-stream"} for _, kw in fetcher.calls)

    m = _manifest(fetcher)
    assert set(m) == {f"lidar/index/{n}" for n in PA17.index_files} | {f"lidar/{n}" for n in names} | {
        "lidar/t_render_tiles.txt"}
    tile = m["lidar/23002630PAS_SW_SW.laz"]
    path = lidar_dir / "23002630PAS_SW_SW.laz"
    assert tile["url"] == PA17.tile_url("23002630PAS_SW_SW.laz")
    assert tile["bytes"] == path.stat().st_size and tile["sha256"] == sources.sha256_file(path)
    assert tile["crs_source"] == "file" and "EPSG:6565 + EPSG:6360" in tile["crs"]
    assert "from the file's CRS record" in tile["crs"] and "z in US survey foot" in tile["crs"]
    assert tile["point_count"] == 6000 and tile["compressed"] is True and tile["las_version"] == "1.4"
    assert tile["license"] == PA17.license and tile["credit"] == PA17.credit and tile["collection"] == "pa17_2024_south"
    west, south, east, north = tile["bbox_wgs84"]
    assert west < -75.39 < east and south < 39.9185 < north and east - west < 0.01
    index = m[f"lidar/index/{PA17.index_shp}"]
    assert index["url"] == PA17.index_url(PA17.index_shp) and index["bytes"] > 0 and len(index["sha256"]) == 64
    listed = m["lidar/t_render_tiles.txt"]
    assert listed["tiles"] == names and listed["tile_count"] == 2 and listed["region"] == "render"
    assert listed["tile_bytes"] == sum((lidar_dir / n).stat().st_size for n in names)
    assert listed["bbox_wgs84"][0] < BBOX[0] and listed["bbox_wgs84"][2] > BBOX[2]
    # every entry under data/raw states its terms and credit line, the list included
    assert all(entry.get("license") == PA17.license and entry.get("credit") == PA17.credit for entry in m.values())
    assert "WARNING" not in capsys.readouterr().out


def test_a_tile_without_a_crs_record_is_recorded_as_assumed(tmp_path):
    # The Philadelphia 2022 tiles: uncompressed, no CRS record. The manifest must not claim the file said so
    mod = _script("04c_fetch_lidar.py")
    path = _write_cloud(tmp_path / "Philadelphia_455.las", SCENE)
    entry = mod.tile_entry(path, las_url(path.name), PHILLY)
    assert entry["crs_source"] == "assumed" and entry["crs"].startswith("EPSG:6565")
    assert "assumed: the file has no CRS record" in entry["crs"] and "z in US survey foot" in entry["crs"]
    assert entry["compressed"] is False and entry["point_count"] == len(SCENE) and entry["point_format"] == 6
    assert entry["url"].endswith("/LAS/Classified_LAS/Philadelphia_455.las")
    assert entry["credit"] == "City of Philadelphia via PASDA" and entry["collection"] == "philadelphia_2022"
    xmin, ymin, xmax, ymax = entry["bounds_native"]
    assert 2_600_000 < xmin < xmax < 2_700_000 and 200_000 < ymin < ymax < 240_000  # State Plane feet


def test_a_second_run_downloads_and_records_nothing(fetcher):
    fetcher.fetch(RENDER)
    before = fetcher.MANIFEST.read_text()
    assert fetcher.fetch(RENDER) == ["23002630PAS_SW_SW.laz", "23002630PAS_SW_SE.laz"]
    assert fetcher.MANIFEST.read_text() == before


def test_a_tile_on_disk_without_a_manifest_entry_is_recorded(fetcher):
    fetcher.fetch(RENDER)
    m = _manifest(fetcher)
    del m["lidar/23002630PAS_SW_SE.laz"]  # e.g. a run that stopped between the rename and the manifest
    m["lidar/23002630PAS_SW_SW.laz"] = {**m["lidar/23002630PAS_SW_SW.laz"], "deleted_at": "2026-01-01T00:00:00+00:00"}
    fetcher.MANIFEST.write_text(json.dumps(m))
    fetcher.fetch(RENDER)
    m = _manifest(fetcher)
    assert m["lidar/23002630PAS_SW_SE.laz"]["point_count"] == 6000
    assert "deleted_at" not in m["lidar/23002630PAS_SW_SW.laz"], "a pruned tile that is back gets a fresh entry"


def test_a_cached_grid_means_no_tile_is_downloaded(fetcher):
    cache = fetcher.PROCESSED / "t_render_lidar_grid.npz"
    cache.parent.mkdir(parents=True)
    np.savez_compressed(cache, dsm=np.zeros((2, 2)), ground=np.zeros((2, 2)), origin=np.zeros(2),
                        struct=np.zeros((2, 2)))
    assert len(fetcher.fetch(RENDER)) == 2
    assert not list(fetcher.LIDAR.glob("*.laz"))
    assert (fetcher.LIDAR / "t_render_tiles.txt").exists()  # the scene build and the pruner still need the list
    assert _manifest(fetcher)["lidar/t_render_tiles.txt"]["tiles_on_disk"] == 0


def test_a_tile_list_for_another_region_is_refused(fetcher):
    fetcher.fetch(RENDER)
    smaller = {**RENDER, "lidar": {"collection": "pa17_2024_south"}}  # bbox + 100 m: one tile
    with pytest.raises(SystemExit, match="lists 2 tiles for another LiDAR region; the config now needs 1"):
        fetcher.fetch(smaller)
    assert (fetcher.LIDAR / "t_render_tiles.txt").read_text().split() == ["23002630PAS_SW_SW.laz",
                                                                          "23002630PAS_SW_SE.laz"]


def test_an_error_page_is_never_kept_as_a_tile(fetcher, tmp_path):
    page = tmp_path / "error.html"
    page.write_text("<html><body>Service unavailable</body></html>")
    fetcher.served[PA17.tile_url("23002630PAS_SW_SE.laz")] = page
    with pytest.raises(SystemExit, match="did not deliver a LAS/LAZ file"):
        fetcher.fetch(RENDER)
    assert not (fetcher.LIDAR / "23002630PAS_SW_SE.laz").exists()
    assert "lidar/23002630PAS_SW_SE.laz" not in _manifest(fetcher)
    assert not (fetcher.LIDAR / "t_render_tiles.txt").exists(), "the list is written only when every tile is there"


def test_no_tile_for_the_area_stops_the_fetch(fetcher):
    elsewhere = {**RENDER, "name": "t_far", "bbox_wgs84": [-76.50, 40.00, -76.49, 40.01]}
    with pytest.raises(SystemExit, match="no tile of the pa17_2024_south collection meets the LiDAR region"):
        fetcher.fetch(elsewhere)


def test_an_index_in_another_projection_stops_the_fetch(fetcher, tmp_path):
    prj = fetcher.served[PA17.index_url(f"{PA17.index_stem}.prj")]
    prj.write_text(CRS.from_epsg(6347).to_wkt("WKT1_ESRI"))  # UTM meters, not State Plane feet
    with pytest.raises(SystemExit, match="is not EPSG:6565"):
        fetcher.fetch(RENDER)


def test_a_file_outside_its_index_footprint_is_flagged(fetcher, capsys):
    frame, region = lidar.lidar_region_local(RENDER)
    far = _write_cloud(fetcher.served[PA17.tile_url("23002630PAS_SW_SE.laz")].with_name("moved.laz"),
                       [(9000.0, 9000.0, 80.0, 1), (9100.0, 9100.0, 81.0, 2)], crs="EPSG:6565+6360", frame=frame)
    fetcher.served[PA17.tile_url("23002630PAS_SW_SE.laz")] = far
    fetcher.fetch(RENDER)
    out = capsys.readouterr().out
    assert "WARNING: 23002630PAS_SW_SE.laz lies outside the LiDAR region by its own header" in out


def test_report_measures_the_grid_and_draws_it(fetcher, tmp_path, capsys):
    from PIL import Image

    fetcher.fetch(RENDER)
    out = fetcher.report(RENDER, ["-75.39,39.9185,center", "-75.3895,39.9186"])
    audit = tmp_path / "output" / "t_render" / "audit"
    assert json.loads((audit / "lidar_grid.json").read_text()) == out
    assert out["grid"]["members"] == ["dsm", "ground", "low", "meta", "origin", "struct"]
    assert out["made_from"]["points_read"] == 12000 and out["made_from"]["region"] == "render"
    seen = out["coverage"]["ground_the_frames_show"]
    assert 0 < seen["with_any_return"] < 1 and seen["with_ground_return"] <= seen["with_any_return"]
    assert out["coverage"]["whole_grid"]["cells"] == out["grid"]["cells"][0] * out["grid"]["cells"][1]
    ground = out["ground_elevation_m"]["area"]
    assert 70 <= ground["min"] <= ground["p50"] <= ground["max"] <= 100
    assert out["tallest"] and out["tallest"][0]["height_m"] > 0
    assert [s["label"] for s in out["spots"]] == ["center", "-75.3895, 39.9186"]
    assert 70 <= out["spots"][0]["ground_m"] <= 100 and out["spots"][0]["cells"] > 4000
    with Image.open(audit / "lidar_ndsm.png") as img:
        w, h = out["grid"]["cells"]
        assert img.size == (-(-w // 2), -(-h // 2)) and img.mode == "RGB"
    assert "cells with a return inside the ground the frames show" in capsys.readouterr().out


def test_filled_ground_closes_gaps_without_touching_measured_cells():
    mod = _script("04c_fetch_lidar.py")
    rng = np.random.default_rng(1)
    rows, cols = np.mgrid[0:61, 0:83]
    plane = (50 + 0.02 * cols + 0.01 * rows).astype(np.float32)
    ground = plane.copy()
    ground[20:40, 30:60] = np.nan  # a building
    ground[rng.random(ground.shape) < 0.3] = np.nan  # tree cover
    filled = mod.filled_ground(ground)
    assert np.isfinite(filled).all() and filled.shape == ground.shape
    assert np.array_equal(filled[np.isfinite(ground)], ground[np.isfinite(ground)])
    assert np.abs(filled - plane).max() < 0.6  # the gap is 20 x 30 cells on a 2% slope
    assert np.isnan(mod.filled_ground(np.full((5, 7), np.nan, np.float32))).all()  # nothing to fill from


def test_hillshade_spot_heights_and_tallest():
    mod = _script("04c_fetch_lidar.py")
    flat = np.full((20, 30), 80.0, np.float32)
    assert mod.hillshade(flat, 0.5) == pytest.approx(np.sin(np.radians(45)))
    rows, cols = np.mgrid[0:20, 0:30]
    faces_nw = (80 + 0.5 * (cols + rows)).astype(np.float32)  # rises to the south-east: the slope faces north-west
    assert mod.hillshade(faces_nw, 0.5).mean() > mod.hillshade(flat, 0.5).mean() > mod.hillshade(-faces_nw, 0.5).mean()

    ground = np.full((200, 200), 85.0, np.float32)
    dsm = ground.copy()
    dsm[90:110, 90:110] = 95.0  # a 10 x 10 m roof, 10 m high, at local (0, 0)
    dsm[20, 20] = 140.0  # one stray return
    origin = (-50.0, 50.0)
    spot = mod.spot_heights(dsm, ground, ground, origin, 0.5, 0.0, 0.0, radius_m=20.0)
    assert spot["ground_m"] == 85.0 and spot["cells_with_data"] == spot["cells"]
    assert spot["height_of_cells_2m_or_more"]["p50"] == 10.0 and spot["height_of_cells_2m_or_more"]["max"] == 10.0
    assert spot["share_2m_or_more"] == pytest.approx(400 / spot["cells"], abs=1e-3)
    assert mod.spot_heights(dsm, ground, ground, origin, 0.5, 5000.0, 5000.0) is None

    top = mod.tallest(dsm - ground, origin, 0.5, LocalFrame(BBOX), count=2)
    assert [t["height_m"] for t in top] == [55.0, 10.0]
    assert top[0]["cells_near_top"] == 1 and top[1]["cells_near_top"] == 400  # a needle, then a roof
    assert (top[0]["east"], top[0]["north"]) == (-39.8, 39.8)
