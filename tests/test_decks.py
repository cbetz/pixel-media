"""pixelmedia.decks and the cover step of scripts/36_build_occlusion.py: the deck of a street bridge
over a track, read from the cut's own picture and written into the mask's tiles as a second colour.

Everything is made under tmp_path: the cut of tests/test_occlusion_build.py (its fixture and helpers are
taken from there), given a fit, a picture of its own with a road bridge over two tracks, and the four
files the mapped data comes from. Nothing of output/ or data/ is read or written.

The picture is drawn as the real map draws its bridge: the track's bed is the road's grey to within a few
levels, and what parts the two is the light kerb along the deck's sides and the grass."""

import io
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import test_occlusion_build as tob
import viewer_site as vs
from pixelmedia import datum, sources
from pixelmedia import transit as tr
from pixelmedia.projection import load_config
from test_occlusion_build import cut  # noqa: F401  (the fixture: a root with the cut t9 and its 28 mask frames)

AREA = "media_borough"
GRASS, ROAD, BED, RAIL, KERB = (96, 150, 80), (130, 130, 129), (136, 134, 133), (40, 37, 36), (176, 168, 142)
TRACKS = {1: 520, 2: 530}                     # two tracks along these rows of the map, from x 100 to 950
BRIDGE = ((480, 460), (560, 590))             # the road bridge's mapped line: across both tracks
SIDEWALK = ((462, 468), (542, 598))           # its sidewalk, mapped as a footway bridge of its own
ELSEWHERE = ((800, 200), (830, 240))          # a bridge over a brook: no track under it
ROAD_HALF, KERB_PX = 15, 3                    # as drawn, px across the road


def decks():
    from pixelmedia import decks as module    # the module under test: missing in the code as found

    return module


def _across(x, y):
    """How far a pixel's centre lies from the bridge's line (drawn on to both sides), in px."""
    (ax, ay), (bx, by) = BRIDGE
    n = np.hypot(bx - ax, by - ay)
    return np.abs((x + 0.5 - ax) * (by - ay) - (y + 0.5 - ay) * (bx - ax)) / n


def picture(kerbs=True, road=True, gap=False, bed=True):
    """The cut's picture around the bridge (1026 x 1026, the cell at the map's corner and a row of its
    neighbours): (rgb, the road's pixels, the kerbs' pixels). kerbs=False: the road meets the bed bare.
    road=False: no road is drawn at all. gap=True: the road ends at a kerb 26 px short of the tracks on
    both sides, and the tracks run through between its two ends on a bed of brown ballast. bed=False: no
    track is drawn either."""
    y, x = np.mgrid[0:1026, 0:1026]
    rgb = np.empty((1026, 1026, 3), np.uint8)
    rgb[:] = GRASS
    middle = sum(TRACKS.values()) / 2
    if bed:
        rgb[np.abs(y + 0.5 - middle) <= 16] = (120, 98, 80) if gap else BED
        for row in TRACKS.values():
            rgb[(y == row - 2) | (y == row + 2)] = RAIL
    d = _across(x, y)
    on_road = (d <= ROAD_HALF) & road
    on_kerb = (d > ROAD_HALF) & (d <= ROAD_HALF + KERB_PX) & (np.abs(y + 0.5 - middle) <= 22) & kerbs & road
    if gap:
        on_kerb = (d <= ROAD_HALF) & (np.abs(y + 0.5 - middle) > 26) & (np.abs(y + 0.5 - middle) <= 30)
        on_road &= np.abs(y + 0.5 - middle) > 30
    rgb[on_road] = ROAD
    rgb[on_kerb] = KERB
    return rgb, on_road, on_kerb


def _lonlat(fit, points, back=True):
    """Map px -> the lon/lat a file of OpenStreetMap's would hold for them: the build moves such a line
    by the config's wgs84_to_nad83_m, so the file holds it moved the other way."""
    from shapely.geometry import LineString

    lon, lat = tr.px_to_lonlat(fit, [p[0] for p in points], [p[1] for p in points])
    line = LineString(np.column_stack([lon, lat]))
    dx, dy = load_config(AREA)["wgs84_to_nad83_m"]
    return [list(c) for c in datum.shift_geometry(line, (-dx, -dy)).coords]


def write_raw(raw, fit, *, tram=False, track_on_bridge=False):
    """The four files the mapped data comes from, for the scene above."""
    raw.mkdir(exist_ok=True)

    def collection(features):
        return json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": props, "geometry": {"type": "LineString", "coordinates": _lonlat(fit, pts)}}
            for props, pts in features]})

    kind = "tram" if tram else "rail"
    (raw / f"{AREA}_rail.geojson").write_text(collection(
        [({"railway": kind, "name": "Made-up Line", "osm_id": ref}, [(100, row), (950, row)]) for ref, row in TRACKS.items()]))
    (raw / f"{AREA}_rail_overpass.json").write_text(json.dumps({"elements": [
        {"type": "way", "id": ref, "tags": {"railway": kind, "usage": "main", "railway:track_ref": str(ref),
                                            **({"bridge": "yes"} if track_on_bridge else {})}} for ref in TRACKS]}))
    (raw / f"{AREA}_streets.geojson").write_text(collection([
        ({"highway": "secondary", "name": "Made-up Street", "osm_id": 11}, BRIDGE),
        ({"highway": "footway", "name": None, "osm_id": 12}, SIDEWALK),
        ({"highway": "residential", "name": "Brook Lane", "osm_id": 13}, ELSEWHERE)]))
    (raw / f"{AREA}_streets_overpass.json").write_text(json.dumps({"elements": [
        {"type": "way", "id": 11, "tags": {"highway": "secondary", "name": "Made-up Street", "bridge": "yes", "layer": "1"}},
        {"type": "way", "id": 12, "tags": {"highway": "footway", "bridge": "yes", "layer": "1"}},
        {"type": "way", "id": 13, "tags": {"highway": "residential", "name": "Brook Lane", "bridge": "yes"}}]}))


def write_picture(root, rgb):
    """The picture as the cut's own tiles: the four tiles at the map's corner, lossless, 1 px of overlap."""
    tiles = root / "output" / "media" / "tiles" / "t9"
    (tiles / "map.dzi").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<Image xmlns="http://schemas.microsoft.com/'
                                   'deepzoom/2008"\n  Format="png"\n  Overlap="1"\n  TileSize="512"\n  >\n</Image>\n')
    folder = tiles / "map_files" / "13"
    folder.mkdir(parents=True, exist_ok=True)
    for col in (0, 1):
        for row in (0, 1):
            x0, y0 = col * 512 - (1 if col else 0), row * 512 - (1 if row else 0)
            Image.fromarray(rgb[y0:(row + 1) * 512 + 1, x0:(col + 1) * 512 + 1]).save(folder / f"{col}_{row}.png")


@pytest.fixture
def bridge(cut, tmp_path, monkeypatch):  # noqa: F811
    """The cut with a fit, the picture and the mapped data of a road bridge over two tracks."""
    path = cut / "output" / "media" / "tiles" / "t9" / "map.json"
    meta = {**json.loads(path.read_text()), "fit": vs.cubic_fit(), "dzi": "map.dzi", "tile_size": 512, "overlap": 1}
    path.write_text(json.dumps(meta))
    rgb, road, kerb = picture()
    write_picture(cut, rgb)
    raw = tmp_path / "raw"
    write_raw(raw, meta["fit"])
    monkeypatch.setattr(sources, "RAW", raw)
    return SimpleNamespace(root=cut, raw=raw, meta=meta, tiles=path.parent, road=road, kerb=kerb,
                           out=cut / "output" / "media" / "overlays" / "t9")


def _whole(found):
    """A cover on the picture's own canvas (1026 x 1026)."""
    mask = np.zeros((1026, 1026), bool)
    x0, y0 = found["origin"]
    mask[y0:y0 + found["mask"].shape[0], x0:x0 + found["mask"].shape[1]] = found["mask"]
    return mask


# --- where a track passes under a street's bridge ---------------------------------------------------
def test_a_place_is_a_streets_bridge_with_a_track_under_it(bridge):
    found = decks().places(load_config(AREA), bridge.raw)
    # one place: the road's bridge and its sidewalk's, which lies against it; the bridge over the brook has
    # no track under it and is none
    assert [(p["ways"], p["name"], p["kinds"]) for p in found["under"]] == [([11, 12], "Made-up Street", ["rail"])]
    assert [way for way, _ in found["under"][0]["tracks"]] == [1, 2] and found["on_top"] == []
    # the road's own line first (the roadway is looked for under it), 8 m to a side as the track paint
    # takes a secondary road's deck; the sidewalk's 2 m
    assert [half for _, half in found["under"][0]["roads"]] == [8.0, 2.0]
    # a trolley's track under the bridge: the page's kind for it
    write_raw(bridge.raw, bridge.meta["fit"], tram=True)
    assert decks().places(load_config(AREA), bridge.raw)["under"][0]["kinds"] == ["trolley"]
    # a track that is itself on a bridge there is on top, and nothing passes under
    write_raw(bridge.raw, bridge.meta["fit"], track_on_bridge=True)
    found = decks().places(load_config(AREA), bridge.raw)
    assert found["under"] == [] and [t["way"] for t in found["on_top"]] == [1, 2]
    # an area without mapped track has no place: neither of its track files, and no painted track in its
    # config (Media's config has it: its files must be there, see below)
    for part in ("rail.geojson", "rail_overpass.json"):
        (bridge.raw / f"{AREA}_{part}").unlink()
    assert load_config(AREA)["rail_paint"] is True
    plain = {key: value for key, value in load_config(AREA).items() if key != "rail_paint"}
    assert decks().places(plain, bridge.raw) == {"under": [], "on_top": []}
    with pytest.raises(ValueError, match="the mapped data is not all there: no .*_rail.geojson, no .*_rail_overpass.json "):
        decks().places(load_config(AREA), bridge.raw)


# --- data that is not there is no town without a bridge ----------------------------------------------
@pytest.mark.parametrize("gone", ["rail.geojson", "rail_overpass.json", "streets.geojson", "streets_overpass.json"])
def test_a_missing_file_of_the_mapped_data_is_refused_by_its_name(bridge, gone):
    path = bridge.raw / f"{AREA}_{gone}"
    path.unlink()
    said = f"the mapped data is not all there: no {re.escape(str(path))} \\(scripts/04e_fetch_rail.py and"
    with pytest.raises(ValueError, match=said):
        decks().places(load_config(AREA), bridge.raw)
    # the build stops on it and writes nothing: it must not pass for a town without a bridge, whose masks
    # are built without a cover and without a word
    with pytest.raises(SystemExit, match=f"under: {said}"):
        tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    assert not bridge.out.exists()
    # ... but for the one who leaves the covers out on purpose
    tob.occ.main(["--version", "t9", "--root", str(bridge.root), "--no-under"])
    assert "under" not in json.loads((bridge.out / "occlusion.json").read_text())


@pytest.mark.parametrize("kind", ["rail", "streets"])
def test_a_reply_that_names_none_of_its_files_ways_is_refused(bridge, kind):
    # another town's reply under this town's name: it is there, and says of no way here whether it is a bridge
    (bridge.raw / f"{AREA}_{kind}_overpass.json").write_text(json.dumps({"elements": [
        {"type": "way", "id": 999, "tags": {"bridge": "yes"}}]}))
    with pytest.raises(ValueError, match=f"{AREA}_{kind}_overpass.json names none of the ways of .*{AREA}_{kind}.geojson"):
        decks().places(load_config(AREA), bridge.raw)


# --- the cover: the roadway as the picture shows it --------------------------------------------------
def test_the_cover_is_the_drawn_roadway_and_its_kerbs_and_nothing_else(bridge):
    found = decks().covers(bridge.meta, bridge.tiles, [load_config(AREA)], bridge.raw)
    assert len(found) == 1 and found[0]["kinds"] == ["rail"] and found[0]["ways"] == [11, 12]
    cover, drawn = _whole(found[0]), bridge.road | bridge.kerb
    # nothing outside the roadway: not a pixel of bed, rail or grass, although the bed is the road's grey
    assert not (cover & ~drawn).any(), f"{int((cover & ~drawn).sum())} px of the cover are no roadway"
    # ... and all of the roadway a car under the bridge can reach: 40 px to either side of the tracks
    y = np.mgrid[0:1026, 0:1026][0]
    near = drawn & (y >= min(TRACKS.values()) - 40) & (y <= max(TRACKS.values()) + 40)
    assert not (near & ~cover).any(), f"{int((near & ~cover).sum())} px of the roadway near the tracks are not covered"
    assert bridge.kerb.sum() > 200 and (cover & bridge.kerb).sum() == bridge.kerb.sum()   # the kerbs are the deck's
    # but not the road a street away: the cover ends where no sprite reaches (48 px from the tracks)
    assert not cover[(y < min(TRACKS.values()) - 49) | (y > max(TRACKS.values()) + 49)].any()
    # what is said of it: its box, its size, and how much of each track's line lies under it (the road is
    # 2 x 18 px across, crossed at an angle)
    ys, xs = np.nonzero(cover)
    assert found[0]["box"] == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] and found[0]["px"] == cover.sum()
    assert [t["way"] for t in found[0]["tracks"]] == [1, 2] and all(40 <= t["px"] <= 46 for t in found[0]["tracks"])


@pytest.mark.parametrize("drawn, said", [
    ({"kerbs": False}, "the roadway's grey runs on along track way"),       # road and bed meet bare: one grey
    ({"gap": True}, "the picture shows no roadway over track way"),        # the road ends short of the tracks
    ({"road": False}, "the roadway's grey runs on along track way"),        # no road: the grey under the line is the bed's
    ({"road": False, "bed": False}, "no grey is drawn under the bridge's mapped line"),   # nothing but grass
])
def test_a_picture_that_does_not_show_the_bridge_is_refused(bridge, drawn, said):
    rgb, _, _ = picture(**drawn)
    write_picture(bridge.root, rgb)
    with pytest.raises(ValueError, match=f"Made-up Street.*{said}"):
        decks().covers(bridge.meta, bridge.tiles, [load_config(AREA)], bridge.raw)
    # the build stops on it, in plain words, and writes nothing
    with pytest.raises(SystemExit, match=f"under: Made-up Street.*{said}"):
        tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    assert not bridge.out.exists()


# --- the build: the cover in the mask's own tiles ----------------------------------------------------
def _rgb(folder, level, width, height):
    """One level of a pyramid as (h, w, 3) uint8."""
    got = np.zeros((height, width, 3), np.uint8)
    for ty in range(-(-height // 512)):
        for tx in range(-(-width // 512)):
            t = np.asarray(Image.open(folder / "occlusion_files" / str(level) / f"{tx}_{ty}.png").convert("RGB"))
            got[ty * 512:ty * 512 + t.shape[0], tx * 512:tx * 512 + t.shape[1]] = t
    return got


def test_the_build_writes_the_cover_into_the_tiles_as_a_second_colour(bridge, capsys):
    tob.occ.main(["--version", "t9", "--root", str(bridge.root), "--no-under"])
    plain = tob._files(bridge.out)
    assert "under" not in json.loads(plain["occlusion.json"]) and "under: left out (--no-under)" in capsys.readouterr().out
    tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    built = tob._files(bridge.out)
    said = capsys.readouterr().out
    cover = _whole(decks().covers(bridge.meta, bridge.tiles, [load_config(AREA)], bridge.raw)[0])
    # no file more and none less; what differs is the description and the tiles the cover falls on (at
    # full size it lies across the corner of four)
    tiles = ["11/0_0", "12/0_0", "13/0_0", "13/0_1", "13/1_0", "13/1_1"]
    assert sorted(built) == sorted(plain)
    assert sorted(n for n in built if built[n] != plain[n]) == ["occlusion.json"] + [f"occlusion_files/{t}.png" for t in tiles]
    info = json.loads(built["occlusion.json"])
    place = info["under"]["places"][0]
    assert (place["name"], place["ways"], place["kinds"], place["px"]) == ("Made-up Street", [11, 12], ["rail"], int(cover.sum()))
    ys, xs = np.nonzero(cover)
    assert place["box"] == [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    assert info["under"]["tiles"] == tiles
    # (round VR2: and the stamp of the tiles, which is of their bytes with the cover painted in)
    assert {k: v for k, v in info.items() if k not in ("under", "stamp")} == {k: v for k, v in json.loads(plain["occlusion.json"]).items() if k != "stamp"}
    assert info["stamp"] != json.loads(plain["occlusion.json"])["stamp"]
    assert f"under: Made-up Street (ways 11, 12): {int(cover.sum()):,} px of roadway" in said and "hides rail" in said
    # full size: blue exactly where the cover is and no building; the buildings are where they were. (The
    # road runs under the corner of the mask frame's white block: a building in front hides everything)
    full, before = _rgb(bridge.out, 13, vs.WIDTH, vs.HEIGHT), tob._level(bridge.out, 13, vs.WIDTH, vs.HEIGHT)
    white, blue = (full == 255).all(axis=2), (full == decks().UNDER_RGB).all(axis=2)
    assert (white == tob._expected()).all() and (before == tob._expected()).all()
    whole = np.zeros((vs.HEIGHT, vs.WIDTH), bool)
    whole[:1026, :1026] = cover
    assert (whole & white).sum() > 20 and (blue == (whole & ~white)).all()
    assert ((full == 0).all(axis=2) | white | blue).all()
    # a page that knows white only reads a tile's red: to it not one pixel has changed, at any level
    for name in built:
        if name.endswith(".png"):
            now, was = (np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))[..., 0] for data in (built[name], plain[name]))
            assert np.array_equal(now, was), name
    for level, (w, h) in ((13, (vs.WIDTH, vs.HEIGHT)), (12, (vs.WIDTH // 2, vs.HEIGHT // 2)), (11, (vs.WIDTH // 4, vs.HEIGHT // 4))):
        now = _rgb(bridge.out, level, w, h)
        step = 2 ** (13 - level)
        share = whole.reshape(vs.HEIGHT // step, step, vs.WIDTH // step, step).mean(axis=(1, 3))
        deck, building = (now == decks().UNDER_RGB).all(axis=2), (now == 255).all(axis=2)
        # a level below: a pixel is deck when at least half of what it stands for is (and no building),
        # never where none of it is
        assert (deck | building)[share >= 0.5].all() and not deck[share < 0.5].any() and deck.sum() > 200 / step ** 2
    # the tiles written again hold three colours in 2 bits; every other tile is the 1-bit file it was
    for name in built:
        if name.endswith(".png"):
            tile = Image.open(bridge.out / name)
            assert tile.mode == ("P" if built[name] != plain[name] else "1") and tile.size[0] == 512, name


def test_a_second_build_gives_the_same_bytes_and_a_cut_without_a_picture_gets_no_cover(bridge, capsys):
    tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    first = tob._files(bridge.out)
    tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    assert tob._files(bridge.out) == first and "under" in json.loads(first["occlusion.json"])
    capsys.readouterr()
    # --dry-run reads the picture too, says what it found and writes nothing
    before = tob._files(bridge.root / "output")
    tob.occ.main(["--version", "t9", "--root", str(bridge.root), "--dry-run"])
    assert "under: Made-up Street" in capsys.readouterr().out and tob._files(bridge.root / "output") == before
    # the cut's tiles are no longer on disk: the roadway cannot be read, and the cover the masks hold
    # would be lost without a word. Refused, in a dry run too, and nothing is written
    (bridge.tiles / "map.dzi").unlink()
    for more in ([], ["--dry-run"]):
        with pytest.raises(SystemExit, match="under: the masks being replaced cover Made-up Street \\(ways 11, 12\\) in map px x "
                                             ".*and this build does not.*Nothing is written.*--no-under"):
            tob.occ.main(["--version", "t9", "--root", str(bridge.root), *more])
        assert "under: no deck is covered" in capsys.readouterr().out and tob._files(bridge.out) == first
    # ... unless the covers are left out on purpose, which the script says of the place by its name
    tob.occ.main(["--version", "t9", "--root", str(bridge.root), "--no-under"])
    assert "under: Made-up Street (ways 11, 12), which the masks being replaced cover, is covered no longer" in capsys.readouterr().out
    plain = tob._files(bridge.out)
    assert "under" not in json.loads(plain["occlusion.json"])
    assert all(Image.open(bridge.out / name).mode == "1" for name in plain if name.endswith(".png"))
    # masks that hold no cover lose none: the cut without a picture gets no cover, and the script says so
    tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    assert "under: no deck is covered" in capsys.readouterr().out and tob._files(bridge.out) == plain


def test_a_build_that_no_longer_finds_the_bridge_in_the_data_does_not_drop_its_cover(bridge, capsys):
    tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    first = tob._files(bridge.out)
    assert json.loads(first["occlusion.json"])["under"]["places"][0]["name"] == "Made-up Street"
    capsys.readouterr()
    # the streets are fetched anew and the bridges' tag is not in the reply: every file is there, and by
    # the data no track passes under a bridge. The masks being replaced say otherwise: refused
    reply = bridge.raw / f"{AREA}_streets_overpass.json"
    tagged = json.loads(reply.read_text())
    reply.write_text(json.dumps({"elements": [{**way, "tags": {k: v for k, v in way["tags"].items() if k != "bridge"}}
                                              for way in tagged["elements"]]}))
    assert decks().places(load_config(AREA), bridge.raw)["under"] == []
    with pytest.raises(SystemExit, match="under: the masks being replaced cover Made-up Street .*and this build does not"):
        tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    assert "under: no track passes under a street's bridge by the mapped data" in capsys.readouterr().out
    assert tob._files(bridge.out) == first                    # the masks of before are whole
    # where no masks are, or masks without a cover, there is nothing to lose: the same data builds
    tob.occ.main(["--version", "t9", "--root", str(bridge.root), "--no-under"])
    tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    assert "under" not in json.loads((bridge.out / "occlusion.json").read_text())
    # the tag is back: the cover is built as it was, to the byte
    reply.write_text(json.dumps(tagged))
    tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    assert tob._files(bridge.out) == first


def test_a_place_is_lost_when_no_cover_hides_its_kinds_at_its_box_any_more():
    lost = decks().lost
    old = {"name": "A Street", "ways": [1, 2], "kinds": ["rail"], "box": [100, 100, 200, 180], "px": 5000}
    new = {"name": "A Street", "ways": [7], "kinds": ["rail", "trolley"], "box": [104, 98, 203, 181]}
    assert lost([old], [new]) == []                                         # mapped anew, read a little differently
    assert lost([old], []) == [old]                                         # no cover at all
    assert lost([old], [{**new, "box": [200, 100, 300, 180]}]) == [old]     # a cover beside it
    assert lost([old], [{**new, "kinds": ["trolley"]}]) == [old]            # a cover there that no longer hides trains
    assert lost([old, {**old, "box": [600, 100, 700, 180]}], [new]) == [{**old, "box": [600, 100, 700, 180]}]
    # no earlier masks, or a description that names no place as this build writes them: nothing is lost
    assert lost([], [new]) == [] and lost(None, [new]) == [] and lost("a road", []) == []
    assert lost([None, "a road", {"kinds": ["rail"]}, {"box": [1, 2, 3]}, {"box": [1, 2, 3, "4"]}], []) == []


def test_covers_the_page_could_not_tell_apart_are_refused():
    module = decks()
    road = {"name": "A Street", "ways": [1], "kinds": ["rail"], "box": [100, 100, 200, 180]}

    def beside(kinds, x):
        return {"name": None, "ways": [2], "kinds": kinds, "box": [x, 100, x + 80, 180]}

    module.apart([]), module.apart([road])
    module.apart([road, beside(["rail"], 150)])                             # the same kinds: either deck hides them
    module.apart([road, beside(["trolley"], 200 + module.APART_PX)])        # different kinds, far enough apart
    for near in (beside(["trolley"], 200 + module.APART_PX - 1), beside(["rail", "trolley"], 150)):
        with pytest.raises(ValueError, match="A Street \\(ways 1\\) hides rail and a bridge \\(ways 2\\) hides .*trolley, "
                                             f"and their covers lie less than {module.APART_PX} px apart.*one colour"):
            module.apart([road, near])


def test_the_build_asks_whether_its_covers_lie_apart_and_stops_when_they_do_not(bridge, monkeypatch):
    seen = []
    monkeypatch.setattr(decks(), "apart", lambda found: seen.append([cover["ways"] for cover in found]))
    assert len(decks().covers(bridge.meta, bridge.tiles, [load_config(AREA)], bridge.raw)) == 1 and seen == [[[11, 12]]]

    def too_near(found):
        raise ValueError("two covers lie too near")

    monkeypatch.setattr(decks(), "apart", too_near)
    with pytest.raises(SystemExit, match="under: two covers lie too near"):
        tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    assert not bridge.out.exists()
