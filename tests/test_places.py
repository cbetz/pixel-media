"""pixelmedia.places and scripts/36b_build_places.py: the public places the map page answers from.

Most tests build a small town by hand (three buildings, a tree, a park on a canvas of 240 x 200 px)
and need nothing of output/ or data/raw. The last ones read the real cut and skip where it is not
on disk."""

import importlib.util
import json

import numpy as np
import pytest

from pixelmedia import places as pl
from pixelmedia.projection import REPO_ROOT, IsoCamera

_spec = importlib.util.spec_from_file_location("build_places", REPO_ROOT / "scripts" / "36b_build_places.py")
bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bp)

W, H = 240, 200
# The camera looks north and 30 degrees down at 1 m per px: map x = east, map y = 200 - north / 2,
# and a metre of height lifts a point by 0.866 px.
VIEW = pl.View.of(IsoCamera(0.0, 30.0, 1.0), {"lattice_origin_px": [0, -200], "width": W, "height": H})
GREEN, WALL = (40, 120, 40), (180, 170, 160)


def _box(e0, n0, e1, n1):
    return [[[e0, n0], [e1, n0], [e1, n1], [e0, n1]]]


PARTS = [{"id": "100-0", "h": 20.0, "polys": [_box(40, 200, 80, 240)]},     # the hall
         {"id": "200-0", "h": 10.0, "polys": [_box(80, 200, 110, 240)]},    # a neighbour joined to its east side
         # a house that a source calls a home. Its lowest row of px is 151, the last before a row of the grounds'
         # 4 px grid: a ground that kept no margin would lie 1 px from it (and the test of the margin would see it)
         {"id": "300-0", "h": 10.0, "polys": [_box(150, 96, 190, 136)]}]
TREE = [60.0, 190.0, 6.0]                                                    # stands in front of the hall
PARK = {"type": "Polygon", "coordinates": [[[2.0, 15.0], [20.0, 15.0], [20.0, 19.0], [2.0, 19.0], [2.0, 15.0]]]}
LIST = {"about": "a test's list", "generic_words": ["town", "hall", "old", "mill", "green"], "places": [
    {"id": "town-hall", "name": "Town Hall", "kind": "Borough hall", "group": "civic", "also": ["town hall"],
     "roots": ["100"]},
    {"id": "old-mill-house", "name": "Old Mill House", "kind": "Historic house", "group": "historic house",
     "roots": ["300"]},
    {"id": "green-park", "name": "Green Park", "kind": "Park", "group": "park",
     "ground": {"file": "parks.geojson", "name": "Green Park"}}]}


def _inputs(crown_drawn=True, homes=None, cells=None):
    idmap, _, _, _ = pl.building_ids(PARTS, VIEW)
    pic = np.zeros((H, W, 3), np.uint8)
    pic[:] = WALL
    if crown_drawn:
        yy, xx = np.mgrid[0:H, 0:W]
        pic[(xx - 60) ** 2 + (yy - 98) ** 2 <= 64] = GREEN
    return pl.Inputs(version="t1", view=VIEW, parts=PARTS, trees=[TREE],
                     cells=np.ones((H, W), bool) if cells is None else cells, mask=idmap > 0,
                     read_px=lambda x0, y0, w, h: pic[y0:y0 + h, x0:x0 + w],
                     lonlat_px=lambda lon, lat: (np.asarray(lon, float) * 10.0, np.asarray(lat, float) * 10.0),
                     grounds=lambda f, name: PARK if (f, name) == ("parks.geojson", "Green Park") else None,
                     homes={"100": [], "200": [], "300": ["nsi"]} if homes is None else homes,
                     streets=frozenset({"state street"}))


def _listing(tmp_path, doc=None):
    path = tmp_path / "places_list.json"
    path.write_text(json.dumps(doc or LIST))
    return pl.read_list(path)


def _notes(tmp_path, text, listing, month="2026-11"):
    path = tmp_path / "notes.toml"
    path.write_text(text)
    return pl.read_notes(path, {p["list_name"] for p in listing["places"]}, ("city hall",), month)


def _px(doc, pid):
    """The map px on which one place of a places file answers, as a boolean canvas."""
    q = next(q for q in doc["places"] if q["id"] == pid)
    c = q["cell"]
    x0, y0, x1, y1 = q["box"]
    sub = pl.unruns(q["runs"], (x1 - x0) // c, (y1 - y0) // c)
    out = np.zeros((doc["height"], doc["width"]), bool)
    out[y0:y1, x0:x1] = np.kron(sub, np.ones((c, c), bool))
    return out


# ---- the small tools ---------------------------------------------------------------------------------

def test_runs_and_back():
    rng = np.random.default_rng(3)
    a = rng.random((17, 23)) > 0.6
    assert (pl.unruns(pl.runs(a), 23, 17) == a).all()
    assert pl.runs(np.zeros((4, 4), bool)) == []
    assert pl.runs(np.array([[False, True, True, False, True]])) == [0, 2, 1, 2, 4, 1]


@pytest.mark.parametrize("bad", [[0], [9, 1, 0, 1], [0, 1, 3, 2], [0, 2, 0, 1], [0, 1, -1, 2], [0, 0]])
def test_runs_that_do_not_fit_their_box_are_an_error(bad):
    with pytest.raises(ValueError):
        pl.unruns(bad, 4, 4)


def test_the_view_turns_px_back_into_the_ground():
    x, y = VIEW.ground_px(60.0, 220.0)
    assert (float(x), float(y)) == pytest.approx((60.0, 90.0))
    assert VIEW.local_of_px(60.0, 90.0) == pytest.approx((60.0, 220.0))
    assert VIEW.lift == pytest.approx(0.8660254)


def test_the_id_map_shows_the_surface_seen():
    idmap, zhit, number, part = pl.building_ids(PARTS, VIEW)
    assert number == {"100": 1, "200": 2, "300": 3}
    # the hall: its foot is map y 80..100, its roof is lifted by 17.3 px
    assert idmap[70, 60] == 1 and zhit[70, 60] == pytest.approx(20.0)          # on the roof
    assert idmap[95, 60] == 1 and 0 < zhit[95, 60] < 20                           # on the front wall
    assert idmap[101, 60] == 0 and zhit[101, 60] == -1                            # the ground before it
    assert idmap[85, 95] == 2 and part[85, 95] == 2                               # the neighbour
    assert idmap[60, 60] == 0                                                     # above the roof
    assert not (idmap[:, 111:149] > 0).any()                                      # nothing between the two blocks


def test_a_part_that_starts_above_the_ground_hides_nothing_below_it():
    parts = [{"id": "7-0", "h": 20.0, "z0": 10.0, "polys": [_box(40, 200, 80, 240)]}]
    idmap, zhit, _, _ = pl.building_ids(parts, VIEW)
    assert idmap[70, 60] == 1                    # its roof
    assert idmap[98, 60] == 0                    # where the wall below 10 m would be


def test_a_tree_in_front_is_told_from_a_tree_behind():
    idmap, zhit, _, _ = pl.building_ids(PARTS, VIEW)
    gap = pl.tree_gap(pl.ball_heights([TREE], VIEW), zhit)
    assert gap[97, 60] >= 0                      # the ball before the hall's front wall
    assert gap[70, 60] == -99                    # no ball over the roof
    behind = pl.tree_gap(pl.ball_heights([[60.0, 260.0, 6.0]], VIEW), zhit)       # a tree north of the hall
    assert not (behind[idmap == 1] >= 0).any()


def test_a_bite_is_cut_only_where_the_drawing_shows_a_crown():
    sil = np.zeros((40, 40), bool)
    sil[5:35, 5:35] = True
    front = np.zeros_like(sil)
    front[20:30, 10:20] = True
    none = np.zeros_like(sil)
    cut, st = pl.clean_cut(sil, front, front.copy(), none, ~sil)
    assert st["bites_cut"] == 1 and not cut[22:28, 12:18].any() and cut[8, 8]
    kept, st = pl.clean_cut(sil, front, none, none, ~sil)
    assert st["bites_not_drawn_as_a_crown"] == 1 and (kept == sil).all()
    small = np.zeros_like(sil)
    small[20:22, 10:14] = True
    kept, st = pl.clean_cut(sil, small, small.copy(), none, ~sil)
    assert st["bites_too_small"] == 1 and (kept == sil).all()


def test_shaving_only_ever_takes_px_away():
    mask = np.zeros((40, 40), bool)
    mask[10:30, 5:20] = True
    mask[18:20, 20:23] = True                    # a tooth into the neighbour
    other = np.zeros_like(mask)
    other[10:30, 20:35] = True
    other &= ~mask
    out = pl.shave_teeth(mask, other, ~(mask | other), 3)
    assert not (out & ~mask).any() and not out[18:20, 20:23].any() and out[15, 10]


# ---- the texts ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, fault", [
    ("Opened in 1927 as a place for films.", None),
    ("Media Theatre", None),
    ("It stands at 104 E State Street.", "house number"),
    ("12 olive st", "house number"),
    ("Find it at 12 olive street.", "house number"),          # lower case inside a sentence that has a capital
    ("It is at 12, Olive Street.", "house number"),
    ("Built in 1850 on the old road to Chester.", None),      # a year is no house number
    ("It has 3 halls and a long way round.", None),
    ("Call 555-0100", "telephone"),
    ("Call 610/555-0100", "telephone"),
    ("See example.io", "web address"),
    ("Write to someone@example.org", "e-mail"),
    ("See www.example.org", "web address"),
    ("Call 610-555-0100", "telephone"),
    ("A <b>bold</b> name", "'<' or '>'"),
    ("two  blanks", "stray blanks"),
    ("a line\nbreak", "line break"),
    ("Philadelphia City Hall", "may not carry"),
    ("", "empty"),
    (None, "empty"),
])
def test_what_a_text_may_not_hold(text, fault):
    faults = pl.text_faults(text, ("city hall",), "t")
    assert (faults == []) if fault is None else any(fault in f for f in faults), faults


def test_another_word_must_be_plain_lower_case_and_no_street():
    place = {"id": "a-b", "name": "A B", "kind": "Park", "group": "park"}
    f = pl.word_faults([{**place, "also": ["town hall"]}], generic={"town", "hall"}, streets={"state street"})
    assert not any(f.values())
    f = pl.word_faults([{**place, "also": ["state st"]}], generic=None, streets={"state street"})
    assert f["also_that_is_a_street_name"] == ["a-b: state st"]
    f = pl.word_faults([{**place, "also": ["Town Hall"]}], generic=None)
    assert f["also_not_lower_case"] == ["a-b: Town Hall"]
    f = pl.word_faults([{**place, "also": ["joe's diner"]}], generic={"town"})
    assert f["also_words_outside_the_generic_list"] == ["a-b: joe's", "a-b: diner"]
    f = pl.word_faults([{**place, "also": ["joe's diner"]}], generic={"town"}, owner_words={"a-b": ["joe's diner"]})
    assert not f["also_words_outside_the_generic_list"]


def test_a_name_and_an_id_are_held_to_their_form():
    f = pl.word_faults([{"id": "Bad Id", "name": "Elm Court Apartments", "kind": " ", "group": "shops"},
                        {"id": "n-1", "name": "1927", "kind": "Park", "group": "park", "line": "x" * 141}])
    assert f["ids_not_lower_case_letters_digits_hyphens"] == ["Bad Id"]
    long = pl.word_faults([{"id": "a" * 81, "name": "A", "kind": "Park", "group": "park"},
                           {"id": "a" * 80, "name": "B", "kind": "Park", "group": "park"}])
    assert long["ids_not_lower_case_letters_digits_hyphens"] == ["a" * 81]            # the page takes 80 characters at most
    assert f["names_with_the_word_apartment"] == ["Bad Id"]
    assert f["kinds_empty"] == ["Bad Id"] and f["groups_unknown"] == ["Bad Id"]
    assert f["names_of_digits_only"] == ["n-1"] and f["lines_too_long"] == ["n-1"]


# ---- the list -----------------------------------------------------------------------------------------------

def _entry(**more):
    return {"id": "x", "name": "X", "kind": "Park", "group": "park", **more}


@pytest.mark.parametrize("doc, said", [
    ({"places": [_entry(roots=["1"], without_px=[[1, 2, 3, 4]])]}, "does not know"),
    ({"places": [_entry(roots=["1"], ground={"file": "f.geojson", "name": "X"})]}, "one of the two"),
    ({"places": [_entry()]}, "one of the two"),
    ({"places": [_entry(roots=["1"]), _entry(roots=["2"])]}, "two entries"),
    ({"places": [_entry(roots=[])]}, "names no scene building"),
    ({"places": [_entry(roots=["1"], without_parts={"2": [0]})]}, "without_parts"),
    ({"places": [_entry(roots=["1"], without_parts={"1": []})]}, "without_parts"),
    ({"places": [_entry(ground={"file": "../f.geojson", "name": "X"})]}, "ground"),
    ({"places": [_entry(roots=["1"], shave=40)]}, "shave"),
    ({"places": [], "boxes": []}, "does not know"),
    ({"places": {}}, "the list of places is"),
])
def test_what_the_list_may_not_hold(tmp_path, doc, said):
    with pytest.raises(pl.Refused, match=said):
        _listing(tmp_path, doc)


def test_the_projects_list_reads_and_holds_no_box_of_px():
    """The list kept in the project: it reads, its ids are its names' own short forms (so a link can
    be told from a name), and it has no key that pins map px (a part that may be a home is left out
    by scene parts, never by a box of px in a file)."""
    text = bp.LIST.read_text()
    listing = pl.read_list(bp.LIST)
    assert len(listing["places"]) >= 20
    assert all(p["id"] == pl.slug(p["name"]) for p in listing["places"])
    assert "without_px" not in text and '"box"' not in text and '"px"' not in text
    words = pl.word_faults([{k: p[k] for k in ("id", "name", "kind", "group", "also")} for p in listing["places"]],
                           bp.forbidden_site_words(), listing["generic_words"])
    assert not any(words.values()), words
    assert all(p["sources"] for p in listing["places"])


def test_the_words_the_pages_may_not_carry_are_the_site_scripts_own():
    spec = importlib.util.spec_from_file_location("build_site", REPO_ROOT / "scripts" / "45_build_site.py")
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    assert bp.forbidden_site_words() == site.FORBIDDEN_IN_PAGES


# ---- the owner's notes ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, said", [
    ('[[place]]\nname = "Town Hall"\ncolour = "red"', "is not known"),
    ('[[place]]\nname = "Town Hall"\nlink = "https://example.org"', "is not supported yet"),
    ('[[place]]\nname = "Nowhere"', "is not on the list"),
    ('[[place]]\nname = "Town Hall"\n[[place]]\nname = "Town Hall"', "two blocks"),
    ('[[place]]\nname = "Town Hall"\nadd = "Town Hall"', "exactly one"),
    ('[[place]]\nname = "Town Hall"\nhide = true\nsay = "x"', "only 'why'"),
    ('[[place]]\nname = "Town Hall"\nhide = false', "must be true"),
    ('[[place]]\nname = "Town Hall"\nnot_a_home = "2027-01"', "has not come yet"),
    ('[[place]]\nname = "Town Hall"\nnot_a_home = "last week"', "must be a month"),
    ('[[place]]\nname = "Town Hall"\nnot_a_home = true', "must be a month"),
    ('[[place]]\nname = "Town Hall"\nsay = "' + "x" * 141 + '"', "over 140"),
    ('[[place]]\nname = "Town Hall"\nsay = "At 12 Olive Street."', "house number"),
    ('[[place]]\nname = "Town Hall"\nshow_as = "City Hall"', "may not carry"),
    ('[[place]]\nname = "Town Hall"\nshow_as = "1927"', "digits only"),
    ('[[place]]\nname = "Town Hall"\nalso_called = ["Hall"]', "not lower case"),
    ('[[place]]\nname = "Town Hall"\nalso_called = []', "list of words"),
    ('[[place]]\nname = "Town Hall"\nat = [9.5, 9.5]', "belongs to a new place"),
    ('[[place]]\nname = "Town Hall"\nalso = [[9, 9]]', "with decimals"),
    ('[[place]]\nadd = "Corner Bank"\nkind = "Landmark"', "needs 'kind' and 'at'"),
    ('[[place]]\nadd = "Town Hall"\nkind = "Landmark"\nat = [9.5, 9.5]', "already has"),
    ('[[place]]\nadd = "Corner Bank"\nkind = "Landmark"\nat = [9.5, 95.0]', "longitude, latitude"),
    ('place = "Town Hall"', "not a list"),
    ('[[places]]\nname = "Town Hall"', "at the top"),
    ('[[place]\nname = ', "not TOML"),
])
def test_what_the_notes_may_not_hold(tmp_path, text, said):
    listing = _listing(tmp_path)
    with pytest.raises(pl.Refused, match=said):
        _notes(tmp_path, text, listing)


def test_a_month_long_past_is_a_warning_not_a_refusal(tmp_path):
    listing = _listing(tmp_path)
    notes = _notes(tmp_path, '[[place]]\nname = "Town Hall"\nchecked = "2025-01"', listing)
    assert len(notes["warnings"]) == 1 and "look again" in notes["warnings"][0]
    assert _notes(tmp_path, '[[place]]\nname = "Town Hall"\nchecked = "2025-06"', listing)["warnings"] == []


def test_a_notes_file_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(pl.Refused, match="cannot be read"):
        pl.read_notes(tmp_path / "none.toml", set())


# ---- which buildings a source calls a home --------------------------------------------------------------------------

@pytest.mark.parametrize("ev, sources", [
    ({}, []),
    ({"landuse": {"cat": "Residential", "sub": "Residential: Multifamily", "mixed": False}}, ["landuse"]),
    ({"landuse": {"cat": "Commercial", "sub": "Commercial: General", "mixed": True}}, ["landuse"]),
    ({"landuse": {"cat": "Commercial", "sub": "Parking - Residential: Multifamily", "mixed": False}}, ["landuse"]),
    ({"landuse": {"cat": "Institutional", "sub": "Institutional: Religious", "mixed": False}}, []),
    ({"nsi": [{"occ": "REL1", "stories": 2}, {"occ": "RES3A-1", "stories": 2}]}, ["nsi"]),
    ({"nsi": [{"occ": "RES4", "stories": 3}, {"occ": "COM4", "stories": 3}]}, []),
    ({"usa": {"cls": "Residential", "prim": "Multi - Family Dwelling"}}, ["usa"]),
    ({"usa": {"cls": "Residential", "prim": "Unclassified"}}, ["usa"]),
    ({"usa": {"cls": "Assembly", "prim": "Religious"}}, []),
    ({"osm": {"building": "apartments"}}, ["osm"]),
    ({"osm": {"building": "church", "amenity": "place_of_worship"}}, []),
    ({"landuse": {"cat": "", "sub": "Mixed-Use", "mixed": False}, "osm": {"building": "house"}}, ["landuse", "osm"]),
])
def test_what_makes_a_source_call_a_building_a_home(ev, sources):
    assert pl.home_signal(ev) == sources


def _layers(tmp_path, nsi=True, logged=None):
    """A folder of raw layers for two buildings of Media's own frame, with its download log: an inventory
    point of a dwelling in the first, land of shops under the second, and OpenStreetMap's word (through the
    footprints file) that the second is a house."""
    from pixelmedia.projection import load_config, local_frame

    cfg = load_config("media_borough")
    frame = local_frame(cfg)

    def ring(e0, n0, e1, n1):
        pts = [(e0, n0), (e1, n0), (e1, n1), (e0, n1), (e0, n0)]
        return [[float(v) for v in frame.to_wgs84(e, n)] for e, n in pts]

    def poly(props, *box):
        return {"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [ring(*box)]}}

    raw = tmp_path / "raw"
    raw.mkdir()
    layers = {
        "landuse.geojson": {"features": [poly({"lu23catn": "Commercial", "lu23subn": "Commercial: General", "mixeduse": "N"}, 90, -10, 130, 30)]},
        "nsi.geojson": {"features": [{"type": "Feature", "properties": {"occtype": "RES1-1SNB", "num_story": 2},
                                      "geometry": {"type": "Point", "coordinates": [float(v) for v in frame.to_wgs84(10, 10)]}}] if nsi else []},
        "structures_usa.geojson": {"features": [poly({"OCC_CLS": "Commercial", "PRIM_OCC": "Retail Trade"}, 500, 500, 520, 520)]},
        "buildings_osm.json": {"elements": [{"type": "way", "id": 7, "tags": {"building": "yes"}}]},
    }
    for name, body in layers.items():
        (raw / f"media_borough_{name}").write_text(json.dumps(body))
    counts = {f"media_borough_{name}": {"feature_count": len(body.get("features", body.get("elements")))} for name, body in layers.items()}
    counts.update(logged or {})
    (raw / "MANIFEST.json").write_text(json.dumps(counts))
    buildings = tmp_path / "buildings.geojson"
    buildings.write_text(json.dumps({"features": [poly({"objectid": "100"}, 0, 0, 20, 20),
                                                  poly({"objectid": "200", "osm_building": "house"}, 100, 0, 120, 20)]}))
    parts = [{"id": "100-0", "h": 8.0, "polys": [_box(0, 0, 20, 20)]}, {"id": "200-0", "h": 8.0, "polys": [_box(100, 0, 120, 20)]},
             {"id": "s300-0", "h": 8.0, "polys": [_box(200, 0, 220, 20)]}]
    return cfg, raw, buildings, parts


def test_the_lock_reads_what_each_source_says_of_every_building(tmp_path):
    cfg, raw, buildings, parts = _layers(tmp_path)
    homes, ids = pl.home_sources(parts, cfg, raw, buildings)
    assert homes == {"100": ["nsi"], "200": ["osm"], "s300": []} and ids == {"100", "200"}


def test_the_lock_refuses_a_layer_that_is_missing_empty_or_of_another_size(tmp_path):
    cfg, raw, buildings, parts = _layers(tmp_path, nsi=False)                  # the file is there and holds nothing
    with pytest.raises(pl.Refused, match=r"media_borough_nsi\.geojson holds 0 records"):
        pl.home_sources(parts, cfg, raw, buildings)
    (tmp_path / "b").mkdir()
    cfg, raw, buildings, parts = _layers(tmp_path / "b", logged={"media_borough_landuse.geojson": {"feature_count": 704}})
    with pytest.raises(pl.Refused, match=r"media_borough_landuse\.geojson holds 1 records and the download log says 704"):
        pl.home_sources(parts, cfg, raw, buildings)
    (raw / "MANIFEST.json").unlink()
    with pytest.raises(pl.Refused, match="the download log .* cannot be read"):
        pl.home_sources(parts, cfg, raw, buildings)
    (tmp_path / "c").mkdir()
    cfg, raw, buildings, parts = _layers(tmp_path / "c")
    (raw / "media_borough_structures_usa.geojson").unlink()
    with pytest.raises(pl.Refused, match=r"structures_usa\.geojson cannot be read"):
        pl.home_sources(parts, cfg, raw, buildings)
    buildings.unlink()
    (raw / "media_borough_structures_usa.geojson").write_text(json.dumps({"features": [{}]}))
    with pytest.raises(pl.Refused, match="the homes lock needs the area's footprints"):
        pl.home_sources(parts, cfg, raw, buildings)


# ---- a whole build, on the small town ---------------------------------------------------------------------------------

def test_a_build_answers_on_the_listed_place_and_nowhere_else(tmp_path):
    inp, listing = _inputs(), _listing(tmp_path)
    res = pl.build(inp, listing, None, ("city hall",))
    doc = json.loads(res["data"])
    assert list(doc) == list(pl.TOP_KEYS) and (doc["map_version"], doc["width"], doc["height"]) == ("t1", W, H)
    assert [q["id"] for q in doc["places"]] == ["town-hall", "green-park"]            # buildings first
    assert res["held_back"] == ["Old Mill House"] and res["needs_word"] == {"old-mill-house": ["nsi"]}
    idmap, _, _, _ = pl.building_ids(PARTS, VIEW)
    hall, park = _px(doc, "town-hall"), _px(doc, "green-park")
    assert hall.any() and not (hall & (idmap != 1)).any()                             # on the hall and nothing else
    assert not hall[97, 60] and hall[70, 60]                                          # the tree before it is cut out
    assert park.any() and not (park & pl.dilate(idmap > 0, pl.KEEP_OFF)).any()        # 2 px off every building
    assert (idmap[151] == 3).any() and not (idmap[152:] == 3).any()                   # (the house ends on row 151 ...
    assert park[156, 170] and not park[152:156, 150:190].any()                        # ... and the park begins on 156)
    assert not (park & hall).any()
    q = doc["places"][0]
    assert q["cell"] == 1 and "outline" not in q and q["also"] == ["town hall"] and "line" not in q
    assert q["box"][0] <= q["at"][0] <= q["box"][2] and q["at"][1] == q["box"][1]
    g = doc["places"][1]
    assert g["cell"] == pl.GROUND_CELL and g["outline"] is False and park[g["at"][1], g["at"][0]]
    assert all(v % pl.GROUND_CELL == 0 for v in g["box"])
    assert pl.failed(res["report"]["checks"]) == {}
    # nothing about the house that is held back, or about any home, is in the file
    text = res["data"].decode()
    assert "Old Mill" not in text and "home" not in text.lower() and "300" not in text
    assert pl.build(_inputs(), _listing(tmp_path), None, ("city hall",))["data"] == res["data"]


def test_a_tree_the_drawing_left_out_cuts_nothing(tmp_path):
    doc = json.loads(pl.build(_inputs(crown_drawn=False), _listing(tmp_path))["data"])
    assert _px(doc, "town-hall")[97, 60]


def test_a_building_a_source_calls_a_home_answers_only_on_the_owners_dated_word(tmp_path):
    listing = _listing(tmp_path)
    notes = _notes(tmp_path, '[[place]]\nname = "Old Mill House"\nnot_a_home = "2026-11"', listing)
    res = pl.build(_inputs(), listing, notes)
    assert res["held_back"] == [] and "old-mill-house" in [q["id"] for q in res["built"]]
    assert res["report"]["signed_not_a_home"] == {"old-mill-house": "2026-11"}
    # the word is asked of every source: with none left the place answers without it
    assert pl.build(_inputs(homes={"100": [], "200": [], "300": []}), _listing(tmp_path))["held_back"] == []
    # ... and a building of which nothing is known is not passed
    with pytest.raises(pl.Refused, match="nothing is known"):
        pl.build(_inputs(homes={"100": [], "200": []}), _listing(tmp_path))


def test_the_lock_asks_every_building_of_a_place(tmp_path):
    # a place on two buildings, of which a source calls the second a home
    doc = json.loads(json.dumps(LIST))
    doc["places"] = [{**doc["places"][0], "roots": ["100", "300"]}, doc["places"][2]]
    res = pl.build(_inputs(), _listing(tmp_path, doc))
    assert res["held_back"] == ["Town Hall"] and res["needs_word"] == {"town-hall": ["nsi"]}
    # ... and a building the notes join to a place by a point is asked like the listed ones
    listing = _listing(tmp_path, {**LIST, "places": [LIST["places"][0], LIST["places"][2]]})
    notes = _notes(tmp_path, '[[place]]\nname = "Town Hall"\nalso = [[17.0, 14.2]]\n', listing)
    res = pl.build(_inputs(), listing, notes)
    assert res["held_back"] == ["Town Hall"]
    assert listing["places"][0]["roots"] == ["100"]                    # a build never changes the list it was given
    notes = _notes(tmp_path, '[[place]]\nname = "Town Hall"\nalso = [[17.0, 14.2]]\nnot_a_home = "2026-11"\n', listing)
    res = pl.build(_inputs(), listing, notes)
    assert res["held_back"] == [] and res["report"]["buildings_joined_by_the_notes"] == {"Town Hall": 1}
    assert res["report"]["buildings_of_each_signed_place"] == {"town-hall": 2}
    assert listing["places"][0]["roots"] == ["100"]


def test_a_listed_building_must_be_in_the_footprints_the_lock_reads(tmp_path):
    inp = _inputs()
    inp.footprints = frozenset({"200", "300"})
    with pytest.raises(pl.Refused, match="is not in the area's footprints file"):
        pl.build(inp, _listing(tmp_path))
    inp.footprints = frozenset({"100", "200", "300"})
    assert pl.build(inp, _listing(tmp_path))["held_back"] == ["Old Mill House"]


# The hall with a low annex joined to its west side, as one scene building of two parts
ANNEX = [{"id": "100-0", "h": 20.0, "polys": [_box(40, 200, 80, 240)]}, {"id": "100-1", "h": 6.0, "polys": [_box(15, 200, 40, 240)]}]


def test_a_part_taken_out_stays_out_and_the_checks_see_it_when_it_does_not(tmp_path):
    def town(without):
        inp = _inputs()
        inp.parts = ANNEX + PARTS[1:]
        idmap, _, number, part = pl.building_ids(inp.parts, VIEW)
        inp.mask = idmap > 0
        doc = json.loads(json.dumps(LIST))
        doc["places"][0].update(without_parts={"100": [1]} if without else {})
        return inp, pl.build(inp, _listing(tmp_path, doc)), {"idmap": idmap, "cells": inp.cells, "number": number, "part": part}

    inp, cut, arrays = town(True)
    annex = arrays["part"] == 2                                        # the part seen, as a 1-based index into the parts
    hall = _px(json.loads(cut["data"]), "town-hall")
    assert annex.sum() > 400 and not (hall & annex).any() and hall[70, 60]
    assert cut["report"]["checks"]["px_of_a_place_on_a_part_taken_out_of_it"] == 0
    # the same building listed whole answers on the annex too; held to the parts that were to stay out, the checks say so
    _, whole, _ = town(False)
    assert (_px(json.loads(whole["data"]), "town-hall") & annex).sum() > 400
    roots = {"town-hall": ["100"], "green-park": []}
    locks = pl.check_file(whole["data"], roots, arrays, inp.mask, without={"town-hall": [2]})
    assert pl.failed(locks) == {"px_of_a_place_on_a_part_taken_out_of_it": locks["px_of_a_place_on_a_part_taken_out_of_it"]}
    assert locks["px_of_a_place_on_a_part_taken_out_of_it"] > 400
    with pytest.raises(pl.Refused, match="has no part 100-7 to leave out"):
        doc = json.loads(json.dumps(LIST))
        doc["places"][0]["without_parts"] = {"100": [7]}
        pl.build(inp, _listing(tmp_path, doc))


def test_the_checks_see_a_ground_that_comes_too_near_a_building(tmp_path):
    inp, listing = _inputs(), _listing(tmp_path)
    res = pl.build(inp, listing)
    doc = json.loads(res["data"])
    park = next(q for q in doc["places"] if q["id"] == "green-park")
    park["box"][1] -= 4                                                # the park moved up by one row of its grid
    park["box"][3] -= 4
    idmap, _, number, _ = pl.building_ids(PARTS, VIEW)
    locks = pl.check_file(json.dumps(doc).encode(), {"town-hall": ["100"], "green-park": []},
                          {"idmap": idmap, "cells": inp.cells, "number": number}, inp.mask)
    assert locks["px_of_a_ground_within_2_px_of_a_building"] > 0 and locks["px_of_a_ground_on_any_building_of_the_id_map"] == 0
    assert "px_of_a_ground_within_2_px_of_a_building" in pl.failed(locks)


def test_the_notes_rename_hide_add_and_say(tmp_path):
    listing = _listing(tmp_path)
    notes = _notes(tmp_path, '[[place]]\nname = "Town Hall"\nshow_as = "Borough Hall"\nsay = "Built in 1900."\n'
                             'also_called = ["the big house"]\n\n[[place]]\nname = "Green Park"\nhide = true\n\n'
                             '[[place]]\nadd = "Corner Bank"\nkind = "Landmark"\nat = [9.5, 9.5]\n', listing)
    res = pl.build(_inputs(), listing, notes)
    doc = json.loads(res["data"])
    by_id = {q["id"]: q for q in doc["places"]}
    assert set(by_id) == {"town-hall", "corner-bank"} and res["hidden"] == ["Green Park"]
    assert by_id["town-hall"]["name"] == "Borough Hall" and by_id["town-hall"]["line"] == "Built in 1900."
    assert by_id["town-hall"]["also"] == ["town hall", "the big house"]              # the owner's words need not be generic
    assert res["report"]["added_by_the_notes"] == {"Corner Bank": 1}                  # said in the report: no source spoke for it
    idmap, _, _, _ = pl.building_ids(PARTS, VIEW)
    assert not (_px(doc, "corner-bank") & (idmap != 2)).any()                         # the point lay on the neighbour


def test_a_point_of_the_notes_must_lie_on_a_building(tmp_path):
    listing = _listing(tmp_path)
    notes = _notes(tmp_path, '[[place]]\nadd = "Empty Lot"\nkind = "Landmark"\nat = [13.0, 5.0]\n', listing)
    with pytest.raises(pl.Refused, match="lies on no drawn building"):
        pl.build(_inputs(), listing, notes)


def test_two_places_on_one_building_are_refused(tmp_path):
    doc = json.loads(json.dumps(LIST))
    doc["places"].append({"id": "hall-annex", "name": "Hall Annex", "kind": "Landmark", "group": "civic", "roots": ["100"]})
    with pytest.raises(pl.Refused, match="two places on one building"):
        pl.build(_inputs(), _listing(tmp_path, doc))


def test_a_building_that_is_not_in_the_scene_is_refused(tmp_path):
    doc = json.loads(json.dumps(LIST))
    doc["places"][0]["roots"] = ["999"]
    with pytest.raises(pl.Refused, match="is not in the scene"):
        pl.build(_inputs(), _listing(tmp_path, doc))


def test_a_scene_that_does_not_fit_the_published_mask_is_refused(tmp_path):
    inp = _inputs()
    inp.mask = np.roll(inp.mask, 25, axis=1)
    with pytest.raises(pl.Refused, match="does not fit"):
        pl.build(inp, _listing(tmp_path))


def test_px_past_drawn_ground_do_not_answer(tmp_path):
    cells = np.ones((H, W), bool)
    cells[:, :60] = False                                     # the hall's west half is not drawn
    inp = _inputs(cells=cells)
    doc = json.loads(pl.build(inp, _listing(tmp_path))["data"])
    assert not (_px(doc, "town-hall") | _px(doc, "green-park"))[:, :60].any()


def test_the_checks_see_a_px_on_a_building_that_is_not_listed(tmp_path):
    inp, listing = _inputs(), _listing(tmp_path)
    res = pl.build(inp, listing)
    doc = json.loads(res["data"])
    doc["places"][0]["box"][0] += 35                          # the hall's px moved onto its neighbour
    doc["places"][0]["box"][2] += 35
    idmap, _, number, _ = pl.building_ids(PARTS, VIEW)
    arrays = {"idmap": idmap, "cells": inp.cells, "number": number}
    locks = pl.check_file(json.dumps(doc).encode(), {"town-hall": ["100"], "green-park": []}, arrays, inp.mask)
    bad = pl.failed(locks)
    assert bad["px_of_a_building_place_on_a_building_not_listed_for_it"] > 0
    assert bad["px_of_any_place_on_a_building_that_is_no_listed_place"] > 0
    doc = json.loads(res["data"])
    doc["places"][0]["phone"] = "x"
    doc["owner"] = "y"
    locks = pl.check_words(doc)
    assert locks["place_keys_outside_the_contract"] == ["phone"] and locks["top_level_keys_outside_the_contract"] == ["owner"]


def test_the_owners_list_names_what_answers_and_what_is_held_back(tmp_path):
    listing = _listing(tmp_path)
    text = pl.owner_list(pl.build(_inputs(), listing), listing)
    assert "**Town Hall**" in text and "**Green Park**" in text
    assert "Held back until you say nobody lives there" in text and "**Old Mill House** (Historic house)" in text
    assert ".json" not in text and "300" not in text


# ---- the real cut, where it is on disk ---------------------------------------------------------------------------------------

_HAVE_CUT = (all((REPO_ROOT / "output" / "media" / p).exists() for p in
                 ("tiles/v1/map.json", "frozen_src/v1/FROZEN_SRC.json", "overlays/v1/occlusion.json"))
             and all((REPO_ROOT / "data" / "raw" / f"media_borough_{n}").exists() for n in
                     ("landuse.geojson", "nsi.geojson", "structures_usa.geojson", "buildings_osm.json",
                      "streets.geojson", "parks.geojson", "parks_osm.geojson")))
needs_cut = pytest.mark.skipif(not _HAVE_CUT, reason="map version v1, its frozen scene or the borough's data are not on this machine")


@needs_cut
def test_the_real_cut_builds_and_holds_back_every_listed_building_a_source_calls_a_home(tmp_path):
    listing = pl.read_list(bp.LIST)
    forbidden = bp.forbidden_site_words()
    inp = pl.load_inputs("v1")
    files = sorted({p["ground"]["file"] for p in listing["places"] if p["ground"]})
    res = pl.build(inp, listing, None, forbidden, files)
    assert pl.failed(res["report"]["checks"]) == {}
    assert res["report"]["fit_of_the_id_map"]["overlap_both_over_either"] >= pl.MIN_FIT
    # without the owner's notes no listed building that a source calls a home answers ...
    answering = {q["id"] for q in res["built"]}
    assert res["needs_word"] and not (answering & set(res["needs_word"]))
    assert len(res["held_back"]) == len(res["needs_word"])
    # ... and every name in the file stands in the list kept by hand
    assert {q["name"] for q in res["built"]} <= {p["name"] for p in listing["places"]}
    assert len(res["built"]) + len(res["held_back"]) == len(listing["places"])
    # ... for the cut it was asked for, and with no sentence that the owner did not write
    doc = json.loads(res["data"])
    assert doc["map_version"] == "v1" and not any("line" in q for q in doc["places"])
