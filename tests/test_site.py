"""scripts/45_build_site.py: the folder that is uploaded as the site, and its check;
and scripts/34_site_images.py, which cuts the site's images from the published cut.

Everything is made here, in temporary folders, as the viewer's tests make their
site (tests/viewer_site.py): a made-up map on Media's frame lattice cut as the
finished version, its vehicle files (the viewer tests' write_layers), a freeze
manifest written by the freeze tool's own hash, a copy of viewer/ that names
that version among the cuts with vehicle files, and a stand-in for the host's
function. Nothing is uploaded and nothing leaves the machine: the script itself
only writes a folder, and the one browser test runs against 127.0.0.1.

Three kinds of test: what is refused before anything is written (one planted
cause each), what the check finds in a folder (one planted fault each, in the
sources and in an assembled folder), and what an assembled site holds and asks
for (the fixed list, the tags from --site-url, the host's files, the images,
and the pages in a browser).
"""

import hashlib
import importlib.util
import io
import json
import re
import shutil
import struct
import time
import tomllib
import urllib.parse
import urllib.robotparser
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import test_viewer as tv
import viewer_site as vs
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT

VIEWER = REPO_ROOT / "viewer"
SITE = "https://map.example.org"
RUN = "the_run_that_drew_it"


def _script(name):
    spec = importlib.util.spec_from_file_location(name[3:-3], REPO_ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _script("45_build_site.py")
images = _script("34_site_images.py")
freeze = _script("26_freeze_map.py")

AREA, VERSION = tv.DEFAULT_AREA, tv.DEFAULT_VERSION
LIVE = ["/output/live/vehicles.json", "/output/live/weather.json"]
# The host's function, as a stand-in: the script copies it byte for byte and never reads its code
FUNCTION = "export default { async fetch(request, env) { return env.ASSETS.fetch(request); } };\n"
ROUTES = json.dumps({"version": 1, "include": LIVE, "exclude": []}) + "\n"
CUTS_LINE = re.compile(r"^const TRANSIT_CUTS = new Map\(\[.*\]\);$", re.M)
# robots.txt, the same with and without --index: the two live addresses are closed to robots, and nothing else
ROBOTS_TXT = "User-agent: *\nDisallow: /output/live/vehicles.json\nDisallow: /output/live/weather.json\n"
# What stands in front of every command of the upload tool that the script prints
QUIET = "WRANGLER_SEND_METRICS=false npx wrangler "


def freeze_now(root, version=VERSION):
    """FROZEN_<version>.json as scripts/26_freeze_map.py writes it, by its own hash of the folder."""
    digest, counts = freeze.tree_digest(root / "output" / AREA / "tiles" / version)
    (root / "output" / AREA / f"FROZEN_{version}.json").write_text(json.dumps(
        {"map": f"output/{AREA}/tiles/{version}/", "tree_sha256": digest, "files": counts["files"], "drawing_run": RUN}) + "\n")


def rewrite(path, change):
    """A JSON file with `change(its content)` applied."""
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data, indent=2) + "\n")


def stamp_layers(root):
    """The stamps scripts 35 and 36 write into routes.json and occlusion.json (round VR2), put into the
    made-up descriptions of the viewer tests' write_layers, which carry none: of the route files and of
    the mask tiles as they lie beside each, by the build's own function. Without them a site is not
    assembled. Returns {"route files": the stamp, "mask tiles": the stamp}."""
    transit, overlay = root / "output" / AREA / "transit" / tv.GTFS, root / "output" / AREA / "overlays" / VERSION
    found = {"route files": tr.stamp({f"routes/{f.name}": f for f in (transit / "routes").glob("*.json")}),
             "mask tiles": tr.stamp({f.relative_to(overlay).as_posix(): f for f in (overlay / "occlusion_files").rglob("*.png")})}
    rewrite(transit / "routes.json", lambda d: d.update(stamp=found["route files"]))
    rewrite(overlay / "occlusion.json", lambda d: d.update(stamp=found["mask tiles"]))
    return found


def record_places(p, **checks):
    """The record scripts/36b_build_places.py writes beside its file (places_build.json): the sha256 of the
    file, of the list and of the notes as they are now, and that every check held (or, with `checks`, not)."""
    import hashlib

    p.places.with_name("places_build.json").write_text(json.dumps({
        "places_json": {"sha256": hashlib.sha256(p.places.read_bytes()).hexdigest()},
        "inputs": {"list_sha256": hashlib.sha256((p.folder / "places_list.json").read_bytes()).hexdigest(), "notes_sha256": None},
        "checks": {"px_on_which_two_places_answer": 0, "px_of_any_place_past_drawn_ground": 0, **checks}}))


def _places(p, change):
    """A places file changed AND built anew, as its record says: what the site script's own reading must find."""
    rewrite(p.places, change)
    record_places(p)


def make_project(folder):
    """What a project holds when a site is put together, in `folder`: root/output/ with the finished cut
    (frozen), its masks, the routes and sprites, and, as on a machine where the feed has run, a live file
    that must never be taken; viewer/, the repository's with the cut named for vehicles; worker/."""
    root = folder / "root"
    vs.write_map(root, VERSION, name=AREA, stage="water", preview=False, label="Media Borough, Pennsylvania",
                 description="AI-generated illustration, drawn by an image model from a 3D render of open data.",
                 note=None, overlap=0, source=f"{RUN}/water")
    tiles = root / "output" / AREA / "tiles" / VERSION
    # The test map is cut by libvips directly, which leaves its own note of the run; the tile builder removes it
    (tiles / "map_files" / "vips-properties.xml").unlink()
    # The viewer tests' helper makes a building mask for the cut it is given: here the one finished cut, by
    # its name (the helper takes one name, as it always did, or a list of names)
    tv.write_layers(root, VERSION)
    assert (root / "output" / AREA / "overlays" / VERSION / "occlusion.json").is_file(), \
        "tests/test_viewer.py write_layers(root, cuts) wrote no building mask for the cut it was given"
    stamp_layers(root)
    freeze_now(root)
    # The cut's places (the viewer tests' made-up ones), and the list kept by hand that names them: the
    # project's own list (config/media_places.json) names the real town's, which this map does not have
    places = vs.write_places(root, VERSION, name=AREA)
    (folder / "places_list.json").write_text(json.dumps({"places": [
        {"id": q["id"], "name": q["name"], "kind": q["kind"], "group": q["group"],
         **({"roots": ["1"]} if q["cell"] == 1 else {"ground": {"file": "parks.geojson", "name": q["name"]}})}
        for q in places["places"]]}))
    record_places(SimpleNamespace(folder=folder, places=root / "output" / AREA / "places" / VERSION / "places.json"))
    shutil.copytree(VIEWER, folder / "viewer")
    js = folder / "viewer" / "viewer.js"
    text, n = CUTS_LINE.subn(f'const TRANSIT_CUTS = new Map([["{VERSION}", {{ trees: false }}]]);', js.read_text())
    assert n == 1
    js.write_text(text)
    (folder / "worker").mkdir()
    (folder / "worker" / "site-live.js").write_text(FUNCTION)
    (folder / "worker" / "site-routes.json").write_text(ROUTES)
    return SimpleNamespace(folder=folder, root=root, viewer=folder / "viewer", worker=folder / "worker", tiles=tiles,
                           overlay=root / "output" / AREA / "overlays" / VERSION, transit=root / "output" / AREA / "transit",
                           places=root / "output" / AREA / "places" / VERSION / "places.json")


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """The project as it should be. Tests read it; one that plants something takes a copy (planted)."""
    return make_project(tmp_path_factory.mktemp("site_project"))


@pytest.fixture
def planted(project, tmp_path):
    """A copy of the project for one test to plant a fault in."""
    shutil.copytree(project.folder, tmp_path / "project")
    f = tmp_path / "project"
    return SimpleNamespace(folder=f, root=f / "root", viewer=f / "viewer", worker=f / "worker",
                           tiles=f / "root" / "output" / AREA / "tiles" / VERSION,
                           overlay=f / "root" / "output" / AREA / "overlays" / VERSION,
                           transit=f / "root" / "output" / AREA / "transit",
                           places=f / "root" / "output" / AREA / "places" / VERSION / "places.json")


def run(p, out, *, version=VERSION, site=SITE, check=False, extra=()):
    """The script as the command line runs it. Returns the report it wrote beside the folder; SystemExit
    where it refuses or the check finds something."""
    build.main(["--version", version, "--site-url", site, "--check" if check else "--out", str(out),
                "--root", str(p.root), "--viewer", str(p.viewer), "--worker", str(p.worker),
                "--places-list", str(p.folder / "places_list.json"), "--places-notes", str(p.folder / "no_notes.toml"), *extra])
    return json.loads(out.with_name(out.name + ".check.json").read_text())


def report_of(out):
    return json.loads(out.with_name(out.name + ".check.json").read_text())


def files_in(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


@pytest.fixture(scope="module")
def assembled(project, tmp_path_factory):
    """The project's site, assembled once: the folder and the report."""
    out = tmp_path_factory.mktemp("site_out") / "site"
    return SimpleNamespace(out=out, report=run(project, out), project=project)


@pytest.fixture
def site_copy(assembled, tmp_path):
    """A copy of the assembled folder for one test to plant a fault in, to be checked with --check."""
    shutil.copytree(assembled.out, tmp_path / "site")
    return tmp_path / "site"


# --- what an assembled site holds ---------------------------------------------------------------------

def test_the_site_is_the_fixed_list_and_nothing_else(assembled, project):
    out, report = assembled.out, assembled.report
    assert report["ok"] is True and report["findings"] == []
    meta = json.loads((project.tiles / "map.json").read_text())
    tiles = [f"output/{AREA}/tiles/{VERSION}/{f}" for f in ["map.dzi", "map.json"]
             + [f"map_files/{p.parent.name}/{p.name}" for p in project.tiles.glob("map_files/*/*.webp")]]
    masks = [f"output/{AREA}/overlays/{VERSION}/{f}" for f in ["occlusion.json"]
             + [f"occlusion_files/{p.parent.name}/{p.name}" for p in project.overlay.glob("occlusion_files/*/*.png")]]
    transit = [f"output/{AREA}/transit/{f}" for f in ["sprites.json", "sprites.png", f"{tv.GTFS}/routes.json"]
               + [f"{tv.GTFS}/routes/{r}.json" for r in tv.ROUTES]]
    viewer = [f"viewer/{f}" for f in build.VIEWER_FILES + build.SITE_IMAGES]
    places = [f"output/{AREA}/places/{VERSION}/places.json"]
    host = ["_headers", "_redirects", "_routes.json", "_worker.js", "index.html", "404.html", "robots.txt", "LICENSE.txt",
            "favicon.ico"]
    assert files_in(out) == sorted(tiles + masks + transit + places + viewer + host) == report["files"]
    # The places are the project's file byte for byte, and the report says how many there are
    assert (out / places[0]).read_bytes() == project.places.read_bytes()
    assert report["looked_at"]["places"]["places"] == len(json.loads(project.places.read_text())["places"]) == 6
    assert len(tiles) == 228 and len(masks) == 213 and meta["width"] == vs.WIDTH
    # Never: a live file (the project has one), a hidden file, a link, a folder that holds no file of the list
    assert (project.root / "output" / "live" / "weather.json").exists() and not (out / "output" / "live").exists()
    assert not [p for p in out.rglob("*") if p.name.startswith(".") or p.is_symlink()]
    assert sorted(p.name for p in (out / "output").iterdir()) == [AREA]
    assert sorted(p.name for p in (out / "output" / AREA).iterdir()) == ["overlays", "places", "tiles", "transit"]
    # Copies are the sources byte for byte, the function among them; the tiles hash to the frozen manifest
    # by the freeze tool's own method, in the copy
    for rel, source in [("_worker.js", project.worker / "site-live.js"), ("_routes.json", project.worker / "site-routes.json"),
                        ("viewer/LICENSE.txt", project.viewer / "LICENSE.txt"),
                        ("viewer/viewer.js", project.viewer / "viewer.js"),
                        (f"output/{AREA}/tiles/{VERSION}/map.json", project.tiles / "map.json"),
                        (f"output/{AREA}/transit/sprites.png", project.transit / "sprites.png")]:
        assert (out / rel).read_bytes() == source.read_bytes(), rel
    # (The licence text at the root is that copy with its paths written for the root, not its bytes:
    # test_each_licence_text_names_files_of_the_folder_seen_from_where_it_lies)
    assert (out / "LICENSE.txt").read_bytes() != (project.viewer / "LICENSE.txt").read_bytes()
    manifest = json.loads((project.root / "output" / AREA / f"FROZEN_{VERSION}.json").read_text())
    assert freeze.tree_digest(out / "output" / AREA / "tiles" / VERSION)[0] == manifest["tree_sha256"]
    assert report["looked_at"]["tiles"]["tree_sha256 of the copy"] == manifest["tree_sha256"]
    # ... and the masks' and the routes' hashes are written down too (they are not frozen; two reports of
    # one version show whether either was built again in between)
    assert report["looked_at"][f"overlays/{VERSION}"]["tree_sha256 of the copy"] == freeze.tree_digest(out / "output" / AREA / "overlays" / VERSION)[0]
    assert len(report["looked_at"]["transit"]["tree_sha256 of the copy"]) == 64
    # The report lies beside the folder, not in it, and nothing else was left there
    assert sorted(p.name for p in out.parent.iterdir()) == ["site", "site.check.json"]
    # It says which folders the site was put together from, and that none of them is the repository's own
    # (this project is a made-up one): the report of a trial must not read like the report of the real site
    assert report["taken_from"] == {"output": str(project.root / "output"), "viewer": str(project.viewer),
                                    "function": str(project.worker)}
    assert report["not_the_repositorys"] == ["output", "viewer", "function"]
    # The manifest itself (it holds the run's name and, on a real map, the prompt) is not part of a site
    assert not list(out.rglob("FROZEN*")) and RUN not in "".join(p.read_text() for p in out.rglob("*.json") if p.name != "map.json")


def test_the_fixed_list_is_the_viewer_folder():
    # A file added to viewer/ is not published by accident: the script refuses until somebody has put it
    # on the list (test_refusals), and this test says so the day the file is added
    there = sorted(p.relative_to(VIEWER).as_posix() for p in VIEWER.rglob("*") if p.is_file() and not p.name.startswith("."))
    assert there == sorted(build.VIEWER_FILES + build.SITE_IMAGES)
    assert len(set(build.VIEWER_FILES)) == len(build.VIEWER_FILES) and not set(build.VIEWER_FILES) & set(build.SITE_IMAGES)
    assert set(images.NAMES) == set(build.SITE_IMAGES)


def named_paths(text):
    """The paths a licence text names, by a reading of this file's own (not the script's pattern): every
    word, the brackets around it and a colon, comma or full stop after it taken off, that ends as a file
    of a site does and is no address on another host."""
    words = [w.strip("()[]<>\"'`").rstrip(":;,.") for w in text.split()]
    return [w for w in words if re.search(r"\.(?:html|js|css|json|txt|md|xml|svg|dzi|webp|png|jpe?g|ico|gif)$", w) and "://" not in w]


def test_each_licence_text_names_files_of_the_folder_seen_from_where_it_lies(assembled, project):
    # The licence text is served twice: beside the pages (the about page links it) and at the root. Its last
    # lines name the vendored viewer library and that library's licence by path. The copy at the root was a
    # byte copy, whose paths are right only beside /viewer/LICENSE.txt; it now names the files from the root
    out = assembled.out
    served, root = (out / "viewer" / "LICENSE.txt").read_text(), (out / "LICENSE.txt").read_text()
    files = set(files_in(out))
    assert served == (project.viewer / "LICENSE.txt").read_text() == (VIEWER / "LICENSE.txt").read_text()
    assert named_paths(served) == ["vendor/openseadragon.min.js", "vendor/LICENSE-openseadragon.txt"]
    assert named_paths(root) == ["viewer/vendor/openseadragon.min.js", "viewer/vendor/LICENSE-openseadragon.txt"]
    for lies_in, text in (("viewer/", served), ("", root)):
        for name in named_paths(text):
            assert lies_in + name in files, f"{lies_in}LICENSE.txt names {name}"
    # Nothing else is changed: line for line the same text, but for the one line that names the paths, and
    # that line is the other copy's with viewer/ in front of each path
    pairs = list(zip(served.splitlines(keepends=True), root.splitlines(keepends=True), strict=True))
    changed = [(a, b) for a, b in pairs if a != b]
    assert len(changed) == 1 and named_paths(changed[0][0]) == named_paths(served)
    assert root.replace("viewer/vendor/", "vendor/") == served and root.count("viewer/vendor/") == 2
    # Both carry what the licence asks to be included in all copies, word for word
    notice = build.licence_notice()
    for text in (served, root):
        assert notice["copyright"] in text and notice["permission"] in text
    # The check read both, and its report says which paths it found in each
    assert assembled.report["looked_at"]["licence texts"] == {"paths they name": {
        "viewer/LICENSE.txt": named_paths(served), "LICENSE.txt": named_paths(root)}}


def test_a_licence_text_that_names_a_file_the_folder_lacks_is_found_in_both_copies(planted, tmp_path):
    # A line more in the licence text, naming a file that is not on the list of what a site is given and one
    # that would lie above viewer/: the check finds each in the copy beside the pages and, by its path from
    # the root, in the copy at the root; words with a slash or a full stop that are no path are let through
    f = planted.viewer / "LICENSE.txt"
    f.write_text(f.read_text() + "- vendor/helpers.js: more code and/or data, v1.2, e.g. under its own licence (../NOTICE.txt),\n"
                                 "  see https://example.org/licences/helpers.txt\n")
    out = tmp_path / "site"
    with pytest.raises(SystemExit, match="NOT OK: the folder was not kept"):
        run(planted, out)
    assert not out.exists()
    assert [x for x in report_of(out)["findings"] if "LICENSE.txt" in x] == [
        "viewer/LICENSE.txt: names vendor/helpers.js, which is no file of the folder seen from where that text lies",
        "viewer/LICENSE.txt: names ../NOTICE.txt, which is no file of the folder seen from where that text lies",
        "LICENSE.txt: names viewer/vendor/helpers.js, which is no file of the folder seen from where that text lies",
        "LICENSE.txt: names NOTICE.txt, which is no file of the folder seen from where that text lies",
    ]


def words_with_a_slash_that_are_no_known_path(text):
    """The words of a licence text that hold a slash and that neither the script's pattern (LICENCE_PATH) nor
    this file's own reading (named_paths) takes for a path, addresses on other hosts left out."""
    words = [w.strip("()[]<>\"'`").rstrip(":;,.") for w in text.split()]
    known = set(build.LICENCE_PATH.findall(text)) & set(named_paths(text))
    return [w for w in words if "/" in w and "://" not in w and w not in known]


def test_every_word_of_the_licence_text_with_a_slash_is_a_path_the_script_knows():
    # A path in a licence text is told by its ending (LICENCE_PATH, and named_paths above). A line that named
    # a file without one of those endings (vendor/NOTICE, vendor/somelib/LICENSE: the usual names of a vendored
    # library's own licence), or one written from the root with a slash in front, would be neither rewritten
    # for the copy at the root nor held to the folder, and the check would say nothing. So the repository's
    # own text is held here: but for "and/or", every word of it with a slash is a path that both readings
    # find. The line that names a file in another way fails here on the day it is written: then teach
    # LICENCE_PATH and named_paths that name, or write the path with a file's ending
    text = (VIEWER / "LICENSE.txt").read_text()
    assert words_with_a_slash_that_are_no_known_path(text) == ["and/or"]
    assert build.LICENCE_PATH.findall(text) == named_paths(text) == ["vendor/openseadragon.min.js", "vendor/LICENSE-openseadragon.txt"]
    # ... and this reading does see such a line (it is the one a reviewer assembled a site with, unseen)
    more = text + "- vendor/NOTICE: a notice (vendor/somelib/LICENSE, and /viewer/vendor/COPYING.TXT)\n"
    assert words_with_a_slash_that_are_no_known_path(more) == ["and/or", "vendor/NOTICE", "vendor/somelib/LICENSE", "/viewer/vendor/COPYING.TXT"]
    assert build.LICENCE_PATH.findall(more) == build.LICENCE_PATH.findall(text), "which is why the check alone would not"


def test_the_root_has_the_sites_own_icon(assembled, project):
    # A browser that shows a file of the site that is no page (the licence text, a JSON file) asks the root for
    # /favicon.ico, and was given the 404 page. The file there is the icon cut from the published version: the
    # bytes viewer/favicon.ico of the ASSEMBLED folder has, never the placeholder the repository keeps in viewer/
    out = assembled.out
    icon = (out / "favicon.ico").read_bytes()
    assert icon == (out / "viewer" / "favicon.ico").read_bytes() == images.images(project.tiles)["favicon.ico"]
    assert icon != (VIEWER / "favicon.ico").read_bytes() and icon != (project.viewer / "favicon.ico").read_bytes()
    assert "favicon.ico" in assembled.report["files"] and build.hidden_data(icon) == []
    with Image.open(out / "favicon.ico") as ico:
        assert ico.format == "ICO" and ico.info["sizes"] == {(16, 16), (32, 32), (48, 48)}


def test_what_the_project_has_and_no_page_asks_for_is_left_out_and_named(planted, tmp_path):
    # Another cut, a preview, an older timetable release, the mask pyramid's description file, a hidden
    # file beside the pages: none is taken, and the report names what lay in the folders it read
    other = planted.root / "output" / AREA / "tiles" / "t9-test"
    shutil.copytree(planted.tiles, other)
    shutil.copytree(planted.tiles, planted.root / "output" / AREA / "tiles" / "r1")
    shutil.copytree(planted.overlay, planted.root / "output" / AREA / "overlays" / "t9-test")
    (planted.overlay / "occlusion.dzi").write_text("<Image/>")
    (planted.transit / "v202501010" / "routes").mkdir(parents=True)
    (planted.transit / "v202501010" / "routes.json").write_text("{}")
    (planted.viewer / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
    (planted.root / "output" / "live" / "vehicles.json").write_text(json.dumps(tv.feed()))
    out = tmp_path / "site"
    report = run(planted, out)
    assert report["ok"] and files_in(out) == report["files"]
    names = " ".join(files_in(out))
    for gone in ("t9-test", "/r1/", "occlusion.dzi", "v202501010", ".DS_Store", "output/live"):
        assert gone not in names, gone
    assert report["left_out"] == ["viewer/.DS_Store (hidden)",
                                  f"output/{AREA}/overlays/{VERSION}/occlusion.dzi (no page asks for it)",
                                  f"output/{AREA}/transit/v202501010/routes.json (no page asks for it)",
                                  # the record of the places' build: read by this script, not part of a site
                                  f"output/{AREA}/places/{VERSION}/places_build.json (no page asks for it)"]


# --- what is refused, before anything is written --------------------------------------------------------

def _edit_map(p, **change):
    rewrite(p.tiles / "map.json", lambda m: m.update(change))
    freeze_now(p.root)                  # so that the freeze is not what refuses


def _not_named(p):
    js = p.viewer / "viewer.js"
    js.write_text(CUTS_LINE.sub('const TRANSIT_CUTS = new Map([["t2-inside", { trees: false }]]);', js.read_text()))


def _ds_store_after_freeze(p):
    (p.tiles / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")


def _ds_store_frozen_in(p):
    (p.tiles / "map_files" / "13" / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
    freeze_now(p.root)


def _vips_note_frozen_in(p):
    (p.tiles / "map_files" / "vips-properties.xml").write_text("<properties/>")
    freeze_now(p.root)


def _tile_missing_frozen_in(p):
    (p.tiles / "map_files" / "13" / "3_3.webp").unlink()
    freeze_now(p.root)


def _tile_changed(p):
    Image.new("RGB", (512, 512), (1, 2, 3)).save(p.tiles / "map_files" / "13" / "3_3.webp", lossless=True)


def _mask_of_another_cut(p):
    rewrite(p.overlay / "occlusion.json", lambda m: m.update(map_version="t2-inside"))


def _mask_of_another_size(p):
    rewrite(p.overlay / "occlusion.json", lambda m: m.update(width=m["width"] // 2))


def _tree_mask(p):
    js = p.viewer / "viewer.js"
    js.write_text(CUTS_LINE.sub(f'const TRANSIT_CUTS = new Map([["{VERSION}", {{ trees: true }}]]);', js.read_text()))


def _live_files_from_elsewhere(p):
    js = p.viewer / "viewer.js"
    text = js.read_text()
    assert text.count('const feed = "../output/live/";') == 1
    js.write_text(text.replace('const feed = "../output/live/";', 'const feed = "https://feed.example.org/live/";'))


def _wildcard_routes(p):
    (p.worker / "site-routes.json").write_text(json.dumps({"version": 1, "include": ["/*"], "exclude": []}))


def _licence_without_notice(p):
    text = (p.viewer / "LICENSE.txt").read_text()
    (p.viewer / "LICENSE.txt").write_text(text.replace("The above copyright notice and this permission notice shall be included", "Notices may be left out"))


def _tags_already(p):
    f = p.viewer / "index.html"
    f.write_text(f.read_text().replace("<title>", '<meta property="og:url" content="https://elsewhere.example/">\n<title>', 1))


REFUSED = {
    "a note on the cut": (lambda p: _edit_map(p, note="test drawing 4", label="Media Borough, Pennsylvania (test drawing 4)"), {}, "carries a note"),
    "a preview by its stage": (lambda p: _edit_map(p, stage="render", preview=True), {}, "is a preview"),
    "a cut that does not say it is finished": (lambda p: _edit_map(p, preview=None), {}, "is a preview"),
    "another version's map.json under this name": (lambda p: _edit_map(p, version="t4-tracks"), {}, "says it is media/t4-tracks"),
    "no build id for the tile addresses": (lambda p: _edit_map(p, build_id=None), {}, "has no build_id"),
    "a map.json without the picture's size": (lambda p: _edit_map(p, width="8192"), {}, "does not give the picture's size"),
    "not frozen": (lambda p: (p.root / "output" / AREA / f"FROZEN_{VERSION}.json").unlink(), {}, "is not frozen"),
    "a tile changed since the freeze": (_tile_changed, {}, "has CHANGED since it was frozen"),
    "map.json edited since the freeze": (lambda p: rewrite(p.tiles / "map.json", lambda m: m.update(built="2027-01-01")), {}, "has CHANGED since it was frozen"),
    "a .DS_Store in the version folder, after the freeze": (_ds_store_after_freeze, {}, r"hidden files in the version's folder: .*tiles/v1/\.DS_Store"),
    "a .DS_Store in the version folder, frozen in": (_ds_store_frozen_in, {}, r"hidden files in the version's folder: .*map_files/13/\.DS_Store"),
    "a file no page asks for in the version folder": (_vips_note_frozen_in, {}, r"not asked for: map_files/vips-properties\.xml"),
    "a tile missing": (_tile_missing_frozen_in, {}, r"missing: map_files/13/3_3\.webp"),
    "the cut is not named for vehicles": (_not_named, {}, "do not name v1 among the cuts with vehicle files"),
    "no masks for the cut": (lambda p: shutil.rmtree(p.overlay), {}, "the building masks of v1 are not built"),
    "the masks of another cut": (_mask_of_another_cut, {}, "is not the mask of this cut"),
    "masks of another size than the map": (_mask_of_another_size, {}, r"is not the mask of this cut: it says version v1, 4096 x 5120 px"),
    "a tree mask, whose files this script does not know": (_tree_mask, {}, "says v1 has a tree mask"),
    "pages that read the live files from elsewhere": (_live_files_from_elsewhere, {}, r"reads the live files from 'https://feed\.example\.org/live/'"),
    "a mask tile missing": (lambda p: (p.overlay / "occlusion_files" / "12" / "0_0.png").unlink(), {}, "lacks 1 mask files"),
    "a route without its file": (lambda p: (p.transit / tv.GTFS / "routes" / "MED.json").unlink(), {}, r"lacks v\d+/routes/MED\.json"),
    "no routes for the timetable release the pages name": (lambda p: shutil.rmtree(p.transit / tv.GTFS), {}, "cannot be read as the routes of timetable release"),
    "a file in viewer/ that is not on the list": (lambda p: (p.viewer / "notes.txt").write_text("to do"), {}, r"not on the list of what a site is given: notes\.txt"),
    "a listed viewer file missing": (lambda p: (p.viewer / "inertia.js").unlink(), {}, r"lacks inertia\.js"),
    "the licence copy without the permission notice": (_licence_without_notice, {}, "does not carry the original's copyright line and the permission notice"),
    "a page that carries link-preview tags already": (_tags_already, {}, "carries such tags already"),
    "the function is missing": (lambda p: (p.worker / "site-live.js").unlink(), {}, "the function that answers the two live addresses"),
    "the function would run for every address": (_wildcard_routes, {}, "every other address must stay a free static file"),
    # The places (scripts/36b_build_places.py): the file the pages name must be there, be this cut's, hold only
    # what its contract names and no text a site may not show, and no name that the list kept by hand lacks
    "no places for a cut whose places the pages name": (lambda p: p.places.unlink(), {}, r"places\.json cannot be read .*build them"),
    "the places of another cut": (lambda p: _places(p, lambda d: d.update(map_version="t4-tracks")), {}, "it is for version 't4-tracks'"),
    "places for a canvas of another size": (lambda p: _places(p, lambda d: d.update(width=4096)), {}, "on a canvas of 4096 x 5120 px"),
    "a place with a key that the contract does not name": (lambda p: _places(p, lambda d: d["places"][0].update(phone="x")), {},
                                                         r"place_keys_outside_the_contract: \['phone'\]"),
    "a place whose name the list kept by hand does not have": (lambda p: _places(p, lambda d: d["places"][0].update(name="Somebody's House")), {},
                                                            r"names that stand neither in the list kept by hand nor in the owner's notes: \[\"Somebody's House\"\]"),
    "an address in a place's sentence": (lambda p: _places(p, lambda d: d["places"][1].update(line="Find it at 12 Olive Street.")), {},
                                         "holds a house number with a street word"),
    "a word the pages may not carry in a place's kind": (lambda p: _places(p, lambda d: d["places"][0].update(kind="City Hall")), {},
                                                         "which the site's pages may not carry"),
    "a place whose px lie past the canvas": (lambda p: _places(p, lambda d: d["places"][0].update(box=[9000, 0, 9160, 120])), {},
                                             "its places cannot be read"),
    "two places on the same px": (lambda p: _places(p, lambda d: d["places"][2].update(box=[3600, 2500, 3660, 2560])), {},
                                  "two places answer on"),
    "a places file that is no list of places": (lambda p: (p.places.write_text("[]"), record_places(p)), {}, "not a file of places"),
    # ... and the file must be the one its build wrote, from the list and the notes as they are now: the build
    # (scripts/36b_build_places.py) is where the px are held to the scene, a hidden place is left out and a
    # building that a data source calls a home is held back
    "places edited since their build": (lambda p: rewrite(p.places, lambda d: d["places"][0].update(kind="Town hall")), {},
                                        r"changed since its build: places\.json itself\. Build the places again"),
    "a list that changed since the places were built": (lambda p: (p.folder / "places_list.json").write_text((p.folder / "places_list.json").read_text() + "\n"), {},
                                                        "changed since its build: the list kept by hand"),
    "notes written since the places were built": (lambda p: (p.folder / "no_notes.toml").write_text('[[place]]\nname = "Edge Park"\nhide = true\n'), {},
                                                  "changed since its build: the owner's notes"),
    "places without the record of their build": (lambda p: p.places.with_name("places_build.json").unlink(), {},
                                                 r"the record of its build, places_build\.json beside it, cannot be read"),
    "places whose record says a check did not hold": (lambda p: record_places(p, px_of_any_place_past_drawn_ground=12), {},
                                                      "the record of its build does not say that every check held"),
    "a version that is not the pages' default": (lambda p: shutil.copytree(p.tiles, p.tiles.with_name("t9")), {"version": "t9"}, "the pages open version v1"),
    "an address that is not https": (lambda p: None, {"site": "http://map.example.org"}, "is not the address of a site"),
    "an address with a path": (lambda p: None, {"site": "https://example.org/map"}, "is not the address of a site"),
    "an address with a port": (lambda p: None, {"site": "https://map.example.org:8443"}, "is not the address of a site"),
    "an address that is no host": (lambda p: None, {"site": "https://localhost"}, "is not the address of a site"),
    "an address with a query": (lambda p: None, {"site": "https://map.example.org/?v=t4-tracks"}, "is not the address of a site"),
    "an address with a fragment": (lambda p: None, {"site": "https://map.example.org/#map"}, "is not the address of a site"),
    "an address with a name in front of the host": (lambda p: None, {"site": "https://somebody" + "@" + "map.example.org"}, "is not the address of a site"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_refusals(planted, tmp_path, case):
    plant, options, why = REFUSED[case]
    plant(planted)
    out = tmp_path / "out" / "site"
    out.parent.mkdir()
    with pytest.raises(SystemExit, match=f"refused: .*{why}"):
        run(planted, out, **options)
    assert list(out.parent.iterdir()) == []            # nothing written: no folder, no half of one, no report


def test_the_project_as_it_is_passes_every_one_of_those(project, tmp_path):
    # ... so each refusal above is the planted cause's and nobody else's
    assert run(project, tmp_path / "site")["ok"] is True


def test_where_the_folder_may_be_made(project, tmp_path):
    # Not in the repository (an upload tool run there finds the project's own files, .env among them), not
    # where a folder is, not beside a .env
    inside = REPO_ROOT / "output" / "site_from_a_test"
    with pytest.raises(SystemExit, match="refused: .*lies in the repository"):
        run(project, inside)
    assert not inside.exists() and not inside.with_name(inside.name + ".check.json").exists()
    with pytest.raises(SystemExit, match="refused: .*lies in the repository"):
        run(project, REPO_ROOT.parent)
    (tmp_path / "there").mkdir()
    (tmp_path / "there" / "kept.txt").write_text("somebody's")
    with pytest.raises(SystemExit, match="refused: .*exists"):
        run(project, tmp_path / "there")
    assert files_in(tmp_path / "there") == ["kept.txt"]
    # ... nor beside any file an upload tool run there would read: secrets, or a configuration of its own
    for i, name in enumerate((".env", ".dev.vars", "wrangler.toml", "wrangler.json", "wrangler.jsonc")):
        beside = tmp_path / f"beside{i}"
        beside.mkdir()
        (beside / name).write_text("NOTHING=1\n")
        with pytest.raises(SystemExit, match=rf"refused: .*holds a {re.escape(name)} file"):
            run(project, beside / "site")
        assert [q.name for q in beside.iterdir()] == [name]
    with pytest.raises(SystemExit):                     # argparse: one of --out and --check
        build.main(["--version", VERSION, "--site-url", SITE])


def test_an_error_on_the_way_leaves_no_half_made_folder(project, tmp_path, monkeypatch):
    # The folder is made under a name that says it is not ready; if the check itself fails (not a
    # finding: an error), that folder is removed too, and there is no report to mistake for a verdict
    def broken(folder, p):
        assert folder.name.startswith("site.assembling-") and (folder / "viewer" / "index.html").is_file()
        raise RuntimeError("the check fell over")

    monkeypatch.setattr(build, "check", broken)
    (tmp_path / "out").mkdir()
    with pytest.raises(RuntimeError, match="fell over"):
        run(project, tmp_path / "out" / "site")
    assert list((tmp_path / "out").iterdir()) == []


# --- what the check finds: faults planted in the sources ---------------------------------------------------

def _author_word():
    """A word of pyproject.toml's authors line, read here and never written here (as tests/test_viewer.py does)."""
    authors = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"].get("authors", [])
    words = [w for a in authors for w in (a.get("email"), a.get("name")) if w]
    return words[0] if words else None


def _png_with(path, **text):
    info = PngInfo()
    for key, value in text.items():
        info.add_text(key, value)
    with Image.open(path) as im:
        im.load()
        im.save(path, pnginfo=info)


def _add_to_json(path, **more):
    rewrite(path, lambda d: d.update(more))


def _note_in_png(path, note):
    """A PNG with a text chunk that holds `note`, put in by hand (after its first chunk)."""
    path.write_bytes(_insert_png_chunk(path.read_bytes(), b"tEXt", b"Source\0" + note.encode()))


def _one_pixel(path):
    """A mask tile with its first pixel turned: other bytes under the same name, and still pixels only."""
    with Image.open(path) as im:
        im.load()
    im.putpixel((0, 0), 0 if im.getpixel((0, 0)) else 1)
    im.save(path)


AT = "@"                     # made-up addresses are put together here, so that this file holds none
IN_SOURCES = {
    "an e-mail address in a script": (lambda p: (p.viewer / "inertia.js").write_text((p.viewer / "inertia.js").read_text() + "// questions to somebody" + AT + "example.org\n"),
                                      r"viewer/inertia\.js: holds an e-mail-like string"),
    "an e-mail address in the function": (lambda p: (p.worker / "site-live.js").write_text(FUNCTION + "// somebody" + AT + "example.org\n"),
                                          r"_worker\.js: holds an e-mail-like string"),
    "a path on another disk in a JSON file": (lambda p: _add_to_json(p.overlay / "occlusion.json", made_from="/Volumes" + "/Work/masks"),
                                              r"occlusion\.json: holds a home path or another local path"),
    "this machine's own folder in a picture": (lambda p: _note_in_png(p.transit / "sprites.png", str(p.root / "sheets" / "sprites.psd")),
                                               r"transit/sprites\.png: holds a path of this machine"),
    "a home path in a picture": (lambda p: _note_in_png(p.overlay / "occlusion_files" / "13" / "7_5.png", "/Users" + "/nobody/Pictures/masks.psd"),
                                 r"occlusion_files/13/7_5\.png: holds a home path"),
    "an e-mail address in a JSON file": (lambda p: _add_to_json(p.transit / tv.GTFS / "routes.json", contact="somebody" + AT + "example.org"),
                                         rf"output/{AREA}/transit/v\d+/routes\.json: holds an e-mail-like string"),
    "a home path in a JSON file": (lambda p: _add_to_json(p.transit / "sprites.json", made_from="/Users/" + "nobody/sheets/sprites.psd"),
                                   r"transit/sprites\.json: holds a home path or another local path"),
    "a scratch path in a JSON file": (lambda p: _add_to_json(p.overlay / "occlusion.json", work="/private/" + "tmp/work/masks"),
                                      r"occlusion\.json: holds a home path or another local path"),
    "a session link in a route file": (lambda p: _add_to_json(p.transit / tv.GTFS / "routes" / "D1.json", made_in="https://claude" + ".ai/code/session_0123456789abcdefghij"),
                                       r"routes/D1\.json: holds a session link"),
    "a text chunk in the sprite sheet": (lambda p: _png_with(p.transit / "sprites.png", Software="a drawing program", Comment="made at home"),
                                         r"transit/sprites\.png: a PNG chunk 'tEXt'"),
    "a text chunk in a mask tile": (lambda p: _png_with(p.overlay / "occlusion_files" / "13" / "7_5.png", Author="somebody"),
                                    r"occlusion_files/13/7_5\.png: a PNG chunk 'tEXt'"),
    "a word the pages may not carry, in a script": (lambda p: (p.viewer / "inertia.js").write_text((p.viewer / "inertia.js").read_text() + "// kept in a bucket\n"),
                                                    r"viewer/inertia\.js: has the word 'bucket'"),
    "the other city's counter in a page": (lambda p: (p.viewer / "index.html").write_text((p.viewer / "index.html").read_text().replace("</body>", '<script data-goatcounter="x"></script>\n</body>')),
                                           r"viewer/index\.html: has the word 'goatcounter'"),
    "how the site is run, on the about page": (lambda p: (p.viewer / "about.html").write_text((p.viewer / "about.html").read_text().replace("<h2>Data sources</h2>", "<p>This site is hosted for free.</p>\n  <h2>Data sources</h2>")),
                                               r"viewer/about\.html: says 'hosted'"),
    "a page that asks for a file the site does not have": (lambda p: (p.viewer / "about.html").write_text((p.viewer / "about.html").read_text().replace('<script type="module" src="about.js">', '<img src="about-hero.webp" alt="">\n<script type="module" src="about.js">')),
                                                           r"/viewer/about-hero\.webp: viewer/about\.html <img src> asks for it, and it is neither a file of the folder nor a live address"),
    "a script that imports a module the site does not have": (lambda p: (p.viewer / "about.js").write_text('import { x } from "./helpers.js";\n' + (p.viewer / "about.js").read_text()),
                                                               r"/viewer/helpers\.js: viewer/about\.js import asks for it"),
    # Round VR2, the stamps: a description's stamp is the hash of the files beside it, or the site is not kept
    "a route file changed after the build": (lambda p: _add_to_json(p.transit / tv.GTFS / "routes" / "MED.json", moved="4 px north"),
                                             rf"output/{AREA}/transit/v\d+/routes\.json: carries the stamp [0-9a-f]{{16}}, and the 3 route files beside it hash to "
                                             r"[0-9a-f]{16}: a file was changed or put there after the build\..* for up to an hour, or draws with files of two builds"),
    "a mask tile changed after the build": (lambda p: _one_pixel(p.overlay / "occlusion_files" / "12" / "3_2.png"),
                                            rf"output/{AREA}/overlays/{VERSION}/occlusion\.json: carries the stamp [0-9a-f]{{16}}, and the 212 mask tiles beside it hash to "
                                            r"[0-9a-f]{16}: .* for up to a day"),
    "route files built before the build wrote a stamp": (lambda p: rewrite(p.transit / tv.GTFS / "routes.json", lambda d: d.pop("stamp")),
                                                         r"routes\.json: carries no stamp of its route files: .* for up to an hour\. Build them again \(scripts/35_build_transit\.py\)"),
    "masks built before the build wrote a stamp": (lambda p: rewrite(p.overlay / "occlusion.json", lambda d: d.pop("stamp")),
                                                   r"occlusion\.json: carries no stamp of its mask tiles: .* for up to a day\. Build them again \(scripts/36_build_occlusion\.py\)"),
    "a stamp that is no word the build writes": (lambda p: _add_to_json(p.overlay / "occlusion.json", stamp="1&x=<b>"),
                                                 r"occlusion\.json: its stamp is not what the build writes \(16 hex digits\), and the page does not take it for a stamp at all "
                                                 r".*: it asks for its mask tiles by their plain names"),
    "a stamp that is a number": (lambda p: _add_to_json(p.transit / tv.GTFS / "routes.json", stamp=1234567890123456),
                                 r"routes\.json: its stamp is not what the build writes \(16 hex digits\)"),
    "the right stamp with a line feed after it": (lambda p: rewrite(p.transit / tv.GTFS / "routes.json", lambda d: d.update(stamp=d["stamp"] + "\n")),
                                                  r"routes\.json: its stamp is not what the build writes \(16 hex digits\)"),
}


@pytest.mark.parametrize("case", IN_SOURCES)
def test_a_fault_in_the_sources_is_found_and_no_folder_is_left(planted, tmp_path, case, capsys):
    plant, finding = IN_SOURCES[case]
    plant(planted)
    out = tmp_path / "out" / "site"
    out.parent.mkdir()
    with pytest.raises(SystemExit, match="NOT OK: the folder was not kept"):
        run(planted, out)
    # Nothing that looks ready is left: the report alone, and it says what was found
    assert [p.name for p in out.parent.iterdir()] == ["site.check.json"]
    report = report_of(out)
    assert report["ok"] is False and any(re.search(finding, f) for f in report["findings"]), report["findings"]
    assert "FOUND" in capsys.readouterr().out


def test_the_authors_name_or_address_is_found_and_not_repeated(planted, tmp_path, capsys):
    word = _author_word()
    if not word:
        pytest.skip("pyproject.toml names no author")
    _add_to_json(planted.transit / tv.GTFS / "routes.json", drawn_by=word)
    out = tmp_path / "site"
    with pytest.raises(SystemExit, match="NOT OK"):
        run(planted, out)
    report = report_of(out)
    assert any(re.fullmatch(rf"output/{AREA}/transit/v\d+/routes\.json: names the project's author \(a word of pyproject.toml's authors line\)", f)
               for f in report["findings"])
    # The finding says where, never what: neither the report nor what is printed repeats the word
    assert word.lower() not in json.dumps(report).lower() and word.lower() not in capsys.readouterr().out.lower()


# Made-up paths of other machines and other disks, each a top folder and what follows, put together here
OTHER_MACHINES = [("~", "work/masks"), ("/Volumes", "Work/masks"), ("/opt", "build/masks"), ("/usr", "local/share/masks"),
                  ("/var", "tmp/masks"), ("/Applications", "Tool.app/x"), ("/Library", "Caches/x"), ("/System", "Volumes/Data/x"),
                  ("/root", "x"), ("/mnt", "disk/x"), ("/media", "somebody/DISK/x"), ("/srv", "x"), ("/etc", "x.conf"),
                  ("/runs", "lora/a_style_file/x.safetensors"), ("/workspace", "x"), ("/data", "x"), ("/app", "x"),
                  ("/home", "somebody/x"), ("/Users", "somebody/x"), ("/private", "tmp/x"), ("/private", "var/x"), ("/tmp", "x"),
                  ("C:\\Users", "somebody\\x"), ("file://", "/x/y")]


@pytest.mark.parametrize("top, rest", OTHER_MACHINES)
def test_a_path_of_a_machine_is_told_by_its_shape_wherever_a_text_names_it(top, rest):
    # "No absolute local path in any text file": not only this machine's home and scratch folders, whose
    # shapes the check knew, but another disk, another machine, a container, and a home written as ~/
    path = top + ("\\" if "\\" in top else "/") + rest if top != "file://" else top + rest
    for text in (f'{{"source": "{path}"}}', f"made from {path}", f"// see {path}\n", f"({path})", f"x={path}", f"<p>{path}</p>",
                 f"`{path}`", f"a,{path}", f"[{path}]", path):
        assert build.local_path(text), text


def test_the_sites_own_addresses_are_not_taken_for_paths_of_a_machine(assembled):
    # The site's addresses begin with a slash too, and its map is called "media", which is also a folder
    # at the top of a Linux disk. None of them is a finding; nor is a path under a host or a relative one
    for text in (f"../output/{AREA}/tiles/{VERSION}/", f"/output/{AREA}/tiles/{VERSION}/map_files/*", "/viewer/*", '<a href="/viewer/">',
                 f'"map": "output/{AREA}/tiles/{VERSION}/"', "https://map.example.org/media/x", "https://example.org/usr/share/x",
                 "../x/tmp/y", "a/opt/b", "output/media/transit/", "x.y~/a", "and/or", "</var>", "/output/live/vehicles.json"):
        assert not build.local_path(text), text
    # ... and no text file of an assembled site has one (the report: no finding)
    assert AREA == "media" and assembled.report["findings"] == []
    texts = [f for f in files_in(assembled.out) if f.rsplit(".", 1)[-1] in ("html", "js", "css", "json", "txt", "dzi") or f.startswith("_")]
    assert len(texts) == assembled.report["looked_at"]["text files read"] > 30
    assert not [f for f in texts if build.local_path((assembled.out / f).read_text())]


def test_a_site_whose_own_address_holds_a_word_of_the_authors_line_is_assembled_and_the_word_is_found_anywhere_else(planted, tmp_path, capsys):
    # The owner chooses the site's address, and it may hold the owner's name. The script writes that address
    # into three files (the two pages' tags, the front door), where the search for the words of the authors
    # line found it and removed the folder: no site could be made for such an address. The address itself is
    # let through, as an address and nowhere else; the same word in any other place is still a finding
    whole, parts = build.author_words()
    labels = sorted(w for w in whole | parts if re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?", w))
    if not labels:
        pytest.skip("no word of pyproject.toml's authors line fits into a host name")
    written = ["index.html", "viewer/about.html", "viewer/index.html"]
    for i, word in enumerate(labels):
        site = f"https://maps.{word}.example"
        out = tmp_path / f"site{i}"
        report = run(planted, out, site=site)
        assert report["ok"] is True and report["findings"] == [], f"word {i + 1} of the authors line in the site's address"
        holding = sorted(f for f in report["files"] if f.rsplit(".", 1)[-1] in ("html", "js", "css", "json", "txt")
                         and word in (out / f).read_text().lower())
        assert holding == written, f"word {i + 1}: the address is in the three files this script writes it into, and nowhere else"
        assert f'<link rel="canonical" href="{site}/viewer/about">' in (out / "viewer" / "about.html").read_text()
    capsys.readouterr()
    # The same address, and the word once more: in a data file; in a page as a bare host, as a longer host
    # that begins like the site's, and as a word
    site = f"https://maps.{labels[0]}.example"
    about = planted.viewer / "about.html"
    kept = about.read_text()
    cases = {
        "a data file": (lambda: _add_to_json(planted.transit / "sprites.json", drawn_by=labels[0]), rf"output/{AREA}/transit/sprites\.json"),
        "a bare host in a page": (lambda: about.write_text(kept.replace("</body>", f"<!-- maps.{labels[0]}.example -->\n</body>")), r"viewer/about\.html"),
        "a longer host in a page": (lambda: about.write_text(kept.replace("</body>", f"<!-- {site}.org/x -->\n</body>")), r"viewer/about\.html"),
        "a word in a page": (lambda: about.write_text(kept.replace("</body>", f"<!-- made by {labels[0]} -->\n</body>")), r"viewer/about\.html"),
    }
    sprites = (planted.transit / "sprites.json").read_text()
    for j, (name, (plant, where)) in enumerate(cases.items()):
        about.write_text(kept)
        (planted.transit / "sprites.json").write_text(sprites)
        plant()
        out = tmp_path / f"again{j}"
        with pytest.raises(SystemExit, match="NOT OK"):
            run(planted, out, site=site)
        found = [f for f in report_of(out)["findings"] if "names the project's author" in f]
        assert len(found) == 1 and re.match(where + ": names the project's author", found[0]), name
        assert not out.exists()
    # Neither a finding nor what is printed repeats the word (the report's own "site_url" is the address)
    assert labels[0] not in "".join(report_of(out)["findings"]) and "FOUND" in capsys.readouterr().out


def test_the_hosts_limits_are_checked(project, tmp_path, monkeypatch):
    # 20,000 files a site and 25 MiB a file: this site is far inside both, so the limits are lowered here
    assert (build.MAX_FILES, build.MAX_FILE_BYTES) == (20_000, 25 * 1024 * 1024)
    monkeypatch.setattr(build, "MAX_FILES", 400)
    monkeypatch.setattr(build, "MAX_FILE_BYTES", 300_000)
    with pytest.raises(SystemExit, match="NOT OK"):
        run(project, tmp_path / "site")
    found = report_of(tmp_path / "site")["findings"]
    assert any(re.fullmatch(r"4\d\d files: the host takes 400 a site", f) for f in found), found
    assert [f for f in found if "over the host's 300,000 a file" in f] == [
        "viewer/vendor/openseadragon.min.js: 352,735 bytes, over the host's 300,000 a file"]


# --- what the check finds: faults planted in an assembled folder (--check) ------------------------------

def _jpeg_with_comment(path):
    data = path.read_bytes()
    note = b"taken at home"
    path.write_bytes(data[:2] + b"\xff\xfe" + struct.pack(">H", len(note) + 2) + note + data[2:])


def _swap_tile(site):
    Image.new("RGB", (512, 512), (9, 9, 9)).save(site / "output" / AREA / "tiles" / VERSION / "map_files" / "13" / "0_0.webp", lossless=True)


def _second_cut(site):
    shutil.copytree(site / "output" / AREA / "tiles" / VERSION, site / "output" / AREA / "tiles" / "t4-tracks")


def _add_json(path, **more):
    rewrite(path, lambda d: d.update(more))


IN_FOLDER = {
    "a .DS_Store": (lambda s: (s / "viewer" / ".DS_Store").write_bytes(b"\0\0\0\1Bud1"), [r"viewer/\.DS_Store: a hidden file"]),
    "a second cut": (_second_cut, [rf"output/{AREA}/tiles/t4-tracks/map\.json: another cut or another map"]),
    "a stale live file": (lambda s: ((s / "output" / "live").mkdir(), (s / "output" / "live" / "vehicles.json").write_text(json.dumps(tv.feed(age=7200)))),
                          [r"output/live/vehicles\.json: a live file\. The site's function answers that address"]),
    "an e-mail address in a JSON file": (lambda s: _add_json(s / "output" / AREA / "transit" / "sprites.json", contact="somebody" + AT + "example.org"),
                                         [r"transit/sprites\.json: holds an e-mail-like string", r"transit/sprites\.json: not the bytes it should have \(its source in the project differs\)"]),
    "a picture with a comment": (lambda s: _jpeg_with_comment(s / "viewer" / "og-image.jpg"),
                                 [r"viewer/og-image\.jpg: a JPEG comment \(13 bytes\)", r"viewer/og-image\.jpg: not the bytes it should have \(what this script writes differs\)"]),
    "a picture with a text chunk": (lambda s: _png_with(s / "viewer" / "apple-touch-icon.png", Location="39.9, -75.4"),
                                    [r"viewer/apple-touch-icon\.png: a PNG chunk 'tEXt'"]),
    "a tile that is not the frozen one": (_swap_tile, [r"map_files/13/0_0\.webp: not the bytes it should have", r"tiles/v1/: the copy hashes to \w+, the frozen manifest says \w+"]),
    "a page edited by hand": (lambda s: (s / "viewer" / "about.html").write_text((s / "viewer" / "about.html").read_text().replace("Everybody", "Nobody")),
                              [r"viewer/about\.html: not the bytes it should have \(what this script writes differs\)"]),
    "a file missing": (lambda s: (s / "viewer" / "live.css").unlink(), [r"viewer/live\.css: missing", r"/viewer/live\.css: the map page's scripts asks for it"]),
    "a file that is not on the list": (lambda s: (s / "notes.txt").write_text("to do"), [r"notes\.txt: not on the list of the site's files"]),
    "an empty folder of live files": (lambda s: (s / "output" / "live").mkdir(), [r"output/live/: a folder the site does not have"]),
    "a link out of the folder": (lambda s: (s / "viewer" / "more").symlink_to(REPO_ROOT / "tests" / "fixtures", target_is_directory=True),
                                 [r"viewer/more: a link, not a file"]),
    "the function swapped for another": (lambda s: (s / "_worker.js").write_text("export default {};\n"), [r"_worker\.js: not the bytes it should have"]),
    "the function made to run for every address": (lambda s: (s / "_routes.json").write_text(json.dumps({"version": 1, "include": ["/*"], "exclude": []})),
                                                   [r"_routes\.json: the function would run for \['/\*'\], not for exactly the two live addresses"]),
    "tiles no longer kept for a year": (lambda s: (s / "_headers").write_text((s / "_headers").read_text().replace("map_files/*", "map_files/13/*")),
                                        [r"_headers: /output/media/tiles/v1/map_files/12/0_0\.webp would be sent with Cache-Control of the host default: a tile is kept for a year"]),
    "a page kept for a year": (lambda s: (s / "_headers").write_text((s / "_headers").read_text().replace("/viewer/*\n  Cache-Control: public, max-age=300", "/viewer/*\n  Cache-Control: public, max-age=31536000, immutable")),
                               [r"_headers: /viewer/ would be sent with Cache-Control public, max-age=31536000, immutable: only tiles are kept for a year"]),
    "two lifetimes for one path": (lambda s: (s / "_headers").write_text((s / "_headers").read_text() + "\n/*\n  Cache-Control: no-store\n"),
                                   [r"_headers: /viewer/ gets Cache-Control from 2 rules"]),
    "mask tiles kept for a year": (lambda s: (s / "_headers").write_text((s / "_headers").read_text().replace("occlusion_files/*\n  Cache-Control: public, max-age=86400", "occlusion_files/*\n  Cache-Control: public, max-age=31536000, immutable")),
                                   [r"_headers: /output/media/overlays/v1/occlusion_files/12/0_0\.png would be sent with Cache-Control public, max-age=31536000, immutable: only tiles are kept for a year"]),
    "mask tiles asked about every time": (lambda s: (s / "_headers").write_text((s / "_headers").read_text().replace("occlusion_files/*\n  Cache-Control: public, max-age=86400", "occlusion_files/*\n  Cache-Control: no-cache")),
                                          [r"_headers: /output/media/overlays/v1/occlusion_files/12/0_0\.png would be sent with Cache-Control no-cache: a mask tile is sent with public, max-age=86400"]),
    "a header rule for a path the site does not have": (lambda s: (s / "_headers").write_text((s / "_headers").read_text() + "\n/output/media/tiles/v2/*\n  Cache-Control: public, max-age=300\n"),
                                                        [r"_headers: the rule for /output/media/tiles/v2/\* applies to no file of the folder"]),
    "a file that is neither text nor a picture": (lambda s: (s / "viewer" / "notes.pdf").write_bytes(b"%PDF-1.4 notes"),
                                                  [r"viewer/notes\.pdf: neither a text file nor a picture this check can read", r"viewer/notes\.pdf: not on the list of the site's files"]),
    "the repository's placeholder as the icon at the root": (lambda s: shutil.copyfile(VIEWER / "favicon.ico", s / "favicon.ico"),
                                                           [r"^favicon\.ico: not the bytes it should have \(what this script writes differs\)"]),
    "no icon at the root": (lambda s: (s / "favicon.ico").unlink(), [r"^favicon\.ico: missing"]),
    "the licence text at the root as a byte copy of the one beside the pages": (
        lambda s: shutil.copyfile(s / "viewer" / "LICENSE.txt", s / "LICENSE.txt"),
        [r"^LICENSE\.txt: not the bytes it should have \(what this script writes differs\)",
         r"^LICENSE\.txt: names vendor/openseadragon\.min\.js, which is no file of the folder seen from where that text lies",
         r"^LICENSE\.txt: names vendor/LICENSE-openseadragon\.txt, which is no file of the folder seen from where that text lies"]),
    "a robots.txt that asks every robot to stay out": (lambda s: (s / "robots.txt").write_text("User-agent: *\nDisallow: /\n"),
                                                       [r"^robots\.txt: not the bytes it should have \(what this script writes differs\)"]),
    # Round VR2, the stamps, in a folder made earlier: files of two uploads under one stamp
    "a route file of another upload": (lambda s: _add_json(s / "output" / AREA / "transit" / tv.GTFS / "routes" / "D1.json", moved="4 px north"),
                                       [r"routes/D1\.json: not the bytes it should have", r"routes\.json: carries the stamp [0-9a-f]{16}, and the 3 route files beside it hash to [0-9a-f]{16}"]),
    "a mask tile of another upload": (lambda s: _one_pixel(s / "output" / AREA / "overlays" / VERSION / "occlusion_files" / "13" / "7_5.png"),
                                      [r"occlusion_files/13/7_5\.png: not the bytes it should have", r"occlusion\.json: carries the stamp [0-9a-f]{16}, and the 212 mask tiles beside it hash to [0-9a-f]{16}"]),
    "the stamp of another upload": (lambda s: _add_json(s / "output" / AREA / "overlays" / VERSION / "occlusion.json", stamp="0123456789abcdef"),
                                    [r"occlusion\.json: not the bytes it should have", r"occlusion\.json: carries the stamp 0123456789abcdef, and the 212 mask tiles beside it hash to [0-9a-f]{16}"]),
    "a description without its stamp": (lambda s: rewrite(s / "output" / AREA / "transit" / tv.GTFS / "routes.json", lambda d: d.pop("stamp")),
                                        [r"routes\.json: not the bytes it should have", r"routes\.json: carries no stamp of its route files"]),
    # The places, in a folder made earlier: the file is held to the project's, and read again where it lies
    "a place renamed in the folder": (lambda s: rewrite(s / "output" / AREA / "places" / VERSION / "places.json",
                                                         lambda d: d["places"][0].update(name="Somebody's House")),
                                      [r"places/v1/places\.json: not the bytes it should have",
                                       r"places/v1/places\.json: names that stand neither in the list kept by hand nor in the owner's notes"]),
    "the places taken out of the folder": (lambda s: (s / "output" / AREA / "places" / VERSION / "places.json").unlink(),
                                           [r"places/v1/places\.json: missing", r"places/v1/places\.json: cannot be read",
                                            r"_headers: the rule for /output/media/places/v1/places\.json applies to no file of the folder",
                                            r"places\.json: .* asks for it, and it is neither a file of the folder nor a live address"]),
    "the places of another version beside them": (lambda s: _copy_to(s / "output" / AREA / "places" / VERSION / "places.json",
                                                                    s / "output" / AREA / "places" / "v0" / "places.json"),
                                                  [r"places/v0/places\.json: another cut or another map"]),
    # Round VR4: a file the stamp stands for is not there at all. It is found as missing, and the stamp says so of itself
    "a route file taken out": (lambda s: (s / "output" / AREA / "transit" / tv.GTFS / "routes" / "D1.json").unlink(),
                               [r"routes/D1\.json: missing",
                                r"routes\.json: carries the stamp [0-9a-f]{16}, and the 3 route files beside it are not all there: a file was changed or put there after the build"]),
}


def _copy_to(source, target):
    target.parent.mkdir(parents=True)
    shutil.copyfile(source, target)


@pytest.mark.parametrize("case", IN_FOLDER)
def test_a_fault_in_an_assembled_folder_is_found_by_the_check_alone(assembled, site_copy, case):
    plant, findings = IN_FOLDER[case]
    plant(site_copy)
    before = sorted(str(p) for p in site_copy.rglob("*"))
    with pytest.raises(SystemExit, match="NOT OK: do not upload this folder"):
        run(assembled.project, site_copy, check=True)
    report = report_of(site_copy)
    assert report["ok"] is False
    for finding in findings:
        assert any(re.search(finding, f) for f in report["findings"]), (finding, report["findings"])
    # --check reads: the folder is somebody's, and is left as it was found
    assert sorted(str(p) for p in site_copy.rglob("*")) == before


def test_the_check_alone_passes_the_folder_the_script_made(assembled, site_copy):
    report = run(assembled.project, site_copy, check=True)
    assert report["ok"] is True and report["findings"] == [] and report["files"] == assembled.report["files"]
    # ... and against other options it is not the folder it should be: another address, other tags
    with pytest.raises(SystemExit, match="NOT OK"):
        run(assembled.project, site_copy, check=True, site="https://other.example.org")
    assert sorted(f.split(":")[0] for f in report_of(site_copy)["findings"]) == ["index.html", "viewer/about.html", "viewer/index.html"]
    # ... nor is it the folder --index makes: robots.txt is the same with both settings, the header is not
    with pytest.raises(SystemExit, match="NOT OK"):
        run(assembled.project, site_copy, check=True, extra=["--index"])
    assert report_of(site_copy)["findings"] == ["_headers: not the bytes it should have (what this script writes differs)"]


# --- the stamps (round VR2) ---------------------------------------------------------------------------------

def _stamp_by_hand(folder, names):
    """The stamp of the files `names` under `folder` as pixelmedia.transit.stamp says it is made, worked out
    here without that function: the first 16 hex digits of the SHA-256 of one line a file, in the order of
    the names, each "<SHA-256 of the file's bytes>  <name>" and a line feed."""
    lines = "".join(f"{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names))
    return hashlib.sha256(lines.encode()).hexdigest()[:16]


def test_the_stamps_are_of_the_folders_own_files_and_are_said(assembled, project, tmp_path, capsys):
    # The page puts the stamp of routes.json into the address of every route file and the stamp of
    # occlusion.json into the address of every mask tile (viewer/transit.js), so that a browser which holds
    # an earlier upload's files asks for these. The check holds each stamp to the files of the folder
    # itself, by the build's own function; here the same is worked out by hand
    out, report = assembled.out, assembled.report
    transit, overlay = out / "output" / AREA / "transit" / tv.GTFS, out / "output" / AREA / "overlays" / VERSION
    routes = _stamp_by_hand(transit, [f"routes/{r}.json" for r in tv.ROUTES])
    masks = _stamp_by_hand(overlay, [f.relative_to(overlay).as_posix() for f in (overlay / "occlusion_files").rglob("*.png")])
    assert re.fullmatch("[0-9a-f]{16}", routes) and re.fullmatch("[0-9a-f]{16}", masks) and routes != masks
    assert json.loads((transit / "routes.json").read_text())["stamp"] == routes
    assert json.loads((overlay / "occlusion.json").read_text())["stamp"] == masks
    assert report["stamps"] == {"route files": routes, "mask tiles": masks}
    assert report["looked_at"]["stamps"] == {
        "route files": {"description": f"output/{AREA}/transit/{tv.GTFS}/routes.json", "stamp": routes, "files": 3, "the files hash to": routes},
        "mask tiles": {"description": f"output/{AREA}/overlays/{VERSION}/occlusion.json", "stamp": masks, "files": 212, "the files hash to": masks}}
    # Said when a folder is assembled and when one is only checked
    line = f"stamps: 3 route files {routes}, 212 mask tiles {masks} (each file is asked for as <file>?v=<stamp>)\n"
    run(project, tmp_path / "site")
    assert line in capsys.readouterr().out
    run(project, tmp_path / "site", check=True)
    assert line in capsys.readouterr().out
    # The made-up project's own descriptions carry what the build's function gives for the files beside them
    assert stamp_layers.__doc__ and tr.stamp({f"routes/{r}.json": project.transit / tv.GTFS / "routes" / f"{r}.json" for r in tv.ROUTES}) == routes


def test_a_folder_whose_stamp_is_not_its_files_own_says_none_where_the_stamp_is_no_stamp(planted, tmp_path, capsys):
    # A stamp that is not what the build writes is not repeated, in the report or in what is printed: it
    # is whatever somebody wrote into the file
    _add_to_json(planted.overlay / "occlusion.json", stamp="1&x=<b>")
    out = tmp_path / "site"
    with pytest.raises(SystemExit, match="NOT OK: the folder was not kept"):
        run(planted, out)
    report, said = report_of(out), capsys.readouterr().out
    assert report["stamps"]["mask tiles"] is None and re.fullmatch("[0-9a-f]{16}", report["stamps"]["route files"])
    assert "212 mask tiles NONE" in said and "<b>" not in said and "<b>" not in json.dumps(report)


def test_the_printed_line_says_how_the_files_are_asked_for_only_where_it_is_so(planted, tmp_path, capsys):
    # Round VR4. The line ended "(each file is asked for as <file>?v=<stamp>)" also where a description
    # carries no stamp, and the page then asks for its files by their plain names (viewer/transit.js stamped).
    # One description without a stamp: each says its own
    said_of = lambda out: [line for line in capsys.readouterr().out.splitlines() if line.startswith("stamps: ")]
    rewrite(planted.transit / tv.GTFS / "routes.json", lambda d: d.pop("stamp"))
    with pytest.raises(SystemExit, match="NOT OK: the folder was not kept"):
        run(planted, tmp_path / "one")
    masks = report_of(tmp_path / "one")["stamps"]["mask tiles"]
    assert re.fullmatch("[0-9a-f]{16}", masks) and report_of(tmp_path / "one")["stamps"]["route files"] is None
    assert said_of(tmp_path / "one") == [f"stamps: 3 route files NONE (asked for by their plain names), "
                                         f"212 mask tiles {masks} (asked for as <file>?v=<stamp>)"]
    # Neither carries one (the repository's files of before round VR2): no word of ?v=
    rewrite(planted.overlay / "occlusion.json", lambda d: d.pop("stamp"))
    with pytest.raises(SystemExit, match="NOT OK: the folder was not kept"):
        run(planted, tmp_path / "two")
    assert said_of(tmp_path / "two") == ["stamps: 3 route files NONE (asked for by their plain names), "
                                         "212 mask tiles NONE (asked for by their plain names)"]
    # A word that is no stamp of the build's is not repeated, and what the page does with it is the finding's to say
    _add_to_json(planted.overlay / "occlusion.json", stamp="v2")
    with pytest.raises(SystemExit, match="NOT OK: the folder was not kept"):
        run(planted, tmp_path / "three")
    assert said_of(tmp_path / "three") == ["stamps: 3 route files NONE (asked for by their plain names), "
                                           "212 mask tiles NONE (no stamp of the build's: see the findings)"]
    assert any(re.search(r"occlusion\.json: its stamp is not what the build writes", f) for f in report_of(tmp_path / "three")["findings"])


# --- hidden data in pictures, format by format --------------------------------------------------------------

def _bytes(im, fmt, **options):
    buf = io.BytesIO()
    im.save(buf, format=fmt, **options)
    return buf.getvalue()


def _png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _insert_png_chunk(png, kind, data):
    return png[:33] + _png_chunk(kind, data) + png[33:]            # after IHDR (8 + 25 bytes)


def _riff(webp, kind, data):
    """A WebP with one more chunk at its end, its length written anew."""
    body = webp[12:] + kind + struct.pack("<I", len(data)) + data + (b"\0" if len(data) & 1 else b"")
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body


def test_hidden_data_is_found_in_each_kind_of_picture():
    im = Image.fromarray(np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3))
    exif = Image.Exif()
    exif[0x010F] = "A camera maker"
    exif[0x8825] = {1: "N", 2: (39.0, 55.0, 0.0)}                  # a place
    png, jpeg, webp = _bytes(im, "PNG"), _bytes(im, "JPEG", quality=90), _bytes(im, "WEBP", lossless=True)
    ico = _bytes(im.resize((32, 32)).convert("RGBA"), "ICO", sizes=[(16, 16), (32, 32)])
    clean = {"png": png, "jpeg": jpeg, "progressive jpeg": _bytes(im, "JPEG", quality=90, progressive=True, optimize=True),
             "webp": webp, "lossy webp": _bytes(im, "WEBP", quality=80), "webp with alpha": _bytes(im.convert("RGBA"), "WEBP", lossless=True),
             "1-bit png": _bytes(im.convert("1"), "PNG"), "palette png": _bytes(im.convert("P"), "PNG"), "ico": ico}
    for name, data in clean.items():
        assert build.hidden_data(data) == [], name

    info = PngInfo()
    info.add_text("Author", "somebody")
    info.add_itxt("Description", "a long description", zip=True)
    info.add_text("Comment", "x" * 2000, zip=True)
    profile = b"\0" * 128                                          # a stand-in for a colour profile's bytes
    faults = {
        "png tEXt, iTXt, zTXt": (_bytes(im, "PNG", pnginfo=info), ["a PNG chunk 'tEXt'", "a PNG chunk 'iTXt'", "a PNG chunk 'zTXt'"]),
        "png eXIf": (_bytes(im, "PNG", exif=exif), ["a PNG chunk 'eXIf'"]),
        "png iCCP": (_bytes(im, "PNG", icc_profile=profile), ["a PNG chunk 'iCCP'"]),
        "png tIME": (_insert_png_chunk(png, b"tIME", b"\x07\xea\x0b\x1a\x0f\x00\x00"), ["a PNG chunk 'tIME' (7 bytes)"]),
        "png private chunk": (_insert_png_chunk(png, b"prVt", b"anything"), ["a PNG chunk 'prVt' (8 bytes)"]),
        "png with bytes after its end": (png + b"a note behind the picture", ["25 bytes after the end of the PNG"]),
        "png cut short": (png[:-12], ["a PNG that does not end with IEND"]),
        "jpeg EXIF": (_bytes(im, "JPEG", exif=exif), ["a JPEG APP1 segment ('Exif'"]),
        "jpeg XMP": (jpeg[:2] + b"\xff\xe1" + struct.pack(">H", 2 + 29 + 9) + b"http://ns.adobe.com/xap/1.0/\0" + b"<x:xmp/>\n" + jpeg[2:],
                     ["a JPEG APP1 segment ('http://ns.ad'"]),
        "jpeg colour profile": (_bytes(im, "JPEG", icc_profile=profile), ["a JPEG APP2 segment ('ICC_PROFILE'"]),
        "jpeg comment": (jpeg[:2] + b"\xff\xfe" + struct.pack(">H", 7) + b"hello" + jpeg[2:], ["a JPEG comment (5 bytes)"]),
        "jpeg with bytes after its end": (jpeg + b"PK\x03\x04 an archive behind the picture", ["bytes after the end of the JPEG"]),
        "jpeg cut short": (jpeg[:-2], ["a JPEG that does not end with its end mark"]),
        "webp EXIF": (_bytes(im, "WEBP", lossless=True, exif=exif), ["a WebP chunk 'EXIF'", "a WebP header that announces a colour profile, EXIF or XMP"]),
        "webp XMP": (_bytes(im, "WEBP", lossless=True, xmp=b"<x:xmp/>"), ["a WebP chunk 'XMP '"]),
        "webp colour profile": (_bytes(im, "WEBP", lossless=True, icc_profile=profile), ["a WebP chunk 'ICCP'"]),
        "webp with an unknown chunk": (_riff(webp, b"NOTE", b"made at home"), ["a WebP chunk 'NOTE' (12 bytes)"]),
        "webp with bytes after its end": (webp + b"more", ["a WebP whose length is not the one its header gives"]),
        "ico with bytes after its last picture": (ico + b"more", ["4 bytes after the icon's last picture"]),
        "not a picture": (b"<svg xmlns='http://www.w3.org/2000/svg'/>", ["not a PNG, JPEG, WebP or icon file by its first bytes"]),
        "a picture's first bytes and no more": (b"\x89PNG\r\n\x1a\n\0\0", ["a PNG that does not end with IEND"]),
    }
    for name, (data, expected) in faults.items():
        found = build.hidden_data(data)
        for want in expected:
            assert any(want in f for f in found), (name, want, found)
    # An icon whose PNG picture carries a text chunk: read through to the picture inside
    inner = _bytes(im.resize((16, 16)).convert("RGBA"), "PNG", pnginfo=info)
    icon = struct.pack("<HHH", 0, 1, 1) + struct.pack("<BBBBHHII", 16, 16, 0, 0, 1, 32, len(inner), 22) + inner
    assert build.hidden_data(icon)[0].startswith("a PNG chunk 'tEXt'")
    # What Pillow itself reads of the made pictures agrees, where it reads the kind at all
    assert Image.open(io.BytesIO(faults["jpeg EXIF"][0])).getexif()[0x010F] == "A camera maker"
    assert Image.open(io.BytesIO(faults["png tEXt, iTXt, zTXt"][0])).text["Author"] == "somebody"


def test_every_picture_of_an_assembled_site_is_read_and_carries_pixels_only(assembled):
    out = assembled.out
    pictures = [p for p in out.rglob("*") if p.suffix in {".webp", ".png", ".jpg", ".ico"}]
    # 226 tiles, 212 mask tiles, the sprite sheet, the three site images, and the icon once more at the root
    assert len(pictures) == assembled.report["looked_at"]["pictures"]["checked"] == 226 + 212 + 1 + 3 + 1
    for p in pictures:
        assert build.hidden_data(p.read_bytes()) == [], p
        with Image.open(p) as im:                       # and by the image library's own reading
            assert not getattr(im, "text", None) and not im.getexif() and "icc_profile" not in im.info, p


# --- the link-preview tags, from --site-url ---------------------------------------------------------------------

def head_tags(html):
    return re.findall(r'<(?:link rel="canonical"|meta (?:property="og:[a-z:_]+"|name="twitter:[a-z]+"))[^>]*>', html)


def test_link_preview_tags_carry_the_addresses_the_host_serves(assembled, project, tmp_path):
    out = assembled.out
    alt = images.SOCIAL_ALT
    expected = {
        # The host sends /viewer/index.html on to /viewer/ and /viewer/about.html on to /viewer/about:
        # those are the pages' addresses, and the ones the tags carry
        "index.html": f"{SITE}/viewer/",
        "about.html": f"{SITE}/viewer/about",
    }
    for page, address in expected.items():
        html = (out / "viewer" / page).read_text()
        made = [f'<link rel="canonical" href="{address}">',
                f'<meta property="og:url" content="{address}">',
                f'<meta property="og:image" content="{SITE}/viewer/og-image.jpg">',
                '<meta property="og:image:type" content="image/jpeg">',
                '<meta property="og:image:width" content="1200">',
                '<meta property="og:image:height" content="630">',
                f'<meta property="og:image:alt" content="{alt}">',
                '<meta name="twitter:card" content="summary_large_image">']
        own = [t for t in head_tags((VIEWER / page).read_text())]
        assert [t for t in head_tags(html) if t not in own] == made and len(own) == 4, page      # og:type, site_name, title, description
        # They lie in the head, straight after the page's own comment, and the page is otherwise the repository's
        block = "".join(line + "\n" for line in made)
        assert html.index("<!-- Link previews:") < html.index(block) < html.index("</head>")
        assert html.replace(block, "") == (project.viewer / page).read_text()
        assert re.search(r"<!-- Link previews:[^>]*-->\n" + re.escape(made[0]), html)
    # What og:image names is a file of the site, of the size the tags give, and a JPEG
    with Image.open(out / "viewer" / "og-image.jpg") as card:
        assert (card.format, card.size) == ("JPEG", (1200, 630))
    assert "Media Borough, Pennsylvania" in alt and len(alt) < 200
    # Another address, other tags; and the repository's pages carry none (tests/test_viewer.py holds that)
    other = tmp_path / "site"
    run(project, other, site="https://media-map.pages.dev/")
    html = (other / "viewer" / "about.html").read_text()
    assert '<link rel="canonical" href="https://media-map.pages.dev/viewer/about">' in html and SITE not in html
    for page in expected:
        assert not [t for t in head_tags((VIEWER / page).read_text()) if "og:url" in t or "og:image" in t or "twitter:" in t or "canonical" in t]


def test_the_address_is_written_as_text_into_the_tags():
    # --site-url is a host and nothing else (test_refusals); what the tags carry of the alt text is escaped
    page = '<head>\n<!-- Link previews: here -->\n</head>'
    made = build.with_link_tags(page, "index.html", "https://map.example.org", 'A "quoted" <map> & more')
    assert 'content="A &quot;quoted&quot; &lt;map&gt; &amp; more"' in made
    for bad in ("<head></head>", page + page, page.replace("</head>", '<meta property="og:image" content="x">\n</head>')):
        with pytest.raises(SystemExit, match="refused"):
            build.with_link_tags(bad, "index.html", "https://map.example.org", "alt")


# --- the host's files ------------------------------------------------------------------------------------------

def test_the_hosts_files(assembled, project, tmp_path):
    out = assembled.out
    rules = dict(build.header_rules((out / "_headers").read_text()))
    year, day = ["Cache-Control: public, max-age=31536000, immutable"], ["Cache-Control: public, max-age=86400"]
    assert rules[f"/output/{AREA}/tiles/{VERSION}/map_files/*"] == year
    # Mask tiles: a day, not a year. The masks are not part of the freeze, and the mask builder replaces an
    # overlay that is there. Since round VR2 the page asks for each tile with the stamp occlusion.json carries
    # of the tiles' bytes (the first line here; until then it asked by level, column and row alone, and this
    # comment said a year would be right from that day). It is a day still: the host answers any ?v= with the
    # file it has, so a page left open over an upload can be given a new tile under the old stamp, and a day
    # is the most that can cost (scripts/45_build_site.py, CACHE LIFETIMES)
    asks = re.findall(r"`\$\{overlayBase\}occlusion_files/[^`]*`", (VIEWER / "transit.js").read_text())
    assert asks == ["`${overlayBase}occlusion_files/${level}/${x}_${y}.png${stamped(occlusion)}`"], "the mask tiles' address as the page asks for it"
    assert rules[f"/output/{AREA}/overlays/{VERSION}/occlusion_files/*"] == day and build.MASKS == "public, max-age=86400"
    assert rules[f"/output/{AREA}/tiles/{VERSION}/map.json"] == ["Cache-Control: public, max-age=300"]
    assert rules[f"/output/{AREA}/tiles/{VERSION}/map.dzi"] == ["Cache-Control: public, max-age=300", "Content-Type: application/xml"]
    assert rules[f"/output/{AREA}/overlays/{VERSION}/occlusion.json"] == ["Cache-Control: public, max-age=300"]
    assert rules[f"/output/{AREA}/transit/*"] == ["Cache-Control: public, max-age=3600"]
    assert rules["/viewer/*"] == ["Cache-Control: public, max-age=300"]
    # Not indexed unless told: every static answer says so, in a header, and that header alone says it.
    # Robots may fetch the pages (a robot that is asked to stay out never reads the header), all but the
    # two live addresses (test_what_robots_are_told_with_each_setting reads the file as a robot does)
    # The places: small, and the pages ask the server about the file whenever they read it
    assert rules[f"/output/{AREA}/places/{VERSION}/places.json"] == ["Cache-Control: public, max-age=300"]
    assert rules["/*"] == ["Referrer-Policy: no-referrer", "X-Robots-Tag: noindex"] and len(rules) == 9
    assert (out / "robots.txt").read_text() == ROBOTS_TXT
    # No rule for the two live addresses (the function sets its own headers; a rule would do nothing), and
    # no path is given a lifetime twice: what each file of the folder would be sent with
    assert not [r for r in rules if "/live" in r]
    sent = {}
    for rel in files_in(out):
        values = [h for pattern, hs in rules.items() if build.rule_matches(pattern, SITE, "/" + rel) for h in hs if h.startswith("Cache-Control")]
        assert len(values) <= 1, rel
        sent.setdefault(values[0] if values else None, []).append(rel)
    assert all("/map_files/" in f for f in sent[year[0]]) and len(sent[year[0]]) == 226
    assert all("/occlusion_files/" in f for f in sent[day[0]]) and len(sent[day[0]]) == 212
    assert sorted(sent[None]) == ["404.html", "LICENSE.txt", "_headers", "_redirects", "_routes.json", "_worker.js", "favicon.ico",
                                  "index.html", "robots.txt"]
    # The front door: the host's redirect rule, the same in a page for a server that reads no such rule; an
    # address that is no file gets a page of its own, which the host sends with status 404
    assert (out / "_redirects").read_text() == "/ /viewer/ 302\n/viewer /viewer/ 302\n"
    door = (out / "index.html").read_text()
    assert '<meta http-equiv="refresh" content="0; url=viewer/">' in door and '<a href="viewer/">' in door and "<script" not in door
    assert f'<link rel="canonical" href="{SITE}/viewer/">' in door
    lost = (out / "404.html").read_text()
    assert '<a href="/viewer/">' in lost and '<meta name="robots" content="noindex">' in lost and "<script" not in lost
    # The function runs for the two live addresses and no other, as its own routes file says
    assert json.loads((out / "_routes.json").read_text()) == {"version": 1, "include": LIVE, "exclude": []}
    assert (out / "_worker.js").read_text() == FUNCTION

    # --index: the noindex header is left out; only the host's own name for the project still says noindex,
    # so that one address is indexed and not two. robots.txt is the same file as without --index: the two
    # folders differ in _headers and in nothing else
    indexed = tmp_path / "indexed"
    report = run(project, indexed, extra=["--index"])
    assert report["ok"] and report["indexed"] is True
    rules = dict(build.header_rules((indexed / "_headers").read_text()))
    assert rules["/*"] == ["Referrer-Policy: no-referrer"] and rules["https://:project.pages.dev/*"] == ["X-Robots-Tag: noindex"]
    assert (indexed / "robots.txt").read_text() == ROBOTS_TXT
    assert files_in(indexed) == files_in(out)
    assert [name for name in files_in(out) if (out / name).read_bytes() != (indexed / name).read_bytes()] == ["_headers"]
    assert build.rule_matches("https://:project.pages.dev/*", "https://media-map.pages.dev", "/viewer/")
    assert not build.rule_matches("https://:project.pages.dev/*", SITE, "/viewer/")
    assert not build.rule_matches("https://:project.pages.dev/*", "https://abc123.media-map.pages.dev", "/viewer/")
    # ... and where that name IS the site's address, nothing says noindex
    plain = tmp_path / "plain"
    run(project, plain, site="https://media-map.pages.dev", extra=["--index"])
    assert "noindex" not in (plain / "_headers").read_text()
    # --no-index is the default, said aloud
    again = tmp_path / "again"
    run(project, again, extra=["--no-index"])
    assert (again / "_headers").read_bytes() == (out / "_headers").read_bytes()


def may_fetch(robots, path):
    """Whether a robot that obeys this robots.txt may fetch `path`, by the two readings in use: the first
    rule that fits (Python's own urllib.robotparser reads a file so) and the longest rule that fits (the
    standard, RFC 9309; of two equally long, the Allow). The two must agree, or the file would mean one
    thing to some robots and another to others."""
    lines = [tuple(part.strip() for part in line.split(":", 1)) for line in robots.splitlines()
             if line.strip() and not line.startswith("#")]
    # One group, for every robot, of plain prefixes: this reading knows no wildcard and no second group
    assert lines[0] == ("User-agent", "*") and {kind for kind, _ in lines[1:]} <= {"Allow", "Disallow"}, lines
    assert not [prefix for _, prefix in lines[1:] if "*" in prefix or "$" in prefix or not prefix.startswith("/")], lines
    fits = [(len(prefix), kind == "Allow") for kind, prefix in lines[1:] if path.startswith(prefix)]
    longest = max(fits)[1] if fits else True
    by_order = urllib.robotparser.RobotFileParser()
    by_order.parse(robots.splitlines())
    assert by_order.can_fetch("AnyRobot/1.0", path) is longest, \
        f"robots that take the first rule that fits and robots that take the longest disagree about {path}"
    return longest


@pytest.mark.parametrize("index", [False, True], ids=["--no-index", "--index"])
def test_what_robots_are_told_with_each_setting(assembled, project, tmp_path, index):
    # With both settings robots may FETCH every page and file of the site. A robot that is asked to stay
    # out fetches no page, so it never reads the header that keeps the page out of its index, and a
    # link-preview robot that stays out has no card to show. Only the two live addresses are closed to
    # them, with a query or without: each costs a function request, and a day's requests are the visitors'
    out = assembled.out
    if index:
        out = tmp_path / "indexed"
        assert run(project, out, extra=["--index"])["indexed"] is True
    else:
        assert assembled.report["indexed"] is False
    robots = (out / "robots.txt").read_text()
    answered = ["/", "/viewer/", "/viewer/about"] + ["/" + name for name in files_in(out)]
    assert len(answered) > 450 and [path for path in answered if not may_fetch(robots, path)] == []
    for path in LIVE:
        assert not may_fetch(robots, path) and not may_fetch(robots, path + "?again=1"), path
    assert may_fetch(robots, "/no/such/address") and may_fetch(robots, "/output/")            # no function runs for these
    # Whether they may INDEX is the header's to say, and robots.txt says nothing of it: every static answer
    # carries it, or none does
    rules = build.header_rules((out / "_headers").read_text())

    def told(site, path):
        return [h for pattern, hs in rules if build.rule_matches(pattern, site, path) for h in hs if h.lower().startswith("x-robots-tag")]

    if index:
        assert [path for path in answered if told(SITE, path)] == []
        # ... though under the host's own name for the project every answer still says noindex: one address
        # is indexed, not two
        assert [path for path in answered if told("https://media-map.pages.dev", path) != ["X-Robots-Tag: noindex"]] == []
    else:
        assert [path for path in answered if told(SITE, path) != ["X-Robots-Tag: noindex"]] == []
    # The page a link preview is made from may be fetched and carries the card's tags
    assert may_fetch(robots, "/viewer/") and may_fetch(robots, "/viewer/og-image.jpg")
    assert f'<meta property="og:image" content="{SITE}/viewer/og-image.jpg">' in (out / "viewer" / "index.html").read_text()


def test_what_is_printed_next_is_the_hosts_upload_command_and_the_owners_part(project, tmp_path, capsys):
    out = tmp_path / "site"
    run(project, out)
    said = capsys.readouterr().out
    assert said.startswith("OK: 4") and f"-> {out}" in said and f"report: {out}.check.json" in said
    assert f"  cd {out.parent}\n" in said
    assert f"  {QUIET}pages project create <PROJECT> --production-branch main        # once\n" in said
    assert f"  {QUIET}pages deploy site --project-name <PROJECT> --branch main --no-bundle\n" in said
    # Every command of the upload tool is printed with the tool's own setting in front of it, with which it
    # sends the host no usage reports: six commands, each once, and a line that says what the setting is
    commands = re.findall(r"npx wrangler ((?:pages )?(?:project |deployment )?\w+)", said)
    assert sorted(commands) == ["login", "pages deploy", "pages deployment delete", "pages deployment list",
                                "pages project create", "whoami"]
    assert said.count("npx wrangler") == said.count(QUIET) == 6 and QUIET == build.NO_USAGE_REPORTS + " npx wrangler "
    assert ("  (WRANGLER_SEND_METRICS=false in front of a command is the upload tool's own setting: with it the tool sends the\n"
            "   host no usage reports of its own for that command") in said
    # ... as the host's own page has it, which the script quotes with the page's address and the day it was read
    quoted = " ".join(build.next_steps.__doc__.split())
    for part in ("`WRANGLER_SEND_METRICS` `boolean` optional", "Options for this are `true` and `false`. Defaults to `true`. "
                 "Controls whether Wrangler can send anonymous usage data to Cloudflare for this project.",
                 "https://developers.cloudflare.com/workers/wrangler/system-environment-variables/", "read Nov. 26, 2026"):
        assert part in quoted, part
    for part in ("this script uploaded nothing", "npx wrangler login", "npx wrangler whoami", "Custom domains > Set up a domain: map.example.org",
                 "a CNAME record for map.example.org that points to the project's pages.dev\n     address as the dashboard shows it",
                 "do not take up any offer it prints to go on without a login", f"--check {out}"):
        assert part in said, part
    # The CNAME's target is not written out as the project's name: the host may have added characters to it
    assert "<PROJECT>.pages.dev\n" not in said and "points to <PROJECT>" not in said
    # What is up stays up: an upload has an address of its own until it is deleted, so a mended folder does
    # not take an earlier upload down; the host's two commands that do are printed
    for part in ("WHAT IS UP STAYS UP", "<hash>.<PROJECT>.pages.dev", "Uploading a mended folder does NOT take an earlier\n  upload down",
                 "the latest upload of a branch cannot be deleted", f"  {QUIET}pages deployment list --project-name <PROJECT>\n",
                 f"  {QUIET}pages deployment delete <DEPLOYMENT_ID> --project-name <PROJECT>\n",
                 "the project's own\n  pages.dev address stays reachable beside a subdomain"):
        assert part in said, part
    # The project's name is the owner's to choose, and is public: one that names the map and no person
    assert "(<PROJECT>: a name that names the map and no person or account. It is public" in said
    # A site put together from other folders than the repository's says so, folder by folder
    for name, folder in (("output", project.root / "output"), ("viewer", project.viewer), ("function", project.worker)):
        assert f"  NOT THE REPOSITORY'S: {name} was taken from {folder}: a trial, not the site to publish\n" in said
    # What the robots setting does is said in plain words: the one the folder was made with, then the other,
    # then what both have in common
    assert ("  Robots, as assembled (--no-index, the default): robots may fetch the pages, so that a link preview can show its\n"
            '    card, and every static answer says "X-Robots-Tag: noindex", which tells them not to list the pages in an index.\n'
            "  With --index that header is left out and the site may be indexed. With both, robots.txt asks robots to leave\n"
            "    the two live addresses alone, which cost a function request each.\n") in said
    assert "ROBOTS (--index or --no-index; --no-index is the default)" in build.__doc__      # and what --help shows says it too
    # Where the site's address is the host's own name for the project, there is no domain to set up
    run(project, tmp_path / "plain", site="https://media-map.pages.dev")
    said = capsys.readouterr().out
    assert f"  {QUIET}pages deploy plain --project-name media-map --branch main --no-bundle\n" in said and "CNAME" not in said
    assert f"  {QUIET}pages deployment delete <DEPLOYMENT_ID> --project-name media-map\n" in said and "<PROJECT>" not in said
    assert said.count("npx wrangler") == said.count(QUIET) == 6
    # With --index the same lines say so: of the site's own name, and of the host's name for the project
    run(project, tmp_path / "indexed", extra=["--index"])
    said = capsys.readouterr().out
    assert ("  Robots, as assembled (--index): robots may fetch the pages, and no answer of map.example.org says noindex: the site\n"
            "    may be indexed. (The project's own pages.dev name still says noindex, so that one address is indexed and not two.)\n"
            '  With --no-index, the default, every static answer says "X-Robots-Tag: noindex" instead: robots may still read\n'
            "    the pages and are told not to list them in an index. With both, robots.txt asks robots to leave\n"
            "    the two live addresses alone, which cost a function request each.\n") in said
    run(project, tmp_path / "plain_indexed", site="https://media-map.pages.dev", extra=["--index"])
    said = capsys.readouterr().out
    assert "no answer of media-map.pages.dev says noindex: the site\n    may be indexed.\n" in said and "still says noindex" not in said


def test_the_word_lists_are_the_page_tests_own():
    assert build.FORBIDDEN_IN_PAGES == tv.GONE_FROM_PAGES and build.NOT_ON_ABOUT_PAGE == tv.NOT_ON_ABOUT_PAGE


def test_the_repositorys_own_function_is_what_a_site_takes():
    # The stand-in above is this file's; the real function and its routes file are the round's other
    # builder's (tests/test_site_live.py). The script takes them from worker/ under these two names, and
    # refuses a routes file that runs the function for anything but the two addresses the pages ask
    assert (REPO_ROOT / "worker" / "site-live.js").is_file()
    routes = json.loads((REPO_ROOT / "worker" / "site-routes.json").read_text())
    assert routes == {"version": 1, "include": LIVE, "exclude": []}
    assert build.page_facts(VIEWER)["live"] == LIVE and build.HOST_FUNCTION == (("site-live.js", "_worker.js"), ("site-routes.json", "_routes.json"))
    # The pages ask for the two under the folder the script knows
    assert '    const feed = "../output/live/";' in (VIEWER / "viewer.js").read_text()


# --- the site images: scripts/34_site_images.py --------------------------------------------------------------------

def stitched(tiles_dir, meta):
    """The whole picture of a cut, put together from its finest tiles by a reader of this file's own."""
    full = Image.new("RGB", (meta["width"], meta["height"]))
    top = max(int(p.name) for p in (tiles_dir / "map_files").iterdir() if p.name.isdigit())
    o = meta.get("overlap", 0)
    for f in (tiles_dir / "map_files" / str(top)).glob("*.webp"):
        tx, ty = (int(v) for v in f.stem.split("_"))
        with Image.open(f) as t:
            full.paste(t.convert("RGB"), (tx * 512 - (o if tx else 0), ty * 512 - (o if ty else 0)))
    return full


def test_site_images_are_crops_of_the_published_cut_at_the_fits_pixel(assembled, project):
    out = assembled.out
    meta = json.loads((project.tiles / "map.json").read_text())
    full = stitched(project.tiles, meta)
    # Where the crops are: lon/lat of a ground point, through the cut's own fit; the projection itself
    # (not the fit) puts that point on the same pixel
    cut = images.Cut(project.tiles)
    for crop in (images.SOCIAL, images.FAVICON, images.TOUCH):
        x, y = (float(v) for v in vs.true_px(*crop["lonlat"]))
        assert cut.px(*crop["lonlat"]) == (round(x), round(y))
    cx, cy = cut.px(*images.TOUCH["lonlat"])
    with Image.open(out / "viewer" / "apple-touch-icon.png") as touch:
        assert touch.size == (180, 180) and touch.mode == "RGB"
        assert np.array_equal(np.asarray(touch), np.asarray(full.crop((cx - 90, cy - 90, cx + 90, cy + 90))))
    cx, cy = cut.px(*images.SOCIAL["lonlat"])
    with Image.open(out / "viewer" / "og-image.jpg") as card:
        want = np.asarray(full.crop((cx - 600, cy - 315, cx + 600, cy + 315))).astype(int)
        assert np.abs(np.asarray(card.convert("RGB")).astype(int) - want).mean() < 3       # JPEG: close, not equal
    cx, cy = cut.px(*images.FAVICON["lonlat"])
    base = full.crop((cx - 24, cy - 24, cx + 24, cy + 24))
    ico = Image.open(out / "viewer" / "favicon.ico")
    assert ico.info["sizes"] == {(16, 16), (32, 32), (48, 48)}
    for size in (16, 32, 48):
        frame = Image.open(out / "viewer" / "favicon.ico")
        frame.size = (size, size)
        want = base if size == 48 else base.resize((size, size), Image.BOX)
        assert np.array_equal(np.asarray(frame.convert("RGB")), np.asarray(want)), size
    # They are not the placeholders the repository keeps in viewer/, and those are untouched
    for name in build.SITE_IMAGES:
        assert (out / "viewer" / name).read_bytes() != (VIEWER / name).read_bytes(), name
        assert (out / "viewer" / name).read_bytes() == images.images(project.tiles)[name], name


def test_site_images_script_writes_where_it_is_told_and_never_into_viewer(project, tmp_path, capsys):
    before = {name: (VIEWER / name).read_bytes() for name in images.NAMES}
    with pytest.raises(SystemExit, match="viewer/ keeps the generated placeholders"):
        images.main(["--version", VERSION, "--root", str(project.root), "--out", str(VIEWER)])
    assert {name: (VIEWER / name).read_bytes() for name in images.NAMES} == before
    with pytest.raises(SystemExit):                                     # --out has no default
        images.main(["--version", VERSION, "--root", str(project.root)])
    capsys.readouterr()
    images.main(["--version", VERSION, "--root", str(project.root), "--out", str(tmp_path / "a")])
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == sorted(images.NAMES)
    assert all(str(tmp_path / "a" / name) in capsys.readouterr().out for name in images.NAMES[:1])
    # A crop given in map pixels, and at 2 map px per image px: the card is that box of the map, halved
    images.main(["--version", VERSION, "--root", str(project.root), "--out", str(tmp_path / "b"), "--social-px", "4096,2560",
                 "--social-scale", "2", "--icon-px", "3000,2000", "--icon-span", "96", "--touch-lonlat=-75.3900,39.9200"])
    meta = json.loads((project.tiles / "map.json").read_text())
    full = stitched(project.tiles, meta)
    with Image.open(tmp_path / "b" / "og-image.jpg") as card:
        want = np.asarray(full.crop((4096 - 1200, 2560 - 630, 4096 + 1200, 2560 + 630)).reduce(2)).astype(int)
        assert card.size == (1200, 630) and np.abs(np.asarray(card.convert("RGB")).astype(int) - want).mean() < 3
    frame = Image.open(tmp_path / "b" / "favicon.ico")
    frame.size = (48, 48)
    halved = np.asarray(full.crop((3000 - 48, 2000 - 48, 3000 + 48, 2000 + 48)).reduce(2)).astype(int)
    assert np.abs(np.asarray(frame.convert("RGB")).astype(int) - halved).max() <= 1          # two ways of averaging 2 x 2
    x, y = (round(float(v)) for v in vs.true_px(-75.3900, 39.9200))
    with Image.open(tmp_path / "b" / "apple-touch-icon.png") as touch:
        assert np.array_equal(np.asarray(touch), np.asarray(full.crop((x - 90, y - 90, x + 90, y + 90))))
    # A crop that leaves the map is refused (the original's crop points land far outside this one), and so
    # are two centres for one crop, and a cut that is not there
    for args, why in ((["--social-px", "100,100"], "the social crop, centred on map px \\(100, 100\\), does not lie inside"),
                      (["--icon-lonlat=-75.1636,39.9524"], "the icon crop, centred on map px"),
                      (["--touch-px", "8150,5100"], "the touch crop")):
        with pytest.raises(SystemExit, match=why):
            images.main(["--version", VERSION, "--root", str(project.root), "--out", str(tmp_path / "c"), *args])
    with pytest.raises(SystemExit):
        images.main(["--version", VERSION, "--root", str(project.root), "--out", str(tmp_path / "c"), "--social-px", "4096,2560",
                     "--social-lonlat=-75.39,39.92"])
    with pytest.raises(SystemExit, match="there is no such cut"):              # the original's default version
        images.main(["--version", "v18", "--root", str(project.root), "--out", str(tmp_path / "c")])
    assert not (tmp_path / "c").exists()


def test_a_cut_with_overlapping_tiles_is_read_as_the_same_picture(project, tmp_path):
    # The published cut may be made with --overlap 1 (tiles then repeat a pixel of their neighbours): the
    # crops must come out the same as from tiles without it
    import pyvips

    meta = json.loads((project.tiles / "map.json").read_text())
    full = stitched(project.tiles, meta)
    lapped = tmp_path / "output" / AREA / "tiles" / "o1"
    lapped.mkdir(parents=True)
    arr = np.asarray(full)
    pyvips.Image.new_from_memory(arr.tobytes(), full.width, full.height, 3, "uchar").copy(interpretation="srgb").dzsave(
        str(lapped / "map"), tile_size=512, overlap=1, layout="dz", suffix=".webp[lossless]")
    (lapped / "map.json").write_text(json.dumps({**meta, "version": "o1", "overlap": 1}))
    with Image.open(lapped / "map_files" / "13" / "1_1.webp") as tile:
        assert tile.size == (514, 514)
    plain, over = images.Cut(project.tiles), images.Cut(lapped)
    for box in ((0, 0, 700, 600), (500, 500, 40, 40), (3000, 2000, 1200, 630), (7600, 4700, 592, 420)):
        assert np.array_equal(np.asarray(plain.region(*box)), np.asarray(over.region(*box))), box
        assert np.array_equal(np.asarray(plain.region(*box)), np.asarray(full.crop((box[0], box[1], box[0] + box[2], box[1] + box[3])))), box
    assert images.images(lapped) == images.images(project.tiles)
    # Off the map's edge: the map's own background colour, not black
    edge = plain.region(vs.WIDTH - 10, 100, 20, 4)
    assert edge.getpixel((15, 0)) == vs.BACKGROUND and edge.getpixel((0, 0)) == full.getpixel((vs.WIDTH - 10, 100))


# --- the tiles of a pyramid, and the addresses the pages can ask for ----------------------------------------------

def test_the_pyramids_tiles_are_named_as_the_tile_builder_cuts_them(project):
    meta = json.loads((project.tiles / "map.json").read_text())
    there = sorted(f"{p.parent.name}/{p.stem}" for p in project.tiles.glob("map_files/*/*.webp"))
    assert sorted(build.pyramid_tiles(meta["width"], meta["height"], meta["tile_size"])) == there and len(there) == 226
    masks = sorted(f"{p.parent.name}/{p.stem}" for p in project.overlay.glob("occlusion_files/*/*.png"))
    assert sorted(build.pyramid_tiles(vs.WIDTH, vs.HEIGHT, 512, tv.MASK_LEVELS)) == masks and len(masks) == 212
    # A picture whose sides are not powers of two: sizes round up level by level
    assert build.pyramid_tiles(1000, 300, 512) == ["0/0_0", "1/0_0", "2/0_0", "3/0_0", "4/0_0", "5/0_0", "6/0_0", "7/0_0",
                                                   "8/0_0", "9/0_0", "10/0_0", "10/1_0"]


def test_the_assembled_site_in_a_browser_asks_only_for_what_the_check_counted(assembled, tmp_path):
    # The check's list of "every address the pages can ask for" is this script's reading of the pages. Here
    # the pages themselves are opened, from the assembled folder on a loopback server, with a trolley in
    # the (made-up) live answer so that the vehicle layer loads its files: everything they ask is on that
    # list, is a file of the folder or one of the two live addresses, and goes to no other host
    from playwright.sync_api import sync_playwright

    out = assembled.out
    counted = {path for _, path in build.page_addresses(out, build.plan(VERSION, SITE, root=assembled.project.root, viewer=assembled.project.viewer,
                                                                        worker=assembled.project.worker,
                                                                        places_list=assembled.project.folder / "places_list.json",
                                                                        places_notes=assembled.project.folder / "no_notes.toml"))}
    files = {"/" + f for f in files_in(out)}
    with vs.serve(out) as base, sync_playwright() as p:
        browser = vs.launch(p)
        ctx = browser.new_context(viewport={"width": 1280, "height": 800}, reduced_motion="reduce")
        asked, failed, errors = [], [], []
        ctx.on("request", lambda r: asked.append(r.url))
        ctx.on("requestfailed", lambda r: None if "ERR_ABORTED" in (r.failure or "") else failed.append((r.url, r.failure)))
        now = int(time.time())
        trolley = tv.vehicle("tv", "D1", 9001, tv.START)
        ctx.route("**/output/live/vehicles.json", lambda route: route.fulfill(status=200, content_type="application/json",
                                                                              body=json.dumps({"fetched": now, "vehicles": [trolley]})))
        ctx.route("**/output/live/weather.json", lambda route: route.fulfill(status=200, content_type="application/json",
                                                                             body=json.dumps({**tv.QUIET, "fetched": now})))
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{base}/")                                   # the front door leads to the map
        page.wait_for_url(f"{base}/viewer/")
        vs.wait_for_map(page)
        page.wait_for_function("(document.querySelector('.transit-layer')?.transitItems ?? []).length === 1")
        assert page.title() == "Pixel Media: Media Borough, Pennsylvania"
        assert page.locator("#kind").is_hidden() and page.locator("#note").is_hidden()          # no badge beside the title
        assert page.locator("#transit-status").inner_text().startswith("One SEPTA vehicle on the map; updated at ")
        assert page.evaluate("document.querySelector('link[rel=canonical]').href") == f"{SITE}/viewer/"
        # A place answers from the folder's own file of places (the hall of the test map, clear of the trolley)
        page.mouse.click(*tv._on_screen(3640, 2560, at=tv.START, z=0.5))
        page.wait_for_function("document.querySelector('.place-card:not([hidden]) .place-name')?.textContent === 'Test Hall'")
        page.keyboard.press("Escape")
        page.click("#zoom-in")
        page.wait_for_function(f"({vs.VIEW})().z > 0.79")
        vs.wait_for_map(page)
        page.click("#credits-summary")
        page.click("#about-link")
        page.wait_for_url(f"{base}/viewer/about.html")
        page.wait_for_function("document.querySelectorAll('#data-credits li').length > 0")
        assert page.locator("#kind").inner_text().lower() == "ai-generated illustration"
        assert page.locator("#map-version").inner_text().startswith(f"Map version {VERSION}, built ")
        page.click("a[href='LICENSE.txt']")
        page.wait_for_url(f"{base}/viewer/LICENSE.txt")
        assert "Permission is hereby granted, free of charge" in page.locator("body").inner_text()
        assert page.request.get(f"{base}/no/such/address").status == 404
        # A browser that shows a file that is no page, as the licence text just now, asks the root for an
        # icon by itself: there is one, the site's own; and what the licence text at the root names is
        # answered from there, as what the one beside the pages names is answered from beside it
        icon = page.request.get(f"{base}/favicon.ico")
        assert icon.status == 200 and icon.body() == (out / "viewer" / "favicon.ico").read_bytes()
        for at in (f"{base}/", f"{base}/viewer/"):
            named = named_paths(page.request.get(f"{at}LICENSE.txt").text())
            assert len(named) == 2 and [page.request.get(at + name).status for name in named] == [200, 200], at
        ctx.close()
        browser.close()
    host = urllib.parse.urlparse(base).netloc
    assert [u for u in asked if urllib.parse.urlparse(u).netloc != host] == [] and failed == [] and errors == []
    paths = {urllib.parse.urlparse(u).path for u in asked} - {"/"}        # "/" is where the visitor came in: no page asks for it
    assert {"/output/live/vehicles.json", "/output/live/weather.json"} <= paths
    assert any("/occlusion_files/" in p for p in paths) and sum("/map_files/" in p for p in paths) > 20
    # Every tile address carried the build's stamp, which is what lets tiles be kept for a year
    stamps = {urllib.parse.urlparse(u).query for u in asked if "/map_files/" in u or u.endswith("map.dzi") or "map.dzi?" in u}
    assert stamps == {"b=b1d2c3a4e5f6"}
    # ... and every mask tile's address and every route file's carried the stamp its description has of
    # it (round VR2: a browser that holds an earlier upload's files asks for these; tests/test_stamps.py),
    # while the two descriptions, which the page asks the server about every time, and the sprites did not
    carried = assembled.report["stamps"]
    assert {urllib.parse.urlparse(u).query for u in asked if "/occlusion_files/" in u} == {f"v={carried['mask tiles']}"}
    assert {urllib.parse.urlparse(u).query for u in asked if "/routes/" in u} == {f"v={carried['route files']}"}
    assert {urllib.parse.urlparse(u).query for u in asked
            if urllib.parse.urlparse(u).path.endswith(("/routes.json", "/occlusion.json", "/sprites.json", "/sprites.png"))} == {""}
    for path in paths:
        assert path in counted, path
        assert path in LIVE or path in files or path.rstrip("/") + "/index.html" in files, path
