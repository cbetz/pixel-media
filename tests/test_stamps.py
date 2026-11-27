"""Round VR2, the stamps: a visitor who comes back gets the uploaded build at once.

A site sends the route files to be kept for an hour and the mask tiles for a day, under addresses that do
not change when the files do. After an upload a browser that had been on the site drew with the route files
and mask tiles of the upload before, for up to an hour and a day, beside the new scripts. Now routes.json
and occlusion.json each carry a stamp of the files they stand for, of the files' own bytes
(pixelmedia.transit.stamp, written by scripts/35_build_transit.py and scripts/36_build_occlusion.py); the
page asks the server about those two every time and puts the stamp into the address of every route file
and mask tile (viewer/transit.js); the site's assembly holds each stamp to its files (tests/test_site.py).

Three parts. The stamp itself and the two builds that write it, on the made-up towns of
tests/test_transit.py, tests/test_occlusion_build.py and tests/test_decks.py. Then the page, in a browser
that KEEPS what it is given: a host made here answers every file with the lifetime the site's own _headers
gives its path (scripts/45_build_site.py), an ETag, and 304 for a request that names it, as the site's host
does, and takes no notice of an address's query, as the lead found the site's host does not. No request is
answered inside the browser in these tests (that would switch the browser's cache off): the feed's file is
a file of the host. Nothing leaves 127.0.0.1, and no built file of the project is read.

The stamps of the page tests are worked out here by hand, not by the module: on the code as it was before
this round those tests then fail by what the page does, not for want of a function.
"""

import contextlib
import hashlib
import importlib.util
import json
import threading
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

import test_occlusion_build as tob
import test_transit as tt
import test_viewer as tv
import viewer_site as vs
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT
from test_decks import bridge  # noqa: F401  (a fixture: a road's bridge over two tracks)
from test_occlusion_build import cut  # noqa: F401  (a fixture: a cut and its mask frames)
from test_transit import town  # noqa: F401  (a fixture: a cut and a timetable)
from test_viewer import browser  # noqa: F401  (a fixture: one Chromium for the module)

AREA, VERSION = tv.DEFAULT_AREA, tv.DEFAULT_VERSION
SITE = "https://map.example.org"


def _script(name):
    spec = importlib.util.spec_from_file_location(name[3:-3], REPO_ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def by_hand(folder, names):
    """The stamp of the files `names` under `folder`, worked out here as the module says it is made: the
    first 16 hex digits of the SHA-256 of one line a file, in the order of the names as text, each line
    "<SHA-256 of the file's bytes>  <name>" and a line feed."""
    lines = "".join(f"{hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names))
    return hashlib.sha256(lines.encode()).hexdigest()[:16]


def tiles_of(overlay):
    return sorted(p.relative_to(overlay).as_posix() for p in (Path(overlay) / "occlusion_files").rglob("*.png"))


# --- the stamp ----------------------------------------------------------------------------------------------

def test_the_stamp_is_of_the_files_own_bytes_and_names_in_one_order(tmp_path):
    files = {"routes/MED.json": b'{"route":"MED"}', "routes/110.json": b'{"route":"110"}', "routes/D1.json": b"{}"}
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(data)
    stamp = tr.stamp(files)
    assert stamp == by_hand(tmp_path, files) and len(stamp) == tr.STAMP_DIGITS == 16 and set(stamp) <= set("0123456789abcdef")
    # the same from the files on disk, and whatever order they are given in
    assert tr.stamp({name: tmp_path / name for name in reversed(list(files))}) == stamp
    # written down once (it is what `shasum -a 256 routes/110.json routes/D1.json routes/MED.json | shasum -a 256`
    # prints for these three files), so that a change of the method is seen as one
    assert stamp == "1883030382a6db71"
    # one byte of one file, a file more, a file less, the same bytes under another name: another stamp each
    others = [{**files, "routes/D1.json": b"{ }"}, {**files, "routes/118.json": b"{}"},
              {k: v for k, v in files.items() if k != "routes/D1.json"},
              {**{k: v for k, v in files.items() if k != "routes/D1.json"}, "routes/D2.json": b"{}"}]
    assert len({stamp, *(tr.stamp(o) for o in others)}) == 5
    # two files that swap their bytes are other files: the stamp is of which file holds what
    assert tr.stamp({"a": b"1", "b": b"2"}) != tr.stamp({"a": b"2", "b": b"1"})
    assert tr.stamp({}) == hashlib.sha256(b"").hexdigest()[:16]


# --- the route build ------------------------------------------------------------------------------------------

def test_the_route_build_writes_the_stamp_of_its_route_files(town, capsys):  # noqa: F811
    root, gtfs = town
    build = tt._script("35_build_transit.py")
    args = ["--version", "t9", "--root", str(root), "--gtfs", str(gtfs)]
    build.main([*args, "--no-tracks"])
    out = root / "output" / "media" / "transit" / "v202611010"
    first = tt._files(out)
    index = json.loads(first["routes.json"])
    names = [name for name in first if name != "routes.json"]
    assert names == ["routes/110.json", "routes/D1.json", "routes/MED.json"]
    # of the route files as they lie on disk, every one of them and nothing else; said in the file and aloud
    assert index["stamp"] == by_hand(out, names) == tr.stamp({name: first[name] for name in names})
    assert "routes/<route>.json?v=<stamp>" in index["stamp_about"]
    assert f'stamp of the 3 route files (routes.json "stamp"): {index["stamp"]}' in capsys.readouterr().out
    # a build that changes nothing gives the same bytes again, the stamp among them
    build.main([*args, "--no-tracks"])
    assert tt._files(out) == first
    # another line for the train (its shape moved onto a mapped track): its file changes, and the stamp with
    # it; the files that did not change are the same bytes under another stamp
    tracks = root / "rail_overpass.json"
    track = tt._local(*tt._lonlat([(2400, 5300), (2720, 5030), (4020, 4130), (6500, 4005)]))
    tracks.write_text(json.dumps({"elements": [tt._way(track, railway="rail", usage="main")]}))
    build.main([*args, "--tracks", str(tracks)])
    second = tt._files(out)
    assert [name for name in names if second[name] != first[name]] == ["routes/MED.json"]
    moved = json.loads(second["routes.json"])
    assert moved["stamp"] != index["stamp"] and moved["stamp"] == by_hand(out, names)


# --- the mask build -------------------------------------------------------------------------------------------

def test_the_mask_build_writes_the_stamp_of_its_tiles(cut, capsys):  # noqa: F811
    tob.occ.main(["--version", "t9", "--root", str(cut)])
    out = cut / "output" / "media" / "overlays" / "t9"
    first = tob._files(out)
    info = json.loads(first["occlusion.json"])
    names = tiles_of(out)
    # of every tile the pages can ask for, as it lies on disk; not of the .dzi, which no page asks for
    assert len(names) == 212 and info["stamp"] == by_hand(out, names)
    assert "occlusion_files/<level>/<col>_<row>.png?v=<stamp>" in info["stamp_about"]
    assert f'stamp of the 212 mask tiles (occlusion.json "stamp"): {info["stamp"]}' in capsys.readouterr().out
    tob.occ.main(["--version", "t9", "--root", str(cut)])
    assert tob._files(out) == first
    # one mask frame changes: the tiles it falls on change, and the stamp with them
    frame = cut / "output" / "media_borough" / "masks" / "frame_04_04.png"
    Image.new("RGB", (vs.CELL, vs.CELL), (255, 255, 255)).save(frame)
    tob.occ.main(["--version", "t9", "--root", str(cut)])
    again = json.loads((out / "occlusion.json").read_text())
    assert again["stamp"] != info["stamp"] and again["stamp"] == by_hand(out, tiles_of(out))


def test_the_masks_stamp_is_of_the_tiles_with_the_decks_painted_in(bridge):  # noqa: F811
    # The cover of a bridge is painted into the tiles after they are cut: the stamp is of the tiles as they
    # are served, so masks with a cover and masks without one are never taken for each other
    tob.occ.main(["--version", "t9", "--root", str(bridge.root), "--no-under"])
    plain = json.loads((bridge.out / "occlusion.json").read_text())
    assert "under" not in plain and plain["stamp"] == by_hand(bridge.out, tiles_of(bridge.out))
    tob.occ.main(["--version", "t9", "--root", str(bridge.root)])
    built = json.loads((bridge.out / "occlusion.json").read_text())
    assert built["under"]["tiles"] and built["stamp"] == by_hand(bridge.out, tiles_of(bridge.out))
    assert built["stamp"] != plain["stamp"]


# --- the page, in a browser that keeps what it is given ----------------------------------------------------------

@contextlib.contextmanager
def host(root, age=0):
    """`root` on 127.0.0.1 as the site's host serves the site: every file with the Cache-Control that the
    site's own _headers gives its path (scripts/45_build_site.py headers_file: the lifetimes are read from
    the script, not written here again), an ETag of its bytes, and 304 without a body for a request that
    names that ETag. The query of an address is not looked at. The two live files are sent as the site's
    function sends them (no-store); a path without a rule as the host sends it (asked again every time).

    Yields .base, .log ([{"path", "query", "status"}] of every request, to be cleared by the test), and
    .age: seconds sent as the Age header of every answer, as if the answer had been kept that long on the
    way. A browser reckons a file's age from it, so with .age = 3660 a file is, to the browser, one it was
    given 61 minutes ago: the tests' way of letting an hour pass."""
    site = _script("45_build_site.py")
    rules = site.header_rules(site.headers_file(AREA, VERSION, SITE, False))
    state = SimpleNamespace(root=Path(root), log=[], age=age, base=None)

    class Handler(vs._Handler):
        # As the site's host answers. (And a browser names an ETag again only if it came in an HTTP/1.1
        # answer: to the standard library's HTTP/1.0 it would send no If-None-Match at all.)
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            parts = urllib.parse.urlsplit(self.path)
            rel = urllib.parse.unquote(parts.path).lstrip("/")
            file = state.root / rel
            if ".." in rel.split("/") or not file.is_file():
                state.log.append({"path": parts.path, "query": parts.query, "status": 404})
                return self.send_error(404)
            body = file.read_bytes()
            etag = f'"{hashlib.sha256(body).hexdigest()[:32]}"'
            status = 304 if self.headers.get("If-None-Match") == etag else 200
            state.log.append({"path": parts.path, "query": parts.query, "status": status})
            said = [h.split(":", 1) for pattern, hs in rules if site.rule_matches(pattern, SITE, parts.path) for h in hs]
            if not any(name.lower() == "cache-control" for name, _ in said):
                said.append(("Cache-Control", "no-store" if "/output/live/" in parts.path else "public, max-age=0, must-revalidate"))
            self.send_response(status)
            self.send_header("ETag", etag)
            for name, value in said:
                if name.lower() != "content-type":
                    self.send_header(name, value.strip())
            if state.age:
                self.send_header("Age", str(state.age))
            if status == 200:
                self.send_header("Content-Type", self.guess_type(str(file)))
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if status == 200:
                self.wfile.write(body)

    server = vs._Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


TRAIN = (3500, 3000)                     # where the one train of the feed's file reports itself, map px
FAR = (3800, 2700, 4000, 2900)           # a building away from the train (the viewer tests' own)
OVER = (3440, 2960, 3560, 3060)          # a building that stands in front of the train wherever its track lies


def upload(root, *, track, building, stamped=True, stamp=None):
    """A build's files written into the site at `root`, over the ones that are there, as an upload does:
    the train's track at map px y `track`, the mask tiles with the one building `building`, and the two
    descriptions, each with the stamp of its files (stamped=False: without one, as the files that were
    published before this round; stamp: this value as it stands, whatever the files are). Returns
    {"routes": the stamp of the route files, "masks": of the mask tiles}, worked out by hand."""
    transit, overlay = root / "output" / AREA / "transit" / tv.GTFS, root / "output" / AREA / "overlays" / VERSION
    (transit / "routes" / "MED.json").write_text(json.dumps(
        {"route": "MED", "shapes": [{"id": "rail-east", "pts": [2600, track, 4400, track], "tunnels": []}]}))
    for level in tv.MASK_LEVELS:        # as tests/test_viewer.py write_layers cuts them
        shrink = 2 ** (max(tv.MASK_LEVELS) - level)
        x0, y0, x1, y1 = (v // shrink for v in building)
        for ty in range(-(-vs.HEIGHT // shrink // 512)):
            for tx in range(-(-vs.WIDTH // shrink // 512)):
                tile = Image.new("1", (min(512, vs.WIDTH // shrink - 512 * tx), min(512, vs.HEIGHT // shrink - 512 * ty)), 0)
                ImageDraw.Draw(tile).rectangle([x0 - 512 * tx, y0 - 512 * ty, x1 - 512 * tx - 1, y1 - 512 * ty - 1], fill=1)
                tile.save(overlay / "occlusion_files" / str(level) / f"{tx}_{ty}.png")
    found = {"routes": by_hand(transit, [f"routes/{r}.json" for r in tv.ROUTES]), "masks": by_hand(overlay, tiles_of(overlay))}
    for path, own in ((transit / "routes.json", found["routes"]), (overlay / "occlusion.json", found["masks"])):
        d = json.loads(path.read_text())
        d.pop("stamp", None)
        if stamped or stamp is not None:
            d["stamp"] = own if stamp is None else stamp
        path.write_text(json.dumps(d))
    return found


@pytest.fixture
def town_site(tmp_path):
    """A site as the viewer tests make theirs (the pages, a made-up map of the default version, its vehicle
    files), with one train in the feed's file, on a host that keeps the site's lifetimes."""
    root = tmp_path / "site"
    root.mkdir()
    vs.link_viewer(root)
    vs.write_map(root, VERSION, name=AREA)
    tv.write_layers(root, VERSION)
    (root / "output" / "live" / "vehicles.json").write_text(json.dumps(tv.feed(tv.vehicle("rr", "Media/Wawa", "T1", TRAIN, cars=1))))
    with host(root) as served:
        yield SimpleNamespace(root=root, host=served, map=f"{served.base}/viewer/index.html#x={TRAIN[0]}&y={TRAIN[1]}&z=1.000")


def visit(ctx, site):
    """One visit of the map page in a new tab of the browser context `ctx`, which keeps what it was given
    on its earlier visits: the page with the train drawn and the mask tiles of its view there. Returns
    {"y": the map px row the train is drawn on, "hidden": whether a building of the mask hides its middle,
    "asked": what the host was asked in this visit, "errors": the page's}."""
    del site.host.log[:]
    page, errors = ctx.new_page(), []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(site.map)
    tv._wait(page)
    page.wait_for_function(f"({tv.VEHICLES})().length === 1")
    # ... and until every mask tile of the view has come (from the host or from what the browser kept) and
    # two frames have been drawn with them
    page.wait_for_function("performance.getEntriesByType('resource').filter((e) => e.name.includes('/occlusion_files/')).length >= 8")
    page.wait_for_load_state("networkidle")
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    v, = page.evaluate(tv.VEHICLES)
    hidden = page.evaluate(tv.PIXEL, [v["sx"], v["sy"]])[3] == 0
    page.close()
    return {"y": round(v["y"]), "hidden": hidden, "asked": list(site.host.log), "errors": errors}


def layer_files(asked):
    """Of what a visit asked the host: the vehicle layer's built files, {path below output/<area>/: [(query, status)]}."""
    out = {}
    for a in asked:
        if "/transit/" in a["path"] or "/overlays/" in a["path"]:
            out.setdefault(a["path"].split(f"/output/{AREA}/", 1)[1], []).append((a["query"], a["status"]))
    return out


def new_context(browser):  # noqa: F811
    """A browser context that keeps what it is given, as a visitor's browser does: nothing is answered
    inside it (a route would switch its cache off)."""
    return browser.new_context(viewport={"width": 1280, "height": 800}, reduced_motion="reduce")


@pytest.mark.parametrize("before", ["files without a stamp, as published before this round", "files with a stamp"])
@pytest.mark.parametrize("age", [0, 360, 3660], ids=["at once", "after 6 minutes", "after 61 minutes"])
def test_a_browser_that_comes_back_after_an_upload_draws_with_the_uploaded_files(browser, town_site, before, age):  # noqa: F811
    site, routes, masks = town_site, f"transit/{tv.GTFS}/routes", f"overlays/{VERSION}/occlusion_files"
    old = upload(site.root, track=3000, building=FAR, stamped=before == "files with a stamp")
    site.host.age = age              # what the browser is given now is, to it, `age` seconds old when it comes back
    ctx = new_context(browser)
    first = visit(ctx, site)
    assert (first["y"], first["hidden"], first["errors"]) == (3000, False, [])
    was = "" if before != "files with a stamp" else f"v={old['routes']}"
    assert layer_files(first["asked"])[f"{routes}/MED.json"] == [(was, 200)]
    # The upload: the track 10 px farther south, a building in front of the train, and the descriptions with
    # the stamps of these files
    site.host.age = 0
    new = upload(site.root, track=3010, building=OVER)
    assert new["routes"] != old["routes"] and new["masks"] != old["masks"]
    back = visit(ctx, site)
    asked = layer_files(back["asked"])
    # The train is on the new track and behind the new building: no file of the upload before was drawn
    # with. (Before this round: on the old track for an hour, in front of the building for a day.)
    assert (back["y"], back["hidden"], back["errors"]) == (3010, True, []), (back["y"], back["hidden"], asked)
    # The route file and every mask tile were asked for under the new stamps, and under no other address
    assert asked[f"{routes}/MED.json"] == [(f"v={new['routes']}", 200)]
    tiles = {path: got for path, got in asked.items() if path.startswith(masks)}
    assert len(tiles) >= 8 and all(got == [(f"v={new['masks']}", 200)] for got in tiles.values()), tiles
    ctx.close()


def test_a_visit_asks_the_two_descriptions_every_time_and_nothing_else_twice(browser, town_site):  # noqa: F811
    site = town_site
    stamps = upload(site.root, track=3000, building=FAR)
    ctx = new_context(browser)
    first = layer_files(visit(ctx, site)["asked"])
    transit, overlay = f"transit/{tv.GTFS}", f"overlays/{VERSION}"
    tiles = sorted(path for path in first if path.startswith(f"{overlay}/occlusion_files/"))
    # A first visit: each file once, in full; the two descriptions and the sprites by their plain names, the
    # route file and the mask tiles of the view with their description's stamp
    assert len(tiles) >= 8 and first == {
        f"{transit}/routes.json": [("", 200)], "transit/sprites.json": [("", 200)], "transit/sprites.png": [("", 200)],
        f"{overlay}/occlusion.json": [("", 200)], f"{transit}/routes/MED.json": [(f"v={stamps['routes']}", 200)],
        **{path: [(f"v={stamps['masks']}", 200)] for path in tiles}}
    # A visit a moment later, nothing uploaded: the two descriptions are asked again and answered without
    # a body (304: nothing changed); the sprites, the route file and the tiles are not asked for at all
    again = visit(ctx, site)
    assert (again["y"], again["hidden"], again["errors"]) == (3000, False, [])
    assert layer_files(again["asked"]) == {f"{transit}/routes.json": [("", 304)], f"{overlay}/occlusion.json": [("", 304)]}
    ctx.close()


NO_STAMPS = {"none, as in the files published before this round": None, "a number": 12345, "a list": ["abc"],
             "an empty text": "", "a text with a space": "abc def", "a text that would add to the query": "abc&x=1",
             "a text with a slash": "../abc", "a text of 65 letters": "a" * 65, "the right stamp and a line feed": "0123456789abcdef\n"}


def test_a_description_without_a_stamp_or_with_one_that_is_no_plain_word_is_used_as_ever(browser, town_site):  # noqa: F811
    site = town_site
    for i, (name, value) in enumerate(NO_STAMPS.items()):
        # another track each time: the route file the page draws with is the one that is there now
        upload(site.root, track=3000 + 2 * i, building=FAR, stamped=False, stamp=value)
        ctx = new_context(browser)
        got = visit(ctx, site)
        ctx.close()
        asked = layer_files(got["asked"])
        assert (got["y"], got["hidden"], got["errors"]) == (3000 + 2 * i, False, []), name
        assert {query for path, answers in asked.items() for query, _ in answers} == {""}, (name, asked)
        assert f"transit/{tv.GTFS}/routes/MED.json" in asked and any("/occlusion_files/" in path for path in asked), name


def test_a_stamp_that_is_a_plain_word_is_put_into_the_addresses_as_it_stands(browser, town_site):  # noqa: F811
    # Letters, digits, "-", "_" and ".": the build writes 16 hex digits, and the page takes any such word
    site = town_site
    for value in ("0123456789abcdef", "Build-7_a.2"):
        upload(site.root, track=3000, building=FAR, stamp=value)
        ctx = new_context(browser)
        asked = layer_files(visit(ctx, site)["asked"])
        ctx.close()
        assert asked[f"transit/{tv.GTFS}/routes/MED.json"] == [(f"v={value}", 200)], value
        assert {q for path, answers in asked.items() if "/occlusion_files/" in path for q, _ in answers} == {f"v={value}"}, value
