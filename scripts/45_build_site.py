"""Put together the folder that is uploaded as the site, and check it.

    PM_AREA=media_borough .venv/bin/python scripts/45_build_site.py --version v1
        --site-url https://<the site's address> --out <a folder OUTSIDE the repository>
        [--root <where output/ lies>] [--index | --no-index]
    ... --check <an assembled folder>      # only the check, on a folder made earlier with the same options

(One command, shown here on three lines.)

Nothing is uploaded, and no account is touched: this writes one folder on
this machine, checks it, and prints what a person would run next.

WHAT THE SITE IS. The pages find everything by relative path, so the folder
keeps the repository's layout, viewer/ and output/ side by side:

    viewer/                      the pages and their scripts (VIEWER_FILES: a fixed list), with the three
                                 site images cut from the published version (scripts/34_site_images.py)
    output/<map>/tiles/<v>/      map.json, map.dzi and every tile the pyramid has
    output/<map>/overlays/<v>/   the building masks the vehicle layer hides vehicles behind
    output/<map>/transit/        route shapes of the timetable release the pages name, and the sprites
    output/<map>/places/<v>/     places.json, the public places the map page answers from, where the
                                 pages name the version's places (viewer/mapfile.js PLACES_CUTS)
    _worker.js, _routes.json     the host's function for the two live addresses, and the list of
                                 addresses it runs for (worker/site-live.js, worker/site-routes.json)
    _headers, _redirects         cache lifetimes, and whether robots may index; "/" leads to /viewer/
    index.html, 404.html, robots.txt, LICENSE.txt, favicon.ico

and NOTHING ELSE: no other cut, no preview, no file under output/live/ (the
function answers those two addresses, and a file there would be served in its
place), no hidden file, nothing else of the project. The folder is put
together from that list, never by copying a folder as it lies.

Two files at the root are copies of files of viewer/. LICENSE.txt is
viewer/LICENSE.txt with the paths it names written as they are seen from the
root (viewer/vendor/... where the copy beside the pages says vendor/...) and
nothing else changed: each text names its files from where it lies.
favicon.ico is the icon cut from the published version, the bytes
viewer/favicon.ico of the assembled folder has (never the repository's
placeholder): a browser that shows a file of the site that is no page, the
licence text or a JSON file, asks the root for /favicon.ico, and without one
it is given the 404 page.

ROBOTS (--index or --no-index; --no-index is the default). robots.txt is the
same with both: robots may fetch every page and file, and are asked to leave
the two live addresses alone, which cost a function request each. What the
setting decides is one header in _headers:

    --no-index   every static answer says "X-Robots-Tag: noindex": robots may read the pages, so a link
                 preview can show its card, and are told not to list them in an index.
    --index      no such header on the site's own address: the site may be indexed. (Where the site has
                 a name of its own, the project's pages.dev name still says noindex, so that one address
                 is indexed and not two.)

robots.txt does not say "Disallow: /" beside the header, as it did at first: a
robot that obeys that line fetches no page, so it never reads the header that
keeps the page out of its index, and a link-preview robot that obeys it has
no card to show.

WHAT IS REFUSED, before anything is written: a version that is not the one the
pages open by default; a map with a note, or a preview; a version that is not
frozen (scripts/26_freeze_map.py) or whose files no longer hash to the frozen
manifest, by the freeze tool's own method; a hidden file or any other file in
the version's folder that the pages never ask for; a version the pages do not
name among the cuts with vehicle files, or one whose masks are missing; a file
in viewer/ that is not on the list; an address that is not a plain https host;
a target inside the repository, or one that exists.

THE HOST. A static-site project of the kind the host calls Pages, uploaded as
a folder ("direct upload"). What its documentation says, read Nov. 26, 2026:

- A file _worker.js in the folder is the site's function ("advanced mode"),
  and _routes.json says for which addresses it runs; every other request is a
  static file, and "requests to static assets are free and unlimited".
  https://developers.cloudflare.com/pages/functions/advanced-mode/
  https://developers.cloudflare.com/pages/functions/routing/#functions-invocation-routes
- "/contact.html will be redirected to /contact, and /about/index.html will
  be redirected to /about/": so the map page's address is <site>/viewer/ and
  the about page's is <site>/viewer/about, and those are the addresses the
  link-preview tags carry. Without a top-level 404.html the host "serves the
  root (/) for any incoming path that does not correspond to a static asset":
  hence 404.html.
  https://developers.cloudflare.com/pages/configuration/serving-pages/
- _redirects: "[source] [destination] [code?]", and "Redirects are always
  followed, regardless of whether or not an asset matches the incoming
  request"; they "are not applied to requests served by Pages Functions", and
  "/" is not one of the function's addresses. So "/ /viewer/ 302" answers the
  front door without a function request. index.html says the same for a
  server that knows no _redirects file (the loopback trial). A second rule
  sends /viewer on to /viewer/ (REDIRECTS says why).
  https://developers.cloudflare.com/pages/configuration/redirects/
- _headers: a block per path, "up to 100 header rules", 2,000 characters a
  line; a request that matches several rules gets all their headers, and a
  header set twice is "joined with a comma", so no path here is given
  Cache-Control by two rules. The rules "are not applied to responses
  generated by Pages Functions": the function sets its own.
  https://developers.cloudflare.com/pages/configuration/headers/
- 20,000 files a site and 25 MiB a file on the free plan.
  https://developers.cloudflare.com/pages/platform/limits/

CACHE LIFETIMES (_headers), and why:

    tiles                    one year, immutable. A published version is never cut again (it is frozen),
                             and every tile address carries ?b=<build id> (viewer.js; a map.json without a
                             build id is refused).
    mask tiles               one day. The masks are not part of the freeze, and
                             scripts/36_build_occlusion.py replaces an overlay that is there. The page
                             asks for each tile as <tile>?v=<stamp>, the stamp occlusion.json carries of
                             the tiles' own bytes (transit.js; THE STAMPS below), so masks built again
                             reach a returning visitor with the next occlusion.json. Still a day and not
                             a year: the host answers any ?v= with the file it has, so a page left open
                             over an upload can be given a new tile under the old stamp, and a day is
                             the most that can cost (MASKS; tests/test_site.py holds the two together).
    map.json, map.dzi        5 minutes. Small, and the page asks the server about map.json on every load.
    occlusion.json           5 minutes, and the page asks the server about it on every load, as it does
                             about routes.json (transit.js, cache "no-cache"): they carry the stamps.
    transit/                 1 hour: changes with the timetable, a few times a year. The route files
                             are asked for as <file>?v=<stamp>, the stamp routes.json carries of them;
                             the sprites carry none.
    places.json              5 minutes, and the pages ask the server about it whenever they read it
                             (places.js, about.js: cache "no-cache").
    viewer/                  5 minutes: no file name carries a version, and a long life would let a
                             browser run old and new scripts side by side after a change.
    everything else          the host's own default (asked again every time).

THE STAMPS. A browser keeps a route file for an hour and a mask tile for a day
under an address that does not change when the file does. So routes.json and
occlusion.json each carry a stamp of the files they stand for, of the files'
own bytes (pixelmedia.transit.stamp, written by scripts/35_build_transit.py
and scripts/36_build_occlusion.py), the page asks the server about those two
on every load and puts the stamp into the address of every route file and
mask tile. A returning visitor then draws with the uploaded build's route
files and mask tiles at the latest when the browser has the uploaded scripts
(5 minutes), not an hour or a day later. Two things the stamps do NOT give:
(a) The scripts carry no stamp and are kept for 5 minutes, while the two
    descriptions are asked about on every load. So from the upload AFTER the
    first stamped one on (the scripts before that one read no stamp), a
    browser that was on the site in the last 5 minutes draws the NEW route
    files and mask tiles with the scripts it still holds, until those are
    asked again. An upload's files must therefore be readable by the scripts
    of the upload before it, and that mix is to be tried before an upload.
(b) The host answers any ?v= with the file it has. A page that is open while
    an upload lands asks for what it has not shown yet under the stamp it
    holds and is given the new file, which it draws beside the old ones and
    which its browser keeps under the OLD stamp (a mask tile for a day, a
    route file for an hour). After a rollback to the very build before, that
    browser is told that neither description changed, and may draw single
    files of the withdrawn upload for that long. This is why the mask tiles'
    lifetime stays a day and is not made a year.
And all of it holds only while each stamp IS the hash of the files beside
it: the check finds a description without a stamp, with one that is not what
the build writes, and with one its files do not hash to (a file changed or
copied in after the build: a stale stamp would keep the upload before in
browsers, and files of two builds would be drawn together). The stamps are
printed and written into the report (THE CHECK, below, is where).

THE CHECK, on the assembled folder, written as <folder>.check.json beside it
(never inside it): the file list is exactly the expected one and every file
has the bytes it should (a copy equals its source, the tiles hash to the
frozen manifest); the host's limits; no e-mail-like string, no home or other
local path, no word of the project's authors line, no session link in any
text file; no hidden data in a picture (see hidden_data); none of the words
the page tests forbid in the pages; every address the pages can ask for is a
file of the folder or one of the two live addresses; every path a licence
text names is a file of the folder, seen from where that text lies. If
anything is found the folder is removed, so that nothing that looks ready is
left behind, and the report says what was found.

The site's own address (--site-url) is the one place where a word of the
authors line may stand: the owner chooses the address, and the pages' tags
must carry it. It is taken out of a text before those words are looked for,
as an address ("https://<host>") and nowhere else, so the same word anywhere
else in the folder is still a finding.

The report also says which folders the pages, the function and output/ were
taken from, and says so plainly where one of them is not the repository's
own (--root, --viewer, --worker: tests and trials).
"""

import argparse
import datetime
import hashlib
import html.parser
import importlib.util
import json
import math
import os
import posixpath
import re
import shutil
import struct
import tomllib
import urllib.parse
from pathlib import Path

from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT

# --- what goes up -----------------------------------------------------------------------------

# The viewer's files a site is given. A fixed list: a file that appears in viewer/ is not published
# until somebody puts its name here (tests/test_site.py holds this list to the folder).
VIEWER_FILES = (
    "index.html", "about.html", "viewer.css", "about.css", "live.css",
    "viewer.js", "mapfile.js", "projection.js", "geocode.js", "inertia.js", "about.js",
    "transit.js", "transit_core.js", "weather.js", "places.js", "places.css",
    "LICENSE.txt", "vendor/openseadragon.min.js", "vendor/LICENSE-openseadragon.txt",
)
# ... and the three images the pages link, which are cut from the published version and never
# copied from viewer/, where they are placeholders
SITE_IMAGES = ("og-image.jpg", "favicon.ico", "apple-touch-icon.png")
PAGES = ("index.html", "about.html")
# The host's function and its routes file: (file in worker/, name in the site)
HOST_FUNCTION = (("site-live.js", "_worker.js"), ("site-routes.json", "_routes.json"))
# The two licence texts of a site: the copy beside the pages, and the one at the root (root_licence)
LICENCE_TEXTS = ("viewer/LICENSE.txt", "LICENSE.txt")
# A path a licence text names: pieces of a path that end as a file of a site does (so "and/or" is
# none), with ./ or ../ in front or not, and not a part of an address on another host
LICENCE_PATH = re.compile(r"(?<![\w./@-])(?:\.{1,2}/)*(?:[\w-][\w.-]*/)*[\w-][\w.-]*"
                          r"\.(?:html|js|css|json|txt|md|xml|svg|dzi|webp|png|jpe?g|ico|gif)(?![\w-])")

# The host's limits for a site on the free plan (the module docstring names the pages)
MAX_FILES = 20_000
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_HEADER_RULES, MAX_HEADER_LINE = 100, 2_000
MAX_ROUTE_RULES, MAX_ROUTE_CHARS = 100, 100

# In front of every command of the upload tool that this script prints: the tool's own setting, with
# which it sends the host no usage reports (next_steps quotes the host's page)
NO_USAGE_REPORTS = "WRANGLER_SEND_METRICS=false"

YEAR = "public, max-age=31536000, immutable"
SHORT = "public, max-age=300"
HOUR = "public, max-age=3600"
DAY = "public, max-age=86400"
# Mask tiles: a day, not a year, though their addresses carry a stamp (the module docstring says why)
MASKS = DAY
# The stamp a description carries of its files, as the build writes it (pixelmedia.transit.stamp)
STAMP = re.compile(rf"[0-9a-f]{{{tr.STAMP_DIGITS}}}")

# --- what must not be in it ---------------------------------------------------------------------

# Words no page or script a visitor is given may hold: what was the other city's, and how its site
# was published. The same list as tests/test_viewer.py (test_site.py holds the two equal).
FORBIDDEN_IN_PAGES = ("goatcounter", "zgo.at", "pixelphilly.sstirling.com", "pixelmedia.invalid", "phila.gov",
                      "neighborhoods", "city hall", "center city", "jfk", "worker", "v18", "cloudflare", "bucket",
                      "el_schedule", "market-frankford", "broad street", "suburban station", "30th street",
                      "live=local")
# ... and what the about page's own words may not say (as written, capitals and all)
NOT_ON_ABOUT_PAGE = ("Worker", "bucket", "Cloudflare", "hosted", "El train", "Market-Frankford")

TEXT_SUFFIXES = {".html", ".js", ".css", ".json", ".txt", ".dzi", ".xml", ".svg", ".md"}
TEXT_NAMES = {"_headers", "_redirects"}
PICTURE_SUFFIXES = {".webp", ".png", ".jpg", ".jpeg", ".ico", ".gif"}
# The one file an e-mail-like string is let through in: the vendored viewer library (minified code
# reads like one in places; tests/test_viewer.py makes the same exception), whose bytes are held to
# the repository's copy like every other file's.
EMAIL_LIKE_ALLOWED = {"viewer/vendor/openseadragon.min.js"}
# The list of places kept by hand and the owner's notes on it (pixelmedia.places): a site is given no
# name of a place that does not stand in one of the two
PLACES_LIST = REPO_ROOT / "config" / "media_places.json"
PLACES_NOTES = REPO_ROOT / "config" / "media_places_notes.toml"

EMAIL_LIKE = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}")
# A path of a machine. The first seven shapes are a finding wherever they stand. The others, a home written
# as ~/ and the folders at the top of a disk (macOS, Linux, a container; /runs/ is where a drawing run's
# record has its style file), only where no character of a path or of a host stands in front of them: the
# site's own addresses (/output/media/..., /viewer/...), a relative ../x/tmp/ and https://host/usr/... are none
TOP_FOLDERS = ("Users", "home", "root", "Volumes", "Applications", "Library", "System", "private", "opt", "usr", "var",
               "etc", "tmp", "mnt", "media", "srv", "runs", "workspace", "data", "app")
LOCAL_PATHS = (r"/Users/[^/\s\"'<>]+", r"/home/[^/\s\"'<>]+/", r"/private/(?:tmp|var)/", r"/var/folders/",
               r"(?:^|[\s\"'(=:,])/tmp/", r"[A-Za-z]:\\+Users\\", r"file:///",
               r"(?<![\w.~/-])~/[\w.-]",
               r"(?<![\w.~/-])/(?:" + "|".join(TOP_FOLDERS) + r")/[\w.~-]")
SESSION_LINK = re.compile(r"claude\.ai/|session_[0-9A-Za-z]{16,}")


def local_path(text):
    """Does a text name a path of a machine (LOCAL_PATHS)?"""
    return any(re.search(pattern, text, re.M) for pattern in LOCAL_PATHS)


class Refused(SystemExit):
    """The site is not assembled: said in one plain sentence, and nothing is written."""

    def __init__(self, why):
        super().__init__(f"refused: {why}")


def script(name):
    """A sibling script as a module (their names start with a digit, so they are loaded by path)."""
    spec = importlib.util.spec_from_file_location(Path(name).stem.lstrip("0123456789_"), Path(__file__).with_name(name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- what the pages say of themselves -------------------------------------------------------------

def page_facts(viewer):
    """What the viewer's own files decide about a site, read from them so that this script and the
    pages cannot disagree: the map and version a bare address opens, the previews it falls back to,
    the cuts that have vehicle files, the timetable release, and the two live addresses."""
    def const(pattern, file):
        m = re.search(pattern, (viewer / file).read_text(), re.M)
        if not m:
            raise Refused(f"{viewer / file} does not say what this script reads from it ({pattern})")
        return m.group(1)

    cuts = const(r"^const TRANSIT_CUTS = new Map\(\[(.*)\]\);$", "viewer.js")
    feed = const(r'^\s*const feed = "([^"]+)";$', "viewer.js")
    if feed != "../output/live/":
        raise Refused(f"viewer.js reads the live files from {feed!r}, not from ../output/live/: the host's "
                      "function and this script know only that place")
    return {
        "area": const(r'^export const DEFAULT_AREA = "([^"]*)";', "mapfile.js"),
        "version": const(r'^export const DEFAULT_VERSION = "([^"]*)";', "mapfile.js"),
        "previews": re.findall(r'"([^"]+)"', const(r"^export const PREVIEW_VERSIONS = \[(.*)\];", "mapfile.js")),
        "transit_cuts": {name: trees == "true" for name, trees in re.findall(r'\["([^"]+)", \{ trees: (\w+) \}\]', cuts)},
        "places_cuts": re.findall(r'"([^"]+)"', const(r"^export const PLACES_CUTS = new Set\(\[(.*)\]\);$", "mapfile.js")),
        "gtfs": const(r'^export const GTFS_RELEASE = "([^"]*)";', "transit.js"),
        "live": ["/output/live/vehicles.json", "/output/live/weather.json"],
    }


def site_address(text):
    """The site's address as the tags carry it: "https://host", nothing after the host. The site
    lies at the root of its host (the pages' paths, _headers and _routes.json are written for that)."""
    parts = urllib.parse.urlsplit(text.strip())
    host = (parts.hostname or "").lower()
    plain = re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+", host)
    if (parts.scheme != "https" or not plain or parts.port or parts.username or parts.password
            or parts.path not in ("", "/") or parts.query or parts.fragment):
        raise Refused(f"--site-url {text!r} is not the address of a site: https://<host> and nothing after it")
    return f"https://{host}"


# --- the tiles a pyramid has ------------------------------------------------------------------------

def place_names(listing, notes):
    """The names a site's places may have: the hand-kept list's, and what the owner's notes call a place
    or add (pixelmedia.places read_list, read_notes). Refused when either file cannot be read as what it is."""
    from pixelmedia import places as pl

    try:
        names = {q["name"] for q in pl.read_list(listing)["places"]}
        if notes is not None and Path(notes).exists():
            blocks = pl.read_notes(notes, names, FORBIDDEN_IN_PAGES, "2099-12")
            names |= {b["show_as"] for b in blocks["by_name"].values() if "show_as" in b} | {b["add"] for b in blocks["adds"]}
    except pl.Refused as e:
        raise Refused(f"the list of places or the owner's notes: {e}")
    return names


def places_stale(places_dir, listing, notes):
    """Why a cut's places.json is not to be trusted as it lies (None: it is the file its build wrote, from
    the list and the notes as they are now). scripts/36b_build_places.py is where the px are held to the
    scene, where a place the notes hide is left out and where a listed building that a data source calls
    a home is held back; it writes the sha256 of its file, of the list and of the notes beside the file
    (places_build.json). A file edited since, or built before the list or the notes last changed, has not
    been through those checks."""
    from pixelmedia import places as pl

    try:
        record = json.loads((places_dir / "places_build.json").read_text())
        said, checks = record["inputs"], record["checks"]
        built = record["places_json"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return f"the record of its build, places_build.json beside it, cannot be read ({type(e).__name__})"
    if not isinstance(checks, dict) or not checks or pl.failed(checks):
        return "the record of its build does not say that every check held"
    changed = [what for what, same in (
        ("places.json itself", built == sha(places_dir / "places.json")),
        ("the list kept by hand", said.get("list_sha256") == sha(Path(listing))),
        ("the owner's notes", said.get("notes_sha256") == (sha(Path(notes)) if notes is not None and Path(notes).exists() else None)),
    ) if not same]
    return f"changed since its build: {', '.join(changed)}" if changed else None


def places_faults(doc, meta, version, names):
    """What is wrong with a cut's file of places, as plain sentences (none: it may go up): it is this
    cut's and this canvas's, it has no key but the named ones, its px lie on the canvas and no two
    places answer on one px, none of its texts holds an address, something like an e-mail address, a
    web address or a telephone number, or a word the pages may not carry, and every name in it stands
    in the list kept by hand or in the owner's notes. (Which px are whose building is checked where
    the scene is: scripts/36b_build_places.py.)"""
    from pixelmedia import places as pl

    if not isinstance(doc, dict) or not isinstance(doc.get("places"), list) or not all(isinstance(q, dict) for q in doc["places"]):
        return ["not a file of places"]
    out = []
    if doc.get("map_version") != version or (doc.get("width"), doc.get("height")) != (meta["width"], meta["height"]):
        out.append(f"it is for version {doc.get('map_version')!r} on a canvas of {doc.get('width')} x {doc.get('height')} px, "
                   f"not for {version} on {meta['width']} x {meta['height']}")
    try:
        out += [f"{what}: {found}" for what, found in pl.failed(pl.check_words(doc, FORBIDDEN_IN_PAGES)).items()]
        if out:
            return out
        twice = pl.answer_map(doc)[1]
        if twice:
            out.append(f"two places answer on {twice:,} px")
    except (ValueError, KeyError, TypeError, IndexError) as e:
        return out + [f"its places cannot be read ({type(e).__name__}: {e})"]
    strangers = sorted(q["name"] for q in doc["places"] if q["name"] not in names)
    if strangers:
        out.append(f"names that stand neither in the list kept by hand nor in the owner's notes: {strangers}")
    return out


def pyramid_tiles(width, height, tile, levels=None):
    """["<level>/<col>_<row>"] for every tile of a Deep Zoom pyramid of this size: level L is the
    picture halved (rounding up) until its longer side fits 2 ** L, cut into `tile` px squares.
    levels: only these (the mask pyramid keeps its three finest)."""
    top = math.ceil(math.log2(max(width, height)))
    out = []
    for level in range(top + 1) if levels is None else levels:
        scale = 2 ** (top - level)
        cols, rows = math.ceil(math.ceil(width / scale) / tile), math.ceil(math.ceil(height / scale) / tile)
        out += [f"{level}/{c}_{r}" for r in range(rows) for c in range(cols)]
    return out


def listed(folder):
    """Every file under `folder`, as posix paths relative to it; links are followed, as a copy would."""
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def hidden(rel):
    return any(part.startswith(".") for part in rel.split("/"))


def sha(path_or_bytes):
    h = hashlib.sha256()
    if isinstance(path_or_bytes, bytes):
        h.update(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


# --- the plan: every file of the site, and where its bytes come from --------------------------------

def plan(version, site_url, *, root, viewer, worker, index=False, places_list=PLACES_LIST, places_notes=PLACES_NOTES):
    """Everything about the site that needs no writing: {"files": {path in the site: a source file
    (Path) or its bytes}, ...}. Raises Refused where the site must not be made (the module
    docstring lists the cases)."""
    root, viewer, worker = Path(root), Path(viewer), Path(worker)
    site = site_address(site_url)
    facts = page_facts(viewer)
    area = facts["area"]
    left_out = []

    # --- the version: the pages' default, finished, frozen, and unchanged since
    if version != facts["version"]:
        raise Refused(f"the pages open version {facts['version']} when the address names none (mapfile.js "
                      f"DEFAULT_VERSION); a site holding only {version} would say that no map has been published")
    tiles = root / "output" / area / "tiles" / version
    try:
        meta = json.loads((tiles / "map.json").read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{tiles / 'map.json'} cannot be read ({type(e).__name__}): there is no such cut")
    if meta.get("version") != version or meta.get("area") != area:
        raise Refused(f"{tiles / 'map.json'} says it is {meta.get('area')}/{meta.get('version')}, not {area}/{version}")
    if meta.get("note"):
        raise Refused(f"version {version} carries a note ({meta['note']!r}), which the pages show beside their "
                      "title: a published map is cut without one")
    if meta.get("preview") is not False or version in facts["previews"] or meta.get("stage") in ("render", "synthetic"):
        raise Refused(f"version {version} is a preview (stage {meta.get('stage')!r}, preview {meta.get('preview')!r}), "
                      "not a finished drawing")
    if not all(isinstance(meta.get(k), int) and meta[k] > 0 for k in ("width", "height", "tile_size")):
        raise Refused(f"{tiles / 'map.json'} does not give the picture's size and its tile size as whole numbers")
    stamp = re.sub(r"[^A-Za-z0-9]", "", str(meta.get("build_id") or ""))
    if not stamp:
        raise Refused(f"{tiles / 'map.json'} has no build_id: the tiles are sent to be kept for a year, and "
                      "only an address with ?b=<build id> makes that safe")
    layers = meta.get("layers") if isinstance(meta.get("layers"), dict) else {}
    dzi = layers.get("illustration") or meta.get("dzi")
    if dzi != "map.dzi":
        raise Refused(f"{tiles / 'map.json'} names the tile source {dzi!r}; this script knows map.dzi")

    there = listed(tiles)
    dot = [f for f in there if hidden(f)]
    if dot:
        raise Refused(f"hidden files in the version's folder: {', '.join(str(tiles / f) for f in dot)}. Remove "
                      "them. (One that was there at the freeze is in the manifest's hash: the version is then "
                      "frozen anew, which is right only while nothing has been published.)")
    want = ["map.dzi", "map.json"] + [f"map_files/{t}.webp" for t in pyramid_tiles(meta["width"], meta["height"], meta["tile_size"])]
    if sorted(want) != there:
        extra, missing = sorted(set(there) - set(want)), sorted(set(want) - set(there))
        raise Refused(f"{tiles} does not hold exactly the files the pages ask for: "
                      + "; ".join(filter(None, [extra and f"not asked for: {', '.join(extra[:5])}" + (" ..." if len(extra) > 5 else ""),
                                                 missing and f"missing: {', '.join(missing[:5])}" + (" ..." if len(missing) > 5 else "")])))
    frozen = root / "output" / area / f"FROZEN_{version}.json"
    if not frozen.exists():
        raise Refused(f"version {version} is not frozen ({frozen} is missing): freeze it with "
                      f"scripts/26_freeze_map.py --name {area} --version {version} --run <the drawing run>")
    try:
        manifest = json.loads(frozen.read_text())
        tree = manifest["tree_sha256"]
    except (ValueError, KeyError, TypeError) as e:
        raise Refused(f"{frozen} cannot be read as a freeze manifest ({type(e).__name__})")
    digest, counts = script("26_freeze_map.py").tree_digest(tiles)
    if digest != tree:
        raise Refused(f"version {version} has CHANGED since it was frozen: its files hash to {digest}, the "
                      f"manifest says {tree} ({frozen})")

    files = {}
    for name in want:
        files[f"output/{area}/tiles/{version}/{name}"] = tiles / name

    # --- the viewer: the list, and nothing that is not on it
    in_viewer = listed(viewer)
    stray = [f for f in in_viewer if not hidden(f) and f not in VIEWER_FILES and f not in SITE_IMAGES]
    if stray:
        raise Refused(f"{viewer} holds files that are not on the list of what a site is given: {', '.join(stray)}. "
                      "A file that belongs to the site is added to VIEWER_FILES in scripts/45_build_site.py; "
                      "anything else is taken out of viewer/")
    missing = [f for f in VIEWER_FILES if f not in in_viewer]
    if missing:
        raise Refused(f"{viewer} lacks {', '.join(missing)}")
    left_out += [f"viewer/{f} (hidden)" for f in in_viewer if hidden(f)]
    for name in VIEWER_FILES:
        files[f"viewer/{name}"] = viewer / name
    licence = (viewer / "LICENSE.txt").read_text()
    notice = licence_notice()
    if notice["copyright"] not in licence or notice["permission"] not in licence:
        raise Refused(f"{viewer / 'LICENSE.txt'} does not carry the original's copyright line and the permission "
                      "notice of the repository's LICENSE word for word")

    # --- the vehicle layer's files: the masks of this version, the routes of the release the pages name
    if version not in facts["transit_cuts"]:
        raise Refused(f"the pages do not name {version} among the cuts with vehicle files (viewer.js TRANSIT_CUTS: "
                      f"{', '.join(facts['transit_cuts']) or 'none'}), so the published map would show no vehicles: "
                      f"build its masks (scripts/36_build_occlusion.py --version {version}) and add "
                      f'["{version}", {{ trees: false }}] to that line')
    if facts["transit_cuts"][version]:
        raise Refused(f"viewer.js says {version} has a tree mask; this script does not know that mask's files yet")
    overlay = root / "output" / area / "overlays" / version
    try:
        mask = json.loads((overlay / "occlusion.json").read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{overlay / 'occlusion.json'} cannot be read ({type(e).__name__}): the building masks of "
                      f"{version} are not built (scripts/36_build_occlusion.py --version {version})")
    if (mask.get("map_version"), mask.get("width"), mask.get("height")) != (version, meta["width"], meta["height"]):
        raise Refused(f"{overlay / 'occlusion.json'} is not the mask of this cut: it says version "
                      f"{mask.get('map_version')}, {mask.get('width')} x {mask.get('height')} px")
    if not (isinstance(mask.get("tile_size"), int) and mask["tile_size"] > 0 and isinstance(mask.get("levels"), list)
            and mask["levels"] and all(isinstance(v, int) and v >= 0 for v in mask["levels"])):
        raise Refused(f"{overlay / 'occlusion.json'} does not give the masks' tile size and levels as whole numbers")
    want = ["occlusion.json"] + [f"occlusion_files/{t}.png"
                                 for t in pyramid_tiles(mask["width"], mask["height"], mask["tile_size"], mask["levels"])]
    there = listed(overlay)
    missing = sorted(set(want) - set(there))
    if missing:
        raise Refused(f"{overlay} lacks {len(missing)} mask files, e.g. {', '.join(missing[:3])}")
    left_out += [f"output/{area}/overlays/{version}/{f} (no page asks for it)" for f in there if f not in want]
    for name in want:
        files[f"output/{area}/overlays/{version}/{name}"] = overlay / name

    transit = root / "output" / area / "transit"
    try:
        routes = json.loads((transit / facts["gtfs"] / "routes.json").read_text())
        ids = sorted(set(routes["routes"]) | set(routes["rail_lines"].values()))
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as e:
        raise Refused(f"{transit / facts['gtfs'] / 'routes.json'} cannot be read as the routes of timetable "
                      f"release {facts['gtfs']} ({type(e).__name__}), the one the pages name (transit.js GTFS_RELEASE)")
    odd = [r for r in ids if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", r)]
    if odd:
        raise Refused(f"route names that are not plain file names: {odd}")
    want = ["sprites.json", "sprites.png", f"{facts['gtfs']}/routes.json"] + [f"{facts['gtfs']}/routes/{r}.json" for r in ids]
    there = listed(transit)
    missing = sorted(set(want) - set(there))
    if missing:
        raise Refused(f"{transit} lacks {', '.join(missing)}")
    left_out += [f"output/{area}/transit/{f} (no page asks for it)" for f in there if f not in want]
    for name in want:
        files[f"output/{area}/transit/{name}"] = transit / name

    # --- the places the map page answers from, where the pages name this cut's (mapfile.js PLACES_CUTS)
    places, names = None, None
    places_dir = root / "output" / area / "places" / version
    if version in facts["places_cuts"]:
        try:
            places = json.loads((places_dir / "places.json").read_bytes())
        except (OSError, ValueError) as e:
            raise Refused(f"{places_dir / 'places.json'} cannot be read ({type(e).__name__}): the pages name the places "
                          f"of {version} (viewer/mapfile.js PLACES_CUTS); build them (scripts/36b_build_places.py "
                          f"--version {version})")
        stale = places_stale(places_dir, places_list, places_notes)
        if stale:
            raise Refused(f"{places_dir / 'places.json'}: {stale}. Build the places again "
                          f"(scripts/36b_build_places.py --version {version})")
        names = place_names(places_list, places_notes)
        faults = places_faults(places, meta, version, names)
        if faults:
            raise Refused(f"{places_dir / 'places.json'}: " + "; ".join(faults))
        files[f"output/{area}/places/{version}/places.json"] = places_dir / "places.json"
    if places_dir.is_dir():
        left_out += [f"output/{area}/places/{version}/{f} (no page asks for it)" for f in listed(places_dir)
                     if places is None or f != "places.json"]

    # --- the host's function and its routes file, byte for byte as they are tested (tests/test_site_live.py)
    for source, name in HOST_FUNCTION:
        if not (worker / source).is_file():
            raise Refused(f"{worker / source} is missing: the function that answers the two live addresses")
        files[name] = worker / source
    try:
        rules = json.loads((worker / "site-routes.json").read_text())
        include, exclude = list(rules["include"]), list(rules.get("exclude", []))
    except (ValueError, KeyError, TypeError) as e:
        raise Refused(f"{worker / 'site-routes.json'} cannot be read as a routes file ({type(e).__name__})")
    if sorted(include) != sorted(facts["live"]) or exclude:
        raise Refused(f"{worker / 'site-routes.json'} runs the function for {include} (but not {exclude}); the pages "
                      f"ask it for exactly {facts['live']}, and every other address must stay a free static file")

    # --- what is made here
    images = script("34_site_images.py")
    for name, data in images.images(tiles).items():
        files[f"viewer/{name}"] = data
    for page in PAGES:
        files[f"viewer/{page}"] = with_link_tags((viewer / page).read_text(), page, site, images.SOCIAL_ALT,
                                                 images.SOCIAL_SIZE).encode()
    files["_headers"] = headers_file(area, version, site, index, places is not None).encode()
    files["_redirects"] = REDIRECTS.encode()
    files["robots.txt"] = robots_file(facts["live"]).encode()
    files["index.html"] = front_door(site).encode()
    files["404.html"] = NOT_FOUND.encode()
    # ... and, at the root, a copy of two files of viewer/ (the module docstring says why): the licence
    # text with its paths written for the root, and the icon that was cut above, never the placeholder
    files["LICENSE.txt"] = root_licence(licence).encode()
    files["favicon.ico"] = files["viewer/favicon.ico"]
    return {"site": site, "version": version, "area": area, "index": index, "facts": facts, "meta": meta, "mask": mask,
            "routes": ids, "stamp": stamp, "places": places, "place_names": names, "files": files, "left_out": left_out, "frozen": str(frozen),
            "tree_sha256": tree, "frozen_counts": counts, "root": root, "viewer": viewer, "worker": worker}


def licence_notice():
    """The original's copyright line and the permission notice, from the repository's LICENSE: what
    the licence asks to be "included in all copies". (The line after the copyright line is the
    port's own and is not read here: the served copy names the project in its place.)"""
    lines = (REPO_ROOT / "LICENSE").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Permission is hereby granted"))
    end = next(i for i, line in enumerate(lines) if line.strip() == "SOFTWARE.")
    return {"copyright": next(line for line in lines if line.startswith("Copyright (c)")),
            "permission": "\n".join(lines[start:end + 1])}


def root_licence(text):
    """viewer/LICENSE.txt as it is put at the site's root: the same text with every path it names
    (LICENCE_PATH) written as it is seen from the root, one folder above the copy beside the
    pages, and nothing else changed. (The check holds both texts to the folder: every path either
    names is a file of it, seen from where that text lies.)"""
    return LICENCE_PATH.sub(lambda m: posixpath.normpath(posixpath.join("viewer", m.group(0))), text)


# --- the files made here ----------------------------------------------------------------------------

def page_address(page, site):
    """The address the host serves a page at: it sends /viewer/index.html on to /viewer/ and
    /viewer/about.html on to /viewer/about (the module docstring names the page that says so)."""
    return f"{site}/viewer/" + ("" if page == "index.html" else page.removesuffix(".html"))


def with_link_tags(text, page, site, alt, size=(1200, 630)):
    """A page with the tags a link preview needs, which the repository's pages leave out because
    they need the site's absolute address: the canonical link, og:url, og:image with its type,
    size (the card's, as scripts/34_site_images.py cuts it) and alt text, and twitter:card. They
    go on the lines after the page's own comment that says so; a page without exactly one such
    comment is refused."""
    marks = re.findall(r"<!-- Link previews:.*?-->\n", text, re.S)
    if len(marks) != 1 or re.search(r"<meta[^>]+(og:url|og:image|twitter:)|rel=\"canonical\"", text):
        raise Refused(f"viewer/{page} has no single '<!-- Link previews: ... -->' comment to put the tags after, "
                      "or carries such tags already")
    here = html_text(page_address(page, site))
    tags = "".join(line + "\n" for line in (
        f'<link rel="canonical" href="{here}">',
        f'<meta property="og:url" content="{here}">',
        f'<meta property="og:image" content="{html_text(site)}/viewer/og-image.jpg">',
        '<meta property="og:image:type" content="image/jpeg">',
        f'<meta property="og:image:width" content="{int(size[0])}">',
        f'<meta property="og:image:height" content="{int(size[1])}">',
        f'<meta property="og:image:alt" content="{html_text(alt)}">',
        '<meta name="twitter:card" content="summary_large_image">',
    ))
    return text.replace(marks[0], marks[0] + tags, 1)


def html_text(text):
    return text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def headers_file(area, version, site, index, places=False):
    """_headers: the cache lifetimes of the module docstring, one Cache-Control rule a path, and
    whether robots may index (the module docstring: ROBOTS). Not indexed (the default): every
    static answer says "X-Robots-Tag: noindex", and that header alone says it: robots.txt lets
    robots fetch the pages, or they would never read it. Indexed: only the host's own name for
    the project says noindex, where the site has a name of its own, so that one address is
    indexed and not two."""
    base = f"/output/{area}"
    rules = [
        (f"{base}/tiles/{version}/map_files/*", [f"Cache-Control: {YEAR}"]),
        (f"{base}/overlays/{version}/occlusion_files/*", [f"Cache-Control: {MASKS}"]),
        (f"{base}/tiles/{version}/map.json", [f"Cache-Control: {SHORT}"]),
        (f"{base}/tiles/{version}/map.dzi", [f"Cache-Control: {SHORT}", "Content-Type: application/xml"]),
        (f"{base}/overlays/{version}/occlusion.json", [f"Cache-Control: {SHORT}"]),
        (f"{base}/transit/*", [f"Cache-Control: {HOUR}"]),
        *([(f"{base}/places/{version}/places.json", [f"Cache-Control: {SHORT}"])] if places else []),
        ("/viewer/*", [f"Cache-Control: {SHORT}"]),
        ("/*", ["Referrer-Policy: no-referrer"] + ([] if index else ["X-Robots-Tag: noindex"])),
    ]
    if index and not site.endswith(".pages.dev"):
        rules.append(("https://:project.pages.dev/*", ["X-Robots-Tag: noindex"]))
    lines = ["# Written by scripts/45_build_site.py, which says why each lifetime is what it is.",
             "# The two live addresses are answered by the site's function, which sets its own headers."]
    for path, headers in rules:
        lines += ["", path] + [f"  {h}" for h in headers]
    return "\n".join(lines) + "\n"


def robots_file(live):
    """robots.txt, the same with and without --index: robots may fetch every page and file (whether
    they may index them is said by a header: headers_file), and are asked to leave the live
    addresses alone, so that no robot uses up the function's requests of a day.

    Disallow lines only, with no "Allow: /" in front of them: what is not disallowed is allowed,
    and a robot that takes the first rule that fits an address, where the standard takes the
    longest, would stop at such a line and fetch the live addresses too."""
    return "User-agent: *\n" + "".join(f"Disallow: {path}\n" for path in live)


def front_door(site):
    """index.html at the root: the same answer as the _redirects rule, for a server that reads no
    _redirects file. No script: a line that sends the browser on, and a link."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pixel Media</title>
<meta name="referrer" content="no-referrer">
<meta http-equiv="refresh" content="0; url=viewer/">
<link rel="canonical" href="{html_text(site)}/viewer/">
<link rel="icon" href="viewer/favicon.ico" sizes="16x16 32x32 48x48">
</head>
<body>
<p><a href="viewer/">Pixel Media: an isometric pixel-art map of Media Borough, Pennsylvania</a></p>
</body>
</html>
"""


# _redirects: the front door leads to the map; and the map page is at /viewer/, with the slash, because
# its files are named relative to it (the host's own page gives "/trailing /trailing/ 301" as an example
# of such a rule). 302, not 301: a browser keeps a 301 for good, and the layout may change one day.
REDIRECTS = "/ /viewer/ 302\n/viewer /viewer/ 302\n"

# What the host sends, with status 404, for an address that is no file. Its links are written from
# the root: it is sent for any path.
NOT_FOUND = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Not found: Pixel Media</title>
<meta name="robots" content="noindex">
<meta name="referrer" content="no-referrer">
<link rel="icon" href="/viewer/favicon.ico" sizes="16x16 32x32 48x48">
</head>
<body>
<h1>Not found</h1>
<p>There is nothing at this address. <a href="/viewer/">Pixel Media, the map of Media Borough, Pennsylvania, is here.</a></p>
</body>
</html>
"""


# --- hidden data in pictures ------------------------------------------------------------------------

PNG_PIXELS = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"sBIT", b"bKGD", b"pHYs"}
WEBP_PIXELS = {b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF"}


def _png(data):
    found, at = [], 8
    while at + 12 <= len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind not in PNG_PIXELS:
            found.append(f"a PNG chunk {kind.decode('latin-1')!r} ({size} bytes)")
        at += 12 + size
        if kind == b"IEND":
            break
    else:
        found.append("a PNG that does not end with IEND")
    if at < len(data):
        found.append(f"{len(data) - at} bytes after the end of the PNG")
    return found


def _jpeg(data):
    found, at, ended = [], 2, False
    while at + 2 <= len(data):
        if data[at] != 0xFF:
            return found + ["a JPEG that cannot be read segment by segment"]
        marker = data[at + 1]
        if marker == 0xD9:                                  # the end of the picture
            at, ended = at + 2, True
            break
        if marker == 0xFF:                                  # padding
            at += 1
            continue
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:        # marks without a body
            at += 2
            continue
        size = struct.unpack(">H", data[at + 2:at + 4])[0]
        body = data[at + 4:at + 2 + size]
        if marker == 0xFE:
            found.append(f"a JPEG comment ({size - 2} bytes)")
        elif 0xE0 <= marker <= 0xEF and not (marker == 0xE0 and body[:5] in (b"JFIF\0", b"JFXX\0")):
            found.append(f"a JPEG APP{marker - 0xE0} segment ({body[:12].split(bytes([0]))[0].decode('latin-1')!r}, {size - 2} bytes)")
        at += 2 + size
        if marker == 0xDA:                                  # a scan: its own data runs to the next real mark
            while at + 1 < len(data) and not (data[at] == 0xFF and data[at + 1] not in (0x00, 0xFF)
                                              and not 0xD0 <= data[at + 1] <= 0xD7):
                at += 1
    if not ended:
        found.append("a JPEG that does not end with its end mark")
    elif at < len(data):
        found.append(f"{len(data) - at} bytes after the end of the JPEG")
    return found


def _webp(data):
    found = []
    if struct.unpack("<I", data[4:8])[0] + 8 != len(data):
        found.append("a WebP whose length is not the one its header gives (bytes after its end?)")
    at = 12
    while at + 8 <= len(data):
        kind, size = data[at:at + 4], struct.unpack("<I", data[at + 4:at + 8])[0]
        if kind not in WEBP_PIXELS:
            found.append(f"a WebP chunk {kind.decode('latin-1')!r} ({size} bytes)")
        if kind == b"VP8X" and size and data[at + 8] & 0x2C:        # the flags for a profile, EXIF, XMP
            found.append("a WebP header that announces a colour profile, EXIF or XMP")
        at += 8 + size + (size & 1)
    return found


def _ico(data):
    found = []
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    covered = 6 + 16 * count
    for i in range(count):
        size, offset = struct.unpack("<II", data[6 + 16 * i + 8:6 + 16 * i + 16])
        if offset != covered:
            found.append("an icon file with bytes between its pictures")
        covered = offset + size
        if data[offset:offset + 8] == b"\x89PNG\r\n\x1a\n":
            found += _png(data[offset:offset + size])
    if covered != len(data):
        found.append(f"{len(data) - covered} bytes after the icon's last picture")
    return found


def hidden_data(data):
    """What a picture file holds beside its pixels, as a list of plain findings (empty: nothing).

    The file is walked piece by piece as its format lays it out, not opened with an image
    library that might skip what it does not know: a PNG's chunks (only those that hold pixels
    or say how to show them are let through; tEXt, zTXt, iTXt, eXIf, iCCP, tIME and any private
    chunk are findings), a JPEG's segments (comments and every APPn but the plain JFIF header:
    EXIF and XMP are APP1, colour profiles APP2, editing programs' records APP13 and APP14), a
    WebP's RIFF chunks (EXIF, XMP, ICCP, and the header flags that announce them), an icon file's
    entries (each PNG inside it as above). Bytes after the picture's end are a finding too."""
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return _png(data)
        if data[:2] == b"\xff\xd8":
            return _jpeg(data)
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return _webp(data)
        if data[:4] == b"\x00\x00\x01\x00":
            return _ico(data)
    except (struct.error, IndexError):
        return ["a picture that ends in the middle of a piece"]
    return ["not a PNG, JPEG, WebP or icon file by its first bytes"]


# --- the addresses the pages can ask for --------------------------------------------------------------

class _Loads(html.parser.HTMLParser):
    """Every address a page's markup names: what it loads, what it links, and where it sends on."""

    def __init__(self):
        super().__init__()
        self.found = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for name in ("src", "href", "data", "poster"):
            if a.get(name):
                self.found.append((f"<{tag} {name}>", a[name]))
        if tag == "meta" and a.get("property") in ("og:url", "og:image") and a.get("content"):
            self.found.append((f"<meta {a['property']}>", a["content"]))
        if tag == "meta" and (a.get("http-equiv") or "").lower() == "refresh":
            self.found.append(("<meta refresh>", re.sub(r"^.*?url=", "", a.get("content") or "", flags=re.I)))


def page_addresses(folder, p):
    """[(who asks, the address's path on the site)] for everything the site's pages can ask of
    their own server: what their markup names (read from the assembled pages), what their scripts
    import (read from the assembled scripts), and what those scripts read by the map's and the
    layers' records (the tiles of the pyramid, the routes the index lists, the masks, the two live
    addresses). Addresses on other hosts are not the site's to answer and are left out; so is a
    data: or mailto: address.

    That last part is a list written here, not read from the scripts: a fetch() added to a script,
    a url() or an @import in a style sheet, and a script loaded from another host are NOT seen by
    this function. What holds them is a browser: tests/test_site.py opens an assembled site and
    holds every request of the visit to this list and to the site's own host, and
    tests/test_viewer.py holds the repository's pages to their own server."""
    site, area, version, facts = p["site"], p["area"], p["version"], p["facts"]
    out = []

    def add(who, base, ref):
        full = urllib.parse.urljoin(base, ref)
        parts = urllib.parse.urlsplit(full)
        if f"{parts.scheme}://{parts.netloc}" == site:
            out.append((who, parts.path))

    documents = {"index.html": f"{site}/", "404.html": f"{site}/"} | {f"viewer/{page}": page_address(page, site) for page in PAGES}
    scripts = []
    for rel, address in documents.items():
        f = folder / rel
        if not f.is_file():
            continue
        loads = _Loads()
        loads.feed(f.read_text(errors="replace"))
        for who, ref in loads.found:
            add(f"{rel} {who}", address, ref)
            if who == "<script src>" and ref.endswith(".js") and "vendor/" not in ref:
                scripts.append(posixpath.normpath(posixpath.join(posixpath.dirname(rel), ref)))
    seen = set()
    while scripts:                                  # the modules a page's scripts bring in, and theirs
        rel = scripts.pop()
        if rel in seen or not (folder / rel).is_file():
            continue
        seen.add(rel)
        text = (folder / rel).read_text(errors="replace")
        for ref in re.findall(r"^\s*import\b[^;]*?from\s+\"([^\"]+)\"", text, re.M) + re.findall(r"import\(\"([^\"]+)\"\)", text):
            add(f"{rel} import", f"{site}/{rel}", ref)
            scripts.append(posixpath.normpath(posixpath.join(posixpath.dirname(rel), ref)))
    # What the scripts read at run time (viewer.js, mapfile.js, transit.js, weather.js), from the map page
    here = page_address("index.html", site)
    meta, mask = p["meta"], p["mask"]
    tiles, overlay, transit = (f"../output/{area}/tiles/{version}/", f"../output/{area}/overlays/{version}/",
                               f"../output/{area}/transit/")
    for ref in (["live.css", "about.html", "index.html", f"{tiles}map.json", f"{tiles}map.dzi",
                 f"{overlay}occlusion.json", f"{transit}sprites.json", f"{transit}sprites.png",
                 f"{transit}{facts['gtfs']}/routes.json", "../output/live/vehicles.json", "../output/live/weather.json"]
                + (["places.css", f"../output/{area}/places/{version}/places.json"] if p["places"] is not None else [])
                + [f"{transit}{facts['gtfs']}/routes/{r}.json" for r in p["routes"]]
                + [f"{tiles}map_files/{t}.webp" for t in pyramid_tiles(meta["width"], meta["height"], meta["tile_size"])]
                + [f"{overlay}occlusion_files/{t}.png"
                   for t in pyramid_tiles(mask["width"], mask["height"], mask["tile_size"], mask["levels"])]):
        add("the map page's scripts", here, ref)
    return out


def file_for(path):
    """The file of the folder the host answers a path with: a folder's index.html for a path that
    ends in "/", <path>.html for a page asked without its ending, else the file itself."""
    rel = path.lstrip("/")
    return [rel + "index.html"] if not rel or rel.endswith("/") else [rel, rel + ".html"]


# --- the check ----------------------------------------------------------------------------------------

def stamped(p):
    """[(what, the description's path in the site, the files it stands for, as the page asks for them
    beside it, how long a browser keeps one, the script that builds them)]: the two descriptions whose
    stamp the page puts into its files' addresses (the module docstring: THE STAMPS)."""
    area, version, gtfs, mask = p["area"], p["version"], p["facts"]["gtfs"], p["mask"]
    return [("route files", f"output/{area}/transit/{gtfs}/routes.json", [f"routes/{r}.json" for r in p["routes"]],
             "an hour", "scripts/35_build_transit.py"),
            ("mask tiles", f"output/{area}/overlays/{version}/occlusion.json",
             [f"occlusion_files/{t}.png" for t in pyramid_tiles(mask["width"], mask["height"], mask["tile_size"], mask["levels"])],
             "a day", "scripts/36_build_occlusion.py")]


def stamps(folder, p):
    """(findings, notes) on the stamps of an assembled folder: each description carries a stamp, one as
    the build writes it, and it is the hash of the files that lie beside it IN THE FOLDER, by their
    bytes (pixelmedia.transit.stamp, the build's own function)."""
    findings, notes = [], {}
    for what, rel, names, kept, built_by in stamped(p):
        beside = folder / posixpath.dirname(rel)
        try:
            carried = json.loads((folder / rel).read_text()).get("stamp")
        except (OSError, ValueError, AttributeError):
            carried = None                      # no such file, or none that can be read: found as missing, or by its bytes
        whole = all((beside / name).is_file() for name in names)
        found = tr.stamp({name: beside / name for name in names}) if whole else None
        good = isinstance(carried, str) and STAMP.fullmatch(carried) is not None
        notes[what] = {"description": rel, "stamp": carried if good else None, "files": len(names), "the files hash to": found}
        again = f"Build them again ({built_by}) and change no file afterwards"
        if carried is None:
            findings.append(f"{rel}: carries no stamp of its {what}: the page would ask for them by their plain names, and "
                            f"a browser that has an earlier upload's would keep drawing with those for up to {kept}. {again}")
        elif not good:
            # What the page does with it (viewer/transit.js `stamped`): a text of 1 to 64 letters, digits, dots,
            # dashes or underscores goes into the addresses; anything else is no stamp to the page
            taken = isinstance(carried, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", carried) is not None
            findings.append(f"{rel}: its stamp is not what the build writes ({tr.STAMP_DIGITS} hex digits), and the page "
                            + (f"puts it into the address of every one of its {what}" if taken else
                               f"does not take it for a stamp at all (to the page a stamp is a text of 1 to 64 letters, digits, "
                               f"dots, dashes or underscores): it asks for its {what} by their plain names, and a browser that "
                               f"has an earlier upload's would keep drawing with those for up to {kept}")
                            + f". {again}")
        elif found != carried:
            findings.append(f"{rel}: carries the stamp {carried}, and the {len(names)} {what} beside it "
                            + (f"hash to {found}" if whole else "are not all there")
                            + f": a file was changed or put there after the build. With a stamp that is not the files' own, a "
                              f"browser keeps an earlier upload's {what} for up to {kept}, or draws with files of two builds. {again}")
    return findings, notes


def author_words():
    """The words of the project's authors line (pyproject.toml), lowered: its name, its address and
    the part of the address before the @, as tests/test_viewer.py reads them; and each word of the
    name on its own. Read here to be looked for, never printed."""
    authors = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text()).get("project", {}).get("authors", [])
    whole = {w.lower() for a in authors for w in (a.get("name"), a.get("email"), (a.get("email") or "").split("@")[0]) if w}
    parts = {w.lower() for a in authors for w in re.findall(r"[^\W\d_]{4,}", a.get("name") or "")}
    return whole, parts


def header_rules(text):
    """[(path pattern, [header lines])] of a _headers file."""
    rules = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line[0] in " \t":
            rules[-1][1].append(line.strip())
        else:
            rules.append((line.strip(), []))
    return rules


def rule_matches(pattern, site, path):
    """Does a _headers rule apply to this path of the site? A pattern is a path or an https address;
    "*" stands for any run of characters, ":name" for one label of a host or one piece of a path."""
    if pattern.startswith("https://"):
        host, _, rest = pattern.removeprefix("https://").partition("/")
        if not re.fullmatch(re.escape(host).replace(r"\*", ".*").replace(":project", "[^./]+").replace(":version", "[^./]+"),
                            site.removeprefix("https://")):
            return False
        pattern = "/" + rest
    return re.fullmatch(re.sub(r":[A-Za-z]\w*", "[^/]+", re.escape(pattern).replace(r"\*", ".*")), path) is not None


def check(folder, p):
    """The findings on an assembled folder, as plain sentences (none: the folder may go up), and
    what was looked at. The module docstring says what is checked."""
    folder = Path(folder)
    findings, notes = [], {}
    files = p["files"]
    area, version = p["area"], p["version"]

    # 1. the list: exactly the expected files, each with the bytes it should have
    there = sorted(q.relative_to(folder).as_posix() for q in folder.rglob("*") if q.is_file() or q.is_symlink())
    for rel in there:
        if (folder / rel).is_symlink():
            findings.append(f"{rel}: a link, not a file (an upload may follow it out of the folder)")
        elif rel in files:
            continue
        elif rel.startswith("output/live/"):
            findings.append(f"{rel}: a live file. The site's function answers that address; a file there is "
                            "served in its place and never changes")
        elif hidden(rel):
            findings.append(f"{rel}: a hidden file")
        elif (cut := re.match(r"output/([^/]+)/(?:tiles|overlays|places)/([^/]+)/", rel)) and cut.groups() != (area, version):
            findings.append(f"{rel}: another cut or another map: a site holds the published version only")
        else:
            findings.append(f"{rel}: not on the list of the site's files")
    for rel in sorted(set(files) - set(there)):
        findings.append(f"{rel}: missing")
    for q in sorted(folder.rglob("*")):
        if q.is_dir() and not any(f.startswith(q.relative_to(folder).as_posix() + "/") for f in files):
            findings.append(f"{q.relative_to(folder).as_posix()}/: a folder the site does not have")
    changed = 0
    for rel, source in files.items():
        f = folder / rel
        if f.is_file() and not f.is_symlink() and sha(f) != sha(source):
            changed += 1
            findings.append(f"{rel}: not the bytes it should have ("
                            + ("its source in the project" if isinstance(source, Path) else "what this script writes")
                            + " differs)")
    notes["files"] = {"expected": len(files), "found": len(there), "with other bytes": changed}

    # 2. the frozen tiles, hashed in the copy by the freeze tool's own method
    copy = folder / "output" / area / "tiles" / version
    digest = script("26_freeze_map.py").tree_digest(copy)[0] if copy.is_dir() else None
    if digest != p["tree_sha256"]:
        findings.append(f"output/{area}/tiles/{version}/: the copy hashes to {digest}, the frozen manifest says {p['tree_sha256']}")
    notes["tiles"] = {"tree_sha256 of the copy": digest, "manifest": p["tree_sha256"], "method": "scripts/26_freeze_map.py tree_digest"}
    # The masks and the route files are not frozen: their hashes are written down, so that the reports of
    # two uploads of one version show whether either was built again in between
    for name in ("overlays/" + version, "transit"):
        part = folder / "output" / area / name
        notes[name] = {"tree_sha256 of the copy": script("26_freeze_map.py").tree_digest(part)[0] if part.is_dir() else None}
    # ... and the stamps their addresses carry are the hashes of the route files and of the mask tiles
    # of this folder (the module docstring: THE STAMPS)
    found, notes["stamps"] = stamps(folder, p)
    findings += found

    # ... and the file of places, read again in the copy (plan read the project's)
    if p["places"] is not None:
        copy = folder / "output" / area / "places" / version / "places.json"
        try:
            doc = json.loads(copy.read_bytes())
            faults = places_faults(doc, p["meta"], version, p["place_names"])
        except (OSError, ValueError) as e:
            doc, faults = None, [f"cannot be read ({type(e).__name__})"]
        findings += [f"output/{area}/places/{version}/places.json: {f}" for f in faults]
        notes["places"] = {"places": len(doc["places"]) if doc and not faults else None,
                           "sha256 of the copy": sha(copy) if copy.is_file() else None}

    # 3. the host's limits
    sizes = {rel: (folder / rel).stat().st_size for rel in there if (folder / rel).is_file()}
    largest = max(sizes, key=sizes.get) if sizes else None
    if len(sizes) > MAX_FILES:
        findings.append(f"{len(sizes):,} files: the host takes {MAX_FILES:,} a site")
    findings += [f"{rel}: {size:,} bytes, over the host's {MAX_FILE_BYTES:,} a file" for rel, size in sizes.items() if size > MAX_FILE_BYTES]
    notes["limits"] = {"files": len(sizes), "of": MAX_FILES, "bytes": sum(sizes.values()),
                       "largest": [largest, sizes.get(largest)], "largest allowed": MAX_FILE_BYTES}
    rules = header_rules((folder / "_headers").read_text()) if (folder / "_headers").is_file() else []
    if len(rules) > MAX_HEADER_RULES:
        findings.append(f"_headers: {len(rules)} rules, the host reads {MAX_HEADER_RULES}")
    if (folder / "_headers").is_file():
        findings += [f"_headers: a line of {len(line):,} characters, the host reads {MAX_HEADER_LINE:,}"
                     for line in (folder / "_headers").read_text().splitlines() if len(line) > MAX_HEADER_LINE]
    try:
        routes = json.loads((folder / "_routes.json").read_text())
        route_rules = list(routes["include"]) + list(routes.get("exclude", []))
        if routes.get("version") != 1 or not routes["include"] or len(route_rules) > MAX_ROUTE_RULES \
                or any(len(r) > MAX_ROUTE_CHARS for r in route_rules):
            findings.append("_routes.json: not what the host reads (version 1, at least one include rule, at most "
                            f"{MAX_ROUTE_RULES} rules of at most {MAX_ROUTE_CHARS} characters)")
        if sorted(routes["include"]) != sorted(p["facts"]["live"]) or routes.get("exclude"):
            findings.append(f"_routes.json: the function would run for {routes['include']}, not for exactly the two live addresses")
    except (OSError, ValueError, KeyError, TypeError):
        findings.append("_routes.json: cannot be read")
    # ... and what each file would be sent with: one Cache-Control at most, a year for tiles and for nothing
    # else, and for mask tiles their own shorter time (MASKS)
    cache = {}
    for rel in sizes:
        path = "/" + rel
        if rel.endswith("/index.html") or rel == "index.html":
            path = path.removesuffix("index.html")
        elif rel.endswith(".html"):
            path = path.removesuffix(".html")
        values = [h.split(":", 1)[1].strip() for pattern, hs in rules if rule_matches(pattern, p["site"], path)
                  for h in hs if h.lower().startswith("cache-control:")]
        tile, mask_tile = "/map_files/" in rel, "/occlusion_files/" in rel
        if len(values) > 1:
            findings.append(f"_headers: {path} gets Cache-Control from {len(values)} rules; the host joins them into one that contradicts itself")
        elif tile != (values == [YEAR]):
            findings.append(f"_headers: {path} would be sent with Cache-Control {values[0] if values else 'of the host default'}: "
                            + ("a tile is kept for a year" if tile else "only tiles are kept for a year"))
        elif mask_tile and values != [MASKS]:
            findings.append(f"_headers: {path} would be sent with Cache-Control {values[0] if values else 'of the host default'}: "
                            f"a mask tile is sent with {MASKS}")
        sent = values[0] if values else "(the host's default: asked again every time)"
        cache[sent] = cache.get(sent, 0) + 1
    for pattern, _ in rules:
        if not pattern.startswith("https://") and not any(rule_matches(pattern, p["site"], "/" + rel) for rel in sizes):
            findings.append(f"_headers: the rule for {pattern} applies to no file of the folder")
    notes["cache"] = cache

    # 4. nothing personal and nothing of this machine in any text file; in any file at all, where the
    #    string is long enough not to turn up by chance in a picture's bytes
    whole, parts = author_words()
    # The site's own address, as this script writes it into the pages (their tags, the front door), with
    # nothing of a longer host after it: the one place where a word of the authors line may stand
    own_address = re.compile(re.escape(p["site"]) + r"(?![a-z0-9.-])")
    home, texts = str(Path.home()), 0
    places = {s for s in (home, str(REPO_ROOT), str(p["root"]), str(Path(p["root"]).resolve()), str(folder),
                          str(folder.resolve())) if len(s) >= 8}
    for rel in sizes:
        data = (folder / rel).read_bytes()
        low_bytes = data.lower()
        for place in places:
            if place.lower().encode() in low_bytes:
                findings.append(f"{rel}: holds a path of this machine")
        if b"/users/" in low_bytes and Path(rel).suffix.lower() in PICTURE_SUFFIXES:
            findings.append(f"{rel}: holds a home path")
        if Path(rel).suffix.lower() not in TEXT_SUFFIXES and Path(rel).name not in TEXT_NAMES:
            continue
        texts += 1
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            findings.append(f"{rel}: a text file that is not UTF-8")
            continue
        low = text.lower()
        if rel not in EMAIL_LIKE_ALLOWED and EMAIL_LIKE.search(low):
            findings.append(f"{rel}: holds an e-mail-like string")
        if local_path(text):
            findings.append(f"{rel}: holds a home path or another local path")
        if SESSION_LINK.search(text):
            findings.append(f"{rel}: holds a session link")
        named = own_address.sub(" ", low)
        if any(w in named for w in whole) or any(re.search(rf"(?<![^\W\d_]){re.escape(w)}(?![^\W\d_])", named) for w in parts):
            findings.append(f"{rel}: names the project's author (a word of pyproject.toml's authors line)")
    notes["text files read"] = texts

    # 5. no hidden data in pictures
    pictures = [rel for rel in sizes if Path(rel).suffix.lower() in PICTURE_SUFFIXES]
    for rel in pictures:
        findings += [f"{rel}: {what}" for what in hidden_data((folder / rel).read_bytes())]
    other = sorted(rel for rel in sizes if Path(rel).suffix.lower() not in PICTURE_SUFFIXES | TEXT_SUFFIXES
                   and Path(rel).name not in TEXT_NAMES)
    findings += [f"{rel}: neither a text file nor a picture this check can read" for rel in other]
    notes["pictures"] = {"checked": len(pictures), "how": " ".join(hidden_data.__doc__.split())}

    # 6. the words the page tests forbid: in everything a visitor's browser is given as a page, script
    #    or style sheet (the vendored library and the host's own files are not pages), with the site's
    #    own address taken out first, since an address is not a wording
    host = p["site"].removeprefix("https://")
    for rel in sizes:
        if Path(rel).suffix.lower() not in {".html", ".js", ".css"} or rel.startswith(("viewer/vendor/", "_")):
            continue
        low = (folder / rel).read_text(errors="replace").replace(host, "").lower()
        findings += [f"{rel}: has the word {word!r}, which the pages may not carry" for word in FORBIDDEN_IN_PAGES if word in low]
    about = folder / "viewer" / "about.html"
    if about.is_file():
        said = re.sub(r"<[^>]+>", " ", re.sub(r"<!--.*?-->|<head>.*?</head>", " ", about.read_text(errors="replace"), flags=re.S))
        findings += [f"viewer/about.html: says {word!r}" for word in NOT_ON_ABOUT_PAGE if word in said]

    # 7. every address the pages can ask for is a file of the folder or one of the two live addresses
    asked = page_addresses(folder, p)
    live = set(p["facts"]["live"])
    unanswered = sorted({(who, path) for who, path in asked if path not in live and not any(f in sizes for f in file_for(path))})
    findings += [f"{path}: {who} asks for it, and it is neither a file of the folder nor a live address" for who, path in unanswered]
    notes["addresses"] = {"the pages can ask for": len({path for _, path in asked}), "of them live": len(live),
                          "unanswered": len(unanswered)}

    # 8. every path a licence text names is a file of the folder, seen from where that text lies: the
    #    copy at the root names the same files as the copy beside the pages, by other paths
    named = {}
    for rel in LICENCE_TEXTS:
        if rel in sizes:
            named[rel] = LICENCE_PATH.findall((folder / rel).read_text(errors="replace"))
            findings += [f"{rel}: names {name}, which is no file of the folder seen from where that text lies"
                         for name in named[rel] if posixpath.normpath(posixpath.join(posixpath.dirname(rel), name)) not in sizes]
    notes["licence texts"] = {"paths they name": named}
    return {"findings": findings, "looked_at": notes}


# --- putting it together ----------------------------------------------------------------------------

def write(folder, files):
    """Every file of the plan into `folder`: bytes only, no modes, dates or attributes of the source."""
    for rel, source in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, bytes):
            target.write_bytes(source)
        else:
            shutil.copyfile(source, target)
        target.chmod(0o644)


def next_steps(out, p):
    """What a person does next, as lines to print. Nothing here is run by this script. The two
    commands are the host's own for a folder upload:
    https://developers.cloudflare.com/pages/get-started/direct-upload/ and
    https://developers.cloudflare.com/workers/wrangler/commands/pages/ (read Nov. 26, 2026).

    What the host's pages say of an upload once it is up, and what follows for one that should not
    have gone up (the same day's reading): every upload gets an address of its own,
    <hash>.<project>.pages.dev, which "keep[s] pointing to the same deployment until it is deleted";
    "By default, these deployment URLs are public"; the 100 most recent uploads are always kept;
    and "The latest deployment for a branch cannot be deleted". So a mended folder does not take an
    earlier upload down: it is deleted by its id, after the mended one is up.
    https://developers.cloudflare.com/pages/configuration/preview-deployments/
    https://developers.cloudflare.com/pages/platform/limits/
    The project's own pages.dev address stays reachable beside a subdomain, and need not be the
    project's name ("or your project name plus a few random characters if your project name is
    already taken"): https://developers.cloudflare.com/pages/configuration/custom-domains/ and the
    upload page above. The project's name is public either way, and "CF-Worker is added to all
    Worker subrequests sent via fetch(). It is set to the name of the zone which owns the Worker"
    (which name that is for a project of this kind the page does not say):
    https://developers.cloudflare.com/fundamentals/reference/http-headers/

    WRANGLER_SEND_METRICS=false stands in front of every command of the upload tool that is
    printed (NO_USAGE_REPORTS), so that the tool sends the host no usage reports of its own. The
    host's page on the tool's environment variables, read Nov. 26, 2026, in its Markdown form:
    "`WRANGLER_SEND_METRICS` `boolean` optional", "Options for this are `true` and `false`.
    Defaults to `true`. Controls whether Wrangler can send anonymous usage data to Cloudflare for
    this project."; and of a value given to one command: "Inline the values in your Wrangler
    command. For example, `WRANGLER_LOG="debug" npx wrangler deploy` will set the value of
    `WRANGLER_LOG` to `"debug"` for this execution of the command."
    https://developers.cloudflare.com/workers/wrangler/system-environment-variables/
    The page's first way, a .env file in the folder the tool is run in, is not used: this script
    refuses to make a site folder beside one. What the variable does not cover: npx fetching the
    tool itself, and the error reports the same page describes, which the tool asks about each
    time (WRANGLER_SEND_ERROR_REPORTS)."""
    host = p["site"].removeprefix("https://")
    own_name = not host.endswith(".pages.dev")
    project = "<PROJECT>" if own_name else host.removesuffix(".pages.dev")
    tool = f"{NO_USAGE_REPORTS} npx wrangler"
    lines = [
        "NEXT, by a person who is logged in to the right account (this script uploaded nothing):",
        f"  cd {out.parent}",
        f"  {tool} pages project create {project} --production-branch main        # once",
    ] + ([
        "  (<PROJECT>: a name that names the map and no person or account. It is public: it is in the project's",
        "   pages.dev address, and the host adds a header of its own to every request the function makes to SEPTA",
        "   and the weather service, with a name of the site, which may be this one.)",
    ] if own_name else []) + [
        f"  {tool} pages deploy {out.name} --project-name {project} --branch main --no-bundle",
        "  (--no-bundle: the function goes up byte for byte as it was tested. Another --branch name gives an",
        "   address of its own, <branch>." + project + ".pages.dev, for a first look; it is public to whoever has it.)",
        f"  ({NO_USAGE_REPORTS} in front of a command is the upload tool's own setting: with it the tool sends the",
        "   host no usage reports of its own for that command, which it does when nothing says otherwise.)",
        "  If the tool says it is not logged in, stop: do not take up any offer it prints to go on without a login.",
        "WHAT IS UP STAYS UP: every upload keeps an address of its own, <hash>." + project + ".pages.dev, which is public",
        "  to whoever has it until that upload is deleted (the host keeps the 100 most recent), and the project's own",
        "  pages.dev address stays reachable beside a subdomain. Uploading a mended folder does NOT take an earlier",
        "  upload down. To take one down, once a mended one is up (the latest upload of a branch cannot be deleted):",
        f"  {tool} pages deployment list --project-name {project}",
        f"  {tool} pages deployment delete <DEPLOYMENT_ID> --project-name {project}",
        "BY HAND, the owner:",
        f"  1. Log in, in the owner's own terminal: {tool} login, then",
        f"     {tool} whoami, and read which account it is.",
    ]
    if own_name:
        lines += [
            f"  2. In the host's dashboard: Workers & Pages > the project > Custom domains > Set up a domain: {host}",
            f"  3. At the domain's DNS provider: a CNAME record for {host} that points to the project's pages.dev",
            "     address as the dashboard shows it (the project's name, or the name and a few more characters",
            "     where the name was taken). In that order: a CNAME without step 2 answers with an error.",
        ]
    lines += ["  Before every upload: this script with --check " + str(out) + " (the same options), which must say OK."]
    return lines + robots_said(p["index"], host)


def robots_said(index, host):
    """What the assembled folder tells robots, as lines to print: what the setting it was made with
    does, what the other one would do, and what is the same with both (the module docstring: ROBOTS)."""
    both = "With both, robots.txt asks robots to leave"
    live = "the two live addresses alone, which cost a function request each."
    if not index:
        return [
            "  Robots, as assembled (--no-index, the default): robots may fetch the pages, so that a link preview can show its",
            '    card, and every static answer says "X-Robots-Tag: noindex", which tells them not to list the pages in an index.',
            f"  With --index that header is left out and the site may be indexed. {both}",
            f"    {live}",
        ]
    own = ("" if host.endswith(".pages.dev") else
           " (The project's own pages.dev name still says noindex, so that one address is indexed and not two.)")
    return [
        f"  Robots, as assembled (--index): robots may fetch the pages, and no answer of {host} says noindex: the site",
        f"    may be indexed.{own}",
        '  With --no-index, the default, every static answer says "X-Robots-Tag: noindex" instead: robots may still read',
        f"    the pages and are told not to list them in an index. {both}",
        f"    {live}",
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="the version to publish: the one the pages open by default (v1)")
    ap.add_argument("--site-url", required=True, help="the site's address, https://<host>: for the link-preview tags")
    ap.add_argument("--out", type=Path, help="the folder to make, outside the repository; it must not exist")
    ap.add_argument("--check", type=Path, metavar="FOLDER", help="check a folder assembled earlier instead of making one")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="the folder that holds output/; default: the repository")
    ap.add_argument("--index", action=argparse.BooleanOptionalAction, default=False,
                    help="leave out the noindex header, so that the site may be indexed (default: --no-index: robots "
                         "may read the pages, and a header on every static answer tells them not to index them)")
    ap.add_argument("--viewer", type=Path, default=REPO_ROOT / "viewer", help="the pages' folder (tests and trials)")
    ap.add_argument("--worker", type=Path, default=REPO_ROOT / "worker", help="the folder of the host's function (tests and trials)")
    ap.add_argument("--places-list", type=Path, default=PLACES_LIST, help="the list of places kept by hand (tests and trials)")
    ap.add_argument("--places-notes", type=Path, default=PLACES_NOTES, help="the owner's notes on the places (tests and trials)")
    args = ap.parse_args(argv)
    if (args.out is None) == (args.check is None):
        ap.error("give --out <folder to make> or --check <folder made earlier>, one of the two")

    target = (args.out or args.check).absolute()
    report_path = target.with_name(target.name + ".check.json")
    repo = REPO_ROOT.resolve()
    if args.out is not None:
        real = target.resolve()
        if real == repo or repo in real.parents or real in repo.parents:
            raise Refused(f"{target} lies in the repository (or holds it): the site folder is made outside it, so that "
                          "no upload tool finds the project's own files beside it")
        if target.exists() or target.is_symlink():
            raise Refused(f"{target} exists: name a folder that does not, or remove this one first")
        # The upload is run from the folder that holds the site folder: what the upload tool would read
        # there (secrets, or a configuration of its own that changes what it does) must not lie there
        for private in (".env", ".dev.vars", "wrangler.toml", "wrangler.json", "wrangler.jsonc"):
            if (target.parent / private).exists():
                raise Refused(f"{target.parent} holds a {private} file, which an upload tool run there would read: "
                              "make the site folder somewhere else")
    elif not target.is_dir():
        raise Refused(f"{target} is not a folder")

    p = plan(args.version, args.site_url, root=args.root, viewer=args.viewer, worker=args.worker, index=args.index,
             places_list=args.places_list, places_notes=args.places_notes)
    # A new folder is made under a name that says it is not ready, and gets its own name only when the
    # check has found nothing; whatever else happens (a finding, an error on the way), it is removed
    folder = target if args.out is None else target.with_name(f"{target.name}.assembling-{os.getpid()}")
    try:
        if args.out is not None:
            if folder.exists():
                shutil.rmtree(folder)
            write(folder, p["files"])
        result = check(folder, p)
        ok = not result["findings"]
        if args.out is not None and ok:
            folder.rename(target)
    finally:
        if args.out is not None and folder.exists():
            shutil.rmtree(folder)               # nothing that looks ready is left behind
    # Which folders the site was put together from. An OK report must not read the same for the repository's
    # own pages and for a copy of them made for a trial (--root, --viewer, --worker)
    taken = {"output": Path(p["root"]) / "output", "viewer": Path(p["viewer"]), "function": Path(p["worker"])}
    own = {"output": REPO_ROOT / "output", "viewer": REPO_ROOT / "viewer", "function": REPO_ROOT / "worker"}
    elsewhere = [name for name in taken if taken[name].resolve() != own[name].resolve()]
    report = {
        "ok": ok,
        "checked": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "folder": str(target), "site_url": p["site"], "version": p["version"], "indexed": p["index"],
        "taken_from": {name: str(path) for name, path in taken.items()}, "not_the_repositorys": elsewhere,
        "map_built": p["meta"].get("built_at"), "build_id": p["stamp"], "overlap": p["meta"].get("overlap"),
        "frozen_manifest": p["frozen"], "frozen_files": p["frozen_counts"]["files"], "frozen_bytes": p["frozen_counts"]["bytes"],
        "stamps": {what: note["stamp"] for what, note in result["looked_at"]["stamps"].items()},
        "findings": result["findings"], "looked_at": result["looked_at"],
        "left_out": p["left_out"],
        "files": sorted(p["files"]),
    }
    report_path.write_text(json.dumps(report, indent=1) + "\n")

    sizes = result["looked_at"]["limits"]
    print(f"{'OK' if ok else 'NOT OK'}: {sizes['files']:,} files, {sizes['bytes'] / 1e6:.1f} MB, largest "
          f"{sizes['largest'][0]} ({(sizes['largest'][1] or 0) / 1e6:.2f} MB); {len(result['findings'])} findings")
    for line in result["findings"][:40]:
        print(f"  FOUND  {line}")
    if len(result["findings"]) > 40:
        print(f"  ... and {len(result['findings']) - 40} more (all of them in the report)")
    for line in p["left_out"]:
        print(f"  left out: {line}")
    # The stamps the page puts into the addresses of the route files and of the mask tiles (THE STAMPS). How
    # the files are asked for is said only where it is so: under the stamp where a description carries one;
    # by their plain names where it carries none (stamps() has found that); and where it carries a word that
    # is no stamp of the build's, the finding says what the page does with it
    noted = result["looked_at"]["stamps"]
    if all(note["stamp"] for note in noted.values()):
        print("stamps: " + ", ".join(f"{note['files']} {what} {note['stamp']}" for what, note in noted.items())
              + " (each file is asked for as <file>?v=<stamp>)")
    else:
        bare = {note["description"] for note in noted.values()
                if any(found.startswith(f"{note['description']}: carries no stamp") for found in result["findings"])}
        how = lambda note: (f"{note['stamp']} (asked for as <file>?v=<stamp>)" if note["stamp"]
                            else "NONE (asked for by their plain names)" if note["description"] in bare
                            else "NONE (no stamp of the build's: see the findings)")
        print("stamps: " + ", ".join(f"{note['files']} {what} {how(note)}" for what, note in noted.items()))
    for name in elsewhere:
        print(f"  NOT THE REPOSITORY'S: {name} was taken from {taken[name]}: a trial, not the site to publish")
    print(f"report: {report_path}")
    if not ok:
        raise SystemExit(f"NOT OK: {'the folder was not kept' if args.out is not None else 'do not upload this folder'}; "
                         f"see {report_path}")
    print(f"-> {target}" if args.out is not None else f"checked: {target}")
    for line in next_steps(target, p):
        print(line)


if __name__ == "__main__":
    main()
