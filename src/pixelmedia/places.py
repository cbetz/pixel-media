"""Public places that answer on the map page: from a list kept by hand to the one file the page reads.

Nothing is ever drawn on the map for a place. The page (viewer/places.js) reads one file, places.json,
in which every listed place has the map pixels that are its own, and answers a click, a tap or a name
typed into the search box from that file alone. This module makes that file and checks it.

THE LIST (config/media_places.json) is kept by hand. Per place: a short fixed name for links ("id"),
the name, a word for what it is ("kind"), other words the search finds it by ("also"), and either the
scene buildings it stands on ("roots": a scene part's id without its last "-<number>") or the outline
it is ("ground": a file of data/raw and a name in it). No place comes from data by itself: the build
writes no name that is not in the list or given by the owner's notes.

THE OWNER'S NOTES (config/media_places_notes.toml) are laid over the list (read_notes): another name,
one sentence, a place to hide or to add, and the owner's dated word that a building is not a home.

HOMES. A place is only where the list puts it, and a private home is never listed. On top of that a
lock: a listed building that any data source on disk calls a home (home_sources) answers only when
the notes carry "not_a_home" with a month for it. Until then it is held back and the build says so.
Nothing about homes is written into places.json: a held-back place is simply not in it, and a click
on it does what a click on a lawn does.

THE PX OF A BUILDING are every px at which the scene shows one of the place's buildings in front
(building_ids: the id map of ALL buildings, a working array that is never published), on drawn
ground, less the px at which a tree of the scene stands in front and the drawing shows a crown
(ball_heights, clean_cut). A part that may be somebody's home is taken out by its scene parts
("without_parts"), never by a box of map px kept in a file.

THE PX OF A GROUND are its outline on drawn ground, less every building and 2 px round it, kept on a
4 px grid on which a cell counts only when all 16 of its px are ground (ground_cells).

THE CHECKS (check_file) are run on the file as written, its own bytes read back: no key but the
named ones, no px of a place on a building that is not listed for it, none of a ground on or beside
a building, none past drawn ground, none on which two places answer, no text that holds an address,
something like an e-mail address, a web address or a telephone number, or a word the site's pages
may not carry.

The scene read here is the one the cut was drawn from: a byte copy kept beside the cut
(frozen_scene), because every scene build replaces the file under data/processed. The build refuses
when the id map made from it does not fit the cut's published building mask.
"""

import copy
import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .projection import REPO_ROOT, IsoCamera

# ---- the numbers of the build ---------------------------------------------------------------------
FRONT_M = 0.0        # a tree ball is in front when its hit lies nearer the viewer than the building's
MIN_TREE = 12        # px: a smaller bite is not cut out of a building (it would be a tooth or a pinhole)
MIN_DRAWN = 0.5      # a bite is cut only where the DRAWING shows a crown on this share of it
MIN_PIECE = 30       # px: a smaller piece of a building (a speck between crowns) does not answer
GROUND_CELL = 4      # px: the grid a ground is kept on
KEEP_OFF = 2         # px: a ground keeps this far from every building (id map and published mask)
MIN_GROUND_BIT = 4   # cells: a smaller lone bit of a ground does not answer
MIN_PX = 40          # a place with fewer px is refused
MIN_FIT = 0.97       # the id map against the published building mask (both over either): refuse under this
MAX_SENTENCE = 140
STALE_MONTHS = 18
PAD = 8              # px round a building within which its cut is worked out

TOP_KEYS = ("map_version", "width", "height", "note", "places")
PLACE_KEYS = frozenset({"id", "name", "kind", "group", "cell", "box", "at", "runs", "line", "also", "outline"})
NEEDED_KEYS = frozenset({"id", "name", "kind", "group", "cell", "box", "at", "runs"})
GROUPS = ("civic", "school", "station", "worship", "landmark building", "historic house", "park", "cemetery")
LIST_KEYS = frozenset({"id", "name", "kind", "group", "also", "roots", "without_parts", "shave", "ground",
                       "sources", "why"})
NOTE = "Public places of this map that answer to a click or to their name. The list is kept by hand."
HOME_SOURCES = ("landuse", "nsi", "usa", "osm")
# OpenStreetMap's building values that say people live there
HOME_OSM = ("house", "detached", "residential", "terrace", "apartments", "semidetached_house", "bungalow",
            "dormitory")
HOME_USA = ("single family dwelling", "multi - family dwelling", "nursing home")


class Refused(ValueError):
    """The build will not go on: the list, the notes or the data are not what they must be."""


# ---- the cut's camera -------------------------------------------------------------------------------

@dataclass(frozen=True)
class View:
    """How local metres become map px in one cut: the camera's two screen axes, metres per px, the
    camera's elevation in radians, the screen px of map px (0, 0), and the canvas."""
    right: tuple
    up: tuple
    mpp: float
    elevation: float
    ox: int
    oy: int
    width: int
    height: int

    @classmethod
    def of(cls, cam: IsoCamera, meta: dict) -> "View":
        _, right, up = cam.basis
        ox, oy = meta["lattice_origin_px"]
        return cls(tuple(float(v) for v in right), tuple(float(v) for v in up), float(cam.meters_per_pixel),
                   math.radians(cam.elevation_deg), int(ox), int(oy), int(meta["width"]), int(meta["height"]))

    @property
    def lift(self) -> float:
        """Px a point rises on the map per metre of height."""
        return self.up[2] / self.mpp

    def ground_px(self, e, n):
        """Local metres at height 0 -> map px (x right, y down)."""
        e, n = np.asarray(e, float), np.asarray(n, float)
        return ((e * self.right[0] + n * self.right[1]) / self.mpp - self.ox,
                -(e * self.up[0] + n * self.up[1]) / self.mpp - self.oy)

    def local_of_px(self, x: float, y: float) -> tuple:
        """The local point at height 0 that is drawn at map px (x, y)."""
        a = np.array([[self.right[0], self.right[1]], [-self.up[0], -self.up[1]]]) / self.mpp
        e, n = np.linalg.solve(a, np.array([x + self.ox, y + self.oy], float))
        return float(e), float(n)


# ---- the scene the cut was drawn from ------------------------------------------------------------------

def frozen_scene_path(version: str, area: str, root=None) -> Path:
    return Path(root or REPO_ROOT) / "output" / "media" / "frozen_src" / str(version) / f"{area}_scene.json"


def frozen_scene(version: str, area: str, root=None) -> tuple:
    """(the scene the cut was drawn from, the sha256 of its file). The byte copy lies beside a record,
    FROZEN_SRC.json, that names its bytes and sha256; Refused when either is missing or they differ."""
    path = frozen_scene_path(version, area, root)
    record = path.parent / "FROZEN_SRC.json"
    if not path.exists() or not record.exists():
        raise Refused(f"{path} or its record FROZEN_SRC.json is missing: the places of a cut are worked out "
                      "from a byte copy of the scene it was drawn from, kept when the cut was made")
    said = json.loads(record.read_text())
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if said.get("file") != path.name or said.get("sha256") != sha or said.get("bytes") != len(raw):
        raise Refused(f"{path} is not the file its record names ({len(raw)} bytes, sha256 {sha})")
    return json.loads(raw), sha


def root_of(part_id: str) -> str:
    return str(part_id).rsplit("-", 1)[0]


def numbers(parts) -> tuple:
    """({root: building number 1..N} in the order of the scene's parts, each part's number)."""
    number, of_part = {}, []
    for b in parts:
        of_part.append(number.setdefault(root_of(b["id"]), len(number) + 1))
    return number, np.array(of_part, np.int32)


def building_ids(parts, view: View) -> tuple:
    """The id map of ALL buildings of a scene: every part is a prism from z0 to h, and along a line
    of sight the surface seen is the highest hit. Returns (idmap uint16: the building number, 0 = none;
    zhit float32: the hit's height in metres, -1 where no building; {root: number}; part uint16: the
    part seen, a 1-based index into `parts`, 0 = none). A working array: it is never published."""
    from rasterio import features
    from rasterio.transform import Affine

    H, W, K = view.height, view.width, view.lift
    number, part_no = numbers(parts)
    if len(number) > 65535 or len(parts) > 65535:
        raise Refused("the scene has more buildings or parts than the id map can number")
    zbuf = np.full((H, W), -1.0, np.float32)
    part = np.zeros((H, W), np.uint16)

    def burn(rings, x0, y0, w, h, dy):
        geom = {"type": "Polygon", "coordinates": [[(float(x), float(y - dy)) for x, y in r] for r in rings]}
        return features.rasterize([(geom, 1)], out_shape=(h, w), transform=Affine.translation(x0, y0), fill=0,
                                  all_touched=False, dtype="uint8").astype(bool)

    for i, b in enumerate(parts):
        z0, h = float(b.get("z0") or 0.0), float(b["h"])
        lift, drop = K * h, int(round(K * (h - z0)))
        for poly in b["polys"]:
            rings = [np.column_stack(view.ground_px(*np.asarray(r, float).T)) for r in poly if len(r) >= 3]
            if not rings:
                continue
            xs = np.concatenate([r[:, 0] for r in rings])
            ys = np.concatenate([r[:, 1] for r in rings])
            x0, x1 = int(math.floor(xs.min())), int(math.ceil(xs.max())) + 1
            y0, y1 = int(math.floor(ys.min() - lift)), int(math.ceil(ys.max() - lift)) + 1 + drop
            ax, ay, bx, by = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if ax >= bx or ay >= by:
                continue
            w, hh = x1 - x0, y1 - y0
            cap = burn(rings, x0, y0, w, hh, lift)
            rows = np.arange(hh, dtype=np.int32)[:, None]
            last = np.maximum.accumulate(np.where(cap, rows, -10**6), axis=0)
            hit = last >= rows - drop
            z = (h - (rows - last) / K).astype(np.float32)
            sl = (slice(ay - y0, by - y0), slice(ax - x0, bx - x0))
            hit, z = hit[sl], z[sl]
            zb = zbuf[ay:by, ax:bx]
            upd = hit & (z > zb + 1e-4)
            zb[upd] = z[upd]
            part[ay:by, ax:bx][upd] = i + 1
    seen = part > 0
    idmap = np.zeros((H, W), np.uint16)
    idmap[seen] = part_no[part[seen].astype(np.int64) - 1]
    return idmap, zbuf, number, part


def ball_heights(trees, view: View) -> np.ndarray:
    """The highest hit on any tree ball of the scene along each line of sight, in metres (-1 where
    there is no ball). A ball is an ellipsoid r wide and 0.9 r high whose middle is 1.5 + 1.1 r up,
    as the renderer draws a tree ([east, north, r])."""
    H, W, mpp = view.height, view.width, view.mpp
    se, ce = math.sin(view.elevation), math.cos(view.elevation)
    ballz = np.full((H, W), -1.0, np.float32)
    if not len(trees):
        return ballz
    t = np.array([row[:3] for row in trees], float)
    e, n, rr = t[:, 0], t[:, 1], t[:, 2]
    hh = 1.5 + 1.1 * rr
    sx, sy = view.ground_px(e, n)
    sy = sy - hh * view.lift
    rxs = rr / mpp
    rys = np.sqrt((rr * se) ** 2 + (0.9 * rr * ce) ** 2) / mpp
    for cx, cy, rx, ry, r in zip(sx, sy, rxs, rys, rr):
        a, b, hc = r, 0.9 * r, 1.5 + 1.1 * r
        x0, x1 = max(0, int(math.floor(cx - rx))), min(W, int(math.ceil(cx + rx)) + 1)
        y0, y1 = max(0, int(math.floor(cy - ry))), min(H, int(math.ceil(cy + ry)) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = (xx + 0.5 - cx) * mpp, (yy + 0.5 - cy) * mpp
        A = ce * ce / (a * a) + se * se / (b * b)
        B = 2 * dy * se * ce * (1 / (b * b) - 1 / (a * a))
        C = (dx * dx + dy * dy * se * se) / (a * a) + dy * dy * ce * ce / (b * b) - 1
        disc = B * B - 4 * A * C
        inside = disc >= 0
        tt = (-B - np.sqrt(np.where(inside, disc, 0))) / (2 * A)
        z = (hc + (-dy * ce - tt * se)).astype(np.float32)
        w = ballz[y0:y1, x0:x1]
        upd = inside & (z > w)
        w[upd] = z[upd]
    return ballz


def tree_gap(ballz: np.ndarray, zhit: np.ndarray) -> np.ndarray:
    """How far a tree ball stands in FRONT of the building seen at a px, in metres (-99: no ball there,
    or no building)."""
    return np.where((ballz > 0) & (zhit >= 0), ballz - zhit, np.float32(-99)).astype(np.float16)


def drawn_cells(lattice: dict, size: int, width: int, height: int) -> np.ndarray:
    """True on drawn ground: the lattice cells that have a frame (transit.map_lattice's cells)."""
    cells = np.zeros((height, width), bool)
    for col, row in lattice["cells"]:
        cells[row * size:(row + 1) * size, col * size:(col + 1) * size] = True
    return cells


def published_mask(overlay: Path, width: int, height: int) -> np.ndarray:
    """The cut's published building mask at full size (True = a building is drawn here): the top
    level of the pyramid scripts/36_build_occlusion.py wrote. A deck's blue is no building."""
    from PIL import Image

    overlay = Path(overlay)
    try:
        info = json.loads((overlay / "occlusion.json").read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{overlay / 'occlusion.json'} cannot be read ({e}): build the cut's building masks first "
                      "(scripts/36_build_occlusion.py)") from None
    if (info.get("width"), info.get("height")) != (width, height):
        raise Refused(f"{overlay / 'occlusion.json'} is for a canvas of {info.get('width')} x {info.get('height')} px")
    size, top = int(info["tile_size"]), max(info["levels"])
    out = np.zeros((height, width), bool)
    tiles = sorted((overlay / "occlusion_files" / str(top)).glob("*.png"))
    if len(tiles) != -(-width // size) * -(-height // size):
        raise Refused(f"{overlay}: the top level of the building masks is not whole ({len(tiles)} tiles)")
    for p in tiles:
        col, row = (int(v) for v in p.stem.split("_"))
        t = np.asarray(Image.open(p).convert("RGB"))
        out[row * size:row * size + t.shape[0], col * size:col * size + t.shape[1]] = t[..., 0] > 127
    return out


def fit_of(idmap: np.ndarray, mask: np.ndarray, cells: np.ndarray) -> dict:
    """How well the id map fits the published building mask on drawn ground."""
    idb = idmap > 0
    both, either = int((idb & mask & cells).sum()), int(((idb | mask) & cells).sum())
    return {"both": both, "either": either, "overlap_both_over_either": round(both / either, 5) if either else 0.0,
            "px_that_agree_share_of_drawn_ground": round(float((idb == mask)[cells].mean()), 6) if cells.any() else 0.0,
            "refused_under": MIN_FIT}


# ---- small morphology on boolean arrays ------------------------------------------------------------------

def _square(a, size, op):
    r = size // 2
    p = np.pad(a, r, constant_values=op is np.logical_and)
    h, w = a.shape
    out = p[:, 0:w].copy()
    for dx in range(1, size):
        op(out, p[:, dx:dx + w], out=out)
    res = out[0:h].copy()
    for dy in range(1, size):
        op(res, out[dy:dy + h], out=res)
    return res


def dilate(a, r):
    """Grow by r px (a square of 2r + 1)."""
    return _square(a, 2 * r + 1, np.logical_or) if r > 0 else a


def erode(a, r):
    return _square(a, 2 * r + 1, np.logical_and) if r > 0 else a


def _disc(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r + r * 0.5


def dilate_disc(a, r):
    if r <= 0:
        return a
    k = _disc(r)
    p = np.pad(a, r, constant_values=False)
    h, w = a.shape
    out = np.zeros_like(a)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            if k[dy, dx]:
                out |= p[dy:dy + h, dx:dx + w]
    return out


def erode_disc(a, r):
    return ~dilate_disc(~a, r) if r > 0 else a


def components(a, eight=True) -> tuple:
    """Label the True px of a small boolean array: (labels int32, 0 = none; how many). A plain flood fill."""
    h, w = a.shape
    lab = np.zeros((h, w), np.int32)
    seen = np.zeros((h, w), bool)
    nb = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if eight else [])
    n = 0
    for y, x in np.argwhere(a):
        if seen[y, x]:
            continue
        n += 1
        stack = [(int(y), int(x))]
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            lab[cy, cx] = n
            for dy, dx in nb:
                yy, xx = cy + dy, cx + dx
                if 0 <= yy < h and 0 <= xx < w and a[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
    return lab, n


def crown_colour(rgb) -> np.ndarray:
    """True where a pixel of the drawing has a crown's green (measured on v1)."""
    a = rgb[..., :3].astype(np.float32)
    mx, mn = a.max(2), a.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    g = a[..., 1]
    return (g >= mx - 1) & (sat > 0.45) & (a[..., 0] < 0.66 * g) & (g > 24) & (g < 160)


def dark(rgb, most=50) -> np.ndarray:
    """True where the drawing is as dark as its own outlines."""
    return rgb[..., :3].max(2) < most


def runs(mask) -> list:
    """A boolean array as runs: for every row that has any, [row, n, x0, len, x0, len, ...]."""
    out = []
    for y in np.nonzero(mask.any(1))[0]:
        row = np.concatenate([[False], mask[y], [False]])
        d = np.flatnonzero(row[1:] != row[:-1])
        out += [int(y), len(d) // 2] + [int(v) for pair in zip(d[::2], d[1::2] - d[::2]) for v in pair]
    return out


def unruns(r, w: int, h: int) -> np.ndarray:
    """The reverse of runs(): a boolean array of (h, w). ValueError when the numbers do not fit it."""
    a = np.zeros((h, w), bool)
    i = 0
    while i < len(r):
        if i + 1 >= len(r):
            raise ValueError("runs: a row without its count")
        y, n = r[i], r[i + 1]
        if not (0 <= y < h) or n < 1 or i + 2 + 2 * n > len(r):
            raise ValueError("runs: a row outside the box, or a count that runs past the list")
        for k in range(n):
            x0, ln = r[i + 2 + 2 * k], r[i + 3 + 2 * k]
            if x0 < 0 or ln < 1 or x0 + ln > w:
                raise ValueError("runs: a run outside the box")
            a[y, x0:x0 + ln] = True
        i += 2 + 2 * n
    return a


# ---- the texts ------------------------------------------------------------------------------------------

_STREET_WORD = (r"(?:st|street|ave|avenue|av|rd|road|pike|ln|lane|blvd|boulevard|way|sq|square|dr|drive|ct|court|"
                r"pl|place|ter|terrace|hwy|highway|cir|circle|aly|alley)")
# ... and those of them that are hardly anything but a street's ("a place for films" and "a long way" are not)
_STREET_WORD_SURE = r"(?:st|street|ave|avenue|av|rd|road|pike|ln|lane|blvd|boulevard|dr|drive|hwy|highway)"
# In a sentence a street's name is written with capitals ("12 Olive Street"); a year followed by plain words
# ("opened in 1927 as a place for films") is no address. A text that is all lower case is held to the wider
# form, and so is any text for a number that is no year before a word that is surely a street's ("12 olive
# street" in a sentence that has a capital elsewhere). A comma may follow the number ("12, Olive Street").
_NUMBER_STREET_CAP = re.compile(rf"\b\d{{1,5}}[A-Za-z]?,?\s+(?:[NSEW]\.?\s+)?(?:(?:[A-Z][\w'.-]*|\d+(?:st|nd|rd|th))\s+)"
                                rf"{{1,3}}(?i:{_STREET_WORD})\b")
_NUMBER_STREET_ANY = re.compile(rf"\b\d{{1,5}}[a-z]?,?\s+(?:[nsew]\.?\s+)?(?:[\w'.-]+\s+){{1,3}}{_STREET_WORD}\b", re.I)
_NUMBER_STREET_SURE = re.compile(rf"\b(?!(?:1[5-9]|20)\d\d\b)\d{{1,5}}[a-z]?,?\s+(?:[nsew]\.?\s+)?(?:[\w'.-]+\s+){{1,3}}"
                                 rf"{_STREET_WORD_SURE}\b", re.I)
_EMAIL_LIKE = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}|@", re.I)
_WEB_LIKE = re.compile(r"\bwww\.|https?:|\b[\w-]+\.(?:com|org|net|gov|edu|us|info|io|co|biz|me|tv|app|dev|page|site|online|"
                       r"shop|store|church|museum)\b", re.I)
_PHONE_LIKE = re.compile(r"(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\b\d{3}[\s./-])\d{3}[\s.-]\d{4}\b|\b\d{3}[\s.-]\d{4}\b|\b\d{7,}\b")
_MONTH = re.compile(r"^(20\d\d)-(0[1-9]|1[0-2])$")
_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_DIGITS_ONLY = re.compile(r"[\d\s.,-]+")


def text_faults(text, forbidden=(), what="text") -> list:
    """Every fault of one text that the site may show (a name, a kind, a sentence, another word):
    stray blanks, a line break, '<' or '>', a house number with a street word, something like an
    e-mail address, a web address or a telephone number, a word the site's pages may not carry."""
    if not isinstance(text, str) or not text.strip():
        return [f"{what}: empty or not a text"]
    out = []
    if text != text.strip() or "  " in text:
        out.append(f"{what}: stray blanks")
    if "\n" in text or "\r" in text or "\t" in text:
        out.append(f"{what}: holds a line break")
    if "<" in text or ">" in text:
        out.append(f"{what}: holds '<' or '>'")
    if (_NUMBER_STREET_CAP.search(text) or _NUMBER_STREET_SURE.search(text)
            or (text == text.lower() and _NUMBER_STREET_ANY.search(text))):
        out.append(f"{what}: holds a house number with a street word")
    if _EMAIL_LIKE.search(text):
        out.append(f"{what}: holds something like an e-mail address")
    if _WEB_LIKE.search(text):
        out.append(f"{what}: holds something like a web address")
    if _PHONE_LIKE.search(text):
        out.append(f"{what}: holds something like a telephone number")
    low = text.lower()
    out += [f"{what}: holds the word {w!r}, which the site's pages may not carry" for w in forbidden if w in low]
    return out


def slug(name: str) -> str:
    """A place's short fixed name for links, from its name."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower().replace("&", "and").replace("'", "")).strip("-")


def _short_street(text: str) -> str:
    return re.sub(r"\bstreet\b", "st", re.sub(r"\bavenue\b", "ave", re.sub(r"\broad\b", "rd", text)))


def word_faults(places, forbidden=(), generic=None, streets=(), owner_words=None) -> dict:
    """The faults of the words of a list of places ({"id", "name", "kind", "group", optional "line"
    and "also"}), by kind of fault. generic: the plain words another word may be made of (None: any);
    streets: the map's street names in lower case (another word may not be one: an address must
    never be taken for a place); owner_words: {id: the other words the owner gave}, which need not
    be generic."""
    f = {"names_with_the_word_apartment": [], "names_of_digits_only": [],
         "ids_not_lower_case_letters_digits_hyphens": [], "kinds_empty": [], "groups_unknown": [],
         "texts_with_a_fault": [], "also_not_lower_case": [], "also_that_is_a_street_name": [],
         "also_words_outside_the_generic_list": [], "lines_too_long": []}
    owner_words = owner_words or {}
    short_streets = {_short_street(s) for s in streets}
    for q in places:
        pid = str(q.get("id"))
        if "apartment" in str(q.get("name", "")).lower():
            f["names_with_the_word_apartment"].append(pid)
        if isinstance(q.get("name"), str) and _DIGITS_ONLY.fullmatch(q["name"]):
            f["names_of_digits_only"].append(pid)
        if not _ID.fullmatch(pid) or len(pid) > 80:            # (the page takes a short name of 80 characters at most)
            f["ids_not_lower_case_letters_digits_hyphens"].append(pid)
        if not str(q.get("kind") or "").strip():
            f["kinds_empty"].append(pid)
        if q.get("group") not in GROUPS:
            f["groups_unknown"].append(pid)
        for key in ("name", "kind", "line"):
            if key in q:
                f["texts_with_a_fault"] += text_faults(q[key], forbidden, f"{pid}.{key}")
        if isinstance(q.get("line"), str) and len(q["line"]) > MAX_SENTENCE:
            f["lines_too_long"].append(pid)
        for w in q.get("also") or []:
            faults = text_faults(w, forbidden, f"{pid}.also")
            f["texts_with_a_fault"] += faults
            if faults and not isinstance(w, str):
                continue
            if w != w.lower():
                f["also_not_lower_case"].append(f"{pid}: {w}")
            if w in streets or _short_street(w) in short_streets:
                f["also_that_is_a_street_name"].append(f"{pid}: {w}")
            if generic is not None and w not in owner_words.get(pid, ()):
                f["also_words_outside_the_generic_list"] += [f"{pid}: {x}" for x in re.findall(r"[a-z0-9']+", w)
                                                             if x not in generic]
    return f


# ---- the list and the owner's notes -----------------------------------------------------------------------

def read_list(path) -> dict:
    """The hand-kept list, checked: {"generic_words": set, "places": [entry]}. Each entry gets every
    key (empty where the file has none). Refused on a word the build does not know, on an entry that
    is not exactly one of a building ("roots") and a ground ("ground"), and on two entries with one id
    or one name."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refused(f"{path} cannot be read as the list of places ({e})") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("places"), list):
        raise Refused(f'{path}: the list of places is {{"about", "generic_words": [...], "places": [...]}}')
    extra = set(doc) - {"about", "generic_words", "places"}
    if extra:
        raise Refused(f"{path}: a word the build does not know at the top: {sorted(extra)}")
    out, ids, names = [], set(), set()
    for e in doc["places"]:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str) or not isinstance(e.get("id"), str):
            raise Refused(f"{path}: every entry needs an id and a name")
        unknown = set(e) - LIST_KEYS
        if unknown:
            raise Refused(f"{path}: the entry {e['name']!r} has a word the build does not know: {sorted(unknown)}")
        if ("roots" in e) == ("ground" in e):
            raise Refused(f"{path}: the entry {e['name']!r} must be a building ('roots') or a ground ('ground'), "
                          "one of the two")
        if e["id"] in ids or e["name"] in names:
            raise Refused(f"{path}: two entries with one id or one name ({e['name']!r})")
        ids.add(e["id"])
        names.add(e["name"])
        roots = e.get("roots") or []
        if "roots" in e and (not roots or not all(isinstance(r, str) and r for r in roots)):
            raise Refused(f"{path}: the entry {e['name']!r} names no scene building")
        without = e.get("without_parts") or {}
        if not isinstance(without, dict) or not all(
                r in roots and isinstance(ks, list) and ks and all(isinstance(k, int) and not isinstance(k, bool)
                                                                   for k in ks) for r, ks in without.items()):
            raise Refused(f"{path}: 'without_parts' of {e['name']!r} must be {{one of its scene buildings: "
                          "[part numbers]}")
        ground = e.get("ground")
        if "ground" in e and not (isinstance(ground, dict) and set(ground) == {"file", "name"}
                                  and all(isinstance(v, str) and v for v in ground.values())
                                  and Path(ground["file"]).name == ground["file"]):
            raise Refused(f"{path}: 'ground' of {e['name']!r} must be {{\"file\": a file of data/raw, \"name\": "
                          "a name in it}")
        shave = e.get("shave") or 0
        if isinstance(shave, bool) or not isinstance(shave, int) or not 0 <= shave <= 8:
            raise Refused(f"{path}: 'shave' of {e['name']!r} must be a whole number of px from 0 to 8")
        out.append({"id": e["id"], "list_name": e["name"], "name": e["name"], "kind": e.get("kind"),
                    "group": e.get("group"), "also": list(e.get("also") or []), "roots": list(roots),
                    "without_parts": {r: list(ks) for r, ks in without.items()}, "shave": shave, "ground": ground,
                    "sources": list(e.get("sources") or []), "why": str(e.get("why") or ""), "line": None,
                    "owner_words": [], "by_owner": [], "not_a_home": None, "checked": None})
    generic = doc.get("generic_words")
    if generic is not None and not (isinstance(generic, list) and all(isinstance(w, str) for w in generic)):
        raise Refused(f"{path}: 'generic_words' must be a list of words")
    return {"generic_words": None if generic is None else set(generic), "places": out}


NOTE_KEYS = frozenset({"name", "add", "show_as", "kind", "say", "hide", "why", "at", "also", "also_called",
                       "not_a_home", "checked"})
NOT_YET = {"link": "a website link on a card is not supported yet"}


def months_between(a: str, b: str) -> int:
    (ya, ma), (yb, mb) = (int(v) for v in a.split("-")), (int(v) for v in b.split("-"))
    return (yb - ya) * 12 + (mb - ma)


def read_notes(path, listed_names, forbidden=(), this_month="2026-11") -> dict:
    """The blocks of the owner's notes file, checked: {"by_name": {a listed name: its block}, "adds":
    [blocks of new places], "warnings": [...], "blocks": how many}. A file of [[place]] blocks:

        name        a place of the list, by the name the list prints        (or `add`, never both)
        add         the name of a place the list does not have; needs `kind` and `at`
        show_as     the name as the owner says it (the place's short link name stays)
        kind        the word for what it is
        say         ONE sentence of the owner's, at most 140 characters
        hide        true: the place does not answer; only `why` may stand beside it
        why         a remark for the record
        at          [longitude, latitude]: a point on the new place (with `add`)
        also        further points [[lon, lat], ...]: more buildings joined to the place
        also_called other words the search finds the place by (lower case)
        not_a_home  "YYYY-MM": the owner has looked, and nobody lives in the building
        checked     "YYYY-MM": the month the owner last looked at the place

    A typing slip must fail, not vanish: Refused on a word that is not known, on a name that is not
    on the list and carries no `add`, on two blocks for one place, on a text with a fault
    (text_faults), on a sentence that is too long, on a month that is not a month or has not come
    yet, on `hide` together with anything but `why`, and on a link. A warning for a month older
    than 18 months."""
    path = Path(path)
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise Refused(f"the notes file cannot be read: {e}") from None
    except tomllib.TOMLDecodeError as e:
        raise Refused(f"the notes file is not TOML: {e}") from None
    extra = set(doc) - {"place"}
    if extra:
        raise Refused(f"the notes file has a word it does not know at the top: {sorted(extra)}")
    blocks = doc.get("place", [])
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise Refused("the notes file's 'place' is not a list of [[place]] blocks")
    by_name, adds, warnings, seen = {}, [], [], set()
    for i, b in enumerate(blocks, 1):
        where = f"notes block {i}"
        for k in b:
            if k in NOT_YET:
                raise Refused(f"{where}: '{k}': {NOT_YET[k]}")
            if k not in NOTE_KEYS:
                raise Refused(f"{where}: the word '{k}' is not known (known: {', '.join(sorted(NOTE_KEYS))})")
        if ("name" in b) == ("add" in b):
            raise Refused(f"{where}: needs exactly one of 'name' (a place of the list) and 'add' (a new place)")
        title = b.get("name", b.get("add"))
        if not isinstance(title, str) or not title.strip():
            raise Refused(f"{where}: the name is empty or not a text")
        if title in seen:
            raise Refused(f"{where}: two blocks for one place ({title!r})")
        seen.add(title)
        if "hide" in b:
            if b["hide"] is not True:
                raise Refused(f"{where}: 'hide' must be true (leave the line out to show the place)")
            beside = sorted(set(b) - {"name", "hide", "why"})
            if beside:
                raise Refused(f"{where}: 'hide' stands together with {beside}: only 'why' may stand beside it")
        for k in ("show_as", "kind", "say", "add"):
            if k in b:
                faults = text_faults(b[k], forbidden, f"{where}, '{k}'")
                if k in ("show_as", "add") and isinstance(b[k], str) and _DIGITS_ONLY.fullmatch(b[k]):
                    faults.append(f"{where}, '{k}': a name of digits only")
                if faults:
                    raise Refused("; ".join(faults))
        if "say" in b and len(b["say"]) > MAX_SENTENCE:
            raise Refused(f"{where}: the sentence has {len(b['say'])} characters, over {MAX_SENTENCE}")
        if "why" in b and not isinstance(b["why"], str):
            raise Refused(f"{where}: 'why' is not a text")
        for k in ("not_a_home", "checked"):
            if k in b:
                if not isinstance(b[k], str) or not _MONTH.match(b[k]):
                    raise Refused(f"{where}: '{k}' must be a month written \"YYYY-MM\", not {b[k]!r}")
                if months_between(b[k], this_month) < 0:
                    raise Refused(f"{where}: '{k}' is a month that has not come yet ({b[k]})")
                if months_between(b[k], this_month) > STALE_MONTHS:
                    warnings.append(f"{where} ({title}): '{k}' is {b[k]}, over {STALE_MONTHS} months ago: look again")
        if "also_called" in b:
            words = b["also_called"]
            if not isinstance(words, list) or not words:
                raise Refused(f"{where}: 'also_called' must be a list of words")
            for w in words:
                faults = text_faults(w, forbidden, f"{where}, 'also_called' {w!r}")
                if isinstance(w, str) and w != w.lower():
                    faults.append(f"{where}, 'also_called' {w!r}: not lower case")
                if faults:
                    raise Refused("; ".join(faults))

        def point(v, k):
            ok = (isinstance(v, list) and len(v) == 2 and all(isinstance(c, float) for c in v)
                  and -180 <= v[0] <= 180 and -90 <= v[1] <= 90)
            if not ok:
                raise Refused(f"{where}: '{k}' must be [longitude, latitude] with decimals, not {v!r}")

        if "at" in b:
            point(b["at"], "at")
        if "also" in b:
            if not isinstance(b["also"], list) or not b["also"]:
                raise Refused(f"{where}: 'also' must be a list of further points [[longitude, latitude], ...]")
            for v in b["also"]:
                point(v, "also")
        if "add" in b:
            if "kind" not in b or "at" not in b:
                raise Refused(f"{where}: a new place ('add') needs 'kind' and 'at' (a point on it)")
            if b["add"] in listed_names:
                raise Refused(f"{where}: 'add' names a place the list already has ({b['add']!r}): use 'name'")
            adds.append(b)
        else:
            if "at" in b:
                raise Refused(f"{where}: 'at' belongs to a new place ('add'); further points of a listed place "
                              "go under 'also'")
            if b["name"] not in listed_names:
                raise Refused(f"{where}: {b['name']!r} is not on the list and carries no 'add' and point")
            by_name[b["name"]] = b
    return {"by_name": by_name, "adds": adds, "warnings": warnings, "blocks": len(blocks)}


# ---- which buildings a data source calls a home ---------------------------------------------------------------

def root_outlines(parts) -> dict:
    """{root: the union of its parts' outlines, a shapely geometry in local metres}, in scene order."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    groups = {}
    for b in parts:
        polys = groups.setdefault(root_of(b["id"]), [])
        for poly in b["polys"]:
            if len(poly[0]) >= 3:
                p = Polygon(poly[0], [h for h in poly[1:] if len(h) >= 3])
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty:
                    polys.append(p)
    return {root: unary_union(polys) for root, polys in groups.items() if polys}


def home_signal(ev: dict) -> list:
    """The sources that call one building a home, from one entry of facade_attrs.evidence():
    "landuse" (residential or mixed-use land), "nsi" (an inventory point with a residential
    occupancy other than lodging), "usa" (a dwelling or a nursing home, or a residential outline of
    no named use), "osm" (a building value for a house or flats)."""
    out = []
    lu = ev.get("landuse")
    if lu:
        sub = (lu.get("sub") or lu.get("cat") or "").lower()
        if sub.startswith("parking"):
            sub = sub.split("-", 1)[1].strip() if "-" in sub else ""
        if "residential" in sub or lu.get("mixed") or "mixed-use" in sub:
            out.append("landuse")
    occ = [str(x["occ"]).upper().split("-")[0] for x in ev.get("nsi") or []]
    if any(o.startswith("RES") and o != "RES4" for o in occ):
        out.append("nsi")
    usa = ev.get("usa")
    if usa:
        prim, cls = (usa.get("prim") or "").strip().lower(), (usa.get("cls") or "").strip().lower()
        if prim in HOME_USA or (cls == "residential" and prim in ("", "unclassified")):
            out.append("usa")
    if str((ev.get("osm") or {}).get("building")) in HOME_OSM:
        out.append("osm")
    return out


LOCK_LAYERS = ("landuse.geojson", "nsi.geojson", "structures_usa.geojson", "buildings_osm.json")


def home_sources(parts, cfg: dict, raw=None, buildings=None) -> tuple:
    """({root: the sources that call that scene building a home} for every building of the scene, the
    ids the area's footprints file holds), by the project's own joins (facade_attrs.evidence) to the
    land use, the two structure inventories and OpenStreetMap's tags. Read from the files on disk
    every time, and each of the four layer files must hold exactly as many records as the download
    log says it had (data/raw/MANIFEST.json "feature_count"): Refused when one is missing, empty or
    of another size, because a lock that reads half its sources would pass what it must hold back.
    (OpenStreetMap's word on a building reaches the joins through the footprints file, by the
    building's id: build() refuses a listed building that file does not have.)

    No landmark file is read (the joins are given none), and nothing of this table is ever written
    into places.json."""
    from . import facade_attrs, footprints, sources

    raw = Path(raw) if raw is not None else sources.RAW
    try:
        logged = json.loads((raw / "MANIFEST.json").read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"the homes lock cannot be applied: the download log {raw / 'MANIFEST.json'} cannot be read "
                      f"({type(e).__name__}), and each layer is held to the count it logged") from None
    for suffix in LOCK_LAYERS:
        layer = raw / f"{cfg['name']}_{suffix}"
        try:
            body = json.loads(layer.read_text())
            n = len(body["elements"] if layer.suffix == ".json" else body["features"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise Refused(f"the homes lock cannot be applied: {layer} cannot be read ({type(e).__name__})") from None
        want = (logged.get(layer.name) or {}).get("feature_count")
        if not n or n != want:
            raise Refused(f"the homes lock cannot be applied: {layer.name} holds {n:,} records and the download log "
                          f"says {want}: fetch the layer again")
    path = Path(buildings or footprints.buildings_path(cfg))
    if not path.exists():
        raise Refused(f"{path} is missing: the homes lock needs the area's footprints")
    merged = {str((f.get("properties") or {}).get("objectid")): f.get("properties") or {}
              for f in json.loads(path.read_text())["features"]}
    layers = facade_attrs.load_layers(cfg, raw=raw, landmarks="")
    needed = [m for m in layers["missing"] if any(k in m for k in ("landuse", "nsi", "structures_usa", "buildings_osm"))]
    if needed:
        raise Refused(f"the homes lock cannot be applied: {', '.join(needed)} missing in {raw}")
    outlines = root_outlines(parts)
    items = [{"id": root, "geom": geom, "props": dict(merged.get(root, {}))} for root, geom in outlines.items()]
    ev = facade_attrs.evidence(items, layers, facade_attrs.params(cfg))
    return {it["id"]: home_signal(e) for it, e in zip(items, ev)}, frozenset(merged)


# ---- the px of a building ---------------------------------------------------------------------------------------

def clean_cut(sil, front, drawn, other, ground) -> tuple:
    """The px of a building that answer, and counts. sil: the building's px; front: its px behind a
    tree ball; drawn: px the drawing shows crown-green or outline-dark; other: px of buildings that
    are not this place's; ground: px on which the id map shows no building at all.

    A bite of the balls is cut only when it is at least MIN_TREE px and the drawing shows a crown (its
    green, or the black line round it) on at least MIN_DRAWN of it: a ball the drawing left out cuts
    nothing. The scene's balls do not sit exactly on the drawn crowns, so the parts of the cut that are
    under 3 px thick are dropped (where a ball laps a px or two over a building's edge it would leave
    a tooth), then the cut is closed by 1 px (slivers of wall between two crowns go with the crowns).
    Within 3 px of the cut the remaining px are opened by 1 px (spurs and seams of wall one or two px
    wide are taken off). Pieces under MIN_PIECE px do not answer, holes under MIN_TREE px are closed
    again, slots one or two px wide are closed likewise, as are notches of bare ground up to 4 px
    wide: but nothing is ever closed on, or within 2 px of, a px of a building that is not this
    place's."""
    st = {"px_behind_a_ball": int(front.sum()), "bites": 0, "bites_cut": 0, "bites_too_small": 0,
          "bites_not_drawn_as_a_crown": 0}
    tree = np.zeros_like(sil)
    lab, n = components(front, eight=True)
    for k in range(1, n + 1):
        c = lab == k
        st["bites"] += 1
        if c.sum() < MIN_TREE:
            st["bites_too_small"] += 1
        elif drawn[c].mean() < MIN_DRAWN:
            st["bites_not_drawn_as_a_crown"] += 1
        else:
            st["bites_cut"] += 1
            tree |= c
    tree = dilate(erode(tree, 1), 1) & tree                     # tails under 3 px thick are dropped
    tree = erode(dilate(tree, 1), 1) & sil                      # closed by 1 px
    mask = sil & ~tree
    near = dilate(tree, 3)
    opened = dilate(erode(mask, 1), 1) & mask
    mask = np.where(near, opened, mask)
    lab, n = components(mask, eight=False)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    small = np.isin(lab, [k for k in range(1, n + 1) if sizes[k] < MIN_PIECE])
    st["pieces"] = int(n)
    st["pieces_too_small_px"] = int(small.sum())
    mask &= ~small
    far = ~dilate(other, KEEP_OFF)        # nothing is ever closed within 2 px of a building that is not this place's
    holes, n = components(~mask, eight=False)
    edge = set(np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]])))
    st["small_holes_closed_px"] = 0
    for k in range(1, n + 1):
        if k in edge:
            continue
        c = holes == k
        if c.sum() < MIN_TREE and far[c].all():
            mask |= c
            st["small_holes_closed_px"] += int(c.sum())
    # slots one or two px wide (a seam of lawn between two wings, the end of a cut): a line drawn into such a
    # slot would be a stub of two lines grown together
    slots = erode(dilate(mask, 1), 1) & ~mask & far
    mask |= slots
    # ... and a notch of bare ground up to 4 px wide; never a cut for a tree, never a px of any building
    wider = erode(dilate(mask, 2), 2) & ~mask & ground & far
    mask |= wider
    st["slots_closed_px"] = int(slots.sum() + wider.sum())
    st["px_cut_for_trees"] = int((sil & ~mask).sum())
    return mask, st


def shave_teeth(mask, other, ground, r: int) -> np.ndarray:
    """Where a place meets OTHER buildings, the scene's stepped roofs leave small teeth on its edge.
    They are taken off: every px of the place that a disc of r px does not fit over, but only within
    r + 1 px of a px of another building and never within 2 px of bare ground, so that the edges
    against open ground, and the corners there, stay as they are. Px are only ever taken away: no px
    of any other building can come to answer. Pieces left under MIN_PIECE px do not answer."""
    opened = dilate_disc(erode_disc(mask, r), r) & mask
    out = mask & ~(~opened & dilate_disc(other, r + 1) & ~dilate(ground & ~mask, 2))
    lab, n = components(out, eight=False)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    return out & ~np.isin(lab, [k for k in range(1, n + 1) if sizes[k] < MIN_PIECE])


def building_place(p: dict, arrays: dict, read_px) -> tuple:
    """One building place of the file, and its counts. p: a list entry (read_list); arrays: "idmap",
    "part", "gap", "cells", "number" ({root: number}) and "part_index" ({(root, part number): 1-based
    index}); read_px(x0, y0, w, h): the cut's own pixels there, (h, w, 3) uint8."""
    idmap, part, gap, cells = arrays["idmap"], arrays["part"], arrays["gap"], arrays["cells"]
    H, W = idmap.shape
    nums = [arrays["number"][r] for r in p["roots"]]
    whole = np.isin(idmap, nums)
    sel = whole & cells
    off_ground, on_ground = int((whole & ~cells).sum()), int(sel.sum())
    drop = []
    for r, ks in p["without_parts"].items():
        for k in ks:
            if (r, int(k)) not in arrays["part_index"]:
                raise Refused(f"{p['list_name']!r}: the scene has no part {r}-{k} to leave out")
            drop.append(arrays["part_index"][(r, int(k))])
    if drop:
        sel &= ~np.isin(part, drop)
    ys, xs = np.nonzero(sel)
    if len(xs) < MIN_PX:
        raise Refused(f"{p['list_name']!r} has under {MIN_PX} px on drawn ground")
    x0, y0 = int(max(0, xs.min() - PAD)), int(max(0, ys.min() - PAD))
    x1, y1 = int(min(W, xs.max() + 1 + PAD)), int(min(H, ys.max() + 1 + PAD))
    sil = sel[y0:y1, x0:x1]
    idw = idmap[y0:y1, x0:x1]
    other = (idw > 0) & ~sil                 # px of a building, or of a part taken out, that is not this place's
    crop = read_px(x0, y0, x1 - x0, y1 - y0)
    cc, dk = crown_colour(crop), dark(crop)
    front = sil & (gap[y0:y1, x0:x1].astype(np.float32) >= FRONT_M)
    mask, st = clean_cut(sil, front, cc | dk, other, idw == 0)
    st["px_shaved_where_it_meets_other_buildings"] = 0
    if p["shave"]:
        shaved = shave_teeth(mask, other, idw == 0, p["shave"])
        st["px_shaved_where_it_meets_other_buildings"] = int((mask & ~shaved).sum())
        mask = shaved
    if (mask & other).any():
        raise Refused(f"{p['list_name']!r}: its px would lie on another building")
    if int(mask.sum()) < MIN_PX:
        raise Refused(f"{p['list_name']!r} has under {MIN_PX} px left once the trees in front are cut out")
    ys, xs = np.nonzero(mask)
    bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    sub = mask[by0:by1, bx0:bx1]
    top = sub[:max(1, (by1 - by0) // 10)]
    ax = float(np.nonzero(top)[1].mean()) + bx0 + x0
    entry = {"id": p["id"], "name": p["name"], "kind": p["kind"], "group": p["group"], "cell": 1,
             "box": [bx0 + x0, by0 + y0, bx1 + x0, by1 + y0], "at": [int(round(ax + 0.5)), by0 + y0]}
    if p["line"]:
        entry["line"] = p["line"]
    if p["also"]:
        entry["also"] = list(p["also"])
    entry["runs"] = runs(sub)
    st.update({"id": p["id"], "px": int(sub.sum()), "w": bx1 - bx0, "h": by1 - by0, "scene_buildings": len(nums),
               "px_of_the_buildings_on_drawn_ground": int(sil.sum()), "px_past_drawn_ground_left_out": off_ground,
               "px_of_parts_taken_out": on_ground - int(sel.sum()),
               "crown_green_px_left_inside": int((cc & mask).sum()),
               "px_filled_that_the_id_map_calls_ground": int((mask & (idw == 0)).sum())})
    return entry, st


# ---- the px of a ground ---------------------------------------------------------------------------------------------

def _rings_of(geom):
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        yield [np.asarray(r, float) for r in poly]


def _heart(a) -> tuple:
    """The cell of a ground farthest from its edge (worn away ring by ring), nearest the middle of what is left."""
    cur = np.pad(a, 1, constant_values=False)
    last = cur
    while cur.any():
        last = cur
        cur = erode(cur, 1)
        cur[0, :] = cur[-1, :] = cur[:, 0] = cur[:, -1] = False
    ys, xs = np.nonzero(last)
    k = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
    return int(xs[k]) - 1, int(ys[k]) - 1


def ground_places(grounds, lonlat_px, cells, blocked) -> tuple:
    """The ground places of the file, {id: entry}, and their counts. grounds: [(list entry, the
    outline as a GeoJSON geometry in lon/lat)]; lonlat_px(lon, lat): map px by the cut's own fit;
    cells: drawn ground; blocked: every building of the id map and of the published mask, grown by
    KEEP_OFF px. A ground is kept on a grid of GROUND_CELL px on which a cell counts only when all of
    its px are inside the outline, on drawn ground and not blocked; where two grounds overlap the
    smaller keeps the cells; lone bits under MIN_GROUND_BIT cells do not answer."""
    from PIL import Image, ImageDraw

    H, W = cells.shape
    G = GROUND_CELL
    raw = []
    for p, geom in grounds:
        img = Image.new("1", (W, H), 0)
        d = ImageDraw.Draw(img)
        area_all = 0.0
        for rings in _rings_of(geom):
            for i, ring in enumerate(rings):
                x, y = lonlat_px(ring[:, 0], ring[:, 1])
                x, y = np.asarray(x, float), np.asarray(y, float)
                d.polygon(list(zip(x.tolist(), y.tolist())), fill=0 if i else 1)
                a = 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))
                area_all += -a if i else a
        inside = np.asarray(img, bool)
        ok = inside & cells & ~blocked
        grid = ok[:H // G * G, :W // G * G].reshape(H // G, G, W // G, G).all((1, 3))
        raw.append((p, grid, {"id": p["id"], "outline_px_in_all": int(round(area_all)),
                              "outline_px_on_the_canvas": int(inside.sum()),
                              "outline_px_on_drawn_ground": int((inside & cells).sum()),
                              "share_drawn": round(float((inside & cells).sum() / max(1.0, area_all)), 3),
                              "px_taken_by_buildings_and_their_margin": int((inside & cells & blocked).sum())}))
    taken = np.zeros((H // G, W // G), bool)
    entries, stats = {}, []
    for p, grid, st in sorted(raw, key=lambda t: (int(t[1].sum()), t[0]["id"])):   # a small ground inside a large one keeps its px
        st["cells_given_to_a_smaller_ground"] = int((grid & taken).sum())
        grid = grid & ~taken
        ys, xs = np.nonzero(grid)
        if len(xs) * G * G < MIN_PX:
            raise Refused(f"{p['list_name']!r} has under {MIN_PX} px on drawn ground")
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        sub = grid[y0:y1, x0:x1].copy()
        lab, n = components(sub, eight=False)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        lone = np.isin(lab, [k for k in range(1, n + 1) if sizes[k] < MIN_GROUND_BIT])
        st["lone_bits_dropped_cells"] = int(lone.sum())
        sub &= ~lone
        ys, xs = np.nonzero(sub)
        if len(xs) * G * G < MIN_PX:
            raise Refused(f"{p['list_name']!r} has under {MIN_PX} px on drawn ground")
        sx0, sy0, sx1, sy1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        sub = sub[sy0:sy1, sx0:sx1]
        x0, y0, x1, y1 = x0 + sx0, y0 + sy0, x0 + sx1, y0 + sy1
        taken[y0:y1, x0:x1] |= sub
        hx, hy = _heart(sub)
        entry = {"id": p["id"], "name": p["name"], "kind": p["kind"], "group": p["group"], "cell": G,
                 "box": [x0 * G, y0 * G, x1 * G, y1 * G], "at": [(x0 + hx) * G + G // 2, (y0 + hy) * G + G // 2]}
        if p["line"]:
            entry["line"] = p["line"]
        if p["also"]:
            entry["also"] = list(p["also"])
        entry["outline"] = False
        entry["runs"] = runs(sub)
        entries[p["id"]] = entry
        st.update({"px": int(sub.sum()) * G * G, "w": (x1 - x0) * G, "h": (y1 - y0) * G})
        stats.append(st)
    return entries, stats


# ---- the file, and the checks on it as written -------------------------------------------------------------------------

def file_bytes(version: str, width: int, height: int, built) -> bytes:
    """places.json: the same bytes for the same places."""
    doc = {"map_version": version, "width": width, "height": height, "note": NOTE, "places": list(built)}
    return (json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def answer_map(doc: dict) -> tuple:
    """(which place of the file answers at each map px, 1-based and 0 for none, the first listed wins;
    the number of px on which two places would answer). ValueError when a place's numbers are not a
    box of the canvas with runs that fit it."""
    W, H = doc["width"], doc["height"]
    answer = np.zeros((H, W), np.uint16)
    twice = 0
    for i, q in enumerate(doc["places"], 1):
        c = q["cell"]
        x0, y0, x1, y1 = q["box"]
        if not (isinstance(c, int) and c >= 1 and 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
                and (x1 - x0) % c == 0 and (y1 - y0) % c == 0):
            raise ValueError(f"{q.get('id')}: its box is not a box of the canvas on its grid")
        sub = unruns(q["runs"], (x1 - x0) // c, (y1 - y0) // c)
        full = np.kron(sub, np.ones((c, c), bool)) if c > 1 else sub
        win = answer[y0:y1, x0:x1]
        twice += int((full & (win > 0)).sum())
        win[full & (win == 0)] = i
    return answer, twice


def check_words(doc: dict, forbidden=(), generic=None, streets=(), owner_words=None) -> dict:
    """What can be checked of a places file without the scene: its keys, its ids, its texts. Every
    value must be 0 or empty; "sentences" is a count, not a fault."""
    out = {"top_level_keys_outside_the_contract": sorted(set(doc) ^ set(TOP_KEYS)),
           "place_keys_outside_the_contract": sorted({k for q in doc["places"] for k in set(q) - PLACE_KEYS}),
           "places_without_a_needed_key": [q.get("id") for q in doc["places"] if NEEDED_KEYS - set(q)]}
    out.update(word_faults(doc["places"], forbidden, generic, streets, owner_words))
    out["note_with_a_fault"] = text_faults(doc.get("note"), forbidden, "note")
    out["two_places_with_one_id"] = len(doc["places"]) - len({q.get("id") for q in doc["places"]})
    out["sentences"] = [q["id"] for q in doc["places"] if "line" in q]
    return out


COUNTED_NOT_FAULTS = ("sentences", "px_of_a_building_place_on_no_building_at_all",
                      "of_them_px_that_the_published_mask_calls_a_building")


def check_file(data: bytes, roots_of: dict, arrays: dict, mask, without=None, **words) -> dict:
    """The checks on places.json as written, its own bytes read back. roots_of: {id: the scene
    buildings listed for that place} ([] for a ground); arrays: "idmap", "cells", "number", and "part"
    where parts are taken out; mask: the published building mask; without: {id: the parts taken out
    of that place, as 1-based indices into the scene's parts}; words: what check_words takes. Returns
    {check: a count or a list}: all but COUNTED_NOT_FAULTS must be 0 or empty (failed())."""
    doc = json.loads(data.decode("utf-8"))
    idmap, cells, number = arrays["idmap"], arrays["cells"], arrays["number"]
    locks = check_words(doc, **words)
    answer, twice = answer_map(doc)
    locks["px_on_which_two_places_answer"] = twice
    listed = {i: [number[r] for r in roots_of[q["id"]]] for i, q in enumerate(doc["places"], 1)}
    is_building = np.zeros(len(doc["places"]) + 1, bool)
    on_wrong = not_on_own = ground_on_building = off_ground = on_a_part_taken_out = 0
    for i, q in enumerate(doc["places"], 1):
        x0, y0, x1, y1 = q["box"]
        a = answer[y0:y1, x0:x1] == i
        idw = idmap[y0:y1, x0:x1]
        off_ground += int((a & ~cells[y0:y1, x0:x1]).sum())
        out = (without or {}).get(q["id"])
        if out:
            on_a_part_taken_out += int((a & np.isin(arrays["part"][y0:y1, x0:x1], out)).sum())
        if q["cell"] == 1:
            is_building[i] = True
            mine = np.isin(idw, listed[i])
            on_wrong += int((a & (idw > 0) & ~mine).sum())
            not_on_own += int((a & ~mine).sum())
        else:
            ground_on_building += int((a & (idw > 0)).sum())
    locks["px_of_a_building_place_on_a_building_not_listed_for_it"] = on_wrong
    locks["px_of_a_building_place_on_no_building_at_all"] = not_on_own - on_wrong
    locks["of_them_px_that_the_published_mask_calls_a_building"] = int(
        ((answer > 0) & is_building[answer] & (idmap == 0) & mask).sum())
    locks["px_of_a_place_on_a_part_taken_out_of_it"] = on_a_part_taken_out
    locks["px_of_a_ground_on_any_building_of_the_id_map"] = ground_on_building
    locks["px_of_a_ground_on_the_published_building_mask"] = int(((answer > 0) & ~is_building[answer] & mask).sum())
    locks[f"px_of_a_ground_within_{KEEP_OFF}_px_of_a_building"] = int(
        ((answer > 0) & ~is_building[answer] & dilate((idmap > 0) | mask, KEEP_OFF)).sum())
    locks["px_of_any_place_past_drawn_ground"] = off_ground
    all_listed = sorted({n for v in listed.values() for n in v})
    locks["px_of_any_place_on_a_building_that_is_no_listed_place"] = int(
        ((answer > 0) & (idmap > 0) & ~np.isin(idmap, all_listed)).sum())
    twice_listed = {}
    for pid, roots in roots_of.items():
        for r in roots:
            twice_listed.setdefault(r, []).append(pid)
    locks["scene_buildings_with_two_places"] = sum(1 for v in twice_listed.values() if len(v) > 1)
    px = np.bincount(answer.ravel(), minlength=len(doc["places"]) + 1)
    locks["places_under_40_px"] = [q["id"] for i, q in enumerate(doc["places"], 1) if px[i] < MIN_PX]
    locks["share_of_the_canvas_pct"] = round(100 * float((answer > 0).mean()), 2)
    return locks


def failed(locks: dict) -> dict:
    """The checks of check_file or check_words that do not hold."""
    skip = set(COUNTED_NOT_FAULTS) | {"share_of_the_canvas_pct"}
    return {k: v for k, v in locks.items() if k not in skip and v not in (0, [], False)}


# ---- what a build reads, and the build ------------------------------------------------------------------------------------

@dataclass
class Inputs:
    """Everything a build reads of one cut, already in memory (load_inputs reads it from disk; a test
    makes a small one by hand)."""
    version: str
    view: View
    parts: list                 # the scene's building parts, as the scene file lists them
    trees: list                 # the scene's tree balls [east, north, r]
    cells: np.ndarray           # drawn ground
    mask: np.ndarray            # the cut's published building mask
    read_px: object             # (x0, y0, w, h) -> the cut's own pixels there
    lonlat_px: object           # (lon, lat) -> map px by the cut's own fit
    grounds: object             # (file, name) -> the outline's GeoJSON geometry in lon/lat, or None
    homes: dict                 # {root: the sources that call the building a home} (home_sources)
    streets: frozenset = frozenset()   # the map's street names, lower case
    scene_sha256: str = ""
    footprints: object = None   # the ids of the area's footprints file (home_sources); None: not held to it


def load_inputs(version: str, root=None, raw=None) -> Inputs:
    """The inputs of one cut from disk: its map.json and lattice, the frozen scene it was drawn from,
    its published building mask and its own tiles under <root>/output/media, and from data/raw (`raw`)
    the outlines of the grounds, the street names and the layers of the homes lock."""
    from . import decks, sources, viewer_geo
    from . import transit as tr
    from .projection import load_config

    root = Path(root or REPO_ROOT)
    raw = Path(raw) if raw is not None else sources.RAW
    try:
        meta = tr.read_map(version, root)
        lattice, size = tr.map_lattice(meta)
    except ValueError as e:
        raise Refused(str(e)) from None
    if len(meta["areas"]) != 1:
        raise Refused(f"map version {meta.get('version')} was cut from {len(meta['areas'])} areas: the places "
                      "build reads one area's scene")
    area = meta["areas"][0]["area"]
    cfg = load_config(area)
    view = View.of(IsoCamera.from_config(cfg), meta)
    scene, sha = frozen_scene(meta["version"], area, root)
    tiles = root / "output" / "media" / "tiles" / str(version)
    if "fit" not in meta or decks.picture_tiles(tiles, meta) is None:
        raise Refused(f"map version {meta.get('version')}: its map.json has no fit, or its tiles are not on disk "
                      "(the build reads the drawing to see where a crown is drawn)")
    fit = meta["fit"]
    geoms = {}

    def grounds(file, name):
        if file not in geoms:
            path = raw / file
            if not path.exists():
                raise Refused(f"{path} is missing: a ground's outline is read from it")
            geoms[file] = {}
            for ft in json.loads(path.read_text())["features"]:
                nm = (ft.get("properties") or {}).get("name")
                if nm:
                    geoms[file].setdefault(nm, ft["geometry"])
        return geoms[file].get(name)

    streets_path = raw / f"{area}_streets.geojson"
    if not streets_path.exists():
        raise Refused(f"{streets_path} is missing: the build checks that no other word of a place is a street's name")
    streets = frozenset(str(n).lower() for n in ((f.get("properties") or {}).get("name")
                                                  for f in json.loads(streets_path.read_text())["features"]) if n)
    homes, footprint_ids = home_sources(scene["buildings"], cfg, raw)
    return Inputs(version=str(meta["version"]), view=view, parts=scene["buildings"], trees=scene.get("trees") or [],
                  cells=drawn_cells(lattice, size, view.width, view.height),
                  mask=published_mask(root / "output" / "media" / "overlays" / str(meta["version"]),
                                      view.width, view.height),
                  read_px=lambda x0, y0, w, h: decks.read_window(tiles, meta, x0, y0, w, h),
                  lonlat_px=lambda lon, lat: viewer_geo.lonlat_to_px(fit, lon, lat),
                  grounds=grounds, homes=homes, streets=streets, scene_sha256=sha, footprints=footprint_ids)


def _ground_parts(parts) -> list:
    """Every part that stands on the ground (z0 == 0) as (shapely polygon in local metres, root)."""
    from shapely.geometry import Polygon

    out = []
    for b in parts:
        if float(b.get("z0") or 0.0) != 0.0:
            continue
        for poly in b["polys"]:
            if len(poly[0]) < 3:
                continue
            p = Polygon(poly[0], [h for h in poly[1:] if len(h) >= 3])
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                out.append((p, root_of(b["id"])))
    return out


def building_at(inp: Inputs, polys, lon: float, lat: float, snap_m: float = 0.0):
    """The scene building whose footprint holds the point (or the nearest within snap_m), or None when
    there is none or the point is not on drawn ground. A point of the owner's notes gets no reach: it
    must lie ON the building."""
    from shapely.geometry import Point

    x, y = (float(v) for v in inp.lonlat_px(lon, lat))
    if not (0 <= x < inp.view.width and 0 <= y < inp.view.height) or not inp.cells[int(y), int(x)]:
        return None
    e, n = inp.view.local_of_px(x, y)
    pt = Point(e, n)
    near, found = None, None
    for poly, root in polys:
        bx0, by0, bx1, by1 = poly.bounds
        if e < bx0 - snap_m or e > bx1 + snap_m or n < by0 - snap_m or n > by1 + snap_m:
            continue
        d = poly.distance(pt)
        if d == 0.0:
            return root
        if d <= snap_m and (near is None or d < near):
            near, found = d, root
    return found


def apply_notes(places: list, notes: dict, inp: Inputs, ground_files=()) -> list:
    """The list with the owner's notes laid over it: the names of the places the notes hide (they are
    taken out of `places`, which is changed in place). ground_files: the files of data/raw in which a
    new place that is a ground is looked for."""
    from shapely.geometry import Point, shape

    polys = None

    def at(pt, what):
        nonlocal polys
        polys = polys if polys is not None else _ground_parts(inp.parts)
        root = building_at(inp, polys, pt[0], pt[1])
        if root is None and what:
            raise Refused(f"notes: {what} lies on no drawn building")
        return root

    for p in places:
        b = notes["by_name"].get(p["list_name"])
        if not b:
            continue
        if b.get("hide"):
            p["hidden"] = b.get("why", "")
            continue
        if "show_as" in b:
            p["name"] = b["show_as"]
            p["by_owner"].append("name")
        if "kind" in b:
            p["kind"] = b["kind"]
            p["by_owner"].append("kind")
        if "say" in b:
            p["line"] = b["say"]
            p["by_owner"].append("line")
        for w in b.get("also_called", []):
            if w not in p["also"]:
                p["also"].append(w)
            p["owner_words"].append(w)
        for pt in b.get("also", []):
            if p["ground"]:
                raise Refused(f"notes: {p['list_name']!r} is a ground; further points join buildings to a building place")
            root = at(pt, f"a further point of {p['list_name']!r}")
            if root not in p["roots"]:
                p["roots"].append(root)
                p["joined_by_notes"] = p.get("joined_by_notes", 0) + 1
        p["not_a_home"], p["checked"] = b.get("not_a_home"), b.get("checked")
    for b in notes["adds"]:
        root = at(b["at"], None)
        ground = None
        if root is None:
            x, y = (float(v) for v in inp.lonlat_px(*b["at"]))
            if 0 <= x < inp.view.width and 0 <= y < inp.view.height and inp.cells[int(y), int(x)]:
                for f in ground_files:
                    geom = inp.grounds(f, b["add"])
                    if geom is not None:
                        g = shape(geom)
                        if (g if g.is_valid else g.buffer(0)).contains(Point(*b["at"])):
                            ground = {"file": f, "name": b["add"]}
                            break
        if root is None and ground is None:
            raise Refused(f"notes: the point of the new place {b['add']!r} lies on no drawn building and in no "
                          "ground of that name on drawn ground")
        p = {"id": slug(b["add"]), "list_name": b["add"], "name": b["add"], "kind": b["kind"],
             "group": "landmark building" if root else "park", "also": list(b.get("also_called", [])),
             "roots": [root] if root else [], "without_parts": {}, "shave": 0, "ground": ground,
             "sources": ["the owner's notes"], "why": "added by the owner's notes", "line": b.get("say"),
             "owner_words": list(b.get("also_called", [])), "by_owner": ["name", "kind"],
             "not_a_home": b.get("not_a_home"), "checked": b.get("checked")}
        for pt in b.get("also", []):
            if not root:
                raise Refused(f"notes: further points of the new place {b['add']!r} join buildings; it is a ground")
            r2 = at(pt, f"a further point of the new place {b['add']!r}")
            if r2 not in p["roots"]:
                p["roots"].append(r2)
                p["joined_by_notes"] = p.get("joined_by_notes", 0) + 1
        p["added_by_notes"] = True
        places.append(p)
    hidden = [p["list_name"] for p in places if "hidden" in p]
    places[:] = [p for p in places if "hidden" not in p]
    return hidden


def build(inp: Inputs, listing: dict, notes: dict | None = None, forbidden=(), ground_files=()) -> dict:
    """The places file of one cut: {"data": the file's bytes, "report": the counts, "places": the list
    entries that answer, "held_back", "hidden", "needs_word": {id: sources}, "stats": per place}.
    Writes nothing. Refused when the list, the notes or the data are not what they must be, or when a
    check on the file as written does not hold."""
    view = inp.view
    idmap, zhit, number, part = building_ids(inp.parts, view)
    fit = fit_of(idmap, inp.mask, inp.cells)
    if fit["overlap_both_over_either"] < MIN_FIT:
        raise Refused(f"the id map made from the scene does not fit the cut's published building mask "
                      f"({fit['overlap_both_over_either']} under {MIN_FIT}): is this the scene the cut was drawn from?")
    gap = tree_gap(ball_heights(inp.trees, view), zhit)
    del zhit
    arrays = {"idmap": idmap, "part": part, "gap": gap, "cells": inp.cells, "number": number,
              "part_index": {(root_of(b["id"]), int(str(b["id"]).rsplit("-", 1)[1])): i + 1
                             for i, b in enumerate(inp.parts) if "-" in str(b["id"])}}

    places = copy.deepcopy(listing["places"])                # the notes change the copy, never the list they were given
    hidden = apply_notes(places, notes, inp, ground_files) if notes else []
    # the homes lock: a listed building that a source calls a home answers only on the owner's dated word
    needs_word, held_back = {}, []
    for p in list(places):
        for r in p["roots"]:
            if r not in number:
                raise Refused(f"the scene building {r} of {p['list_name']!r} is not in the scene the cut was drawn from")
            if r not in inp.homes:
                raise Refused(f"{p['list_name']!r}: nothing is known of what the data sources say of its building {r}")
            if inp.footprints is not None and not r.startswith("s") and r not in inp.footprints:
                raise Refused(f"{p['list_name']!r}: its building {r} is not in the area's footprints file, through "
                              "which OpenStreetMap's word on a building reaches the homes lock: is that file the one "
                              "the scene was built from?")
        src = sorted({s for r in p["roots"] for s in inp.homes[r]})
        if src:
            needs_word[p["id"]] = src
            if not p["not_a_home"]:
                held_back.append(p["list_name"])
                places.remove(p)
    owner_of = {}
    for p in places:
        for r in p["roots"]:
            if r in owner_of:
                raise Refused(f"two places on one building: {owner_of[r]!r} and {p['list_name']!r} (hide one of them)")
            owner_of[r] = p["list_name"]
    if len({p["id"] for p in places}) != len(places):
        raise Refused("two places with one short name")
    words = {"forbidden": forbidden, "generic": listing.get("generic_words"), "streets": inp.streets,
             "owner_words": {p["id"]: p["owner_words"] for p in places}}
    draft = [{k: v for k, v in (("id", p["id"]), ("name", p["name"]), ("kind", p["kind"]), ("group", p["group"]),
                                ("line", p["line"]), ("also", p["also"])) if v} for p in places]
    bad = {k: v for k, v in word_faults(draft, **words).items() if v}
    if bad:
        raise Refused("the list's words: " + json.dumps(bad, ensure_ascii=False))

    built, stats = [], []
    for p in places:
        if p["roots"]:
            entry, st = building_place(p, arrays, inp.read_px)
            built.append(entry)
            stats.append(st)
    grounds = []
    for p in places:
        if p["ground"]:
            geom = inp.grounds(p["ground"]["file"], p["ground"]["name"])
            if geom is None:
                raise Refused(f"{p['list_name']!r}: no outline named {p['ground']['name']!r} in {p['ground']['file']}")
            grounds.append((p, geom))
    if grounds:
        blocked = dilate((idmap > 0) | inp.mask, KEEP_OFF)
        entries, gstats = ground_places(grounds, inp.lonlat_px, inp.cells, blocked)
        built += [entries[p["id"]] for p, _ in grounds]          # buildings first, each kind in the list's order
        stats += gstats
    data = file_bytes(inp.version, view.width, view.height, built)
    without = {p["id"]: [arrays["part_index"][(r, int(k))] for r, ks in p["without_parts"].items() for k in ks]
               for p in places}
    locks = check_file(data, {p["id"]: p["roots"] for p in places}, arrays, inp.mask, without=without, **words)
    if failed(locks):
        raise Refused("a check on the file as written does not hold: " + json.dumps(failed(locks), ensure_ascii=False)[:600])
    report = {"map_version": inp.version, "places": len(built),
              "building_places": sum(1 for q in built if q["cell"] == 1),
              "grounds": sum(1 for q in built if q["cell"] != 1),
              "hidden_by_the_notes": hidden,
              "held_back_because_a_source_calls_the_building_a_home": held_back,
              "listed_buildings_a_source_calls_a_home": needs_word,
              "signed_not_a_home": {p["id"]: p["not_a_home"] for p in places if p["id"] in needs_word},
              # What the owner's notes put on the map by themselves: no source need have a word on these
              "added_by_the_notes": {p["list_name"]: len(p["roots"]) or "a ground" for p in places if p.get("added_by_notes")},
              "buildings_joined_by_the_notes": {p["list_name"]: p["joined_by_notes"] for p in places if p.get("joined_by_notes")},
              "buildings_of_each_signed_place": {p["id"]: len(p["roots"]) for p in places if p["id"] in needs_word},
              "places_json": {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()},
              "px": {"building_places": int(sum(s["px"] for s in stats if "bites" in s)),
                     "grounds": int(sum(s["px"] for s in stats if "bites" not in s)),
                     "share_of_the_canvas_pct": locks["share_of_the_canvas_pct"],
                     "cut_for_trees": int(sum(s.get("px_cut_for_trees", 0) for s in stats))},
              "checks": {k: (v if isinstance(v, (int, float)) else len(v)) for k, v in locks.items()},
              "numbers_of_the_build": {"FRONT_M": FRONT_M, "MIN_TREE": MIN_TREE, "MIN_DRAWN": MIN_DRAWN,
                                       "MIN_PIECE": MIN_PIECE, "GROUND_CELL": GROUND_CELL, "KEEP_OFF": KEEP_OFF,
                                       "MIN_GROUND_BIT": MIN_GROUND_BIT},
              "fit_of_the_id_map": fit, "scene_sha256": inp.scene_sha256, "per_place": stats}
    return {"data": data, "report": report, "places": places, "built": built, "held_back": held_back,
            "hidden": hidden, "needs_word": needs_word, "stats": stats}


# ---- the owner's list, in plain words ---------------------------------------------------------------------------------------

_SECTIONS = (("Public buildings and landmarks", ("civic", "landmark building")), ("Places of worship", ("worship",)),
             ("Schools", ("school",)), ("Historic houses", ("historic house",)), ("The station", ("station",)),
             ("Parks, playgrounds and fields", ("park",)), ("Burial grounds", ("cemetery",)))


def owner_list(result: dict, listing: dict) -> str:
    """What a build answers with, for the owner to read: no file names, nothing about any home but the
    question whether a LISTED public building is one."""
    built, st = result["built"], {s["id"]: s for s in result["stats"]}
    src = {p["id"]: p["sources"] for p in result["places"]}
    n_b = sum(1 for q in built if q["cell"] == 1)
    out = ["# The places that answer", "",
           f"{len(built)} places answer when they are clicked, tapped or asked for by name: {n_b} buildings and "
           f"{len(built) - n_b} parks and grounds.", ""]
    for title, groups in _SECTIONS:
        rows = [q for q in built if q["group"] in groups]
        if not rows:
            continue
        out += [f"## {title}", ""]
        for q in rows:
            also = ", ".join(f'"{w}"' for w in q.get("also", [])) or "no other words"
            line = f"- **{q['name']}**. What it is: {q['kind']}. Also found by: {also}."
            if "line" in q:
                line += f" Its sentence: \"{q['line']}\""
            share = st[q["id"]].get("share_drawn")
            if share is not None and share < 0.9:
                line += (f" *Lies {'mostly' if share < 0.5 else 'partly'} outside the drawn map (about "
                         f"{round(100 * share)} % of it is drawn).*")
            if q["id"] in result["needs_word"]:
                line += " *Open data counts dwellings in this building; it answers on your word that nobody lives there.*"
            elif src[q["id"]] and all(s.startswith("OpenStreetMap") for s in src[q["id"]]):
                line += " *The name comes from the volunteers' open map.*"
            out.append(line)
        out.append("")
    if result["held_back"]:
        names = {p["list_name"]: p for p in listing["places"]}
        out += ["## Held back until you say nobody lives there", "",
                "Open data counts dwellings in these listed buildings. Each answers once your notes carry a "
                "line that it is not a home, with the month you looked:", ""]
        out += [f"- **{n}** ({names[n]['kind']})" if n in names else f"- **{n}**" for n in result["held_back"]]
        out.append("")
    if result["hidden"]:
        out += [f"Hidden by your notes: {'; '.join(result['hidden'])}.", ""]
    return "\n".join(out)
