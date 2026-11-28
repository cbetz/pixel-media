// Which map the pages show, and how its map.json is found. Shared by the map
// page (viewer.js) and the about page (about.js), so both describe the same map.
//
// A map is output/<area>/tiles/<version>/ (scripts/16_build_tiles.py): map.json,
// map.dzi and map_files/. Everything is read by relative path from the same
// origin as the page; nothing here can point at another host.

export const DEFAULT_AREA = "media";
// The finished map is v1: what a page shows when its address names no
// version. Where there is no v1 (a machine on which none has been cut), the
// page falls back to the previews the tile builder makes, in this order: r1
// (the untouched 3D render, --stage render) and v0-synthetic (a test pattern,
// --stage synthetic). A site is given v1 and no preview. map.json says which
// kind a map is ("preview", "stage", "description") and the page shows that.
export const DEFAULT_VERSION = "v1";
export const PREVIEW_VERSIONS = ["r1", "v0-synthetic"];
// The cuts that have a file of places (output/<area>/places/<version>/places.json,
// scripts/36b_build_places.py), by the version their own map.json gives. The
// map page answers from that file (places.js) and the About page lists it;
// a cut that is not named here is never asked for one.
export const PLACES_CUTS = new Set(["v1"]);

// Credit is part of the product. Data credits come from map.json (the tile
// builder reads them from the download log); this one line, for the project
// the code and the method come from, is fixed, and the pages show it even
// when a map.json doesn't carry it. The same words as pixelmedia.tiles.
export const ORIGIN_CREDIT = "Code and method: Pixel Philly by Stephen Stirling (MIT licence), "
  + "which in turn credits isometric-nyc and tiny.london.";

// ?area= and ?v= become part of a path, so only plain names are accepted
const NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$/;
export function safeName(s) {
  return typeof s === "string" && NAME.test(s) && !s.includes("..") ? s : null;
}

export function tilesBase(area, version) {
  return `../output/${area}/tiles/${version}/`;
}

// Is this a lon/lat -> pixel fit projection.js can evaluate?
export function fitOk(fit) {
  const nums = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);
  return !!fit && nums(fit.cx, 10) && nums(fit.cy, 10) && nums(fit.bounds_wgs84, 4)
    && [fit.lon0, fit.lat0, fit.su, fit.sv].every(Number.isFinite) && fit.su !== 0 && fit.sv !== 0;
}

// A few characters that change when a version's files are cut again. A
// published version is never rebuilt, but a local preview is (--force), and a
// browser would go on showing some of the old tiles from its cache beside the
// new ones. The map page adds this to the tile addresses, so a rebuilt map
// is fetched afresh and an unchanged one stays cached. The tile builder
// writes "build_id" for exactly this; a map.json without one falls back to
// the hash of its frames, then to its build date.
export function buildStamp(meta) {
  const from = meta?.build_id ?? meta?.frames?.sha256 ?? meta?.built ?? "";
  return String(from).replace(/[^A-Za-z0-9]/g, "").slice(0, 16);
}

async function fetchMap(area, version) {
  const base = tilesBase(area, version);
  try {
    // "no-cache": always ask the server whether map.json has changed
    const r = await fetch(base + "map.json", { cache: "no-cache" });
    if (!r.ok) return null;
    const meta = await r.json();
    if (!meta || typeof meta !== "object") return null;
    const dzi = meta.layers?.illustration || meta.dzi;
    // The tile source is a file name beside map.json, never a path or a URL
    if (typeof dzi !== "string" || !/^[A-Za-z0-9._-]+\.dzi$/.test(dzi)) return null;
    return { area, version, base, meta, dzi };
  } catch {
    return null;
  }
}

// The map for this page address: ?area=...&v=... if that map is here, else the
// default version, else a local preview. Returns {area, version, base, meta,
// dzi, missing} or null when no map is here at all.
//   missing: true when the address named a map that isn't here, so another
//            one is shown. What the address asked for is not handed on: it is
//            anybody's text, and the pages never print it.
// One answer per address for as long as the page lives: whatever asks on a
// page (viewer.js or about.js today) is told of the same map, from one
// request for its map.json.
const answers = new Map();
export function loadMap(search = location.search) {
  if (!answers.has(search)) answers.set(search, findMap(search));
  return answers.get(search);
}

async function findMap(search) {
  const params = new URLSearchParams(search);
  const wantArea = params.get("area"), wantVersion = params.get("v");
  const named = wantArea !== null || wantVersion !== null;
  const area = safeName(wantArea) || DEFAULT_AREA;
  const version = safeName(wantVersion) || DEFAULT_VERSION;
  const unusable = (wantArea !== null && !safeName(wantArea)) || (wantVersion !== null && !safeName(wantVersion));
  const tries = [[area, version], [DEFAULT_AREA, DEFAULT_VERSION], ...PREVIEW_VERSIONS.map((v) => [DEFAULT_AREA, v])];
  const seen = new Set();
  for (const [a, v] of tries) {
    if (seen.has(`${a}/${v}`)) continue;
    seen.add(`${a}/${v}`);
    const found = await fetchMap(a, v);
    if (found) return { ...found, missing: named && (unusable || a !== area || v !== version) };
  }
  return null;
}

// The remark a cut was given ("test drawing, plain model, no style file"):
// map.json "note", which the tile builder also puts at the end of the label.
// One line of text, "" for none. The builder allows 80 characters
// (pixelmedia.tiles NOTE_MAX); a longer one in a map.json made by hand is cut
// there, because the map page shows it as a badge beside its title
// (viewer.js, which writes it as text).
export function mapNote(meta) {
  return typeof meta?.note === "string" ? meta.note.replace(/\s+/g, " ").trim().slice(0, 80) : "";
}

// "?area=...&v=..." for links between the two pages, so the about page
// describes the map being looked at. Empty when the address named no map.
export function mapQuery(found, search = location.search) {
  const params = new URLSearchParams(search);
  if (!found || !(params.has("area") || params.has("v"))) return "";
  return `?area=${encodeURIComponent(found.area)}&v=${encodeURIComponent(found.version)}`;
}
