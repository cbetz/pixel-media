// Address search: one function, with the service behind it a matter of one constant.
//
//   geocode(q, { inside, bounds }) -> { lon, lat, label, approximate } | null
//
// - q: what was typed. It goes to ONE service, the provider chosen by GEOCODER
//   below, and only when this function is called. viewer.js calls it when the
//   search form is submitted; nothing is sent while typing.
// - inside(lon, lat): optional. When several places match, the first one
//   inside the map wins; if none is, the first match comes back, so the page
//   can say that it is outside the map.
// - bounds: optional [west, south, east, north]; used by providers that can
//   limit a search to a box.
// - Returns null for no match. A failed or unanswered request throws.
//
// "census" (the default): the U.S. Census Bureau's geocoder. Public, no key.
// What it really does was checked on Nov. 24, 2026 with ten requests (the
// county courthouse, the borough's municipal centre, one intersection); the
// answers are kept in tests/fixtures/geocoder/recorded.json:
//   - GET .../geocoder/locations/onelineaddress?address=<text>
//       &benchmark=Public_AR_Current&format=json
//     answers {"result": {"input": {...}, "addressMatches": [{"coordinates":
//     {"x": <lon>, "y": <lat>}, "matchedAddress": "201 W FRONT ST, MEDIA, PA,
//     19063", "tigerLine": {...}, "addressComponents": {...}}]}}.
//     No match is still HTTP 200, with "addressMatches": [].
//   - It sends no Access-Control-Allow-Origin header (asked with and without
//     an Origin header), so a page on another origin cannot read the answer
//     with fetch(). format=jsonp&callback=<name> answers
//     "/**/<name>({...});" as application/javascript. For a page with no server
//     of its own that is the only way in, so the answer is loaded as a script,
//     and because a script can do anything, it runs in a sandboxed frame that
//     can only hand its data back (jsonpInSandbox; what such a script can and
//     cannot see there is written at FRAME_DOC).
//   - It knows street addresses and intersections ("State St & Jackson St"),
//     not place names ("Delaware County Courthouse" has no match).
//   - With no town it matches anywhere in the country ("201 W Front St" came
//     back in Louisiana and Tennessee), so text that names no state or ZIP
//     code gets the map's town added (withTown).
//   - It places an address by its number along the block (address ranges),
//     on the street, not at the building: 201 West Front Street came back 63 m
//     from the courthouse (-75.3917, 39.9197), 301 North Jackson Street 73 m
//     from the municipal centre, and the State and Jackson intersection 3 m
//     from the mapped one. So every Census result is marked approximate.
//   - Each answer carries a Set-Cookie for geocoding.geo.census.gov (its load
//     balancer's). Whether a browser keeps a cookie from another site is the
//     browser's setting; the page itself stores nothing.
//   - The tenth request was this page's own, in headless Chromium: the answer
//     loaded in the sandboxed frame and the pin dropped; the request carried
//     no Referer, Origin or Cookie header, and Chromium kept no cookie.
//
// "delco" (off): Delaware County's public address locator (an ArcGIS
// GeocodeServer). Earlier research found it answers at the building and sends
// CORS headers, so plain fetch() works. Its data carries no stated licence,
// so it is off until the project's owner decides. It was NOT called while
// this file was written: the response shape is from samples saved by that
// research, and the code path is tested against those samples only.

export const GEOCODER = "census"; // "census" | "delco"

// What the pages say about each (viewer.js, about.js). toldSite: a fetch() to
// another origin carries an Origin header naming this site (never the page);
// a script request with no referrer, as the Census one is, names nothing.
// script: the answer is a script that is run (in the sandboxed frame), not
// data that is read.
export const PROVIDERS = {
  census: { name: "the U.S. Census Bureau\u2019s geocoder", host: "geocoding.geo.census.gov", toldSite: false, script: true },
  delco: { name: "Delaware County\u2019s address locator", host: "gis.delcopa.gov", toldSite: true, script: false },
};

const CENSUS_URL = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress";
const DELCO_URL = "https://gis.delcopa.gov/arcgis/rest/services/Locator/delcolocator/GeocodeServer/findAddressCandidates";
// Added to searches that name no state or ZIP code: this is a map of one borough
export const TOWN = "Media";
export const STATE = "PA";
const TIMEOUT_MS = 12000;
const MAX_QUERY = 120; // characters of typed text that are sent
const MAX_LABEL = 120;

// The text that is sent: what was typed, tidied, with the town and state
// added when it names neither a state nor a ZIP code. "" for nothing typed.
//   "201 w front st"           -> "201 w front st, Media, PA"
//   "201 W Front St, Media"    -> "201 W Front St, Media, PA"
//   "201 W Front St, Media PA" -> unchanged, as is "... 19063" and "..., DE"
// A state other than Pennsylvania counts only after a comma: "Ct", "La" and
// "In" end street names and sentences too.
export function withTown(q) {
  const text = String(q ?? "").replace(/[\u0000-\u001f\u007f]/g, " ").replace(/\s+/g, " ").trim()
    .replace(/[\s,]+$/, "").slice(0, MAX_QUERY).trim();
  if (!text) return "";
  if (/\b\d{5}(-\d{4})?$/.test(text)) return text;                         // ends in a ZIP code
  if (/(^|[\s,])(PA|Pennsylvania)\.?$/i.test(text)) return text;           // names this state
  if (/,\s*[A-Za-z]{2}\.?$/.test(text)) return text;                       // ", DE": another state
  if (new RegExp(`(^|[\\s,])${TOWN}$`, "i").test(text)) return `${text}, ${STATE}`;
  return `${text}, ${TOWN}, ${STATE}`;
}

// A matched address for display. The Census answers in capitals ("201 W FRONT
// ST, MEDIA, PA, 19063"); that becomes "201 W Front St, Media, PA, 19063".
// Text from a service is only ever shown as text (textContent).
export function tidyLabel(s) {
  if (typeof s !== "string") return "";
  const text = s.replace(/[\u0000-\u001f\u007f]/g, " ").replace(/\s+/g, " ").trim().slice(0, MAX_LABEL);
  if (text !== text.toUpperCase()) return text; // already in mixed case
  const word = (w) => (/^(N|S|E|W|NE|NW|SE|SW)$/.test(w) ? w : w.charAt(0) + w.slice(1).toLowerCase());
  return text.split(", ").map((part, i) => (i > 0 && /^[A-Z]{2}$/.test(part) ? part : part.split(" ").map(word).join(" ")))
    .join(", ");
}

// One match, or null when its coordinates aren't two plain numbers on the globe
function candidate(lon, lat, label, approximate) {
  if (typeof lon !== "number" || typeof lat !== "number" || !Number.isFinite(lon) || !Number.isFinite(lat)
      || Math.abs(lon) > 180 || Math.abs(lat) > 90) return null;
  return { lon, lat, label: tidyLabel(label) || "That address", approximate };
}

// --- U.S. Census Bureau ---------------------------------------------------------

// The answer's matches as [{lon, lat, label, approximate}], best first.
// Throws when the answer isn't the shape described above.
export function parseCensus(data) {
  const matches = data?.result?.addressMatches;
  if (!Array.isArray(matches)) throw new Error("the geocoder's answer was not understood");
  return matches.map((m) => candidate(m?.coordinates?.x, m?.coordinates?.y, m?.matchedAddress, true)).filter(Boolean);
}

export function censusUrl(text, callback) {
  const p = new URLSearchParams({ address: text, benchmark: "Public_AR_Current", format: "jsonp", callback });
  return `${CENSUS_URL}?${p}`;
}

// The frame's whole document. It waits for one message from this page (the
// script address and the callback's name), loads that script, and posts back
// what the callback was given. sandbox="allow-scripts" without
// allow-same-origin gives it an origin of its own: the loaded script cannot
// reach this page, its storage or cookies, open windows or navigate.
// No referrer is sent, so the request does not say which page or site asked.
//
// The frame is opened from a data: address (FRAME_URL), not from srcdoc. A
// srcdoc document takes the page that made it as its base address:
// document.baseURI inside it is this page's whole address, with ?v= and the
// #x/y/z view, where the loaded script could read it (seen in Chromium, Nov.
// 24, 2026). A data: document has only its own address. What a script can
// still find out is the site's origin, in browsers that have
// location.ancestorOrigins (Chromium and Safari), not the page.
const FRAME_DOC = `<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer"><script>
addEventListener("message", function (ev) {
  if (ev.source !== parent || !ev.data || typeof ev.data.url !== "string") return;
  var done = false;
  function reply(msg) {
    if (done) return;
    done = true;
    try { parent.postMessage(msg, "*"); } catch (e) { parent.postMessage({ ok: false }, "*"); }
  }
  window[ev.data.callback] = function (data) { reply({ ok: true, data: data }); };
  var s = document.createElement("script");
  s.referrerPolicy = "no-referrer";
  s.onload = s.onerror = function () { reply({ ok: false }); };
  s.src = ev.data.url;
  document.head.appendChild(s);
});
parent.postMessage({ ready: true }, "*");
<\/script>`;
const FRAME_URL = `data:text/html;charset=utf-8,${encodeURIComponent(FRAME_DOC)}`;

// JSONP without trusting the script: resolves with the data the callback got.
export function jsonpInSandbox(url, callback, timeoutMs = TIMEOUT_MS) {
  return new Promise((resolve, reject) => {
    const frame = document.createElement("iframe");
    frame.setAttribute("sandbox", "allow-scripts");
    frame.setAttribute("aria-hidden", "true");
    frame.setAttribute("title", "Address search request");
    frame.tabIndex = -1;
    frame.style.cssText = "position:absolute;width:0;height:0;border:0;visibility:hidden";
    frame.setAttribute("referrerpolicy", "no-referrer");
    frame.src = FRAME_URL;
    const finish = (settle, value) => {
      clearTimeout(timer);
      removeEventListener("message", onMessage);
      frame.remove();
      settle(value);
    };
    const onMessage = (ev) => {
      if (ev.source !== frame.contentWindow || !ev.data) return;
      if (ev.data.ready) frame.contentWindow.postMessage({ url, callback }, "*");
      else if (ev.data.ok) finish(resolve, ev.data.data);
      else finish(reject, new Error("the geocoder did not answer"));
    };
    const timer = setTimeout(() => finish(reject, new Error("the geocoder took too long")), timeoutMs);
    addEventListener("message", onMessage);
    document.body.appendChild(frame);
  });
}

async function census(text) {
  return parseCensus(await jsonpInSandbox(censusUrl(text, "pixelMediaGeocode"), "pixelMediaGeocode"));
}

// --- Delaware County locator (off; see the top of this file) ----------------------

export function parseDelco(data) {
  if (!Array.isArray(data?.candidates)) throw new Error("the locator's answer was not understood");
  return data.candidates.map((c) => candidate(c?.location?.x, c?.location?.y, c?.address ?? c?.attributes?.Match_addr,
    c?.attributes?.Addr_type !== "PointAddress")).filter(Boolean);
}

export function delcoUrl(text, bounds) {
  const p = new URLSearchParams({ SingleLine: text, outSR: "4326", outFields: "Match_addr,Addr_type", maxLocations: "5", f: "json" });
  if (Array.isArray(bounds) && bounds.length === 4 && bounds.every(Number.isFinite)) {
    const [xmin, ymin, xmax, ymax] = bounds;
    p.set("searchExtent", JSON.stringify({ xmin, ymin, xmax, ymax, spatialReference: { wkid: 4326 } }));
  }
  return `${DELCO_URL}?${p}`;
}

async function delco(text, bounds) {
  const stop = new AbortController();
  const timer = setTimeout(() => stop.abort(), TIMEOUT_MS);
  try {
    const r = await fetch(delcoUrl(text, bounds), { credentials: "omit", referrerPolicy: "no-referrer", signal: stop.signal });
    if (!r.ok) throw new Error(`the locator answered ${r.status}`);
    return parseDelco(await r.json());
  } finally {
    clearTimeout(timer);
  }
}

// --- the one function ---------------------------------------------------------------

export async function geocode(q, { inside = null, bounds = null, provider = GEOCODER } = {}) {
  const text = withTown(q);
  if (!text) return null;
  const found = provider === "delco" ? await delco(text, bounds) : await census(text);
  if (!found.length) return null;
  return (inside && found.find((c) => inside(c.lon, c.lat))) || found[0];
}
