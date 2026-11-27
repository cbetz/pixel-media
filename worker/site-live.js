// WRITTEN BY worker/make_site_live.py from worker/site-live.template.js and worker/septa-live.js.
// Change those two and run it again; a change made here is lost, and tests/test_site_live.py fails on it.
//
// The published map's two live files, answered on demand.
//
// The published site is static files and this one script: a Cloudflare Pages
// project in "advanced mode", where the site folder's _worker.js is the script
// and its _routes.json (worker/site-routes.json) sends it two addresses and
// nothing else:
//   /output/live/vehicles.json   SEPTA's vehicles inside the map's box
//   /output/live/weather.json    the weather station's latest observation
// They are the files scripts/38_live_feed.py writes on one's own machine, in
// the same format, at the addresses the pages ask for (viewer/viewer.js).
//
// Nothing runs on a timer. A source is asked only when a request for one of
// the files comes in (an open page asks every 15 seconds for the vehicles and
// every five minutes for the weather) and the answer kept here is at least 15
// seconds (vehicles) or five minutes (weather) old: nobody looking, nobody
// asked. One asking is both SEPTA feeds once, or the station's latest
// observation once.
//
// What is kept, and where. The host's cache (caches.default) is a store of
// its own in every data centre: nothing in it is copied to another one, and
// an entry may be gone before its time. So each data centre a visitor
// reaches asks on its own. Two entries per file are kept there, under
// addresses of this site that no page asks for:
//   /output/live/kept/<file>   {"asked": ms, "text": the file, "id": a mark of
//                              that asking}: the last good answer and when its
//                              asking began. Kept for five minutes (vehicles)
//                              or two hours (weather).
//   /output/live/tried/<file>  {"at": ms, "failed": true|false}: when the last
//                              asking began. Kept for 15 seconds or five minutes.
// The times are written into the entries and read from there; the lifetime
// given to the cache only clears them away.
//
// The second entry is what keeps a source from being asked more often than
// said. It is written before the source is asked, so a request that comes
// while another one is asking does not ask too: it waits up to three seconds
// for the other's answer. And it stays when the asking failed, so a source
// that is down is tried once in 15 seconds (five minutes), not once per
// visitor. One mark does not count: one that has neither an answer nor a
// failure ten seconds after it was written (a source is given up after
// eight). The host may stop a request at any moment, and such a mark is of
// an asking that was never carried out; honoured, it would keep every copy
// in the data centre from asking for the rest of its 15 seconds, or of its
// five minutes. This script's own memory holds the same two things and is looked
// at first: within one running copy of the script, two requests can never
// both ask. Copies that run side by side in one data centre can, when they
// look within the same few milliseconds: the worst case is one asking for
// each of them in that instant.
//
// A page asks every 15 seconds, give or take the network. A request that
// comes up to two seconds before the kept answer is 15 seconds old, to the
// copy of the script that asked for that answer, is held until it is, and
// then asks: otherwise every second or third request of a lone visitor would
// bring the answer the page already has. Only that one copy holds (it looks
// into the cache first: the answer kept there must be its own), so that the
// copies of a data centre do not all wake and ask in the same instant. The
// request is held by the clock, not by its timer: where a timer ends early,
// what is left is waited too, so that the request asks when it wakes and the
// source is still not asked sooner than 15 seconds after the asking before.
//
// A source that fails (no answer in eight seconds, a status that is not 2xx,
// a body that is not JSON, an answer of SEPTA's that is not the feed, a
// weather answer without a time): one line is written to the host's log,
// with nothing of a visitor in it, and the last good answer is returned
// while it is kept. Vehicles: five minutes, the age at
// which normalize() itself drops a report as out of service; the page says
// "hasn't updated since" from two minutes on (viewer/transit_core.js
// STALE_S). Weather: two hours, the age past which the page draws nothing
// from an observation (viewer/weather.js STALE_S). After that the answer is
// 503, which the pages take as no file: a page that has just been opened
// says "Live transit is unavailable right now." and shows no weather; a page
// that was open keeps its vehicles where they were, under "hasn't updated
// since", and takes the weather away.
//
// The answers carry Cache-Control: no-store: the pages ask with cache:
// "no-cache", and nothing between this script and a page may keep a copy.
// X-Live-Answer says how an answer came about: "asked" (the source was asked
// for this request), "kept" (it was not: the kept answer is younger than 15
// seconds or five minutes), "old" (an older answer, because the source failed)
// or "none" (the 503). X-Live-Cache says what this request's look into the
// host's cache found of the kept answer: "hit" (an entry), "miss" (none) or
// "unread" (no look was made: a running copy answers a young answer from its
// own memory). "kept" alone therefore does not show that the host's cache
// keeps anything; "hit" does, and so does a second request, 20 to 60 seconds
// after a first, that says "asked" with "hit". Only GET and HEAD are answered
// (anything else: 405); an address that is not one of the two is passed to
// the site's static files unchanged.
//
// normalize(), weatherKind(), weatherRecord() and the map's box are not
// written here: worker/make_site_live.py copies that part from
// worker/septa-live.js (the original project's feed, which the tests hold to
// scripts/38_live_feed.py) into worker/site-live.js, the file that is
// published. tests/test_site_live.py fails when site-live.js is not what the
// script would write today, and runs this script in Chromium with stand-ins
// for fetch, the cache and the static files.
//
// The only export is the default handler object, as in septa-live.js.

// >>> From worker/septa-live.js, unchanged: its lines from "const TRANSITVIEW" to the one before
// "async function pollWeather". POLLS_PER_RUN is its cron's and is not used below: here one asking is one poll.
const TRANSITVIEW = "https://www3.septa.org/api/TransitViewAll/index.php";
const TRAINVIEW = "https://www3.septa.org/api/TrainView/index.php";
// The map's lon/lat extent (map.json fit.bounds_wgs84, the same in every cut of
// Media's lattice; tests/test_live_feed.py holds it to the cuts on disk). The
// viewer also drops vehicles outside drawn ground
const BOUNDS = [-75.40359197513985, 39.90929926133656, -75.37398819929687, 39.932300687244854];
const MAX_REPORT_AGE_S = 300; // a bus that hasn't reported in 5 minutes is likely out of service
const POLLS_PER_RUN = 4;
const POLL_INTERVAL_MS = 15000;
const STATION = "KPHL";
const WEATHER_URL = `https://api.weather.gov/stations/${STATION}/observations/latest`;
const WEATHER_EVERY_MIN = 5; // KPHL reports hourly, plus special reports when the weather changes
// METAR present-weather codes. Falling snow, snow grains and ice pellets are
// drawn as snow; rain, drizzle and unknown precipitation as rain. Fog, mist
// and haze draw nothing; thunder is flagged separately (weatherThunder) and gets
// its own storm look.
const SNOW = new Set(["SN", "SG", "PL"]);
const RAIN = new Set(["RA", "DZ", "UP"]);
const DESCRIPTORS = new Set(["MI", "PR", "BC", "DR", "BL", "SH", "TS", "FZ"]);
const LEVELS = [null, "light", "moderate", "heavy"];

const num = (v) => {
  const x = typeof v === "number" ? v : parseFloat(v);
  return Number.isFinite(x) ? x : null;
};
const round6 = (x) => Math.round(x * 1e6) / 1e6;
// SEPTA reports 998/999 minutes late when it has no estimate
const lateness = (v) => {
  const x = num(v);
  return x === null || Math.abs(x) > 600 ? null : x;
};
const inside = (lon, lat, b) => lon >= b[0] && lon <= b[2] && lat >= b[1] && lat <= b[3];
// TrainView reports trains it can't locate at one fixed point in Suburban
// Station, even when their current stop is miles away (observed, not
// documented; 7 of 24 trains in tests/fixtures/septa/trainview.json). Those
// aren't positions, so they're dropped. Compared at 5 decimal places (~1 m).
const PLACEHOLDER = [-75.1677778, 39.9538889];
const isPlaceholder = (lon, lat) =>
  Math.round(lon * 1e5) === Math.round(PLACEHOLDER[0] * 1e5) && Math.round(lat * 1e5) === Math.round(PLACEHOLDER[1] * 1e5);

function normalize(transitView, trainView, nowS, bounds = BOUNDS) {
  const vehicles = [];
  for (const group of transitView?.routes || []) {
    for (const [route, list] of Object.entries(group)) {
      for (const v of list || []) {
        const lon = num(v.lng), lat = num(v.lat), ts = num(v.timestamp);
        if (lon === null || lat === null || !inside(lon, lat, bounds)) continue;
        if (ts !== null && nowS - ts > MAX_REPORT_AGE_S) continue;
        vehicles.push(["tv", String(v.route_id || route), String(v.VehicleID ?? v.label ?? ""), round6(lon), round6(lat),
          num(v.heading), lateness(v.late), String(v.destination || ""), ts ?? nowS, null]);
      }
    }
  }
  for (const t of Array.isArray(trainView) ? trainView : []) {
    const lon = num(t.lon), lat = num(t.lat);
    if (lon === null || lat === null || !inside(lon, lat, bounds) || isPlaceholder(lon, lat)) continue;
    const consist = String(t.consist || "").split(",").filter((c) => c.trim()).length;
    vehicles.push(["rr", String(t.line || ""), String(t.trainno || ""), round6(lon), round6(lat),
      null, lateness(t.late), String(t.dest || ""), nowS, consist || null]);
  }
  vehicles.sort((a, b) => (a[0] + a[2] < b[0] + b[2] ? -1 : a[0] + a[2] > b[0] + b[2] ? 1 : 0));
  return { fetched: nowS, vehicles };
}

// [kind, intensity] for an NWS presentWeather list (same as weather_kind in
// scripts/38_live_feed.py). Only rawString is read (e.g. "-SN", "+TSRA",
// "RASN"). Weather in the vicinity (VC) and blowing or drifting snow (BL, DR:
// lifted off the ground, not falling) don't count.
function weatherKind(presentWeather) {
  let snow = false, rain = false, level = 0;
  for (const item of presentWeather || []) {
    const raw = String((item && item.rawString) || "").trim().toUpperCase();
    if (!raw || raw.startsWith("VC")) continue;
    const lvl = raw[0] === "-" ? 1 : raw[0] === "+" ? 3 : 2;
    let code = raw.replace(/^[+-]+/, "");
    let lifted = false;
    while (DESCRIPTORS.has(code.slice(0, 2))) {
      lifted = lifted || code.startsWith("BL") || code.startsWith("DR");
      code = code.slice(2);
    }
    if (lifted) continue;
    const found = [];
    for (let i = 0; i < code.length; i += 2) found.push(code.slice(i, i + 2));
    const s = found.some((c) => SNOW.has(c)), r = found.some((c) => RAIN.has(c));
    if (s || r) { snow = snow || s; rain = rain || r; level = Math.max(level, lvl); }
  }
  const kind = snow && rain ? "mix" : snow ? "snow" : rain ? "rain" : null;
  return [kind, kind ? LEVELS[level] : null];
}

// Is there a thunderstorm at the station (same as weather_thunder in
// scripts/38_live_feed.py)? Any report with the TS descriptor ("TSRA", "+TSRA",
// "TS"); a storm in the vicinity ("VCTS") doesn't count, as for rain and snow.
function weatherThunder(presentWeather) {
  for (const item of presentWeather || []) {
    let code = String((item && item.rawString) || "").trim().toUpperCase().replace(/^[+-]+/, "");
    if (code.startsWith("VC")) continue;
    while (DESCRIPTORS.has(code.slice(0, 2))) {
      if (code.startsWith("TS")) return true;
      code = code.slice(2);
    }
  }
  return false;
}

// What live/weather.json holds, from an NWS observation response
function weatherRecord(observation, nowS) {
  const props = (observation && observation.properties) || {};
  const ts = props.timestamp ? Date.parse(props.timestamp) : NaN;
  const [kind, intensity] = weatherKind(props.presentWeather);
  return { fetched: nowS, observed: Number.isFinite(ts) ? Math.floor(ts / 1000) : null, station: STATION, kind, intensity,
           text: String(props.textDescription || ""), temp_c: tempC(props.temperature), night: isNight(props.icon),
           thunder: weatherThunder(props.presentWeather) };
}

// Degrees Celsius as NWS reports them, unrounded; null when missing or when
// NWS quality control marks the value as failed ("X")
function tempC(t) {
  if (!t || typeof t.value !== "number" || !Number.isFinite(t.value) || t.qualityControl === "X") return null;
  return t.value;
}

// NWS's icon URL says day or night (".../icons/land/night/skc?size=medium")
function isNight(icon) {
  const m = /\/land\/(day|night)\//.exec(String(icon || ""));
  return m ? m[1] === "night" : null;
}
// <<< End of the part from worker/septa-live.js.

// --- the two sources ---------------------------------------------------------------------

// Every request to a source says which application asks, and names no person
// (the original's string). It is the one header this script sends. The host
// adds one of its own to every request a script makes, CF-Worker, with a name
// of the site the script runs for (its documentation does not say which name
// that is for a project of this kind): the project is given a name that names
// the map and no person.
const USER_AGENT = "isometric-map-live/0.1";
const SOURCE_TIMEOUT_MS = 8000; // well inside the 15 s between two requests of a page

// A source's answer as JSON, or an error: no answer in SOURCE_TIMEOUT_MS, a
// status that is not 2xx, a body that is not JSON. cf.cacheTtl 0 is the
// original's setting, kept as it runs there. The host's page says of the
// option that it makes the host keep the answer whatever its headers say,
// and of 0 that the kept copy "expires immediately"; whether such a copy can
// ever be handed out is not said. What must hold is that each asking brings
// the source's answer of that moment
async function getJson(url) {
  const stop = new AbortController();
  let timer;
  const late = new Promise((_, reject) => {
    timer = setTimeout(() => {
      stop.abort();
      reject(new Error(`${url}: no answer in ${SOURCE_TIMEOUT_MS} ms`));
    }, SOURCE_TIMEOUT_MS);
  });
  const answered = (async () => {
    const r = await fetch(url, { headers: { "User-Agent": USER_AGENT }, cf: { cacheTtl: 0 }, signal: stop.signal });
    if (!r.ok) {
      if (r.body) r.body.cancel().catch(() => {});
      throw new Error(`${url}: HTTP ${r.status}`);
    }
    return r.json();
  })();
  answered.catch(() => {}); // when the clock wins, the abandoned request's own error is nobody's
  try {
    return await Promise.race([answered, late]);
  } finally {
    clearTimeout(timer);
  }
}

// Is an answer of SEPTA's the feed? Each of the two feeds has one shape, the
// one normalize() goes through and the saved answers have
// (tests/fixtures/septa/): TransitViewAll answers an object whose "routes" is
// a list (of one object, route -> the list of its vehicles), TrainView
// answers a list (of trains). That much is asked of an answer and no more:
// what lies in the lists is normalize()'s to read, and a feed with nothing in
// them (nobody out at night: "routes" a list that holds an empty object, or
// nothing at all; an empty list of trains) is a good answer, of no vehicles.
//
// Anything else that comes with a status 2xx and as JSON (an object that
// holds an error and no "routes", null, a text, a list where the object
// should be) is no feed. normalize() makes a file without vehicles of it, and
// a page that is given that file takes its vehicles away and says that there
// are none. So it is a failed asking, as a status 500 is: the last good
// answer stays.
//
// Each of the two returns null for a feed, or why the answer is none: the
// kind of thing it is, never anything out of it.
const kindOf = (v) => (v === undefined ? "missing" : v === null ? "null" : Array.isArray(v) ? "a list"
  : typeof v === "object" ? "an object" : `a ${typeof v}`);
function notTransitView(answer) {
  if (answer === null || typeof answer !== "object" || Array.isArray(answer)) return `the answer is ${kindOf(answer)}, not an object`;
  return Array.isArray(answer.routes) ? null : `the answer's "routes" is ${kindOf(answer.routes)}, not a list`;
}
const notTrainView = (answer) => (Array.isArray(answer) ? null : `the answer is ${kindOf(answer)}, not a list`);

// An answer that came in good order and is no feed. It is written to the
// host's log as a warning (ask)
class NoFeed extends Error {}

// One asking of SEPTA: both feeds once, as the original's pollOnce(). Either
// feed failing fails the asking, so that the last good answer stays and a
// train does not vanish because one feed stumbled. An answer that is no feed
// fails it too; the error names each feed that sent one, with its address
async function askVehicles() {
  const [tv, rr] = await Promise.all([getJson(TRANSITVIEW), getJson(TRAINVIEW)]);
  const none = [[TRANSITVIEW, notTransitView(tv)], [TRAINVIEW, notTrainView(rr)]].filter(([, why]) => why !== null);
  if (none.length > 0) throw new NoFeed(none.map(([url, why]) => `${url}: no feed: ${why}`).join("; "));
  return JSON.stringify(normalize(tv, rr, Math.floor(Date.now() / 1000)));
}

// The station's latest observation, as the original's pollWeather() writes
// it. An answer without a time is no observation (the page draws nothing
// from one): the last good answer stays instead
async function askWeather() {
  const record = weatherRecord(await getJson(WEATHER_URL), Math.floor(Date.now() / 1000));
  if (record.observed === null) throw new Error(`${WEATHER_URL}: an answer without a time`);
  return JSON.stringify(record);
}

// The addresses answered here. freshMs: a kept answer younger than this is
// returned and the source is left alone (the original's own numbers: its 15 s
// between two polls, its five minutes between two weather reports). keepMs:
// how long the last good answer is returned when the source fails.
const WEATHER_KEEP_MS = 2 * 3600 * 1000;
const LIVE = {
  "/output/live/vehicles.json": { name: "vehicles.json", freshMs: POLL_INTERVAL_MS, keepMs: MAX_REPORT_AGE_S * 1000, ask: askVehicles },
  "/output/live/weather.json": { name: "weather.json", freshMs: WEATHER_EVERY_MIN * 60 * 1000, keepMs: WEATHER_KEEP_MS, ask: askWeather },
};
const HOLD_MS = 2000;     // a request this close to the end of the kept answer's time waits for it and asks
const HOLD_WAITS = 3;     // ... in at most this many waits: one, and what is left when a timer has ended early
const WAIT_MS = 3000;     // how long a request waits for the answer of another one that is asking
const WAIT_STEP_MS = 250;
// An asking has its answer or its failure SOURCE_TIMEOUT_MS after it began. A mark that has neither this long
// after it was written is of an asking that was never carried out, and does not count (takeTurn)
const LOST_MS = SOURCE_TIMEOUT_MS + 2000;

// --- what is kept ------------------------------------------------------------------------

// This copy of the script's own memory: file name -> { kept, tried }, the
// same two things as the cache's two entries, each with "own": whether it
// was a request of this copy that asked. A copy may be stopped at any time
// and others may run beside it, so nothing depends on it: it saves the look
// into the cache while an answer is young, and it is the one place where "is
// it my turn to ask" is decided without a gap (no await between the look and
// the mark).
const memory = new Map();

function remembered(spec) {
  if (!memory.has(spec.name)) memory.set(spec.name, { kept: null, tried: null });
  return memory.get(spec.name);
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const entryUrl = (origin, what, spec) => `${origin}/output/live/${what}/${spec.name}`;

// An entry of this data centre's cache, or null. A cache that cannot be read
// is an empty one: the script then goes by its own memory
async function readEntry(url) {
  try {
    const hit = await caches.default.match(url);
    return hit ? await hit.json() : null;
  } catch (err) {
    console.log(`cache: ${url} not read: ${err}`);
    return null;
  }
}

// The cache keeps an entry for as long as the response's own Cache-Control
// says (whole seconds, at least one), unless it drops it sooner
async function writeEntry(url, value, lifetimeMs) {
  try {
    await caches.default.put(url, new Response(JSON.stringify(value), {
      headers: { "Content-Type": "application/json", "Cache-Control": `s-maxage=${Math.max(1, Math.ceil(lifetimeMs / 1000))}` },
    }));
  } catch (err) {
    console.log(`cache: ${url} not written: ${err}`);
  }
}

// The answer the data centre's cache keeps, as this copy remembers one:
// { asked, text, id, own: false }, or null. look.cache is set to what was
// found, "hit" or "miss", for X-Live-Cache: an entry that is not one this
// script writes is none
async function readKept(spec, origin, look) {
  const hit = await readEntry(entryUrl(origin, "kept", spec));
  const good = Boolean(hit) && Number.isFinite(hit.asked) && typeof hit.text === "string";
  look.cache = good ? "hit" : "miss";
  return good ? { asked: hit.asked, text: hit.text, id: String(hit.id), own: false } : null;
}

// The newest good answer known here that is still young enough to return:
// this copy's own, or the cache's where another copy was the one that asked
async function lastGood(spec, origin, now, look) {
  const mine = remembered(spec);
  const hit = await readKept(spec, origin, look);
  if (hit !== null && !(mine.kept && mine.kept.asked >= hit.asked)) mine.kept = hit;
  if (mine.kept && now - mine.kept.asked >= spec.keepMs) mine.kept = null;
  return mine.kept;
}

// The cache's mark of the last asking, as this copy remembers one: { at,
// failed, own: false } (own: it was a request of this copy that asked), or null
async function readMark(spec, origin) {
  const seen = await readEntry(entryUrl(origin, "tried", spec));
  return seen && Number.isFinite(seen.at) ? { at: seen.at, failed: seen.failed === true, own: false } : null;
}

// Is it this request's turn to ask the source? { mine, at, failed, own }: at
// most one asking begins in freshMs, whether it gets an answer or not. Not
// mine: at is when the other asking began, failed whether it is known to
// have failed, own whether it is this copy's.
//
// A mark does not count when its asking was never carried out: LOST_MS after
// it was written there is neither a failure in it nor an answer of that
// asking or a later one (answer() has looked for one in the cache before it
// comes here). The request that wrote it was stopped on the way. (A mark
// whose asking has its answer is not met here while its time runs: a request
// that finds that answer young returns it, or is held until it is old. The
// answer is looked for all the same: should a held request ever go on early,
// its own mark still stands and the source is not asked too soon.)
async function takeTurn(spec, origin, now) {
  const mine = remembered(spec);
  const lost = (tried) => !tried.failed && now - tried.at >= LOST_MS && !(mine.kept !== null && mine.kept.asked >= tried.at);
  const under = (tried) => tried !== null && now - tried.at < spec.freshMs && !lost(tried);
  if (under(mine.tried)) return { mine: false, ...mine.tried };
  const mark = { at: now, failed: false, own: true };
  mine.tried = mark; // marked before the first await: no second request of this copy passes
  const seen = await readMark(spec, origin);
  if (under(seen)) {
    mine.tried = seen; // another copy in this data centre was first
    return { mine: false, ...seen };
  }
  await writeEntry(entryUrl(origin, "tried", spec), { at: mark.at, failed: false }, spec.freshMs);
  return { mine: true, ...mark };
}

// Ask the source: a good answer is kept and returned ({ asked, text, id,
// own }), a failure is written down and gives null. Never rejects.
async function ask(spec, origin, at) {
  const mine = remembered(spec);
  try {
    const text = await spec.ask();
    const kept = { asked: at, text, id: `${at}-${Math.random().toString(36).slice(2, 10)}`, own: true };
    if (!mine.kept || kept.asked >= mine.kept.asked) mine.kept = kept;
    await writeEntry(entryUrl(origin, "kept", spec), { asked: at, text, id: kept.id }, spec.keepMs);
    return kept;
  } catch (err) {
    // The last good answer stays. One line goes to the host's log: the file and the error. The errors made
    // in this script name the source's address and say why; the runtime's own (a body that is not JSON, an
    // entry of a feed that normalize() cannot read) say what they say. Nothing of a visitor's request is
    // written. An answer that is no feed is a warning there, where a status or a timeout is a plain line: a
    // source that stumbles comes back by itself, one whose answers have taken another shape may keep it,
    // and the layer then stays off until somebody has looked at what it sends
    const line = `${spec.name}: ${err}`;
    if (err instanceof NoFeed) console.warn(line); else console.log(line);
    if (!mine.tried || mine.tried.at <= at) mine.tried = { at, failed: true, own: true };
    await writeEntry(entryUrl(origin, "tried", spec), { at, failed: true }, at + spec.freshMs - Date.now());
    return null;
  }
}

// The file for one request: { how, text, cache }. how is "kept" (an answer
// younger than freshMs; the source was not asked for this request), "asked"
// (it was, and answered), "old" (an older answer: the source failed, or
// another request's asking did not come back in time) or "none" (text null:
// nothing to return). cache is what this request's last look into the cache
// found of the kept answer: "hit", "miss", or "unread" when it made none.
async function answer(spec, origin) {
  const mine = remembered(spec);
  const look = { cache: "unread" };
  const found = (how, text) => ({ how, text, cache: look.cache });
  const young = (kept, now) => kept !== null && now - kept.asked < spec.freshMs;
  let now = Date.now();
  let kept = young(mine.kept, now) ? mine.kept : await lastGood(spec, origin, now, look);
  if (young(kept, now)) {
    if (kept.asked + spec.freshMs - now > HOLD_MS || !kept.own) return found("kept", kept.text);
    // About to be old, and this copy asked for it. If it is still the answer the data centre keeps (two
    // copies that asked in the same instant both think so; the cache holds the answer of one), wait until
    // it is old, and then ask like any request that finds an old answer
    const held = kept, theirs = await readKept(spec, origin, look);
    if (theirs !== null && theirs.id !== held.id) {
      held.own = false;
      return found("kept", held.text);
    }
    // Held until the answer is old, by the clock. A timer may end a little early (clocks are rounded, and the
    // host's pages do not say what its timers do): a request that went on then would find the mark of its
    // own answer's asking still standing, ask nobody, and bring the answer the page already has. So what is
    // left is waited too, and the source is still never asked sooner than said. HOLD_WAITS waits at most, none
    // longer than HOLD_MS: a clock that will not move must not hold a request for ever. The answer is then
    // still a young one by that clock, and is returned as one
    for (let waits = 0, left; waits < HOLD_WAITS && (left = held.asked + spec.freshMs - Date.now()) > 0; waits++) {
      await sleep(Math.min(left, HOLD_MS));
    }
    now = Date.now();
    if (young(held, now)) return found("kept", held.text);
  }
  const turn = await takeTurn(spec, origin, now);
  if (turn.mine) {
    const got = await ask(spec, origin, turn.at);
    if (got !== null) return found("asked", got.text);
  } else if (!turn.failed) {
    // Another request is asking, or was a moment ago: its answer is worth a short wait. What comes of it
    // shows in this copy's memory when the request is this copy's, and in the cache when it is another's
    const had = kept === null ? -Infinity : kept.asked;
    const until = Math.min(now + WAIT_MS, turn.at + SOURCE_TIMEOUT_MS + 1000);
    while (Date.now() < until) {
      await sleep(WAIT_STEP_MS);
      if (!turn.own) await lastGood(spec, origin, Date.now(), look);
      if (mine.kept && mine.kept.asked > had) return found("kept", mine.kept.text);
      const mark = turn.own ? mine.tried : await readMark(spec, origin);
      if (mark && mark.failed && mark.at >= turn.at) {
        if (!turn.own && mine.tried && mine.tried.at <= mark.at) mine.tried = mark;
        break; // it failed: nothing to wait for
      }
    }
  }
  kept = mine.kept !== null && Date.now() - mine.kept.asked < spec.keepMs ? mine.kept : null;
  return kept !== null ? found("old", kept.text) : found("none", null);
}

// --- the handler -------------------------------------------------------------------------

const site = {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const spec = Object.hasOwn(LIVE, url.pathname) ? LIVE[url.pathname] : null;
    // Not one of the two files: the site's static files answer, as if this script were not there
    if (spec === null) return env.ASSETS.fetch(request);
    const head = request.method === "HEAD";
    if (request.method !== "GET" && !head) {
      return new Response("Only GET and HEAD are answered here.\n", { status: 405, headers: { Allow: "GET, HEAD", "Cache-Control": "no-store" } });
    }
    // The whole answer is handed to the host before the first wait, not only the asking: the host may stop
    // what a request does once its visitor has gone, and a request stopped between writing its mark and
    // asking would leave a mark that nobody carries out. Handed over, it is finished and kept either way
    const work = answer(spec, url.origin);
    if (ctx && typeof ctx.waitUntil === "function") ctx.waitUntil(work.catch(() => {}));
    const found = await work;
    const headers = {
      "Content-Type": "application/json; charset=utf-8",
      // Nothing between here and the page keeps a copy: the page asks anew every time (cache: "no-cache")
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      "X-Live-Answer": found.how,
      "X-Live-Cache": found.cache,
    };
    if (found.text === null) {
      // The pages take any status that is not 2xx as "no file"
      headers["Retry-After"] = String(spec.freshMs / 1000);
      return new Response(head ? null : '{"error":"unavailable"}\n', { status: 503, headers });
    }
    return new Response(head ? null : found.text, { status: 200, headers });
  },
};

export default site;
