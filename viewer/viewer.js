// Pixel Media viewer: the map page. A port of the Pixel Philly viewer
// (Stephen Stirling, MIT licence).
//
// Finds the map to show (mapfile.js: output/<area>/tiles/<version>/map.json,
// written by scripts/16_build_tiles.py) and loads its Deep Zoom pyramid into
// OpenSeadragon. Pixel art is drawn crisp (no smoothing) at 1:1 and closer,
// and smooth when zoomed out, as tiny.london does. The view is kept in the URL
// hash so links can be shared. Address search (geocode.js) drops a pin through
// the lon/lat -> pixel fit in map.json (projection.js).
//
// What the page requests: its own files and the map's files, all by relative
// path on the page's own origin, and nothing else, until a search is
// submitted. A search sends the typed text to one geocoder (geocode.js).
// There are no analytics, cookies or storage. The live layers (vehicles and
// weather, at the end of this file) read files from the same origin too:
// whatever asks SEPTA or the weather service runs on the server's side,
// never in this page (on a site, a small function of the site that
// scripts/45_build_site.py puts there; on a machine where the pages are
// tried out, scripts/38_live_feed.py).
//
// With no #x/y/z link, the map opens on State Street (START_VIEW), so the
// screen is filled with map detail rather than the edges of the data; the home
// button shows the whole map.

import * as mapfile from "./mapfile.js";
import { buildStamp, DEFAULT_AREA, fitOk, loadMap, mapNote, mapQuery, ORIGIN_CREDIT } from "./mapfile.js";
import { boundaryRings, inBounds, lonLatToPx, pointInRings } from "./projection.js";
import { geocode, GEOCODER, PROVIDERS } from "./geocode.js";
import { addInertia } from "./inertia.js";

// The live layers: SEPTA's vehicles (transit.js) and the weather (weather.js).
// Each is a module of its own with its style rules (live.css), fetched only
// where the layer is on; a page without them asks for none of it.
//
// Vehicles need files built for the cut being shown: its building masks
// (output/media/overlays/<version>/, scripts/36_build_occlusion.py) beside the
// route shapes and sprites (output/media/transit/, scripts 35 and 37). The page
// cannot find out by asking whether a cut has them: a request for a file that
// is not there is a failed request, and a cut without the files must show the
// map as before, with nothing failed and nothing said. So the cuts that have
// them are named here, by the version their map.json gives. trees: whether a
// tree mask was built for the cut too (overlays/<version>/trees/, none yet).
// A Map, not an object: a map.json is a file, and a version called
// "constructor" must find nothing.
const TRANSIT_CUTS = new Map([["t2-inside", { trees: false }], ["t3-style", { trees: false }], ["t4-tracks", { trees: false }], ["v1", { trees: false }]]);
// The weather is the same over every cut of this map, and has no file per
// cut: it is on for all of them, and reads one file that is there while the
// feed runs (a missing one draws nothing: weather.js).
// Both layers are this town's: another area's map shows neither. Neither is in
// the offline copy. ?live=off and ?weather=off switch one off.
// Places (places.js): the town's public places answer a click, a tap, the
// search box and a link that names one. Its module, its style rules
// (places.css) and its one file (output/media/places/<version>/places.json)
// are asked for when a visitor first asks, and not before: a page nobody
// touches requests what it always did. The cuts that have a places file are
// named here, as the cuts with vehicle files are above, and for the same
// reason (mapfile.js PLACES_CUTS: the About page lists the same places).
// ?places=off switches it off. The list is read through the module, not
// imported by name: a browser may hold this file beside the mapfile.js of an
// earlier upload for a few minutes, which has no such list, and a name that a
// module does not export stops every script of the page.
const PLACES_CUTS = mapfile.PLACES_CUTS ?? new Set();
// A text that begins with a number (a house number) or ends in a street word
// is an address, or a street, and never a place: places.js findPlaces holds
// the same two rules (tests hold the two files to each other). Such a search
// is sent on at once and never waits for the places' files.
const STREET_WORDS = new Set(["street", "st", "avenue", "ave", "av", "road", "rd", "lane", "ln", "place", "pl", "drive", "dr",
  "pike", "circle", "cir", "way", "boulevard", "blvd", "highway", "hwy", "alley", "terrace"]);
const addressLike = (text) => {
  const w = String(text).toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f'\u2019]/g, "")
    .replace(/[^a-z0-9]+/g, " ").trim().split(" ").filter(Boolean);
  return w.length > 0 && (/^\d+$/.test(w[0]) || (w.length > 1 && STREET_WORDS.has(w[w.length - 1])));
};
const PLACES_RETRY_MS = 30000;   // after the places' files would not come, they are asked for again this much later at the earliest
const TRANSIT_CREDIT = "Live vehicles: positions and routes from SEPTA.";
const WEATHER_CREDIT = "Weather: National Weather Service, as reported at Philadelphia International Airport.";
// Below this width the temperature badge has no room top right, clear of the
// bar (760 px wide, plus the badge's own 133 px with a three-digit reading),
// and goes into the bar's title row
const BADGE_IN_BAR = "(max-width: 920px)";

// State Street at Olive Street, the middle of the borough's main street, one
// block from the county courthouse (-75.3917, 39.9197). 2 map px per screen
// px: about 800 m of the borough across a laptop screen. dy lifts the view
// (map px); 0 here, the buildings are low.
const START_VIEW = { lon: -75.39104, lat: 39.91815, dy: 0, z: 0.5 };

// "Zoomed out" is a zoom clearly below 1: below it by more than this. A zoom
// that is meant to be exactly 1 comes back from OpenSeadragon a hair short of
// it in many windows: a link's z=1.000, and a search, which goes to 1, read
// 0.9999999999999999 wherever the window's width w makes
// (w / W) * (1 / (w / W)) fall below 1 in floating point (W: the map's
// width). On this map of 8,192 px that is 233 of the widths 320 to 2,560,
// among them 412, 428 and 834: phones and tablets. A bare "z < 1" smoothed
// the map there at exactly 1:1, and on a screen with more than one device
// pixel per px the pixel art was drawn blurred until the visitor zoomed.
// 1e-6 is far above that error (about 1e-16) and far below any step a
// visitor zooms by: at 1 - 1e-6 the whole map is under 0.01 px smaller than
// at 1. transit.js holds the same number for the vehicles and their mask.
const ZOOM_SLACK = 1e-6;

// The offline copy (scripts/27_offline_copy.py) sets <html data-offline="1">:
// no request may leave the machine, so address search is off there
const offline = document.documentElement.dataset.offline === "1";
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const status = document.getElementById("status");
const form = document.getElementById("search");
const input = document.getElementById("q");

loadMap().then((found) => {
  if (found) return show(found);
  // Nothing built here yet: say so instead of showing an empty page. How to
  // build one is said only where the page is being tried out on one's own
  // machine; a visitor to a published site is not shown the project's paths.
  status.textContent = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)
    ? "No map has been built here yet. scripts/16_build_tiles.py makes one (output/media/tiles/<version>/)."
    : "No map has been published here yet.";
  document.getElementById("credits").textContent = ORIGIN_CREDIT;
  for (const el of document.querySelectorAll(".controls button, #search button, #q")) el.disabled = true;
});

async function show(found) {
  const { meta, base, dzi, missing } = found;
  const fit = fitOk(meta.fit) ? meta.fit : null;
  const rings = boundaryRings(meta);
  // Which live layers this page shows (TRANSIT_CUTS above): decided here, from
  // what is already known, so that the credits can name their sources
  const params = new URLSearchParams(location.search);
  const ours = found.area === DEFAULT_AREA && !offline;
  const cut = ours && fit && params.get("live") !== "off" && typeof meta.version === "string"
    ? TRANSIT_CUTS.get(meta.version) ?? null : null;
  const weatherOn = ours && params.get("weather") !== "off";
  const placesOn = ours && !!fit && params.get("places") !== "off" && PLACES_CUTS.has(meta.version);
  // The page's own words for its search field speak of places (index.html).
  // Where this page has none (another cut or area, the offline copy,
  // ?places=off, or a file of places that would not come), the field speaks
  // of addresses only, as it did before, and is a plain search field.
  const fieldWords = { hint: input.placeholder, label: document.querySelector('label[for="q"]').textContent };
  const fieldSays = (withPlaces) => {
    input.placeholder = withPlaces ? fieldWords.hint : "Address, e.g. 201 W Front St";
    document.querySelector('label[for="q"]').textContent = withPlaces ? fieldWords.label : "Search an address in Media";
    if (withPlaces) {
      // What a search does has changed, and so has what the field says of it. It says what it is before any
      // of it is loaded: a box with a list (places.js fills the list)
      input.title = `A place’s name is answered on this page and nothing is sent. An address is sent to ${PROVIDERS[GEOCODER].name} when you press Go.`;
      for (const [name, value] of [["role", "combobox"], ["aria-autocomplete", "list"]]) input.setAttribute(name, value);
      if (!input.hasAttribute("aria-expanded")) input.setAttribute("aria-expanded", "false");
    } else {
      input.removeAttribute("title");
      for (const name of ["role", "aria-autocomplete", "aria-expanded", "aria-controls", "aria-activedescendant"]) input.removeAttribute(name);
    }
  };
  fieldSays(placesOn);

  // --- what this map is -------------------------------------------------------
  // map.json says whether the map is the finished drawing or a preview, in its
  // own words ("description"); the page repeats that, it doesn't decide it.
  const kind = meta.stage === "synthetic" ? "Test pattern" : meta.stage === "render" ? "3D render preview"
    : meta.preview === true ? "Preview" : null;
  if (kind) {
    const badge = document.getElementById("kind");
    badge.textContent = kind;
    if (typeof meta.description === "string") badge.title = meta.description;
    badge.hidden = false;
  }
  // The remark this cut was given (map.json "note"), beside the title. A
  // map.json is a file somebody wrote: its words go on the page as text,
  // never as markup. Written here and not by a script in the page itself, so
  // that the test that forbids markup-writing calls reads these lines.
  const note = mapNote(meta);
  if (note) {
    const badge = document.getElementById("note");
    badge.textContent = note;
    badge.hidden = false;
  }
  document.getElementById("credits-summary").textContent = kind ? `${kind} · credits`
    : meta.preview === false ? "AI-generated illustration · credits" : "Credits and sources";
  // Data credits are written into map.json by the tile builder (from the
  // download log, data/raw/MANIFEST.json). The line for the project this code
  // comes from is on every map, whatever its map.json says.
  // The live layers' sources are named after them: map.json's credits are
  // written with the tiles and know nothing of what is shown over them.
  const credits = typeof meta.credits === "string" ? meta.credits.trim() : "";
  document.getElementById("credits").textContent = [
    /pixel philly/i.test(credits) ? credits : `${credits || "This map's map.json lists no data credits."} ${ORIGIN_CREDIT}`,
    ...(cut ? [TRANSIT_CREDIT] : []), ...(weatherOn ? [WEATHER_CREDIT] : [])].join(" ");
  document.getElementById("about-link").href = `about.html${mapQuery(found)}`;
  if (typeof meta.label === "string" && meta.label) document.title = `Pixel Media: ${meta.label}`;
  // The note does not repeat what the address asked for: ?area= and ?v= are
  // anybody's text, and a link must not be able to put words on this page
  if (missing) status.textContent = `That map version isn't available here, so this is ${meta.label || "the current map"}.`;

  // --- the map ------------------------------------------------------------------
  const mapEl = document.getElementById("map");
  if (/^#[0-9a-f]{6}$/i.test(meta.background ?? "")) mapEl.style.background = meta.background;

  // OpenSeadragon passes the .dzi address's query on to every tile address
  const stamp = buildStamp(meta);
  const viewer = OpenSeadragon({
    element: mapEl,
    tileSources: base + dzi + (stamp ? `?b=${stamp}` : ""),
    showNavigationControl: false, // our own accessible buttons below
    imageLoaderLimit: 16,
    // A tile whose request fails in passing (a busy local server, a weak
    // connection) is asked for again. Left at OpenSeadragon's 0, a tile that
    // fails once is given up for good, and that patch of the map stays
    // blurred, drawn from the level below, until the page is reloaded.
    tileRetryMax: 3,
    tileRetryDelay: 1000,
    maxZoomPixelRatio: 4, // up to 4 screen px per map px: pixel art stays readable
    visibilityRatio: 0.5,
    constrainDuringPan: true,
    animationTime: reduceMotion ? 0 : 0.8,
    springStiffness: reduceMotion ? 100 : 6.5,
    imageSmoothingEnabled: false,
    // Where OpenSeadragon draws on its 2D canvas and does not take the device
    // for an iPhone or iPad (a touch device that names itself a Mac, as an
    // iPad's browser does; any browser without WebGL), it draws through a
    // second canvas above zoom 1.1, made so that the seams between enlarged,
    // smoothed tiles do not show. This page never smooths an enlarged map,
    // and that canvas has a smoothing setting of its own, which
    // updateSmoothing below does not reach: it keeps what the rule said when
    // the canvas was made or the window last changed size. After one step
    // from a zoom below 1 to one above 1.1 (reduced motion: a pasted link,
    // the zoom-in button twice), or, once that canvas was there, after a
    // tablet was turned while zoomed out, the map was drawn blurred at every
    // zoom above 1.1 from then on. Infinity: that canvas is never used here,
    // and the rule below is all that decides the map's smoothing.
    smoothTileEdgesMinZoom: Infinity,
    gestureSettingsMouse: { clickToZoom: false },
    // ... and a pen's tap is a click like a mouse's (the library's own rule for pens zooms the map on a tap)
    gestureSettingsPen: { clickToZoom: false },
    // Inertia is our own (inertia.js): OpenSeadragon's touch flick can glide
    // backward after a pause, so it's off
    gestureSettingsTouch: { flickEnabled: false },
  });
  // A quick drag keeps gliding after release, for mouse, pen and touch (inertia.js)
  addInertia(viewer, { reduceMotion });
  // The canvas takes the keyboard, so it says what it is and what the keys do
  viewer.canvas.setAttribute("role", "application");
  const named = typeof meta.label === "string" && meta.label ? meta.label : "Media Borough, Pennsylvania";
  viewer.canvas.setAttribute("aria-label", `Map of ${named}. Arrow keys or dragging pan; plus and minus, or the buttons, zoom.`);
  // OpenSeadragon answers to more keys than those. Four are taken from it:
  // f mirrors the map and r turns it a quarter turn (R the other way), and
  // nothing on this page turns it back or says how; j and k page through a
  // sequence of images, and with the one map shown here k closes it for good
  // ("The map's tiles could not be loaded."). A visitor who typed while the
  // map had the keyboard did that to the town. The library has no setting
  // that takes single keys from it, and it knows these by keyCode (by
  // charCode where an event has no keyCode), so that is what is read here:
  // by event.key the two would disagree on a keyboard whose F key types
  // another letter. Left as they were: the arrows and W A S D (pan; up and
  // down with Shift zoom), + and - (zoom) and 0 (the whole map).
  viewer.addHandler("canvas-key", (e) => {
    const key = e.originalEvent.keyCode || e.originalEvent.charCode;
    if ([70, 74, 75, 82].includes(key)) e.preventDefaultAction = true;
  });
  viewer.addHandler("open-failed", () => {
    status.textContent = "The map's tiles could not be loaded.";
  });
  // The other half of tileRetryMax above. OpenSeadragon 6.1.1 loads a retried
  // tile but goes on drawing the tiles it chose while that one was missing,
  // until the view next moves (seen Nov. 24, 2026: every full-size tile made
  // to fail once, then loaded, and the screen stayed blurred). So when a tile
  // that had failed is ready after all, the tiles to draw are worked out again.
  const failedOnce = new WeakSet();
  viewer.addHandler("tile-load-failed", (e) => {
    if (e.tile) failedOnce.add(e.tile);
  });
  viewer.addHandler("tile-loaded", (e) => {
    if (!e.tile || !failedOnce.has(e.tile)) return;
    failedOnce.delete(e.tile);
    Promise.resolve(e.promise).then(() => {
      viewer.world.update(true);
      viewer.forceRedraw();
    });
  });

  // Crisp pixels at 1:1 and closer; smooth when zoomed out so the shrunken
  // pixel art doesn't shimmer.
  // Image <-> viewport conversions go through the (only) image layer.
  const base0 = () => viewer.world.getItemAt(0);

  function updateSmoothing() {
    if (!base0()) return;
    const z = base0().viewportToImageZoom(viewer.viewport.getZoom(true));
    // Clearly below 1, not a hair below it: exactly 1:1 stays crisp in every window (ZOOM_SLACK)
    viewer.drawer.setImageSmoothingEnabled(z < 1 - ZOOM_SLACK);
  }
  viewer.addHandler("animation", updateSmoothing);
  viewer.addHandler("animation-finish", updateSmoothing);

  // --- deep links: #x=<image px>&y=<image px>&z=<image zoom> -------------------
  // Links are in map pixels, so they stay valid for a map version, and for
  // later versions cut on the same lattice. A link that isn't three sane
  // numbers is ignored and the map opens at its start view.
  function readHash(hash = location.hash) {
    const h = new URLSearchParams(hash.slice(1));
    const x = parseFloat(h.get("x")), y = parseFloat(h.get("y")), z = parseFloat(h.get("z"));
    if (!(Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z))) return null;
    const size = base0()?.getContentSize();
    if (!size || z <= 0 || z > 64) return null;
    // Anywhere on the image, or a little off it (a view centered near an edge)
    if (x < -size.x || x > 2 * size.x || y < -size.y || y > 2 * size.y) return null;
    return { x, y, z };
  }
  function goTo({ x, y, z }, immediately = false) {
    const vp = viewer.viewport;
    vp.zoomTo(base0().imageToViewportZoom(z), null, immediately);
    vp.panTo(base0().imageToViewportCoordinates(x, y), immediately);
    // A link may ask for a zoom far beyond the page's limits (z up to 64, or
    // 0.001) or for a place off the picture: it showed one flat colour, or no
    // map at all. It is taken to the nearest view the page allows, as the
    // wheel and a drag are held to it. A view inside the limits is not
    // touched and opens exactly as asked.
    vp.applyConstraints(immediately);
  }
  function startView() {
    if (!fit || !inBounds(fit, START_VIEW.lon, START_VIEW.lat)) return null;
    const [x, y] = lonLatToPx(fit, START_VIEW.lon, START_VIEW.lat);
    return { x, y: y + START_VIEW.dy, z: START_VIEW.z };
  }
  // A link may name a place too: &p=<its short name> after the view, or #p=<its
  // short name> alone. Lower-case letters, digits and hyphens, nothing else: a
  // link cannot put words on the page. placeNamed is the place the address
  // names: what the link said until places.js has answered, then the place
  // that is chosen. wakePlaces asks for places.js (below; null where places
  // are off).
  const placeIn = (hash) => {
    const p = new URLSearchParams(hash.slice(1)).get("p") ?? "";
    return placesOn && /^[a-z0-9][a-z0-9-]{0,79}$/.test(p) ? p : null;
  };
  let placeNamed = placeIn(location.hash), places = null, wakePlaces = null;
  // hasView: the link gave a view of its own. The place is chosen there if it
  // is in sight; else, and without a view, the map goes to the place. A name
  // that no place has is dropped from the address.
  const openPlace = (id, how) => wakePlaces().then((pl) => pl.open(id, how)).catch(() => false).then((ok) => {
    if (ok || placeNamed !== id) return;
    placeNamed = null;
    writeHash();
  });
  viewer.addHandler("open", () => {
    const linked = readHash(), start = linked || startView();
    if (start) goTo(start, true);
    updateSmoothing();
    if (placeNamed) openPlace(placeNamed, { hasView: !!linked, immediately: true });
  });
  function writeHash() {
    const vp = viewer.viewport;
    if (!base0()) return;
    const c = base0().viewportToImageCoordinates(vp.getCenter());
    const z = base0().viewportToImageZoom(vp.getZoom());
    try {
      history.replaceState(null, "", `#x=${Math.round(c.x)}&y=${Math.round(c.y)}&z=${z.toFixed(3)}${placeNamed ? `&p=${placeNamed}` : ""}`);
    } catch { /* a page that may not rewrite its address still works */ }
  }
  viewer.addHandler("animation-finish", writeHash);
  // A link pasted into a tab that already shows the map changes only the hash
  // (replaceState above doesn't fire this). The link is read from the event,
  // not from the address: when an animation ends between the paste and this
  // handler, the handler above has already written the view on screen back
  // into the address, and the pasted link would be lost.
  addEventListener("hashchange", (ev) => {
    let hash = location.hash;
    try {
      hash = new URL(ev.newURL).hash;
    } catch { /* an event without an address: the page's own will do */ }
    const to = base0() && readHash(hash);
    // The pasted link's place, once the view below is on its way; a link that
    // names none lets go of the one chosen
    const named = base0() ? placeIn(hash) : null;
    if (named) openPlace(named, { hasView: !!to });
    else places?.close();
    if (!to) return;
    goTo(to, reduceMotion);
    // The address says where the link has taken the view, not what was
    // pasted. Where the map moves, that is written once it has arrived
    // (above); but a link taken to a limit may end exactly where the view
    // already is, and then nothing moves and no animation ends.
    writeHash();
  });

  // --- controls -------------------------------------------------------------------
  // The buttons stop where the wheel and the keys stop: at the whole map, a
  // little smaller than the window, and at maxZoomPixelRatio. The library
  // keeps its limits only where it is asked to after a step, as its own
  // controls ask; unasked, + went on to one flat colour and - until the map
  // was gone.
  const zoomBy = (factor) => viewer.viewport.zoomBy(factor).applyConstraints();
  document.getElementById("zoom-in").onclick = () => zoomBy(1.6);
  document.getElementById("zoom-out").onclick = () => zoomBy(1 / 1.6);
  document.getElementById("home").onclick = () => viewer.viewport.goHome();

  // --- address search ---------------------------------------------------------------
  // Is this place on the map? Tested against the map's outline in map pixels
  // (map.json "boundary": for Media, the borough line), not against a box. A
  // map.json without an outline falls back to the image's own rectangle.
  function onMap(lon, lat) {
    if (!inBounds(fit, lon, lat)) return false; // far outside, where the fit means nothing
    const [x, y] = lonLatToPx(fit, lon, lat);
    if (rings) return pointInRings(rings, x, y);
    const size = base0()?.getContentSize();
    return !size || (x >= 0 && y >= 0 && x <= size.x && y <= size.y);
  }

  let pin = null;
  function clearPin() {
    if (pin) viewer.removeOverlay(pin);
    pin = null;
  }
  // The pin's point is the element's own position (its drawn shape hangs above
  // that point, viewer.css), and it sits on map pixel (x, y)
  function dropPin(x, y) {
    clearPin();
    pin = document.createElement("div");
    pin.className = "pin";
    pin.setAttribute("aria-hidden", "true");
    pin.dataset.x = x.toFixed(2);
    pin.dataset.y = y.toFixed(2);
    viewer.addOverlay({ element: pin, location: base0().imageToViewportCoordinates(x, y),
                        placement: OpenSeadragon.Placement.TOP_LEFT });
  }

  if (offline) input.title = "Address search is off in this offline copy.";
  else if (!fit) input.title = "Address search isn't available for this map.";
  else input.title = `Your search is sent to ${PROVIDERS[GEOCODER].name} when you press Go.`;

  let searches = 0;
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const q = input.value.trim();
    const mine = ++searches; // a newer search replaces an unanswered one
    if (!q) { places?.close(); clearPin(); status.textContent = ""; return; }
    // A text that names a place is answered on the page, and nothing is sent
    // (places.js). Any other text is an address search, as ever, and lets go
    // of a chosen place.
    if (wakePlaces && !addressLike(q)) {
      if (!places) status.textContent = "Searching…";      // the places' files are still on their way
      const pl = await wakePlaces().catch(() => null);
      if (mine !== searches) return;
      if (pl?.submit(q)) return;
      pl?.close();
    } else if (places) {                                   // an address: sent on at once, and a chosen place is let go
      places.submit(q);
      places.close();
    }
    if (offline) {
      status.textContent = "Address search needs the internet; it is off in this offline copy.";
      return;
    }
    if (!fit || !base0()) {
      status.textContent = "Address search isn't available for this map.";
      return;
    }
    status.textContent = "Searching…";
    try {
      const hit = await geocode(q, { inside: onMap, bounds: fit.bounds_wgs84 });
      if (mine !== searches) return;
      if (!hit) {
        status.textContent = `No address matched “${q.slice(0, 80)}”. Try a street address or an intersection, such as 201 W Front St.`;
        return;
      }
      if (!onMap(hit.lon, hit.lat)) {
        status.textContent = `${hit.label} is outside this map.`;
        return;
      }
      const [x, y] = lonLatToPx(fit, hit.lon, hit.lat);
      goTo({ x, y, z: 1 }, reduceMotion);
      dropPin(x, y);
      // Why "approximate": geocode.js and the about page (a Census answer is a
      // spot along the block, not the building)
      status.textContent = hit.approximate ? `${hit.label}: approximate location, at street level.`
        : `${hit.label} (the pin is at street level).`;
    } catch {
      if (mine === searches) status.textContent = "Search is unavailable right now.";
    }
  });

  // --- places (see PLACES_CUTS above) ------------------------------------------------------
  if (placesOn) {
    let waking = null;
    const loadPlaces = async () => {
      let css = document.querySelector('link[href="places.css"]');
      const styled = css ? Promise.resolve() : new Promise((done) => {
        css = document.createElement("link");
        css.rel = "stylesheet";
        css.href = "places.css";
        css.onload = css.onerror = done;
        document.head.append(css);
      });
      const { createPlaces } = await import("./places.js");
      const made = await createPlaces(viewer, {
        url: `../output/${found.area}/places/${encodeURIComponent(meta.version)}/places.json`, input, form, status,
        sendsTo: PROVIDERS[GEOCODER].name, reduceMotion, goTo,
        // A place drops no pin: choosing one takes a search's pin away, and
        // with it an answer that is still on its way (not yet for a tap that
        // may still become a double tap: final)
        onChange: (id, final = true) => {
          placeNamed = id;
          if (id) searches++;
          if (id && final) clearPin();
          writeHash();
        },
      });
      // (the rules are waited for, so that a card is never shown bare; not for ever, a search may be waiting)
      await Promise.race([styled, new Promise((done) => setTimeout(done, 1500))]);
      return (places = made);
    };
    // One load, shared by whoever asks. Where the files would not come (or are not this map's), the page has no
    // places for now: the field says so, a name typed meanwhile is an address search as it was before there
    // were places, and a later click or search asks for the files again.
    wakePlaces = () => {
      if (!waking) {
        waking = loadPlaces();
        waking.then(() => fieldSays(true), () => {
          fieldSays(false);
          setTimeout(() => { waking = null; }, PLACES_RETRY_MS);
        });
      }
      return waking;
    };
    // The first contact with the map: a mouse that moves over it, or a finger
    // (or a button) that comes down on it. Where the mouse is by the time
    // places.js has come is handed over: over a place the pointer is a hand
    // then, without a second move.
    let mouse = null;
    const follow = (ev) => { if (ev.pointerType === "mouse") mouse = ev.type === "pointermove" ? ev : null; };
    const onContact = (ev) => {
      if (ev.type === "pointermove" && ev.pointerType !== "mouse") return;
      viewer.container.removeEventListener("pointermove", onContact);
      viewer.container.removeEventListener("pointerdown", onContact);
      follow(ev);
      for (const type of ["pointermove", "pointerleave"]) viewer.container.addEventListener(type, follow, { passive: true });
      const done = () => { for (const type of ["pointermove", "pointerleave"]) viewer.container.removeEventListener(type, follow); };
      // (a load that failed is nobody's error here; an error inside places.js is, and is not caught)
      wakePlaces().then((pl) => { done(); if (mouse) pl.mouseAt(mouse); }, done);
    };
    viewer.container.addEventListener("pointermove", onContact, { passive: true });
    viewer.container.addEventListener("pointerdown", onContact, { passive: true });
    // The first letter typed into the search box, or the Down arrow there:
    // the list of places opens (places.js has its own listeners from then on)
    const onAsk = (ev) => {
      if (ev.type === "keydown" && ev.key !== "ArrowDown") return;
      input.removeEventListener("input", onAsk);
      input.removeEventListener("keydown", onAsk);
      wakePlaces().then((pl) => pl.suggest(ev.type === "keydown"), () => {});
    };
    input.addEventListener("input", onAsk);
    input.addEventListener("keydown", onAsk);
    // What counts as a click on a place: a press that stayed where it began,
    // however long it was held. (The library calls only a press under 300 ms
    // "quick", which leaves out people who press slowly.) A drag and a pinch
    // are none. That is watched here, not in places.js, which is not loaded
    // yet when the first finger comes down.
    let press = null;
    viewer.addHandler("canvas-press", (e) => { press = { x: e.position.x, y: e.position.y, still: true }; });
    viewer.addHandler("canvas-drag", (e) => {
      if (press && Math.hypot(e.position.x - press.x, e.position.y - press.y) > 5) press.still = false;
    });
    viewer.addHandler("canvas-pinch", () => { if (press) press.still = false; });
    // Every such click is handed over once all handlers of the click have
    // run: the vehicles' handler (transit.js) is added after this one, and a
    // vehicle that answers comes first (places.js click)
    // (where on the map the click fell is worked out now: by the time places.js has come, the first time, the
    // map may have moved under that spot of the window)
    viewer.addHandler("canvas-click", (e) => {
      if (!press?.still) return;
      const at = viewer.world.getItemAt(0)?.viewerElementToImageCoordinates(e.position);
      if (at) wakePlaces().then((pl) => pl.click(e, at), () => {});
    });
  }

  // --- live layers (see TRANSIT_CUTS above) ---------------------------------------------
  if (cut || weatherOn) {
    // Their style rules come with them, and not before (live.css)
    const css = document.createElement("link");
    css.rel = "stylesheet";
    css.href = "live.css";
    document.head.append(css);
    // The feed's two files: beside the map, on the page's own origin (what
    // answers there is said at the top of this file)
    const feed = "../output/live/";
    const line = (id) => {
      const p = document.createElement("p");
      p.className = "status";
      p.id = id;
      p.setAttribute("aria-live", "polite");
      document.querySelector(".bar").append(p);
      return p;
    };
    if (cut) {
      const { createTransitLayer } = await import("./transit.js");
      const transit = createTransitLayer(viewer, {
        meta, base: `../output/${found.area}/`, liveUrl: `${feed}vehicles.json`, trees: cut.trees === true,
        status: line("transit-status"), reduceMotion,
      });
      if (viewer.isOpen()) transit.setOn(true);
      else viewer.addOnceHandler("open", () => transit.setOn(true));
    }
    if (weatherOn) {
      const { createWeatherLayer } = await import("./weather.js");
      // A kind of weather can be switched on by hand to see how it looks:
      // ?weather=snow|rain|mix|storm, with &intensity=light|heavy. Honoured only
      // where the page is being tried out on one's own machine: a link must not
      // be able to make a visitor's map rain. "storm" is rain with thunder.
      const asked = params.get("weather"), level = params.get("intensity");
      const force = ["localhost", "127.0.0.1"].includes(location.hostname) && ["snow", "rain", "mix", "storm"].includes(asked)
        ? { kind: asked === "storm" ? "rain" : asked, intensity: ["light", "heavy"].includes(level) ? level : "moderate",
            thunder: asked === "storm" }
        : null;
      // The temperature badge: top right on a wide window; in a narrow one it
      // would cover the end of the bar, so it goes into the bar's title row,
      // before the cut's note, which may wrap under the title (live.css)
      const badge = document.createElement("p");
      badge.className = "temp";
      badge.id = "temp";
      badge.hidden = true;
      const narrow = matchMedia(BADGE_IN_BAR);
      const seat = () => (narrow.matches ? document.getElementById("note").before(badge) : mapEl.before(badge));
      seat();
      narrow.addEventListener("change", seat);
      createWeatherLayer(viewer.container, {
        url: `${feed}weather.json`, status: line("weather-status"), reduceMotion, force, badge,
        // The sun rises and sets on the map's own place, not on the airport's
        place: fit ? { lat: fit.lat0, lon: fit.lon0 } : undefined,
      });
    }
  }
}
