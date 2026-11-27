// Live SEPTA vehicles on the map: the trolley on State Street (route D1, long
// known as Route 101), the buses that pass through the borough and Regional
// Rail trains at the station, from SEPTA's live feeds. From Pixel Philly,
// ported for Media: no elevated line, no timetable trains, no tunnels.
//
// Data flow, all of it files on the page's own origin:
// - output/live/vehicles.json: SEPTA's latest positions, kept by the server
//   (it asks SEPTA; this page never does). On a site, a small function of
//   the site answers this address and asks SEPTA when a page asks and its
//   last answer is more than 15 s old; on a machine where the pages are tried
//   out, scripts/38_live_feed.py writes the file every 15 s, or
//   scripts/38b_live_replay.py does with made-up vehicles, which the file
//   then says of itself ("made_up") and the status line repeats.
// - output/media/transit/<gtfs>/: route shapes in map px and the outline of
//   drawn ground (scripts/35_build_transit.py); sprites.png (37_vehicle_sprites.py).
// - output/media/overlays/<map version>/occlusion: building masks
//   (36_build_occlusion.py), by the version the cut's map.json gives.
//
// Drawing: one <canvas> over OpenSeadragon's, redrawn every animation frame
// while the layer is on. Vehicles appear from MIN_SCALE up, as sprites at the
// map's own scale, drawn on a scratch canvas and then erased wherever the
// building mask is white: a vehicle at street level under a building pixel is
// behind that building. A train is erased as well where the mask is blue: the
// drawn roadway of a bridge it passes under (occlusion.json "under"); a bus on
// that bridge is not (layersOf).
//
// Motion: on each update a vehicle is snapped onto its route's shape and
// glides there from where it is drawn, over the 15 s until the next update,
// so what you see runs about one update behind SEPTA's reports. A train or a
// trolley keeps to the track of its direction (transit_core.js snap). With reduced
// motion it stands where it was last reported and jumps on each update.
// Nothing is drawn outside drawn ground (the lattice cells that have a frame:
// the rail station lies outside the borough line and is in the picture).
//
// A vehicle the feed reports on a trolley's route with a bus's number is a bus that
// runs the line: it is drawn as a bus, on the shapes of the bus route that routes.json
// names in the trolley route's "bus" (routeOf). One record of odd make in the feed's
// file costs the page that record, and no vehicle beside it (apply).

import { lonLatToPx } from "./projection.js";
import {
  describe, extendBack, hiddenByTree, invert2, MAX_SNAP_PX, motionAt, numberedFrom, onRoute, planMove, pointInPolygon, positionOf,
  prepareShape, RAIL_SNAP_PX, snap, statusText, trackCars,
} from "./transit_core.js";

export const GTFS_RELEASE = "v202611010";
const POLL_MS = 15000;
const GLIDE_MS = 15000;
// Below this many screen px per map px nothing is drawn. The parent's 0.12
// kept its layer for those who zoom in on a city. This map is 8,192 px wide
// and holds one or two vehicles: at 0.1 they are drawn in every view a desktop
// window can show, the whole map included (0.125 in a window 1,024 px wide,
// 0.156 at 1,280), where a trolley is 5 to 8 screen px long; the opening view
// is 0.5. On a phone the whole map is under 0.05, a trolley there would be 2
// px, and nothing is drawn until one zooms in.
const MIN_SCALE = 0.1;
const HIT_PX = 14;
const MASK_CACHE = 400;
// Trees (overlays/<version>/trees, scripts/40_build_tree_mask.py) hide vehicles
// only zoomed in: below this a bus is a few px long and per-car work isn't worth it
const TREE_MIN_SCALE = 0.3;
const TREE_CACHE = 120; // full-resolution tiles, 256 KB each decoded
// Sprites and masks are drawn crisp at their own size and larger, and smoothed
// only where they are clearly smaller: smaller by more than this, the map's own
// rule and number (viewer.js ZOOM_SLACK). The scale a frame is drawn at is
// worked out from two screen positions. Where it is meant to be exactly 1 (a
// link's z=1.000, a search), or the 0.5 or 0.25 at which a level of the mask
// is pixel for pixel (the opening view is 0.5), it comes out a few parts in
// 10^16 off, to either side, by the window's width and where the view is.
// Compared bare, a trolley at 1:1 was smoothed in one view and crisp in the
// next, and at 0.5 the mask was the full-size level shrunk, not the half-size one.
const ZOOM_SLACK = 1e-6;

// base: the area's folder ("../output/media/"). trees: whether a tree mask
// was built for this cut; the page asks for none unless told so (viewer.js).
export function createTransitLayer(viewer, { meta, base, liveUrl, button = null, status, reduceMotion, trees: withTrees = false }) {
  const staticBase = `${base}transit/${GTFS_RELEASE}/`;
  const overlayBase = `${base}overlays/${encodeURIComponent(meta.version)}/`;
  const canvas = document.createElement("canvas");
  canvas.className = "transit-layer";
  canvas.setAttribute("aria-hidden", "true");
  viewer.container.appendChild(canvas);
  const scratch = document.createElement("canvas");
  const tip = document.createElement("div");
  tip.className = "transit-tip";
  tip.setAttribute("role", "status");
  tip.hidden = true;
  viewer.container.appendChild(tip);

  let on = false, timer = null, raf = 0;
  let index = null, sprites = null, sheet = null, occlusion = null;
  let inv = null; // map px -> ground meters (vehicles are laid out in meters; see transit_core.js)
  const shapes = new Map();       // route id -> [prepared shapes] (or a pending Promise)
  const vehicles = new Map();     // "tv:1234" -> state
  const masks = new Map();        // "level/x_y" -> canvas (alpha = building) or "loading"/"missing"
  let trees = null;               // trees.json, or null when there is no tree mask
  const treeTiles = new Map();    // "x_y" -> Uint8Array (trunk distance per px) or "loading"/"missing"
  const cut = document.createElement("canvas"); // one car at a time, with tree pixels erased
  let lastFetched = 0, lastError = null, madeUp = false, drawn = [];

  const tiled = () => viewer.world.getItemAt(0);

  // --- static data ---------------------------------------------------------------
  // A site sends the route files to be kept for an hour and the mask tiles for a day, under names that do
  // not change when the files do. So routes.json and occlusion.json are asked of the server every time (cache
  // "no-cache", as the live file is: where nothing changed the answer is a 304 without a body), and each
  // carries a stamp of the files it stands for, of their own bytes (scripts/35_build_transit.py,
  // 36_build_occlusion.py). A route's shapes and a mask tile are asked for with that stamp in the address: a
  // browser that holds an earlier build's files asks for the new ones the first time it reads the new
  // descriptions. Two things the stamps do not give (scripts/45_build_site.py, THE STAMPS, says more):
  // - these scripts are kept for 5 minutes and the descriptions are asked every time, so a browser that was
  //   on the site in the last 5 minutes draws an upload's NEW route files and mask tiles with the scripts
  //   of the upload BEFORE, until it asks for the scripts again: an upload's files must be readable by the
  //   scripts of the upload before it;
  // - a page that is open while an upload lands asks for what it has not shown yet under the stamp it
  //   holds and is given the new file, which it draws beside the old ones and which its browser keeps
  //   under the OLD stamp (a mask tile for a day, a route file for an hour). After a rollback to the very
  //   build before, such a browser may draw single files of the withdrawn upload for that long.
  // A description without a stamp (built before there were stamps), or with one that is no plain word, is
  // used as ever: plain addresses.
  const stamped = (d) => (typeof d?.stamp === "string" && /^[\w.-]{1,64}$/.test(d.stamp) ? `?v=${d.stamp}` : "");
  async function loadStatic() {
    const get = async (url, how) => { const r = await fetch(url, how); if (!r.ok) throw new Error(url); return r.json(); };
    const fresh = { cache: "no-cache" };
    [index, sprites, occlusion] = await Promise.all([
      get(staticBase + "routes.json", fresh), get(`${base}transit/sprites.json`), get(overlayBase + "occlusion.json", fresh)]);
    inv = invert2(sprites.ground_to_px);
    // Optional: without it vehicles are simply drawn over trees
    trees = withTrees ? await fetch(overlayBase + "trees/trees.json").then((r) => (r.ok ? r.json() : null)).catch(() => null) : null;
    if (trees) trees.have = new Set(trees.tiles);
    sheet = new Image();
    sheet.src = `${base}transit/sprites.png`;
    await sheet.decode();
    // Every Regional Rail line: a train may be on any line's track
    await Promise.all([...new Set(Object.values(index.rail_lines))].map(routeShapes));
    // Shapes that start mid-network get the track that leads into them, so a
    // train at the start keeps its trailing cars (transit_core.js extendBack)
    const rail = railShapes();
    for (const s of rail) extendBack(s, rail, inv);
  }
  // Drawn ground: the lattice cells that have a frame, as one outline in map
  // px (routes.json "city"; the key is the parent's, where it was the city
  // line). Past it the map is bare background, and nothing is drawn there.
  const onGround = (x, y) => pointInPolygon(index.city, x, y);
  const railShapes = () => [...new Set(Object.values(index.rail_lines))].flatMap((r) => shapesNow(r) || []);

  function routeShapes(rid) {
    const have = shapes.get(rid);
    if (Array.isArray(have)) return Promise.resolve(have);
    if (have) return have;
    // A bus route's shapes are told the outline of drawn ground: where one begins or ends inside it, a bus
    // that stands there is drawn at its place (transit_core.js trackCars)
    const ground = routeInfo(rid)?.kind === "bus" ? { ground: index.city } : null;
    const p = fetch(`${staticBase}routes/${encodeURIComponent(rid)}.json${stamped(index)}`)
      .then((r) => (r.ok ? r.json() : { shapes: [] }))
      .then((d) => { const list = d.shapes.map((sh) => Object.assign(prepareShape(sh, inv), ground)); shapes.set(rid, list); return list; })
      .catch(() => { shapes.set(rid, []); return []; });
    shapes.set(rid, p);
    return p;
  }
  const shapesNow = (rid) => (Array.isArray(shapes.get(rid)) ? shapes.get(rid) : null);

  // --- live updates ------------------------------------------------------------------
  async function poll() {
    try {
      const r = await fetch(liveUrl, { cache: "no-cache" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      if (!Number.isFinite(data?.fetched) || !Array.isArray(data.vehicles)) throw new Error("not a feed file");
      lastError = null;
      if (data.fetched !== lastFetched) {
        // Load the shapes of every route in this update first (a few KB in
        // all, once), so vehicles are on their routes from their first frame
        const rids = new Set(data.vehicles.filter(Array.isArray).map(([src, route, id]) => routeOf(src, route, id)));
        await Promise.all([...rids].filter((r) => r && routeInfo(r) && !shapesNow(r)).map(routeShapes));
        apply(data);
      }
    } catch (err) {
      lastError = err;
    }
    updateStatus();
  }

  // The feed's route and line names are looked up in routes.json as names
  // only: one that every object answers to ("constructor") is no route
  const routeInfo = (rid) => (typeof rid === "string" && Object.hasOwn(index.routes, rid) ? index.routes[rid] : undefined);
  const railLine = (name) => (typeof name === "string" && Object.hasOwn(index.rail_lines, name) ? index.rail_lines[name] : undefined);
  // The route a record is drawn by: a train's line, a bus's or a trolley's route as the feed names it. But a
  // BUS that runs a trolley's route is reported under the trolley's name (Nov. 27, 2026: the trolleys turned
  // back 4 km east of the map and bus no. 3684 came in as "D1"; the page drew a trolley, on the rails where
  // the street is the same and across the blocks where the bus left it). routes.json says of such a trolley
  // route from which number on a vehicle is a bus and which bus route it runs (its "bus": {route, from},
  // scripts/35_build_transit.py; the number: transit_core.js numberedFrom). That bus is drawn by the bus
  // route: its file, its kind, so the bus's sprite and a bus's rules, and a tap says a bus of the route the
  // feed names. Where the file says no such thing (an older one, a map without such a route), or names
  // what is no bus route of its own, every vehicle is its feed's route's, as ever. A bus route whose file
  // cannot be read or holds no shape leaves the bus a bus: at its reported place, facing its heading, as a
  // bus of any route without shapes is; it is not laid on the trolley's rails by a trolley's rules.
  const routeOf = (src, route, id) => {
    if (src === "rr") return railLine(route);
    const info = routeInfo(route), bus = info?.kind === "trolley" ? info.bus : null;
    return bus && routeInfo(bus.route)?.kind === "bus" && numberedFrom(id, bus.from) ? bus.route : route;
  };

  function apply(data) {
    lastFetched = data.fetched;
    // Only the replay's file says this of itself (scripts/38b_live_replay.py)
    madeUp = data.made_up === true;
    const now = performance.now();
    const seen = new Set();
    for (const record of data.vehicles) {
      if (!Array.isArray(record)) continue;
      // ONE record of odd make costs the page that record and no other. A record whose work throws is
      // passed over as if the file did not hold it: its vehicle is not drawn (one that was drawn is taken
      // off, as a vehicle that has left the file is) and the status line does not count it. Seen: the
      // object {"toString": 1} as src or as id (no text can be made of it for the vehicle's key) and as
      // cars (it cannot be compared with a number); each threw here, the page kept the error to itself and
      // every vehicle of that answer stood where the answer before had it. Whatever throws is passed
      // over, not only those three: a list of the fields to be asked by typeof would hold what was seen,
      // and the next one of odd make would again cost the whole answer.
      let key = null;
      try {
        const [src, route, id, lon, lat, heading, late, dest, ts, cars] = record;
        if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
        const rid = routeOf(src, route, id);
        const info = routeInfo(rid);
        const kind = src === "rr" ? "rail" : info?.kind === "trolley" ? "trolley" : "bus";
        const [x, y] = lonLatToPx(meta.fit, lon, lat);
        // The feed keeps the map's lon/lat box, which is wider than what is
        // drawn: a vehicle reported off drawn ground is not on this map
        if (!onGround(x, y)) continue;
        key = `${src}:${id}`;
        seen.add(key);
        let v = vehicles.get(key);
        const list = info ? shapesNow(rid) : null;
        // No new report: nothing to do, unless the route's shapes arrived since
        // and the vehicle can now be snapped onto its route in place
        if (v && v.ts === ts && v.lon === lon && v.lat === lat && (v.motion.end.shape || !list)) continue;
        if (info && !list) routeShapes(rid); // snapped from the next update on
        // Trains snap farther off the track and onto any line's track; a train is
        // drawn only on track, never on a straight line (transit_core.js planMove)
        const opts = kind === "rail" ? { maxPx: RAIL_SNAP_PX, others: railShapes(), track: true } : { maxPx: MAX_SNAP_PX };
        // A train or a trolley keeps to the track of its direction: what its report says (destination,
        // heading) and where it has moved, remembered in `way` (transit_core.js snap). A bus keeps to
        // none: its heading says which of its route's two directions it is first put on
        const way = kind === "bus" ? null : v?.way || {};
        if (way) Object.assign(opts, { way, dest, heading });
        else opts.heading = heading;
        const prevPos = v ? onRoute(motionAt(v.motion, (now - v.t0) / GLIDE_MS), v.motion, opts.maxPx) : null;
        const snapped = list ? snap(list, x, y, prevPos, opts) : null;
        // Off-route vehicles face SEPTA's GPS heading (a compass bearing) or keep their last one
        const bearing = Number.isFinite(heading) ? heading : prevPos?.bearing ?? 0;
        const target = positionOf(snapped, x, y, bearing);
        const fields = { kind, route, rid, id, lon, lat, ts, late: Number.isFinite(late) ? late : null, dest, line: route,
                         color: info?.color || "#555", cars: kind !== "rail" ? 1 : cars > 0 ? Math.min(cars, 8) : 4, way };
        if (!v) {
          v = { ...fields, motion: { kind: "jump", end: target }, t0: now };
          vehicles.set(key, v);
        } else {
          Object.assign(v, fields);
          v.motion = reduceMotion ? { kind: "jump", end: target } : planMove(prevPos, target, inv, opts);
          v.t0 = now;
        }
      } catch {
        if (key !== null) seen.delete(key);
      }
    }
    for (const key of vehicles.keys()) if (!seen.has(key)) vehicles.delete(key);
  }

  // The words are transit_core.js statusText's. Written only when they
  // change: the line is read out (aria-live), and it is asked for every 15 s.
  function updateStatus() {
    if (!on) return;
    // A train that is on no track is not drawn (frame), so it is not counted
    const count = [...vehicles.values()].filter((v) => v.kind !== "rail" || v.motion.end.shape).length;
    const text = statusText({ fetched: lastFetched, nowS: Date.now() / 1000, count, madeUp, failed: !!lastError });
    if (status.textContent !== text) status.textContent = text;
  }

  // --- drawing -------------------------------------------------------------------------
  function resize() {
    const dpr = window.devicePixelRatio || 1;
    const w = viewer.container.clientWidth, h = viewer.container.clientHeight;
    for (const c of [canvas, scratch]) {
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
    }
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    return { w, h, dpr };
  }

  function maskTile(level, x, y) {
    const key = `${level}/${x}_${y}`;
    const have = masks.get(key);
    if (have) return typeof have === "string" ? null : have;
    masks.set(key, "loading");
    const img = new Image();
    img.onload = () => {
      // White = building. Turn it into alpha so destination-out erases there only.
      const c = document.createElement("canvas");
      c.width = img.width; c.height = img.height;
      const g = c.getContext("2d", { willReadFrequently: true }); // read once on the CPU, no GPU readback
      g.drawImage(img, 0, 0);
      const d = g.getImageData(0, 0, c.width, c.height);
      // Blue without red = a deck over a path (see layersOf): a second picture, made for a tile that holds any
      let deck = null;
      for (let i = 0; i < d.data.length; i += 4) {
        if (d.data[i + 2] > 127 && d.data[i] < 128) { deck = deck || new Uint8ClampedArray(d.data.length); deck[i + 3] = 255; }
        d.data[i + 3] = d.data[i]; d.data[i] = d.data[i + 1] = d.data[i + 2] = 0;
      }
      g.putImageData(d, 0, 0);
      if (deck) {
        c.deck = document.createElement("canvas");
        c.deck.width = c.width; c.deck.height = c.height;
        c.deck.getContext("2d").putImageData(new ImageData(deck, c.width, c.height), 0, 0);
      }
      masks.set(key, c);
      if (masks.size > MASK_CACHE) masks.delete(masks.keys().next().value);
    };
    img.onerror = () => masks.set(key, "missing");
    img.src = `${overlayBase}occlusion_files/${level}/${x}_${y}.png${stamped(occlusion)}`;
    return null;
  }

  // --- under a bridge ---------------------------------------------------------------------
  // A road bridge over the railway is no building: a train passes under its deck, a bus drives on it.
  // occlusion.json "under" (scripts/36_build_occlusion.py, pixelmedia.decks) lists such places, each with
  // the kinds of vehicle that pass under it and the box of its deck in map px; the mask tiles hold the
  // drawn deck there in a second colour (maskTile). The frame is drawn in layers by the same steps. A deck
  // is busy while a vehicle of its kinds has a car at it. The vehicles of the kinds a busy deck hides are
  // then a layer of their own, ALL of them, in the order of their rows as ever (two trains side by side
  // keep theirs, and so do a train's cars), and are drawn first: they lose what a building covers and
  // what their decks cover. The vehicles no busy deck hides come last and lie over them: a bus on the
  // bridge is above the train under it. No deck busy, or masks built before this (no "under"): one
  // layer, as ever.
  // What layers cannot do. While a train is at the bridge, a bus that overlaps a train from BEHIND, anywhere
  // in the view, is drawn over it as well (on this map no bus or trolley route comes within 470 px of the
  // railway). And the tiles hold one colour for all places: a deck is taken from the tiles inside its
  // place's box and two screen px around it, so places that hide different kinds must not lie against
  // one another (the build refuses them: pixelmedia.decks APART_PX).
  // [[items, the decks that hide them], ...]
  function layersOf(items) {
    const places = (Array.isArray(occlusion.under?.places) ? occlusion.under.places : [])
      .filter((p) => Array.isArray(p?.kinds) && Array.isArray(p.box));
    const at = (p, it) => {
      const s = it.sprite, x0 = it.mx - s.ax, y0 = it.my - s.ay;
      return p.kinds.includes(it.v.kind) && x0 < p.box[2] && x0 + s.w > p.box[0] && y0 < p.box[3] && y0 + s.h > p.box[1];
    };
    const busy = places.filter((p) => items.some((it) => at(p, it)));
    const layers = new Map(); // which busy decks hide a vehicle's kind ("0,2", "" for none) -> [items, those decks]
    for (const it of items) {
      const decks = busy.filter((p) => p.kinds.includes(it.v.kind)), key = decks.map((p) => places.indexOf(p)).join();
      if (!layers.has(key)) layers.set(key, [[], decks]);
      layers.get(key)[0].push(it);
    }
    // In one order whatever the rows are, and the vehicles no deck hides last
    return [...layers].sort(([a], [b]) => (a === "") - (b === "") || (a < b ? -1 : 1)).map(([, layer]) => layer);
  }

  // --- trees ------------------------------------------------------------------------------
  // Each tree pixel stores how far below it, in map px, its tree's trunk stands
  // (0 = no tree). The map looks down at 45°, so a canopy hangs over whatever is
  // just behind it on screen: a tree hides a car only when its trunk is at or
  // below the car's ground point. A bus passing a tree on the far sidewalk stays
  // in front of it; one under a near-side tree is hidden.
  function treeTile(tx, ty) {
    const key = `${tx}_${ty}`;
    if (!trees.have.has(key)) return null;
    const have = treeTiles.get(key);
    if (have) return typeof have === "string" ? null : have;
    treeTiles.set(key, "loading");
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.width; c.height = img.height;
      const g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(img, 0, 0);
      const d = g.getImageData(0, 0, c.width, c.height).data;
      const out = new Uint8Array(c.width * c.height);
      for (let i = 0; i < out.length; i++) out[i] = d[4 * i];
      treeTiles.set(key, out);
      if (treeTiles.size > TREE_CACHE) treeTiles.delete(treeTiles.keys().next().value);
    };
    img.onerror = () => treeTiles.set(key, "missing");
    img.src = `${overlayBase}trees/trees_files/${trees.level}/${key}.png`;
    return null;
  }

  // The car's sprite with the pixels trees hide erased, on `cut` (sprite px are
  // map px), or null when no tree hides any of it
  function treeCut(it) {
    const s = it.sprite, size = trees.tile_size;
    const x0 = Math.round(it.mx - s.ax), y0 = Math.round(it.my - s.ay);
    let hidden = null;
    for (let y = 0; y < s.h; y++) {
      const py = y0 + y;
      for (let x = 0; x < s.w; x++) {
        const px = x0 + x;
        const t = treeTile(Math.floor(px / size), Math.floor(py / size));
        if (!t) continue;
        const d = t[(py % size) * size + (px % size)];
        if (hiddenByTree(d, py, it.my)) {
          hidden = hidden || new Uint8ClampedArray(s.w * s.h * 4);
          hidden[4 * (y * s.w + x) + 3] = 255;
        }
      }
    }
    if (!hidden) return null;
    cut.width = s.w; cut.height = s.h;
    const g = cut.getContext("2d", { willReadFrequently: true });
    g.putImageData(new ImageData(hidden, s.w, s.h), 0, 0);
    g.globalCompositeOperation = "source-out"; // the sprite, only where no tree is
    g.drawImage(sheet, s.x, s.y, s.w, s.h, 0, 0, s.w, s.h);
    g.globalCompositeOperation = "source-over";
    return cut;
  }

  function frame() {
    raf = on ? requestAnimationFrame(frame) : 0;
    const item = tiled();
    if (!item || !index || !sheet) return;
    const { w, h, dpr } = resize();
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const p0 = item.imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0));
    const p1 = item.imageToViewerElementCoordinates(new OpenSeadragon.Point(1000, 0));
    const scale = (p1.x - p0.x) / 1000;
    // Clearly below the number (ZOOM_SLACK): a link's z=0.100 reads a hair short of 0.1 in some views, and showed no vehicle there
    if (scale < MIN_SCALE - ZOOM_SLACK) { drawn = []; canvas.dataset.drawn = "0"; canvas.transitItems = drawn; return; } // zoomed out: nothing to draw
    const toScreen = (x, y) => [p0.x + x * scale, p0.y + y * scale];
    const margin = 80 * Math.max(scale, 0.1) + 10;
    const visible = (sx, sy) => sx > -margin && sy > -margin && sx < w + margin && sy < h + margin;
    const now = performance.now();

    // Everything to draw this frame: [{sx, sy, sprite, color, info}]
    const items = [];
    const kinds = sprites.kinds;
    for (const v of vehicles.values()) {
      const pos = motionAt(v.motion, (now - v.t0) / GLIDE_MS);
      if (v.kind === "rail" && !pos.shape) continue; // a train off every track is a data error
      // On its route, a vehicle sits on the track like a real one, each car hidden on
      // its own in a tunnel (buses aren't: their routes cross tunneled rail), and each
      // on its own past the edge of drawn ground (a train's last cars, coming in)
      for (const c of trackCars(pos, kinds[v.kind], v.cars, inv, v.kind !== "bus")) {
        if (!onGround(c.x, c.y)) continue;
        const [sx, sy] = toScreen(c.x, c.y);
        if (visible(sx, sy)) items.push({ sx, sy, mx: c.x, my: c.y, sprite: c.sprite, color: v.color, v });
      }
    }
    drawn = items;
    canvas.dataset.drawn = String(items.length);
    canvas.transitItems = items; // for browser checks (scripts and tests), not used by the page
    if (!items.length) return;

    // Sprites, back to front (farther from the viewer = higher on screen)
    items.sort((a, b) => a.sy - b.sy);
    const g = scratch.getContext("2d");
    const treesNow = trees && scale >= TREE_MIN_SCALE;
    // The mask level closest to the screen scale (a scale a hair above a
    // level's own still takes that level: ZOOM_SLACK)
    const top = Math.max(...occlusion.levels);
    const drop = Math.min(occlusion.levels.length - 1, Math.max(0, Math.floor(Math.log2(1 / scale) + ZOOM_SLACK)));
    const level = top - drop;
    const span = occlusion.tile_size * 2 ** drop; // map px per mask tile
    const ix0 = Math.max(0, Math.floor(-p0.x / scale / span)), iy0 = Math.max(0, Math.floor(-p0.y / scale / span));
    const ix1 = Math.min(Math.ceil(occlusion.width / span) - 1, Math.floor((w - p0.x) / scale / span));
    const iy1 = Math.min(Math.ceil(occlusion.height / span) - 1, Math.floor((h - p0.y) / scale / span));
    // One layer, or the vehicles under a deck first and the others over them (layersOf): each is drawn
    // on the scratch canvas, erased there and laid on the canvas, by the same steps
    for (const [list, decks] of layersOf(items)) {
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.globalCompositeOperation = "source-over";
      g.clearRect(0, 0, scratch.width, scratch.height);
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.imageSmoothingEnabled = scale < 1 - ZOOM_SLACK; // clearly below 1: at 1:1 a sprite's pixels stay crisp
      for (const it of list) {
        const { sx, sy, sprite: s } = it;
        const c = treesNow ? treeCut(it) : null;
        if (c) g.drawImage(c, 0, 0, s.w, s.h, sx - s.ax * scale, sy - s.ay * scale, s.w * scale, s.h * scale);
        else g.drawImage(sheet, s.x, s.y, s.w, s.h, sx - s.ax * scale, sy - s.ay * scale, s.w * scale, s.h * scale);
      }
      // Erase behind buildings, and under the layer's decks: inside each deck's box and two screen px
      // around it (another place's deck, where these vehicles may be on top, is not theirs)
      g.globalCompositeOperation = "destination-out";
      g.imageSmoothingEnabled = scale * 2 ** drop < 1 - ZOOM_SLACK; // a level at its own size erases with hard edges
      for (let ty = iy0; ty <= iy1; ty++) {
        for (let tx = ix0; tx <= ix1; tx++) {
          const m = maskTile(level, tx, ty);
          if (!m) continue;
          const [sx, sy] = toScreen(tx * span, ty * span);
          g.drawImage(m, sx, sy, m.width * 2 ** drop * scale, m.height * 2 ** drop * scale);
          if (!decks.length || !m.deck) continue;
          g.save();
          g.beginPath();
          for (const p of decks) {
            const [bx, by] = toScreen(p.box[0], p.box[1]);
            g.rect(bx - 2, by - 2, (p.box[2] - p.box[0]) * scale + 4, (p.box[3] - p.box[1]) * scale + 4);
          }
          g.clip();
          g.drawImage(m.deck, sx, sy, m.width * 2 ** drop * scale, m.height * 2 ** drop * scale);
          g.restore();
        }
      }
      g.globalCompositeOperation = "source-over";
      ctx.drawImage(scratch, 0, 0);
    }
  }

  // --- tap or click a vehicle -------------------------------------------------------------
  viewer.addHandler("canvas-click", (e) => {
    if (!on || !e.quick) return;
    const { x, y } = e.position;
    // Only vehicles that can be seen: one hidden behind a building is skipped
    const dpr = window.devicePixelRatio || 1;
    const seen = (it) => {
      const r = Math.max(1, Math.round(3 * dpr));
      const d = canvas.getContext("2d").getImageData(Math.round(it.sx * dpr) - r, Math.round(it.sy * dpr) - r, 2 * r + 1, 2 * r + 1).data;
      for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return true;
      return false;
    };
    let best = null, bd = HIT_PX;
    for (const it of drawn) {
      const d = Math.hypot(it.sx - x, it.sy - y);
      if (d < bd && seen(it)) { bd = d; best = it; }
    }
    if (!best) { tip.hidden = true; return; }
    tip.textContent = describe(best.v, madeUp);
    tip.style.left = `${Math.round(best.sx)}px`;
    tip.style.top = `${Math.round(best.sy)}px`;
    tip.hidden = false;
  });
  viewer.addHandler("canvas-drag", () => { tip.hidden = true; });

  // --- on and off --------------------------------------------------------------------------
  let ready = null;
  async function setOn(value) {
    on = value;
    button?.setAttribute("aria-pressed", String(on));
    canvas.hidden = !on;
    tip.hidden = true;
    if (!on) {
      clearInterval(timer); timer = null;
      cancelAnimationFrame(raf); raf = 0;
      status.textContent = "";
      return;
    }
    updateStatus();
    try {
      ready = ready || loadStatic();
      await ready;
    } catch (err) {
      ready = null;
      status.textContent = "Live transit is unavailable right now.";
      return;
    }
    if (!on) return;
    poll();
    timer = timer || setInterval(poll, POLL_MS);
    if (!raf) raf = requestAnimationFrame(frame);
  }
  button?.addEventListener("click", () => setOn(!on)); // optional: the page has no toggle
  // Pause polling while the tab is hidden (and there is nothing to poll for
  // where the layer's own files could not be read)
  document.addEventListener("visibilitychange", () => {
    if (!on || !index) return;
    if (document.hidden) { clearInterval(timer); timer = null; }
    else if (!timer) { poll(); timer = setInterval(poll, POLL_MS); }
  });
  return { setOn };
}
