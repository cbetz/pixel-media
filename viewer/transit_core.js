// Pure functions for the live transit layer (viewer/transit.js): route
// shapes, snapping, motion, sprite choice and the words of the status line.
// No DOM and no imports, so tests/test_transit_viewer.py can run them in
// Chromium. From Pixel Philly; what was that city's alone (its elevated line
// and that line's timetable) is not here.
//
// Units: map image pixels (the map's Deep Zoom image), the same space as
// projection.js lonLatToPx. A shape is a route polyline from
// output/media/transit/<gtfs>/routes/<route>.json (scripts/35_build_transit.py);
// "along" is the distance in map px from its start. GTFS shapes are
// directional (each direction of a route has its own), so moving forward on
// a shape means a larger "along".

export const MAX_SNAP_PX = 60;      // about 15-18 m: farther than that from every shape, a vehicle is off-route (detour, garage)
// Trains: TrainView positions sit a median 29 px from the GTFS track and a quarter
// are past 51 px (the parent's recording of Nov. 18), and rail corridors are several tracks wide
export const RAIL_SNAP_PX = 120;    // about 30-40 m
// Another line's track costs this much extra, so where lines share a corridor a
// train stays on its own line's shape
export const OTHER_LINE_PX = 15;
export const BACKTRACK_PX = 40;     // GPS jitter allowed backward along a shape before it counts as the wrong direction
export const MAX_GLIDE_PX = 6000;   // more than this in one update (about 1.5 km) is a jump, not a drive
// Trains and trolleys keep to the track of their direction (snap, wayOf).
// A vehicle reported this many meters along a track from where its place was last noted, two reports in
// a row, is going that way; to be turned round it must be reported farther on still (GO_ON_M). A
// position that is off by 20 m, now ahead and now behind, moves 40 m at most. As far behind where it is
// drawn, two reports in a row, and it is put back there (planMove)
export const MOVE_M = 60;
// Against what its report says (its destination) it takes this many meters, unless its reported heading
// points that way too
export const OVERRULE_M = 150;
// A vehicle is turned round when a later report is this much farther on than the nearest of those that
// were far enough: one that stands is reported at places that differ by 40 m at most, one that moves
// goes on
export const GO_ON_M = 45;
export const HEADING_DEG = 45;      // a reported heading counts where it lies this close to a track's direction
// A bus keeps to no track, and the two directions of its route lie on one line along most streets. It is
// told apart by the shape it is already moving along; when it is first put on a shape there is no
// movement yet, and its reported heading decides: a shape whose direction is more than this many degrees
// off the heading runs against it (snap, runsAgainst)
export const AGAINST_DEG = 120;

// The map camera foreshortens the ground: one meter is 2.4 to 3.4 map px
// depending on its compass direction. Vehicle layout (car lengths, spacing,
// truck positions) and gliding speed are therefore worked out in ground
// meters. `inv` is the 2 x 2 matrix from map px back to ground meters (east,
// north): the inverse of sprites.json "ground_to_px" (37_vehicle_sprites.py).
// Ground level is affine on screen, so differences convert exactly.
const IDENTITY = [[1, 0], [0, 1]];

export function invert2([[a, b], [c, d]]) {
  const det = a * d - b * c;
  return [[d / det, -b / det], [-c / det, a / det]];
}

export function pxToGround(inv, x, y) {
  return [inv[0][0] * x + inv[0][1] * y, inv[1][0] * x + inv[1][1] * y];
}

// Compass bearing (degrees clockwise from north) of a map-px direction
export function bearingOf(inv, dx, dy) {
  const [e, n] = pxToGround(inv, dx, dy);
  return ((Math.atan2(e, n) * 180) / Math.PI + 360) % 360;
}

export function prepareShape(s, inv = IDENTITY) {
  const pts = s.pts;
  const n = pts.length / 2;
  const cum = new Float64Array(n);
  const cumM = new Float64Array(n);
  for (let i = 1; i < n; i++) {
    const dx = pts[2 * i] - pts[2 * i - 2], dy = pts[2 * i + 1] - pts[2 * i - 1];
    cum[i] = cum[i - 1] + Math.hypot(dx, dy);
    const [e, nn] = pxToGround(inv, dx, dy);
    cumM[i] = cumM[i - 1] + Math.hypot(e, nn);
  }
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i++) {
    x0 = Math.min(x0, pts[2 * i]); x1 = Math.max(x1, pts[2 * i]);
    y0 = Math.min(y0, pts[2 * i + 1]); y1 = Math.max(y1, pts[2 * i + 1]);
  }
  // dir, to: which way the shape leads, where its file says so (a rail or trolley shape of a build that
  // lays each direction on its own track; undefined in an older file, and snap() is then as it was)
  return { id: s.id, pts, cum, cumM, inv, length: cum[n - 1], tunnels: s.tunnels || [], bbox: [x0, y0, x1, y1],
           dir: s.dir, to: Array.isArray(s.to) ? s.to : [] };
}

export const lengthM = (shape) => shape.cumM[shape.cumM.length - 1];

// Index pair and fraction where `value` falls in a cumulative array
function locate(arr, value) {
  let lo = 0, hi = arr.length - 1;
  const v = Math.max(0, Math.min(arr[hi], value));
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= v) lo = mid; else hi = mid;
  }
  const seg = arr[hi] - arr[lo];
  return [lo, hi, seg > 0 ? (v - arr[lo]) / seg : 0];
}

// Distance along a shape: map px <-> ground meters (same segments, so exact)
export function pxToM(shape, along) {
  const [lo, hi, t] = locate(shape.cum, along);
  return shape.cumM[lo] + (shape.cumM[hi] - shape.cumM[lo]) * t;
}
export function mToPx(shape, m) {
  const [lo, hi, t] = locate(shape.cumM, m);
  return shape.cum[lo] + (shape.cum[hi] - shape.cum[lo]) * t;
}

// Position and screen direction (radians, atan2 of dy, dx) at `along`, clamped to the shape
export function pointAt(shape, along) {
  const { pts, cum } = shape;
  const n = cum.length;
  const a = Math.max(0, Math.min(shape.length, along));
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (cum[mid] <= a) lo = mid; else hi = mid;
  }
  const seg = cum[hi] - cum[lo] || 1;
  const t = (a - cum[lo]) / seg;
  const x0 = pts[2 * lo], y0 = pts[2 * lo + 1], x1 = pts[2 * hi], y1 = pts[2 * hi + 1];
  return { x: x0 + (x1 - x0) * t, y: y0 + (y1 - y0) * t, angle: Math.atan2(y1 - y0, x1 - x0),
           bearing: bearingOf(shape.inv || IDENTITY, x1 - x0, y1 - y0) };
}

export function projectOnto(shape, x, y) {
  const { pts, cum } = shape;
  let best = Infinity, bestAlong = 0;
  for (let i = 0; i + 1 < cum.length; i++) {
    const ax = pts[2 * i], ay = pts[2 * i + 1], bx = pts[2 * i + 2], by = pts[2 * i + 3];
    const dx = bx - ax, dy = by - ay;
    const ll = dx * dx + dy * dy || 1e-9;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / ll));
    const d = Math.hypot(ax + dx * t - x, ay + dy * t - y);
    if (d < best) { best = d; bestAlong = cum[i] + t * Math.sqrt(ll); }
  }
  return { dist: best, along: bestAlong };
}

// --- which way a vehicle goes -------------------------------------------------------------
// Where a line has two tracks, each direction's shape lies on its own (scripts/35_build_transit.py), and
// such a shape says which way it leads: shape.dir (the timetable's direction) and shape.to (the
// destinations of the trips that run it). A train or a trolley is put on a shape of ITS direction and
// stays there. A position alone cannot tell: the two tracks lie 9 px apart and a train's reported
// position is off by more, so a standing train would hop from track to track.
// A destination is a text. Anything else a live file may hand over (null, a number, true, a list, an
// object) is an empty one, which decides nothing: it is not made into a text (an object whose toString
// is no function cannot be, and the throw cost the page every vehicle of that answer).
const plain = (s) => (typeof s === "string" ? s : "").toLowerCase().replace(/[^a-z0-9]+/g, "");
const words = (s) => (typeof s === "string" ? s : "").toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);

// Do a destination's words (dw, from the i-th on) spell the beginning of a name's (nw, from the j-th on)?
// Each is the beginning of the name's next word or, after the first word, the first letters of its next
// two or more ("TC" for "Transit Center").
const spells = (dw, nw, i = 0, j = 0) => i === dw.length || (j < nw.length && (
  (nw[j].startsWith(dw[i]) && spells(dw, nw, i + 1, j + 1))
  || (i > 0 && dw[i].length > 1 && j + dw[i].length <= nw.length
      && [...dw[i]].every((c, k) => nw[j + k][0] === c) && spells(dw, nw, i + 1, j + dw[i].length))));

// Does a shape lead where a report says its vehicle is bound? The names are the timetable's; the train
// feed shortens some ("Temple U" for "Temple University", "Chestnut H East" for "Chestnut Hill East",
// "Norristown TC" for "Norristown Transit Center"), so the beginning of a name is enough, of the whole or
// word by word (spells), four letters or more in all; and a name of four letters or more with words after
// it is still that name ("Wawa Station"). ANYWHERE in a shape's list is no name: boundFor.
export function leadsTo(shape, dest) {
  const d = plain(dest), dw = words(dest);
  return d.length > 0 && (shape.to || []).some((name) => {
    const n = plain(name), nw = words(name);
    return n === d || (d.length >= 4 && (n.startsWith(d) || spells(dw, nw)))
      || (n.length >= 4 && nw.length < dw.length && nw.every((w, i) => dw[i] === w));
  });
}

// A railway's trains run on through the middle of the network onto other lines, and the feed names the
// far end of the run: which far ends a day's runs have is not the timetable's list. The other direction
// ends on the line itself, and its shapes name every station it can end at (scripts/35_build_transit.py).
// So the list of a shape of the direction that runs on HOLDS the entry ANYWHERE: every other place. It is
// no name (leadsTo matches it with nothing), and in the sorted list the build writes it stands first.
export const ANYWHERE = "*";

// The shapes, of those that say which way they lead, on which a vehicle bound for `dest` runs: the ones
// that name it (leadsTo); where none does and the report HAS a destination, the ones whose list says
// ANYWHERE. To have one takes four letters or digits or more, leadsTo's own measure of a name's
// beginning: "N/A", "TBD", "0", "101", "Med" are too short to be read as a place and send no train the
// way that runs on (the shortest stations of the rail timetable, Bala and Wawa, have four letters, and
// so has the shortest text the feed has given). A file that does not say so (an older one, the
// trolley's: each of its directions ends at its own end) names what it names, and a short, empty or
// missing destination decides nothing.
function boundFor(shapes, dest) {
  const led = shapes.filter((s) => s.dir !== undefined);
  const named = led.filter((s) => leadsTo(s, dest));
  return named.length || plain(dest).length < 4 ? named : led.filter((s) => (s.to || []).includes(ANYWHERE));
}

// Meters a move of (dx, dy) map px goes along a shape at `along`, forward positive
function metersAlong(shape, along, dx, dy) {
  const inv = shape.inv || IDENTITY, angle = pointAt(shape, along).angle;
  const [te, tn] = pxToGround(inv, Math.cos(angle), Math.sin(angle));
  const [e, n] = pxToGround(inv, dx, dy);
  return (e * te + n * tn) / (Math.hypot(te, tn) || 1);
}

// The direction (a shape.dir) of a vehicle reported at (x, y), or null when nothing tells it.
// way: what is remembered of the vehicle between reports, an object the caller keeps ({} when it is first
// seen). found: [{s, p}], the shapes in reach that say which way they lead, each with its projection.
// all: every shape the vehicle may be on, in reach or not.
// In this order:
// 1. where it has moved: more than MOVE_M along a track from where its place was last noted (way.x,
//    way.y), or more than OVERRULE_M where that goes against its destination and its heading does not
//    point that way too. One report does not say so: the first such report starts a watch (way.seen, the
//    direction; way.far, how far; way.watch, how many reports the watch has lasted) and a report back
//    within that distance ends it. The way it is put already is believed with the next report of the
//    watch, and its place is noted anew, so the noted place follows a vehicle that runs on. The OTHER
//    way is believed only when it GOES ON: a report GO_ON_M farther on than the nearest of the watch. So
//    one report far from its vehicle's place, ahead or behind, turns nothing round, nor does a far place
//    given twice (the train feed gives a place again until it has a new one), nor a vehicle that was
//    first seen at a place it was not at and stands. Kept until it moves the other way as far, or its
//    destination changes to or from a text that decides a direction (a trolley at the end of its line: a
//    new errand; way.bound is the direction the last report's destination decided). A change between two
//    texts that decide nothing is no new errand: a text that flickers, null in one report and "" in the
//    next, undid every watch, and a train first put on the wrong track was never turned by where it ran;
// 2. what the report says: its destination, where the shapes of one direction alone lead there (boundFor,
//    asked of all its shapes: where it is bound does not hang on which of them is in reach); else its
//    heading, where the shapes of one direction alone run within HEADING_DEG of it (trains often report
//    none);
// 3. the direction it was put on before (way.dir), so jitter does not turn it round;
// 4. nothing: null, and the nearest shape is taken, as for a bus.
function wayOf(way, found, all, x, y, dest, heading) {
  const only = (list) => { const dirs = new Set(list.map((s) => s.dir)); return dirs.size === 1 ? [...dirs][0] : undefined; };
  const bound = only(boundFor(all, dest));
  if (way.x === undefined || (way.dest !== dest && (bound !== undefined || way.bound !== undefined)))
    Object.assign(way, { moved: undefined, seen: undefined, far: 0, watch: 0, x, y });
  Object.assign(way, { dest, bound });
  const facing = !Number.isFinite(heading) ? undefined : only(found.filter(({ s, p }) => {
    const d = Math.abs(pointAt(s, p.along).bearing - heading) % 360;
    return Math.min(d, 360 - d) <= HEADING_DEG;
  }).map(({ s }) => s));
  const told = bound ?? facing;
  const put = way.moved ?? told ?? way.dir; // the way it is put so far
  let seen, far = 0;
  for (const { s, p } of found) {
    const need = told !== undefined && s.dir !== told && s.dir !== facing ? OVERRULE_M : MOVE_M;
    far = metersAlong(s, p.along, x - way.x, y - way.y);
    if (far > need) { seen = s.dir; break; }
  }
  if (seen === undefined || seen !== way.seen) Object.assign(way, { seen, far: seen === undefined ? 0 : far, watch: seen === undefined ? 0 : 1 });
  else if (seen === put || far > way.far + GO_ON_M) Object.assign(way, { moved: seen, seen: undefined, far: 0, watch: 0, x, y });
  else Object.assign(way, { far: Math.min(way.far, far), watch: way.watch + 1 });
  return way.moved ?? told ?? way.dir ?? null;
}

// Does a shape run against a reported heading where a vehicle would be put on it, at `along`? Its
// direction there, and HOP_PX before and after it, is more than AGAINST_DEG off the heading at one of
// the three: a bus reported at a street corner is put on either street, and its heading is the old
// street's, the new one's or between them (no corner of a bus route here turns more than a right angle,
// so the shape that runs its way is within 100 degrees at all three).
function runsAgainst(shape, along, heading) {
  return [along - HOP_PX, along, along + HOP_PX].some((a) => {
    const d = Math.abs(pointAt(shape, a).bearing - heading) % 360;
    return Math.min(d, 360 - d) > AGAINST_DEG;
  });
}

// Snap a reported position onto one of its route's shapes. A vehicle that was
// already on a shape prefers to stay on it and to move forward: two
// directions of a route often share a street, and only the shape it is
// already moving along tells them apart. Returns {shape, along, dist} or
// null when no shape is within maxPx.
// Options: maxPx (RAIL_SNAP_PX for trains); others, shapes of other lines a
// vehicle may also be on (where lines share track a train runs onto another
// line's, and TrainView's line label can name the line a train runs next),
// each costing OTHER_LINE_PX more than the vehicle's own; way, dest, heading: for
// a train or a trolley, what is remembered of it (an object the caller keeps
// from report to report, {} at first) and what its report says. With `way`,
// the shapes that say which way they lead (shape.dir) are told apart by the
// vehicle's direction (wayOf) and no longer by a step backward: one of the
// other direction is not taken at all (where none of its own is in reach,
// the vehicle is on no shape: it is not laid on the other direction's track,
// facing the wrong way). Without it, and on shapes that say nothing (an
// older route file, a bus), everything is as it was, but for this: a vehicle
// without `way` that reports a `heading` (a bus) and is on no shape yet
// (first seen, or coming back onto its route) is not put on a shape that
// runs against that heading while another is in reach (runsAgainst). Before,
// the nearer of the two directions was taken, which on one line is either,
// and a bus stood facing backward until it had driven BACKTRACK_PX. From its
// second report on its movement decides, as ever: a heading that is stale or
// wrong can then turn nothing round. A heading of exactly 0 is taken for
// none (a feed's word for "not known"; a bus that does face north loses this
// help and nothing else).
export function snap(shapes, x, y, prev = null, { maxPx = MAX_SNAP_PX, others = [], way = null, dest, heading } = {}) {
  let best = null, bestCost = Infinity;
  const facing = way === null && !(prev && prev.shape) && Number.isFinite(heading) && heading !== 0 ? heading : null;
  const own = new Set(shapes);
  const found = [];
  const all = own.size === shapes.length && !others.length ? shapes : [...shapes, ...others.filter((o) => !own.has(o))];
  for (const s of all) {
    const [x0, y0, x1, y1] = s.bbox;
    if (x < x0 - maxPx || x > x1 + maxPx || y < y0 - maxPx || y > y1 + maxPx) continue;
    const p = projectOnto(s, x, y);
    if (p.dist > maxPx) continue;
    found.push({ s, p });
  }
  const led = way ? found.filter(({ s }) => s.dir !== undefined) : [];
  const going = led.length ? wayOf(way, led, all, x, y, dest, heading) : null;
  for (const { s, p } of found) {
    const told = way !== null && s.dir !== undefined;
    if (told && going !== null && s.dir !== going) continue;
    let cost = p.dist + (own.has(s) ? 0 : OTHER_LINE_PX);
    if (prev && prev.shape) {
      if (prev.shape.id === s.id) cost += !told && p.along < prev.along - BACKTRACK_PX ? 80 : -5;
      else cost += 10;
    }
    if (told && leadsTo(s, dest)) cost -= 2; // of two shapes on one track, the one that goes all the way there
    if (facing !== null && s.dir === undefined && runsAgainst(s, p.along, facing)) cost += maxPx; // farther than any in reach
    if (cost < bestCost) { bestCost = cost; best = { shape: s, along: p.along, dist: p.dist }; }
  }
  if (way && best && best.shape.dir !== undefined) way.dir = best.shape.dir;
  return best;
}

export function inTunnel(shape, along) {
  for (const [a, b] of shape.tunnels) if (along >= a && along <= b) return true;
  return false;
}

// --- motion between updates ---------------------------------------------------------
// A position is {x, y, bearing} plus, when snapped, {shape, along}. bearing is
// the compass direction the vehicle faces (degrees clockwise from north).
export function positionOf(snapped, x, y, bearing) {
  if (snapped) return { ...pointAt(snapped.shape, snapped.along), shape: snapped.shape, along: snapped.along };
  return { x, y, bearing };
}

export const HOP_PX = 30; // shorter moves (snapping onto the road, GPS jitter) don't turn a vehicle

// Options: maxPx, how far a vehicle may be from a shape to count as on it
// (RAIL_SNAP_PX for trains); track: a vehicle that only exists on track (a
// train), which never makes a straight-line move. A train's cars are laid out
// along the track, so on a straight line it would collapse into one car facing
// the line (Nov. 18: 60% of train frames in a replay of live data).
// way: the vehicle keeps to its direction (snap). On a shape that says which
// way it leads it then holds still through a step backward and never runs
// back: had it gone the other way far enough to be believed, snap() would
// have put it on a shape of the other direction. Only where two reports in a
// row place it more than MOVE_M behind where it is drawn (way.behind) is it
// put back there at once: it had been drawn ahead of itself (one report far
// ahead of a standing train, and it would stand there for its whole stop).
// Not during the first two reports of a watch for the other direction
// (wayOf): the next may turn it round, and it then runs on from where it is.
export function planMove(from, to, inv = IDENTITY, { maxPx = MAX_SNAP_PX, track = false, way = null } = {}) {
  const kept = way !== null && !!from.shape && !!to.shape && to.shape.dir !== undefined;
  if (way && !kept) way.behind = 0;
  if (from.shape && to.shape) {
    // From where the vehicle is now, measured along the shape it is moving onto: the
    // same shape, or another one on the same track (a train running onto another
    // line, or the other direction's shape after a wrong first guess)
    let a0 = from.along;
    if (from.shape !== to.shape) {
      const p = projectOnto(to.shape, from.x, from.y);
      a0 = p.dist <= maxPx ? p.along : null;
    }
    if (kept) way.behind = a0 !== null && pxToM(to.shape, a0) - pxToM(to.shape, to.along) > MOVE_M ? (way.behind || 0) + 1 : 0;
    if (a0 !== null && to.along >= a0 && to.along - a0 <= MAX_GLIDE_PX) {
      // Glide at a steady ground speed, so a vehicle doesn't speed up on screen
      // when the road turns toward a less foreshortened direction
      return { kind: "along", shape: to.shape, m0: pxToM(to.shape, a0), m1: pxToM(to.shape, to.along), end: to };
    }
    if (kept && way.behind >= 2 && !(way.seen !== undefined && way.seen !== to.shape.dir && way.watch <= 2)) {
      way.behind = 0;
      return { kind: "jump", end: to };
    }
    if (a0 !== null && (a0 - to.along <= BACKTRACK_PX || (kept && a0 > to.along))) {
      // A small step backward is GPS jitter: hold still on the track
      const m = pxToM(to.shape, a0);
      return { kind: "along", shape: to.shape, m0: m, m1: m, end: { ...pointAt(to.shape, a0), shape: to.shape, along: a0 } };
    }
  }
  const dx = to.x - from.x, dy = to.y - from.y;
  const dist = Math.hypot(dx, dy);
  if (dist > MAX_GLIDE_PX || track) return { kind: "jump", end: to };
  // Facing: the road's direction when the vehicle lands on its route; else
  // the direction it moves, unless the move is only a short hop
  const bearing = to.shape ? to.bearing : dist > HOP_PX ? bearingOf(inv, dx, dy) : (from.bearing ?? to.bearing);
  return { kind: "line", x0: from.x, y0: from.y, bearing, end: to.shape ? to : { ...to, bearing } };
}

// A position caught partway through a straight move onto a route (the next
// update came before the move finished) gets that route attached, at the
// nearest point, so the following move glides along the route instead of
// starting another straight line.
export function onRoute(pos, move, maxPx = MAX_SNAP_PX) {
  const shape = move && move.end && move.end.shape;
  if (pos.shape || !shape) return pos;
  const p = projectOnto(shape, pos.x, pos.y);
  return p.dist <= maxPx ? { ...pos, shape, along: p.along } : pos;
}

// Where a move is at fraction f (0..1) of its time
export function motionAt(m, f) {
  if (f >= 1 || m.kind === "jump") return m.end;
  const t = Math.max(0, f);
  if (m.kind === "along") {
    const along = mToPx(m.shape, m.m0 + (m.m1 - m.m0) * t);
    return { ...pointAt(m.shape, along), shape: m.shape, along };
  }
  return { x: m.x0 + (m.end.x - m.x0) * t, y: m.y0 + (m.end.y - m.y0) * t, bearing: m.bearing };
}

// --- sprites and cars -----------------------------------------------------------------------
export function pickByBearing(sprites, bearing) {
  let best = sprites[0], bd = Infinity;
  for (const s of sprites) {
    let d = Math.abs(s.bearing - bearing) % 360;
    if (d > 180) d = 360 - d;
    if (d < bd) { bd = d; best = s; }
  }
  return best;
}

// Lay out a vehicle (or a train of `cars`) on its track, the way a real one
// sits: every car is length_m long with gap_m between cars, measured along
// the track in meters; each car rests on two trucks (or axles) at the
// fractions kind.trucks of its length; it faces along the chord between them
// and is drawn at their midpoint. On a straight track that is the track
// direction; on a curve the car cuts slightly inside the curve and turns
// smoothly, and a bus turning a corner faces between the two streets.
// centerAlong (map px) is the lead car's middle. Returns
// [{x, y, bearing, sprite, along}] with along the car's middle in map px.
// open: [at the start, at the end], where the road goes on past the shape (trackCars: a bus's shape that
// begins or ends inside drawn ground). A truck that would stand past such an end stands on the straight
// line the shape's first or last stretch runs on, so a car whose middle is on the shape is laid out
// whole there, at its place. Past any other end it is as it was: no car whose rear truck lies before the
// start (the edge of the map: it has not come in yet), and a front truck past the end stands at the end.
export function carLayout(shape, centerAlong, kind, cars, inv = shape.inv || IDENTITY, open = null) {
  const L = kind.length_m, gap = kind.gap_m || 0;
  const [tf, tr] = kind.trucks || [0.2, 0.8];
  const out = [];
  const total = lengthM(shape);
  const truck = (m) => {
    const p = pointAt(shape, mToPx(shape, m));
    const past = !open ? 0 : m < 0 && open[0] ? m : m > total && open[1] ? m - total : 0; // meters, behind the start negative
    if (!past) return p;
    const [e, n] = pxToGround(inv, Math.cos(p.angle), Math.sin(p.angle)), px = past / (Math.hypot(e, n) || 1);
    return { ...p, x: p.x + px * Math.cos(p.angle), y: p.y + px * Math.sin(p.angle) };
  };
  const front0 = pxToM(shape, centerAlong) + L / 2;
  for (let k = 0; k < cars; k++) {
    const front = front0 - k * (L + gap);
    // the rest of the train hasn't entered the map (behind an open start: a car whose middle is not on the shape)
    if (front - L * tr < 0 && !(open && open[0] && front - L / 2 >= 0)) break;
    const pf = truck(front - L * tf);
    const pr = truck(front - L * tr);
    const dx = pf.x - pr.x, dy = pf.y - pr.y;
    const bearing = Math.hypot(dx, dy) > 1e-6 ? bearingOf(inv, dx, dy) : pf.bearing;
    out.push({ x: (pf.x + pr.x) / 2, y: (pf.y + pr.y) / 2, bearing, sprite: pickByBearing(kind.sprites, bearing),
               along: mToPx(shape, front - L / 2) });
  }
  return out;
}

// Track behind the start of a shape. A shape can start in the middle of the
// network (in the parent's city six lines' shapes start at one station), so a
// train there sat at its shape's very start and carLayout had nowhere to put
// its trailing cars: only the lead car was drawn. On this map a shape that
// starts at the edge of drawn ground has no track behind it, and a train
// coming in gets its cars one by one (carLayout).
// The track that leads into the start is another shape passing within
// EXTEND_JOIN_PX of it in the same direction; up to EXTEND_BACK_M of it is
// prepended to a copy of the shape, stored as shape.ext = {shape, offset (px
// where the original starts), from (the other shape's id)}. trackCars uses
// it. The original shape is unchanged, so snapping and gliding aren't.
export const EXTEND_BACK_M = 300;   // longer than an 8-car train (8 x 26.9 m)
const EXTEND_JOIN_PX = 20;
export function extendBack(shape, candidates, inv = shape.inv || IDENTITY) {
  const s0 = pointAt(shape, 0);
  let best = null;
  for (const o of candidates) {
    if (o === shape) continue;
    const p = projectOnto(o, s0.x, s0.y);
    if (p.dist > EXTEND_JOIN_PX || p.along < 1) continue;
    let da = Math.abs(pointAt(o, p.along).angle - s0.angle) % (2 * Math.PI);
    if (Math.min(da, 2 * Math.PI - da) > Math.PI / 6) continue; // the other direction's track
    if (!best || p.along > best.along) best = { o, along: p.along }; // the most track behind
  }
  if (!best) return shape;
  const { o, along } = best;
  const a0 = mToPx(o, Math.max(0, pxToM(o, along) - EXTEND_BACK_M));
  const start = pointAt(o, a0);
  const pts = [start.x, start.y];
  for (let i = 0; i < o.cum.length; i++) if (o.cum[i] > a0 && o.cum[i] < along) pts.push(o.pts[2 * i], o.pts[2 * i + 1]);
  const head = pts.length / 2;
  pts.push(...shape.pts);
  const ext = prepareShape({ id: `${shape.id}<${o.id}`, pts, tunnels: [] }, inv);
  const offset = ext.cum[head];
  ext.tunnels = [
    ...o.tunnels.filter(([a, b]) => b > a0 && a < along).map(([a, b]) => [Math.max(a, a0) - a0, Math.min(b, along) - a0]),
    ...shape.tunnels.map(([a, b]) => [a + offset, b + offset]),
  ];
  shape.ext = { shape: ext, offset, from: o.id };
  return shape;
}

// The cars of a vehicle at `pos` that can be seen: laid out on its track
// (carLayout), less any car whose middle is in a tunnel when hideTunnels is
// set. Each car is checked on its own, so a train going into a tunnel loses
// its cars one by one (not the whole train at once when its lead car goes
// underground). This town has no tunnel: its shapes' "tunnels" are empty, and
// nothing is hidden. Off its route, a vehicle is one car facing its bearing.
// On a shape that lies on mapped track (one that says which way it leads:
// shape.dir) the lead car is held with its whole length on the shape: such a
// shape ends where the track ends, and one direction's begins there. A
// trolley standing at the end of its line is reported at the track's end or
// past it, and with its middle there carLayout has no room for it at the
// start of the shape that leads out again (it would not be drawn at all) and
// lets it hang over the last rails at the end of the one that led in. A shape
// that says nothing (an older route file, a bus) is laid out as it was, but
// for this: a bus's shape that begins or ends INSIDE drawn ground. The page
// gives a bus route's shapes the outline of drawn ground (shape.ground,
// viewer/transit.js routeShapes; no other shape has it). A shape cut at that
// outline begins and ends ON it: there vehicles come in and go out, car by
// car, as ever. One that begins or ends farther in than EDGE_PX does so in a
// street, where a bus turns round or waits (the bus that runs the trolley's
// route ends its way in and begins its way out at one place in the town). A
// bus that stood within its first 3 m was not drawn at all (its rear axle lay
// before the shape's start) and at the end its front axle was pulled back to
// the end. Rails end, a street goes on: the bus is laid out at its place, on
// the straight line of the street (carLayout `open`).
export const EDGE_PX = 8; // a shape cut at the outline of drawn ground ends within a px of it; a bus is 37 px long
export function trackCars(pos, kind, n, inv = IDENTITY, hideTunnels = false) {
  if (!pos.shape) return [{ x: pos.x, y: pos.y, bearing: pos.bearing ?? 0, sprite: pickByBearing(kind.sprites, pos.bearing ?? 0) }];
  // On the shape extended back (extendBack), when there is one: the same track
  // from the original start on, so the lead car is in the same place
  const ext = pos.shape.ext;
  const shape = ext ? ext.shape : pos.shape;
  let along = pos.along + (ext ? ext.offset : 0);
  if (pos.shape.dir !== undefined) {
    const half = kind.length_m / 2, total = lengthM(shape), m = pxToM(shape, along);
    const held = total > 2 * half ? Math.min(total - half, Math.max(half, m)) : total / 2;
    if (held !== m) along = mToPx(shape, held);
  }
  // Which ends of a bus's shape lie inside drawn ground: the ground reaches EDGE_PX past them on every side
  const ground = pos.shape.dir === undefined && !ext && Array.isArray(pos.shape.ground) ? pos.shape.ground : null;
  const inside = (i) => [-EDGE_PX, 0, EDGE_PX].every((dx) => [-EDGE_PX, 0, EDGE_PX].every(
    (dy) => pointInPolygon(ground, shape.pts[i] + dx, shape.pts[i + 1] + dy)));
  const cars = carLayout(shape, along, kind, n, inv, ground && [inside(0), inside(shape.pts.length - 2)]);
  return hideTunnels ? cars.filter((c) => !inTunnel(shape, c.along)) : cars;
}

// A bus under a trolley route's name. Where a trolley line is cut short, buses run the rest of it and the
// feed reports them under the trolley's route (Nov. 27, 2026: no. 3684 as "D1", the first vehicle of that
// route ever seen on this map). Only the vehicle's number tells them apart, and routes.json says from
// which number on a vehicle of such a route is a bus (the route's "bus": scripts/35_build_transit.py,
// pixelmedia.transit.BUS_NUMBERS_FROM; viewer/transit.js routeOf).
// Is `id` a vehicle's number, `from` or higher? A number is a whole number written in digits and nothing
// else, as a text or as that number itself: "3684", "0125", 3684. Whatever else it is (none, an empty
// text, a word, "12a", "-5", "+5", "1e3", "3684.0", " 3684", 36.5) is no bus's number, and nothing is
// where `from` is no whole number from 0 up: the vehicle is then what its route says it is, as before.
// Digits are compared as they stand, so a number of any length is told right.
export function numberedFrom(id, from) {
  if (!Number.isSafeInteger(from) || from < 0) return false;
  const text = typeof id === "number" && !Object.is(id, -0) ? String(id) : id;
  if (typeof text !== "string" || !/^[0-9]+$/.test(text)) return false;
  const digits = text.replace(/^0+(?=[0-9])/, ""), least = String(from);
  return digits.length > least.length || (digits.length === least.length && digits >= least);
}

// Trees: a tree mask pixel at map y `py` stores d, how many map px below it its
// trunk stands (0 = no tree; scripts/40_build_tree_mask.py). The map looks down
// at 45°, so a canopy hangs over what is just behind it on screen. It hides a
// vehicle whose ground point is at groundY only when the trunk is at or below
// that point: in front of the vehicle, nearer the viewer.
export function hiddenByTree(d, py, groundY) {
  return d > 0 && py + d >= groundY;
}

export function pointInPolygon(flat, x, y) {
  let inside = false;
  const n = flat.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = flat[2 * i], yi = flat[2 * i + 1], xj = flat[2 * j], yj = flat[2 * j + 1];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

// "Route D1 trolley to Media, 3 min. late" (AP style; lateness straight from
// SEPTA). A vehicle of the made-up replay (statusText below) says that it is one.
// What a live file hands over is said only where it is what it should be: a destination where typeof says
// it is a text; a route, a line and a train's number where each is a text or a number; a lateness where it
// is a number. Whatever else stands in their place (null, true, a list, an object) is left out, and nothing
// is made into a text: an object whose toString is no function cannot be, and a tap on its vehicle threw
// (seen with such a destination, Nov. 27, 2026; `plain`, above, is the same rule for the snapping).
export function describe(v, madeUp = false) {
  const said = (s) => (typeof s === "string" || Number.isFinite(s) ? String(s) : "");
  const late = !Number.isFinite(v.late) ? "" :
    v.late === 0 ? ", on time" : v.late > 0 ? `, ${v.late} min. late` : `, ${-v.late} min. early`;
  const to = typeof v.dest === "string" && v.dest ? ` to ${v.dest}` : "";
  const route = said(v.route), line = said(v.line), id = said(v.id), kind = v.kind === "trolley" ? "trolley" : "bus";
  const what = v.kind === "rail" ? `${line ? `${line} Line train` : "Train"}${id ? ` ${id}` : ""}`
    : route ? `Route ${route} ${kind}` : kind === "bus" ? "Bus" : "Trolley";
  const text = `${what}${to}${late}`;
  return madeUp ? `${text} (made up for a try-out, not a real vehicle)` : text;
}

// --- the status line ---------------------------------------------------------------------
export const STALE_S = 120; // the feed's file older than this: its vehicles may be anywhere by now

// "9:41 p.m." in the town's time (AP style). No seconds: the line is read
// out by screen readers when it changes, and a new file comes every 15 s.
export function clockText(unixS) {
  return new Date(unixS * 1000).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit",
    timeZone: "America/New_York" }).replace("AM", "a.m.").replace("PM", "p.m.");
}

const COUNT = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];

// The words under the search box for the state of the feed.
//   fetched: the "fetched" time of the last file read (unix s), 0 before the first
//   nowS:    the time now (unix s)
//   count:   vehicles on the map: on drawn ground, not the length of the file
//            (the feed keeps a box that is wider than what is drawn)
//   madeUp:  the file says its vehicles are made up (scripts/38b_live_replay.py
//            writes "made_up": true; SEPTA's own file has no such key)
//   failed:  the last request for the file failed
// The town is small: by the timetable the map holds one or two vehicles and at
// times none, and a line that only gave a time would leave a visitor looking
// at empty streets and wondering. So the line counts, and says "no" plainly.
// "p.m." ends a sentence without a second period.
export function statusText({ fetched = 0, nowS, count = 0, madeUp = false, failed = false }) {
  if (!fetched) return failed ? "Live transit is unavailable right now." : "Loading live transit…";
  const t = clockText(fetched);
  const stale = nowS - fetched > STALE_S;
  if (madeUp) {
    if (stale) return `Made-up vehicles for a try-out, not SEPTA's: the replay has not moved since ${t}`;
    const n = count === 0 ? "none on the map right now" : `${(COUNT[count] ?? String(count)).toLowerCase()} on the map`;
    return `Made-up vehicles for a try-out, not SEPTA's: ${n}; updated at ${t}`;
  }
  if (stale) return `SEPTA's live data hasn't updated since ${t}; vehicles may be out of date.`;
  const n = `${COUNT[count] ?? count} SEPTA vehicle${count === 1 ? "" : "s"} on the map${count === 0 ? " right now" : ""}`;
  return `${n}; updated at ${t}`;
}
