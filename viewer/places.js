// Pixel Media viewer: the town's public places answer.
//
// A click or a tap on a public place, its name taken from the list under the
// search box, or a link that names it shows a thin light line round the
// building and a small card above it: what it is, its name, at most one
// sentence. Nothing marks a place beforehand. Over one, a mouse pointer
// becomes a hand, and that is all. A click elsewhere, Escape, or the place
// leaving the window takes line and card away again.
//
// A home, a street and a lawn answer with the same nothing, and cannot do
// otherwise: the one file read here (places.json) holds the listed places
// only, each with the px it is drawn on as runs per row. A click is answered
// by arithmetic on those runs: no tile, no canvas read back, no request. What
// is not in the file this page cannot outline, name or tell from a lawn.
// Choosing a place sends nothing anywhere.
//
// No page links this file. viewer.js asks for it, its rules (places.css) and
// its data when a visitor first moves a mouse over the map, touches it, types
// into the search box or opens a link that names a place.

const OUTLINE = "#fffdf2";   // paper white: the one colour here that viewer.css does not have
const EDGE_PX = 1.5;         // the line's width on screen; from scale 1.5 up it is one map px, drawn crisp
const VEHICLE_PX = 14;       // transit.js HIT_PX: this near a vehicle a click is the vehicle's
const GAP_PX = 10;           // between a place and its card
const MARGIN_PX = 8;         // between the card, or the list, and the window's edge or the page's own boxes
const CARD_ROOM_PX = 80;     // kept free above a place the map goes to: its card hangs there
const ROWS = 6;              // places in the list under the search box, at most
const ID = /^[a-z0-9][a-z0-9-]{0,79}$/;   // a place's short name in a link (viewer.js holds the same rule)
// Words that do not count in a search
const SMALL = new Set(["the", "a", "an", "of", "and", "in", "at", "on", "to", "for"]);
// Words that end a street's name. A text that ends in one is a street or an
// address and is never taken for a place, though a place's name may hold the
// words ("Cherry Street" is the street; "Cherry Street Field" is the field).
const STREET = new Set(["street", "st", "avenue", "ave", "av", "road", "rd", "lane", "ln", "place", "pl", "drive", "dr",
  "pike", "circle", "cir", "way", "boulevard", "blvd", "highway", "hwy", "alley", "terrace"]);

// A text as plain words: lower case, no accents or apostrophes, letters and digits
const words = (s) => String(s).toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f'\u2019]/g, "")
  .replace(/[^a-z0-9]+/g, " ").trim().split(" ").filter(Boolean);
// The words a place is found by: its name's, what it is, and the other words its file gives it ("also")
export const searchWords = (p) => ({ name: words(p.name), kind: words(p.kind),
  also: (Array.isArray(p.also) ? p.also : []).flatMap(words) });

// THE SEARCH RULES. Which places a typed text fits, best first; places: [{ words: searchWords(...) }, ...].
// Every word that counts must begin a word of the place's name or of its other words, or be a whole word of
// what it is. A text that begins with a number (a house number) or ends in a street word is an address, or a
// street, and fits no place. No page is read here: the rules are tried as a table of texts, apart from any
// search box.
export function findPlaces(text, places) {
  const typed = words(text);
  if (!typed.length || /^\d+$/.test(typed[0]) || (typed.length > 1 && STREET.has(typed[typed.length - 1]))) return [];
  const asked = typed.filter((w) => !SMALL.has(w));
  if (!asked.length) return [];
  const found = [];
  for (const p of places) {
    // 0: by its name alone; 1: by its other words too; 2: by what it is
    const ranks = asked.map((w) => (p.words.name.some((n) => n.startsWith(w)) ? 0
      : p.words.also.some((n) => n.startsWith(w)) ? 1 : p.words.kind.includes(w) ? 2 : -1));
    if (!ranks.includes(-1)) found.push({ p, rank: Math.max(...ranks) });
  }
  return found.sort((a, b) => a.rank - b.rank).map((f) => f.p);       // within a rank, the order given
}

// input, form, status: the page's search field, its form and its status
// region. sendsTo: the address service's name, for the list's last row.
// goTo({x, y, z}, immediately): viewer.js's own way to a view.
// onChange(id | null, final): a place was chosen or let go. final: false while a tap's choice may still be
// taken back by a second tap (a double tap zooms the map and chooses nothing).
export async function createPlaces(viewer, { url, input, form, status, sendsTo, reduceMotion, goTo, onChange }) {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error("places");
  const doc = await res.json();
  if (!viewer.isOpen()) await new Promise((done) => viewer.addOnceHandler("open", done));
  const item = () => viewer.world.getItemAt(0);
  const size = item().getContentSize();
  // A file made for another map would answer on the wrong px: it is not used
  if (doc?.width !== size.x || doc?.height !== size.y || !Array.isArray(doc.places)) throw new Error("places");

  // --- the places: their words and the px they are drawn on ------------------------------------
  const places = [];      // in the file's order, which is the list's
  for (const p of doc.places) {
    if (!ID.test(p?.id ?? "") || typeof p.name !== "string" || typeof p.kind !== "string" || !(p.cell >= 1)
        || !Array.isArray(p.box) || !Array.isArray(p.at) || !Array.isArray(p.runs)) continue;
    // runs: for every row that has px, [row, n, x, length, x, length, ...], in cells from the box's corner
    const rows = new Map();
    for (let i = 0; i < p.runs.length;) {
      const n = p.runs[i + 1];
      if (!(n >= 0)) break;
      rows.set(p.runs[i], p.runs.slice(i + 2, i + 2 + 2 * n));
      i += 2 + 2 * n;
    }
    let px = 0;             // how many map px it is drawn on
    for (const row of rows.values()) for (let i = 1; i < row.length; i += 2) px += row[i] * p.cell * p.cell;
    places.push({ id: p.id, name: p.name, kind: p.kind, line: typeof p.line === "string" ? p.line.slice(0, 140) : "",
      outline: p.outline !== false, cell: p.cell, box: p.box, at: p.at, rows, px, mask: null,
      words: searchWords(p) });
  }
  const byId = new Map(places.map((p) => [p.id, p]));
  // Where two places hold one px, a building answers before a ground, and the smaller ground before the
  // larger (a playground in a park)
  const area = (p) => (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]);
  const front = [...places].sort((a, b) => (b.outline - a.outline) || (area(a) - area(b)));

  function inside(p, mx, my) {
    const [x0, y0, x1, y1] = p.box;
    if (mx < x0 || my < y0 || mx >= x1 || my >= y1) return false;
    const row = p.rows.get(Math.floor((my - y0) / p.cell));
    if (!row) return false;
    const x = Math.floor((mx - x0) / p.cell);
    for (let i = 0; i < row.length; i += 2) if (x >= row[i] && x < row[i] + row[i + 1]) return true;
    return false;
  }
  const placeAt = (mx, my) => front.find((p) => inside(p, mx, my)) ?? null;
  // How many of the place's px lie inside a part of the map (a rectangle in map px: x, y to x1, y1)
  function pxIn(p, r) {
    const [x0, y0] = p.box, c = p.cell;
    let n = 0;
    for (const [row, runs] of p.rows) {
      const h = Math.min(r.y1, y0 + (row + 1) * c) - Math.max(r.y, y0 + row * c);
      if (h <= 0) continue;
      for (let i = 0; i < runs.length; i += 2) {
        n += h * Math.max(0, Math.min(r.x1, x0 + (runs[i] + runs[i + 1]) * c) - Math.max(r.x, x0 + runs[i] * c));
      }
    }
    return n;
  }
  // What of the map can be seen: the window without the page's own boxes that lie over it, as rectangles in
  // map px. In the view the map is going to (the default), or in the one it has this moment. A place that is
  // only under the bar, the weather badge, the zoom buttons or the credits is not in sight: its name would
  // stand over whatever shows beside them.
  const BOXES = [".bar", "#temp", ".controls", ".credits"];
  function seen(now = false, boxes = BOXES) {
    const w = item().viewportToImageRectangle(viewer.viewport.getBounds(now));
    const frame = viewer.container.getBoundingClientRect(), k = w.width / frame.width;      // map px per screen px
    let free = [{ x: w.x, y: w.y, x1: w.x + w.width, y1: w.y + w.height }];
    for (const sel of boxes) {
      const r = document.querySelector(sel)?.getBoundingClientRect();
      if (!r || !r.width || !r.height) continue;
      const b = { x: w.x + (r.left - frame.left) * k, y: w.y + (r.top - frame.top) * k,
                  x1: w.x + (r.right - frame.left) * k, y1: w.y + (r.bottom - frame.top) * k };
      // each free rectangle without the box: what is left above it, under it, and beside it on either hand
      free = free.flatMap((f) => (b.x >= f.x1 || b.x1 <= f.x || b.y >= f.y1 || b.y1 <= f.y ? [f] : [
        { x: f.x, y: f.y, x1: f.x1, y1: b.y }, { x: f.x, y: b.y1, x1: f.x1, y1: f.y1 },
        { x: f.x, y: Math.max(f.y, b.y), x1: b.x, y1: Math.min(f.y1, b.y1) },
        { x: b.x1, y: Math.max(f.y, b.y), x1: f.x1, y1: Math.min(f.y1, b.y1) },
      ].filter((r2) => r2.x1 > r2.x && r2.y1 > r2.y)));
    }
    return free;
  }
  // Can the point a ground's card hangs over be seen? (Under the zoom buttons it counts as seen: the card
  // stands right beside them, at its height.)
  const pointSeen = ([x, y], now, boxes = BOXES) => seen(now, boxes.filter((b) => b !== ".controls"))
    .some((r) => x >= r.x && x < r.x1 && y >= r.y && y < r.y1);
  // Is the chosen place still in sight, this moment? A building: some of its px can be seen, and its line
  // with them. A ground has no line, and its card alone says where it is: the point the card hangs over can
  // be seen. (Held at the window's edge after that point had left, the card stood over another spot.)
  const inSight = (p, boxes = BOXES) => (p.outline ? seen(true, boxes).some((r) => pxIn(p, r) > 0) : pointSeen(anchor, true, boxes));
  // Does a link's own view show the place well enough to keep that view? A third of a building's px can be
  // seen (or the building fills a third of what can be seen of the map: a view far in); a ground's own point
  // can. A sliver at the window's edge is not enough: the card would stand apart from it, over another spot.
  function wellInSight(p) {
    if (!p.outline) return pointSeen(p.at, false);
    const free = seen();
    const n = free.reduce((sum, r) => sum + pxIn(p, r), 0), all = free.reduce((sum, r) => sum + (r.x1 - r.x) * (r.y1 - r.y), 0);
    return 3 * n >= Math.min(p.px, all);
  }
  const mapPoint = (x, y) => item().viewerElementToImageCoordinates(new OpenSeadragon.Point(x, y));

  // --- what is on the page: the line's canvas, under the vehicles, and one small card ------------
  const el = (tag, cls) => { const e = document.createElement(tag); e.className = cls; return e; };
  const canvas = el("canvas", "places-line");
  canvas.setAttribute("aria-hidden", "true");
  canvas.hidden = true;
  viewer.canvas.after(canvas);            // over the map, under the vehicles and the weather
  // The card is a region named after its place. Its heading can take the keyboard (it gets it when a place is
  // taken from the list) and is no tab stop. No button, no link: the card lets every click through to the map.
  const card = el("section", "place-card");
  const kindEl = el("p", "place-kind"), nameEl = el("h2", "place-name"), lineEl = el("p", "place-line");
  nameEl.id = "place-name";
  nameEl.tabIndex = -1;
  card.setAttribute("aria-labelledby", nameEl.id);
  card.append(kindEl, nameEl, lineEl);
  card.hidden = true;
  viewer.container.append(card);

  let chosen = null;        // the place whose line and card are shown
  let anchor = null;        // map px over which a ground's card hangs: the click, or the place's own point
  let arriving = false;     // the map is on its way to the chosen place: line and card wait until it is there
  let moving = false;       // the map is gliding
  let edge = null;          // the chosen place's line, composed once for a scale
  let seenAt = null;        // the view in which the chosen place was last drawn in sight
  const viewNow = () => { const c = viewer.viewport.getCenter(true); return `${c.x} ${c.y} ${viewer.viewport.getZoom(true)}`; };

  // The page's own boxes lie over the map. The card stays in the free window: under the bar and the weather
  // badge, above the credits, and (below) beside the zoom buttons.
  function freeWindow() {
    const frame = viewer.container.getBoundingClientRect();
    const box = (sel) => {
      const r = document.querySelector(sel)?.getBoundingClientRect();
      return r && r.width && r.height ? { left: r.left - frame.left, top: r.top - frame.top, bottom: r.bottom - frame.top } : null;
    };
    return { top: Math.max(box(".bar")?.bottom ?? 0, box("#temp")?.bottom ?? 0) + MARGIN_PX,
             bottom: (box(".credits")?.top ?? frame.height) - MARGIN_PX, width: frame.width, height: frame.height,
             buttons: box(".controls") };
  }

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const cw = viewer.container.clientWidth, ch = viewer.container.clientHeight;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!chosen || arriving || !item()) return;
    if (!inSight(chosen)) {
      // The weather badge comes onto the page late, over the map's corner. A place that a link's own view showed
      // just there is then out of sight though nobody moved the map: the map goes to the place.
      if (seenAt === viewNow() && inSight(chosen, BOXES.filter((b) => b !== "#temp"))) show(chosen, true);
      else close();                                                 // the place has left the free window: so have its line and card
      return;
    }
    seenAt = viewNow();
    const o = item().imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0));
    const scale = item().imageToViewerElementCoordinates(new OpenSeadragon.Point(1000, 0)).x / 1000 - o.x / 1000;
    if (chosen.outline) line(ctx, chosen, o, scale, dpr);
    seat(chosen, o, scale);
  }

  // The place's px as a small picture, one px per cell
  function maskOf(p) {
    if (!p.mask) {
      p.mask = document.createElement("canvas");
      p.mask.width = (p.box[2] - p.box[0]) / p.cell;
      p.mask.height = (p.box[3] - p.box[1]) / p.cell;
      const g = p.mask.getContext("2d");
      for (const [y, row] of p.rows) for (let i = 0; i < row.length; i += 2) g.fillRect(row[i], y, row[i + 1], 1);
    }
    return p.mask;
  }

  // The line: the place's px moved its width to eight sides, minus the place's px, so it lies round the
  // building and never on it. Zoomed in (scale 1.5 and up) it is one map px wide and composed in map px, then
  // enlarged unsmoothed like the drawing itself. Below that it is EDGE_PX screen px wide and composed for the
  // scale the map rests at; while the map glides to another scale the one it has is stretched.
  // Every copy and the hole are set on whole px of the composed picture. (Copies set 1.5 px apart, as the
  // width is at 1 device px per px, are rounded by the canvas, and the hole with them: the line then lies on
  // the building's own top and left edge and stands a px off its right and bottom.) A width that is no whole
  // number of px is drawn as its whole px in full and one more px outside them at the share that is left:
  // 1.5 px are one px and a half-lit one, all round.
  function line(ctx, p, o, scale, dpr) {
    const near = scale >= 1.5;
    const per = near ? 1 : scale * dpr;                 // composed px per map px
    // (a scale worked out from two screen positions wavers in its last digits: viewer.js ZOOM_SLACK)
    if (!edge || edge.p !== p || edge.near !== near || (!moving && Math.abs(edge.per - per) > 1e-6 * per)) {
      const w = (p.box[2] - p.box[0]) * per, h = (p.box[3] - p.box[1]) * per, e = near ? 1 : EDGE_PX * dpr;
      const whole = Math.floor(e + 1e-6), rest = e - whole > 1e-6 ? e - whole : 0;
      const pad = whole + (rest ? 1 : 0) + 1;           // room for the line round the place, and a px to spare
      const c = document.createElement("canvas");
      c.width = Math.ceil(w) + 2 * pad;
      c.height = Math.ceil(h) + 2 * pad;
      const g = c.getContext("2d"), m = maskOf(p);
      g.imageSmoothingEnabled = per * p.cell < 1;       // a place drawn smaller than its file keeps a soft edge
      const copies = (d) => {
        for (const [dx, dy] of [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]]) {
          g.drawImage(m, pad + dx * d, pad + dy * d, w, h);
        }
      };
      if (rest) {                                       // the outermost px, lit by the share of the width that is left
        copies(whole + 1);
        g.globalCompositeOperation = "destination-in";
        g.globalAlpha = rest;
        g.fillRect(0, 0, c.width, c.height);
        g.globalAlpha = 1;
        g.globalCompositeOperation = "source-over";
      }
      if (whole) copies(whole);
      g.globalCompositeOperation = "source-in";
      g.fillStyle = OUTLINE;
      g.fillRect(0, 0, c.width, c.height);
      g.globalCompositeOperation = "destination-out";
      g.drawImage(m, pad, pad, w, h);
      edge = { p, per, near, pad, picture: c };
    }
    const k = scale * dpr / edge.per;                   // screen px per composed px: 1 while the map rests zoomed out
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(edge.picture, Math.round((o.x + p.box[0] * scale) * dpr - edge.pad * k),
                  Math.round((o.y + p.box[1] * scale) * dpr - edge.pad * k), edge.picture.width * k, edge.picture.height * k);
  }

  // Where the card hangs. A building's: just above its top; where there is no room, under it, or beside it:
  // never on the building, unless the building fills the free window. A ground's (a park has no line): just
  // above the point that was clicked, or above the place's own point when it was asked for by name.
  function seat(p, o, scale) {
    const f = freeWindow(), w = card.offsetWidth, h = card.offsetHeight;
    const sx = (mx) => o.x + mx * scale, sy = (my) => o.y + my * scale;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    // The zoom buttons stand in the window's right edge: a card at their height keeps to their left
    const right = (top) => (f.buttons && top < f.buttons.bottom + MARGIN_PX && top + h > f.buttons.top - MARGIN_PX
      ? f.buttons.left : f.width) - MARGIN_PX - w;
    const lowest = f.bottom - h, middle = clamp(sy((p.box[1] + p.box[3]) / 2) - h / 2, f.top, lowest);
    const [ax, ay] = p.outline ? p.at : anchor;
    const above = Math.min(sy(ay) - GAP_PX - h, lowest), below = Math.max(sy(p.box[3]) + GAP_PX, f.top);
    let left = sx(ax) - w / 2, top = clamp(above, f.top, lowest);
    if (p.outline && above < f.top) {
      if (below <= lowest) { left = sx((p.box[0] + p.box[2]) / 2) - w / 2; top = below; }
      else if (sx(p.box[0]) - GAP_PX - w >= MARGIN_PX) { left = sx(p.box[0]) - GAP_PX - w; top = middle; }
      else if (sx(p.box[2]) + GAP_PX <= right(middle)) { left = sx(p.box[2]) + GAP_PX; top = middle; }
    }
    card.style.left = `${Math.round(clamp(left, MARGIN_PX, right(top)))}px`;
    card.style.top = `${Math.round(top)}px`;
  }

  // --- choosing and letting go ------------------------------------------------------------------
  const resting = () => {
    const v = viewer.viewport, a = v.getCenter(true), b = v.getCenter();
    return v.getZoom(true) === v.getZoom() && a.x === b.x && a.y === b.y;
  };
  // Line and card come in (places.css: 140 ms; at once with reduced motion)
  function arrive() {
    arriving = false;
    draw();
    canvas.classList.add("in");
    card.classList.add("in");
  }
  // at: the map px that was clicked. wait: the map may be on its way to the place. final: false for a tap
  // that a second one may still turn into a double tap (click, below).
  function choose(p, { at = null, wait = false, focus = false, final = true } = {}) {
    const onItsWay = wait && !resting();
    if (p !== chosen || onItsWay) {
      canvas.classList.remove("in");
      card.classList.remove("in");
    }
    chosen = p;
    seenAt = null;
    anchor = at ?? p.at;
    kindEl.textContent = p.kind;
    nameEl.textContent = p.name;
    lineEl.textContent = p.line;
    lineEl.hidden = !p.line;
    canvas.hidden = card.hidden = false;
    // Said once, in the page's own status region, where a screen reader listens. Not shown there: a line of
    // words in the bar would make the bar grow over the map, and the card says the same at the place.
    status.classList.add("visually-hidden");
    status.textContent = [p.name, p.kind, p.line].filter(Boolean).join(". ");
    if (focus) nameEl.focus({ preventScroll: true });
    arriving = onItsWay;
    if (!arriving) {
      void card.offsetWidth;                // the browser sees the card unlit first, so that it comes in
      arrive();
    }
    onChange(p.id, final);
  }
  // toField: the keyboard goes back to the search field if the card had it (Escape); else to the map
  function close({ toField = false } = {}) {
    if (!chosen) return;
    const held = card.contains(document.activeElement);
    if (input.value === chosen.name) input.value = "";
    chosen = null;
    arriving = false;
    edge = null;
    canvas.hidden = card.hidden = true;
    canvas.classList.remove("in");
    card.classList.remove("in");
    status.textContent = "";
    status.classList.remove("visually-hidden");
    if (held) (toField ? input : viewer.canvas).focus({ preventScroll: true });
    onChange(null);
  }
  addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && chosen && !ev.defaultPrevented) close({ toField: true });
  });

  // The map goes to a place: the whole of it in the free window, with room for its card above it, at the
  // largest of the drawing's own sizes at which it fits (its own size, a half, a quarter: there the drawing is
  // shown px for px, not resampled), and never closer than its own size
  function show(p, immediately) {
    const f = freeWindow(), [x0, y0, x1, y1] = p.box;
    const top = f.top + CARD_ROOM_PX, room = 2 * MARGIN_PX;
    const fits = Math.min((f.width - 2 * MARGIN_PX - room) / (x1 - x0), (f.bottom - top - room) / (y1 - y0));
    const z = [1, 0.5, 0.25].find((s) => s <= fits) ?? 0.125;
    // The place in the middle of the free window. A place at the drawing's rim would bring the bare paper
    // past the map's edge into the window with it: there the window stays on the map, as far as the place
    // with its margin stays in the free window, and the room for its card above the point the card hangs
    // over (a building's top; a ground's own point, inside it).
    const within = (v, lo, hi) => (lo > hi ? (lo + hi) / 2 : Math.max(lo, Math.min(hi, v)));
    const hw = f.width / (2 * z), hh = f.height / (2 * z);            // half the window, in map px
    const lowest = Math.min(y0 + (f.height / 2 - f.top - MARGIN_PX) / z, p.at[1] + (f.height / 2 - top) / z);
    const y = within(within((y0 + y1) / 2 - ((top + f.bottom) / 2 - f.height / 2) / z, hh, size.y - hh),
                     y1 - (f.bottom - MARGIN_PX - f.height / 2) / z, lowest);
    // (at the zoom buttons' height the place keeps to their left, where it has the room)
    const b = f.buttons, sy = (my) => f.height / 2 + (my - y) * z;
    const rightmost = b && sy(y1) > b.top - MARGIN_PX && sy(y0) < b.bottom + MARGIN_PX && (x1 - x0) * z <= b.left - MARGIN_PX - room
      ? b.left - MARGIN_PX : f.width - room;
    goTo({ x: within(within((x0 + x1) / 2, hw, size.x - hw), x1 - (rightmost - f.width / 2) / z, x0 + hw - room / z), y, z }, immediately);
  }
  // A link names a place. hasView: the link gave a view of its own, and the place is chosen there if that view
  // shows it well (wellInSight). Otherwise the map goes to the place: a place's name never stands over another spot.
  function open(id, { hasView = false, immediately = false } = {}) {
    const p = byId.get(id);
    if (!p) { close(); return false; }
    if (!hasView || !wellInSight(p)) show(p, immediately || reduceMotion);
    choose(p, { wait: true });
    return true;
  }

  // --- the pointer: a hand over a place, and nothing drawn ---------------------------------------
  // Within a vehicle's reach the click is the vehicle's, so there is no hand there. transitItems is what
  // transit.js keeps of the vehicles it has drawn.
  // Only vehicles that can be seen count, as in transit.js: one hidden behind a building is skipped there (its
  // px are erased from the layer's canvas), so it is nobody's here either.
  function vehicleNear(x, y) {
    const layer = viewer.container.querySelector(".transit-layer"), items = layer?.transitItems ?? [];
    const near = items.filter((v) => Math.hypot(v.sx - x, v.sy - y) < VEHICLE_PX);
    if (!near.length) return false;
    const dpr = window.devicePixelRatio || 1, r = Math.max(1, Math.round(3 * dpr)), ctx = layer.getContext("2d");
    return near.some((v) => {
      const d = ctx.getImageData(Math.round(v.sx * dpr) - r, Math.round(v.sy * dpr) - r, 2 * r + 1, 2 * r + 1).data;
      for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return true;
      return false;
    });
  }
  let pointer = null;       // where a mouse pointer rests, in the map's box
  function feel() {
    const m = pointer && item() && !vehicleNear(pointer.x, pointer.y) ? mapPoint(pointer.x, pointer.y) : null;
    viewer.canvas.style.cursor = m && placeAt(m.x, m.y) ? "pointer" : "";
  }
  // ev: a mouse's move over the map. (viewer.js hands over the move that woke this file, or the last one
  // since: the hand is there without a second move.)
  function mouseAt(ev) {
    if (ev.pointerType !== "mouse") return;
    const frame = viewer.container.getBoundingClientRect();
    pointer = ev.buttons ? null : { x: ev.clientX - frame.left, y: ev.clientY - frame.top };   // no hand while the map is dragged
    feel();
  }
  viewer.container.addEventListener("pointermove", mouseAt, { passive: true });
  viewer.container.addEventListener("pointerleave", () => { pointer = null; feel(); }, { passive: true });

  // --- a click or a tap on the map ---------------------------------------------------------------
  let tap = null;           // the last quick tap, where a second one would zoom the map: where, when, and what was chosen before it
  let pending = 0;          // a tap's answer, waiting to be final: no second tap has followed
  viewer.addHandler("canvas-press", () => { if (arriving) arrive(); });   // the map is taken in hand on its way: the place shows where it is

  // viewer.js hands over every press that stayed where it began (a drag and a pinch are no clicks), however
  // long it was held, once all handlers of the click have run, the vehicles' among them. m: the map px the
  // click fell on, worked out when it happened.
  function click(e, m = mapPoint(e.position.x, e.position.y)) {
    if (!item()) return;
    const { x, y } = e.position, t = e.originalEvent?.timeStamp ?? 0;
    // Where a second tap zooms the map (a finger; not a mouse), a double tap chooses nothing and lets go of
    // nothing. A tap is answered at once all the same, as a click is: when a second tap does follow, what the
    // first one chose or let go is put back as it was. The measures are the library's, and so is the count: a
    // quick tap opens a pair, and the next quick tap within the time closes it, a double tap if it fell
    // within reach of the first and a tap of its own if not; the tap after that opens a new pair.
    const zooms = viewer.gestureSettingsByDeviceType(e.originalEvent?.pointerType || "mouse").dblClickToZoom;
    const { dblClickTimeThreshold: within, dblClickDistThreshold: reach } = e.tracker;
    clearTimeout(pending);
    const closes = zooms && e.quick && tap && t - tap.t <= within;
    if (closes && Math.hypot(x - tap.x, y - tap.y) <= reach) {
      const { before } = tap;
      tap = null;
      if (before === null) close();
      else if (before) {
        choose(before.p, { at: before.at });
        if (before.named) input.value = before.p.name;
      }
      return;
    }
    tap = zooms && e.quick && !closes ? { x, y, t } : null;
    // A vehicle under the click comes first, as today. transit.js answers quick clicks only, with its line of
    // text; a slow press within a vehicle's reach is nobody's.
    const tip = viewer.container.querySelector(".transit-tip");
    if (e.quick ? tip && !tip.hidden : vehicleNear(x, y)) {
      if (e.quick) close();
      return;
    }
    if (!e.quick && tip) tip.hidden = true;      // a slow press elsewhere: the vehicle's line goes, as on a click
    const p = placeAt(m.x, m.y);
    if (tap) tap.before = chosen ? { p: chosen, at: anchor, named: input.value === chosen.name } : null;
    // (a tap's choice is final, and takes a search's pin away, once no second tap has followed)
    if (p) choose(p, { at: [m.x, m.y], final: !tap });
    else close();                         // a click elsewhere: line and card go, and that is all
    if (tap && p) pending = setTimeout(() => { if (chosen === p) onChange(p.id, true); }, within + 30);
  }

  viewer.addHandler("update-viewport", () => {
    if (pointer) feel();                  // the map moved under a resting pointer
    if (chosen) draw();
  });
  viewer.addHandler("resize", () => { if (chosen) draw(); });
  // The credits open over the map, and shut: the card is seated anew, clear of them
  document.querySelector(".credits details")?.addEventListener("toggle", () => { if (chosen) draw(); });
  viewer.addHandler("animation-start", () => { moving = true; });
  viewer.addHandler("animation-finish", () => {
    moving = false;
    if (arriving) arrive();
    else if (chosen) draw();              // the line, composed anew for the scale the map has come to rest at
  });

  // --- the search box: a list of the places that fit, and always the address search ----------------
  const find = (text) => findPlaces(text, places);       // within a rank, the file's order

  // The list is a panel of its own under the bar, not inside it: a panel inside the bar's blur would have
  // nothing of the map behind it to blur, and under the whole bar it leaves the status lines readable.
  const list = el("div", "places-list");
  list.id = "places-list";
  list.setAttribute("role", "listbox");
  list.setAttribute("aria-label", "Places that fit, and the address search");
  list.hidden = true;
  document.body.append(list);
  input.setAttribute("aria-controls", list.id);
  list.addEventListener("mousedown", (ev) => ev.preventDefault());     // a press on the list leaves the keyboard in the field
  let rows = [];            // [{ row, take }], the address search last
  let marked = -1;          // the row Enter would take
  let asAddress = null;     // a text that was sent on as an address, whatever places it fits

  function placeList() {
    const field = input.getBoundingClientRect(), bar = input.closest(".bar")?.getBoundingClientRect() ?? field;
    const top = bar.bottom + MARGIN_PX - 2, view = window.visualViewport;
    list.style.left = `${field.left}px`;
    list.style.top = `${top}px`;
    list.style.width = `${bar.right - field.left}px`;                  // places.css says how wide at most
    // What the window leaves it: on a phone the keyboard covers the lower part, and the list ends above it
    list.style.setProperty("--room", `${Math.max(0, (view ? view.offsetTop + view.height : innerHeight) - top - MARGIN_PX)}px`);
  }
  function mark(i) {
    if (i === marked) return;
    marked = i;
    rows.forEach((r, n) => r.row.setAttribute("aria-selected", String(n === i)));
    input.setAttribute("aria-activedescendant", rows[i].row.id);
    const r = rows[i].row;                // kept in view by the list's own scroll, nothing else's
    if (r.offsetTop < list.scrollTop) list.scrollTop = r.offsetTop;
    else if (r.offsetTop + r.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = r.offsetTop + r.offsetHeight - list.clientHeight;
  }
  function addRow(name, kind, take) {
    const n = rows.length, row = el("div", "places-row");
    row.id = `places-row-${n}`;
    row.setAttribute("role", "option");
    row.setAttribute("aria-label", `${name}, ${kind}`);                // read as two things, not run together
    const a = el("span", "places-row-name"), b = el("span", "places-row-kind");
    a.textContent = name;
    b.textContent = kind;
    row.append(a, b);
    row.addEventListener("click", take);
    row.addEventListener("mousemove", () => mark(rows.findIndex((r) => r.row === row)));   // one mark, the pointer's and the keys'
    rows.push({ row, take });
    list.append(row);
  }
  function openList() {
    const q = input.value.trim();
    list.textContent = "";
    rows = [];
    marked = -1;
    // With nothing typed (the Down arrow) the list's first places stand there
    for (const p of (q ? find(q) : places).slice(0, ROWS)) addRow(p.name, p.kind, () => take(p));
    // Always last: today's address search, which sends the text to the address service
    addRow(q ? `Look up \u201c${q.slice(0, 60)}\u201d as an address` : "Look up an address", `sent to ${sendsTo}`, () => {
      closeList();
      if (!q) return;
      asAddress = q;
      // (browsers of before 2022 lack requestSubmit; the page's own listener is all a submit needs here)
      if (form.requestSubmit) form.requestSubmit();
      else form.dispatchEvent(new Event("submit", { cancelable: true }));
    });
    rows[rows.length - 1].row.classList.add("places-row-address");
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    placeList();
    // Whole rows only, and the address search always in sight: where the window leaves the list less room than
    // its rows need (a phone, its keyboard up), the last places are left out, down to one.
    while (rows.length > 2 && list.scrollHeight > list.clientHeight + 1) rows.splice(-2, 1)[0].row.remove();
    mark(0);                              // the first place that fits; the address search where none does
  }
  function closeList() {
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }
  // A place taken from the list: nothing is sent, the map goes there, the field shows its name, and the
  // keyboard goes to the card's heading (Escape gives it back to the field)
  function take(p) {
    closeList();
    input.value = p.name;
    show(p, reduceMotion);
    choose(p, { wait: true, focus: true });
  }
  // The list opens when something is typed and on the Down arrow: never because the field merely has the keyboard
  input.addEventListener("input", () => (input.value.trim() ? openList() : closeList()));
  input.addEventListener("blur", closeList);
  input.addEventListener("keydown", (ev) => {
    if (ev.isComposing) return;
    if (ev.key === "ArrowDown" && list.hidden) {
      ev.preventDefault();
      openList();
    } else if (list.hidden) {
      return;
    } else if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      mark((marked + (ev.key === "ArrowDown" ? 1 : rows.length - 1)) % rows.length);
    } else if (ev.key === "Escape") {
      ev.preventDefault();                // the list shuts and the text stays (a search field's own Escape empties it)
      closeList();
    } else if (ev.key === "Enter" && marked < rows.length - 1) {
      ev.preventDefault();                // a place: the form is not sent
      rows[marked].take();
    } else if (ev.key === "Enter") {
      asAddress = input.value.trim();     // the address search: the form is sent, as ever
      closeList();
    }
  });
  for (const target of [window, window.visualViewport]) target?.addEventListener("resize", () => { if (!list.hidden) placeList(); });

  // The form was sent (Go, or Enter with the list shut). true: the text names a place, which has answered, and
  // nothing is sent. false: it goes to the address search, as ever.
  function submit(q) {
    closeList();
    const address = asAddress === q;
    asAddress = null;
    const p = address ? null : chosen && q === chosen.name ? chosen : find(q)[0];
    if (p) take(p);
    return !!p;
  }
  // The typed letter, or the Down arrow, that made viewer.js ask for this file came before its listeners
  function suggest(arrow) {
    if (document.activeElement === input && (arrow || input.value.trim())) openList();
  }

  return { click, open, submit, suggest, close, mouseAt };
}
