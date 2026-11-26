// Lon/lat -> map image pixels, evaluating the cubic fitted in
// src/pixelmedia/viewer_geo.py (same term order). tests/test_viewer.py
// checks this against the Python projection.
//
// Map pixels are at ground level (the map is drawn on flat ground): a pin sits
// at the foot of a building, not on its roof.
export function lonLatToPx(fit, lon, lat) {
  const u = (lon - fit.lon0) / fit.su;
  const v = (lat - fit.lat0) / fit.sv;
  const t = [1, u, v, u * u, u * v, v * v, u * u * u, u * u * v, u * v * v, v * v * v];
  let x = 0, y = 0;
  for (let i = 0; i < t.length; i++) {
    x += fit.cx[i] * t[i];
    y += fit.cy[i] * t[i];
  }
  return [x, y];
}

// Inside the box the fit was made for: the ground the frames show, plus 50 m.
// A box, not the map's outline; see pointInRings for that.
export function inBounds(fit, lon, lat) {
  const [w, s, e, n] = fit.bounds_wgs84;
  return lon >= w && lon <= e && lat >= s && lat <= n;
}

// The map's outline from map.json ("boundary": {"rings": [...]}, written by
// scripts/16_build_tiles.py: for Media, the borough line in map pixels at
// ground level), as a list of flat rings [x0, y0, x1, y1, ...], or null when
// the map has none. Rings that aren't at least a triangle of numbers are dropped.
export function boundaryRings(meta) {
  const rings = meta?.boundary?.rings;
  if (!Array.isArray(rings)) return null;
  const ok = rings.filter((r) => Array.isArray(r) && r.length >= 6 && r.length % 2 === 0 && r.every(Number.isFinite));
  return ok.length ? ok : null;
}

// Is map pixel (x, y) inside the outline? Even-odd rule over every ring, so
// holes and separate pieces need no special case: a point is inside when a
// ray from it crosses the rings an odd number of times. The same test as
// viewer_geo.point_in_rings in Python (tests/test_viewer.py compares them).
export function pointInRings(rings, x, y) {
  let inside = false;
  for (const ring of rings) {
    const n = ring.length >> 1;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const x1 = ring[2 * i], y1 = ring[2 * i + 1], x2 = ring[2 * j], y2 = ring[2 * j + 1];
      if ((y1 > y) !== (y2 > y) && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1) inside = !inside;
    }
  }
  return inside;
}
