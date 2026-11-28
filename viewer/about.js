// About page: fills in what differs from map to map. The page's own text is
// true of every map; this reads the map's map.json (the same one the map page
// shows, mapfile.js) for its label, version, kind, data credits and drawing
// method, so the credits here are the ones the tile builder recorded from the
// download log (data/raw/MANIFEST.json), not a list kept by hand, and the
// method is the one the drawing run recorded, not a description kept by hand.
//
// Everything is written as text (textContent); nothing from a file is ever
// treated as markup. This page makes no request to any other site.

import * as mapfile from "./mapfile.js";
import { DEFAULT_AREA, loadMap, mapQuery } from "./mapfile.js";
import { GEOCODER, PROVIDERS } from "./geocode.js";

const $ = (id) => document.getElementById(id);
const text = (v) => (typeof v === "string" ? v.trim() : "");
const strings = (v) => (Array.isArray(v) ? v.map(text).filter(Boolean) : []);

// The search section names the geocoder the map page really uses
const provider = PROVIDERS[GEOCODER];
if (provider) {
  $("search-provider").textContent = provider.name;
  $("search-host").textContent = provider.host;
  if (provider.toldSite) $("search-asker").textContent = "It is told which site asked, though not which page.";
  if (!provider.script) $("search-answer").textContent = "Its answer is read as data; nothing the service sends is run.";
}

loadMap().then((found) => {
  describe(found);
  if (found) listPlaces(found);
});

// The places of this copy of the map as plain links (index.html#p=<short name>): the sure way to one
// for a keyboard and for a phone. Only where the map page has places (viewer.js: this town's map, a
// cut named in mapfile.js PLACES_CUTS, never the offline copy, and not with ?places=off), and from
// the same file the map page reads. A name is written as text; a short name that is not lower-case
// letters, digits and hyphens is left out, as the map page leaves it out of a link. (The list of cuts
// is read through the module, as in viewer.js: an earlier mapfile.js has none, and then there is no list.)
async function listPlaces(found) {
  const { meta } = found;
  const offline = document.documentElement.dataset.offline === "1" || location.protocol === "file:";
  if (found.area !== DEFAULT_AREA || offline || new URLSearchParams(location.search).get("places") === "off"
      || !(mapfile.PLACES_CUTS ?? new Set()).has(meta.version)) return;
  let doc = null;
  try {
    const res = await fetch(`../output/${found.area}/places/${encodeURIComponent(meta.version)}/places.json`, { cache: "no-cache" });
    if (res.ok) doc = await res.json();
  } catch { /* no list, then */ }
  const list = $("place-links");
  for (const p of Array.isArray(doc?.places) ? doc.places : []) {
    if (!/^[a-z0-9][a-z0-9-]{0,79}$/.test(p?.id ?? "") || !text(p.name)) continue;
    const li = document.createElement("li"), a = document.createElement("a"), what = document.createElement("span");
    a.href = `index.html${mapQuery(found)}#p=${p.id}`;
    a.textContent = text(p.name);
    what.className = "what";
    what.textContent = text(p.kind);
    li.append(a, what);
    list.append(li);
  }
  if (list.children.length) $("place-links-intro").hidden = list.hidden = false;
}

function describe(found) {
  if (!found) {
    $("map-what").textContent = "No map has been built here yet, so there is no version or source list to show.";
    return;
  }
  const { meta } = found;
  $("back").href = `index.html${mapQuery(found)}`;

  const kind = meta.stage === "synthetic" ? "Test pattern" : meta.stage === "render" ? "3D render preview"
    : meta.preview === true ? "Preview" : meta.preview === false ? "AI-generated illustration" : "";
  if (kind) {
    $("kind").textContent = kind;
    $("kind").hidden = false;
  }

  // What this map is, in the builder's own words
  const what = [text(meta.label), text(meta.description)].filter(Boolean).join(". ");
  if (what) $("map-what").textContent = /[.!?]$/.test(what) ? what : `${what}.`;
  const version = [text(meta.version) && `Map version ${text(meta.version)}`, text(meta.built) && `built ${text(meta.built)}`]
    .filter(Boolean).join(", ");
  if (version) {
    $("map-version").textContent = `${version}.`;
    $("map-version").hidden = false;
  }

  // Data sources: the builder's list, one source per line. A map.json of
  // today has "data_sources" (each credit with the terms the download log
  // recorded for it); an earlier one "data_credits" (the credits alone); the
  // earliest only the one-line "credits", which is then shown whole instead.
  const list = $("data-credits");
  const credits = Array.isArray(meta.data_sources)
    ? meta.data_sources.filter((s) => s && text(s.credit)).map((s) => ({ credit: text(s.credit), terms: strings(s.licenses) }))
    : strings(meta.data_credits).map((credit) => ({ credit, terms: [] }));
  for (const { credit, terms } of credits) {
    const li = document.createElement("li");
    li.textContent = credit;
    if (terms.length) {
      const more = document.createElement("details");
      more.className = "what";
      const summary = document.createElement("summary");
      summary.textContent = "Terms, as recorded when the data was downloaded";
      more.append(summary);
      for (const term of terms) {
        const p = document.createElement("p");
        p.textContent = term;
        more.append(p);
      }
      li.append(more);
    }
    if (/openstreetmap/i.test(credit)) {
      // The Open Database License asks for a link to the copyright page
      const more = document.createElement("span");
      more.className = "what";
      const a = document.createElement("a");
      a.href = "https://www.openstreetmap.org/copyright";
      a.textContent = "Open Database License";
      more.append("Available under the ", a, ".");
      li.append(more);
    }
    list.append(li);
  }
  // A test pattern carries the credits of the map it stands in for and shows
  // none of that data: the page must not say otherwise
  if (meta.stage === "synthetic" && credits.length) {
    $("sources-note").textContent = "This copy is a test pattern and shows none of this data: the list is that of the map it stands in for.";
  }
  if (credits.length) $("credits-missing").hidden = true;
  else if (text(meta.credits)) $("credits-missing").textContent = text(meta.credits);
  else $("credits-missing").textContent = "This map's record lists no data credits.";

  // How this copy was drawn: what the tile builder copied from the record the
  // drawing run left (map.json "drawing", pixelmedia.tiles.drawing_facts: one
  // entry per group of areas drawn alike). A map.json without it (a preview,
  // an older cut, a run that left no record) gets a sentence that says so. The
  // page never fills the gap with how some other map was drawn.
  const drawn = Array.isArray(meta.drawing) ? meta.drawing.filter((d) => d && typeof d === "object" && text(d.run)) : [];
  const lines = [];
  if (drawn.length) {
    const labels = new Map((Array.isArray(meta.areas) ? meta.areas : []).map((a) => [a?.area, text(a?.label)]));
    const several = drawn.length > 1 || labels.size > 1;
    lines.push("From the record of the run that drew this copy:");
    for (const d of drawn) {
      if (several) lines.push(`Areas: ${strings(d.areas).map((a) => labels.get(a) || a).join("; ")}`);
      lines.push(...drawingLines(d));
    }
    const covered = new Set(drawn.flatMap((d) => strings(d.areas)));
    if ([...labels.keys()].some((a) => !covered.has(a))) lines.push("For the other areas the drawing method was not recorded.");
  } else if (meta.stage === "synthetic") {
    lines.push("This copy is a test pattern, not a drawing, so no drawing method is recorded for it.");
  } else if (meta.stage === "render" || meta.preview === true) {
    lines.push("This copy is a preview that no image model has drawn, so no drawing method is recorded for it.");
  } else {
    lines.push("The drawing method of this copy was not recorded when its tiles were cut.");
  }
  const method = $("drawing-method");
  for (const old of method.querySelectorAll(".what")) old.remove();
  for (const line of lines) {
    const span = document.createElement("span");
    span.className = "what";
    span.textContent = line;
    method.append(span);
  }
}

// One entry of map.json "drawing" as lines of text. A fact the run's record
// did not state has no line, except the model: that it is missing is said,
// and so is that its name was told when the tiles were cut ("given") and not
// read from the record.
function drawingLines(d) {
  const num = (v) => typeof v === "number" && Number.isFinite(v);
  const lines = [`Run: ${text(d.run)}`];
  const told = strings(d.given).includes("model") ? " (named when the tiles were cut; the run\u2019s record does not name it)" : "";
  lines.push(text(d.model) ? `Model: ${text(d.model)}${told}` : "Model: not named in the run\u2019s record");
  if (num(d.steps)) {
    const speedUp = text(d.lightning) ? `, with the ${text(d.lightning)}-step Lightning speed-up add-on`
      : d.lightning === null ? ", with no speed-up add-on" : "";
    lines.push(`Steps: ${d.steps}${speedUp}`);
  }
  if (d.style === null) lines.push("Style file: none");
  else if (text(d.style?.file)) {
    lines.push(`Style file: ${text(d.style.file)}${num(d.style.scale) && d.style.scale !== 1 ? `, at strength ${d.style.scale}` : ""}`);
  }
  if (num(d.seed)) lines.push(`Seed: ${d.seed}`);
  // The joint sampler's window layout, in a visitor's words where the name is one the sampler knows
  const layouts = new Map([
    ["inside", "inside (every drawing window stays on the map\u2019s frames)"],
    // "may": on a full rectangle of frames the two layouts are the same windows
    ["touching", "touching (drawing windows may reach past the edge of the map\u2019s frames)"],
    ["context", "context (the map is drawn together with a ring of mirrored surroundings, which is thrown away)"],
  ]);
  if (text(d.window_layout)) lines.push(`Windows: ${layouts.get(text(d.window_layout)) ?? text(d.window_layout)}`);
  if (text(d.prompt)) lines.push(`Prompt: \u201c${text(d.prompt)}\u201d`);
  return lines;
}
