"""Build the area's building footprint file from the three raw building files.

The scene build needs one polygon per building. No open source gives that
for Media, so this combines the three that scripts/01_fetch_buildings.py
downloads (the rules and their thresholds are in src/pixelmedia/footprints.py):

1. Microsoft's polygons, moved from true WGS84 into the working frame
   (config "wgs84_to_nad83_m"), are the base.
2. DVRPC's 2015 polygons fill in: whole buildings Microsoft lacks, and the
   solid parts of buildings Microsoft drew only half of.
3. With "split_with_osm", a base polygon on which OpenStreetMap draws two or
   more buildings is cut along OSM's shared walls. The outer outline stays
   the base polygon's; OSM supplies the cuts and the name and use tags.
4. Polygons under 12 m2 are dropped; nothing overlaps.

Writes data/processed/<area>_buildings.geojson, one feature per line, in the
working frame. Properties:

  objectid       positive nine-digit integer, unique, stable: a hash of the
                 source id (and unit), so it does not change when other
                 buildings come or go
  source         "microsoft" or "dvrpc"
  src_id         the source's id for the polygon: for DVRPC its objectid, for
                 Microsoft (which publishes none) the first 12 hex digits of
                 the SHA-1 of the published coordinates
  src_part       1, 2... where one source polygon ended up as several pieces
  split          true for a unit of a polygon that was cut along OSM walls
  height_attr_m  the source's own height in metres (DVRPC's is in feet at
                 the source); null where it has none. Only a fallback: the
                 LiDAR sets heights
  osm_id, osm_building, osm_name, osm_amenity, osm_levels
                 from the OSM building that covers the footprint, where
                 there is one and where tagged. No address, phone or hours.

The file's "metadata" member lists the inputs with their checksums,
licences and credit lines, the parameters and the counts, and says which
ground the footprints were kept on: "ground_sha256", the checksum of the
ground the area's kept frames show (projection.render_ground_polygon,
pixelmedia.sources.ground_sha256), and its bounds. The runner compares the
inputs, the parameters, the datum shift and that checksum with today's
(pixelmedia.region_runner): a config whose frames have moved gets its
footprints merged again. It has no timestamp: the same inputs give the same
file, byte for byte.

Licences: the outlines are Microsoft's (CDLA-Permissive-2.0, whose text must
accompany any copy of the data that is shared) and DVRPC's (credit
required). With "split_with_osm" the cut lines and osm_* tags come from
OpenStreetMap, which makes the file a derivative database under the ODbL
1.0: share it under the ODbL and credit "(c) OpenStreetMap contributors".
With "split_with_osm": false nothing in it is from OpenStreetMap.

Also writes to output/<area>/audit/: footprints_report.json (the numbers
printed) and before/after pictures, footprints_state_street.png,
footprints_courthouse.png and footprints_overview.png.

Usage: PM_AREA=media_borough uv run python scripts/01b_merge_footprints.py
"""

import hashlib
import json
from collections import Counter

import shapely
from PIL import Image, ImageDraw, ImageFont

from pixelmedia import footprints, privacy, sources
from pixelmedia.projection import area_dir, city_polygon, load_config, local_frame, render_ground_polygon

# What each configured source is read with, and whether it is true WGS84
# (and so needs the shift into the working frame)
LOADERS = {
    "microsoft": (footprints.microsoft_footprints, True),
    "dvrpc": (footprints.dvrpc_footprints, False),
}

# Before/after pictures: name, title, lon, lat, half width and half height
# in metres, pixels per metre
VIEWS = [
    ("state_street", "State Street", -75.3889, 39.9180, 125.0, 85.0, 6.0),
    ("courthouse", "Delaware County Courthouse and Government Center", -75.3916, 39.9202, 150.0, 105.0, 5.0),
]

BLUE, GREEN, RED, INK = (40, 80, 200), (20, 140, 60), (215, 40, 40), (30, 30, 30)
MS_FILL, DVRPC_FILL, REST_FILL = (206, 220, 246), (196, 232, 196), (250, 240, 150)


# ---------------------------------------------------------------- pictures


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow without a scalable default font
        return ImageFont.load_default()


def _unit_colour(objectid: int):
    """A pastel that differs between neighbouring units: from the id, so a
    unit keeps its colour from run to run."""
    h = hashlib.md5(str(objectid).encode()).digest()
    return (150 + h[0] % 90, 150 + h[1] % 90, 150 + h[2] % 90)


class Panel:
    """A north-up drawing of a rectangle of local metres. Drawn at twice the
    size and reduced at the end, which smooths the lines."""

    SS = 2

    def __init__(self, centre, half_w, half_h, px_per_m):
        self.scale = px_per_m * self.SS
        self.west, self.north = centre[0] - half_w, centre[1] + half_h
        self.size = (round(2 * half_w * self.scale), round(2 * half_h * self.scale))
        self.box = shapely.box(centre[0] - half_w, centre[1] - half_h, centre[0] + half_w, centre[1] + half_h)
        self.image = Image.new("RGB", self.size, "white")
        self.draw = ImageDraw.Draw(self.image)

    def _px(self, coords):
        return [((x - self.west) * self.scale, (self.north - y) * self.scale) for x, y in coords]

    def fill(self, polygon, colour):
        if not polygon.intersects(self.box):
            return
        if not polygon.interiors:
            self.draw.polygon(self._px(polygon.exterior.coords), fill=colour)
            return
        # Holes are cut out of a mask, so what is already drawn inside them stays
        mask = Image.new("L", self.size, 0)
        pen = ImageDraw.Draw(mask)
        pen.polygon(self._px(polygon.exterior.coords), fill=255)
        for ring in polygon.interiors:
            pen.polygon(self._px(ring.coords), fill=0)
        self.image.paste(Image.new("RGB", self.size, colour), (0, 0), mask)

    def outline(self, geom, colour, width=1.0):
        if not geom.intersects(self.box):
            return
        for polygon in shapely.get_parts(geom).tolist():
            for ring in (polygon.exterior, *polygon.interiors):
                self.draw.line(self._px(ring.coords), fill=colour, width=max(1, round(width * self.SS)), joint="curve")

    def label(self, x, y, text, size=11):
        font = _font(size * self.SS)
        (px, py), = self._px([(x, y)])
        left, top, right, bottom = self.draw.textbbox((0, 0), text, font=font)
        px, py = px - (right - left) / 2, py - (bottom - top) / 2
        self.draw.rectangle([px - 3, py - 1, px + right - left + 3, py + bottom - top + 5], fill=(255, 255, 255))
        self.draw.text((px, py), text, fill=INK, font=font)

    def scale_bar(self, metres=20):
        x0, y0 = 14 * self.SS, self.size[1] - 16 * self.SS
        x1 = x0 + metres * self.scale
        self.draw.rectangle([x0 - 6, y0 - 22 * self.SS, x1 + 60 * self.SS, y0 + 8 * self.SS], fill=(255, 255, 255))
        self.draw.line([(x0, y0), (x1, y0)], fill=INK, width=2 * self.SS)
        for x in (x0, x1):
            self.draw.line([(x, y0 - 4 * self.SS), (x, y0 + 4 * self.SS)], fill=INK, width=2 * self.SS)
        self.draw.text((x0, y0 - 20 * self.SS), f"{metres} m", fill=INK, font=_font(12 * self.SS))

    def finish(self):
        return self.image.resize((self.size[0] // self.SS, self.size[1] // self.SS), Image.LANCZOS)


def _titled(image, lines):
    """`image` under a white band with `lines` of text ((text, colour) runs)."""
    font, pad, row = _font(14), 8, 20
    out = Image.new("RGB", (image.width, image.height + pad * 2 + row * len(lines)), "white")
    pen = ImageDraw.Draw(out)
    for k, runs in enumerate(lines):
        x = pad
        for text, colour in runs:
            pen.text((x, pad + k * row), text, fill=colour, font=font)
            x += pen.textlength(text, font=font)
    out.paste(image, (0, pad * 2 + row * len(lines)))
    return out


def _side_by_side(left, right, gap=12):
    out = Image.new("RGB", (left.width + gap + right.width, max(left.height, right.height)), "white")
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    return out


def _fill_of(fp, objectid):
    if fp.unit.startswith("rest"):
        return REST_FILL
    if fp.unit:
        return _unit_colour(objectid)
    return MS_FILL if fp.source == "microsoft" else DVRPC_FILL


def draw_view(path, title, centre, half_w, half_h, px_per_m, base, result, ids, cutters):
    """Before and after, side by side: the base polygons with the OSM
    buildings over them, and the composite."""
    before = Panel(centre, half_w, half_h, px_per_m)
    for fp in base:
        before.fill(fp.geom, MS_FILL if fp.source == "microsoft" else DVRPC_FILL)
    for fp in base:
        before.outline(fp.geom, BLUE if fp.source == "microsoft" else GREEN, 1.6)
    for cutter in cutters:
        before.outline(cutter.geom, RED, 0.9)
    before.scale_bar()

    after = Panel(centre, half_w, half_h, px_per_m)
    shown = [(fp, oid) for fp, oid in zip(result, ids) if fp.geom.intersects(after.box)]
    for fp, oid in shown:
        after.fill(fp.geom, _fill_of(fp, oid))
    for fp, _ in shown:
        after.outline(fp.geom, INK, 1.3)
    named = set()
    for fp, _ in shown:
        name = (fp.cutter.tags.get("name") if fp.cutter is not None else None)
        if name and fp.cutter.key not in named and after.box.contains(fp.geom.representative_point()):
            named.add(fp.cutter.key)
            spot = fp.geom.representative_point()
            after.label(spot.x, spot.y, name)
    after.scale_bar()

    split = sum(1 for fp, _ in shown if fp.unit)
    left = _titled(before.finish(), [
        [(f"{title}: base polygons", INK)],
        [("Microsoft", BLUE), (", shifted into the working frame; ", INK), ("DVRPC fill-in", GREEN),
         ("; ", INK), ("OpenStreetMap buildings", RED), (" (the cutters)", INK)],
    ])
    right = _titled(after.finish(), [
        [(f"Composite: {len(shown)} footprints in view, {split} of them units of cut polygons", INK)],
        [("coloured: units cut along OSM walls; yellow: ground no OSM building covers; "
          "blue and green: uncut Microsoft and DVRPC", INK)],
    ])
    _side_by_side(left, right).save(path)


def draw_overview(path, region, borough, result, ids):
    west, south, east, north = region.bounds
    centre = ((west + east) / 2, (south + north) / 2)
    panel = Panel(centre, (east - west) / 2 + 20, (north - south) / 2 + 20, 0.55)
    for fp, oid in zip(result, ids):
        if fp.unit:
            colour = (235, 120, 40)
        else:
            colour = (70, 110, 200) if fp.source == "microsoft" else (30, 150, 70)
        panel.fill(fp.geom, colour)
    panel.outline(region, (150, 150, 150), 1.0)
    if borough is not None:
        panel.outline(borough, INK, 1.2)
    panel.scale_bar(200)
    counts = Counter("split" if fp.unit else fp.source for fp in result)
    _titled(panel.finish(), [
        [(f"Composite footprints: {len(result)}", INK)],
        [("Microsoft ", (70, 110, 200)), (f"{counts['microsoft']}", INK), ("   DVRPC fill-in ", (30, 150, 70)),
         (f"{counts['dvrpc']}", INK), ("   units of polygons cut along OSM walls ", (235, 120, 40)),
         (f"{counts['split']}", INK), ("   black: borough; grey: fetch extent", INK)],
    ]).save(path)


# ---------------------------------------------------------------- the build


def main():
    cfg = load_config()
    settings = cfg.get("footprints")
    if not settings:
        raise SystemExit(f"{cfg['name']}: the config has no \"footprints\" key; its footprints are "
                         f"data/raw/{cfg['name']}_buildings.geojson as downloaded")
    names = list(settings.get("sources") or [])
    unknown = [n for n in names if n not in LOADERS]
    if unknown or not names:
        raise SystemExit(f"footprints.sources must list some of {sorted(LOADERS)}, not {names}")
    params = footprints.parameters(cfg)
    frame = local_frame(cfg)
    shift = cfg.get("wgs84_to_nad83_m")
    manifest = json.loads(sources.MANIFEST.read_text()) if sources.MANIFEST.exists() else {}

    inputs, layers = [], []

    def note(raw_name, count, role):
        entry = manifest.get(raw_name, {})
        inputs.append({"file": f"data/raw/{raw_name}", "role": role, "features": count,
                       "sha256": sources.sha256_file(sources.RAW / raw_name),
                       "license": entry.get("license"), "credit": entry.get("credit")})

    for k, name in enumerate(names):
        raw_name = f"{cfg['name']}_buildings_{name}.geojson"
        load, is_wgs84 = LOADERS[name]
        collection = json.loads((sources.RAW / raw_name).read_text())
        layers.append((name, load(collection, frame, shift) if is_wgs84 else load(collection, frame)))
        note(raw_name, len(collection["features"]), "base outlines" if k == 0 else "fill-in outlines")
    cutters = []
    if settings.get("split_with_osm"):
        raw_name = f"{cfg['name']}_buildings_osm.json"
        body = json.loads((sources.RAW / raw_name).read_text())
        cutters = footprints.osm_cutters(body, frame, shift)
        note(raw_name, len(body["elements"]), "cut lines and tags")

    ground = render_ground_polygon(cfg)  # what the kept frames show, in lon/lat: the merge keeps what touches it
    region = footprints.local_geometry(ground, frame)
    made = footprints.compose(layers, cutters, region=region, params=params)
    result, base, stats = made.footprints, made.base, made.stats
    features = footprints.features(result, frame)
    ids = [f["properties"]["objectid"] for f in features]
    privacy.assert_no_pii(features)

    # ------------------------------------------------------------ checks on what will be written
    written = [footprints.local_geometry(shapely.geometry.shape(f["geometry"]), frame) for f in features]
    problems = []
    if len(set(ids)) != len(ids) or any(not isinstance(i, int) or not 10**8 <= i < 10**9 for i in ids):
        problems.append("objectids are not unique nine-digit integers")
    invalid = sum(1 for g in written if not g.is_valid)
    if invalid:
        problems.append(f"{invalid} polygons are invalid after rounding")
    smallest = min(g.area for g in written)
    if smallest < params["min_area_m2"] - 0.01:
        problems.append(f"smallest polygon is {smallest:.2f} m2")
    overlap = footprints.worst_overlap(written)
    if overlap > 1e-3:
        problems.append(f"two footprints overlap by {overlap:.4f} m2")
    outside = sum(1 for g in written if not region.intersects(g))
    if outside:
        problems.append(f"{outside} footprints lie outside the fetch extent")
    # Units must tile the polygon they were cut from
    base_area = {(fp.source, fp.src_id, fp.part): fp.geom.area for fp in base}
    units_area = Counter()
    for fp, geom in zip(result, written):
        if fp.unit:
            units_area[(fp.source, fp.src_id, fp.part)] += geom.area
    worst_tiling = max((abs(area - base_area[key]) for key, area in units_area.items()), default=0.0)
    if worst_tiling > 1e-3:
        problems.append(f"the units of a cut polygon differ from it by {worst_tiling:.4f} m2")
    if problems:
        raise SystemExit("composite failed its checks, nothing written: " + "; ".join(problems))

    # ------------------------------------------------------------ numbers
    by_source = Counter(fp.source for fp in result)
    total_m2 = sum(g.area for g in written)
    report = {
        "area": cfg["name"],
        "footprints": len(result),
        "by_source": dict(by_source),
        "inputs": {name: stats["layers"][name] for name in names},
        "fill_in": stats["fill"],
        "split": stats["split"],
        "matched_to_osm": sum(1 for fp in result if fp.cutter is not None),
        "named_from_osm": sum(1 for fp in result if fp.cutter is not None and fp.cutter.tags.get("name")),
        "with_height_attr": sum(1 for fp in result if fp.height_m is not None),
        "area_m2": round(total_m2, 1),
        "smallest_m2": round(smallest, 2),
        "worst_overlap_m2": overlap,
        "worst_tiling_error_m2": worst_tiling,
    }
    borough = None
    if cfg.get("clip_to_city"):
        borough = footprints.local_geometry(city_polygon(), frame)
        shapely.prepare(borough)
        inside = [borough.contains(g.representative_point()) for g in written]
        roof = float(shapely.area(shapely.intersection(shapely.union_all(written), borough)))

        def count_inside(fps):
            return sum(1 for fp in fps if borough.contains(fp.geom.representative_point()))

        report["borough"] = {
            "area_m2": round(borough.area, 1),
            "footprints": sum(inside),
            "by_source": dict(Counter(fp.source for fp, hit in zip(result, inside) if hit)),
            "footprint_m2": round(roof, 1),
            "footprint_share": round(roof / borough.area, 4),
            "raw_polygons": {name: count_inside(fps) for name, fps in layers},
            "base_polygons_before_cutting": count_inside(base),
        }

    # ------------------------------------------------------------ write
    metadata = {
        "description": f"Building footprints for {cfg.get('label', cfg['name'])}: Microsoft outlines, DVRPC "
                       "fill-in" + (", cut along OpenStreetMap walls" if cutters else "")
                       + ". Built by scripts/01b_merge_footprints.py; see src/pixelmedia/footprints.py.",
        "area": cfg["name"],
        "coordinates": "longitude/latitude in the pipeline's working frame (NAD83(2011), written as if WGS84; "
                       "see pixelmedia.datum), " + f"{footprints.COORD_DECIMALS} decimals",
        "wgs84_to_nad83_m": shift,
        "ground_sha256": sources.ground_sha256(ground),
        "ground_bounds_wgs84": [round(v, 6) for v in ground.bounds],
        "inputs": inputs,
        "license_note": "Outlines: Microsoft GlobalMLBuildingFootprints (CDLA-Permissive-2.0; its text, "
                        "https://cdla.dev/permissive-2-0/, must accompany shared copies) and DVRPC (credit required)."
                        + (" Cut lines and osm_* properties: OpenStreetMap, which makes this file a derivative "
                           "database under the ODbL 1.0." if cutters else ""),
        "parameters": params,
        "counts": {k: report[k] for k in ("footprints", "by_source", "fill_in", "split", "matched_to_osm")},
    }
    out = footprints.buildings_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = ('{"type":"FeatureCollection","metadata":' + json.dumps(metadata, ensure_ascii=False)
            + ',"features":[\n' + ",\n".join(json.dumps(f, ensure_ascii=False, separators=(",", ":")) for f in features)
            + "\n]}\n")
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    report["file"] = str(out.relative_to(out.parents[2]))
    report["sha256"] = sources.sha256_file(out)

    audit = area_dir(cfg, "audit")
    audit.mkdir(parents=True, exist_ok=True)
    pictures = []
    for name, title, lon, lat, half_w, half_h, px_per_m in VIEWS:
        e, n = frame.to_local(lon, lat)
        if not region.contains(shapely.Point(e, n)):
            continue  # a view of Media in another area's build
        path = audit / f"footprints_{name}.png"
        draw_view(path, title, (float(e), float(n)), half_w, half_h, px_per_m, base, result, ids, cutters)
        pictures.append(path)
    path = audit / "footprints_overview.png"
    draw_overview(path, region, borough, result, ids)
    pictures.append(path)
    report["pictures"] = [p.name for p in pictures]
    (audit / "footprints_report.json").write_text(json.dumps(report, indent=2) + "\n")

    # ------------------------------------------------------------ say what happened
    print(f"{out.name}: {len(result)} footprints " + ", ".join(f"{k} {v}" for k, v in sorted(by_source.items())))
    for name in names:
        info = stats["layers"][name]
        print(f"  {name}: {info['read']} read, {info['in_region']} in the fetch extent, {info['too_small']} under "
              f"{params['min_area_m2']:g} m2, {info['dropped_as_duplicates']} dropped as second drawings")
    for name, fill in stats["fill"].items():
        print(f"  {name} fill-in: {fill['whole']} polygons the base lacks ({fill['whole_m2']:,.0f} m2), "
              f"{fill['pieces']} uncovered parts of {fill['pieces_from']} others ({fill['pieces_m2']:,.0f} m2); "
              f"{fill['covered'] - fill['pieces_from']} left to the base outline")
    if stats["split"]:
        s = stats["split"]
        print(f"  cut along OSM walls: {s['split']} polygons into {s['units']} units ({s['cutter_units']} following an "
              f"OSM building, {s['rest_units']} of ground OSM does not draw); the largest into {s['largest']}")
        print(f"  matched to an OSM building: {report['matched_to_osm']} ({report['named_from_osm']} named)")
    print(f"  area {total_m2:,.0f} m2; smallest {smallest:.1f} m2; worst overlap {overlap:.2e} m2; "
          f"units against their polygon: {worst_tiling:.2e} m2")
    if "borough" in report:
        b = report["borough"]
        print(f"  in the borough: {b['footprints']} footprints, {b['footprint_m2']:,.0f} m2 = "
              f"{100 * b['footprint_share']:.1f}% of {b['area_m2'] / 1e6:.3f} km2 "
              f"(raw polygons there: " + ", ".join(f"{k} {v}" for k, v in b["raw_polygons"].items()) + ")")
    for p in pictures:
        print(f"  {p.relative_to(audit.parents[2])}")


if __name__ == "__main__":
    main()
