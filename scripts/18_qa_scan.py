"""QA gate before the GPU drawing: needles, stadiums, LiDAR fallbacks,
LiDAR structures.

Reads the area's scene(s), its footprint file and its QA file, runs the
needle scan (pixelmedia.qa_scan) and lists the footprints treated as
stadiums. Every hit should be checked against the aerial before paying for a
drawing (structures too: the 20 largest are listed, since sheds, trailer
rows and billboards are the likely false positives). A hit that turns out to
be real goes into config/qa_exceptions.json with what was checked.

The footprint file is pixelmedia.footprints.buildings_path(cfg): for Media
the composite data/processed/<area>_buildings.geojson, whose footprints are
described by source, source id, the source's own height and the
OpenStreetMap name; for a config without "footprints" the single downloaded
layer data/raw/<area>_buildings.geojson, described by address and the City's
two heights in feet, as before.

The needle thresholds come from the config's "qa" block where it sets them
(qa_scan.needle_thresholds) and are written into the report; the printed
summary names all four (the size cap, the height, the jump and the ratio),
and says of a needle that is a stack how many prisms were judged as one.

Where pixelmedia.roofs shaped the buildings ("building_shapes": "roofs"), the
scan also says what the roofs decided, from the scene build's QA file, so
that whoever checks the hits sees it beside them: the parts by kind, what
each building stands on, why footprints were left out and pieces of roof not
added ("a tree, no roof", "inside a reviewed round plan", "evergreen", ...),
the levels absorbed, brought down or removed, the buildings newer than the
photo, and what became of every reviewed entry (roof shapes, photo
overrides, exclusions, part caps). The same goes into the report under
"roofs" (roofs_summary); a scene that was not shaped by the roofs module is
scanned and reported exactly as before. A flight strip whose sun the shadow
step could not tell (the build's "shadows_strips_without_enough_shadows") is
said here too, as a warning: the relit photo wants a look there.

Writes output/<area>/qa_scan.json.
Usage: PM_AREA=media_borough .venv/bin/python scripts/18_qa_scan.py
"""

import json

from pixelmedia import footprints
from pixelmedia.projection import REPO_ROOT, area_dir, load_config
from pixelmedia.qa_scan import footprint_label, needle_thresholds, scan_report
from pixelmedia.scenes import scene_paths

# What the scene build's QA file says of the roofs, as the scan carries it into its own report
ROOFS_KEYS = ("roofs_buildings", "roofs_parts_by_kind", "roofs_base_from", "roofs_dropped_why", "roofs_rejected_why",
              "roofs_flags", "roofs_new_since_photo", "roofs_new_since_photo_by_rule", "roofs_shapes",
              "roofs_photo_overrides", "roofs_dropped_reviewed", "roofs_parts_capped_reviewed")


def roofs_summary(qa):
    """What pixelmedia.roofs and the reviewed lists decided, from the scene
    build's QA ({key: value} of ROOFS_KEYS where the QA holds them), or None
    for a scene the roofs module did not shape."""
    if qa.get("building_shapes") != "roofs":
        return None
    return {key: qa[key] for key in ROOFS_KEYS if key in qa}


def counted(counts):
    """{"body": 3, "gable": 2} as "body 3, gable 2", the largest first."""
    return ", ".join(f"{k} {v}" for k, v in sorted((counts or {}).items(), key=lambda kv: (-kv[1], str(kv[0])))) or "none"


def roofs_lines(roofs):
    """The printed lines for roofs_summary's result."""
    flags = roofs.get("roofs_flags") or {}
    shapes = roofs.get("roofs_shapes") or []
    overrides = roofs.get("roofs_photo_overrides") or {}
    by_rule = roofs.get("roofs_new_since_photo_by_rule")
    lines = [
        f"roofs: {roofs.get('roofs_buildings')} buildings; parts {counted(roofs.get('roofs_parts_by_kind'))}; "
        f"base from {counted(roofs.get('roofs_base_from'))}",
        f"  left out: {counted(roofs.get('roofs_dropped_why'))}; pieces of roof not added: "
        f"{counted(roofs.get('roofs_rejected_why'))}",
        f"  levels on {flags.get('crowns', 0)} building(s) absorbed as crowns, {flags.get('lowered', 0)} brought down, "
        f"{flags.get('needles', 0)} removed as needles",
        f"  new since the photo: {roofs.get('roofs_new_since_photo')}"
        + (f" ({by_rule} by the rule alone)" if by_rule is not None else ""),
        f"  reviewed: {sum(1 for s in shapes if s.get('applied'))} of {len(shapes)} roof shape(s) applied; "
        f"{len(overrides)} photo override(s), {sum(1 for o in overrides.values() if o.get('was') != o.get('now'))} "
        f"against the rule; {sum(len(v) for v in (roofs.get('roofs_dropped_reviewed') or {}).values())} building(s) "
        f"left out by an exclusion; {sum((roofs.get('roofs_parts_capped_reviewed') or {}).values())} part(s) cut by "
        "a cap",
    ]
    for shape in shapes:
        measures = ", ".join(f"{key} {shape[key]}" for key in ("standing", "foot_m", "tower_m", "peak_m", "peak_off_m")
                             if shape.get(key) is not None)
        lines.append(f"    {shape.get('kind')} {shape.get('name')}: building {shape.get('building')}"
                     + (f", {measures}" if measures else "") + ("" if shape.get("applied") else " (NOT applied)"))
    for name, hit in overrides.items():
        lines.append(f"    photo override {name}: building {hit.get('building')} "
                     f"{'newer than' if hit.get('now') else 'in'} the photo (the rule: "
                     f"{'newer' if hit.get('was') else 'in the photo'})")
    return lines


def main():
    cfg = load_config()
    name = cfg["name"]
    # Render tiles overlap, so the same part appears in several scenes
    parts = {}
    for rel in scene_paths(cfg):
        for b in json.loads((REPO_ROOT / rel).read_text())["buildings"]:
            parts[str(b["id"])] = b
    path = footprints.buildings_path(cfg)
    props = {str(f["properties"]["objectid"]): f["properties"] for f in json.loads(path.read_text())["features"]}
    # The composite's features say where each outline is from; a single
    # downloaded layer has the City's address and height fields instead
    composite = any("src_id" in p for p in props.values())
    qa = json.loads((REPO_ROOT / "data" / "processed" / f"{name}_qa.json").read_text())
    thresholds = needle_thresholds(cfg)

    report = scan_report(name, parts, props, qa, thresholds, composite)
    roofs = roofs_summary(qa)
    if roofs is not None:
        report["roofs"] = roofs
    unsure = qa.get("shadows_strips_without_enough_shadows")
    if unsure:
        report["shadows_strips_without_enough_shadows"] = unsure
    out = area_dir(cfg, "qa_scan.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    needles, structures = report["needles"], report["structures"]
    # a ratio of 1 leaves the jump as the only test (qa_scan: "needle_min_ratio")
    ratio = (f" and more than {thresholds['min_ratio']:g} times as tall" if thresholds["min_ratio"] > 1
             else "; no ratio asked")
    print(f"{len(parts):,} parts; {len(needles)} needle(s) (under {thresholds['max_m2']:g} m², "
          f"{thresholds['min_h_m']:g} m or taller, {thresholds['min_jump_m']:g} m over what is around{ratio}); "
          f"stadiums: {', '.join(footprint_label(s) for s in report['stadiums']) or 'none'}; "
          f"{report['lidar_fallback_single_height']} LiDAR fallbacks")
    for n in needles:
        stack = f", a stack of {n['prisms']} prisms" if n.get("prisms") else ""
        print(f"  needle {n['id']} {footprint_label(n)}: {n['h_m']:.1f} m beside {n['neighbor_max_m']:.1f} m, "
              f"{n['area_m2']} m²{stack}")
    print(f"{structures['count']} structure(s); largest:")
    for t in structures["top_by_area"]:
        print(f"  {t['id']}: {t['h_m']} m, {t['area_m2']} m² at {t['local_xy']}")
    if roofs is not None:
        for line in roofs_lines(roofs):
            print(line)
    if unsure:
        print(f"WARNING: the shadow step could not tell the sun of strip(s) {', '.join(str(s) for s in unsure)} of "
              "the photo (too few shadows): look at the relit ground there")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
