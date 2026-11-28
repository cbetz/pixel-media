"""Build the file of public places that the map page answers from (viewer/places.js).

Nothing is drawn on the map for a place. A visitor who clicks or taps the courthouse, or asks for it
by name in the search box, is shown a thin line round it and a small card; a click on a home, a lawn
or a street does nothing. The page decides which it is from one file, in which every listed place has
the map pixels that are its own. This script makes that file for one cut of the map
(pixelmedia.places says how).

It reads
  config/media_places.json         the list, kept by hand: no place comes from data by itself
  config/media_places_notes.toml   the owner's notes, laid over the list (names as the owner says
                                   them, a sentence, places to hide or add, and the dated word that
                                   a building is not a home)
  output/media/tiles/<version>/, output/media/overlays/<version>/ and the scene the cut was drawn
  from (output/media/frozen_src/<version>/), and from data/raw the outlines of parks and burial
  grounds, the street names, and the layers that say which buildings are homes.

A listed building that a data source calls a home answers only when the notes carry not_a_home for
it; until then it is held back, and the script prints which. Nothing about homes is written into the
file: a place that is held back is simply not in it.

Output, in output/media/places/<version>/:
  places.json              the file the page reads; the same bytes for the same inputs
  places_build.json        the counts and the checks, and the sha256 of the list, of the notes and of
                           places.json as they were at this build (not for the site: the site's
                           assembly, scripts/45_build_site.py, reads it and refuses a places.json that
                           is not the one this build wrote, or that is older than the list or the notes)
  places_for_the_owner.md  the list in plain words, for the owner to read (not for the site)
The build stops, and writes nothing, when the list or the notes hold something they must not, when
the scene on disk is not the one the cut was drawn from, or when a check on the file as written does
not hold (a px of a place on a building that is not listed for it, a px past drawn ground, a text
that holds an address or a word the site's pages may not carry).

Usage: .venv/bin/python scripts/36b_build_places.py --version v1 [--dry-run]
"""

import argparse
import ast
import datetime
import gzip
import hashlib
import json
import time
from pathlib import Path

from pixelmedia import places as pl
from pixelmedia.projection import REPO_ROOT

LIST = REPO_ROOT / "config" / "media_places.json"
NOTES = REPO_ROOT / "config" / "media_places_notes.toml"
FILES = ("places.json", "places_build.json", "places_for_the_owner.md")


def forbidden_site_words(repo=REPO_ROOT) -> tuple:
    """The words the site's pages may not carry: the site script's own tuple, read (not run) from it."""
    src = (Path(repo) / "scripts" / "45_build_site.py").read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "FORBIDDEN_IN_PAGES" for t in node.targets):
            words = tuple(ast.literal_eval(node.value))
            if len(words) >= 10:
                return words
    raise SystemExit("the site script's list of words the pages may not carry was not found (scripts/45_build_site.py)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="the cut the places are for (a folder of output/media/tiles/)")
    ap.add_argument("--dry-run", action="store_true", help="build and check; write nothing")
    ap.add_argument("--list", type=Path, default=LIST, help="the hand-kept list (default: config/media_places.json)")
    ap.add_argument("--notes", type=Path, default=None,
                    help="the owner's notes (default: config/media_places_notes.toml, where it is on disk)")
    ap.add_argument("--month", default=None, help="this month as YYYY-MM, for the notes' dates (default: the clock's)")
    ap.add_argument("--root", type=Path, default=REPO_ROOT,
                    help="the folder that holds output/ (the cut in, the places out); default: the repository")
    ap.add_argument("--raw", type=Path, default=None, help="the folder of downloaded data (default: data/raw)")
    args = ap.parse_args(argv)

    t0 = time.time()
    month = args.month or datetime.date.today().strftime("%Y-%m")
    notes_path = args.notes if args.notes is not None else (NOTES if NOTES.exists() else None)
    try:
        forbidden = forbidden_site_words()
        listing = pl.read_list(args.list)
        notes = None
        if notes_path is not None:
            notes = pl.read_notes(notes_path, {p["list_name"] for p in listing["places"]}, forbidden, month)
        inp = pl.load_inputs(args.version, args.root, args.raw)
        ground_files = sorted({p["ground"]["file"] for p in listing["places"] if p["ground"]})
        result = pl.build(inp, listing, notes, forbidden, ground_files)
    except pl.Refused as e:
        raise SystemExit(f"REFUSED: {e}")
    report, data = result["report"], result["data"]
    report["notes"] = {"file": str(notes_path) if notes_path else None, "blocks": notes["blocks"] if notes else 0,
                       "warnings": notes["warnings"] if notes else []}
    report["places_json"]["gzip9_bytes"] = len(gzip.compress(data, 9, mtime=0))
    # What this build was made from, by their bytes: a list or notes changed afterwards (a place hidden, a
    # building signed or no longer signed) make this file stale, and the site's assembly must be able to tell
    report["inputs"] = {"list_sha256": hashlib.sha256(Path(args.list).read_bytes()).hexdigest(),
                        "notes_sha256": hashlib.sha256(Path(notes_path).read_bytes()).hexdigest() if notes_path else None}

    print(f"map version {report['map_version']}: {report['places']} places answer ({report['building_places']} "
          f"buildings, {report['grounds']} grounds), {report['px']['building_places'] + report['px']['grounds']:,} px, "
          f"{report['px']['share_of_the_canvas_pct']} % of the canvas")
    print(f"the id map fits the published building mask at {report['fit_of_the_id_map']['overlap_both_over_either']} "
          f"(refused under {pl.MIN_FIT})")
    held = report["held_back_because_a_source_calls_the_building_a_home"]
    if held:
        print(f"held back, {len(held)}: a data source calls the building a home, and the notes do not say it is none: "
              + "; ".join(held))
    for name, when in report["signed_not_a_home"].items():
        print(f"answers on the owner's word that it is not a home ({when}): {name}")
    if result["hidden"]:
        print("hidden by the notes: " + "; ".join(result["hidden"]))
    for name, n in report["added_by_the_notes"].items():
        print(f"ADDED by the notes, on no source's word: {name} ({n if n == 'a ground' else f'{n} scene building(s)'})")
    for name, n in report["buildings_joined_by_the_notes"].items():
        print(f"JOINED by the notes: {n} more scene building(s) to {name}; a not_a_home line of that place covers them too")
    for w in report["notes"]["warnings"]:
        print("warning:", w)
    print("the checks on the file as written (0 is asked of every one but those marked):")
    for k, v in report["checks"].items():
        mark = "   (counted, not a fault)" if k in pl.COUNTED_NOT_FAULTS or k == "share_of_the_canvas_pct" else ""
        print(f"  {k}: {v}{mark}")
    print(f"places.json: {report['places_json']['bytes']:,} bytes ({report['places_json']['gzip9_bytes']:,} gzip), "
          f"sha256 {report['places_json']['sha256']}")
    if args.dry_run:
        print(f"dry run: nothing written ({time.time() - t0:.1f} s)")
        return
    out = args.root / "output" / "media" / "places" / report["map_version"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "places_build.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    (out / "places_for_the_owner.md").write_text(pl.owner_list(result, listing))
    # The file the page reads last, whole or not at all
    part = out / ".places.json.part"
    part.write_bytes(data)
    part.replace(out / "places.json")
    print(f"written: {out} ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
