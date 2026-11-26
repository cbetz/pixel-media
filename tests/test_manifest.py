"""data/raw/MANIFEST.json as a whole: what every entry has to record.

Each fetch script writes its own entries (pixelmedia.sources.record), and
each has its own tests. These read the manifest the repository tracks, so
that an entry written by any script, or by hand, without a licence or a
credit line is caught wherever it came from: the map's credits are built
from this file, and a source without terms on record cannot be published.

The raw files themselves are not tracked. The one check that reads them
(a derived file against the file it was derived from) covers the files that
are on this machine and is skipped when none is.
"""

import json

import pytest

from pixelmedia import sources
from pixelmedia.projection import REPO_ROOT

RAW = REPO_ROOT / "data" / "raw"
MANIFEST = RAW / "MANIFEST.json"
# An entry for which nothing was downloaded says so in its licence and may
# leave the credit empty (the empty trees file: Media has no tree inventory)
NOTHING_DOWNLOADED = "not applicable"


def missing_terms(manifest: dict) -> dict:
    """{key: what is wrong} for the entries without usable terms: no
    "license" key or an empty one; no "credit" key; an empty credit on an
    entry that did download something."""
    problems = {}
    for key, entry in manifest.items():
        if not isinstance(entry, dict):
            problems[key] = "not an object"
            continue
        licence = entry.get("license")
        if "license" not in entry:
            problems[key] = "no license key"
        elif not isinstance(licence, str) or not licence.strip():
            problems[key] = "license is empty"
        elif "credit" not in entry:
            problems[key] = "no credit key"
        elif entry["credit"] is None or entry["credit"] == "":
            if not licence.lower().startswith(NOTHING_DOWNLOADED):
                problems[key] = "credit is empty"
        elif not isinstance(entry["credit"], str):
            problems[key] = "credit is not text"
    return problems


def test_the_rule_on_made_up_entries():
    good = {"description": "x", "license": "Public domain", "credit": "U.S. Census Bureau"}
    manifest = {
        "a.geojson": good,
        "trees.geojson": {"license": "not applicable: no data was downloaded", "credit": None},
        "no_license.geojson": {"description": "x", "credit": "Someone"},
        "empty_license.geojson": {"license": "  ", "credit": "Someone"},
        "null_license.geojson": {"license": None, "credit": "Someone"},
        "no_credit.geojson": {"license": "ODbL"},
        "null_credit.geojson": {"license": "ODbL", "credit": None},
        "blank_credit.geojson": {"license": "ODbL", "credit": ""},
        "odd_credit.geojson": {"license": "ODbL", "credit": ["a", "b"]},
        "not_an_entry": "text",
    }
    assert missing_terms(manifest) == {
        "no_license.geojson": "no license key", "empty_license.geojson": "license is empty",
        "null_license.geojson": "license is empty", "no_credit.geojson": "no credit key",
        "null_credit.geojson": "credit is empty", "blank_credit.geojson": "credit is empty",
        "odd_credit.geojson": "credit is not text", "not_an_entry": "not an object"}
    assert missing_terms({}) == {}


def test_every_manifest_entry_has_a_licence_and_a_credit():
    # Two entries had neither until the Phase A review (the boundary and the
    # LiDAR tile list); nothing checked the manifest as a whole
    manifest = json.loads(MANIFEST.read_text())
    assert len(manifest) >= 50, "the manifest lost entries"
    assert missing_terms(manifest) == {}
    # exactly the entries that say nothing was downloaded go without a credit line
    uncredited = sorted(k for k, e in manifest.items() if not e.get("credit"))
    assert uncredited == sorted(k for k, e in manifest.items() if e["license"].lower().startswith(NOTHING_DOWNLOADED))


def test_every_manifest_entry_says_what_it_is_and_when_it_was_fetched():
    manifest = json.loads(MANIFEST.read_text())
    undescribed = sorted(k for k, e in manifest.items() if not str(e.get("description") or "").strip())
    undated = sorted(k for k, e in manifest.items() if not e.get("fetched_at"))
    assert undescribed == [] and undated == []


def test_derived_files_were_made_from_the_files_that_are_on_disk():
    # An entry with "derived_from" names its source file and that file's
    # SHA-256 at the time. If the source is replaced (a re-fetch, an edit, a
    # migration that forgot the derived entry), the two no longer belong
    # together, and the scripts that check this refuse to run
    manifest = json.loads(MANIFEST.read_text())
    derived = {k: e["derived_from"] for k, e in manifest.items() if isinstance(e.get("derived_from"), dict)}
    assert all(set(d) >= {"file", "sha256"} for d in derived.values())
    on_disk = {k: d for k, d in derived.items() if (RAW / d["file"]).is_file()}
    if not on_disk:
        pytest.skip("none of the raw files the manifest's derived entries name is on this machine")
    stale = {k: d["file"] for k, d in on_disk.items() if sources.sha256_file(RAW / d["file"]) != d["sha256"]}
    assert stale == {}
    # ... and each source has an entry of its own
    assert sorted(d["file"] for d in derived.values() if d["file"] not in manifest) == []
