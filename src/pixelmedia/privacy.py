"""Field names that must never reach data/raw, and the check that enforces it.

The map draws buildings, streets and trees. Nothing it draws needs to know
who owns a property, what it sold for, what it is assessed at, where the
owner's mail goes or how many people are inside. Several of the layers this
pipeline can query carry exactly that next to the physical attributes it
does use:

- county parcel and assessment layers: owner names, mailing addresses, sale
  and tax figures, deed references, links to the owner's record page, the
  free-text legal description (which sometimes embeds a name) and the
  usernames of the staff who edited each row;
- the USACE National Structure Inventory: modelled dollar values, the number
  of people in each structure by day and night, school enrolment, and
  disability, vehicle-access and social-vulnerability rates;
- FEMA/ORNL USA Structures: the property's street address and a population
  estimate per building;
- Philadelphia's OPA table (the original pipeline): the same owner, mailing,
  sale and tax columns, plus `exterior_condition`, excluded by editorial
  rule: the map does not encode vacancy or condition, which would stigmatize
  blocks.

So every fetch names the fields it wants (never `outFields=*` on a
property-like layer), and `assert_no_pii` refuses a result that carries a
forbidden name anyway, before anything is written. `sources.fetch_features`
and `sources.fetch_carto` call it on every download; fetchers that talk to
other APIs (the NSI has no field selection) trim the response to an explicit
keep-list and then call it themselves.

Matching is by field name only (`fnmatch`, case-insensitive, also tried on
the part after the last "." so "parcels.OWNER1" is caught). A name list can
not be complete: it is a backstop for the names these sources are known to
use, not a substitute for an explicit field list. Site addresses as such are
not forbidden (OPA's `location` is the join key of the Philadelphia facade
code); the address fields named here are the ones the Media sources carry
and the port spec says to drop.

A pattern broad enough to be useful will sooner or later hit a harmless name.
Put that exact name in ALLOWED, with the reason, rather than narrowing the
pattern.
"""

from __future__ import annotations

from fnmatch import fnmatch

FORBIDDEN_PATTERNS = [
    # People: owners, where their mail goes, how to reach them
    "*owner*",
    "mail*",
    "applicant*",
    "grantor*",
    "grantee*",
    "*phone*",
    "*email*",
    # ... and the staff accounts that edited a row (ArcGIS editor tracking).
    # The two prefixes are created_user and last_edited_user as a shapefile
    # cuts them to ten characters: PASDA's copy of the county zoning layer
    # calls them created_us and last_edite
    "createdby",
    "created_by",
    "modifiedby",
    "modified_by",
    "updated_by",
    "created_us*",
    "last_edite*",
    "creator",
    "editor",
    # Money: sales, tax, assessment, modelled dollar values (NSI val_struct,
    # val_cont, val_vehic, fullrep and its depreciation index)
    "*sale*",
    "tax*",
    "assess*",
    "*value*",
    "val_*",
    "fullrep",
    "depindex",
    "exempt*",
    "homestead*",
    # Deed and record references, and keys or links that lead to the
    # owner's record (county PARID, CLICKTHROU, LEGAL2 and LEGAL3)
    "book_and_page",
    "registry_number",
    "cross_reference",
    "recording_date",
    "deed*",
    "parid",
    "clickthrou*",
    "legal*",
    # Street addresses of individual properties (USA Structures, county ADRCAT)
    "prop_addr",
    "prop_city",
    "prop_zip",
    "adrcat",
    # Occupants: people per structure (NSI pop2amu65..., USA Structures
    # POP_MEDIAN..., and the NSI's copy of the latter, ornl_med, ornl_low and
    # ornl_hgh), enrolment, and the disability, vehicle-access and
    # social-vulnerability rates the NSI attaches to every structure
    "pop2*",
    "pop_*",
    "ornl_*",
    "students",
    "o65disable",
    "u65disable",
    "creprcnt",
    "crerank",
    "novehprob",
    "vehperunit",
    # Condition (editorial rule, see the module docstring)
    "exterior_condition",
]

# Exact names (lower case) that a pattern above would catch but that are
# harmless.
# - val_method: USA Structures' VAL_METHOD says how a footprint was validated
#   ("Automated", "Unverified"); it is not a dollar value.
# - last_edited_date: when a row was last edited, the timestamp ArcGIS keeps
#   beside last_edited_user. "last_edite*" has to catch the user name in its
#   shapefile spelling, where the two differ by nothing (last_edite and
#   last_edi_1), so only the full name of the date is let through.
ALLOWED = ("val_method", "last_edited_date")


def _is_forbidden(name) -> bool:
    low = str(name).strip().lower()
    for candidate in {low, low.rsplit(".", 1)[-1]}:
        if candidate in ALLOWED:
            continue
        if any(fnmatch(candidate, p) for p in FORBIDDEN_PATTERNS):
            return True
    return False


def forbidden(names) -> list[str]:
    """The names that are on the forbidden list, in the order given and
    spelled as given (matching ignores case)."""
    out = []
    for n in names:
        if _is_forbidden(n) and n not in out:
            out.append(n)
    return out


def _rows(data):
    """Attribute dicts of a FeatureCollection, a list of features (GeoJSON
    "properties" or Esri "attributes") or plain rows, or {"rows": [...]}."""
    if isinstance(data, dict):
        if data.get("type") == "Feature":
            items = [data]
        elif "features" in data or "rows" in data:
            items = list(data.get("features") or []) + list(data.get("rows") or [])
        else:
            # Passing silently here would turn a mis-shaped argument into "no PII found"
            raise TypeError("expected a FeatureCollection, a list of features or {'rows': [...]}")
    else:
        items = list(data)
    for item in items:
        if not isinstance(item, dict):
            raise TypeError(f"expected a feature or a row, got {type(item).__name__}")
        if "properties" in item or item.get("type") == "Feature":
            yield item.get("properties") or {}
        elif isinstance(item.get("attributes"), dict):
            yield item["attributes"]
        else:
            yield item


def assert_no_pii(data) -> None:
    """Raise ValueError if any feature or row has a forbidden field.

    `data` is a GeoJSON FeatureCollection, a list of features, or Carto-style
    JSON ({"rows": [...]}). Every row is checked, not just the first:
    GeoJSON features need not share one set of properties."""
    keys = set()
    for row in _rows(data):
        keys.update(row)
    bad = forbidden(sorted(keys, key=str))
    if bad:
        raise ValueError(f"forbidden fields (personal, money, address or condition data): {bad}")
