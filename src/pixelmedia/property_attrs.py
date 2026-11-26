"""What each lot and building is: land use, zoning, occupancy and stories.

The original pipeline read one table for this, Philadelphia's property
records (pixelmedia.opa). Delaware County publishes no open equivalent, so
for Media the same questions (what kind of building, how many stories, is
the ground floor a shop) are answered from four open layers. Each fetch_*
function below writes one of them to data/raw/ (scripts/04f_fetch_property.py
runs all four):

<area>_landuse.geojson
    DVRPC Land Use 2023 (Delaware Valley Regional Planning Commission):
    polygons digitized from spring 2023 orthophotos. `lu23cat`/`lu23catn` is
    one of 14 categories, `lu23sub`/`lu23subn` one of 73 subcategories
    ("Residential: Single-Family Detached", "Commercial: Mixed-Use"),
    `lu23dev` a coarse grouping (Residential, "Other Delevoped" as the
    source spells it, Wooded or Vacant, Water), `mixeduse` Y or N. Land use,
    not buildings: no stories, material or year. In Media "Residential:
    Multifamily" is mostly twins and rows, not apartment blocks.
    Licence: DVRPC Data License (credit DVRPC as the source).
<area>_zoning.geojson
    Delaware County's municipal zoning districts, PASDA's copy of January
    2026 ("Delaware County Zoning 202601"). `LABEL` is the district ("ROA"),
    `Legend_Inf` its name ("ROA - Retail, Office, Apartment District"),
    `OVERALL_CA` and `Group_Cate` the county's harmonized categories,
    `Zoning_Dis` the county's key (a municipality number, a dash, the
    district). Field names are cut to ten characters because PASDA publishes
    a shapefile. Zoning is what is permitted, not what is built; its use here
    is to mark the State Street core (Media's ROA district).
    Licence: PASDA metadata "Access_Constraints: None", "Use_Constraints:
    None". The county's own server (gis.delcopa.gov) states no licence and is
    not used. PASDA also offers the layer as a zipped shapefile
    (https://www.pasda.psu.edu/download/delawarecounty/DelawareCounty_Zoning202601.zip),
    which its metadata declares to be in WGS 1984; its datum handling has
    not been checked against this service.
<area>_nsi.geojson
    U.S. Army Corps of Engineers National Structure Inventory, 2026 Base:
    one point per structure with an occupancy type (`occtype`: RES1 single
    family, RES3A duplex, COM1 retail, COM4 office, REL1 church...), a damage
    category (`st_damcat`), stories (`num_story`), a construction class
    (`bldgtype`: W wood, M masonry, S steel, C concrete), foundation type and
    height in feet, floor area (`sqft`), building height in metres, ground
    elevation in feet NAVD88 and the id of the USA Structures footprint it
    was built on (`usastrucid` = BUILD_ID below). A modelled inventory: any
    one record may be wrong, `bldgtype` often is, and `med_yr_blt` is the
    median year built of the census tract, not of the building.
    Licence: none stated on the 2026 pages; a work of a U.S. federal agency.
<area>_structures_usa.geojson
    FEMA / Oak Ridge National Laboratory USA Structures: building outlines of
    about 450 square feet and more with an occupancy class (`OCC_CLS`) and
    primary occupancy (`PRIM_OCC`), `HEIGHT` in metres where known, the
    outline's source and imagery date (epoch milliseconds) and how it was
    validated (`VAL_METHOD`). Around Media 85% of the outlines are from 2012
    imagery (SOURCE "NGA", "Unverified"); the rest were redrawn by ORNL from
    2019 and 2023 imagery.
    Licence: CC BY 4.0.

**Physical attributes only.** These layers also carry what the map must
never hold: the NSI has modelled dollar values and the number of people in
each structure, USA Structures has street addresses and population
estimates, the zoning layer the user names of the staff who edited it. So
every request names its fields (never `outFields=*`), `sources.fetch_features`
refuses a forbidden name before asking and checks every result
(pixelmedia.privacy), and each file is read back and refused if it holds a
property that was not asked for. The NSI API has no field selection: its
reply is trimmed in memory to NSI_FIELDS before anything is written.

Not used, on purpose: Delaware County's parcel polygons and its per-parcel
description (LEGAL2), the only per-lot source of building kind and stories.
The county states no licence for them; whether to use them is the owner's
decision.

Coordinates follow pixelmedia.datum. The DVRPC and PASDA layers are held in
NAD83 projections, so they are requested in EPSG:6565 and unprojected here
(the servers' own lon/lat output sits 0.16 m west and 0.89 m north of that:
measured on both, Nov. 24, 2026). NSI points and USA Structures outlines are
taken as published; their datum is uncertain at the 1 m level and they are
used for what a building is, not where its walls are.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode

from . import privacy, sources
from .projection import is_clipped, render_extent_wgs84, render_ground_polygon

# ---------------------------------------------------------------- land use

DVRPC = "https://arcgis.dvrpc.org/portal/rest/services"
LANDUSE_SERVICE = "planning/dvrpc_landuse_2023"
LANDUSE_FIELDS = ("objectid", "lu23cat", "lu23catn", "lu23sub", "lu23subn", "lu23dev", "mixeduse", "mun_name",
                  "acres")
LANDUSE_LICENSE = (
    "DVRPC Data License (https://catalog.dvrpc.org/dvrpc_data_license.html): \"Recipients of DVRPC digital "
    "files: will credit DVRPC as the source when this data is utilized in analyses, maps, publications, "
    "reports, presentations, and/or other resources and materials\". Catalog entry: \"Use Limitations: "
    "Unrestricted: can be shared internally and externally without data sharing agreement\"; \"License: No "
    "License Provided\"."
)
LANDUSE_CREDIT = "Delaware Valley Regional Planning Commission (DVRPC)"

# ---------------------------------------------------------------- zoning

PASDA = "https://mapservices.pasda.psu.edu/server/rest/services"
ZONING_SERVICE, ZONING_LAYER = "pasda/DelawareCounty", 5
# OBJECTID_1 is the layer's id. Not asked for: created_us and last_edite, the
# shapefile-truncated created_user and last_edited_user (staff user names).
ZONING_FIELDS = ("OBJECTID_1", "Zoning_Dis", "Legend_Inf", "LABEL", "MUNI_NAME", "OVERALL_CA", "Group_Cate")
ZONING_LICENSE = (
    "PASDA metadata for \"Delaware County Zoning\" (originator Delaware County, Pennsylvania; publication "
    "date 202601): \"Access_Constraints: None\", \"Use_Constraints: None\", with a liability disclaimer "
    "(https://www.pasda.psu.edu/uci/FullMetadataDisplay.aspx?file=DelawareCounty_Zoning202601.xml)."
)
ZONING_CREDIT = "Delaware County, Pennsylvania, via PASDA"

# ---------------------------------------------------------------- USA Structures

USA_STRUCTURES = "https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services"
USA_STRUCTURES_SERVICE = "USA_Structures_View"
# Not asked for: PROP_ADDR, PROP_CITY, PROP_ZIP (street address), POP_MEDIAN
# and its bounds (people per building), REMARKS (free text).
USA_STRUCTURES_FIELDS = ("BUILD_ID", "OCC_CLS", "PRIM_OCC", "SEC_OCC", "OUTBLDG", "HEIGHT", "SQMETERS", "SOURCE",
                         "IMAGE_DATE", "PROD_DATE", "VAL_METHOD", "B_CODE", "UUID")
USA_STRUCTURES_LICENSE = (
    "Creative Commons Attribution 4.0 (CC BY 4.0). ArcGIS item 0ec8512ad21e4bb987d7e848d14e7e24: \"This work "
    "is licensed under a Creative Commons by Attribution (CC BY 4.0) license.\""
)
USA_STRUCTURES_CREDIT = "USA Structures: ORNL; FEMA Geospatial Response Office"

# ---------------------------------------------------------------- NSI

NSI_URL = "https://nsi.sec.usace.army.mil/nsiapi/structures"
# The physical description of a structure. Everything else in the reply is
# dropped: dollar values (val_struct, val_cont, val_vehic, fullrep,
# depindex), people (pop2amu65 and its three siblings, students, the
# disability and vulnerability rates, ornl_*), vehicles (vehperunit,
# novehprob, pctlowclr), flood zones (firmzone, zone_sub, static_bfe), and
# cbfips, x, y and grnd_elv_m, which nothing here needs.
NSI_FIELDS = ("fd_id", "bid", "occtype", "st_damcat", "bldgtype", "found_type", "found_ht", "num_story", "sqft",
              "bldheight", "ftprntid", "ftprntsrc", "ftprntsqft", "usastrucid", "source", "med_yr_blt",
              "resunits", "ground_elv")
NSI_LICENSE = (
    "No licence is stated on the NSI 2026 pages; the inventory is a work of a U.S. federal agency (U.S. Army "
    "Corps of Engineers). NSI 2022 FAQ: \"The public version of the NSI is releasable to the general public "
    "as it removes fields that are derived from licensed data.\""
)
NSI_CREDIT = "U.S. Army Corps of Engineers, National Structure Inventory 2026"


def _extent(cfg: dict):
    """(bbox, polygon) the area's layers are fetched for: the ground the kept
    frames see and its bounds for clipped areas, else the render extent and
    no polygon. The same choice sources.fetch_area_features makes."""
    if is_clipped(cfg):
        poly = render_ground_polygon(cfg)
        return list(poly.bounds), poly
    return render_extent_wgs84(cfg), None


def property_names(path) -> list[str]:
    """Every property name used in a GeoJSON file, sorted."""
    names = set()
    for f in json.loads(Path(path).read_text())["features"]:
        names.update(f.get("properties") or {})
    return sorted(names)


def check_fields(path, allowed, fresh: bool = False) -> None:
    """Raise RuntimeError if the GeoJSON file at `path` has a property that
    is not in `allowed` (names compared without regard to case).

    The forbidden list in pixelmedia.privacy holds the names known to be
    sensitive; it cannot know every name a server may send (PASDA's zoning
    layer calls its editor fields created_us and last_edite, which were not
    on it until they were met here). A field list is the stronger rule: the
    file may hold what was asked for and nothing else. With `fresh` (the
    file was written by this run) the file is deleted before raising, so
    the unexpected field is not kept; a file from an earlier run is left
    for a person to look at."""
    path = Path(path)
    known = {str(a).lower() for a in allowed}
    extra = [n for n in property_names(path) if n.lower() not in known]
    if not extra:
        return
    if fresh:
        path.unlink()
    raise RuntimeError(
        f"{path.name} has fields that were not asked for: {extra}. "
        + ("The file was not kept." if fresh else "Delete it to fetch it again.")
    )


def _fetch_layer(cfg, service, layer, suffix, description, fields, **kwargs) -> Path:
    """sources.fetch_area_features with an explicit field list, then
    check_fields on the result (also on a file that was already there)."""
    out = sources.RAW / f"{cfg['name']}_{suffix}.geojson"
    fresh = not out.exists()
    sources.fetch_area_features(cfg, service, layer, suffix, description, out_fields=list(fields), **kwargs)
    check_fields(out, fields, fresh=fresh)
    return out


def fetch_landuse(cfg: dict) -> Path:
    """DVRPC Land Use 2023 polygons that intersect the area's ground, to
    data/raw/<area>_landuse.geojson. Polygons are whole, not cut at the edge.

    The layer is held in EPSG:26918 (NAD83 UTM 18N); out_sr=6565 has the
    server hand over NAD83 state-plane feet, unprojected here (measured:
    identical to its native coordinates to under 0.1 mm, while its
    outSR=4326 is 0.157 m west and 0.894 m north of them). The DVRPC server
    over-reports counts and returns features a little outside an envelope,
    hence the paging by object id, the count check that only warns and the
    local clip (pixelmedia.sources.fetch_features)."""
    return _fetch_layer(
        cfg, LANDUSE_SERVICE, 0, "landuse",
        "DVRPC Land Use 2023: land-use polygons from spring 2023 orthophotos (category, subcategory, "
        "developed class, mixed-use flag, municipality, acres)",
        LANDUSE_FIELDS, base_url=DVRPC, out_sr=6565, paging="oid", oid_field="objectid",
        count_check="warn", clip=True, license=LANDUSE_LICENSE, credit=LANDUSE_CREDIT,
    )


def fetch_zoning(cfg: dict) -> Path:
    """Delaware County zoning districts (PASDA's copy) that intersect the
    area's ground, to data/raw/<area>_zoning.geojson. District polygons are
    large (one per district and municipality) and are kept whole.

    The layer is held in EPSG:6565, so out_sr=6565 returns its coordinates
    untouched (this server's outSR=4326 is 0.157 m west and 0.894 m north
    of them)."""
    return _fetch_layer(
        cfg, ZONING_SERVICE, ZONING_LAYER, "zoning",
        "Delaware County municipal zoning districts, PASDA copy of January 2026 (district, district name, "
        "municipality, harmonized categories; no editor fields)",
        ZONING_FIELDS, base_url=PASDA, server_type="MapServer", out_sr=6565, order_by="OBJECTID_1",
        oid_field="OBJECTID_1", license=ZONING_LICENSE, credit=ZONING_CREDIT,
    )


def fetch_usa_structures(cfg: dict) -> Path:
    """FEMA/ORNL USA Structures outlines that intersect the area's ground,
    to data/raw/<area>_structures_usa.geojson, with the occupancy and
    provenance fields only.

    A federal layer served in Web Mercator: its lon/lat is taken as it is
    (out_sr stays 4326). f=geojson features come without an id on this
    server, so BUILD_ID, the building's own number, is what detects a
    feature arriving twice."""
    return _fetch_layer(
        cfg, USA_STRUCTURES_SERVICE, 0, "structures_usa",
        "FEMA/ORNL USA Structures: building outlines with occupancy class, primary occupancy, height, source, "
        "imagery and production dates and validation method (no address or population fields)",
        USA_STRUCTURES_FIELDS, base_url=USA_STRUCTURES, order_by="OBJECTID", oid_field="BUILD_ID",
        license=USA_STRUCTURES_LICENSE, credit=USA_STRUCTURES_CREDIT,
    )


def trim(features, keep) -> tuple[list[dict], list[str]]:
    """(features holding only the `keep` properties, the names dropped).

    Each feature becomes {"type", "geometry", "properties"} with exactly the
    `keep` names, in that order (None where the source has no value), so
    nothing else a source attaches to a feature survives. A forbidden name
    in `keep` raises ValueError: the keep-list is where a sensitive field
    would be let in."""
    keep = list(keep)
    bad = privacy.forbidden(keep)
    if bad:
        raise ValueError(f"the keep-list asks for forbidden fields: {bad}")
    out, dropped = [], set()
    for f in features:
        props = f.get("properties") or {}
        dropped.update(k for k in props if k not in keep)
        out.append({"type": "Feature", "geometry": f.get("geometry"),
                    "properties": {k: props.get(k) for k in keep}})
    return out, sorted(dropped)


def nsi_ring(bbox) -> str:
    """A [west, south, east, north] box as the closed ring of lon,lat pairs
    the NSI API takes in its `bbox` parameter."""
    west, south, east, north = bbox
    corners = [(west, south), (west, north), (east, north), (east, south), (west, south)]
    return ",".join(f"{lon},{lat}" for lon, lat in corners)


def _inside(features, polygon) -> list[dict]:
    """The Point features that lie in `polygon` (a shapely lon/lat polygon)."""
    from shapely.geometry import Point
    from shapely.prepared import prep

    region = prep(polygon)
    kept = []
    for f in features:
        coords = (f.get("geometry") or {}).get("coordinates") or []
        if (f.get("geometry") or {}).get("type") == "Point" and len(coords) >= 2 and region.covers(Point(coords[:2])):
            kept.append(f)
    return kept


def fetch_nsi(cfg: dict) -> Path:
    """National Structure Inventory points inside the area's ground, with
    the NSI_FIELDS only, to data/raw/<area>_nsi.geojson.

    The API returns every public field of every structure in a ring (one
    request, a few MB for Media) and has no field selection. The reply is
    trimmed in memory (`trim`), checked by privacy.assert_no_pii and only
    then written, so the dollar-value and population fields never touch the
    disk. The ring sent is the bounding box; for clipped areas the points
    are then cut to the ground the kept frames see. Coordinates are the
    API's (EPSG:4326, six decimals), not shifted.

    Like every raw file: skipped if it is on disk, refused if that file was
    fetched for another extent. A reply without structures is an error, not
    an empty file: every area this is run for has buildings, and an empty
    file would be skipped as "already downloaded" ever after."""
    out_name = f"{cfg['name']}_nsi.geojson"
    out = sources.RAW / out_name
    bbox, polygon = _extent(cfg)
    # sources' own skip-or-refuse and write-then-rename (below), so this file
    # behaves like the ones fetch_features writes
    if sources.already_fetched(out_name, bbox):
        check_fields(out, NSI_FIELDS)
        return out
    params = {"bbox": nsi_ring(bbox), "fmt": "fc"}
    try:
        body = sources.get_with_retry(NSI_URL, params, timeout=180).json()
    except ValueError as exc:  # not JSON
        raise RuntimeError(f"NSI: the reply is not JSON ({exc}); nothing written") from None
    received = body.get("features") if isinstance(body, dict) else None
    if not isinstance(received, list) or not received:
        raise RuntimeError(f"NSI: no structures in the reply ({str(body)[:200]}); nothing written")
    features, dropped = trim(received, NSI_FIELDS)
    absent = [k for k in NSI_FIELDS if not any(k in (f.get("properties") or {}) for f in received)]
    if absent:
        print(f"{out_name}: warning: the API no longer sends {absent}; written as null")
    if polygon is not None:
        features = _inside(features, polygon)
        if not features:
            raise RuntimeError(f"NSI: none of the {len(received)} structures lies in the area; nothing written")
    privacy.assert_no_pii(features)
    sources.write_raw(out, json.dumps({"type": "FeatureCollection", "features": features}))
    entry = {
        "description": "USACE National Structure Inventory 2026 Base: structure points with occupancy type, "
                       "damage category, construction class, foundation, stories, floor area, height and "
                       "footprint ids (trimmed to the physical fields; no dollar-value, population, vehicle "
                       "or flood-zone fields)",
        "query_url": f"{NSI_URL}?{urlencode(params, safe=',')}",
        "bbox_wgs84": list(bbox),
        "feature_count": len(features),
        "downloaded_count": len(received),
        "fields_kept": list(NSI_FIELDS),
        "fields_dropped": dropped,
        "coordinates": "as published by the API (EPSG:4326 points, six decimals); not shifted",
        "license": NSI_LICENSE,
        "credit": NSI_CREDIT,
    }
    if absent:
        entry["fields_absent"] = absent
    if polygon is not None:
        entry["clip"] = ("kept the points inside the ground the kept frames see "
                         "(pixelmedia.projection.render_ground_polygon)")
    sources.record(out_name, entry)
    extra = f" (downloaded {len(received)})" if len(features) != len(received) else ""
    print(f"{out_name}: {len(features)} features{extra}")
    return out
