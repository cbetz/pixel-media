"""Facade records for a town with no open property records (Media Borough).

Philadelphia's facades come from one table, the City's property records:
pixelmedia.facades turns a record into a wall color, a window grid and
storefront, porch and cornice bands. Delaware County publishes no open
equivalent, so here the record is worked out per footprint from what was
already fetched, every join by geometry (no addresses, no owners):

  land use   DVRPC Land Use 2023 (<area>_landuse.geojson): what the lot is
             used for. It covers every footprint and is right at the lot
             level (every church checked sits on "Institutional:
             Religious"), so it decides the kind of building wherever it
             names one.
  zoning     the county's districts (<area>_zoning.geojson), matched on
             municipality plus label: the State Street core (config
             "core_zones", Media's ROA district) and a last resort.
  NSI        National Structure Inventory points (<area>_nsi.geojson):
             occupancy type and stories. Modelled, and wrong often enough
             (the fire house is "retail" plus "duplex", the water tanks are
             eight-story offices) that it only refines a vague land use
             ("Commercial: General") and tells a twin from a single house.
  USA        FEMA/ORNL USA Structures outlines (<area>_structures_usa
             .geojson): an occupancy class, largely the same modelling as
             NSI; used where no NSI point lies in the footprint.
  OSM        tags of the OpenStreetMap building a footprint follows
             (composite properties osm_building, osm_amenity, osm_levels,
             plus shop, office, tourism and the like from the raw extract
             by osm_id). Mapped by people: where a tag is specific it wins.
  streets    <area>_streets.geojson, road classes only (ROAD_CLASSES): the
             street-facing walls, where porch and storefront bands go.
  landmarks  a small reviewed file (config/media_landmarks.json): use,
             material or stories of named landmarks, by longitude/latitude.
             Entries that must not be published are in a file of the same
             name that git ignores (config/local/), read after it.

The order of care is use first, then stories, then color: a storefront on a
house or a blank wall on the main street shows; a wrong shade of brick does
not. So a storefront needs positive evidence, every building but sheds,
garages and tanks gets windows, and wall colors are honest guesses: typical
for the kind of building, varied by a hash of the id, never surveyed.

    layers = facade_attrs.load_layers(cfg)
    items = [{"id": ..., "geom": shapely polygon (local m), "props": the footprint's properties,
              "h": roof height m, "eave": eave height m or None, "form": "flat" | "pitched" | "mixed" | None}, ...]
    recs = facade_attrs.records(items, layers, facade_attrs.params(cfg))
    recs[i]["facade"]      # facades.compact(...): the scene building's "facade"
    recs[i]["color"]       # the wall color, for the scene building's "color"
    facade_attrs.building_fields(recs[i], parts, p)   # what each part of the building gets (pixelmedia.roofs
                                                      # parts: "body", "block", "gable", "roof", "spire"), each
                                                      # wall fitted to its own height; scene_fields for one part
    qa = facade_attrs.summary(recs)     # facade_match_rate, counts by style, material and source

Config (all optional, under "facade_attrs"; see DEFAULTS for every key and
the measurement behind each number):
    "core_zones": [["Media Borough", "ROA"]]     the main-street core
    "landmarks": "config/media_landmarks.json"   the reviewed landmark file
    "lidar_additions": true           a building the LiDAR found alone takes the record of the footprint
                                      building it lies along, plain when it is an annex of it: under its
                                      eaves and low, a podium or a court (annex_wall_share)
    "inventory_storefronts": "flat"   shopfronts that only the inventories vouch for: flat roofs only
    "neutral_paint_m2": 300           large painted buildings in the neutral paint colors
    "eave_offset_m": 0.5              meters added to a wall's height before it is judged (stories, shed or
                                      building), for roofs whose base is the ground at the visible walls;
                                      what is drawn keeps the real height
    "house_window_wall_m": 1.9        a house's wall from this height up to window_wall_m carries one row
                                      of windows instead of being plain (the same roofs: window_wall_m
                                      less the offset)
The last five default to what the records were before the review of Nov. 24, 2026 (false, true, none, 0,
none).

Everything here is a pure function of its arguments except the loaders
(load_buildings, load_layers, for_area), and nothing is random: the same
inputs give the same records, whatever order the buildings come in.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import facades
from .projection import REPO_ROOT, local_frame

# Streets and roads proper, what a building's front faces: ROADS of
# scripts/04h_fetch_streets.py (a test keeps the two lists equal). The
# streets file also holds driveways, parking aisles, footways and paths,
# three lines in four, and a driveway beside a house is nearer than the
# street in front of it.
ROAD_CLASSES = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
                "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
                "pedestrian", "busway", "bus_guideway", "road")

# OpenStreetMap tags read from the raw building extract, by key. Nothing
# else is: the extract also holds addresses, phone numbers and web sites.
OSM_KEYS = ("building", "amenity", "shop", "office", "tourism", "parking", "building:levels")

SOURCES = ("osm", "landuse", "nsi", "usa", "zoning")

# What a building is, as finely as the look needs, and the family each use
# belongs to (two sources "disagree" when their families differ)
FAMILY = {
    "house": "residential", "residential": "residential", "apartment": "residential",
    "mixed": "commercial", "retail": "commercial", "office": "commercial", "commercial": "commercial",
    "lodging": "commercial",
    "worship": "institutional", "school": "institutional", "civic": "institutional", "medical": "institutional",
    "institutional": "institutional", "recreation": "institutional",
    "industrial": "industrial", "utility": "industrial",
    "parking": "parking",
    "outbuilding": "outbuilding",
}

DEFAULTS = {
    # --- stories
    # One story of wall. Stories = wall height / floor_m, rounded: a
    # two-story house has eaves near 6 to 7 m above the low side of its
    # site, a three-story one 9.5 to 10.5 m
    "floor_m": 3.2,
    # A house has two stories from this wall (eave) height and three from
    # the second. Set on the borough's houses: 4.7 m and 9.0 m are the 13th
    # and 86th percentiles of their eave heights (pixelmedia.roofs as it
    # stood on Nov. 24, 2026; 1,068 houses), which reproduces the shares of
    # the county's parcel descriptions as the research counted them (13 %
    # one to one and a half stories, 72 % two to two and a half, 15 % three
    # or more). Dividing by floor_m alone would put the second step at 8.0 m
    # and draw three rows of windows on Media's two-and-a-half-story
    # Victorians, whose attic knee walls lift the eaves to 7.5 to 9 m.
    "house_story_walls_m": [4.8, 9.0],
    # With no eave height given, a house's stories are counted on its roof
    # height less this: the middle of a pitched roof stands half its rise
    # above the eaves, and the rise of Media's house roofs is 2.4 m at the
    # median. (Not taken off a roof known to be flat.)
    "pitch_allowance_m": 1.2,
    "institutional_floor_m": 4.0,  # schools, courthouses, halls
    "industrial_floor_m": 5.0,  # workshops and warehouses: one tall story to about 7.5 m
    # Taken off a shop's wall before it is divided into floors: a tall
    # ground floor and a parapet. State Street's one-story shops stand 4 to
    # 5.5 m (floor_m alone would give the 5 m ones two rows of windows),
    # its two-story fronts 7 to 8 m
    "commercial_extra_m": 1.2,
    # Where the height leaves it open (the wall stands within this of the
    # height at which the count changes), an NSI story count that is one of
    # the two candidates decides. 0: never. Kept narrow: NSI says "two" of
    # three houses in four, and on the borough's houses a band of 0.5 m
    # moved the shares away from the county's (three stories: 13.1 % by
    # height alone, 11.2 % with 0.3 m, 10.8 % with 0.5 m; the county counts
    # 14.6 %)
    "nsi_band_m": 0.3,
    # A house has at most this many rows of windows, however high its wall
    # stands above the low side of a steep site (the houses on the rim of
    # Glen Providence Park measure 13 to 15 m on their downhill side; the
    # zoning code allows houses two and a half to three stories), unless
    # that would stretch a floor beyond house_max_floor_m
    "house_max_stories": 3,
    "house_max_floor_m": 4.6,
    # An OSM building:levels (or a landmark's stories) is taken when it
    # gives floors between these heights; otherwise the height decides.
    # (Two State Street shops are tagged 1 level and stand 10 and 12 m.)
    "floor_min_m": 2.4,
    "floor_max_m": 5.6,
    # Meters added to the height of a wall (a building's eaves, or its roof
    # height where no eave is given, and the top of each of its parts) before
    # every judgment made on that height: the story count (stories_of, and a
    # house's cap), shed or building (is_outbuilding) and annex or wing
    # (annex_wall_share). What is drawn keeps the height as measured: the
    # record's "wall_m", the floor height that divides it into the stories
    # counted, every part's top. A wall with no height at all is not lifted.
    # 0: every height is judged as measured. The heights above were fitted
    # on eaves over the low side of the site, pixelmedia.roofs' first base.
    # With its base at the ground of the walls the camera sees ("base":
    # "visible_walls") 1,481 of Media's bases stand higher and the eaves
    # read 0.53 m lower at the median. Judged as measured, 267 buildings
    # then count fewer stories (none more) and the count errs to one side
    # against the NSI's: equal 1,575 -> 1,615, more 275 -> 164, fewer 276 ->
    # 345 of the 2,124 compared (review R-roofs-02). With 0.5: equal 1,652,
    # more 245, fewer 230 of 2,127, and Media's houses count one, two and
    # three or more stories in the shares they had on the first base again
    # (19.5, 71.9 and 8.6 %, against 19.3, 71.8 and 9.0 % there and 25.4,
    # 68.7 and 5.8 % judged as measured). (A larger drop of the base inside
    # the roofs module fits worse and draws the visible walls too tall.)
    # The offset is one number for every building, and about half of
    # Media's bases did not move: against the first base 414 buildings
    # count other stories with it (180 fewer, 234 more) where 297 do
    # without (277 fewer). It lifts the low judgment of sheds as well: 308
    # buildings are then sheds where the first base gave 348 (363 judged as
    # measured). An area that wants its sheds as measured raises
    # outbuilding_eave_m and garage_eave_m by the offset (4.7 and 4.0: 364
    # sheds, and as many buildings equal to the NSI's count as without).
    "eave_offset_m": 0.0,
    # --- street fronts
    # A wall faces a street it can see within this distance. Of Media's
    # main buildings (75 m2 and 5.5 m or more) 84.5 % see a street within
    # 25 m (the original reach), 90.0 % within 35 m, 94.8 % within 60 m:
    # the gain flattens after 35 m, and a house 50 m back from a road
    # usually fronts its own drive.
    "front_reach_m": 35.0,
    # --- structures (footprints that touch)
    "shared_wall_m": 2.0,
    # A building the LiDAR found alone (an item whose "source" is "lidar":
    # pixelmedia.roofs adds what the footprint file lacks) that shares a
    # wall with a footprint building is a wing, an addition or a court of
    # that building. True: it takes the record of the largest footprint
    # building it touches, whatever their sizes (the building never becomes
    # a piece of its own addition), and it is drawn plain when it is an
    # annex of that building (see annex_wall_share): a deck, a porch roof,
    # a garage, a court on a podium. False (as it was before review L-06):
    # such a piece is a piece like any other, the smaller leaning on the
    # larger. Of Media's 96 additions along a footprint building in the
    # frames 22 stood for themselves and 10 wore another wall color than
    # the building (West End Flats' court: buff walls with windows inside a
    # brick block)
    "lidar_additions": False,
    # Which additions are annexes. Its walls must end half a floor or more
    # under the building's eaves (it holds fewer of the building's floors
    # than the building), and it must also be one of three things: low (its
    # wall under outbuilding_eave_m, the height under which a footprint
    # piece that leans on a building is a shed), a podium (its wall under
    # annex_wall_share of the building's), or a court (annex_enclosed_share
    # of its outline or more lies within annex_reach_m of the building: the
    # building stands around it). The first test alone drew real wings as
    # windowless blocks beside windowed walls: of the 17 additions of 5.5 m
    # or more it made plain in Media, 11 are wings by the photo, the LiDAR
    # and the render, up to 174 m2 and 9.3 m (review R-facades-trees-01).
    # With the second, 23 of Media's 110 additions along a footprint
    # building are plain instead of 43, and of the 17 the two courts of West
    # End Flats (0.69 of their outlines enclosed, walls 0.45 of the block's)
    # and a link corridor (0.38 of its building's wall). The margins are
    # thin and rest on that one block (the next enclosure is 0.59, the next
    # wall shares 0.499 and 0.51), so Media's reviewed landmark file pins
    # the two courts as well
    "annex_wall_share": 0.5,
    "annex_enclosed_share": 0.6,
    "annex_reach_m": 1.0,
    # ...and how far such an addition's outline may stand off the building
    # it lies along: two cells of the 0.5 m LiDAR grid it was traced on and
    # cut against the footprints (pixelmedia.roofs). West End Flats' court
    # stands 0.35 m off the block around it, further than the 0.3 m that
    # two footprints may be apart (structures). One cell (0.5 m, the first
    # value) was fitted to that court alone and left it 0.15 m to spare: at
    # 0.3 m it kept buff walls with windows and no error said so (review
    # R-facades-trees-03). Of Media's additions, 110 touch their building
    # at 0.00 m, one lies within 0.3 m and the court 0.35 m off; at 1.0 m
    # two more take a building's record (114 instead of 112)
    "addition_gap_m": 1.0,
    # --- joins
    "nsi_snap_m": 2.0,  # an NSI point this close to a footprint is in it (its datum is uncertain at 1 m)
    "usa_min_share": 0.3,  # a USA Structures outline must cover this much of the footprint
    "landmark_snap_m": 8.0,
    # --- outbuildings (sheds and garages: plain walls)
    # Measured on Media's free-standing footprints on residential land:
    # under 45 m2 and under 5.5 m, 3 of 141 hold an NSI point; 45 to 60 m2
    # and under 5.5 m, 9 of 89; from 75 m2 and 5.5 m up, more than nine in
    # ten do. An NSI point is the sign that the inventory took it for a
    # building someone uses.
    "tiny_area_m2": 30.0,  # no house stands on less (5 m by 6 m), whatever its height reads
    "window_wall_m": 2.4,  # a wall lower than this has no room for a window: plain, whatever it is
    # ...unless it is a wall of a house (a record drawn with a house's front) and stands this high or
    # higher: then it carries one row of windows on a floor as high as itself (scene_fields). None:
    # window_wall_m for every building, as it was.
    # For roofs whose base is the ground at the visible walls: a wall is then as high as the camera
    # sees it, and what stood 2.4 m above the low side of the site stands 1.9 m, window_wall_m less
    # eave_offset_m. With Media's roofs on that base and the offset at 0.5, 23 houses show the camera
    # a wall of 1.5 m or more in length that is drawn blank for its height (2 before the base rose): a
    # porch, an entry, a one-story wing, median 16 m2. With 1.9 the 16 that stand 1.9 m or more carry
    # a row again, as walls of their kind do from 2.4 m on the old base; the 7 under it are decks,
    # stoops and patios by the photo and the LiDAR, and stay plain. The building's own record is
    # judged by is_outbuilding (window_wall_m on the eaves plus eave_offset_m): set the two together
    "house_window_wall_m": None,
    "shed_area_m2": 45.0,
    "outbuilding_area_m2": 75.0,
    "outbuilding_height_m": 5.5,  # roof height, used when no eave height is given
    "outbuilding_eave_m": 4.2,
    "garage_area_m2": 110.0,  # larger garages, only when they face no street
    "garage_height_m": 4.5,
    "garage_eave_m": 3.5,
    # --- sizes
    "house_area_m2": 300.0,  # an office or shop this small is a converted house
    "twin_area_m2": 110.0,  # a whole twin (two houses of 5 m by 11 m) covers at least this
    "apartment_area_m2": 400.0,  # a residential block this large is flats, unless it is a row of houses
    "big_area_m2": 250.0,  # an NSI or USA "church", "school" or "apartment" needs a footprint this large
    "deck_area_m2": 800.0,  # an unexplained building this large on a parking lot is a deck
    # --- places
    # [municipality, district label] pairs of the zoning layer that are the
    # main-street core: commercial buildings there get storefronts unless
    # something says otherwise. Empty: no core.
    "core_zones": [],
    # Outside the core, on land that is neither mixed-use nor a retail
    # center, and with no OSM shop tag, only NSI or USA Structures say that
    # a commercial building is a shop (63 of Media's 201 storefronts). They
    # are modelled inventories; false leaves those buildings their windows
    # and cornice and takes the shopfront band away. "flat" (INVENTORY_FLAT;
    # the lead's decision D12 after review L-11) keeps the band where the
    # roof is known to be flat and the building has a footprint: of the 63,
    # 46 have flat roofs; the 17 under pitched or mixed roofs include
    # house-like buildings in lawns, and of the two found by the LiDAR
    # alone one is an entrance canopy
    "inventory_storefronts": True,
    # A building this large (plan area, m2) whose wall is a palette with
    # strong colors draws from that palette's neutral ones only
    # (facades.NEUTRAL: "painted" without its sage green and slate blue).
    # None (as it was before review L-09): every painted building may be
    # sage or slate. With 300, the review's size for "a large shop", 11 of
    # Media's 26 painted buildings of that size change color, among them the
    # shopping center of 3,764 m2; the 47 smaller ones keep theirs
    "neutral_paint_m2": None,
    # The window color of a building with a shopfront. render.js paints the
    # shopfront glass at 1.45 times the window color, and with the default
    # window color (52, 60, 70) a lit shopfront comes out near black: State
    # Street's frontage read as one dark band and a one-story shop as a
    # black box. This slate reads as glass. None: the default window color
    "shop_window_rgb": [84, 98, 112],
    # --- the parts of one building (scene_fields)
    # A block (pixelmedia.roofs: a part that stands above what it touches: a tower, a penthouse, a stair
    # head, an elevator shaft, a steeple's stem) with a plan under this is drawn plain, unless it is its
    # building's largest part. 20 m2 is the review's count and trial (L-08): 139 such blocks on 99 of
    # Media's buildings wore window rows, half of them rooftop units on State Street's flat roofs; made
    # plain through the real renderer the steeples became clean columns and nothing looked worse. At
    # 0.293 m per pixel a block that small is 15 pixels across at most: a belfry loses nothing
    "small_block_m2": 20.0,
    # When is a row of windows cut by the top of a wall: when this much of its panes shows under the top
    # and this much is missing above it, in meters ([shows, missing]). Less showing is not seen as a
    # window, less missing not as a cut: 0.42 m and 0.15 m are the review's measure (RG-08), about one
    # pixel and a third of one at Media's 0.293 m per pixel seen from 45 degrees. scene_fields asks it
    # of the record's floors on a part of a building with a porch or a shopfront: where they cut no row
    # the part keeps them, and the band is one line along the building
    "row_cut_m": [0.42, 0.15],
    # ...and where they would cut one, one floor height cannot keep both the band's line and whole rows.
    # The facade then carries two more heights ("f0", the ground floor: the record's, and "fu", the floors
    # above it: scene_fields), and render/render.js, which reads them, paints both: the band on its line
    # and whole rows above it. "f" is what a renderer that reads one floor height per prism is left with
    # (BAND_LINES): "line" (the lead's choice after review R-facades-trees-04) is the record's: the band
    # keeps its line and the row is cut at the part's top. "rows" is the floor height nearest to the
    # record's that shows the part's rows whole: the band steps, as little as whole rows allow.
    # On Media (the roofs of bd42b21): read with the two heights, the band steps on 13 buildings (wings
    # lower than the band itself; 633 before) and no wall's top cuts a row; read with "f" alone, "line"
    # cuts a row at the top of 158 walls (none before), and "rows" steps the band on 98 buildings (by 1 m
    # or more on 14)
    "band_line": "line",
    # The reviewed landmark file, relative to the repository (None: none)
    "landmarks": None,
}


def params(cfg: dict | None = None, **overrides) -> dict:
    """DEFAULTS, with the config's "facade_attrs" object and then
    `overrides` laid over them. An unknown key raises ValueError."""
    given = dict((cfg or {}).get("facade_attrs") or {})
    given.update(overrides)
    unknown = sorted(set(given) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown facade_attrs keys: {unknown} (known: {sorted(DEFAULTS)})")
    return {**DEFAULTS, **given}


# ---------------------------------------------------------------- loading


def _raw_dir(raw=None) -> Path:
    if raw is not None:
        return Path(raw)
    from . import sources

    return Path(sources.RAW)


def _local(geom, frame):
    import shapely

    return shapely.transform(geom, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))


def _features(path: Path):
    """The features of a GeoJSON file that have a geometry, or None when
    the file does not exist."""
    if not path.exists():
        return None
    return [f for f in json.loads(path.read_text()).get("features", []) if f.get("geometry")]


def load_buildings(cfg: dict, path=None) -> list[dict]:
    """The area's footprints as items for records(): [{"id": objectid,
    "geom": shapely polygon in local meters, "props": the feature's
    properties}], in file order (footprints.buildings_path(cfg), or
    `path`). Add "h" (and "eave") before calling records()."""
    import shapely
    from shapely.geometry import shape

    from . import footprints

    frame = local_frame(cfg)
    out = []
    for feature in json.loads(Path(path or footprints.buildings_path(cfg)).read_text())["features"]:
        geom = shape(feature["geometry"])
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        props = dict(feature.get("properties") or {})
        out.append({"id": props.get("objectid", feature.get("id")), "geom": _local(geom, frame), "props": props})
    return out


def local_landmark_file(path) -> Path:
    """Where the entries of a landmark file that stay out of git are kept:
    the file of the same name in the folder "local" beside it. For
    config/media_landmarks.json that is config/local/media_landmarks.json,
    and .gitignore names config/local/."""
    path = Path(path)
    return path.parent / "local" / path.name


def load_landmarks(path, frame, local: bool = False) -> list[dict]:
    """The reviewed landmark file as [{"name", "points": [(east, north)],
    "source", and any of "use", "material", "stories", "storefront",
    "porch", "cornice", "wall_rgb", "snap_m"}].

    File format: {"landmarks": [{"name", "lon", "lat", "source", ...}]}.
    An entry may give "also": [[lon, lat], ...] for a landmark that stands
    on several footprints, and "snap_m": how far from its points the
    building may stand, in meters, instead of landmark_snap_m. 0 is "only
    a building a point lies in": for a building the footprint file lacks
    (a court the LiDAR found inside a block), whose entry must mark nothing
    rather than the block around it when that building is not there.
    Every entry needs a name, a position and a one-line source; a use must
    be one records() can draw as written (LANDMARK_USES: "residential" is
    not one, a landmark is a "house" or an "apartment"), a material one of
    facades.PALETTES and a snap_m a number of 0 or more (ValueError
    otherwise: a typing error in a reviewed file must not pass silently).

    local: the entries of local_landmark_file(path) follow the file's own,
    where that file is on disk (load_layers asks for them). An entry that
    a published list must not hold is kept
    there, out of git, and the build still gets one list: the tracked
    entries, then the local ones, each in its file's order. A name that is
    in both files is an error (a local entry is added, it replaces
    nothing), and so is a local file that cannot be read as a landmark
    file: a ValueError always names the file it is about."""
    path = Path(path)
    out = _landmark_file(path, frame)
    beside = local_landmark_file(path)
    if local and beside.exists():
        more = _landmark_file(beside, frame)
        twice = sorted({m["name"] for m in out} & {m["name"] for m in more})
        if twice:
            raise ValueError(f"{beside}: {', '.join(repr(n) for n in twice)} is in {path} too: an entry here is "
                             "added to that list, it does not replace one")
        out += more
    return out


def _landmark_file(path: Path, frame) -> list[dict]:
    """One landmark file's entries, checked (load_landmarks)."""
    def bad(why):
        return ValueError(f"{path}: {why}")

    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

    try:
        body = json.loads(path.read_text())
    except ValueError as e:
        raise bad(f"not JSON ({e})") from e
    entries = body.get("landmarks", []) if isinstance(body, dict) else None
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise bad('a landmark file is {"landmarks": [{"name", "lon", "lat", "source", ...}]}')
    out = []
    for entry in entries:
        name = entry.get("name")
        if not name or "lon" not in entry or "lat" not in entry or not str(entry.get("source") or "").strip():
            raise bad(f"landmark {name!r}: every entry needs a name, lon, lat and a source")
        if entry.get("use") is not None and entry["use"] not in LANDMARK_USES:
            raise bad(f"landmark {name!r}: unknown use {entry['use']!r} (known: {', '.join(LANDMARK_USES)})")
        # (looked up in a tuple: a list written where a name belongs cannot be a dict's key)
        if entry.get("material") is not None and entry["material"] not in tuple(facades.PALETTES):
            raise bad(f"landmark {name!r}: unknown material {entry['material']!r} "
                      f"(known: {', '.join(facades.PALETTES)})")
        also = entry.get("also", [])
        lonlat = [(entry["lon"], entry["lat"]), *(also if isinstance(also, list) else [also])]
        if not all(isinstance(p, (list, tuple)) and len(p) == 2 and all(number(v) for v in p) for p in lonlat):
            raise bad(f'landmark {name!r}: lon, lat and every [lon, lat] of "also" must be numbers')
        points = [tuple(float(v) for v in frame.to_local(lon, lat)) for lon, lat in lonlat]
        keep = {k: entry[k] for k in ("use", "material", "stories", "storefront", "porch", "cornice", "wall_rgb")
                if entry.get(k) is not None}
        if entry.get("snap_m") is not None:
            snap = entry["snap_m"]
            if isinstance(snap, bool) or not isinstance(snap, (int, float)) or not 0 <= snap < float("inf"):
                raise bad(f"landmark {name!r}: snap_m must be a number of meters, 0 or more, not {snap!r}")
            keep["snap_m"] = float(snap)
        out.append({"name": str(name), "points": points, "source": str(entry["source"]), **keep})
    return out


def load_layers(cfg: dict, raw=None, landmarks=None, *, strict: bool = False) -> dict:
    """Everything records() joins a footprint to, in local meters:

      "landuse"    [{"geom", "cat", "sub", "mixed"}]   DVRPC land use
      "zoning"     [{"geom", "muni", "label", "category"}]   repaired with
                   make_valid (one polygon is self-intersecting as published)
      "nsi"        [{"geom" (a point), "occ", "stories"}]
      "usa"        [{"geom", "cls", "prim"}]
      "roads"      [shapely lines]: the streets file's ROAD_CLASSES only
      "osm_tags"   {osm_id: {key: value}}: OSM_KEYS of the raw building extract
      "landmarks"  load_landmarks() of `landmarks`, or of the config's
                   facade_attrs.landmarks, or []: the file's entries and
                   then those kept out of git beside it (local_landmark_file)
      "missing"    the names of files that were not on disk (their layers
                   are empty; records() then falls back on the others)

    Only the named properties are read from each file. raw: the folder of
    the raw files (default pixelmedia.sources.RAW).

    strict: raise FileNotFoundError when a layer file is not on disk,
    instead of listing it under "missing". A missing layer changes the
    whole map and nothing downstream notices: without the streets file
    Media has no porch and no shopfront at all (1,872 and 208 bands gone)
    while facade_match_rate stays 1.000, because the land use still names
    every use (review RI-13). A build that must not go on with half its
    layers asks for strict."""
    import shapely
    from shapely.geometry import shape

    raw = _raw_dir(raw)
    frame = local_frame(cfg)
    name = cfg["name"]
    missing = []

    def read(suffix):
        feats = _features(raw / f"{name}_{suffix}.geojson")
        if feats is None:
            missing.append(f"{name}_{suffix}.geojson")
            return []
        return feats

    def geom_of(feature, repair=True):
        g = shape(feature["geometry"])
        if repair and not g.is_valid:
            g = shapely.make_valid(g)
        return _local(g, frame)

    def text(value):
        return str(value).strip() if value is not None else ""

    landuse = []
    for f in read("landuse"):
        p = f.get("properties") or {}
        landuse.append({"geom": geom_of(f), "cat": text(p.get("lu23catn")), "sub": text(p.get("lu23subn")),
                        "mixed": text(p.get("mixeduse")).upper() == "Y"})
    zoning = []
    for f in read("zoning"):
        p = f.get("properties") or {}
        zoning.append({"geom": geom_of(f), "muni": text(p.get("MUNI_NAME")), "label": text(p.get("LABEL")),
                       "category": text(p.get("OVERALL_CA")).upper()})
    nsi = []
    for f in read("nsi"):
        if f["geometry"].get("type") != "Point":
            continue
        p = f.get("properties") or {}
        try:
            stories = int(p.get("num_story") or 0)
        except (TypeError, ValueError):
            stories = 0
        nsi.append({"geom": geom_of(f, repair=False), "occ": text(p.get("occtype")).upper(), "stories": stories})
    usa = []
    for f in read("structures_usa"):
        p = f.get("properties") or {}
        usa.append({"geom": geom_of(f), "cls": text(p.get("OCC_CLS")), "prim": text(p.get("PRIM_OCC"))})
    roads = []
    for f in read("streets"):
        if (f.get("properties") or {}).get("highway") not in ROAD_CLASSES:
            continue
        g = geom_of(f, repair=False)
        roads.extend(part for part in getattr(g, "geoms", [g]) if part.geom_type == "LineString" and part.length > 0)
    osm_tags = {}
    osm_path = raw / f"{name}_buildings_osm.json"
    if osm_path.exists():
        for el in json.loads(osm_path.read_text()).get("elements", []):
            tags = el.get("tags") or {}
            kept = {k: str(tags[k]) for k in OSM_KEYS if tags.get(k) not in (None, "")}
            if kept:
                osm_tags[f"{el.get('type')}/{el.get('id')}"] = kept
    else:
        missing.append(osm_path.name)
    lm_path = landmarks if landmarks is not None else (cfg.get("facade_attrs") or {}).get("landmarks")
    marks = []
    if lm_path:
        lm_path = Path(lm_path)
        marks = load_landmarks(lm_path if lm_path.is_absolute() else REPO_ROOT / lm_path, frame, local=True)
    if strict and missing:
        raise FileNotFoundError(f"facade layers missing in {raw}: {', '.join(missing)} (fetch them, or load without "
                                "strict to draw facades from the layers that are there)")
    return {"landuse": landuse, "zoning": zoning, "nsi": nsi, "usa": usa, "roads": roads, "osm_tags": osm_tags,
            "landmarks": marks, "missing": missing}


# ---------------------------------------------------------------- what each source says


def landuse_vote(cat: str, sub: str, mixed: bool = False) -> tuple[str | None, bool]:
    """(use, on_parking) for a DVRPC land-use polygon: the use its
    subcategory names, or None where it names none a building could have
    (woods, undeveloped land, roads, water). on_parking: the polygon is the
    parking lot of that use ("Parking - Commercial: General"); a building
    standing on it is usually part of the property, sometimes a deck.

    "Residential: Multifamily" is "residential", not "apartment": in Media
    it is twins and rows far more often than apartment blocks."""
    text = (sub or cat or "").strip()
    parking = text.lower().startswith("parking")
    if parking:
        text = text.split("-", 1)[1].strip() if "-" in text else ""
    low = text.lower()
    head = low.split(":")[0].strip() or (cat or "").strip().lower()
    if mixed or "mixed-use" in low or "mixed use" in low:
        return "mixed", parking
    if head == "residential":
        return ("house" if "single-family" in low or "mobile" in low else "residential"), parking
    if head == "commercial":
        if "retail" in low:
            return "retail", parking
        if "office" in low:
            return "office", parking
        if "hotel" in low or "motel" in low:
            return "lodging", parking
        return "commercial", parking
    if head == "institutional":
        for word, use in (("religious", "worship"), ("education", "school"), ("medical", "medical"),
                          ("general", "civic")):
            if word in low:
                return use, parking
        return "institutional", parking
    if head == "industrial":
        return "industrial", parking
    if head == "utility":
        return "utility", parking
    if head == "recreation":
        return "recreation", parking
    if head == "transportation" and "facility" in low:
        return "civic", parking  # a station
    return None, parking


_NSI_USE = {"RES1": "house", "RES2": "house", "RES3A": "house", "RES3B": "house", "RES4": "lodging",
            "RES5": "institutional", "RES6": "medical", "COM1": "retail", "COM2": "industrial", "COM3": "retail",
            "COM4": "office", "COM5": "retail", "COM6": "medical", "COM7": "office", "COM8": "retail",
            "COM9": "retail", "COM10": "parking", "REL1": "worship", "GOV1": "civic", "GOV2": "civic",
            "EDU1": "school", "EDU2": "school", "AGR1": "industrial"}
# When one footprint holds points of several kinds, the first of these present names it
_NSI_ORDER = ("worship", "school", "civic", "medical", "lodging", "parking", "industrial", "retail", "office",
              "institutional", "apartment", "house")


def nsi_use(occ: str) -> str | None:
    """The use an NSI occupancy type names ("RES1-2SWB" -> "house",
    "COM4" -> "office"), or None. RES3A and RES3B (two to four units) are
    houses made into flats more often than blocks; RES3C and up (five units
    or more) are "apartment"."""
    code = (occ or "").upper().split("-")[0]
    if code in _NSI_USE:
        return _NSI_USE[code]
    if code.startswith("RES3"):
        return "apartment"
    if code.startswith("IND"):
        return "industrial"
    return None


def nsi_vote(occs) -> str | None:
    """One use for the NSI points in a footprint. Shops or restaurants
    together with dwellings are "mixed"; otherwise the first of _NSI_ORDER
    present."""
    uses = [u for u in (nsi_use(o) for o in occs) if u]
    if not uses:
        return None
    if "retail" in uses and any(FAMILY[u] == "residential" for u in uses):
        return "mixed"
    return next(u for u in _NSI_ORDER if u in uses)


_USA_USE = {"single family dwelling": "house", "multi - family dwelling": "residential",
            "temporary lodging": "lodging", "nursing home": "medical", "retail trade": "retail",
            "professional/technical services": "office", "personal and repair services": "retail",
            "entertainment and recreation": "retail", "parking": "parking", "religious": "worship",
            "community center": "civic", "emergency response": "civic", "general services": "civic",
            "pre-k - 12 schools": "school", "other educational buildings": "school",
            "colleges/universities": "school", "light": "industrial", "heavy": "industrial",
            "hospital": "medical"}
_USA_CLASS = {"residential": "residential", "commercial": "commercial", "industrial": "industrial",
              "government": "civic", "education": "school", "assembly": "institutional",
              "agriculture": "industrial", "utility and misc": "utility"}


def usa_vote(cls: str, prim: str) -> str | None:
    """The use a USA Structures outline names: from its primary occupancy,
    else its occupancy class; None for "Unclassified"."""
    use = _USA_USE.get((prim or "").strip().lower())
    return use or _USA_CLASS.get((cls or "").strip().lower())


_OSM_BUILDING = {
    "house": "house", "detached": "house", "semidetached_house": "house", "terrace": "house",
    "bungalow": "house", "residential": "residential", "apartments": "apartment", "dormitory": "apartment",
    "garage": "outbuilding", "garages": "outbuilding", "shed": "outbuilding", "carport": "outbuilding",
    "hut": "outbuilding", "roof": "outbuilding", "greenhouse": "outbuilding", "pavilion": "outbuilding",
    "church": "worship", "chapel": "worship", "cathedral": "worship", "synagogue": "worship", "mosque": "worship",
    "school": "school", "university": "school", "college": "school", "kindergarten": "school",
    "government": "civic", "public": "civic", "civic": "civic", "fire_station": "civic",
    "train_station": "civic", "hospital": "medical", "commercial": "commercial", "retail": "retail",
    "supermarket": "retail", "kiosk": "retail", "office": "office", "industrial": "industrial",
    "warehouse": "industrial", "hotel": "lodging", "parking": "parking",
}
_OSM_AMENITY = {
    "bank": "retail", "restaurant": "retail", "cafe": "retail", "fast_food": "retail", "ice_cream": "retail",
    "pub": "retail", "bar": "retail", "pharmacy": "retail", "fuel": "retail", "theatre": "retail",
    "cinema": "retail", "place_of_worship": "worship", "fire_station": "civic", "courthouse": "civic",
    "townhall": "civic", "post_office": "civic", "library": "civic", "police": "civic",
    "community_centre": "civic", "school": "school", "kindergarten": "school", "college": "school",
    "university": "school", "hospital": "medical", "clinic": "medical", "doctors": "medical",
    "parking": "parking",
}
_OSM_TOURISM = {"hotel": "lodging", "motel": "lodging", "guest_house": "lodging", "museum": "civic"}


def osm_vote(tags: dict) -> str | None:
    """The use OpenStreetMap tags name. An amenity says more than the
    building value, so it comes first; then shop, office and tourism; then
    the building value; building=yes says nothing."""
    tags = tags or {}
    for key, table in (("amenity", _OSM_AMENITY), ("tourism", _OSM_TOURISM)):
        use = table.get(str(tags.get(key) or "").lower())
        if use:
            return use
    if str(tags.get("parking") or "").lower() in ("multi-storey", "underground", "rooftop"):
        return "parking"
    if tags.get("shop") and str(tags["shop"]).lower() not in ("no", "vacant"):
        return "retail"
    if tags.get("office") and str(tags["office"]).lower() != "no":
        return "office"
    return _OSM_BUILDING.get(str(tags.get("building") or "").lower())


_ZONE_USE = {"RESIDENTIAL": "house", "COMMERCIAL": "commercial", "INDUSTRIAL": "industrial",
             "INSTITUTIONAL": "institutional", "APARTMENT/OFFICE": "mixed"}


def zoning_vote(category: str) -> str | None:
    """The use a zoning district's harmonized category permits (what may be
    built, not what stands there): the last resort."""
    return _ZONE_USE.get((category or "").strip().upper())


# ---------------------------------------------------------------- joins


def _shared_wall(a, b, gap: float) -> float:
    """The length of wall two footprints share, in meters: the stretch of
    one's outline that lies within `gap` of the other, less the `gap` it
    runs past each end of the wall. The two outlines of a pair give
    different stretches as soon as they do not touch exactly, so both are
    measured and the longer one counts: the answer does not depend on which
    of the two is asked first."""
    return max(a.boundary.intersection(b.buffer(gap)).length,
               b.boundary.intersection(a.buffer(gap)).length) - 2 * gap


def _enclosed(geom, host, reach: float) -> float:
    """The share of a footprint's outer outline that lies within `reach`
    meters of `host`: 1.0 for a court with the host all around it, about
    0.75 for one open on one side, about 0.25 for a wing on one wall. Holes
    of the footprint are not outline; 0.0 for a footprint without one."""
    rings = [part.exterior for part in getattr(geom, "geoms", [geom])
             if part.geom_type == "Polygon" and not part.is_empty]
    total = sum(ring.length for ring in rings)
    if total <= 0:
        return 0.0
    near = host.buffer(reach) if reach > 0 else host
    return float(sum(ring.intersection(near).length for ring in rings) / total)


def structures(geoms, shared_wall_m: float = 2.0) -> tuple[list[int], dict]:
    """Which footprints are one structure: (group, shared).

    group[i] is the smallest index among the footprints joined to i by
    walls (a chain of footprints each sharing `shared_wall_m` of outline
    with the next); shared[(i, j)] (i < j) is that shared length in meters
    (_shared_wall: the same whichever of the two comes first).
    A shorter contact (two corners meeting) joins nothing. Outlines up to
    0.3 m apart count as touching: neighbours drawn by different hands
    leave a few decimeters between them."""
    from shapely.strtree import STRtree

    geoms = list(geoms)
    parent = list(range(len(geoms)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    gap = 0.3
    shared = {}
    if geoms:
        tree = STRtree(geoms)
        for i, g in enumerate(geoms):
            near = g.buffer(gap)
            for j in sorted(int(k) for k in tree.query(near)):
                if j <= i:
                    continue
                length = _shared_wall(g, geoms[j], gap)
                if length >= shared_wall_m:
                    shared[(i, j)] = float(length)
                    a, b = find(i), find(j)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
    return [find(i) for i in range(len(geoms))], shared


def _largest_overlap(geom, tree, items):
    """(index, share of geom covered) of the item overlapping geom most
    (the first in file order among equals). A polygon that holds the whole
    of geom is found without cutting anything: land-use polygons have
    thousands of vertices and nearly every footprint lies inside one."""
    inside = sorted(int(k) for k in tree.query(geom, predicate="within"))
    if inside:
        return inside[0], 1.0
    best, area = None, 0.0
    for k in sorted(int(k) for k in tree.query(geom, predicate="intersects")):
        a = items[k]["geom"].intersection(geom).area
        if a > area:
            best, area = k, a
    return best, (area / geom.area if geom.area else 0.0)


def evidence(items, layers, p: dict | None = None) -> list[dict]:
    """What each layer holds for each item, before any decision:

      "landuse"  {"cat", "sub", "mixed", "share", "index"} of the land-use
                 polygon covering most of the footprint, or None
      "zone"     {"muni", "label", "category", "core"} of the zoning
                 district at the footprint's interior point, or None
      "nsi"      [{"occ", "stories"}]: the NSI points in the footprint (or
                 within nsi_snap_m of it and nearer to it than to any other)
      "usa"      {"cls", "prim", "own"} of the USA Structures outline
                 covering most of it, if that is usa_min_share or more.
                 "own": the footprint is at least half of that outline, so
                 the outline describes this building and not a whole block
                 (most outlines here are 2012 block-level shapes)
      "osm"      the OSM tags of the building it follows ({} if none)
      "landmark" the landmark entry whose point lies in it (or within
                 landmark_snap_m, or the entry's own "snap_m", nearest
                 footprint), or None
    """
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    p = p or DEFAULTS
    geoms = [it["geom"] for it in items]
    out = [{"landuse": None, "zone": None, "nsi": [], "usa": None, "osm": {}, "landmark": None} for _ in items]
    if not items:
        return out
    tree = STRtree(geoms)
    order = {i: k for k, i in enumerate(sorted(range(len(items)), key=lambda i: str(items[i]["id"])))}

    def holder(pt, snap):
        """The footprint a point belongs to: the one it lies in, else the
        nearest within `snap` (of equals, the one whose id sorts first)."""
        inside = [int(k) for k in tree.query(pt, predicate="intersects")]
        if inside:
            return min(inside, key=order.get)
        if snap <= 0:
            return None
        near = [(geoms[int(k)].distance(pt), order[int(k)], int(k)) for k in tree.query(pt.buffer(snap))]
        near = sorted(t for t in near if t[0] <= snap)
        return near[0][2] if near else None

    lu = layers.get("landuse") or []
    if lu:
        lu_tree = STRtree([x["geom"] for x in lu])
        for i, g in enumerate(geoms):
            k, share = _largest_overlap(g, lu_tree, lu)
            if k is not None:
                out[i]["landuse"] = {"cat": lu[k]["cat"], "sub": lu[k]["sub"], "mixed": lu[k]["mixed"],
                                     "share": round(share, 3), "index": k}
    zn = layers.get("zoning") or []
    if zn:
        core = {(str(m), str(lab)) for m, lab in (p.get("core_zones") or [])}
        zn_tree = STRtree([x["geom"] for x in zn])
        for i, g in enumerate(geoms):
            pt = g.representative_point()
            hits = sorted(int(k) for k in zn_tree.query(pt, predicate="intersects"))
            if hits:
                z = zn[hits[0]]
                out[i]["zone"] = {"muni": z["muni"], "label": z["label"], "category": z["category"],
                                  "core": (z["muni"], z["label"]) in core}
    nsi = layers.get("nsi") or []
    snap = float(p["nsi_snap_m"])
    for point in nsi:
        target = holder(point["geom"], snap)
        if target is not None:
            out[target]["nsi"].append({"occ": point["occ"], "stories": point["stories"]})
    usa = layers.get("usa") or []
    if usa:
        usa_tree = STRtree([x["geom"] for x in usa])
        for i, g in enumerate(geoms):
            k, share = _largest_overlap(g, usa_tree, usa)
            if k is not None and share >= float(p["usa_min_share"]):
                outline = usa[k]["geom"]
                own = outline.area > 0 and outline.intersection(g).area >= 0.5 * outline.area
                out[i]["usa"] = {"cls": usa[k]["cls"], "prim": usa[k]["prim"], "own": bool(own)}
    raw_tags = layers.get("osm_tags") or {}
    for i, it in enumerate(items):
        props = it.get("props") or {}
        tags = dict(raw_tags.get(str(props.get("osm_id")), {}))
        if props.get("osm_building"):
            tags.setdefault("building", str(props["osm_building"]))
        if props.get("osm_amenity"):
            tags.setdefault("amenity", str(props["osm_amenity"]))
        if props.get("osm_levels") not in (None, ""):
            tags["building:levels"] = str(props["osm_levels"])
        out[i]["osm"] = tags
    snap = float(p["landmark_snap_m"])
    for mark in layers.get("landmarks") or []:
        for e, n in mark["points"]:
            target = holder(Point(e, n), float(mark.get("snap_m", snap)))
            if target is not None:
                out[target]["landmark"] = mark
    return out


# ---------------------------------------------------------------- deciding


def _hash01(*parts) -> float:
    """A stable number in [0, 1) from the parts' text."""
    digest = hashlib.md5("|".join(str(v) for v in parts).encode()).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


def _weighted(mix, *key) -> str:
    """One name from [(name, weight), ...], chosen by a hash of the key."""
    total = float(sum(w for _, w in mix))
    x = _hash01("mix", *key) * total
    for name, w in mix:
        x -= w
        if x < 0:
            return name
    return mix[-1][0]


def _residential(area: float, occs, osm_use: str | None, unit: bool, p: dict) -> str:
    """"apartment" or "house" for a building known to be residential.

    Flats when OSM says apartments; when NSI records five units or more in
    one structure and the footprint is big_area_m2 or more; or when the
    footprint is apartment_area_m2 or more and is neither a unit of a cut
    row nor a row drawn as one polygon (three or more single-family NSI
    points in it)."""
    if osm_use == "apartment":
        return "apartment"
    codes = [(o or "").upper().split("-")[0] for o in occs]
    singles = sum(1 for c in codes if c in ("RES1", "RES2", "RES3A"))
    blocks = sum(1 for c in codes if c.startswith("RES3") and c not in ("RES3A", "RES3B"))
    if blocks and area >= p["big_area_m2"]:
        return "apartment"
    if area >= p["apartment_area_m2"] and not unit and singles < 3:
        return "apartment"
    return "house"


def decide_use(ev: dict, area: float, p: dict | None = None, *, unit: bool = False,
               largest_on_lot: bool = True) -> dict:
    """What one building is: {"use", "source", "votes", "disagree"}.

    ev: one entry of evidence(). area: the footprint's, m2. unit: it is one
    unit of a polygon cut along party walls. largest_on_lot: no larger
    footprint stands on the same land-use polygon (on a church lot that one
    is the church; the others are its hall and rectory).

    "votes" is what each of SOURCES says on its own. "source" is the one
    that decided:
      "landmark"  a reviewed entry names the use
      "osm"       a mapper's tag is specific (an amenity, a shop, a church)
      "landuse"   the lot's land use, refined by NSI and then USA
                  Structures where it is vague ("Commercial: General" is a
                  shop, an office in an old house, a workshop or a bank)
      "nsi", "usa", "zoning"   in that order, for footprints on land whose
                  use names no building (parking lots, woods, vacant land)
      "default"   nothing speaks: a house if it is the size of one
    "disagree" lists the sources whose family (FAMILY) differs from the
    decision's."""
    p = p or DEFAULTS
    lu, zone, mark = ev.get("landuse"), ev.get("zone"), ev.get("landmark")
    occs = [x["occ"] for x in ev.get("nsi") or []]
    lot, on_parking = landuse_vote(lu["cat"], lu["sub"], lu["mixed"]) if lu else (None, False)
    votes = {
        "osm": osm_vote(ev.get("osm")),
        "landuse": lot,
        "nsi": nsi_vote(occs),
        "usa": usa_vote(ev["usa"]["cls"], ev["usa"]["prim"]) if ev.get("usa") else None,
        "zoning": zoning_vote(zone["category"]) if zone else None,
    }
    core = bool(zone and zone.get("core"))
    big = area >= p["big_area_m2"]
    osm = votes["osm"]

    def home(osm_use=None):
        return _residential(area, occs, osm_use, unit, p)

    def from_inventory(v, own=True):
        """A use read off NSI or USA Structures, sized up: their churches,
        schools and apartment blocks are believed only for a footprint big
        enough to be one, and a USA Structures outline's only for the
        building the outline is drawn around (`own`), not for every shop
        of a block that one "government" outline covers."""
        if v in ("house", "residential", "apartment"):
            return home("apartment" if v == "apartment" and big else None)
        if v == "parking":
            # A "parking garage" on land that is not a parking lot (on a
            # parking lot the branch above has decided) is believed only
            # for a building of deck size. Media has two smaller ones the
            # inventories call garages (357 and 309 m2, one of them a
            # building the LiDAR found): on the photo both are ordinary
            # buildings beside a car park, and drawn as decks they were
            # black boxes of open bays (seen when the scene build was
            # wired, Nov. 24). Its real decks are 1,250 m2 and more
            return v if area >= p["deck_area_m2"] and own else None
        if v in ("worship", "school", "civic", "medical", "institutional", "lodging"):
            return v if big and own else None
        return v

    usa_own = bool(ev.get("usa") and ev["usa"].get("own", True))

    use = source = None
    if mark is not None and mark.get("use"):
        use, source = mark["use"], "landmark"
    elif osm is not None and osm != "outbuilding":
        # A mapper's tag. On a mixed-use lot or in the core a shop or an
        # office is the ground floor of a mixed building
        if osm in ("retail", "office", "commercial") and (lot == "mixed" or core):
            use = "mixed"
        elif osm in ("house", "residential", "apartment"):
            use = home(osm)
        else:
            use = osm
        source = "osm"
    elif on_parking and "parking" in (votes["nsi"], votes["usa"]):
        use, source = "parking", "nsi" if votes["nsi"] == "parking" else "usa"
    elif on_parking and area >= p["deck_area_m2"] and votes["nsi"] is None:
        use, source = "parking", "landuse"
    elif lot is not None:
        source = "landuse"
        inventory = [v for v in (votes["nsi"], votes["usa"]) if v]
        if lot in ("house", "residential"):
            use = home()
        elif lot == "commercial":
            fine = from_inventory(votes["nsi"]) or from_inventory(votes["usa"], usa_own)
            if fine == "industrial" and not big and votes["zoning"] != "industrial":
                fine = None  # NSI's "light industry" in an office district is a small office or shop
            if fine in (None, "commercial"):
                fine = "industrial" if votes["zoning"] == "industrial" else "commercial"
            # In the core anything but a public building or a deck is a shop
            # below flats, whatever the inventories call it (the brewery
            # restaurant on State Street is "food manufacturing" to NSI)
            use = "mixed" if core and FAMILY[fine] in ("commercial", "residential", "industrial") else fine
        elif lot == "worship":
            if "worship" in inventory and big:
                use = "worship"
            elif largest_on_lot and "school" not in inventory:
                use = "worship"
            elif "school" in inventory and big:
                use = "school"
            elif area < p["house_area_m2"] and any(FAMILY[v] == "residential" for v in inventory):
                use = "house"  # the rectory
            else:
                use = "institutional"
        else:
            use = lot
    else:
        for name in ("nsi", "usa"):
            fine = from_inventory(votes[name], usa_own if name == "usa" else True)
            if fine is not None:
                use, source = fine, name
                break
        if use is None and votes["zoning"] is not None:
            use, source = votes["zoning"], "zoning"
            if use == "house":
                use = home()
    if use is None:
        use, source = ("house" if area < p["apartment_area_m2"] else "commercial"), "default"
    disagree = [name for name in SOURCES
                if votes[name] not in (None, "outbuilding") and FAMILY[votes[name]] != FAMILY[use]]
    return {"use": use, "source": source, "votes": votes, "disagree": disagree}


def _eave_offset(p: dict) -> float:
    """"eave_offset_m" of the parameters, in meters; 0.0 where they do not
    hold the key or hold None. ValueError for anything but a finite number
    of 0 or more (a boolean, a text, a negative): a typing error in a
    config must not pass as "no offset"."""
    value = p.get("eave_offset_m")
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
        raise ValueError(f'"eave_offset_m" must be a number of meters, 0 or more, not {value!r}')
    return float(value)


def _judged(height, p: dict):
    """The height a judgment is made on: a measured height (above 0) plus
    eave_offset_m (DEFAULTS). No height (None, 0, a negative) is passed on
    as it is, and so is every height when the offset is 0."""
    lift = _eave_offset(p)
    if not lift or height is None or not height > 0:
        return height
    return height + lift


def is_outbuilding(area: float, h: float, eave: float | None, *, has_nsi: bool, fronted: bool,
                   unit: bool = False, osm_use: str | None = None, pinned: bool = False,
                   leaning: bool = False, p: dict | None = None) -> bool:
    """Is this a shed or a garage (small, one story, usually behind a
    house), to be drawn with plain walls?

    Yes when OSM says so (building=garage, shed, carport, hut, roof), and
    when its wall stands under window_wall_m (a deck, a slab, a footprint
    with next to nothing on it). Otherwise never for a landmark or a unit
    of a cut row (a 40 m2 shop between two others is a shop), and never
    for a piece that leans on a larger building and is not low (`leaning`:
    the same roof drawn again by a second source is a strip of a few
    square meters, and its height is the building's); yes under
    tiny_area_m2; never for a building OSM gives a use; and then by size:

      under shed_area_m2          if it is low, or faces no street
      under outbuilding_area_m2   if it is low and holds no NSI point
      under garage_area_m2        if it is lower still, faces no street and
                                  holds no NSI point

    "Low" is an eave under outbuilding_eave_m when the eave height is known,
    else a roof height under outbuilding_height_m ("lower": garage_eave_m,
    garage_height_m). A small footprint that is not low and faces a street
    is kept as a house: Media's oldest house (Minshall House, about 1750)
    stands on 41 m2.

    h: roof height; eave: wall height or None; has_nsi: an NSI point lies
    in the footprint; fronted: one of its walls sees a street within reach
    (nothing standing between); leaning: it shares a wall with a larger
    footprint that is itself no shed (records() says which).

    Pass the heights as measured: both are judged eave_offset_m higher
    (DEFAULTS; 0 unless the roofs' base stands above the low side of the
    site), a missing or zero height aside."""
    p = p or DEFAULTS
    if osm_use == "outbuilding":
        return True
    h, eave = _judged(h, p), _judged(eave, p)
    wall = eave if eave is not None else h
    if 0 < wall < p["window_wall_m"]:
        return True
    if pinned or unit:
        return False
    low = eave < p["outbuilding_eave_m"] if eave is not None else h < p["outbuilding_height_m"]
    if leaning and not low:
        # Height before size: 18 of Media's plain-walled "sheds" stood 5.5 to 18 m tall against a larger
        # building (review RG-05), windowless bays in a wall of windows
        return False
    if area < p["tiny_area_m2"]:
        return True
    if osm_use is not None:
        return False
    lower = eave < p["garage_eave_m"] if eave is not None else h < p["garage_height_m"]
    if area < p["shed_area_m2"]:
        return low or not fronted
    if area < p["outbuilding_area_m2"]:
        return low and not has_nsi
    if area < p["garage_area_m2"]:
        return lower and not fronted and not has_nsi
    return False


_INSTITUTIONAL = ("civic", "school", "medical", "institutional", "recreation")


def stories_of(wall_m: float, kind: str = "house", levels=None, nsi=None, p: dict | None = None,
               reviewed: bool = False) -> tuple[int, str]:
    """(stories, source) for a wall `wall_m` high on a building of `kind`.

    source "levels": `levels` (an OSM building:levels or a landmark's
    count) was taken, because it gives floors between floor_min_m and
    floor_max_m. A `reviewed` count (a landmark's) has no upper limit: a
    hall of two tall stories is what the reviewer wrote down.

    Otherwise, source "height", by the kind of building:
      "house"        two stories from house_story_walls_m[0] of wall, three
                     from [1] (measured on Media's eaves, see DEFAULTS),
                     then one more per floor_m
      "mixed", "retail"   floors of floor_m after commercial_extra_m is
                     taken off for the tall ground floor and the parapet
      public buildings    floors of institutional_floor_m
      "industrial", "utility"   floors of industrial_floor_m
      "parking"      decks of 3 m
      "worship"      a nave: one story, two from 9 m
      anything else  floors of floor_m
    Division rounds to the nearest whole floor. Where the wall stands
    within nsi_band_m of the height at which the count changes and `nsi`,
    the NSI story count, is one of the two counts in question (and leaves
    floors of floor_min_m or more), NSI decides: source "nsi". Always at
    least one.

    Pass the wall's height as measured: everything above is asked of that
    height plus eave_offset_m (DEFAULTS; 0 unless the roofs' base stands
    above the low side of the site, on which these heights were fitted)."""
    import math

    p = p or DEFAULTS
    wall_m = _judged(wall_m, p)
    try:
        n = int(round(float(levels))) if levels not in (None, "") else 0
    except (TypeError, ValueError):
        n = 0
    if n >= 1 and wall_m > 0 and p["floor_min_m"] <= wall_m / n and (reviewed or wall_m / n <= p["floor_max_m"]):
        return n, "levels"
    if kind == "parking":
        return max(1, int(math.floor(wall_m / 3.0 + 0.5))), "height"
    if kind == "worship":
        return (1 if wall_m < 9.0 else 2), "height"
    if kind == "house":
        marks = [float(v) for v in p["house_story_walls_m"]]
        step = float(p["floor_m"])

        def change(k):
            """The wall height from which the house has k + 1 stories."""
            return marks[k - 1] if k <= len(marks) else marks[-1] + (k - len(marks)) * step
    else:
        if kind in ("industrial", "utility"):
            floor = float(p["industrial_floor_m"])
        elif kind in _INSTITUTIONAL:
            floor = float(p["institutional_floor_m"])
        else:
            floor = float(p["floor_m"])
        extra = float(p["commercial_extra_m"]) if kind in ("mixed", "retail") else 0.0

        def change(k):
            return extra + (k + 0.5) * floor
    stories = 1
    while wall_m >= change(stories):
        stories += 1
    band = float(p["nsi_band_m"])
    if nsi and band > 0 and int(nsi) >= 1 and wall_m / int(nsi) >= p["floor_min_m"]:
        for k in (stories - 1, stories):  # the change below the wall, the change above it
            if k >= 1 and abs(wall_m - change(k)) <= band and int(nsi) in (k, k + 1):
                return int(nsi), "nsi"
    return stories, "height"


def house_form(area: float, stories: int, form: str | None, p: dict | None = None) -> bool:
    """Does a small office or shop stand in a house? Under house_area_m2,
    and with a pitched roof when the roof form is known ("pitched" or
    "mixed", not "flat"); when it is not known, with two stories or more
    (a one-story commercial building is a box built as one)."""
    p = p or DEFAULTS
    if area >= p["house_area_m2"]:
        return False
    if form is not None:
        return form != "flat"
    return stories >= 2


# Wall materials by kind of building: [(palette, weight)]. Typical for the
# kind in Media (local research: red and orange brick Victorians, some white
# stucco, fieldstone and frame siding; brick party-wall fronts on State
# Street, some painted; grey stone or white churches), not surveyed.
MATERIAL_MIX = {
    "house_attached": [("brick", 62), ("stucco", 14), ("siding", 16), ("fieldstone", 8)],
    "house_detached": [("brick", 38), ("siding", 30), ("stucco", 18), ("fieldstone", 14)],
    "apartment": [("brick", 60), ("buff", 25), ("stucco", 15)],
    "lodging": [("brick", 40), ("stucco", 35), ("buff", 25)],
    "mixed": [("brick", 64), ("painted", 24), ("stucco", 6), ("stone", 6)],
    "retail": [("brick", 35), ("painted", 30), ("concrete", 20), ("stucco", 15)],
    "office": [("brick", 50), ("concrete", 25), ("stucco", 25)],
    "commercial": [("brick", 45), ("painted", 25), ("concrete", 30)],
    "worship": [("greystone", 55), ("white", 25), ("brick", 20)],
    "school": [("brick", 60), ("stone", 40)],
    "civic": [("stone", 40), ("brick", 40), ("concrete", 20)],
    "medical": [("brick", 60), ("concrete", 40)],
    "institutional": [("brick", 50), ("stone", 30), ("stucco", 20)],
    "recreation": [("siding", 50), ("brick", 30), ("concrete", 20)],
    "industrial": [("metal", 45), ("concrete", 35), ("brick", 20)],
    "utility": [("concrete", 60), ("metal", 40)],
    "parking": [("concrete", 100)],
    # Sheds and garages: mostly painted frame. A windowless box in bright brick reads as a block of clay
    "outbuilding": [("siding", 62), ("stucco", 18), ("fieldstone", 10), ("brick", 10)],
}

# The "inventory_storefronts" value that keeps inventory-only shopfronts to
# flat-roofed footprint buildings (DEFAULTS)
INVENTORY_FLAT = "flat"
# The "band_line" values (DEFAULTS): what one floor height keeps where it cannot keep both
BAND_LINES = ("line", "rows")
# The part of a floor's height render.js paints as window (render/render.js,
# facadeColor; a test keeps these equal to the shader's numbers): the panes
# of a window grid, and the wide openings of a curtain wall or parking deck
# (band flag 8). The shader counts floors from world height 0, whatever the
# prism's own base and top: floors of "f", or, where a facade carries the
# two heights, a ground floor "f0" high under floors of "fu"
WINDOW_ROW = (0.3, 0.75)
WIDE_ROW = (0.12, 0.92)
# The share of a floor above which render.js starts a row of windows (its
# panes begin at 0.3 of the floor height): a parapet may be this much of the
# floor below it, less a margin
SHOP_PARAPET = 0.28
HOUSE_STYLES = {"detached": "detached", "twin": "twin", "row": "row_porch"}
USE_STYLE = {"apartment": "apartment_low", "lodging": "apartment_low", "mixed": "mixed_storefront",
             "retail": "commercial", "office": "other", "commercial": "other", "worship": "institutional",
             "school": "institutional", "civic": "institutional", "medical": "institutional",
             "institutional": "institutional", "recreation": "institutional", "industrial": "warehouse",
             "parking": "parking", "utility": facades.PLAIN_STYLE, "outbuilding": facades.PLAIN_STYLE}
# The uses a reviewed landmark entry may name: those records() draws as they are written. (FAMILY also
# holds "residential", what a land-use polygon says before a size makes it a house or flats; it has no
# style, and a landmark that named it stopped records() with a KeyError: review RG-11)
LANDMARK_USES = ("house", *USE_STYLE)


def _height(value) -> float | None:
    """A height in meters, or None for a missing, non-numeric, non-finite
    or non-positive one."""
    try:
        h = float(value)
    except (TypeError, ValueError):
        return None
    return h if h > 0 and h == h and h != float("inf") else None


def _leads(areas, is_split, shared, rank, found=None, sheds=None, close=None) -> tuple[list[int], list]:
    """(lead, along). lead[i]: the footprint a piece takes its use and
    colors from, or i itself. A piece is a footprint that is not a unit cut
    along party walls and leans on a larger footprint (one roof drawn as
    two polygons by two sources, an attached garage): its lead is the
    largest footprint it touches (of two equally large, the one whose id
    sorts first: rank), followed up to a footprint that leans on nothing.
    along[i]: for an addition (below), the footprint building it lies
    along, before the leads are followed up: the building it is judged
    against, an annex of it or a wing. None for everything else.

    found, sheds (the "lidar_additions" option): per item, is it a building
    the LiDAR found alone, and is it a shed by its own size and height
    (is_outbuilding, standing free)? An addition leans on the largest
    footprint building it touches, whatever their sizes ("building" means
    no shed: a scrap of footprint against a larger addition is its piece,
    as before, not its lead), and nothing leans on an addition that leans
    on it. close: the pairs of `shared` that touch as two footprints do
    (structures); the others only lie within an addition's wider reach
    (addition_gap_m). A building on the addition's own wall comes before a
    larger one across a gap: the reach is for an addition that touches no
    building. An addition that touches no footprint building is a piece
    like any other, and a footprint may still lean on a larger addition
    beside it: a third polygon behind an addition belongs, through it, to
    the building the addition lies along. Where that makes the leads run
    in a circle (buildings and additions in a ring around a court), the
    ring's largest footprint building leans on nothing and leads the
    others."""
    n = len(areas)
    touching: dict[int, list[int]] = {}
    for (i, j) in sorted(shared):
        touching.setdefault(i, []).append(j)
        touching.setdefault(j, []).append(i)
    lead = list(range(n))
    hosted = [False] * n
    if found is not None:
        for i in range(n):
            hosts = [j for j in touching.get(i, []) if not found[j] and not sheds[j]] if found[i] else []
            if close is not None:
                hosts = [j for j in hosts if (min(i, j), max(i, j)) in close] or hosts
            if hosts:
                lead[i], hosted[i] = max(hosts, key=lambda j: (areas[j], -rank[j])), True
    along = [lead[i] if hosted[i] else None for i in range(n)]
    for i in range(n):
        if is_split[i] or hosted[i]:
            continue
        bigger = [j for j in touching.get(i, []) if areas[j] > areas[i] and not (hosted[j] and lead[j] == i)]
        if bigger:
            lead[i] = max(bigger, key=lambda j: (areas[j], -rank[j]))
    top = []
    for i in range(n):
        j, seen = i, []
        while lead[j] != j and j not in seen:
            seen.append(j)
            j = lead[j]
        if lead[j] != j:
            # A ring: an addition may lean on a smaller building, so around a court the leads can run in
            # a circle. Its largest footprint building leans on nothing; the others follow round to it
            ring = seen[seen.index(j):]
            heads = [k for k in ring if found is None or not (found[k] or sheds[k])] or ring
            j = max(heads, key=lambda k: (areas[k], -rank[k]))
            lead[j] = j
        top.append(j)
    return top, along


def records(items, layers: dict, p: dict | None = None) -> list[dict]:
    """One facade record per item, in the items' order.

    items: [{"id", "geom", "props", "h", "eave", "form", "source"}]
      geom   a shapely polygon in local meters
      props  the footprint's properties ("split", "osm_id", "osm_building",
             "osm_amenity", "osm_levels"); {} or absent for a building
             found by LiDAR only
      h      the building's roof height above its base, meters (the top of
             a flat roof; the middle or ridge of a pitched one)
      eave   optional: the height of its walls. Stories and the floor
             height are counted on the eave where it is given, else on h
      form   optional: "flat", "pitched" or "mixed", the roof's form
      source optional: "lidar" for a building the LiDAR found alone (read
             by the options "lidar_additions" and "inventory_storefronts")
    The buildings of pixelmedia.roofs.build() can be passed as they are,
    with "props" added: "top_m" is read where there is no "h", "eave_m"
    where there is no "eave". Pass every building of the area at once:
    twins, rows and "behind a house" are read off the neighbours.

    layers: load_layers(cfg). p: params(cfg).

    Each record:
      "id"
      "facade"   facades.compact(spec): the scene building's "facade", for
                 the prisms that are walls (the body up to the eaves, and
                 blocks standing on it). A shed, garage or tank has style
                 id 0, which the renderer draws as a plain wall
      "color"    the wall color [r, g, b] (the facade's "w"), for the scene
                 building's "color"
      "record"   the synthesised record facades.facade_spec accepts
      "spec"     facades.facade_spec(record, wall_m, geom, seed, front=front)
      "wall_m"   the height of the wall the facade is drawn on (the eaves,
                 else the roof height), as measured. The stories were
                 counted on it plus eave_offset_m (DEFAULTS)
      "seed"     the id whose hash varies the color (a piece's lead's)
      "use", "use_source", "votes", "disagree"   see decide_use (a piece
                 of a larger footprint has that footprint's use and source)
      "outbuilding"   a shed or garage (plain walls); left out of
                 facade_match_rate. Also true for an addition that ends
                 under the eaves of the building it lies along
                 ("lidar_additions")
      "attachment"   for houses "detached", "twin" or "row", with
                 "attachment_source": "units" (cut along party walls),
                 "nsi" (two or more dwellings recorded in one footprint),
                 "landuse" (attached-housing land: a guess) or "default"
      "structure"   names the group of touching footprints it belongs to
                 (the id among them that sorts first); "units": how many of
                 the group are units cut along party walls
      "piece_of"  the id of the footprint it leans on and takes its wall
                 from (and, unless it is a shed, its whole record: use,
                 kind of wall, way of counting stories), or None: the
                 larger footprint it shares a wall with, or, for a building
                 the LiDAR found alone ("lidar_additions"), the footprint
                 building it lies along (followed up to a footprint that
                 leans on nothing). It says whose wall a piece wears and
                 decides nothing about the photo: 52 of Media's 54
                 additions built since the aerial photo have one, wings on
                 what was lawn and car park in 2021 among them (review
                 R-facades-trees-02). Whether a roof may wear the photo is
                 the roofs module's flag (new_since_photo) and the reviewed
                 photo overrides; nothing here reads either
      "style", "material", "material_source", "stories", "stories_source",
      "nsi_stories"
      "stories_kind"   the kind of building the stories were counted as
                 (stories_of: "house" also for an office in a house,
                 "outbuilding" for a shed); scene_fields counts the floors
                 of a part of the building by the same rule
      "front"    the street-facing wall directions its bands are painted on
      "front_m"  distance from its nearest street-facing wall to the
                 street, or None when it sees no street within reach
      "storefront_by"   what makes a building with a shopfront band a shop:
                 "core" (the main-street zone), "landuse" (mixed-use or
                 retail-center land), "osm" (a shop, restaurant or bank
                 tag), "landmark", or "inventory" (NSI or USA Structures
                 only); None without the band
      "landmark" the name of the landmark entry applied, or None
    """
    from shapely.strtree import STRtree

    p = p or DEFAULTS
    lift = _eave_offset(p)  # added to every measured height before it is judged; what is drawn is not lifted
    unlifted = {**p, "eave_offset_m": 0.0} if lift else p
    inventory = p["inventory_storefronts"]
    if inventory != INVENTORY_FLAT:
        if not isinstance(inventory, (bool, int)) and inventory is not None:
            raise ValueError(f'"inventory_storefronts" must be true, false or "{INVENTORY_FLAT}", not {inventory!r}')
        inventory = bool(inventory)
    items = list(items)
    n = len(items)
    geoms = [it["geom"] for it in items]
    areas = [float(g.area) for g in geoms]
    ev = evidence(items, layers, p)
    group, shared = structures(geoms, float(p["shared_wall_m"]))
    members: dict[int, list[int]] = {}
    for i, g in enumerate(group):
        members.setdefault(g, []).append(i)
    is_split = [bool((it.get("props") or {}).get("split")) for it in items]
    n_units = {g: sum(1 for i in idx if is_split[i]) for g, idx in members.items()}
    unit = [is_split[i] and n_units[group[i]] >= 2 for i in range(n)]
    # Ties and names go by id, not by position, so the records do not depend
    # on the order the buildings are passed in
    by_id = sorted(range(n), key=lambda i: str(items[i]["id"]))
    rank = [0] * n
    for position, i in enumerate(by_id):
        rank[i] = position
    first = {g: min(idx, key=lambda i: rank[i]) for g, idx in members.items()}
    # Buildings the LiDAR found alone, when they are to be read as additions ("lidar_additions"), and the
    # walls leads are read from: an addition's are measured with a wider reach (addition_gap_m)
    found = [it.get("source") == "lidar" for it in items] if p.get("lidar_additions") else None
    walls = shared
    if found is not None and any(found):
        walls, reach, tree = dict(shared), float(p["addition_gap_m"]), STRtree(geoms)
        for i in range(n):
            if not found[i]:
                continue
            for j in sorted(int(k) for k in tree.query(geoms[i].buffer(reach))):
                key = (min(i, j), max(i, j))
                if j == i or (found[j] and j < i):  # a pair of additions is measured once
                    continue
                length = _shared_wall(geoms[i], geoms[j], reach)
                if length >= float(p["shared_wall_m"]):
                    walls[key] = max(float(length), walls.get(key, 0.0))

    # The largest footprint on each land-use polygon
    lot_best: dict[int, int] = {}
    for i, e in enumerate(ev):
        if e["landuse"] is not None:
            k = e["landuse"]["index"]
            if k not in lot_best or areas[i] > areas[lot_best[k]]:
                lot_best[k] = i

    # Street-facing walls: nothing may stand between a wall and its street
    roads = layers.get("roads") or []
    reach = float(p["front_reach_m"])
    road_tree = STRtree(roads) if roads else None
    b_tree = STRtree(geoms) if geoms else None
    fronts = []
    for i, g in enumerate(geoms):
        hits = []
        if road_tree is not None:
            around = g.buffer(reach + 5)
            near = [roads[k] for k in sorted(int(k) for k in road_tree.query(around))]
            if near:
                others = [geoms[k] for k in sorted(int(k) for k in b_tree.query(around)) if k != i]
                hits = facades.front_hits(g, near, reach, blockers=others)
        fronts.append(hits)

    def directions(hits, corner):
        """The front, and for a corner building the side street's wall (at
        right angles: a rear wall on the next street is no front)."""
        if not hits:
            return []
        first = hits[0][1]
        dirs = [first]
        if corner:
            for _, d in hits[1:]:
                if abs(d[0] * first[0] + d[1] * first[1]) < 0.5:
                    dirs.append(d)
                    break
        return [[round(a, 6) + 0.0, round(b, 6) + 0.0] for a, b in dirs]

    decided = []
    for i, it in enumerate(items):
        e = ev[i]
        k = e["landuse"]["index"] if e["landuse"] is not None else None
        d = decide_use(e, areas[i], p, unit=unit[i], largest_on_lot=(k is None or lot_best.get(k) == i))
        h, eave = _height(it.get("h", it.get("top_m"))), _height(it.get("eave", it.get("eave_m")))
        d["h"], d["eave"] = h or 0.0, eave
        decided.append(d)

    def shed(i, leaning=False):
        d, e = decided[i], ev[i]
        return is_outbuilding(
            areas[i], d["h"], d["eave"], has_nsi=bool(e["nsi"]), fronted=bool(fronts[i]), unit=unit[i],
            osm_use=d["votes"]["osm"], pinned=e["landmark"] is not None, leaning=leaning, p=p)

    for i in range(n):
        decided[i]["outbuilding"] = shed(i)
    lead, along = _leads(areas, is_split, walls, rank, found, [d["outbuilding"] for d in decided], close=shared)
    # A piece that leans on a building (its lead leans on nothing, so the lead's own verdict is final;
    # beside a shed a scrap stays what its size says) is judged by its height before its size
    for i in range(n):
        if lead[i] != i and decided[i]["outbuilding"] and not decided[lead[i]]["outbuilding"]:
            decided[i]["outbuilding"] = shed(i, leaning=True)

    look: dict[int, dict] = {}  # per built item: the kind of wall it got and how its stories were counted

    def build(i, top, beside=None):
        """The record of item i; top: the finished record of its lead when
        it is a piece of another footprint; beside: for an addition, the
        finished record of the footprint building it lies along (along[i])."""
        it, e, d = items[i], ev[i], decided[i]
        mark = e["landmark"]
        outbuilding = d["outbuilding"]
        if beside is not None and top is not None and mark is None and not top["outbuilding"]:
            # An addition along a footprint building: part of it when its walls reach that building's
            # eaves. When they end half a floor or more below (then it cannot carry all the rows of
            # windows the building's own wall has) it is an annex in the building's wall color if it is
            # also low, a podium or a court (DEFAULTS, annex_wall_share); else a lower wing, with windows.
            # "That building" is the one it lies along, which may itself be a piece of a larger one: the
            # wing of a house, not the house six meters away (review R-facades-trees-05). Use and colors
            # are the lead's all the same. Both walls are compared as they are judged (eave_offset_m)
            own = _judged(d["eave"] if d["eave"] is not None else d["h"], p)
            eaves = float(beside["wall_m"]) + look[along[i]]["lift"]
            story = eaves / max(int(beside["stories"]), 1)
            outbuilding = int(math.floor(own / story + 0.5)) < int(beside["stories"]) and (
                own < float(p["outbuilding_eave_m"]) or own < float(p["annex_wall_share"]) * eaves
                or _enclosed(geoms[i], geoms[along[i]], float(p["annex_reach_m"])) >= float(p["annex_enclosed_share"]))
        if mark is not None or (top is not None and top["outbuilding"] and not outbuilding):
            top = None  # a landmark, or a building leaning on a shed, stands for itself
        # A piece that is no shed is one building with its lead: its use, its kind of wall, its way of
        # counting stories and its colors are the lead's, not ones judged on the piece's own few meters
        adopted = top is not None and not outbuilding
        use = top["use"] if adopted else d["use"]
        use_source = top["use_source"] if adopted else d["source"]
        disagree = [name for name in SOURCES if d["votes"][name] not in (None, "outbuilding")
                    and FAMILY[d["votes"][name]] != FAMILY[use]]
        codes = [x["occ"].split("-")[0] for x in e["nsi"]]
        lot = d["votes"]["landuse"]
        core = bool(e["zone"] and e["zone"].get("core"))
        hits = fronts[i]

        # --- stories and floor height
        wall = d["eave"] if d["eave"] is not None else d["h"]
        measured = wall > 0
        if not measured:
            wall = float(p["floor_m"])  # no height at all: one story (a stand-in, not lifted)
        pinned_stories = mark.get("stories") if mark is not None else None
        nsi_stories = max((x["stories"] for x in e["nsi"]), default=0) or None
        # An office in a house-sized building is counted like a house
        as_house = look[lead[i]]["as_house"] if adopted else \
            (use == "house" or (use == "office" and areas[i] < p["house_area_m2"] and not unit[i] and not core))
        counted = wall
        if as_house and d["eave"] is None and it.get("form") != "flat":
            counted = max(wall - float(p["pitch_allowance_m"]), 0.5 * wall)
        counted_as = "outbuilding" if outbuilding else ("house" if as_house else use)
        stories, stories_source = stories_of(
            counted, counted_as, pinned_stories or e["osm"].get("building:levels"), nsi_stories,
            p if measured else unlifted, reviewed=bool(pinned_stories))
        if stories_source == "levels":
            stories_source = "landmark" if pinned_stories else "osm"
        elif use == "house" and not outbuilding and stories > int(p["house_max_stories"]):
            # floors no taller than house_max_floor_m, on the wall as it is judged
            fewest = int(-(-(wall + lift if measured else wall) // float(p["house_max_floor_m"])))
            capped = max(int(p["house_max_stories"]), fewest)
            if capped < stories:
                stories, stories_source = capped, "cap"

        # --- houses: detached, twin or row
        attachment = attachment_source = None
        if use == "house" and not outbuilding:
            dwellings = sum(1 for c in codes if c in ("RES1", "RES2")) + 2 * sum(1 for c in codes if c == "RES3A")
            if top is not None and top["attachment"]:
                attachment, attachment_source = top["attachment"], top["attachment_source"]
            elif unit[i]:
                attachment, attachment_source = ("twin" if n_units[group[i]] == 2 else "row"), "units"
            elif dwellings >= 3 and areas[i] >= p["big_area_m2"]:
                attachment, attachment_source = "row", "nsi"
            elif dwellings >= 2:
                attachment, attachment_source = "twin", "nsi"
            elif lot == "residential" and areas[i] >= p["twin_area_m2"]:
                attachment, attachment_source = "twin", "landuse"
            else:
                attachment = "detached"
                attachment_source = "landuse" if lot in ("house", "residential") else "default"

        # --- the look: which kind of wall, which bands
        sure_shop = (d["votes"]["osm"] == "retail" or lot in ("retail", "mixed") or core
                     or use_source == "landmark" or unit[i])
        in_house = (use == "office" or (use == "retail" and not sure_shop)) and not unit[i] and not core \
            and house_form(areas[i], stories, it.get("form"), p)
        if outbuilding:
            kind, style = "outbuilding", facades.PLAIN_STYLE
        elif adopted:
            kind, style = look[lead[i]]["kind"], top["style"]
        elif use == "house":
            kind, style = "house", HOUSE_STYLES[attachment]
        elif in_house:
            # An office or a shop in an old house keeps the house's front
            kind, style = "house", ("twin" if lot == "residential" and areas[i] >= p["twin_area_m2"] else "detached")
        else:
            kind, style = use, USE_STYLE[use]
        look[i] = {"kind": kind, "as_house": as_house, "lift": lift if measured else 0.0}
        porch = storefront = cornice = wide = False
        front, shop_by = [], None
        if kind == "house":
            front = directions(hits, corner=False)
            porch = bool(front)
        elif kind in ("mixed", "retail"):
            # What says this is a shop
            if core:
                shop_by = "core"
            elif lot in ("mixed", "retail"):
                shop_by = "landuse"
            elif d["votes"]["osm"] == "retail":
                shop_by = "osm"
            elif use_source == "landmark":
                shop_by = "landmark"
            else:
                shop_by = "inventory"
            # A shop in a row or in the core wraps its corner; a free-standing
            # store has one shopfront, towards its street
            front = directions(hits, corner=kind == "mixed" or core or unit[i])
            believed = shop_by != "inventory" or inventory is True or (
                inventory == INVENTORY_FLAT and it.get("form") == "flat" and it.get("source") != "lidar")
            storefront = bool(front) and believed
            cornice = True
        elif kind == "parking":
            wide = True
        if mark is not None:
            if "porch" in mark:
                porch = bool(mark["porch"]) and bool(hits)
            if "storefront" in mark:
                storefront = bool(mark["storefront"]) and bool(hits)
            if "cornice" in mark:
                cornice = bool(mark["cornice"])
            if (porch or storefront) and not front:
                front = directions(hits, corner=storefront)
        if not (porch or storefront):
            front = []

        # --- material and color
        material_source = "palette"
        wall_rgb = None
        if top is not None:
            # A piece wears its lead's wall
            material, color_key, seed = top["material"], top["record"]["color_key"], top["seed"]
            wall_rgb = top["record"].get("wall_rgb")
            material_source = top["material_source"]
            neutral = bool(top["record"].get("neutral"))
        else:
            seed = it["id"]
            color_key = str(it["id"])
            if kind == "house":
                attached = attachment in ("twin", "row") or lot == "residential"
                mix = "house_attached" if attached else "house_detached"
                if unit[i] and use == "house":
                    color_key = f"s{items[first[group[i]]]['id']}"  # the halves of a twin, a row's houses: one brick
            else:
                mix = kind
            material = _weighted(MATERIAL_MIX[mix], color_key)
            if mark is not None and mark.get("material"):
                material, material_source = mark["material"], "landmark"
            if mark is not None and mark.get("wall_rgb") is not None:
                wall_rgb = [int(c) for c in mark["wall_rgb"]]
            limit = p.get("neutral_paint_m2")
            neutral = limit is not None and areas[i] >= float(limit) and material in facades.NEUTRAL
        floor = wall / stories
        if storefront and stories == 1:
            # A one-story shop: the shopfront band fills its floor (glass,
            # then the sign band), so on a floor as high as the wall the
            # whole front is dark. Keep the top of the wall as a parapet:
            # as much as fits without a second row of windows starting in it
            floor = wall / (1.0 + SHOP_PARAPET)
        record = {"style": style, "material": material, "number_stories": stories,
                  "porch": porch, "storefront": storefront, "cornice": cornice,
                  "color_key": str(color_key), "floor_m": round(floor, 2)}
        if wide:
            record["wide"] = True
        if neutral:
            record["neutral"] = True
        if storefront and p.get("shop_window_rgb"):
            record["window_rgb"] = [int(c) for c in p["shop_window_rgb"]]
        if wall_rgb is not None:
            record["wall_rgb"] = list(wall_rgb)
        spec = facades.facade_spec(record, wall, it["geom"], seed, front=front)
        return {
            "id": it["id"], "facade": facades.compact(spec), "color": list(spec["wall_rgb"]),
            "record": record, "spec": spec, "wall_m": round(wall, 2), "seed": seed,
            "use": use, "use_source": use_source, "votes": d["votes"], "disagree": disagree,
            "outbuilding": outbuilding, "attachment": attachment, "attachment_source": attachment_source,
            "structure": items[first[group[i]]]["id"], "units": n_units[group[i]],
            "piece_of": items[lead[i]]["id"] if top is not None else None,
            "style": style, "material": material, "material_source": material_source,
            "stories": stories, "stories_source": stories_source, "stories_kind": counted_as,
            "nsi_stories": nsi_stories,
            "front": front, "front_m": round(hits[0][0], 1) if hits else None,
            "storefront_by": shop_by if storefront else None,
            "landmark": mark["name"] if mark is not None else None,
        }

    built: dict[int, dict] = {}
    for i in range(n):
        if lead[i] == i:
            built[i] = build(i, None)
    for i in range(n):
        if lead[i] != i and along[i] is None:
            built[i] = build(i, built[lead[i]])
    for i in range(n):  # additions last: each is judged against the finished record of the building it lies along
        if lead[i] != i and along[i] is not None:
            built[i] = build(i, built[lead[i]], built[along[i]])
    return [built[i] for i in range(n)]


def summary(recs) -> dict:
    """QA counts for the scene's QA file.

    "facade_match_rate" is the share of buildings, outbuildings aside,
    whose use came from a source (a landmark, OSM, land use, NSI, USA
    Structures or zoning) rather than the size default; the region runner's
    facade gate reads it. "facade_confirmed_rate" is stricter: the share
    whose use is named, in the same family, by two sources or more.
    "facade_disagreements" counts, per source, the buildings where it names
    another family than the decision. Counts by style and material are over
    all buildings; the others leave outbuildings out."""
    recs = list(recs)
    main = [r for r in recs if not r["outbuilding"]]
    matched = sum(1 for r in main if r["use_source"] != "default")
    confirmed = 0
    for r in main:
        family = FAMILY[r["use"]]
        backers = [s for s in SOURCES if r["votes"].get(s) not in (None, "outbuilding")
                   and FAMILY[r["votes"][s]] == family]
        confirmed += len(backers) >= 2
    compared = [r for r in main if r["nsi_stories"]]

    def counts(key, rows):
        return dict(sorted(Counter(str(r[key]) for r in rows).items(), key=lambda kv: (-kv[1], kv[0])))

    houses = [r for r in main if r["attachment"]]
    return {
        "facade_buildings": len(recs),
        "facade_outbuildings": len(recs) - len(main),
        "facade_match_rate": round(matched / max(len(main), 1), 3),
        "facade_confirmed_rate": round(confirmed / max(len(main), 1), 3),
        "facade_use_source": counts("use_source", main),
        "facade_uses": counts("use", main),
        "facade_styles": counts("style", recs),
        "facade_materials": counts("material", recs),
        "facade_material_source": counts("material_source", recs),
        "facade_attachment": counts("attachment", houses),
        "facade_attachment_source": counts("attachment_source", houses),
        "facade_stories": counts("stories", main),
        "facade_stories_source": counts("stories_source", main),
        "facade_stories_vs_nsi": {
            "compared": len(compared),
            "equal": sum(1 for r in compared if r["stories"] == r["nsi_stories"]),
            "more_than_nsi": sum(1 for r in compared if r["stories"] > r["nsi_stories"]),
            "fewer_than_nsi": sum(1 for r in compared if r["stories"] < r["nsi_stories"]),
        },
        "facade_street_fronts": sum(1 for r in main if r["front_m"] is not None),
        "facade_storefront_by": counts("storefront_by", [r for r in main if r["storefront_by"]]),
        "facade_bands": {
            "porch": sum(1 for r in main if r["spec"]["porch"]),
            "storefront": sum(1 for r in main if r["spec"]["storefront"]),
            "cornice": sum(1 for r in main if r["spec"]["cornice"]),
            "wide": sum(1 for r in main if r["spec"].get("wide")),
        },
        "facade_disagreements": {s: sum(1 for r in main if s in r["disagree"]) for s in SOURCES},
        "facade_landmarks": sorted({r["landmark"] for r in recs if r["landmark"]}),
    }


def for_area(cfg: dict, heights: dict | None = None, eaves: dict | None = None, forms: dict | None = None, *,
             raw=None, landmarks=None, **overrides) -> list[dict]:
    """records() for every footprint of the area's footprint file, in file
    order. heights, eaves and forms: {objectid: value}; a footprint without
    a height gets the config's default_building_height_m. Without `heights`
    the LiDAR box heights of preview.baseline_buildings(cfg) are used. For
    previews and checks: the scene build calls records() with the buildings
    it has shaped (dropped, added and snapped footprints included)."""
    items = load_buildings(cfg)
    if heights is None:
        from . import preview

        heights = {b["id"]: b["h"] for b in preview.baseline_buildings(cfg)}
    default = float(cfg.get("default_building_height_m", 7.0))
    for it in items:
        it["h"] = float(heights.get(it["id"], default))
        it["eave"] = (eaves or {}).get(it["id"])
        it["form"] = (forms or {}).get(it["id"])
    return records(items, load_layers(cfg, raw=raw, landmarks=landmarks), params(cfg, **overrides))


def _part_stories(rec: dict, top: float, p: dict) -> int:
    """How many floors a wall `top` meters high has on the building of a
    record: what the module's own story rule (stories_of) makes of that
    height for the kind of building the record's stories were counted as
    ("stories_kind"), with a house's cap on its rows as records() applies
    it. The nearest whole number of the building's story (wall_m / stories)
    was tried first and is wrong for houses, whose rule is no division: a
    6.2 m wing of a two-story house with eaves at 8.6 m came out as one
    floor (review R-facades-trees-04).

    Where a reviewed count set the record's stories (a landmark's:
    stories_source "landmark"), the building's story is known, and a part
    holds the nearest whole number of it, taken as stories_of takes a
    reviewed count (floors of floor_min_m or more).

    `top` is the part's height as measured. It stands on the same base as
    the building's eaves, so it is judged with the same eave_offset_m
    (stories_of adds it; the cap is asked of the lifted height too)."""
    kind = rec.get("stories_kind") or ("house" if rec.get("style") in HOUSE_STYLES.values() else rec.get("use"))
    levels = None
    if rec.get("stories_source") == "landmark":
        levels = int(math.floor(top * max(int(rec["stories"]), 1) / float(rec["wall_m"]) + 0.5))
    n, source = stories_of(top, kind or "other", levels, None, p, reviewed=levels is not None)
    cap = int(p["house_max_stories"])
    if source == "height" and rec.get("use") == "house" and n > cap:
        n = min(n, max(cap, int(-(-_judged(top, p) // float(p["house_max_floor_m"])))))  # as records() caps a house
    return n


def _cuts_a_row(floor: float, top: float, p: dict) -> bool:
    """Would a wall `top` meters high from the ground, with floors of
    `floor`, show a row of windows cut at its top (row_cut_m: enough of the
    row showing, enough of it missing)? Only the row of the floor the top
    lies in can be."""
    shows, missing = (float(v) for v in p["row_cut_m"])
    k = math.floor(top / floor)
    return top - (k + WINDOW_ROW[0]) * floor >= shows and (k + WINDOW_ROW[1]) * floor - top >= missing


def _window_wall(rec: dict, p: dict) -> float:
    """The height under which a wall of a record's building has no room
    for a window: window_wall_m, or, for a house (a record drawn with a
    house's front, HOUSE_STYLES) where the parameters set it,
    house_window_wall_m (DEFAULTS). ValueError for a house_window_wall_m
    that is no finite number of 0 or more, whatever the building."""
    limit = p.get("house_window_wall_m")
    if limit is None:
        return float(p["window_wall_m"])
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 <= limit < float("inf"):
        raise ValueError(f'"house_window_wall_m" must be a number of meters, 0 or more, not {limit!r}')
    return float(limit) if rec.get("style") in HOUSE_STYLES.values() else float(p["window_wall_m"])


def _wall_floors(rec: dict, facade: dict, top: float, p: dict) -> tuple[float, float | None, float | None] | None:
    """(f, f0, fu): the floor heights for a wall that stands `top` meters
    high from the ground, on a building with windows. None for a wall
    without room for a window (_window_wall: under window_wall_m, or, for
    a house, under house_window_wall_m): plain. See scene_fields.

    f is the height of every floor from the ground up: the record's on the
    wall the record was fitted to; the wall's own height on a house's wall
    under window_wall_m that house_window_wall_m lets through (one floor,
    one row of windows); else, on a building with a porch or a
    shopfront, the record's again where its floors cut no row at this
    wall's top (_cuts_a_row), so that the band is one line along the
    building; else the wall's own: its height divided into the floors the
    story rule counts (_part_stories), a one-story shop front keeping its
    parapet as in records().

    f0 and fu are given (not None) only where a band's line and whole rows
    cannot both be had with one floor height (f is then the record's, or
    with band_line "rows" the nearest to it that shows the wall's rows
    whole): the record's floor height for
    the ground floor, and the height of the floors above it. Those are the
    story rule's count less the ground floor, each at least a half story
    (half of floor_min_m: a knee wall with low windows) and at most
    floor_max_m; with no room for one, fu is the smallest height at which
    no row of windows starts under the wall's top."""
    if top < _window_wall(rec, p):
        return None
    record = float(facade["f"])
    if abs(top - float(rec["wall_m"])) < 0.005:
        return record, None, None  # the wall the record was fitted to
    if top < p["window_wall_m"]:
        return round(top, 2), None, None  # a house's low wall: one floor as high as itself (scene_fields: no band)
    bands = int(facade["b"])
    n = _part_stories(rec, top, p)
    if n == 1 and bands & facades.BAND_STOREFRONT:
        own = round(top / (1.0 + SHOP_PARAPET), 2)  # a one-story shop front keeps its parapet (records())
    else:
        own = round(top / n, 2)
    if not bands & (facades.BAND_STOREFRONT | facades.BAND_PORCH) or top < WINDOW_ROW[1] * record:
        return own, None, None  # no band; or a part lower than the band itself, whose top would cut its row
    if not _cuts_a_row(record, top, p):
        return record, None, None
    if p["band_line"] not in BAND_LINES:
        raise ValueError(f'"band_line" must be one of {", ".join(BAND_LINES)}, not {p["band_line"]!r}')
    if p["band_line"] == "line":
        one = record
    elif n == 1 and bands & facades.BAND_STOREFRONT:
        one = own  # a one-story shop front: its parapet leaves no choice
    else:
        # The floor heights that show the wall's n rows whole run from the one at which the next row would
        # start right at the wall's top to the one at which the top row ends there. The nearest of them to
        # the record's (to a centimeter, rounded into the range)
        low = math.ceil(top / (n + WINDOW_ROW[0]) * 100.0 - 1e-9) / 100.0
        high = math.floor(top / (n - 1 + WINDOW_ROW[1]) * 100.0 + 1e-9) / 100.0
        one = min(max(record, low), high)
    above = top - record
    m = min(n - 1, int(above // (0.5 * float(p["floor_min_m"]))))
    if m >= 1:
        m = max(m, int(math.ceil(above / float(p["floor_max_m"]))))
        return one, record, round(above / m, 2)
    return one, record, math.ceil(above / WINDOW_ROW[0] * 100.0 - 1e-9) / 100.0


def _holds_a_row(facade: dict, z0: float, h: float) -> bool:
    """Does a whole row of windows fit on a wall part from z0 to h, as
    render.js paints the facade's floors (counted from height 0)?"""
    floor = float(facade["f"])
    lo, hi = WIDE_ROW if int(facade["b"]) & facades.BAND_GLASS else WINDOW_ROW
    first = math.ceil((z0 - 1e-6) / floor - lo)  # the first row that starts at or above the base
    return (first + hi) * floor <= h + 1e-6


def scene_fields(rec: dict, kind: str = "body", *, area_m2: float | None = None, h: float | None = None,
                 largest: bool = False, z0: float | None = None, wall_top: float | None = None,
                 p: dict | None = None) -> dict:
    """What to merge into a scene prism of the building a record is for, by
    the kind of part (pixelmedia.roofs):

      "body", "block"  {"facade", "color"}: the walls, with their windows
      "gable"          {"facade", "color"}: a slab of wall at a gable end,
                       in the wall color but plain (the facade with style
                       id 0 and no bands): it is a few decimeters thick
                       and stands above the eaves, where a window grid
                       would start a row and cut it off. It carries a
                       facade all the same, so that the wall color holds
                       whatever "color" the scene build computes
      "spire"          the same plain variant: the prisms of a steeple
      "roof"           {}: a tier of a pitched roof; its sides are roof,
                       not wall, and the caller colors it

    One record is made per building, fitted to its eave height. The part's
    own size (all optional; without them a part gets the record as it is)
    fits it to the part. building_fields() works all of this out from the
    parts of one building and is the call for a scene build.

      area_m2, largest   the part's plan area, and whether it is its
                 building's largest wall part. A "block" under
                 small_block_m2 that is not the largest and continues no
                 wall (wall_top) is plain: a stair head, a penthouse, a
                 steeple's stem (review L-08)
      h, z0      the part's top and base above the building's base (z0
                 None or 0: it stands on the ground). render.js counts
                 floors from the ground, of one height per prism ("f")
                 unless the facade gives two (below), and one floor height
                 per building cut a row of windows at the top of every
                 lower wing and taller block (RG-08).
                 A part on the ground gets a floor height "f" that divides
                 its own height into the floors the module's story rule
                 counts for a wall that high on this kind of building
                 (_part_stories). A one-story shop front keeps its
                 parapet; a wall under window_wall_m is plain, as a whole
                 building that low is. With house_window_wall_m a wall of
                 a house (HOUSE_STYLES) is plain only under that height,
                 and from there up to window_wall_m it carries one row of
                 windows on a floor as high as itself, without the
                 building's porch band; the wall the record was fitted to
                 (a house whose own eaves are that low) wears the record,
                 band and all.
                 On a building with a porch or a shopfront the band is
                 painted on the ground floor, by the prism's floor height:
                 with every part's floors its own, the band stepped along
                 one street front on 633 of Media's 2,058 such buildings
                 (R-facades-trees-04). So there a part keeps the record's
                 floor height wherever the record's floors cut no row at
                 its top (row_cut_m), and the band is one line. Where they
                 would (on Media: 159 parts of 132 buildings) one floor
                 height cannot give both the line and whole rows. The
                 facade then also carries "f0" and "fu": the record's
                 floor height for the ground floor and the height of the
                 floors above it. render/render.js reads the two (where
                 both are above 0) and paints the band on the building's
                 line under whole rows. "f" is for a renderer that reads
                 one floor height per prism, and band_line says which it
                 keeps: the line (the default: "f" is the record's, and
                 the row is cut at the part's top) or the rows ("f" is the
                 floor height nearest to the record's that shows the
                 part's rows whole, and the band steps a little).
                 A part lower than the band itself keeps its own floors.
                 A raised block (z0 above 0) that continues no wall stands
                 on roof tiers: it keeps the building's floor height and is
                 plain unless a whole row of windows fits between its base
                 and its top
      wall_top   the top of the wall the part belongs to, when that wall
                 is more than the part itself. pixelmedia.roofs draws the
                 wall between a roof's lowest eaves and its true eaves as a
                 raised block that stands flush on the body: the two are
                 one wall, as high as the block's top (the building's eave
                 height, for 209 of Media's 225 raised blocks). Both then
                 get the floor heights of that wall, and a row of windows
                 may run across the joint between the two prisms
      p          params(cfg), for small_block_m2, window_wall_m,
                 house_window_wall_m, row_cut_m, band_line and the story
                 rule's numbers,
                 eave_offset_m among them: a part's floors are counted
                 on its height plus the offset, as the building's stories
                 are, and divide the height it is drawn with
                 (DEFAULTS when None)

    A plain record (a shed, a tank) is plain whatever the part."""
    if kind == "roof":
        return {}
    facade = dict(rec["facade"])
    plain = kind in ("gable", "spire")
    if not plain and int(facade["s"]) != 0:
        p = p or DEFAULTS
        raised = bool(z0) and float(z0) > 0
        if kind == "block" and wall_top is None and area_m2 is not None and not largest \
                and float(area_m2) < p["small_block_m2"]:
            plain = True
        elif wall_top is not None or (h is not None and not raised):
            top = float(wall_top if wall_top is not None else h)
            floors = _wall_floors(rec, facade, top, p)
            if floors is None:
                plain = True
            else:
                facade["f"] = floors[0]
                if floors[1] is not None:
                    facade["f0"], facade["fu"] = floors[1], floors[2]
                if top < p["window_wall_m"] and abs(top - float(rec["wall_m"])) >= 0.005:
                    # A house's low wall that house_window_wall_m lets through: the row of windows and no
                    # porch. The band is painted by the ground floor's height, and on a floor this low it
                    # would be a second line under the building's own
                    facade["b"] = int(facade["b"]) & ~(facades.BAND_STOREFRONT | facades.BAND_PORCH)
                    facade.pop("d", None)
        elif h is not None:
            plain = not _holds_a_row(facade, float(z0), float(h))
    if plain:
        facade.update(s=0, b=0)
        facade.pop("d", None)
    return {"facade": facade, "color": list(rec["color"])}


def _rings_area(polys) -> float:
    """Plan area of scene polys [[exterior, hole, ...], ...] (rings of
    [east, north] points, open or closed)."""
    def ring(pts):
        return 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, list(pts[1:]) + [pts[0]])))

    return float(sum(ring(rings[0]) - sum(ring(hole) for hole in rings[1:]) for rings in polys if rings))


def building_fields(rec: dict, parts, p: dict | None = None) -> list[dict]:
    """scene_fields() for every part of one building, in the parts' order:
    what a scene build merges into each prism.

    rec: the building's record. parts: its parts as pixelmedia.roofs makes
    them ({"polys": [[exterior, hole, ...]], "h", "z0", "kind", "segment"}).
    Each wall part ("body", "block") is given its own plan area, top and
    base, and the largest of them (of equals, the first) is marked as such.
    A raised block that starts where a part on the ground of the same roof
    segment ends, and covers more than half of it, is one wall with that
    part (wall_top: the block's top). See scene_fields for what follows
    from each. p: params(cfg)."""
    parts = list(parts)
    areas = [_rings_area(part["polys"]) if part["kind"] in ("body", "block") else None for part in parts]
    walls = [k for k, a in enumerate(areas) if a is not None]
    largest = max(walls, key=lambda k: (areas[k], -k)) if walls else None
    base = {k: float(parts[k].get("z0") or 0.0) for k in walls}
    wall_top: dict[int, float] = {}
    for g in walls:
        segment = parts[g].get("segment")
        if base[g] > 0 or segment is None:
            continue
        on = [r for r in walls if base[r] > 0 and parts[r].get("segment") == segment
              and abs(base[r] - float(parts[g]["h"])) < 0.05 and areas[r] > 0.5 * areas[g]]
        if on:
            top = max(float(parts[r]["h"]) for r in on)
            for k in (g, *on):
                wall_top[k] = top
    return [scene_fields(rec, part["kind"], area_m2=areas[k], h=part.get("h"), z0=base.get(k, 0.0),
                         largest=(k == largest), wall_top=wall_top.get(k), p=p) for k, part in enumerate(parts)]
