"""Tracks on the ground photo (pixelmedia.railpaint): what is painted where
(a bed, sleepers and two rails on a track's own ground; the rails alone in
a roadway; nothing under a road's bridge; the whole track on a bridge of
its own), how tracks meet (routes through switches, a branch at a track's
side, rounded corners), where the lines and their tags come from, the
options' check, and the paint itself. Synthetic lines and photos; the last
test reads Media's real files and skips without them."""

import json

import numpy as np
import pytest
import shapely
from PIL import Image, ImageFilter
from shapely.geometry import LineString, Point, Polygon

from pixelmedia import railpaint as rp
from pixelmedia.photogrid import MosaicGrid, merc_px
from pixelmedia.projection import LocalFrame

FRAME = LocalFrame([-75.40, 39.91, -75.38, 39.93], origin=(-75.3889, 39.9208))
LAWN = (118, 128, 96)
HALF = (rp.GAUGE_M + rp.RAIL_M) / 2.0  # from a track's centre line to its rails' outer edges
TRAM_HALF = (rp.TRAM_GAUGE_M + rp.RAIL_M) / 2.0  # ... and a tram's


def _photo(width=900, height=700):
    """(rgb, grid, east, north): a lawn of 206 m by 160 m around the frame's
    origin, with a little noise, and the local meters of every pixel
    center."""
    cx, cy = merc_px(-75.3889, 39.9208, 19)
    grid = MosaicGrid(19, int(cx) - width // 2, int(cy) - height // 2, width, height, FRAME)
    rng = np.random.default_rng(3)
    rgb = np.clip(np.rint(np.array(LAWN, float) + rng.normal(0, 3.0, (height, width, 1))), 0, 255).astype(np.uint8)
    e, n = grid.centers_local()
    return rgb, grid, e, n


def _track(*points, **more):
    return {"line": LineString(points), "railway": "rail", "bridge": False, **more}


def _road(*points, highway="residential", **more):
    return {"line": LineString(points), "highway": highway, "bridge": False, **more}


def _is(pixels, colour, tolerance=0):
    return np.abs(pixels.astype(int) - np.asarray(colour, int)).max(axis=-1) <= tolerance


def _paint(tracks, roads=(), **more):
    rgb, grid, e, n = _photo()
    layout = {k: more.pop(k) for k in ("gauge_m", "tram_gauge_m", "rail_m", "sleeper_m", "pitch_m", "bed_half_m") if k in more}
    shapes = rp.layout(tracks, roads, **layout)
    out, report = rp.paint_tracks(rgb, grid, shapes, **more)
    return rgb, out, report, e, n, shapes


# ------------------------------------------------------------ a track on its own ground


def test_a_track_is_a_bed_with_two_rails_and_sleepers_where_its_line_is():
    # a track that runs east-west 20 m north of the origin, and nothing 20 m south of it: a paint that is
    # mirrored, turned or shifted lands elsewhere
    rgb, out, report, e, n, _ = _paint([_track((-80, 20), (80, 20))])
    assert out is not rgb and out.dtype == np.uint8 and out.shape == rgb.shape
    along = np.abs(e) < 70
    off = n - 20.0  # meters north of the track's centre line
    for side in (-1, 1):  # the two rails: RAIL_M wide, GAUGE_M apart from centre to centre
        rail = along & (np.abs(off - side * rp.GAUGE_M / 2) < rp.RAIL_M / 2 - 0.13)
        assert rail.sum() > 1000 and _is(out[rail], rp.RAIL_RGB).all(), side
    # between the rails: sleepers and the bed in turn, as many sleepers as fit the line at the pitch
    middle = np.abs(off) < 0.1
    row = np.nonzero(middle.any(axis=1))[0][0]
    cells = out[row, :]
    wood = _is(cells, rp.SLEEPER_RGB)
    assert _is(cells[~wood & (np.abs(e[row]) < 79)], rp.BED_RGB).all()
    starts = np.nonzero(wood[1:] & ~wood[:-1])[0]
    assert len(starts) == round(160 / rp.SLEEPER_PITCH_M) == 76
    pitch = np.diff(e[row][starts])
    assert np.abs(pitch - 160 / 76).max() < 0.25  # one photo pixel is 0.23 m
    assert 0.6 < wood.sum() * 0.2293 / len(starts) < 0.8  # each SLEEPER_M long along the track
    # the sleepers reach the rails' outer edges and no further
    beyond = along & (np.abs(off) > HALF + 0.25) & (np.abs(off) < rp.BED_HALF_M - rp.BED_EDGE_M - 0.25)
    assert _is(out[beyond], rp.BED_RGB).all()
    # the bed: BED_HALF_M to each side, and not one pixel beyond it
    assert np.array_equal(out[np.abs(off) > rp.BED_HALF_M + 0.25], rgb[np.abs(off) > rp.BED_HALF_M + 0.25])
    assert np.array_equal(out[n < 0], rgb[n < 0]), "nothing south of the origin"
    changed = (out != rgb).any(axis=2)
    assert report["pixels"] == int(changed.sum()) and changed[along & (np.abs(off) < rp.BED_HALF_M - 1.0)].all()
    assert report["rail_px"] + report["sleeper_px"] + report["bed_px"] >= report["pixels"]
    assert report["rail_px"] == int(_is(out, rp.RAIL_RGB).sum()) and report["sleeper_px"] == int(_is(out, rp.SLEEPER_RGB).sum())
    assert report["bed"] == list(rp.BED_RGB) and report["edge_m"] == rp.BED_EDGE_M
    json.dumps(report)


def test_a_track_that_runs_north_has_its_rails_east_and_west_of_its_line():
    rgb, out, _, e, n, _ = _paint([_track((-40, -60), (-40, 60))])
    for side in (-1, 1):
        rail = (np.abs(n) < 50) & (np.abs(e + 40 - side * rp.GAUGE_M / 2) < rp.RAIL_M / 2 - 0.13)
        assert rail.sum() > 700 and _is(out[rail], rp.RAIL_RGB).all()
    assert np.array_equal(out[e > -40 + rp.BED_HALF_M + 0.25], rgb[e > -40 + rp.BED_HALF_M + 0.25])


def test_the_beds_edge_is_soft_and_inside_its_outline():
    rgb, out, _, e, n, _ = _paint([_track((-80, 20), (80, 20))], bed_half_m=6.0)
    inside = 6.0 - np.abs(n - 20.0)  # meters inside the bed's outline
    lawn, bed = np.array(LAWN, float), np.array(rp.BED_RGB, float)
    took = (out[..., 2].astype(float) - rgb[..., 2]) / (bed[2] - lawn[2])  # by the blue: 96 on the lawn, 112 in the bed

    def ring(lo, hi):
        return float(np.median(took[(np.abs(e) < 70) & (inside > lo) & (inside <= hi)]))

    assert ring(-2.0, -0.05) == 0.0
    steps = [ring(lo, lo + 0.23) for lo in (0.0, 0.23, 0.46)]
    assert steps[0] < 0.35 and steps == sorted(steps) and ring(rp.BED_EDGE_M + 0.1, 2.0) > 0.97, steps
    # a hard edge on request
    hard = _paint([_track((-80, 20), (80, 20))], bed_half_m=6.0, edge_m=0.0)[1]
    took = (hard[..., 2].astype(float) - rgb[..., 2]) / (bed[2] - lawn[2])
    assert ring(0.05, 0.3) > 0.97


def test_colours_and_sizes_can_be_given_and_wrong_ones_are_refused():
    tracks = [_track((-80, 20), (80, 20))]
    rgb, out, report, e, n, _ = _paint(tracks, gauge_m=3.0, rail_m=1.0, bed=(200, 10, 10), rail=(1, 2, 250), sleeper=(9, 250, 9))
    rail = (np.abs(e) < 70) & (np.abs(n - 20 - 1.5) < 0.37)
    assert _is(out[rail], (1, 2, 250)).all() and report["rail"] == [1, 2, 250]
    assert _is(out[(np.abs(e) < 70) & (np.abs(n - 20) > 2.3) & (np.abs(n - 20) < 3.0)], (200, 10, 10)).all()
    assert _is(out, (9, 250, 9)).sum() > 500
    for wrong in ({"gauge_m": 0.5}, {"pitch_m": 0.5}, {"rail_m": 0.0}, {"bed_half_m": -1.0}):
        with pytest.raises(ValueError):
            rp.layout(tracks, **wrong)
    shapes = rp.layout(tracks)
    grid = _photo()[1]
    for wrong in ({"bed": (1, 2)}, {"rail": (0, 0, 300)}, {"sleeper": "brown"}, {"edge_m": -1.0}):
        with pytest.raises(ValueError):
            rp.paint_tracks(rgb, grid, shapes, **wrong)
    with pytest.raises(ValueError):
        rp.paint_tracks(rgb[:10], grid, shapes)
    with pytest.raises(ValueError):
        rp.paint_tracks(rgb, grid, shapes, valid=np.ones((3, 3), bool))


def test_no_track_paints_nothing_and_hands_the_photo_back():
    rgb, grid, _, _ = _photo()
    shapes = rp.layout([])
    assert shapes["bed"].is_empty and shapes["rails"].is_empty and shapes["sleepers"].is_empty
    assert shapes["lengths"] == {"bed": 0.0, "roadway": 0.0, "deck": 0.0, "bridge": 0.0}
    same, report = rp.paint_tracks(rgb, grid, shapes)
    assert same is rgb and report["pixels"] == 0
    # a track that lies outside the photo: nothing to paint either
    far = rp.layout([_track((500, 500), (700, 500))])
    same, report = rp.paint_tracks(rgb, grid, far)
    assert same is rgb and report["pixels"] == 0


def test_a_track_that_leaves_the_photo_is_painted_as_far_as_the_photo_goes():
    rgb, out, report, e, n, _ = _paint([_track((0, 20), (400, 20))])
    east = e > 60
    assert _is(out[east & (np.abs(n - 20 - rp.GAUGE_M / 2) < 0.2)], rp.RAIL_RGB).all()
    assert _is(out[:, -1][np.abs(n[:, -1] - 20 - rp.GAUGE_M / 2) < 0.2], rp.RAIL_RGB).all(), "up to the last column"
    assert np.array_equal(out[e < -rp.BED_HALF_M - 0.3], rgb[e < -rp.BED_HALF_M - 0.3])


def test_the_sizes_pass_the_grounds_median_filter():
    """What the sizes are for: after a median filter of 5 photo pixels (the
    build's "ground_filter") a rail is still a dark line without a break,
    and the gaps between rails and sleepers are still the bed. A track at
    30 degrees, so that rails and sleepers lie across the pixel lattice."""
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    line = [(-80 * c, -80 * s), (80 * c, 80 * s)]
    rgb, out, _, e, n, _ = _paint([_track(*line)])
    filtered = np.asarray(Image.fromarray(out).filter(ImageFilter.MedianFilter(5)))
    along, across = e * c + n * s, -e * s + n * c
    for side in (-1, 1):
        rail = (np.abs(along) < 70) & (np.abs(across - side * rp.GAUGE_M / 2) < 0.12)
        assert rail.sum() > 400 and _is(filtered[rail], rp.RAIL_RGB, 6).mean() > 0.99, side
    # the middle of every gap between two sleepers, on the track's centre line
    count = round(160 / rp.SLEEPER_PITCH_M)
    gaps = (np.arange(1, count) * 160 / count) - 80
    near = (np.abs(across) < 0.2) & (np.abs(along[..., None] - gaps).min(axis=-1) < 0.2)
    assert near.sum() > 100 and _is(filtered[near], rp.BED_RGB, 6).mean() > 0.99
    # ... and the middle of every sleeper is still a sleeper there
    middles = (np.arange(count) + 0.5) * 160 / count - 80
    wood = (np.abs(across) < 0.2) & (np.abs(along[..., None] - middles).min(axis=-1) < 0.12)
    assert wood.sum() > 100 and _is(filtered[wood], rp.SLEEPER_RGB, 6).mean() > 0.99
    # a rail of one photo pixel would be gone: the test tells the two apart
    thin = _paint([_track(*line)], rail_m=0.23)[1]
    gone = np.asarray(Image.fromarray(thin).filter(ImageFilter.MedianFilter(5)))
    rail = (np.abs(along) < 70) & (np.abs(across - rp.GAUGE_M / 2) < 0.12)
    assert _is(gone[rail], rp.RAIL_RGB, 6).mean() < 0.2


# ------------------------------------------------------------ roadways, decks and bridges


def test_in_a_roadway_there_are_two_rails_and_nothing_else():
    # a street along y = 0 from the west edge to x = 0; the track runs in it, 2.4 m north of its centre line,
    # and goes on east on its own ground
    tracks, roads = [_track((-80, 2.4), (80, 2.4))], [_road((-90, 0), (0, 0))]
    rgb, out, report, e, n, shapes = _paint(tracks, roads)
    off = n - 2.4
    street = e < -3
    for side in (-1, 1):
        rail = (e > -70) & (e < 70) & (np.abs(off - side * rp.GAUGE_M / 2) < rp.RAIL_M / 2 - 0.13)
        assert _is(out[rail], rp.RAIL_RGB).all(), "the rails run through, in the street and beyond it"
    # in the street: not one pixel but the rails' own changes (no bed, no sleeper)
    no_rail = street & (np.abs(np.abs(off) - rp.GAUGE_M / 2) > rp.RAIL_M / 2 + 0.25)
    assert np.array_equal(out[no_rail], rgb[no_rail])
    # beyond the street's end the track has its bed and its sleepers
    own = (e > 5) & (e < 70)
    assert _is(out[own & (np.abs(off) > HALF + 0.25) & (np.abs(off) < 3.0)], rp.BED_RGB).all()
    assert _is(out[own & (np.abs(off) < 0.2)], rp.SLEEPER_RGB).sum() > 60
    assert not _is(out[street], rp.SLEEPER_RGB).any() and not _is(out[street], rp.BED_RGB).any()
    assert shapes["lengths"] == {"bed": 80.0, "roadway": 80.0, "deck": 0.0, "bridge": 0.0}
    # a path is no roadway: the track keeps its bed where a footway runs along it
    rgb, out, _, e, n, shapes = _paint(tracks, [_road((-90, 0), (0, 0), highway="footway")])
    assert _is(out[(e < -10) & (e > -70) & (np.abs(n - 2.4) < 0.2)], rp.SLEEPER_RGB).sum() > 60
    assert shapes["lengths"]["roadway"] == 0.0


def test_a_level_crossing_has_the_rails_and_a_wider_road_a_wider_gap_in_the_bed():
    tracks = [_track((-80, 20), (80, 20))]
    for kind, half in (("residential", rp.ROAD_HALF_M), ("primary", rp.ROAD_HALF_BY_CLASS_M["primary"])):
        rgb, out, _, e, n, shapes = _paint(tracks, [_road((10, -60), (10, 60), highway=kind)])
        off = n - 20.0
        between = (np.abs(off) < 0.2)
        inside = np.abs(e - 10) < half - 0.3
        assert np.array_equal(out[between & inside], rgb[between & inside]), kind  # the road's own pixels
        assert _is(out[inside & (np.abs(off - rp.GAUGE_M / 2) < 0.2)], rp.RAIL_RGB).all(), kind
        # the bed begins at the roadway's edge, with its soft edge
        outside = ((np.abs(e - 10) > half + rp.BED_EDGE_M + 0.3) & (np.abs(e - 10) < half + 6) & (np.abs(off) > HALF + 0.25)
                   & (np.abs(off) < 3))
        assert _is(out[outside], rp.BED_RGB).all(), kind
        assert not _is(out[np.abs(e - 10) < half - 0.3], rp.BED_RGB).any(), kind
        assert shapes["lengths"]["roadway"] == pytest.approx(2 * half, abs=0.01)


def test_a_roads_bridge_covers_the_track_and_a_tracks_bridge_carries_it():
    line = ((-80, 20), (80, 20))
    off_road = lambda e: np.abs(e - 10)  # noqa: E731
    # a road on a bridge: its deck (the roadway and DECK_EXTRA_M to each side) keeps the photo's pixels
    rgb, out, _, e, n, shapes = _paint([_track(*line)], [_road((10, -60), (10, 60), bridge=True)])
    deck = off_road(e) < rp.ROAD_HALF_M + rp.DECK_EXTRA_M - 0.3
    assert np.array_equal(out[deck], rgb[deck])
    assert shapes["lengths"]["deck"] == pytest.approx(2 * (rp.ROAD_HALF_M + rp.DECK_EXTRA_M), abs=0.01)
    assert shapes["lengths"]["roadway"] == 0.0
    past = (off_road(e) > rp.ROAD_HALF_M + rp.DECK_EXTRA_M + 0.3) & (np.abs(e) < 70) & (np.abs(n - 20 - rp.GAUGE_M / 2) < 0.2)
    assert _is(out[past], rp.RAIL_RGB).all()
    # a footbridge is a narrow deck
    rgb, out, _, e, n, shapes = _paint([_track(*line)], [_road((10, -60), (10, 60), highway="footway", bridge=True)])
    assert np.array_equal(out[off_road(e) < rp.PATH_DECK_HALF_M - 0.3], rgb[off_road(e) < rp.PATH_DECK_HALF_M - 0.3])
    assert shapes["lengths"]["deck"] == pytest.approx(2 * rp.PATH_DECK_HALF_M, abs=0.01)
    # a track on a bridge of its own crosses the road whole: bed, sleepers, rails
    parts = [_track((-80, 20), (-5, 20)), _track((-5, 20), (25, 20), bridge=True), _track((25, 20), (80, 20))]
    for roads in ([_road((10, -60), (10, 60))], [_road((10, -60), (10, 60), bridge=True)]):
        rgb, out, _, e, n, shapes = _paint(parts, roads)
        over = off_road(e) < 4
        assert _is(out[over & (np.abs(n - 20 - rp.GAUGE_M / 2) < 0.2)], rp.RAIL_RGB).all()
        assert _is(out[over & (np.abs(n - 20) > HALF + 0.25) & (np.abs(n - 20) < 3)], rp.BED_RGB).all()
        assert _is(out[over & (np.abs(n - 20) < 0.2)], rp.SLEEPER_RGB).sum() > 8
        assert shapes["lengths"] == {"bed": 160.0, "roadway": 0.0, "deck": 0.0, "bridge": 30.0}
    # the bridge's ways joined end to end with the track's: the sleepers keep one rhythm across them
    whole = rp.layout([_track(*line)])
    joined = rp.layout(parts)
    assert joined["sleepers"].symmetric_difference(whole["sleepers"]).area < 1e-6
    assert joined["rails"].symmetric_difference(whole["rails"]).area < 1e-6


def test_a_short_bridge_way_still_carries_its_track_over_a_wide_road():
    """The way OpenStreetMap tags as the bridge may be shorter than the
    road under it is taken to be wide (Media's railway over Park Avenue:
    two ways of 9 m over a road taken to be 10 m, which left two wedges
    without bed and sleepers beside the bridge). The track is on top for
    BRIDGE_APPROACH_M before and after such a way."""
    c, s = np.cos(np.radians(60)), np.sin(np.radians(60))
    road = _road((10 - 40 * c, 20 - 40 * s), (10 + 40 * c, 20 + 40 * s))  # 10 m wide, crossed at 60 degrees: 11.5 m of track
    parts = [_track((-80, 20), (5.5, 20)), _track((5.5, 20), (14.5, 20), bridge=True), _track((14.5, 20), (80, 20))]
    over, plain = rp.layout(parts, [road]), rp.layout(parts)
    for name in ("bed", "sleepers", "rails"):
        assert over[name].symmetric_difference(plain[name]).area < 1e-6, name
    assert over["lengths"] == {"bed": 160.0, "roadway": 0.0, "deck": 0.0, "bridge": 9.0}
    # without the tag the same road is a level crossing
    level = rp.layout([{**t, "bridge": False} for t in parts], [road])
    assert level["lengths"]["roadway"] == pytest.approx(10 / s, abs=0.06) and level["bed"].area < plain["bed"].area - 50
    # the bridge reaches BRIDGE_APPROACH_M and no further: a road 50 m on is a level crossing as ever
    far = rp.layout(parts, [road, _road((-50, -60), (-50, 60))])
    assert far["lengths"]["roadway"] == pytest.approx(2 * rp.ROAD_HALF_M, abs=0.01)
    at = 5.5 - rp.BRIDGE_APPROACH_M - rp.ROAD_HALF_M + 1.0  # a road whose last meter lies within the approach
    near = rp.layout(parts, [_road((at, -60), (at, 60))])
    assert near["lengths"]["roadway"] == pytest.approx(2 * rp.ROAD_HALF_M - 1.0, abs=0.01)


def test_a_tram_that_leaves_the_street_gets_its_bed_where_it_leaves():
    """Media's trolley: in State Street 2.4 m beside the centre line, then
    off the street onto its own bed. No bed lies along the street: a bed
    4.5 m to a side would reach past a roadway 5 m to a side."""
    street = _road((-90, 0), (90, 0))
    tram = {"line": LineString([(-80, 2.4), (-20, 2.4), (40, 40), (80, 40)]), "railway": "tram", "bridge": False}
    rgb, out, _, e, n, shapes = _paint([tram], [street])
    beside = (e < -30) & (np.abs(n) > rp.ROAD_HALF_M + 0.1)  # the pavement along the street
    assert np.array_equal(out[beside], rgb[beside])
    assert not shapes["bed"].intersects(LineString([(-80, 5.6), (-30, 5.6)]))
    assert shapes["bed"].contains(Point(60, 40)) and shapes["bed"].contains(Point(20, 30))
    assert shapes["rails"].intersects(LineString([(-60, 0), (-60, 5)]))  # the rails in the street


def test_own_ground_is_the_bed_of_the_tracks_asked_for_and_never_a_street():
    """What pixelmedia.trees asks to keep a trolley's track in sight: the
    ground along the tracks where they run on ground of their own. One
    rule with the paint's: it is the bed layout() lays for a bed that
    wide, along the tracks of the kinds asked for."""
    street = _road((-90, 0), (90, 0))
    tram = {"line": LineString([(-80, 2.4), (-20, 2.4), (40, 40), (80, 40)]), "railway": "tram", "bridge": False}
    rail = _track((-80, -40), (80, -40))
    for half in (2.0, 2.5, rp.BED_HALF_M):
        ground = rp.own_ground([tram, rail], [street], half_m=half, kinds=("tram", "light_rail"))
        assert ground.symmetric_difference(rp.layout([tram], [street], bed_half_m=half)["bed"]).area < 1e-6, half
        # along the tram where it has left the street, `half` to each side
        assert ground.contains(Point(60, 40 + half - 0.1)) and not ground.intersects(Point(60, 40 + half + 0.1))
        # not along it in the street, nowhere in the roadway, and not along the railway
        assert not ground.intersects(LineString([(-80, 2.4), (-30, 2.4)])) and not ground.intersects(rail["line"])
        assert ground.intersection(street["line"].buffer(rp.ROAD_HALF_M, cap_style="flat")).area < 1e-6
        # square where the track ends (a round end would reach `half` further)
        assert ground.bounds[2] == pytest.approx(80.0, abs=1e-6)
    # the railway's ground for its kind; every track's without `kinds`
    assert rp.own_ground([tram, rail], [street], half_m=2.0, kinds=("rail",)).bounds == pytest.approx((-80, -42, 80, -38))
    both = rp.own_ground([tram, rail], [street], half_m=2.0)
    assert both.contains(Point(0, -40)) and both.contains(Point(60, 40)) and not both.contains(Point(-60, 2.4))
    # the strip lies where the track is painted: on the line with its corners rounded, not on the mapped corner
    bend = Point(40, 40)  # the mapped line turns by 32 degrees here; the painted track cuts the corner
    painted = rp.layout([tram], [street])["rails"]
    narrow = rp.own_ground([tram], [street], half_m=0.5)
    assert not narrow.contains(bend)
    assert narrow.buffer(TRAM_HALF - 0.5 + 0.01).contains(painted.intersection(Point(40, 40).buffer(20)))
    # ways that meet end to end are one route and are rounded as one, as layout() lays them (OpenStreetMap cuts
    # a track into ways wherever a tag changes, at a corner as well): the strip of the two ways that meet at the
    # bend is the strip of the one line, and the bed layout() lays for them. (Review of round R2b: each way
    # rounded alone leaves the mapped corner in the strip, and no test had two ways that meet at a corner)
    ways = [{"line": LineString(points), "railway": "tram", "bridge": False}
            for points in ([(-80, 2.4), (-20, 2.4), (40, 40)], [(40, 40), (80, 40)])]
    for half in (0.5, 2.5):
        joined = rp.own_ground(ways, [street], half_m=half, kinds=("tram", "light_rail"))
        assert joined.symmetric_difference(rp.own_ground([tram], [street], half_m=half)).area < 1e-6, half
        assert joined.symmetric_difference(rp.layout(ways, [street], bed_half_m=half)["bed"]).area < 1e-6, half
    assert not rp.own_ground(ways, [street], half_m=0.5).intersects(bend), "the corner where the two ways meet is cut"
    assert rp.own_ground(ways[1:], [street], half_m=0.5).intersects(bend), "(the second way alone begins at it)"
    # nothing asked for and nothing there: an empty polygon, and a track that never leaves its street has none
    assert rp.own_ground([rail], [street], half_m=2.0, kinds=("tram",)).is_empty
    assert rp.own_ground([], [street], half_m=2.0).is_empty
    in_the_street = {"line": LineString([(-80, 2.4), (80, 2.4)]), "railway": "tram", "bridge": False}
    assert rp.own_ground([in_the_street], [street], half_m=2.0).is_empty
    for bad in (0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="half_m"):
            rp.own_ground([tram], [street], half_m=bad)


def test_own_ground_stops_under_a_roads_bridge_and_runs_on_over_a_tracks_own():
    line = ((-80, 20), (80, 20))
    tram = lambda *points, **more: {**_track(*points, **more), "railway": "tram"}  # noqa: E731
    across = ((10, -60), (10, 60))
    # a road at grade: its roadway; on a bridge: its deck, DECK_EXTRA_M wider to each side
    for bridge, reach in ((False, rp.ROAD_HALF_M), (True, rp.ROAD_HALF_M + rp.DECK_EXTRA_M)):
        ground = rp.own_ground([tram(*line)], [_road(*across, bridge=bridge)], half_m=2.0)
        assert not ground.intersects(LineString([(10 - reach + 0.01, 20), (10 + reach - 0.01, 20)])), bridge
        assert ground.contains(Point(10 - reach - 0.1, 20)) and ground.contains(Point(10 + reach + 0.1, 21.9)), bridge
        assert ground.area == pytest.approx((160 - 2 * reach) * 4.0, abs=1e-6), bridge
    # a footbridge is a narrow deck; the same path at grade is no roadway, and the ground runs on across it
    foot = rp.own_ground([tram(*line)], [_road(*across, highway="footway", bridge=True)], half_m=2.0)
    assert not foot.intersects(Point(10, 20)) and foot.contains(Point(10 + rp.PATH_DECK_HALF_M + 0.1, 20))
    assert rp.own_ground([tram(*line)], [_road(*across, highway="footway")], half_m=2.0).contains(Point(10, 20))
    # on a bridge of its own the track is on top of the road, bridge or not: its ground has no gap
    parts = [tram((-80, 20), (-5, 20)), tram((-5, 20), (25, 20), bridge=True), tram((25, 20), (80, 20))]
    for roads in ([_road(*across)], [_road(*across, bridge=True)]):
        over = rp.own_ground(parts, roads, half_m=2.0)
        assert over.symmetric_difference(LineString(line).buffer(2.0, cap_style="flat")).area < 1e-6
    # every track given says where a track is on top, also one whose ground is not asked for: a railway's
    # bridge beside the trolley carries the trolley's ground across the road with it
    rail_bridge = [_track((-80, 23.5), (-5, 23.5)), _track((-5, 23.5), (25, 23.5), bridge=True), _track((25, 23.5), (80, 23.5))]
    beside = rp.own_ground([tram(*line), *rail_bridge], [_road(*across)], half_m=2.0, kinds=("tram",))
    assert beside.symmetric_difference(LineString(line).buffer(2.0, cap_style="flat")).area < 1e-6
    alone = rp.own_ground([tram(*line)], [_road(*across)], half_m=2.0, kinds=("tram",))
    assert alone.area == pytest.approx((160 - 2 * rp.ROAD_HALF_M) * 4.0, abs=1e-6)


# ------------------------------------------------------------ switches, crossings, ways


def test_a_branch_comes_out_of_the_side_of_the_track_it_leaves():
    """Two ladders on one another fill each other's gaps with rails and
    sleepers. The longer track is laid whole, the branch only where it is
    clear of it."""
    main = _track((-80, 20), (80, 20))
    branch = _track((-40, 20), (20, 26), (80, 26))  # leaves at a switch, 6 m apart in the end
    alone = _paint([main])
    rgb, out, _, e, n, shapes = _paint([main, branch])
    ladder = (np.abs(n - 20) < HALF - 0.05) & (np.abs(e) < 79)
    assert np.array_equal(out[ladder], alone[1][ladder]), "the main track's ladder is as without the branch"
    # where the branch is clear of the main track it is a track of its own
    own = (e > 30) & (e < 70)
    for side in (-1, 1):
        assert _is(out[own & (np.abs(n - 26 - side * rp.GAUGE_M / 2) < 0.2)], rp.RAIL_RGB).all()
    assert _is(out[own & (np.abs(n - 26) < 0.2)], rp.SLEEPER_RGB).sum() > 50
    # laid the other way round (the branch first in the list): the same picture
    again = _paint([branch, main])[1]
    assert np.array_equal(again, out)


def test_two_tracks_side_by_side_are_two_ladders_on_one_bed():
    # Media's main line: 3.65 m from centre to centre and more; the trolley's two tracks: 3.2 m, at a tram's gauge
    for apart, kind, gauge, half in ((3.65, "rail", rp.GAUGE_M, HALF), (3.2, "tram", rp.TRAM_GAUGE_M, TRAM_HALF)):
        rgb, out, _, e, n, _ = _paint([_track((-80, 20), (80, 20), railway=kind),
                                       _track((-80, 20 + apart), (80, 20 + apart), railway=kind)])
        between = (np.abs(e) < 70) & (np.abs(n - 20 - apart / 2) < (apart - 2 * half) / 2 - 0.25)
        assert between.sum() > 200 and _is(out[between], rp.BED_RGB).all(), kind
        for line in (20, 20 + apart):  # both tracks whole: four rails, and sleepers between each pair
            for side in (-1, 1):
                assert _is(out[(np.abs(e) < 70) & (np.abs(n - line - side * gauge / 2) < 0.2)], rp.RAIL_RGB).all(), (kind, line)
            assert _is(out[(np.abs(e) < 70) & (np.abs(n - line) < 0.2)], rp.SLEEPER_RGB).sum() > 150, (kind, line)
        # the bed between two ladders is as wide as a rail, which is what the ground's median filter leaves alone
        assert apart - 2 * half >= rp.RAIL_M - 1e-9, kind
    # two lines a meter apart are one track mapped twice: the second adds its bed and no rail, no sleeper
    alone = _paint([_track((-80, 20), (80, 20))])[1]
    rgb, out, report, e, n, _ = _paint([_track((-80, 20), (80, 20)), _track((-80, 21), (80, 21))])
    first = (np.abs(e) < 70) & (np.abs(n - 20) < HALF - 0.05)
    assert np.array_equal(out[first], alone[first])
    assert _is(out, rp.RAIL_RGB).sum() == _is(alone, rp.RAIL_RGB).sum()
    assert _is(out, rp.SLEEPER_RGB).sum() == _is(alone, rp.SLEEPER_RGB).sum()
    beyond = (np.abs(e) < 70) & (np.abs(n - 24.6) < 0.1)  # past the first line's bed, well inside the second's
    assert _is(out[beyond], rp.BED_RGB).all() and not _is(alone[beyond], rp.BED_RGB).any()


def test_ways_that_meet_end_to_end_are_one_track():
    one = rp.layout([_track((-80, 20), (10, 20), (80, 30))])
    three = rp.layout([_track((-80, 20), (-33, 20)), _track((10, 20), (-33, 20)), _track((10, 20), (80, 30))])
    for name in ("bed", "sleepers", "rails"):
        assert three[name].symmetric_difference(one[name]).area < 1e-6, name
    assert three["lengths"] == one["lengths"]
    # the sleepers are evenly spaced over the whole line, also across the joints
    centres = sorted(g.centroid.x for g in three["sleepers"].geoms)
    assert np.ptp(np.diff(centres)[:20]) < 1e-6 and len(centres) == round(one["lengths"]["bed"] / rp.SLEEPER_PITCH_M)


def test_a_trams_rails_are_closer_together_than_a_railways():
    """A tram line's tracks lie closer together than a railway's (Media's
    trolley: 3.2 m), so its ladder is narrower: TRAM_GAUGE_M for a way
    whose "railway" is "tram", GAUGE_M for every other."""
    tracks = [_track((-80, 20), (80, 20), railway="tram"), _track((-80, -20), (80, -20)),
              {"line": LineString([(-80, -50), (80, -50)])}]  # the last has no kind: a railway's
    rgb, out, _, e, n, _ = _paint(tracks)
    assert rp.TRAM_GAUGE_M < rp.GAUGE_M
    for line, gauge in ((20, rp.TRAM_GAUGE_M), (-20, rp.GAUGE_M), (-50, rp.GAUGE_M)):
        for side in (-1, 1):
            rail = (np.abs(e) < 70) & (np.abs(n - line - side * gauge / 2) < rp.RAIL_M / 2 - 0.13)
            assert rail.sum() > 1000 and _is(out[rail], rp.RAIL_RGB).all(), (line, side)
        inside = (np.abs(e) < 70) & (np.abs(n - line) < (gauge - rp.RAIL_M) / 2 - 0.25)
        assert not _is(out[inside], rp.RAIL_RGB).any() and _is(out[inside], rp.SLEEPER_RGB).sum() > 500, line
        beyond = (np.abs(e) < 70) & (np.abs(n - line) > (gauge + rp.RAIL_M) / 2 + 0.25) & (np.abs(n - line) < 3.0)
        assert _is(out[beyond], rp.BED_RGB).all(), line  # the sleepers end at the rails' outer edges
    # each gauge can be given
    rgb, out, _, e, n, _ = _paint(tracks[:2], gauge_m=3.0, tram_gauge_m=2.4)
    assert _is(out[(np.abs(e) < 70) & (np.abs(n - 20 - 1.2) < 0.2)], rp.RAIL_RGB).all()
    assert _is(out[(np.abs(e) < 70) & (np.abs(n + 20 - 1.5) < 0.2)], rp.RAIL_RGB).all()
    with pytest.raises(ValueError):
        rp.layout(tracks, tram_gauge_m=0.5)


def test_a_main_track_runs_through_its_switch_whole_whichever_piece_is_longer():
    """OpenStreetMap ends a way at every switch. The two ways that run
    straight through one another there are one line, the main track, and
    it is laid whole; the way that leaves is the branch, though it is the
    longer one."""
    west, east = _track((-80, 20), (0, 20)), _track((0, 20), (30, 20))
    branch = _track((0, 20), (40, 24), (80, 24))  # leaves at 5.7 degrees; longer than the main track's way east of the switch
    alone = _paint([_track((-80, 20), (30, 20))])[1]
    for order in ([west, east, branch], [branch, east, west]):
        out = _paint(order)[1]
        e, n = _photo()[2:]
        ladder = (np.abs(n - 20) < HALF - 0.05) & (e > -79) & (e < 29)
        assert np.array_equal(out[ladder], alone[ladder])
    lines = [t["line"] for t in (west, east, branch)]
    assert sorted(round(r.length, 1) for r in rp._routes(lines)) == [round(branch["line"].length, 1), 110.0]
    # two ways that meet are one line at any angle; three that all turn by more than JOIN_MAX_DEG where they meet stay three
    bent = rp._routes([LineString([(0, 0), (50, 0)]), LineString([(50, 0), (20, 40)])])
    assert len(bent) == 1 and bent[0].length == pytest.approx(100.0)
    star = [LineString([(0, 0), (50 * np.cos(a), 50 * np.sin(a))]) for a in np.radians([0, 120, 240])]
    assert sorted(round(r.length, 1) for r in rp._routes(star)) == [50.0, 50.0, 50.0]
    # a line that meets no other comes back as it is, and a closed loop is joined to nothing
    loop = LineString([(0, 0), (30, 0), (30, 30), (0, 0)])
    alone_line = LineString([(100, 100), (150, 100)])
    out = rp._routes([loop, alone_line, LineString([(0, 0), (-40, 0)])])
    assert sorted(round(r.length, 1) for r in out) == [40.0, 50.0, round(loop.length, 1)]
    # a way mapped back to front is joined all the same, and the route's points run on in order
    turned = rp._routes([LineString([(0, 0), (10, 0)]), LineString([(30, 0), (10, 0)])])
    assert len(turned) == 1 and sorted(np.asarray(turned[0].coords)[:, 0]) == [0.0, 10.0, 30.0]


def test_at_a_switch_the_ways_of_one_track_are_joined_before_the_straighter_pair():
    """A main track on a curve turns at its switch (the mapped line's
    corner) by more than the crossover that leaves it there: 6 degrees
    against 3 at Media's station. What OpenStreetMap says of the ways (the
    line's name, service, usage, track number: area_lines' "track") tells
    the main track; without it the straighter pair is taken."""
    c6, s6, c3, s3 = (f(np.radians(a)) for a in (6.0, 3.0) for f in (np.cos, np.sin))
    west, east = LineString([(-80, 0), (0, 0)]), LineString([(0, 0), (80 * c6, 80 * s6)])
    cross = LineString([(0, 0), (60 * c3, 60 * s3)])
    lengths = lambda routes: sorted(round(r.length) for r in routes)  # noqa: E731
    assert lengths(rp._routes([west, east, cross])) == [80, 140], "by the turn: the crossover goes on, the main track is cut"
    assert lengths(rp._routes([west, east, cross], [None, None, None])) == [80, 140]
    assert lengths(rp._routes([west, east, cross], ["track 2", "track 2", "crossover"])) == [60, 160]
    assert lengths(rp._routes([cross, east, west], ["crossover", "track 2", "track 2"])) == [60, 160]
    # a label joins nothing that turns by more than JOIN_MAX_DEG
    sharp = LineString([(0, 0), (40, 40)])
    assert lengths(rp._routes([west, sharp, cross], ["a", "a", "b"])) == [57, 140]
    # the layout takes the labels from the tracks: the main track's ladder is whole across the switch
    whole = LineString([(-80, 0), (0, 0), (80 * c6, 80 * s6)])
    alone = _paint([{"line": whole}])[1]
    rgb, out, _, e, n, _ = _paint([{"line": west, "track": ("2",)}, {"line": east, "track": ("2",)}, {"line": cross, "track": ("x",)}])
    ladder = shapely.dwithin(shapely.points(e, n), rp._rounded(whole), HALF - 0.05)
    assert ladder.sum() > 5000 and np.array_equal(out[ladder], alone[ladder])
    cut = _paint([{"line": west}, {"line": east}, {"line": cross}])[1]
    assert not np.array_equal(cut[ladder], alone[ladder]), "without the labels the main track is not whole here"


def test_a_branch_leaves_with_its_far_rail_first_and_never_with_a_part_of_a_rail():
    """Where a branch leaves its track the two ladders lie on one another.
    Of the branch each rail is drawn from where it is a rail's width clear
    of the main track's ladder (the gap the ground's median filter leaves
    open: the rail begins beside the track, not hooked to it), whole in
    width and square at its end; the far rail first, the near rail and the
    sleepers where the two tracks are apart. No wedge, no sliver along the
    main track."""
    main = _track((-80, 20), (80, 20))
    branch = _track((-60, 20), (60, 32))  # 1 m to the side for every 10 m
    alone = _paint([main])[1]
    rgb, out, _, e, n, shapes = _paint([main, branch])
    beside = (np.abs(n - 20) < HALF + rp.LADDER_CLEAR_M - 0.25) & (np.abs(e) < 79)
    assert np.array_equal(out[beside], alone[beside]), "the main track and the bed right beside it: as without the branch"
    ladder = main["line"].buffer(HALF, cap_style="flat")
    of_branch = [g for g in shapes["rails"].geoms if not g.intersects(ladder)]
    assert len(of_branch) == 2 and len(shapes["rails"].geoms) == 4
    line = branch["line"]
    starts = sorted(float(shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(g))).min()) for g in of_branch)
    sine = 12 / line.length
    inner = (rp.GAUGE_M - rp.RAIL_M) / 2
    assert rp.LADDER_CLEAR_M <= rp.RAIL_M
    assert starts[0] == pytest.approx((HALF + rp.RAIL_M - inner) / sine, abs=1.0)  # the far rail: 14 m from the switch
    assert starts[1] == pytest.approx((2 * HALF + rp.RAIL_M) / sine, abs=1.0)  # the near rail: 35 m
    for rail, start in zip(sorted(of_branch, key=lambda g: -g.area), starts):
        assert rail.distance(ladder) >= rp.RAIL_M - 0.02
        assert rail.area == pytest.approx((line.length - start) * rp.RAIL_M, rel=0.02), "a rail's whole width, all the way"
    # the branch's sleepers begin where its near rail does
    wood = [g for g in shapes["sleepers"].geoms if not g.intersects(ladder.buffer(0.3))]
    first = min(float(line.project(g.centroid)) for g in wood)
    assert starts[1] - 0.5 <= first <= starts[1] + rp.SLEEPER_PITCH_M + 0.5
    # in the picture, 20 m from the switch: the far rail, and bed where the near rail and a sleeper would be
    across = np.array([-12.0, 120.0]) / line.length
    at = np.array(line.interpolate(20.0).coords[0])

    def pixel(point):
        return tuple(out.reshape(-1, 3)[np.argmin((e - point[0]) ** 2 + (n - point[1]) ** 2)])

    assert pixel(at + across * rp.GAUGE_M / 2) == rp.RAIL_RGB
    assert pixel(at + across * (HALF + 0.6)) == rp.BED_RGB
    # 60 m from it the branch is a whole track
    at = np.array(line.interpolate(60.0).coords[0])
    assert pixel(at + across * rp.GAUGE_M / 2) == rp.RAIL_RGB and pixel(at - across * rp.GAUGE_M / 2) == rp.RAIL_RGB


def test_a_third_track_keeps_clear_of_every_track_laid_before_it():
    main = _track((-80, 20), (80, 20))
    north = _track((-70, 20), (-10, 26), (80, 26))  # the longer branch: laid second
    south = _track((0, 20), (40, 16), (60, 16))  # the shorter: laid third. It leaves the main track, not the other branch
    alone = _paint([main])[1]
    rgb, out, _, e, n, shapes = _paint([south, north, main])
    beside = (np.abs(n - 20) < HALF + rp.LADDER_CLEAR_M - 0.25) & (np.abs(e) < 79)
    assert np.array_equal(out[beside], alone[beside])
    # ... and both branches are tracks where they are clear
    for line, where in ((26, (e > 30) & (e < 70)), (16, (e > 45) & (e < 58))):
        for side in (-1, 1):
            assert _is(out[where & (np.abs(n - line - side * rp.GAUGE_M / 2) < 0.2)], rp.RAIL_RGB).all(), line


def test_a_crossover_between_two_tracks_too_close_for_a_rail_between_them_is_not_drawn():
    """Media's main line: two tracks 3.65 m apart, crossovers between them.
    Between their ladders there is 0.85 m of bed: a rail of the crossover
    would fill it (a dark smear 45 px long in the first paint). The two
    tracks run through whole and the crossover is left out."""
    pair = [_track((-80, 20), (80, 20)), _track((-80, 23.65), (80, 23.65))]
    without = _paint(pair)[1]
    out, shapes = _paint([*pair, _track((-20, 20), (20, 23.65))])[1::4]
    assert np.array_equal(out, without) and len(shapes["rails"].geoms) == 4
    # between tracks 12 m apart the crossover shows, where it is clear of both: a short track of its own
    wide = [_track((-80, 20), (80, 20)), _track((-80, 32), (80, 32))]
    shapes = rp.layout([*wide, _track((-40, 20), (40, 32))])
    ladders = shapely.union_all([t["line"].buffer(HALF, cap_style="flat") for t in wide])
    middle = [g for g in shapes["rails"].geoms if not g.intersects(ladders)]
    assert len(middle) == 2 and all(g.distance(ladders) >= rp.RAIL_M - 0.02 for g in middle)
    assert all(g.area > rp.RAIL_MIN_RUN_M * rp.RAIL_M for g in middle)


def test_a_stretch_of_rail_too_short_to_be_seen_as_a_rail_is_left_out():
    """Between two ladders, or between a ladder and the end of its own
    line, a later track may be clear for a few meters only: a dash, not a
    rail. Under RAIL_MIN_RUN_M it is left out."""
    def between(apart):
        """The rail pieces and sleepers of a track that crosses, square, from one of two tracks `apart` to the other."""
        pair = [_track((-80, 0), (80, 0)), _track((-80, apart), (80, apart))]
        shapes = rp.layout([*pair, _track((0, 0), (0, apart))])
        ladders = shapely.union_all([t["line"].buffer(HALF, cap_style="flat") for t in pair])
        return ([g for g in shapes["rails"].geoms if not g.intersects(ladders)],
                [g for g in shapes["sleepers"].geoms if not g.intersects(ladders.buffer(0.3))])

    clear = lambda apart: apart - 2 * (HALF + rp.RAIL_M)  # noqa: E731  the stretch a rail's width off both ladders
    assert clear(12.0) > rp.RAIL_MIN_RUN_M > clear(10.0) > 2.0
    rails, wood = between(12.0)
    assert len(rails) == 2 and len(wood) >= 2
    assert all(g.area == pytest.approx(clear(12.0) * rp.RAIL_M, rel=0.01) for g in rails)
    assert between(10.0) == ([], []), "5 m of rail between two tracks is no rail"

    def beyond(length):
        """Of a spur that crosses a track square and ends `length` past its centre line: the rail pieces past the track."""
        main = _track((-80, 0), (80, 0))
        shapes = rp.layout([main, _track((0, -30), (0, length))])
        return [g for g in shapes["rails"].geoms if g.bounds[1] > HALF]

    assert len(beyond(HALF + rp.RAIL_M + rp.RAIL_MIN_RUN_M + 1.0)) == 2
    assert beyond(HALF + rp.RAIL_M + rp.RAIL_MIN_RUN_M - 1.0) == [], "nor is a stub of 5 m past the track it crosses"
    # ... and wherever the sleepers' rhythm puts one, none of the spur's lies nearer the track it crosses than
    # LADDER_CLEAR_M: a sleeper that begins right where the rails do would reach back to within half its width
    main = _track((-80, 0), (80, 0))
    ladder = main["line"].buffer(HALF, cap_style="flat")
    nearest = []
    for length in np.arange(10.0, 14.0, 0.05):
        shapes = rp.layout([main, _track((0, -30), (0, float(length)))])
        nearest.append(min(g.distance(ladder) for g in shapes["sleepers"].geoms if g.centroid.y > HALF and abs(g.centroid.x) < 2))
    assert rp.LADDER_CLEAR_M - 0.02 <= min(nearest) < rp.LADDER_CLEAR_M + 0.1, "some rhythm does put one right at the limit"


def test_tracks_side_by_side_are_whole_down_to_the_clearance_and_cut_under_it():
    """A rail is left out where it comes within LADDER_CLEAR_M of a ladder
    laid before it. Two tracks that keep that much between their ladders
    all along are both whole, though the gap is narrower than a rail; under
    it the later track loses the rail on that side, and its sleepers."""
    def rails_and_sleepers(gap):
        apart = 2 * HALF + gap
        shapes = rp.layout([_track((-80, 20), (80, 20)), _track((-70, 20 + apart), (70, 20 + apart))])
        return len(shapes["rails"].geoms), len(shapes["sleepers"].geoms)

    whole = (4, round(160 / rp.SLEEPER_PITCH_M) + round(140 / rp.SLEEPER_PITCH_M))
    assert rails_and_sleepers(rp.RAIL_M + 0.1) == whole
    assert rails_and_sleepers(rp.LADDER_CLEAR_M + 0.05) == whole  # nearer than a rail's width, and whole all the same
    assert rails_and_sleepers(0.6) == whole, "a railway's tracks 3.4 m apart: the clearance is under a rail's width"
    assert rails_and_sleepers(rp.LADDER_CLEAR_M - 0.05) == (3, round(160 / rp.SLEEPER_PITCH_M))


def test_a_tracks_corners_are_rounded_and_a_real_corner_stays():
    """OpenStreetMap maps a curve as straight pieces; the painted track
    turned at every point where two met (4 to 8.6 degrees in Media's
    frames). A corner is rounded over ROUND_REACH_M to each side."""
    turn = np.radians(8.0)
    line = LineString([(-100, 0), (0, 0), (100 * np.cos(turn), 100 * np.sin(turn))])
    smooth = rp._rounded(line)
    p = np.asarray(smooth.coords)
    assert np.allclose(p[0], (-100, 0)) and np.allclose(p[-1], line.coords[-1]), "the ends stay"
    heading = np.degrees(np.arctan2(*np.diff(p, axis=0).T[::-1]))
    assert abs(heading[0]) < 1e-9 and abs(heading[-1] - 8.0) < 1e-9
    assert np.all(np.diff(heading) > 0) and np.diff(heading).max() <= 1.5 * rp.ROUND_STEP_DEG, "no bend left"
    assert smooth.hausdorff_distance(line) == pytest.approx(rp.ROUND_REACH_M * np.sin(turn / 2) / 2, abs=0.02)  # 0.52 m
    off = np.array([line.distance(Point(q)) > 1e-6 for q in p])
    assert off.any() and np.hypot(*p[off].T).max() < rp.ROUND_REACH_M, "only within the reach of the corner"
    # short pieces give half their length each
    short = LineString([(-10, 0), (0, 0), (10 * np.cos(turn), 10 * np.sin(turn))])
    q = np.asarray(rp._rounded(short).coords)
    assert np.hypot(*q[[short.distance(Point(v)) > 1e-6 for v in q]].T).max() <= 5.0 + 1e-9
    # a real corner stays a corner, and a line without a corner comes back as it is
    for same in (LineString([(-50, 0), (0, 0), (0, 50)]), LineString([(-50, 0), (0, 0), (50, 0)]), LineString([(0, 0), (9, 9)])):
        assert rp._rounded(same) is same
    # the painted track follows the rounded line: at the corner its outer rail lies half a meter nearer the curve's
    # middle than the mapped corner would put it
    rgb, out, _, e, n, _ = _paint([{"line": line}])
    outward = np.array([np.sin(turn / 2), -np.cos(turn / 2)])

    def pixel(point):
        return tuple(out.reshape(-1, 3)[np.argmin((e - point[0]) ** 2 + (n - point[1]) ** 2)])

    assert pixel(outward * 0.53) == rp.RAIL_RGB and pixel(outward * 1.25) != rp.RAIL_RGB
    # away from the corner the track is on the mapped line
    assert pixel((-50.0, -rp.GAUGE_M / 2)) == rp.RAIL_RGB and pixel((-50.0, rp.GAUGE_M / 2)) == rp.RAIL_RGB


# ------------------------------------------------------------ the photo: plans, pictures, blocks


def test_no_paint_on_a_buildings_plan_nor_where_the_photo_has_no_picture():
    tracks = [_track((-80, 20), (80, 20))]
    shed = Polygon([(-10, 14), (6, 14), (6, 24), (-10, 24)])  # a shed across the track
    far = Polygon([(-10, -60), (6, -60), (6, -50), (-10, -50)])
    rgb, out, report, e, n, _ = _paint(tracks, plans=[shed, far, Polygon()])
    on_plan = (e > -10 - rp.PLAN_MARGIN_M + 0.2) & (e < 6 + rp.PLAN_MARGIN_M - 0.2) & (n > 14 - 0.2) & (n < 24 + 0.2)
    assert on_plan.sum() > 1000 and np.array_equal(out[on_plan], rgb[on_plan])
    assert report["plans"] == 1, "the plan the paint reaches, not the one 70 m away"
    beside = (e > 8) & (e < 40) & (np.abs(n - 20 - rp.GAUGE_M / 2) < 0.2)
    assert _is(out[beside], rp.RAIL_RGB).all()
    # where the photo holds no picture nothing is painted
    grid = _photo()[1]
    valid = np.ones(grid.shape, bool)
    valid[:, :300] = False
    out, _ = rp.paint_tracks(rgb, grid, rp.layout(tracks), valid=valid)
    assert np.array_equal(out[:, :300], rgb[:, :300]) and (out[:, 320:] != rgb[:, 320:]).any()


def test_a_plan_the_paint_only_comes_near_keeps_its_margin():
    # a shed whose wall stands 5 cm beyond the bed's outline: the paint does not reach the plan, and still keeps
    # PLAN_MARGIN_M off it
    edge = 20 + rp.BED_HALF_M
    shed = Polygon([(-10, edge + 0.05), (10, edge + 0.05), (10, edge + 6), (-10, edge + 6)])
    rgb, out, report, e, n, _ = _paint([_track((-80, 20), (80, 20))], plans=[shed], edge_m=0.0)
    assert report["plans"] == 1
    near = shapely.contains_xy(shed.buffer(rp.PLAN_MARGIN_M - 0.03), e, n) & (n < edge - 0.03)
    assert near.sum() > 50 and np.array_equal(out[near], rgb[near])
    beside = (np.abs(e - 40) < 9) & (n > edge - 0.4) & (n < edge - 0.03)  # the same strip of the bed where no plan is
    assert beside.sum() > 50 and _is(out[beside], rp.BED_RGB).all()
    # a plan beyond the margin is none of the paint's
    far = Polygon([(-10, edge + 0.8), (10, edge + 0.8), (10, edge + 6), (-10, edge + 6)])
    assert _paint([_track((-80, 20), (80, 20))], plans=[far])[2]["plans"] == 0


def test_blocks_and_a_window_give_the_whole_photos_values():
    tracks = [_track((-90, -40), (90, 50)), _track((-20, -70), (-20, 70))]
    roads = [_road((30, -70), (30, 70))]
    rgb, grid, _, _ = _photo()
    shapes = rp.layout(tracks, roads)
    whole, report = rp.paint_tracks(rgb, grid, shapes)
    small, small_report = rp.paint_tracks(rgb, grid, shapes, block_px=128)
    assert np.array_equal(small, whole) and small_report == report
    work = rgb.copy()
    same, _ = rp.paint_tracks(work, grid, shapes, block_px=128, in_place=True)
    assert same is work and np.array_equal(work, whole)
    # a window of the photo gets the pixels the whole photo gets
    window = grid.window(200, 150, 400, 300)
    rows, cols = window.slices_in(grid)
    part, _ = rp.paint_tracks(np.ascontiguousarray(rgb[rows, cols]), window, shapes)
    assert np.array_equal(part, whole[rows, cols])


# ------------------------------------------------------------ the area's files


def _write(path, features):
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def _feature(kind, osm_id, coordinates, **props):
    geometry = {"type": "LineString" if isinstance(coordinates[0][0], float) else "MultiLineString", "coordinates": coordinates}
    return {"type": "Feature", "geometry": geometry, "properties": {**kind, "osm_id": osm_id, **props}}


def _lonlat(points):
    lon, lat = FRAME.to_wgs84([p[0] for p in points], [p[1] for p in points])
    return [[float(a), float(b)] for a, b in zip(lon, lat)]


def _area(tmp_path, *, rail_tags=True, street_tags=True, streets=True):
    """An area's files in tmp_path: a railway along y = 20 with a bridge
    way from x = 25 to 55, another in a tunnel along y = -30, a tram of two
    parts along y = 50; a secondary road on a bridge at x = 40 (under the
    railway's bridge, over the tram), a street at grade at x = -40, a
    footway at x = 60. Returns the config."""
    rail, tram = {"railway": "rail"}, {"railway": "tram"}
    _write(tmp_path / "t_rail.geojson", [
        _feature(rail, 1, _lonlat([(-80, 20), (25, 20)])),
        _feature(rail, 2, _lonlat([(25, 20), (55, 20)])),
        _feature(rail, 3, _lonlat([(55, 20), (80, 20)])),
        _feature(rail, 4, _lonlat([(-80, -30), (80, -30)])),
        _feature(tram, 5, [_lonlat([(-80, 50), (-10, 50)]), _lonlat([(10, 50), (80, 50)])], name="Line 101"),
        {"type": "Feature", "geometry": None, "properties": {"railway": "rail", "osm_id": 6}},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": _lonlat([(0, 0)])[0]},
         "properties": {"railway": "rail", "osm_id": 7}},
    ])
    if rail_tags:
        (tmp_path / "t_rail_overpass.json").write_text(json.dumps({"elements": [
            {"type": "way", "id": 1, "tags": {"railway": "rail"}},
            {"type": "way", "id": 2, "tags": {"railway": "rail", "bridge": "yes", "layer": "1", "usage": "main",
                                              "railway:track_ref": "2"}},
            {"type": "way", "id": 3, "tags": {"railway": "rail", "bridge": "no", "service": "siding"}},
            {"type": "way", "id": 4, "tags": {"railway": "rail", "tunnel": "yes"}},
            {"type": "node", "id": 2, "tags": {"bridge": "yes"}}]}))
    if streets:
        _write(tmp_path / "t_streets.geojson", [
            _feature({"highway": "secondary"}, 11, _lonlat([(40, -60), (40, 60)])),
            _feature({"highway": "residential"}, 12, _lonlat([(-40, -60), (-40, 60)])),
            _feature({"highway": "footway"}, 13, _lonlat([(60, -60), (60, 60)]))])
    if street_tags:
        (tmp_path / "t_streets_overpass.json").write_text(json.dumps({"elements": [
            {"type": "way", "id": 11, "tags": {"highway": "secondary", "bridge": "viaduct"}},
            {"type": "way", "id": 12, "tags": {"highway": "residential"}}]}))
    return {"name": "t", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.3889, 39.9208]}


def test_the_lines_and_their_tags_come_from_the_areas_files(tmp_path):
    cfg = _area(tmp_path)
    lines = rp.area_lines(cfg, tmp_path)
    assert lines["tags"] == {"rail": True, "streets": True}
    tracks = {(t["id"], round(t["line"].coords[0][0])): t for t in lines["tracks"]}
    # the tunnel is left out, the feature without a geometry and the point too; a MultiLineString's parts are tracks
    assert sorted(tracks) == [(1, -80), (2, 25), (3, 55), (5, -80), (5, 10)]
    assert [tracks[k]["bridge"] for k in sorted(tracks)] == [False, True, False, False, False]
    assert tracks[(5, 10)]["railway"] == "tram" and tracks[(1, -80)]["railway"] == "rail"
    # which track a way is: the file's name and the reply's service, usage and track number; None when nothing is said
    assert [tracks[k]["track"] for k in sorted(tracks)] == [
        None, (None, None, "main", "2"), (None, "siding", None, None), ("Line 101", None, None, None), ("Line 101", None, None, None)]
    assert np.allclose(tracks[(1, -80)]["line"].coords, [(-80, 20), (25, 20)], atol=1e-6)
    roads = {r["id"]: r for r in lines["roads"]}
    assert sorted(roads) == [11, 12, 13] and [roads[k]["bridge"] for k in (11, 12, 13)] == [True, False, False]
    assert roads[11]["highway"] == "secondary" and np.allclose(roads[11]["line"].coords, [(40, -60), (40, 60)], atol=1e-6)
    # OpenStreetMap's lines are moved into the working frame by the config's offset
    moved = rp.area_lines({**cfg, "wgs84_to_nad83_m": [0.4, -1.02]}, tmp_path)
    first = next(t for t in moved["tracks"] if t["id"] == 1)
    assert np.allclose(first["line"].coords, [(-79.6, 18.98), (25.4, 18.98)], atol=1e-3)
    assert np.allclose(moved["roads"][0]["line"].coords, [(40.4, -61.02), (40.4, 58.98)], atol=1e-3)


def test_without_the_replies_no_way_is_a_bridge_and_the_report_says_so(tmp_path):
    cfg = _area(tmp_path, rail_tags=False, street_tags=False)
    lines = rp.area_lines(cfg, tmp_path)
    assert lines["tags"] == {"rail": False, "streets": False}
    assert not any(t["bridge"] for t in lines["tracks"]) and not any(r["bridge"] for r in lines["roads"])
    assert sorted(t["id"] for t in lines["tracks"]) == [1, 2, 3, 4, 5, 5], "the tunnel is not known either"
    rgb, grid, e, n = _photo()
    out, report = rp.paint_area(cfg, rgb, grid, raw=tmp_path)
    assert report["bridge_tags"] == {"rail": False, "streets": False} and report["length_m"]["deck"] == 0.0
    # the secondary road at x = 40 is then a level crossing: rails in it, no bed
    cross = (np.abs(e - 40) < 5) & (np.abs(n - 20 - rp.GAUGE_M / 2) < 0.2)
    assert _is(out[cross], rp.RAIL_RGB).all()
    assert np.array_equal(out[(np.abs(e - 40) < 5) & (np.abs(n - 20) < 0.2)], rgb[(np.abs(e - 40) < 5) & (np.abs(n - 20) < 0.2)])


def test_an_area_is_painted_from_its_files_in_one_call(tmp_path):
    cfg = _area(tmp_path)
    rgb, grid, e, n = _photo()
    out, report = rp.paint_area(cfg, rgb, grid, raw=tmp_path, plans=[Polygon([(-70, 45), (-60, 45), (-60, 55), (-70, 55)])])
    assert report["tracks"] == {"rail": 3, "tram": 2} and report["bridge_tags"] == {"rail": True, "streets": True}
    assert report["plans"] == 1 and report["gauge_m"] == rp.GAUGE_M and report["bed_half_m"] == rp.BED_HALF_M
    # the rail: 160 m, 30 m of it on its bridge; the residential street at x = -40 is a level crossing of 10 m.
    # the tram: 140 m, 10 m in that street, 16 m under the secondary road's bridge
    half = rp.ROAD_HALF_BY_CLASS_M["secondary"] + rp.DECK_EXTRA_M
    assert report["length_m"] == {"bed": 300.0 - 20.0 - 2 * half, "roadway": 20.0, "deck": 2 * half, "bridge": 30.0}
    rail = np.abs(n - 20 - rp.GAUGE_M / 2) < 0.2
    assert _is(out[rail & (np.abs(e) < 79)], rp.RAIL_RGB).all(), "over the bridged road and through the level crossing"
    tram = np.abs(n - 50 - rp.GAUGE_M / 2) < 0.2
    deck = np.abs(e - 40) < half - 0.3
    assert np.array_equal(out[deck & (n > 30)], rgb[deck & (n > 30)]), "the tram under the road's bridge"
    assert _is(out[tram & (e > 40 + half + 0.3) & (e < 79)], rp.RAIL_RGB).all()
    assert np.array_equal(out[(np.abs(e) < 9.5) & (n > 30)], rgb[(np.abs(e) < 9.5) & (n > 30)]), "between the tram's two parts"
    assert np.array_equal(out[np.abs(n + 30) < 8], rgb[np.abs(n + 30) < 8]), "the tunnel"
    on_plan = (e > -70) & (e < -60) & (n > 45) & (n < 55)
    assert np.array_equal(out[on_plan], rgb[on_plan])
    # options: the keywords a config may give
    wide, report = rp.paint_area(cfg, rgb, grid, raw=tmp_path, gauge_m=3.0, tram_gauge_m=2.2, rail_m=1.0, sleeper_m=1.0,
                                 pitch_m=4.0, bed_half_m=6.0, edge_m=0.0, bed=(200, 10, 10), sleeper=(9, 250, 9),
                                 rail=(1, 2, 250))
    assert _is(wide[(np.abs(e + 20) < 10) & (np.abs(n - 21.5) < 0.3)], (1, 2, 250)).all()
    assert _is(wide[(np.abs(e + 20) < 10) & (np.abs(n - 25.5) < 0.3)], (200, 10, 10)).all()
    assert report["gauge_m"] == 3.0 and report["pitch_m"] == 4.0 and report["edge_m"] == 0.0
    # the tram at its own gauge: its rail lies 0.6 to 1.6 m from its line, where a railway's of these sizes has none
    inner = (np.abs(e + 60) < 8) & (np.abs(n - 50 - 0.8) < 0.15)
    assert inner.sum() > 50 and _is(wide[inner], (1, 2, 250)).all() and report["tram_gauge_m"] == 2.2
    assert not _is(wide[(np.abs(e + 20) < 10) & (np.abs(n - 20 - 0.8) < 0.15)], (1, 2, 250)).any()
    # in place
    work = rgb.copy()
    same, _ = rp.paint_area(cfg, work, grid, raw=tmp_path, in_place=True)
    assert same is work and np.array_equal(work, rp.paint_area(cfg, rgb, grid, raw=tmp_path)[0])


def test_an_area_without_a_track_file_is_refused_and_one_without_tracks_or_streets_is_not(tmp_path):
    cfg = {"name": "t", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.3889, 39.9208]}
    rgb, grid, e, n = _photo()
    with pytest.raises(FileNotFoundError, match='"rail_paint" is set.*t_rail.geojson.*04e_fetch_rail'):
        rp.paint_area(cfg, rgb, grid, raw=tmp_path)
    # a file without a track: nothing is painted, and that is no error
    _write(tmp_path / "t_rail.geojson", [])
    same, report = rp.paint_area(cfg, rgb, grid, raw=tmp_path)
    assert same is rgb and report["pixels"] == 0 and report["tracks"] == {}
    # tracks and no streets file: every track has its bed
    cfg = _area(tmp_path, streets=False, street_tags=False)
    lines = rp.area_lines(cfg, tmp_path)
    assert lines["roads"] == [] and lines["tags"] == {"rail": True, "streets": False}
    out, report = rp.paint_area(cfg, rgb, grid, raw=tmp_path)
    assert report["length_m"]["roadway"] == 0.0 and report["length_m"]["deck"] == 0.0 and report["pixels"] > 0


def test_way_tags_reads_the_ways_of_a_reply(tmp_path):
    assert rp.way_tags(tmp_path / "none.json") is None
    path = tmp_path / "reply.json"
    path.write_text(json.dumps({"elements": [{"type": "way", "id": 5, "tags": {"bridge": "yes"}},
                                             {"type": "way", "id": 6}, {"type": "relation", "id": 7, "tags": {"a": "b"}}]}))
    assert rp.way_tags(path) == {5: {"bridge": "yes"}, 6: {}}


def test_a_road_in_a_tunnel_is_no_roadway_and_a_track_in_one_is_not_painted(tmp_path):
    cfg = {"name": "t", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.3889, 39.9208]}
    _write(tmp_path / "t_rail.geojson", [_feature({"railway": "rail"}, 1, _lonlat([(-80, 20), (80, 20)])),
                                         _feature({"railway": "rail"}, 2, _lonlat([(-80, -30), (80, -30)]))])
    # a road right along the first track (2 m beside it) ...
    _write(tmp_path / "t_streets.geojson", [_feature({"highway": "residential"}, 11, _lonlat([(-80, 22), (80, 22)]))])
    rgb, grid, e, n = _photo()
    at_grade = rp.paint_area(cfg, rgb, grid, raw=tmp_path)[1]
    assert at_grade["length_m"] == {"bed": 160.0, "roadway": 160.0, "deck": 0.0, "bridge": 0.0}
    # ... which the reply says is in a tunnel: under the ground, so the track above keeps its bed and sleepers
    (tmp_path / "t_streets_overpass.json").write_text(json.dumps({"elements": [
        {"type": "way", "id": 11, "tags": {"highway": "residential", "tunnel": "yes"}}]}))
    lines = rp.area_lines(cfg, tmp_path)
    assert lines["roads"] == [] and len(lines["tracks"]) == 2
    out, report = rp.paint_area(cfg, rgb, grid, raw=tmp_path)
    assert report["length_m"] == {"bed": 320.0, "roadway": 0.0, "deck": 0.0, "bridge": 0.0}
    assert _is(out[(np.abs(e) < 70) & (np.abs(n - 20) < 0.2)], rp.SLEEPER_RGB).sum() > 150
    # a track in a tunnel is not painted
    (tmp_path / "t_rail_overpass.json").write_text(json.dumps({"elements": [{"type": "way", "id": 2, "tags": {"tunnel": "yes"}}]}))
    out, report = rp.paint_area(cfg, rgb, grid, raw=tmp_path)
    assert report["tracks"] == {"rail": 1} and np.array_equal(out[n < -20], rgb[n < -20])


def test_ids_written_as_text_meet_the_replies_and_the_report_counts_the_ways_a_reply_knew(tmp_path):
    cfg = _area(tmp_path)
    lines = rp.area_lines(cfg, tmp_path)
    # the reply knows the four railway ways (the one in the tunnel among them), not the tram's two parts
    assert lines["tagged"] == {"rail": 4, "streets": 2}
    rgb, grid, e, n = _photo()
    assert rp.paint_area(cfg, rgb, grid, raw=tmp_path)[1]["tagged_ways"] == {"rail": 4, "streets": 2}
    # the same files with their ids as text: the same bridges and tunnels
    for name in ("t_rail.geojson", "t_streets.geojson"):
        data = json.loads((tmp_path / name).read_text())
        for feature in data["features"]:
            feature["properties"]["osm_id"] = str(feature["properties"]["osm_id"])
        (tmp_path / name).write_text(json.dumps(data))
    as_text = rp.area_lines(cfg, tmp_path)
    assert as_text["tagged"] == lines["tagged"]
    assert [(t["id"], t["bridge"]) for t in as_text["tracks"]] == [(str(t["id"]), t["bridge"]) for t in lines["tracks"]]
    assert [r["bridge"] for r in as_text["roads"]] == [r["bridge"] for r in lines["roads"]] == [True, False, False]
    # a reply that is there and knows none of the ways (another area's): no bridge, no tunnel, and the count says so
    (tmp_path / "t_rail_overpass.json").write_text(json.dumps({"elements": [
        {"type": "way", "id": 101, "tags": {"bridge": "yes"}}, {"type": "way", "id": 104, "tags": {"tunnel": "yes"}}]}))
    other = rp.area_lines(cfg, tmp_path)
    assert other["tags"]["rail"] is True and other["tagged"]["rail"] == 0
    assert not any(t["bridge"] for t in other["tracks"]) and len(other["tracks"]) == 6


@pytest.mark.parametrize("name, content", [
    ("t_rail.geojson", "no json at all"),
    ("t_rail.geojson", "[1, 2]"),
    ("t_rail.geojson", json.dumps({"features": [{"geometry": {"type": "LineString", "coordinates": "x"}}]})),
    ("t_streets.geojson", "{"),
    ("t_rail_overpass.json", "<html>"),
    ("t_streets_overpass.json", "[]"),
])
def test_a_file_that_cannot_be_read_is_named(tmp_path, name, content):
    cfg = _area(tmp_path)
    (tmp_path / name).write_text(content)
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        rp.area_lines(cfg, tmp_path)


# ------------------------------------------------------------ the options


def test_the_options_are_the_painters_keywords_with_its_defaults():
    import inspect

    keywords = inspect.signature(rp.paint_area).parameters
    assert {name: keywords[name].default for name in rp.OPTIONS} == rp.OPTIONS
    checked = rp.checked()
    assert set(checked) == set(rp.OPTIONS) and checked == rp.checked({}) == rp.checked(None)
    assert checked["gauge_m"] == rp.GAUGE_M and checked["rail"] == tuple(map(float, rp.RAIL_RGB))
    given = rp.checked({"gauge_m": 2.4, "bed": [150, 140, 130], "edge_m": 0})
    assert given["gauge_m"] == 2.4 and given["bed"] == (150.0, 140.0, 130.0) and given["edge_m"] == 0.0
    assert given["rail_m"] == rp.RAIL_M
    # what checked passes, the painter takes
    rgb, grid, e, n = _photo()
    shapes = rp.layout([_track((-80, 20), (80, 20))], **{k: given[k] for k in ("gauge_m", "tram_gauge_m", "rail_m", "sleeper_m", "pitch_m", "bed_half_m")})
    out, report = rp.paint_tracks(rgb, grid, shapes, **{k: given[k] for k in ("edge_m", "bed", "sleeper", "rail")})
    assert report["bed"] == [150, 140, 130] and report["pixels"] > 5000


@pytest.mark.parametrize("options, said", [
    ({"gauge": 2.0}, 'unknown "rail_paint" options: gauge '),
    ({"gauge_m": "wide"}, '"gauge_m" must be a number'),
    ({"pitch_m": None}, '"pitch_m" must be a number'),
    ({"gauge_m": [1.9]}, '"gauge_m" must be a number'),
    ({"rail_m": True}, '"rail_m" must be a number'),
    ({"bed_half_m": 0}, '"bed_half_m" must be a number of meters above 0, not 0'),
    ({"edge_m": -1}, '"edge_m" must be a number'),
    ({"sleeper_m": float("nan")}, '"sleeper_m" must be a number'),
    ({"bed": "grey"}, '"bed" must be a colour'),
    ({"rail": [0, 0, 300]}, '"rail" must be a colour'),
    ({"sleeper": [1, 2]}, '"sleeper" must be a colour'),
    ({"gauge_m": 0.6}, '"gauge_m" .* must be more than "rail_m"'),
    ({"tram_gauge_m": 0.5}, '"tram_gauge_m" .* must be more than "rail_m"'),
    ({"pitch_m": 0.5}, '"pitch_m" .* must be more than "sleeper_m"'),
])
def test_a_wrong_option_is_refused_by_its_name(options, said):
    with pytest.raises(ValueError, match=said):
        rp.checked(options)


def test_sizes_the_grounds_median_filter_would_take_out_are_refused():
    """The sizes are what they are because of the ground's median filter:
    with another filter, or a coarser photo, the same sizes are a paint
    that reports its pixels and shows a bed without a track."""
    photo_m = 0.2293  # a zoom-19 photo at Media's latitude
    assert rp.checked(pixel_m=photo_m, median_px=5) == rp.checked(), "the defaults pass the filter they were chosen for"
    for no_filter in (None, 0, 1):
        assert rp.checked({"rail_m": 0.3, "sleeper_m": 0.3}, pixel_m=photo_m, median_px=no_filter)["rail_m"] == 0.3
    assert rp.checked({"rail_m": 0.3}, pixel_m=None, median_px=5)["rail_m"] == 0.3  # no photo to hold it against
    with pytest.raises(ValueError, match='"rail_m" is 0.7 m, and the ground\'s median filter of 7 px takes out what is under 4 '):
        rp.checked(pixel_m=photo_m, median_px=7)
    with pytest.raises(ValueError, match='"rail_m" is 0.7 m.*median filter of 5 px.*3 photo pixels \\(1.38 m\\)'):
        rp.checked(pixel_m=2 * photo_m, median_px=5)  # a zoom-18 photo
    with pytest.raises(ValueError, match='"sleeper_m" is 0.5 m'):
        rp.checked({"sleeper_m": 0.5}, pixel_m=photo_m, median_px=5)
    with pytest.raises(ValueError, match="the bed between the rails .* is 0.6 m"):
        rp.checked({"gauge_m": 1.3}, pixel_m=photo_m, median_px=5)
    with pytest.raises(ValueError, match="the bed between a tram's rails .* is 0.5 m"):
        rp.checked({"tram_gauge_m": 1.2}, pixel_m=photo_m, median_px=5)
    with pytest.raises(ValueError, match="the bed between two sleepers .* is 0.5 m"):
        rp.checked({"pitch_m": 1.2}, pixel_m=photo_m, median_px=5)
    # sizes that pass a filter of 7 px
    wide = {"rail_m": 1.0, "sleeper_m": 1.0, "gauge_m": 2.4, "tram_gauge_m": 2.4, "pitch_m": 2.4}
    assert rp.checked(wide, pixel_m=photo_m, median_px=7)["rail_m"] == 1.0
    # ... and it is true of the filter: a rail of the least width survives it, one a pixel narrower does not
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    line = [(-80 * c, -80 * s), (80 * c, 80 * s)]
    for rail_m, survives in ((4 * photo_m + 0.01, True), (3 * photo_m - 0.01, False)):
        rgb, out, _, e, n, _ = _paint([_track(*line)], rail_m=rail_m, gauge_m=3.0, pitch_m=4.0, sleeper_m=1.0)
        filtered = np.asarray(Image.fromarray(out).filter(ImageFilter.MedianFilter(7)))
        along, across = e * c + n * s, -e * s + n * c
        rail = (np.abs(along) < 70) & (np.abs(across - 1.5) < 0.1)
        assert (_is(filtered[rail], rp.RAIL_RGB, 6).mean() > 0.97) == survives, rail_m


# ------------------------------------------------------------ Media's real files


def test_media_the_trolley_is_in_the_street_and_the_two_bridges_are_told_apart():
    """Media's own files (skipped without them): the trolley runs in State
    Street for 1.1 km and has its own bed east of Providence Road; South
    Orange Street crosses the railway on a bridge; the railway crosses Park
    Avenue on one."""
    from pixelmedia import sources
    from pixelmedia.projection import load_config

    if not (sources.RAW / "media_borough_rail.geojson").exists() or not (sources.RAW / "media_borough_streets.geojson").exists():
        pytest.skip("Media's rail and streets files are not on this machine")
    cfg = load_config("media_borough")
    lines = rp.area_lines(cfg)
    if lines["tags"] != {"rail": True, "streets": True}:
        pytest.skip("the Overpass replies are not on this machine")
    assert sorted({t["railway"] for t in lines["tracks"]}) == ["rail", "tram"] and len(lines["tracks"]) == 28
    assert sum(t["bridge"] for t in lines["tracks"]) == 4
    shapes = rp.layout(lines["tracks"], lines["roads"])
    # 1.15 km of rails in a roadway (State Street and the crossings), 33 m under decks, 408 m on bridges
    assert 1100 < shapes["lengths"]["roadway"] < 1200 and 25 < shapes["lengths"]["deck"] < 45
    assert shapes["lengths"]["bridge"] == pytest.approx(408.2, abs=1.0)
    by_id = {t["id"]: t["line"] for t in lines["tracks"]}
    state_street = by_id[12143296]  # the trolley's single track
    for at in (100.0, 400.0, 700.0, 1000.0):
        p = state_street.interpolate(at)
        assert not shapes["bed"].intersects(p.buffer(1.0)) and shapes["rails"].intersects(p.buffer(1.2)), at
    own = by_id[327695672].interpolate(80.0)  # east of Providence Road, on its own bed
    assert shapes["bed"].contains(own) and shapes["rails"].intersects(own.buffer(1.2))
    # the trolley's own ground, as the trees ask for it: the bed's ground of the tram ways, narrower; none of it
    # in State Street, none of it along the railway
    ground = rp.own_ground(lines["tracks"], lines["roads"], half_m=2.5, kinds=("tram", "light_rail"))
    assert ground.contains(own) and ground.buffer(-0.01).within(shapes["bed"].buffer(0.01))
    assert not any(ground.intersects(state_street.interpolate(at).buffer(1.0)) for at in (100.0, 400.0, 700.0, 1000.0))
    assert not any(ground.intersects(t["line"]) for t in lines["tracks"] if t["railway"] == "rail")
    # 3.06 km of tram track on its own ground, two tracks 3.3 m apart that share the ground between them
    assert ground.area == pytest.approx(12809, abs=100)
    # South Orange Street's bridge (way 84679530) covers both tracks under it
    orange = next(r["line"] for r in lines["roads"] if r["id"] == 84679530)
    for track in (769763948, 769763951):
        under = by_id[track].intersection(orange.buffer(3.0))
        assert not under.is_empty and not shapes["rails"].intersects(under) and not shapes["bed"].intersects(under)
    # the railway's bridge over Park Avenue (ways 134417782 and 134417791, 9 m each over a road taken to be 10 m)
    # carries its tracks, and so does the track that leads onto it: the bed has no gap beside the bridge
    network = shapely.union_all([t["line"] for t in lines["tracks"]])
    for track in (134417782, 134417791):
        middle = by_id[track].interpolate(0.5, normalized=True)
        assert shapes["bed"].contains(middle) and shapes["rails"].intersects(middle.buffer(1.2))
        assert by_id[track].length < 2 * rp.ROAD_HALF_M
        assert shapes["bed"].contains(network.intersection(by_id[track].buffer(rp.BRIDGE_APPROACH_M)))
    # each of the two main tracks is one route through all its switches (2.4 km), the crossovers are routes of their own
    rail = [t for t in lines["tracks"] if t["railway"] == "rail"]
    routes = sorted((r.length for r in rp._routes([t["line"] for t in rail], [t["track"] for t in rail])), reverse=True)
    assert routes[0] == pytest.approx(2419.2, abs=1.0) and routes[1] == pytest.approx(2407.3, abs=1.0)
    assert sorted(round(r, 1) for r in routes[-2:]) == [70.4, 81.4]
    # the reply knew every way of both files
    assert lines["tagged"]["rail"] == 28 and lines["tagged"]["streets"] > 1000
    # the main line's two tracks are two ladders: a rail's width of bed between them or more wherever they run side by side
    assert shapes["rails"].is_valid and shapes["bed"].is_valid and shapes["sleepers"].is_valid
    assert all(g.geom_type == "Polygon" for g in shapes["rails"].geoms)
