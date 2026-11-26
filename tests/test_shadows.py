"""pixelmedia.shadows: the sun, the cast shadows, and the relighting.

Everything runs on synthetic scenes: flat ground with boxes on it, a photo
painted from the same boxes and a known sun, so that the right answer is
known pixel by pixel. One test reads Media's real data and skips when it is
not on this machine."""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from pixelmedia import landcover, lidar, photogrid, shadows
from pixelmedia.photogrid import MosaicGrid
from pixelmedia.projection import LocalFrame, load_config

RES = 0.5
LON0, LAT0 = -75.3889, 39.9208
GROUND_Z = 60.0
# what full shade does to a sunlit colour in the synthetic photos, per channel
GAIN = (2.4, 2.1, 1.6)
ASPHALT, WALK, LAWN = (118, 122, 120), (150, 152, 148), (96, 97, 86)
ROOF_LIGHT, ROOF_DARK, CAR_DARK, COURT = (205, 205, 208), (46, 50, 55), (28, 29, 31), (50, 61, 66)
ROOF_MID = (150, 146, 140)


# ---------------------------------------------------------------- the sun


def test_noon_sun_stands_where_the_latitude_and_the_season_put_it():
    # June solstice, latitude 40 N, on the Greenwich meridian: 90 - 40 + 23.44 at local noon, due south
    az, el = shadows.sun_position(datetime(2021, 6, 21, 12, 2, tzinfo=timezone.utc), 0.0, 40.0)
    assert abs(el - 73.44) < 0.05 and abs(az - 180.0) < 0.5
    # equinox on the equator: overhead at noon
    _, el = shadows.sun_position(datetime(2021, 3, 20, 12, 7, 30, tzinfo=timezone.utc), 0.0, 0.0)
    assert el > 89.5
    # December solstice at 40 N: 90 - 40 - 23.44
    _, el = shadows.sun_position(datetime(2021, 12, 21, 11, 58, tzinfo=timezone.utc), 0.0, 40.0)
    assert abs(el - 26.56 - 0.03) < 0.06  # 0.03 of refraction at that height


def test_media_flight_day_the_sun_is_31_degrees_up_at_noon_and_lower_either_side():
    noon = shadows.sun_time("2021-01-24", LON0, LAT0, 180.0)
    az, el = shadows.sun_position(noon, LON0, LAT0)
    assert abs(az - 180.0) < 1e-3 and 30.9 < el < 31.3
    # local noon at 75.39 W is 5 h 1.6 min after Greenwich's, plus 12 minutes of equation of time in late January
    assert noon.hour == 17 and 10 <= noon.minute <= 16
    before = shadows.sun_position(noon - timedelta(hours=1), LON0, LAT0)
    after = shadows.sun_position(noon + timedelta(hours=1), LON0, LAT0)
    assert abs(before[1] - after[1]) < 0.1 and abs((180 - before[0]) - (after[0] - 180)) < 0.2
    assert before[1] < el - 0.5


def test_sun_time_inverts_sun_position_and_knows_when_there_is_no_such_sun():
    for azimuth in (150.0, 191.5, 199.2, 230.0):
        when = shadows.sun_time("2021-01-24", LON0, LAT0, azimuth)
        assert when.tzinfo is not None
        az, el = shadows.sun_position(when, LON0, LAT0)
        assert abs(az - azimuth) < 1e-3 and el > 0
    assert shadows.sun_time("2021-01-24", LON0, LAT0, 20.0) is None  # the January sun is never in the north-north-east
    naive = shadows.sun_position(datetime(2021, 1, 24, 18, 0), LON0, LAT0)
    aware = shadows.sun_position(datetime(2021, 1, 24, 13, 0, tzinfo=timezone(timedelta(hours=-5))), LON0, LAT0)
    assert naive == pytest.approx(aware)


def test_sun_path_is_the_days_arc_above_the_floor():
    path = shadows.sun_path("2021-01-24", LON0, LAT0, min_elevation_deg=15.0, step_min=30.0)
    azimuths = [a for a, _ in path]
    assert azimuths == sorted(azimuths) and all(e >= 15.0 for _, e in path)
    assert 130 < azimuths[0] < 140 and 220 < azimuths[-1] < 230
    assert max(e for _, e in path) == pytest.approx(31.0, abs=0.3)


# ---------------------------------------------------------------- small array tools


def test_box_block_and_morphology_helpers_match_brute_force():
    rng = np.random.default_rng(3)
    a = rng.random((61, 47)).astype(np.float32)
    for r in (1, 4):
        p = np.pad(a.astype(np.float64), r)
        want = sum(p[i:i + 61, j:j + 47] for i in range(2 * r + 1) for j in range(2 * r + 1))
        assert np.allclose(shadows._box_sum(a, r), want, atol=1e-3)
        assert np.allclose(shadows._box_count(a.shape, r), shadows._box_sum(np.ones_like(a), r))
    want = np.add.reduceat(np.add.reduceat(a, np.arange(0, 61, 8), axis=0), np.arange(0, 47, 8), axis=1)
    assert np.allclose(shadows._block_sums(a, 8), want, atol=1e-4)
    m = rng.random((40, 50)) > 0.8
    p = np.pad(m, 2)
    grown = np.zeros_like(m)
    for i in range(5):
        for j in range(5):
            grown |= p[i:i + 40, j:j + 50]
    assert np.array_equal(shadows._dilate(m, 2), grown)
    assert np.array_equal(shadows._erode(~m, 2), ~grown)
    p = np.pad(a, 1, mode="edge")
    want = np.median(np.stack([p[i:i + 61, j:j + 47] for i in range(3) for j in range(3)], -1), -1)
    assert np.allclose(shadows._median3(a, rows=7), want)
    assert shadows._weighted_median(np.array([1.0, 5.0, 9.0]), np.array([1.0, 1.0, 10.0])) == 9.0
    assert shadows._weighted_median(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0])) == 2.0


def test_upsample_is_linear_between_block_centres():
    coarse = np.array([[0.0, 4.0], [8.0, 12.0]], np.float32)
    fine = shadows._upsample(coarse, (8, 8), 4)
    assert fine[1, 1] == pytest.approx(0.0) and fine[6, 6] == pytest.approx(12.0)  # beyond the outer centres: held
    assert fine[1, 4] == pytest.approx(2.5) and fine[4, 1] == pytest.approx(5.0)  # 2.5 fine cells past a centre: 5/8


# ---------------------------------------------------------------- casting


def _flat_with_box(shape=(240, 240), box=(120, 150, 100, 130), height=8.0):
    """A flat lattice at GROUND_Z with one box: rows r0..r1, cols c0..c1 (r0 is its north edge)."""
    surface = np.full(shape, GROUND_Z, np.float32)
    r0, r1, c0, c1 = box
    surface[r0:r1, c0:c1] += height
    return surface


def test_a_box_throws_its_shadow_away_from_the_sun_as_long_as_its_height_over_the_tangent():
    surface = _flat_with_box()
    # sun due south, 45 degrees up: 8 m of shadow to the north, as wide as the box
    shade = shadows.cast(surface, 180.0, 45.0, RES) - GROUND_Z > 0.1
    rows, cols = np.nonzero(shade & (surface == GROUND_Z))
    assert rows.max() == 119 and abs((120 - rows.min()) * RES - 8.0) <= 0.5
    assert cols.min() == 100 and cols.max() == 129
    # sun in the south-south-west at 29 degrees: the tip lies 8 / tan(29) = 14.4 m to the north-north-east
    shade = shadows.cast(surface, 199.0, 29.0, RES) - GROUND_Z > 0.1
    rows, cols = np.nonzero(shade & (surface == GROUND_Z))
    reach = 8.0 / math.tan(math.radians(29.0))
    assert abs((120 - rows.min()) * RES - reach * math.cos(math.radians(19.0))) <= 0.75
    assert abs((cols.max() - 129) * RES - reach * math.sin(math.radians(19.0))) <= 0.75
    assert cols.min() >= 100  # nothing west of the box
    # the roof itself is not in its own shadow, and no cell south of the box is shaded
    assert not shade[150:, :].any() and not (shadows.cast(surface, 199.0, 29.0, RES) > surface + 0.1)[120:150, 100:130].any()


def test_cast_works_for_a_sun_in_any_quarter():
    surface = _flat_with_box()
    reach = int(8.0 / math.tan(math.radians(30.0)) / RES)
    for azimuth, where in ((90.0, "west"), (270.0, "east"), (0.0, "south"), (135.0, "north-west")):
        shade = shadows.cast(surface, azimuth, 30.0, RES) - GROUND_Z > 0.1
        shade &= surface == GROUND_Z
        rows, cols = np.nonzero(shade)
        if where == "west":
            assert cols.max() == 99 and abs((100 - cols.min()) - reach) <= 2 and rows.min() == 120 and rows.max() == 149
        elif where == "east":
            assert cols.min() == 130 and abs((cols.max() - 129) - reach) <= 2
        elif where == "south":
            assert rows.min() == 150 and abs((rows.max() - 149) - reach) <= 2
        else:
            assert rows.min() < 120 and cols.min() < 100 and not shade[150:, 130:].any()


def test_cast_agrees_with_rays_marched_one_by_one():
    rng = np.random.default_rng(11)
    surface = np.full((90, 90), 10.0, np.float32)
    for _ in range(12):
        r, c, h = rng.integers(10, 80), rng.integers(10, 80), rng.uniform(2, 9)
        surface[r:r + rng.integers(2, 9), c:c + rng.integers(2, 9)] += h
    azimuth, elevation = 203.0, 32.0
    top = shadows.cast(surface, azimuth, elevation, RES, max_height_m=30.0)
    east, north = math.sin(math.radians(azimuth)), math.cos(math.radians(azimuth))
    rise = math.tan(math.radians(elevation))
    worst = 0.0
    for r, c in rng.integers(25, 65, size=(60, 2)):
        best = -np.inf
        for k in range(1, 200):  # the walk cast() does: one row at a time toward the sun
            d = k * RES / abs(north)
            rr, cf = r + k, c + d * east / RES
            c0 = int(math.floor(cf))
            if not (0 <= rr < 90 and 0 <= c0 < 89):
                break
            f = cf - c0
            best = max(best, surface[rr, c0] * (1 - f) + surface[rr, c0 + 1] * f - d * rise)
        worst = max(worst, abs(best - top[r, c]))
    assert worst < 1e-3


def test_horizon_says_shade_for_every_elevation_at_once():
    rng = np.random.default_rng(5)
    surface = np.full((120, 120), GROUND_Z, np.float32)
    for _ in range(10):
        r, c = rng.integers(10, 100, 2)
        surface[r:r + 10, c:c + 10] += rng.uniform(3, 12)
    ground = np.full_like(surface, GROUND_Z)
    tangent = shadows.horizon(surface, ground, 195.0, RES, max_height_m=20.0, min_elevation_deg=15.0)
    for elevation in (20.0, 29.0, 41.0):
        by_cast = shadows.cast(surface, 195.0, elevation, RES, max_height_m=20.0) - ground > 0
        by_horizon = tangent > math.tan(math.radians(elevation))
        assert np.array_equal(by_cast, by_horizon)
    with pytest.raises(ValueError):
        shadows.cast(surface, 195.0, 0.0, RES)


# ---------------------------------------------------------------- surfaces


def _lidar_patch():
    """dsm, ground, low for 60 x 60 m: a flat roof, a pitched roof, a bare tree, an evergreen, a wire, a car."""
    rng = np.random.default_rng(2)
    shape = (120, 120)
    ground = np.full(shape, GROUND_Z, np.float32) + rng.normal(0, 0.02, shape).astype(np.float32)
    dsm = ground.copy()
    low = np.full(shape, np.nan, np.float32)
    seen = np.ones(shape, bool)  # cells with a ground return
    dsm[10:30, 10:34] = GROUND_Z + 7.0  # flat roof
    seen[10:30, 10:34] = False
    ridge = GROUND_Z + 9.0 - 0.6 * np.abs(np.arange(24) - 11.5) * RES  # a gable: 31 degrees
    dsm[10:30, 50:74] = ridge[None, :]
    seen[10:30, 50:74] = False
    # the cells the eaves run through hold a roof-edge return and a ground return
    dsm[9, 10:34] = GROUND_Z + 7.0
    dsm[30, 10:34] = GROUND_Z + 7.0
    # a bare crown: half its cells have a branch return, the pulse reaches the ground everywhere
    crown = (np.hypot(*np.mgrid[-12:12, -12:12]) < 11) & (rng.random((24, 24)) < 0.5)
    dsm[50:74, 10:34][crown] = GROUND_Z + rng.uniform(6, 14, crown.sum())
    low[50:74, 10:34][crown] = GROUND_Z + rng.uniform(3, 6, crown.sum())
    # an evergreen: rough, and no pulse reaches the ground
    cone = np.hypot(*np.mgrid[-10:10, -10:10]) < 9
    dsm[52:72, 54:74][cone] = GROUND_Z + rng.uniform(5, 12, cone.sum())
    seen[52:72, 54:74][cone] = False
    dsm[90, 5:115] = GROUND_Z + 8.0  # a wire, one cell wide
    dsm[100:104, 20:29] = GROUND_Z + 1.5  # a car
    seen[100:104, 20:29] = False
    low[np.isfinite(low) & ~np.isfinite(dsm)] = np.nan
    return dsm, np.where(seen, ground, np.nan).astype(np.float32), np.where(np.isnan(low), dsm, low), ground


def test_surfaces_tell_roofs_from_trees_from_threads():
    dsm, ground, low, _ = _lidar_patch()
    s = shadows.surfaces(dsm, ground, low, RES)
    assert s.roof[12:28, 12:32].all() and s.roof[12:28, 52:72].all(), "flat and pitched roofs are roof"
    assert not s.roof[50:74, 10:34].any() and not s.roof[52:72, 54:74].any(), "crowns are not"
    assert not s.roof[100:104, 20:29].any() and not s.roof[90].any()
    # the eaves row (a roof-edge return over a ground return) throws shadow but is not roof
    assert (s.solid[9, 12:32] > GROUND_Z + 6).all() and not s.roof[9, 12:32].any()
    assert np.allclose(s.receiver[~s.roof], s.ground[~s.roof])
    # loose: both crowns, not the wire, not the car
    tall = s.loose > s.ground + 2.0
    assert tall[56:68, 58:70].mean() > 0.9 and tall[50:74, 10:34].sum() > 20
    assert not tall[90, 40:110].any() and not tall[100:104, 20:29].any()
    # dense: the evergreen's middle only
    assert s.dense[58:66, 60:68].all() and not s.dense[50:74, 10:34].any() and not s.dense[12:28, 12:32].any()
    assert s.height[20, 20] == pytest.approx(7.0, abs=0.1) and not np.isnan(s.ground).any()
    # open ground: none of the above, and clear of roofs by 3 m
    open_ = shadows.open_ground(s)
    assert open_[110, 60] and not open_[32, 20] and not open_[20, 20] and not open_[101, 22]
    # a roof mask handed in is used as it is
    given = np.zeros_like(s.roof)
    given[10:30, 10:34] = True
    s2 = shadows.surfaces(dsm, ground, low, RES, roof=given)
    assert np.array_equal(s2.roof, given) and s2.solid[20, 60] == pytest.approx(s2.ground[20, 60])


# ---------------------------------------------------------------- synthetic photos


def _grid_for(bounds):
    """A MosaicGrid that covers the local box (e0, n0, e1, n1) around Media's origin, and nothing else."""
    frame = LocalFrame([LON0 - 0.01, LAT0 - 0.01, LON0 + 0.01, LAT0 + 0.01], origin=(LON0, LAT0))
    cx, cy = photogrid.merc_px(LON0, LAT0, 19)
    whole = MosaicGrid(19, int(cx) - 4000, int(cy) - 4000, 8000, 8000, frame)
    return whole.window_of_bounds(bounds)


def _ray_hits(e, n, boxes, azimuth, elevation, z=0.0):
    """True where the point (e, n) at height z over the ground (a number, or an array like e) is in the shadow
    of one of the boxes (e0, n0, e1, n1, height): only what stands higher than the point shades it."""
    de, dn = math.sin(math.radians(azimuth)), math.cos(math.radians(azimuth))
    shade = np.zeros(np.shape(e), bool)
    for e0, n0, e1, n1, h in boxes:
        reach = (h - z) / math.tan(math.radians(elevation))
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (e0 - e) / de, (e1 - e) / de
            t3, t4 = (n0 - n) / dn, (n1 - n) / dn
        enter = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
        leave = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
        shade |= (reach > 0) & (leave >= np.maximum(enter, 0.0)) & (np.maximum(enter, 0.0) <= reach)
    return shade


def _sun_share(pitch_deg, faces_south, azimuth, elevation):
    """The direct light on a roof slope per unit of what flat ground gets: the cosine of the sun's angle to
    the slope's normal over the sine of its elevation; 0 for a slope turned from the sun. The slope belongs
    to a gable whose ridge runs east-west."""
    p, az, el = (math.radians(v) for v in (pitch_deg, azimuth, elevation))
    toward_north = math.cos(az) * math.cos(el)  # the sun's direction, north component (negative: it stands in the south)
    cos_i = (math.tan(p) * toward_north * (1.0 if faces_south else -1.0) * -1.0 + math.sin(el)) * math.cos(p)
    return max(cos_i, 0.0) / math.sin(el)


def _slope_share(pitch_deg, aspect_deg, azimuth, elevation):
    """The direct light on a roof slope per unit of flat ground's, for a slope of the given pitch that faces
    `aspect_deg` (the compass direction it falls toward): the cosine of the sun's angle to its normal over the
    sine of the sun's elevation; 0 for a slope turned from the sun."""
    p, a, az, el = (math.radians(v) for v in (pitch_deg, aspect_deg, azimuth, elevation))
    normal = (math.sin(p) * math.sin(a), math.sin(p) * math.cos(a), math.cos(p))
    sun = (math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))
    return max(sum(n * s for n, s in zip(normal, sun)), 0.0) / math.sin(el)


class Scene:
    """Flat ground with boxes, painted as a photo under a known sun (or one sun per half). `darker(e, n)` gives,
    for points in local metres, how many times darker than GAIN the shade is there (default: one darkness).

    Roofs are painted in the sun whatever stands south of them, unless `roof_shade`: then a box's shadow also
    falls on every lower roof. `roofs` gives single boxes a look, {box index: {"color": (r, g, b), "pitch":
    degrees, "shade": share}}: with a pitch the box is a gable whose ridge runs east-west over its middle
    (north-south with "ridge": "ns"), the height given is that of its eaves, and each slope is painted by
    the direct light it gets (_slope_share): a slope turned from the sun is as dark as shade. With a shade
    share under 1 the shadows
    cast on that roof take only that share of its direct light (a roof sees more sky than a yard, and a
    sunlit wall throws light into the shadow before it); with a "gain" (r, g, b) the shade on that roof is
    that many times darker than the sun, not GAIN. truth_lit is the photo with every cast shadow gone
    and nothing else changed: on ground and flat roofs the plain colour, on a slope the colour under its own
    share of sun."""

    def __init__(self, bounds, boxes, suns, *, seam_e=None, extras=(), lawn_from_e=0.0, seed=0, sub=3, darker=None,
                 roof_shade=False, roofs=None):
        self.bounds, self.boxes, self.suns, self.seam_e = bounds, boxes, suns, seam_e
        e0, n0, e1, n1 = bounds
        self.origin = (e0, n1)
        self.shape = (int(round((n1 - n0) / RES)), int(round((e1 - e0) / RES)))
        self.grid = _grid_for(bounds)
        rng = np.random.default_rng(seed)
        # --- the LiDAR lattice
        cols_e = e0 + (np.arange(self.shape[1]) + 0.5) * RES
        rows_n = n1 - (np.arange(self.shape[0]) + 0.5) * RES
        ce, cn = np.meshgrid(cols_e, rows_n)
        self.dsm = np.full(self.shape, GROUND_Z, np.float32)
        on_roof = np.zeros(self.shape, bool)
        roofs = roofs or {}

        def rise(i, east, north, box):  # how far a gable's roof stands over its eaves at a place
            look = roofs.get(i, {})
            if not look.get("pitch"):
                return 0.0
            across, lo, hi = (east, box[0], box[2]) if look.get("ridge") == "ns" else (north, box[1], box[3])
            return np.maximum((hi - lo) / 2.0 - np.abs(across - (lo + hi) / 2.0), 0.0) * math.tan(math.radians(look["pitch"]))

        for i, (b0, c0, b1, c1, h) in enumerate(boxes):
            inside = (ce > b0) & (ce < b1) & (cn > c0) & (cn < c1)
            self.dsm[inside] = ((GROUND_Z + h + rise(i, ce, cn, boxes[i]))[inside] if roofs.get(i, {}).get("pitch")
                                else GROUND_Z + h)
            on_roof |= inside
        self.ground = np.where(on_roof, np.nan, GROUND_Z).astype(np.float32)
        self.kinds = np.where(ce >= lawn_from_e, shadows.VEGETATION, shadows.PAVED).astype(np.uint8)
        self.extras = extras
        # --- the photo: every pixel is the mean of sub x sub points
        g = self.grid
        offs = (np.arange(sub) + 0.5) / sub
        gx, gy = np.meshgrid(np.add.outer(np.arange(g.width), offs).ravel(), np.add.outer(np.arange(g.height), offs).ravel())
        pe, pn = g.px_to_local(gx, gy)
        del gx, gy
        albedo = np.empty(pe.shape + (3,), np.float32)
        albedo[:] = ASPHALT
        albedo[pe >= lawn_from_e] = LAWN
        walk = (np.abs(pn - (n0 + n1) / 2) < 1.5) & (pe < lawn_from_e)  # a light walk across the paving
        albedo[walk] = WALK
        flat = np.zeros(pe.shape, bool)  # roofs: what the shade does not touch, unless roof_shade
        above = np.zeros(pe.shape, np.float32)  # the height of what the photo shows at each point, over the ground
        share = np.ones(pe.shape, np.float32)  # the direct light it gets, per unit of flat ground's
        taken = np.ones(pe.shape, np.float32)  # how much of that a cast shadow takes there
        owner = np.full(pe.shape, -1, np.int32)
        for i, (b0, c0, b1, c1, h) in enumerate(boxes):
            inside = (pe > b0) & (pe < b1) & (pn > c0) & (pn < c1)
            look = roofs.get(i, {})
            albedo[inside] = look.get("color", ROOF_DARK if i % 2 else ROOF_LIGHT)
            flat |= inside
            owner[inside] = i
            above[inside] = h
            taken[inside] = look.get("shade", 1.0)
            if look.get("pitch"):
                above[inside] = (h + rise(i, pe, pn, boxes[i]))[inside]
                if look.get("ridge") == "ns":
                    first, faces = inside & (pe < (b0 + b1) / 2.0), (270.0, 90.0)  # the west slope, the east slope
                else:
                    first, faces = inside & (pn < (c0 + c1) / 2.0), (180.0, 0.0)  # the south slope, the north slope
                share[first] = _slope_share(look["pitch"], faces[0], *suns[0])
                share[inside & ~first] = _slope_share(look["pitch"], faces[1], *suns[0])
        for b0, c0, b1, c1, color in extras:
            albedo[(pe > b0) & (pe < b1) & (pn > c0) & (pn < c1)] = color
        if seam_e is None:
            shade = _ray_hits(pe, pn, boxes, *suns[0])
        else:
            shade = np.where(pe < seam_e, _ray_hits(pe, pn, boxes, *suns[0]), _ray_hits(pe, pn, boxes, *suns[1]))
        shade &= ~flat
        if roof_shade:
            assert seam_e is None, "roofs are shaded under one sun only"
            for i in range(len(boxes)):
                mine = owner == i
                shade[mine] = _ray_hits(pe[mine], pn[mine], boxes, *suns[0], z=above[mine])
        self.truth_albedo = albedo.reshape(g.height, sub, g.width, sub, 3).mean(axis=(1, 3))
        gain = np.asarray(GAIN, np.float32) * (1.0 if darker is None else np.asarray(darker(pe, pn), np.float32)[..., None])
        for i, look in roofs.items():
            if "gain" in look:
                gain = np.broadcast_to(gain, pe.shape + (3,)).copy()
                gain[owner == i] = look["gain"]
        direct = np.where(shade, share * (1.0 - taken), share)[..., None]  # full shade is the light of the sky alone: 1 / gain
        lit = albedo * (1.0 + (gain - 1.0) * direct) / gain
        plain = np.asarray(GAIN, np.float32)
        self.truth_lit = (albedo * (1.0 + (plain - 1.0) * share[..., None]) / plain).reshape(
            g.height, sub, g.width, sub, 3).mean(axis=(1, 3))
        photo = lit.reshape(g.height, sub, g.width, sub, 3).mean(axis=(1, 3))
        self.shade_share = shade.reshape(g.height, sub, g.width, sub).mean(axis=(1, 3))
        self.on_roof = flat.reshape(g.height, sub, g.width, sub).mean(axis=(1, 3)) > 0
        photo += rng.normal(0, 1.2, photo.shape)
        self.rgb = np.clip(np.rint(photo), 0, 255).astype(np.uint8)

    def surfaces(self):
        return shadows.surfaces(self.dsm, self.ground, self.dsm, RES)

    def cells(self):
        cells = photogrid.mosaic_to_lidar(self.rgb, self.grid, self.origin, self.shape, method="bilinear")
        ok = np.isfinite(cells[..., 0])
        return np.nan_to_num(cells), ok


BOXES = [(-70, 20, -50, 40, 9.0), (-30, 30, -12, 50, 6.0), (-65, -55, -40, -35, 12.0), (-20, -60, -5, -40, 5.0),
         (15, 25, 35, 45, 8.0), (50, 35, 68, 55, 6.0), (20, -55, 45, -35, 11.0), (55, -50, 70, -30, 4.5)]
SUN = (199.0, 29.0)


@pytest.fixture(scope="module")
def scene():
    extras = [(-48, 0, -43, 2.2, CAR_DARK),  # a dark car in the sun
              (-85, -20, -75, -5, COURT)]  # a dark blue-green court in the sun, on paving
    return Scene((-100, -80, 100, 80), BOXES, [SUN], extras=extras)


@pytest.fixture(scope="module")
def model(scene):
    cells, ok = scene.cells()
    return shadows.build_model(cells, ok, scene.surfaces(), scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin)


def test_the_scene_painter_puts_shade_north_north_east_of_its_boxes(scene):
    # the first box: 9 m high at (-70..-50, 20..40); its shadow reaches 16 m north-north-east
    x, y = scene.grid.local_to_px(-55.0, 48.0)
    assert scene.shade_share[int(y), int(x)] == 1.0
    x, y = scene.grid.local_to_px(-55.0, 12.0)
    assert scene.shade_share[int(y), int(x)] == 0.0
    shaded = scene.rgb[scene.shade_share == 1.0].mean(axis=0)
    assert shaded[2] > shaded[0], "shade is blue"


def test_the_sun_is_found_from_the_shadows(scene):
    cells, ok = scene.cells()
    surf = scene.surfaces()
    fit = shadows.estimate_sun(shadows.luminance(cells), shadows.open_ground(surf, ok), surf.solid, surf.ground, RES,
                               azimuths=np.arange(170.0, 231.0, 5.0), elevations=np.arange(20.0, 40.01, 0.5))
    assert abs(fit.azimuth - SUN[0]) < 1.0 and abs(fit.elevation - SUN[1]) < 1.0
    assert fit.score > 0.8 and not fit.at_edge
    # a range that does not hold the sun says so
    off = shadows.estimate_sun(shadows.luminance(cells), shadows.open_ground(surf, ok), surf.solid, surf.ground, RES,
                               azimuths=np.arange(150.0, 181.0, 5.0), elevations=np.arange(20.0, 40.01, 0.5))
    assert off.at_edge
    assert shadows.estimate_sun(shadows.luminance(cells), np.zeros_like(ok), surf.solid, surf.ground, RES,
                                azimuths=[190.0, 200.0], elevations=[25.0, 30.0]) is None


def test_the_light_is_measured_from_the_photo(model):
    for strip in model.report["strips"]:
        for kind in ("paved", "vegetation"):
            got = strip[kind]["rim_gain_rgb"]
            assert got == pytest.approx(GAIN, rel=0.08), (kind, got)
    assert model.report["solid_shade_share_of_open_ground"] > 0.03
    # the fields say the same inside the shadows
    gains = np.exp(model.fields[..., :6])
    assert np.median(gains[..., 0]) == pytest.approx(GAIN[0], rel=0.1)


def test_relighting_restores_the_sunlit_colour_and_leaves_the_rest(scene, model):
    out, mask = shadows.relight(scene.rgb, scene.grid, model)
    assert out.shape == scene.rgb.shape and out.dtype == np.uint8 and mask.shape == scene.rgb.shape[:2]
    truth = scene.truth_albedo
    ground = ~scene.on_roof
    # near a box the lattice says roof within half a cell of where the photo does: judge a metre away from roofs
    far = ~shadows._dilate(scene.on_roof, 5)
    full = (scene.shade_share == 1.0) & far
    sun = (scene.shade_share == 0.0) & far
    assert full.sum() > 20000 and sun.sum() > 200000
    # in full shade: back to the sunlit colour, channel by channel
    ratio = out[full].astype(float).mean(axis=0) / truth[full].mean(axis=0)
    assert np.all(np.abs(ratio - 1.0) < 0.06), ratio
    assert np.percentile(mask[full], 5) > 215
    before = scene.rgb[full].astype(float).mean(axis=0) / truth[full].mean(axis=0)
    assert np.all(before < 0.65)
    # in the sun, away from every shadow's edge: untouched
    clear = sun & ~shadows._dilate(scene.shade_share > 0, 4)
    changed = np.abs(out[clear].astype(int) - scene.rgb[clear].astype(int)).max(axis=1)
    assert np.mean(changed <= 2) > 0.99 and np.mean(mask[clear] == 0) > 0.97
    # roofs are never touched
    assert np.array_equal(out[scene.on_roof & ~shadows._dilate(ground, 3)], scene.rgb[scene.on_roof & ~shadows._dilate(ground, 3)])


def test_no_halo_on_the_edge_of_a_shadow(scene, model):
    out, _ = shadows.relight(scene.rgb, scene.grid, model)
    far = ~shadows._dilate(scene.on_roof, 5)
    edge = (scene.shade_share > 0.05) & (scene.shade_share < 0.95) & far
    beside = shadows._dilate(edge, 2) & far & ~edge
    assert edge.sum() > 1500
    lum_out = shadows.luminance(out)
    lum_truth = shadows.luminance(scene.truth_albedo)
    for where in (edge, beside):
        ratio = lum_out[where] / lum_truth[where]
        assert abs(np.median(ratio) - 1.0) < 0.05, np.median(ratio)
        assert np.percentile(ratio, 5) > 0.8 and np.percentile(ratio, 95) < 1.2, np.percentile(ratio, [5, 95])
    # before, the same pixels were half dark
    assert np.median(shadows.luminance(scene.rgb)[edge] / lum_truth[edge]) < 0.85


def test_dark_things_in_the_sun_stay_dark(scene, model):
    out, mask = shadows.relight(scene.rgb, scene.grid, model)
    g = scene.grid
    for e0, n0, e1, n1, color in scene.extras:
        x0, y0 = g.local_to_px(e0 + 0.6, n1 - 0.6)
        x1, y1 = g.local_to_px(e1 - 0.6, n0 + 0.6)
        box = (slice(int(y0), int(y1)), slice(int(x0), int(x1)))
        assert scene.shade_share[box].max() == 0.0, "the test object stands in the sun"
        before, after = scene.rgb[box].astype(float).mean(), out[box].astype(float).mean()
        assert after / before < 1.08, (color, before, after)
        assert mask[box].mean() < 40


def test_strength_scales_the_correction_and_bad_input_is_refused(scene, model):
    full, mask_full = shadows.relight(scene.rgb, scene.grid, model)
    half, mask_half = shadows.relight(scene.rgb, scene.grid, model, strength=0.5)
    none, mask_none = shadows.relight(scene.rgb, scene.grid, model, strength=0.0)
    assert np.array_equal(none, scene.rgb) and not mask_none.any()
    shade = (scene.shade_share == 1.0) & ~shadows._dilate(scene.on_roof, 5)
    a, b, c = (x[shade].astype(float).mean() for x in (scene.rgb, half, full))
    assert a < b < c and int(mask_half.max()) <= 128 <= int(mask_full.max())
    # a window of the photo gives the same pixels as the whole, away from its own rim (the rule looks 6 m around)
    win = scene.grid.window(100, 80, 300, 260)
    sl = win.slices_in(scene.grid)
    part, _ = shadows.relight(np.ascontiguousarray(scene.rgb[sl]), win, model)
    inner = (slice(32, -32), slice(32, -32))
    assert np.abs(part[inner].astype(int) - full[sl][inner].astype(int)).max() <= 2
    # and so do small blocks: no seams
    blocks, _ = shadows.relight(scene.rgb, scene.grid, model, block_px=160)
    assert np.abs(blocks.astype(int) - full.astype(int)).max() <= 2
    with pytest.raises(ValueError):
        shadows.relight(scene.rgb[:, :-1], scene.grid, model)
    with pytest.raises(ValueError):
        shadows.relight(scene.rgb.astype(np.float32), scene.grid, model)


def test_the_measures_say_even_after_and_uneven_before(scene, model):
    out, _ = shadows.relight(scene.rgb, scene.grid, model)
    cells, _ = scene.cells()
    after = np.nan_to_num(photogrid.mosaic_to_lidar(out, scene.grid, scene.origin, scene.shape, method="bilinear"))
    m = shadows.measure_edges(model, shadows.luminance(cells), shadows.luminance(after))
    for kind in ("paved", "vegetation"):
        e = m[kind]
        assert e["windows"] >= 20
        assert e["ratio_before"]["median"] == pytest.approx(np.dot(shadows.LUMA, GAIN), rel=0.08)
        assert abs(e["ratio_after"]["median"] - 1.0) < 0.04 and e["ratio_after"]["within_10pct"] > 0.9
        assert e["ratio_before"]["within_10pct"] < 0.05
        profile = e["profile"]
        inside = [v for d, v in zip(profile["distance_m"], profile["after"]) if d < -1 and v is not None]
        assert all(abs(v - 1.0) < 0.06 for v in inside), inside
        deepest = next(v for v in profile["before"] if v is not None)
        assert deepest < 0.6, "the shade shows in the profile before"
        step = e["edge_metre_over_rim_after"]
        assert abs(step["inside"]["median"] - 1.0) < 0.06 and abs(step["outside"]["median"] - 1.0) < 0.06


def test_lean_marks_the_ground_beside_roofs_and_water_is_left_alone(scene):
    cells, ok = scene.cells()
    kinds = scene.kinds.copy()
    kinds[150:170, 200:230] = shadows.LEAVE  # a pond
    leaning = shadows.build_model(cells, ok, scene.surfaces(), kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                                  lean=0.4)
    strict = leaning.kind >= shadows.STRICT
    assert strict.any() and (leaning.kind[150:170, 200:230] == 0).all()
    # 0.4 x a 12 m box: up to 4.8 m beside it, and not 10 m away
    e0, n1 = scene.origin
    row = int((n1 - (-45.0)) / RES)  # level with the 12 m box at e -65..-40
    assert strict[row, int((-38.0 - e0) / RES)] and not strict[row, int((-30.0 - e0) / RES)]
    assert not (leaning.kind[scene.surfaces().roof] > 0).any()


# ---------------------------------------------------------------- two strips


@pytest.fixture(scope="module")
def two_strips():
    rng = np.random.default_rng(9)
    boxes = []
    for e in range(-300, 300, 40):
        for n in range(-70, 70, 45):
            w, d = rng.integers(10, 18), rng.integers(10, 18)
            boxes.append((e + 5, n + 5, e + 5 + w, n + 5 + d, float(rng.uniform(5, 11))))
    suns = [(199.0, 28.8), (191.0, 30.3)]  # west of the seam, east of it
    return Scene((-320, -90, 320, 90), boxes, suns, seam_e=30.0, lawn_from_e=1e9, sub=2), suns


def test_each_strip_is_given_its_own_sun(two_strips):
    scene, suns = two_strips
    cells, ok = scene.cells()
    surf = scene.surfaces()
    lum = shadows.luminance(cells)
    open_ = shadows.open_ground(surf, ok)
    shades = [shadows.cast(surf.solid, az, el, RES) - surf.ground > shadows.SHADE_TOL_M for az, el in suns]
    label, sure = shadows.assign_strips(lum, open_, shades, RES)
    cols_e = scene.origin[0] + (np.arange(scene.shape[1]) + 0.5) * RES
    west, east = cols_e < 30.0 - 40.0, cols_e > 30.0 + 40.0
    assert np.mean(label[:, west] == 0) > 0.98 and np.mean(label[:, east] == 1) > 0.98
    assert sure[:, cols_e < -120].all() and not sure[:, np.abs(cols_e - 30.0) < 5].all()
    # one candidate: nothing to decide
    label1, sure1 = shadows.assign_strips(lum, open_, shades[:1], RES)
    assert not label1.any() and sure1.all()


def test_the_suns_of_two_strips_are_found_and_cast(two_strips):
    scene, suns = two_strips
    cells, ok = scene.cells()
    surf = scene.surfaces()
    found, windows = shadows.find_suns(shadows.luminance(cells), shadows.open_ground(surf, ok), surf, RES,
                                       window_m=120.0, fit_m=110.0, margin_m=40.0, coarse=1)
    assert len(found) == 2 and len(windows) >= 8
    east_sun, west_sun = found  # ordered by azimuth
    assert abs(east_sun.azimuth - 191.0) < 1.2 and abs(east_sun.elevation - 30.3) < 1.2
    assert abs(west_sun.azimuth - 199.0) < 1.2 and abs(west_sun.elevation - 28.8) < 1.2
    assert east_sun.when is None and east_sun.fit is not None
    open_ = shadows.open_ground(surf, ok)
    label, sure, shade, thick, loose = shadows.cast_shadows(surf, found, shadows.luminance(cells), open_, RES)
    cols_e = scene.origin[0] + (np.arange(scene.shape[1]) + 0.5) * RES
    assert np.mean(label[:, cols_e < -20] == 1) > 0.97 and np.mean(label[:, cols_e > 80] == 0) > 0.97
    truth = _ray_hits(*np.meshgrid(cols_e, scene.origin[1] - (np.arange(scene.shape[0]) + 0.5) * RES), scene.boxes, *suns[0])
    judged = open_ & (cols_e < -20)[None, :]
    assert np.mean(shade[judged] == truth[judged]) > 0.97
    assert (loose | ~shade).all() and (thick | ~shade).all()


def test_with_the_flight_date_the_sun_is_put_on_the_days_path():
    # the day's sun at 18:25 UTC, painted; found again and named
    when = datetime(2021, 1, 24, 18, 25, tzinfo=timezone.utc)
    az, el = shadows.sun_position(when, LON0, LAT0)
    scene = Scene((-120, -90, 120, 90), [(e, n, e + 14, n + 12, 7.0 + (e + n) % 5) for e in range(-110, 100, 34)
                                         for n in range(-80, 70, 40)], [(az, el)], lawn_from_e=1e9, sub=2)
    cells, ok = scene.cells()
    surf = scene.surfaces()
    found, _ = shadows.find_suns(shadows.luminance(cells), shadows.open_ground(surf, ok), surf, RES, day="2021-01-24",
                                 lonlat=(LON0, LAT0), window_m=120.0, fit_m=110.0, margin_m=40.0, coarse=1)
    assert len(found) == 1
    sun = found[0]
    assert abs(sun.azimuth - az) < 1.0 and abs((sun.when - when).total_seconds()) < 300
    assert sun.elevation == pytest.approx(shadows.sun_position(sun.when, LON0, LAT0)[1])
    assert abs(sun.fit.elevation - el) < 1.2


# ---------------------------------------------------------------- loose shade: trees


def _lawn_with_lines(firm_value):
    """Sunlit lawn with thin shadow lines (70 % shade) over its left part, a dark car on a drive, and a court
    that is dark all over: (rgb, kind, gain, lit, lines, alpha, out) for the pixel rule where shade may be
    (zone 1), with or without a thick canopy's word for it (firm)."""
    rng = np.random.default_rng(4)
    h, w = 220, 300
    gain = np.broadcast_to(np.asarray(GAIN, np.float32), (h, w, 3)).copy()
    lit = np.broadcast_to(np.asarray(LAWN, np.float32), (h, w, 3)).copy()
    kind = np.full((h, w), shadows.VEGETATION, np.uint8)
    rgb = lit + rng.normal(0, 2.0, (h, w, 3)).astype(np.float32)
    lines = np.zeros((h, w), np.float32)
    for c in range(20, 130, 9):
        lines[:, c:c + 2] = 0.7
    rgb *= 1.0 - lines[..., None] * (1.0 - 1.0 / gain)
    for box, color, level in (((slice(30, 80), slice(160, 200)), ASPHALT, ASPHALT),  # a drive, sunlit
                              ((slice(100, 200), slice(205, 290)), COURT, ASPHALT)):  # a court, dark all over
        rgb[box] = color
        kind[box] = shadows.PAVED
        lit[box] = level
    rgb[40:70, 170:190] = CAR_DARK  # a dark car on the drive, in the sun
    zeros, ones = np.zeros((h, w), np.float32), np.ones((h, w), np.float32)
    alpha = shadows.shade_fraction(rgb, kind, zeros, ones, ones * firm_value, gain, lit)
    out = rgb / (1.0 - alpha[..., None] * (1.0 - 1.0 / gain))
    return rgb, kind, gain, lit, lines, alpha, out


def test_a_branch_shadow_is_lifted_and_a_dark_surface_under_trees_is_not():
    truth = np.asarray(LAWN, np.float32)
    rgb, kind, gain, lit, lines, alpha, out = _lawn_with_lines(firm_value=0.0)
    on_line = lines > 0
    off_line = (lines == 0) & (np.arange(300)[None, :] < 140)
    # where only a loose shadow may fall, a half-metre line loses about half its darkness (its blue is diluted by
    # the lawn around it, and a grey thing on a lawn must not pass for shade) and the lawn between is left alone
    before = np.abs(rgb[on_line].mean(axis=0) / truth - 1.0).max()
    after = np.abs(out[on_line].mean(axis=0) / truth - 1.0).max()
    assert before > 0.35 and after < 0.6 * before
    assert alpha[off_line].mean() < 0.05 and np.abs(out[off_line].mean(axis=0) / truth - 1.0).max() < 0.03
    car = (slice(44, 66), slice(173, 187))
    assert out[car].mean() / rgb[car].mean() < 1.05, "a dark car in the sun stays dark"
    court = (slice(125, 175), slice(235, 265))  # the middle of the court, 6 m from any sunlit ground
    assert out[court].mean() / rgb[court].mean() < 1.05, "a court that is dark all over stays dark"
    # with a thick canopy's word that shade is there, the lines go altogether
    rgb, kind, gain, lit, lines, alpha, out = _lawn_with_lines(firm_value=1.0)
    assert alpha[on_line].mean() == pytest.approx(0.7, abs=0.08)
    assert np.abs(out[on_line].mean(axis=0) / truth - 1.0).max() < 0.05
    assert np.abs(out[off_line].mean(axis=0) / truth - 1.0).max() < 0.03
    # (there a black car that is in fact sunlit is lifted by the little blue it shows: a quarter, not the 2.1 of shade)
    assert out[car].mean() / rgb[car].mean() < 1.3
    # where no shade may be at all, nothing happens; and ground of no kind is never touched
    zeros, ones = np.zeros(kind.shape, np.float32), np.ones(kind.shape, np.float32)
    assert not shadows.shade_fraction(rgb, kind, zeros, zeros, zeros, gain, lit).any()
    assert not shadows.shade_fraction(rgb, np.zeros_like(kind), ones, ones, ones, gain, lit).any()


def test_inside_a_solid_shadow_the_geometry_holds_unless_the_photo_shows_sun():
    h, w = 60, 60
    gain = np.broadcast_to(np.asarray(GAIN, np.float32), (h, w, 3)).copy()
    lit = np.broadcast_to(np.asarray(ASPHALT, np.float32), (h, w, 3)).copy()
    kind = np.full((h, w), shadows.PAVED, np.uint8)
    ones = np.ones((h, w), np.float32)
    rgb = lit / gain
    rgb[10:20, 10:20] = np.asarray((250, 250, 250), np.float32) / np.asarray(GAIN, np.float32)  # white paint in the shade
    rgb[30:40, 10:20] = np.asarray((150, 80, 60), np.float32) / 2.1  # brick in a shade that is not blue
    rgb[30:40, 30:40] = ASPHALT  # sunlit paving where a building that has gone would throw shade
    alpha = shadows.shade_fraction(rgb, kind, ones, ones, ones, gain, lit)
    assert alpha[5, 5] > 0.97 and alpha[35, 15] > 0.9
    assert alpha[35, 35] < 0.05
    # the paint is relit, as far as the cap on brightness lets it
    out = rgb / (1.0 - alpha[..., None] * (1.0 - 1.0 / gain))
    assert 0.85 < alpha[15, 15] <= 1.0
    assert shadows.luminance(out[15, 15]) <= shadows.RELIT_CAP * shadows.luminance(lit[15, 15]) * 1.03
    glare = rgb.copy()
    glare[10:20, 10:20] = 250.0  # something in the shadow's place that is as light as sunlit white: left alone
    assert shadows.shade_fraction(glare, kind, ones, ones, ones, gain, lit)[15, 15] < 0.05
    # beside a roof the cast outline is not trusted: there the pixel must be dark and blue
    strict = kind | shadows.STRICT
    alpha = shadows.shade_fraction(rgb, strict, ones, ones, ones, gain, lit)
    assert alpha[5, 5] > 0.9 and alpha[35, 35] < 0.05


# ---------------------------------------------------------------- a thick canopy's shade on ground without vegetation

# A wood 11 m high along the south of the scene: crowns the pulse gets through (no roof, no dense canopy), whose
# shade the photo shows 20 m deep on the ground north of it. Four houses in the north give the light its rims.
WOOD = (-80.0, -44.0, 60.0, -32.0, 11.0)
WOOD_HOUSES = [(-70.0, 20.0, -50.0, 40.0, 9.0), (-30.0, 30.0, -12.0, 50.0, 6.0), (15.0, 25.0, 35.0, 45.0, 8.0),
               (50.0, 35.0, 68.0, 55.0, 6.0)]
WOOD_PATCH = (-30.0, -29.0, -14.0, -17.0)  # 16 m x 12 m, wholly in the wood's shade
WOOD_COURT = (10.0, -28.0, 22.0, -18.0)  # as wholly in it
WOOD_ROAD = (-100.0, 62.0, 100.0, 72.0)  # paving in the sun, 90 m away
WOOD_LAWN = (36.0, -30.0, 56.0, -4.0)  # half in the shade, half in the sun
GRAVEL = (140, 141, 136)  # as neutral as paving, a little lighter: what Media's ground without a signal looks like in the sun
WOOD_ROW = (-80.0, -33.0, 60.0, -32.0, 11.0)  # one row of trees along the wood's north edge, a metre wide: no thick canopy


def _box_cells(scene, box):
    """The lattice cells of the local box (e0, n0, e1, n1, ...) as (rows, cols) slices."""
    e0, n1 = scene.origin
    return (slice(int(round((n1 - box[3]) / RES)), int(round((n1 - box[1]) / RES))),
            slice(int(round((box[0] - e0) / RES)), int(round((box[2] - e0) / RES))))


def _wood_scene(ground="lawn", patch=ASPHALT, wood=WOOD, at=WOOD_PATCH, darker=None):
    """(scene, plans, band): the wood, the houses and the road, on a lawn (ground="lawn": the patch and the court
    are paving in the land cover too) or on paving all over (ground="paving": the patch is what the land cover
    calls lawn, and WOOD_LAWN is a real lawn). The band reads 0.30 on lawn and under the bare crowns, 0.03 on
    paving, roofs and the patch, 0.26 on the court (Media's courts and ponds read 0.2 to 0.3). `wood`: the box
    of the trees, WOOD_ROW for a single row of them; `at`: the patch's box; `darker`: Scene's (how many times
    darker than GAIN the shade is at a place)."""
    extras = [at + (patch,), WOOD_COURT + (COURT,)]
    extras += [WOOD_ROAD + (ASPHALT,)] if ground == "lawn" else [WOOD_LAWN + (LAWN,)]
    scene = Scene((-100, -80, 100, 80), [wood] + WOOD_HOUSES, [SUN], lawn_from_e=-1000.0 if ground == "lawn" else 1000.0,
                  extras=extras, roofs={0: {"color": (52, 60, 44)}}, darker=darker)
    scene.ground[_box_cells(scene, wood)] = GROUND_Z  # bare crowns: the pulse reaches the ground between the branches
    band = np.full(scene.shape, 0.30 if ground == "lawn" else 0.03, np.float32)
    if ground == "lawn":
        for box in (at, WOOD_COURT, WOOD_ROAD):
            scene.kinds[_box_cells(scene, box)] = shadows.PAVED
        band[_box_cells(scene, WOOD_ROAD)] = 0.03
    else:
        for box in (at, WOOD_LAWN):
            scene.kinds[_box_cells(scene, box)] = shadows.VEGETATION
        band[_box_cells(scene, WOOD_LAWN)] = 0.30
        band[_box_cells(scene, wood)] = 0.30
    band[_box_cells(scene, at)] = 0.03
    band[_box_cells(scene, WOOD_COURT)] = 0.26
    for house in WOOD_HOUSES:
        band[_box_cells(scene, house)] = 0.03
    plans = _plans(scene, [(0.0, 0.0, 0.0, 0.0, 0.0)] + WOOD_HOUSES)
    return scene, plans, band


def _wood_relit(scene, plans, band, **kwargs):
    """(model, relit, mask) of the wood scene as the scene build calls the step: plans, roofs relit, the band."""
    cells, ok = scene.cells()
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    assert not surf.roof[_box_cells(scene, WOOD)].any() and not surf.dense.any(), "the wood is neither roof nor dense canopy"
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                                roofs=plans, relight_roofs=True, **({"ndvi": band} if band is not None else {}), **kwargs)
    relit, mask = shadows.relight(scene.rgb, scene.grid, model)
    return model, relit, mask


def _over_truth(scene, image, box, margin=1.5):
    """Mean luminance of `image` over the scene's shadow-free truth, inside the box, `margin` from its edges."""
    on = _on_box(scene, tuple(box) + (0.0,), margin)
    return float(shadows.luminance(image[on]).mean() / shadows.luminance(scene.truth_albedo[on]).mean())


def test_paving_in_a_thick_canopys_shade_is_relit_where_the_band_shows_no_vegetation():
    # A paved drive wholly in a wood's shade, on a lawn. The wood is no roof: its shade is certain but has no
    # outline, and counts where the photo confirms it, kind by kind: ground in it darker than sunlit ground of
    # the same kind in the same 16 m window, or a chain of windows from one that is (THICK_*). The lawn has
    # both and is relit; the drive has no sunlit paving within reach, and stayed dark with a lawn's outline
    # (Media, frame_09_03 (260,434): relit at bd42b21 through one window 24 m away whose shade measured
    # exactly THICK_CONFIRM, lost when the strip's sun moved by 0.15 degrees). The band says what the kinds
    # cannot: ground without a vegetation signal is no dark lawn, court or pond, so its darkness against the
    # strip's sunlit paving is the confirmation
    scene, plans, band = _wood_scene()
    assert (scene.shade_share[_on_box(scene, WOOD_PATCH + (0.0,), 0.5)] == 1.0).all(), "the drive lies wholly in the shade"
    model, relit, mask = _wood_relit(scene, plans, band)
    patch = _on_box(scene, WOOD_PATCH + (0.0,), 1.5)
    assert _over_truth(scene, scene.rgb, WOOD_PATCH) < 0.5
    assert abs(_over_truth(scene, relit, WOOD_PATCH) - 1.0) < 0.08, _over_truth(scene, relit, WOOD_PATCH)
    ratio = relit[patch].astype(float).mean(axis=0) / scene.truth_albedo[patch].mean(axis=0)
    assert np.all(np.abs(ratio - 1.0) < 0.08), ratio  # channel by channel: no cast
    assert np.percentile(mask[patch], 10) > 200
    assert model.report["ground_without_vegetation"]["cells_in_cast_shade_confirmed_by_their_darkness"] >= 600
    # the court beside it shows a signal (as Media's courts, ponds and pool covers do): dark all over, left
    court = _on_box(scene, WOOD_COURT + (0.0,), 1.5)
    assert relit[court].mean() / scene.rgb[court].mean() < 1.05 and mask[court].mean() < 20
    # the lawn in the same shade is relit as it was, by its own sunlit ground
    lawn = (scene.shade_share == 1.0) & ~shadows._dilate(scene.on_roof, 12)
    for box in (WOOD_PATCH, WOOD_COURT):
        lawn &= ~_on_box(scene, box + (0.0,), -2.0)
    assert abs(float(shadows.luminance(relit[lawn]).mean() / shadows.luminance(scene.truth_albedo[lawn]).mean()) - 1.0) < 0.05
    # without the band the drive is left as before; and with it, a drive that shows vegetation is left too
    for other in (None, np.where(band < 0.1, np.float32(0.30), band)):
        _, as_it_was, untouched = _wood_relit(scene, plans, other)
        assert _over_truth(scene, as_it_was, WOOD_PATCH) < 0.55 and untouched[patch].mean() < 20
    # the rule is the scene build's: the band without the plans (roofs=) decides nothing, as before
    cells, ok = scene.cells()
    sun = [shadows.Sun(*SUN, None, None)]
    plain = shadows.build_model(cells, ok, scene.surfaces(), scene.kinds, sun, RES, scene.origin)
    alone = shadows.build_model(cells, ok, scene.surfaces(), scene.kinds, sun, RES, scene.origin, ndvi=band)
    assert "ground_without_vegetation" not in alone.report and np.array_equal(alone.kind, plain.kind)
    assert np.array_equal(alone.firm, plain.firm) and np.array_equal(alone.fields, plain.fields)
    # the threshold: 0.09 is no vegetation, 0.11 is
    for value, lifted in ((0.09, True), (0.11, False)):
        near = band.copy()
        near[_box_cells(scene, WOOD_PATCH)] = value
        _, got, _ = _wood_relit(scene, plans, near)
        assert (_over_truth(scene, got, WOOD_PATCH) > 0.9) == lifted, (value, _over_truth(scene, got, WOOD_PATCH))
    # In deep shade the band reads high on bare ground too (0.17 to 0.26 on the bed of Media's railway). The
    # darkness is read on the cells without a signal; what it confirms is the shade of the window, for all the
    # paving in it: a part of the drive that reads 0.2 is relit with the rest (cell by cell it stayed, in dashes)
    spot = (-25.0, -26.0, -21.0, -22.0)
    high = band.copy()
    high[_box_cells(scene, spot)] = 0.2
    _, got, lifted = _wood_relit(scene, plans, high)
    on = _on_box(scene, spot + (0.0,), 0.5)
    assert abs(_over_truth(scene, got, spot, 0.5) - 1.0) < 0.08 and lifted[on].min() > 200, _over_truth(scene, got, spot, 0.5)
    assert got[court].mean() / scene.rgb[court].mean() < 1.05, "the court, a window away, is still left"
    # The shade so believed takes part in the level of the paving's shade, as a thick canopy's confirmed shade
    # does: a drive whose shade is 1.3 times deeper than the strip's rim gain says (a narrow yard) comes out near
    # its colour all the same (by the rim gain alone it would end at 1 / 1.3 of it)
    e0, n0, e1, n1 = WOOD_PATCH
    deep, plans, band = _wood_scene(darker=lambda e, n: np.where((e > e0) & (e < e1) & (n > n0) & (n < n1), 1.3, 1.0))
    _, got, _ = _wood_relit(deep, plans, band)
    assert 0.88 < _over_truth(deep, got, WOOD_PATCH) < 1.02, _over_truth(deep, got, WOOD_PATCH)


def test_a_shade_too_light_to_tell_from_dark_paving_is_not_confirmed_by_the_band():
    # Under bare crowns the shade is a lace: the ground in it is a third darker, not twice. Dark paving in the
    # sun is a third darker than a strip's paving too (SUNLIT_DARKER), so that much says nothing: the drive must
    # be BARE_SHADE_DARK under the strip's sunlit paving (shade is 0.7 to 0.95 under it in Media's strips)
    scene, plans, band = _wood_scene()
    patch = _on_box(scene, WOOD_PATCH + (0.0,), -0.5)
    light = scene.rgb.astype(np.float32)
    gain = np.asarray(GAIN, np.float32)
    for share, lifted in ((0.45, False), (0.8, True)):  # the drive in 45 % shade (0.33 darker) and in 80 % (0.61)
        photo = light.copy()
        photo[patch] *= (1.0 - share * (1.0 - 1.0 / gain)) / (1.0 / gain)
        scene.rgb = np.clip(np.rint(photo), 0, 255).astype(np.uint8)
        model, relit, mask = _wood_relit(scene, plans, band)
        inner = _on_box(scene, WOOD_PATCH + (0.0,), 1.5)
        confirmed = model.firm[_box_cells(scene, WOOD_PATCH)].mean() > 128
        assert confirmed == lifted, (share, model.firm[_box_cells(scene, WOOD_PATCH)].mean())
        assert (mask[inner].mean() > 100) == lifted, (share, mask[inner].mean())
    # ... but a window that holds sunlit paving beside the lace still confirms it, as before the band was read
    # (THICK_CONFIRM: a quarter darker than the sunlit paving of the same window): the band takes no word away.
    # The same drive reaching 8 m into the sun, its shaded part in 55 % shade (0.34 darker)
    reaching = (-30.0, -29.0, -14.0, -4.0)
    scene, plans, band = _wood_scene(at=reaching)
    photo = scene.rgb.astype(np.float32)
    lace = _on_box(scene, reaching + (0.0,), -0.5) & (scene.shade_share == 1.0)
    photo[lace] *= (1.0 - 0.55 * (1.0 - 1.0 / gain)) / (1.0 / gain)
    scene.rgb = np.clip(np.rint(photo), 0, 255).astype(np.uint8)
    with_band, _, _ = _wood_relit(scene, plans, band)
    without, _, _ = _wood_relit(scene, plans, None)
    drive = _box_cells(scene, WOOD_PATCH)  # (its part in the shade)
    assert without.firm[drive].mean() > 200, "confirmed by the window's own sunlit paving"
    assert np.array_equal(with_band.firm[drive], without.firm[drive])
    assert with_band.report["ground_without_vegetation"]["cells_in_cast_shade_confirmed_by_their_darkness"] == 0


def test_a_looser_shadow_on_ground_without_vegetation_is_believed_by_its_darkness_under_open_sky():
    # One row of trees is no thick canopy (THICK_COVER of the cells round a cell must stand): its shadow is a
    # looser one, which only says where shade may be, and the photo's pixel rule believes a dark pixel in it
    # where sunlit ground of its kind shows through nearby. A drive wholly in that shadow has none, and stayed
    # dark (Media: the car parks and drives under street trees, 835,575 cells of ground without a signal in
    # cast shade). Where the band shows no vegetation and the ground is as dark as shade against the strip's
    # sunlit paving, the looser shadow is believed like a thick canopy's
    scene, plans, band = _wood_scene(wood=WOOD_ROW)
    cells, ok = scene.cells()
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    _, _, shade, thick, loose = shadows.cast_shadows(surf, [shadows.Sun(*SUN, None, None)], shadows.luminance(cells), ok, RES)
    drive = _box_cells(scene, WOOD_PATCH)
    assert loose[drive].all() and not thick[drive].any() and not shade[drive].any(), "a looser shadow, and nothing more"
    assert (scene.shade_share[_on_box(scene, WOOD_PATCH + (0.0,), 0.5)] == 1.0).all()
    model, relit, mask = _wood_relit(scene, plans, band)
    patch = _on_box(scene, WOOD_PATCH + (0.0,), 1.5)
    assert _over_truth(scene, scene.rgb, WOOD_PATCH) < 0.5
    assert abs(_over_truth(scene, relit, WOOD_PATCH) - 1.0) < 0.08, _over_truth(scene, relit, WOOD_PATCH)
    assert np.percentile(mask[patch], 10) > 200
    assert model.report["ground_without_vegetation"]["cells_in_cast_shade_confirmed_by_their_darkness"] >= 600
    # the court in the same shadow shows a signal, and is left; so is the drive without the band
    court = _on_box(scene, WOOD_COURT + (0.0,), 1.5)
    assert relit[court].mean() / scene.rgb[court].mean() < 1.05 and mask[court].mean() < 20
    _, as_it_was, untouched = _wood_relit(scene, plans, None)
    assert _over_truth(scene, as_it_was, WOOD_PATCH) < 0.55 and untouched[patch].mean() < 20
    # only under open sky: a paved yard under the crowns of the wood themselves is as dark as shade in the photo
    # (it shows the crowns), lies under every looser shadow there is, and is believed by nothing
    scene, plans, band = _wood_scene()
    yard = (-60.0, -42.0, -40.0, -34.0)  # 2 m inside the wood on both sides: closed canopy (CANOPY_CLOSED)
    scene.kinds[_box_cells(scene, yard)] = shadows.PAVED
    band[_box_cells(scene, yard)] = 0.03
    model, relit, mask = _wood_relit(scene, plans, band)
    under = _on_box(scene, yard + (0.0,), 1.0)
    assert (model.kind[_box_cells(scene, yard)] == shadows.PAVED).all()
    assert mask[under].max() == 0 and np.array_equal(relit[under], scene.rgb[under])
    band[_box_cells(scene, yard)] = 0.30  # ... and its darkness is in no window's count: the same with a yard that shows a signal
    other, _, _ = _wood_relit(scene, plans, band)
    assert (model.report["ground_without_vegetation"]["cells_in_cast_shade"]
            == other.report["ground_without_vegetation"]["cells_in_cast_shade"] > 0)


def test_ground_the_land_cover_calls_lawn_is_judged_as_paving_where_the_band_shows_no_vegetation():
    # A gravel yard that the land cover calls lawn, wholly in the wood's shade, among paving. As a lawn
    # it is asked whether lawn in that shade is darker than sunlit lawn: there is none near it, and it stayed
    # dark in relit paving (Media, frame_03_03 (19,989): a lot under trees at 43/44/46, which the lawn step no
    # longer paints green because the band shows no vegetation there). The band says so to this step too:
    # ground without a signal is judged as paving, whatever the land cover calls it
    scene, plans, band = _wood_scene(ground="paving", patch=GRAVEL)
    yard = _box_cells(scene, WOOD_PATCH)
    assert (scene.kinds[yard] == shadows.VEGETATION).all()
    model, relit, mask = _wood_relit(scene, plans, band)
    assert (model.kind[yard] == shadows.PAVED).all()
    said = model.report["ground_without_vegetation"]
    assert said["cells_the_land_cover_calls_vegetation"] == model.kind[yard].size
    assert _over_truth(scene, scene.rgb, WOOD_PATCH) < 0.5
    # ... and so it comes out at the level of the sunlit paving around it, as shaded paving does: the gravel,
    # a seventh lighter than the asphalt it is judged against, ends an eighth under its own colour
    patch = _on_box(scene, WOOD_PATCH + (0.0,), 1.5)
    level = float(shadows.luminance(relit[patch]).mean() / shadows.luminance(np.asarray(ASPHALT, np.float32)))
    assert abs(level - 1.0) < 0.06, level
    assert 0.82 < _over_truth(scene, relit, WOOD_PATCH) < 1.02, _over_truth(scene, relit, WOOD_PATCH)
    assert np.percentile(mask[patch], 10) > 180
    # a lawn that the band shows green changes by nothing: relit as with a band that calls the yard a lawn too
    green = band.copy()
    green[yard] = 0.30
    as_lawn, relit_as_lawn, _ = _wood_relit(scene, plans, green)
    assert (as_lawn.kind[yard] == shadows.VEGETATION).all() and _over_truth(scene, relit_as_lawn, WOOD_PATCH) < 0.6
    lawn = _on_box(scene, WOOD_LAWN + (0.0,), 0.5)
    shaded = lawn & (scene.shade_share == 1.0)
    assert shaded.sum() > 5000 and abs(_over_truth(scene, relit, WOOD_LAWN, 0.5) - 1.0) < 0.06
    assert np.array_equal(relit[lawn], relit_as_lawn[lawn])
    assert np.array_equal(model.fields[..., 3:6], as_lawn.fields[..., 3:6]), "the lawns' gain is measured as before"
    assert np.array_equal(model.fields[..., 9:12], as_lawn.fields[..., 9:12])
    # ... and as before too where the yard is as dark as a lawn (cinders): its shade, believed by its darkness,
    # is the paving's to measure and not the lawns' (in the rule's first form it entered the level of the lawns'
    # shade, and their gain moved on 126,723 of Media's field cells, by up to 1.22 times: R-shadows3-02)
    cinders, c_plans, c_band = _wood_scene(ground="paving", patch=(100, 101, 97))
    c_green = c_band.copy()
    c_green[yard] = 0.30
    dark, _, _ = _wood_relit(cinders, c_plans, c_band)
    dark_as_lawn, _, _ = _wood_relit(cinders, c_plans, c_green)
    assert (dark.kind[yard] == shadows.PAVED).all() and dark.firm[yard].mean() > 200, "the cinders' shade is believed"
    assert np.array_equal(dark.fields[..., 3:6], dark_as_lawn.fields[..., 3:6]), "the lawns' gain is measured as before"
    # ... nor do cinders under a LOOSER shadow enter it where the lawn's thick shade is confirmed in the windows
    # around (the thick shade of the land cover's kinds is taken before the new rule adds what it believes;
    # taken after, the lawns' gain moved on 30,179 of Media's field cells): a lawn, a row of trees just north of
    # the wood's shade, and cinders in the row's shadow, 4 m from the wood's
    row, spot = (-40.0, -11.0, 0.0, -10.0, 11.0), (-30.0, -8.0, -14.0, 0.0)
    two = Scene((-100, -80, 100, 80), [WOOD, row] + WOOD_HOUSES, [SUN], lawn_from_e=-1000.0,
                extras=[spot + ((100, 101, 97),), WOOD_ROAD + (ASPHALT,)], roofs={i: {"color": (52, 60, 44)} for i in (0, 1)})
    for box in (WOOD, row):
        two.ground[_box_cells(two, box)] = GROUND_Z
    two.kinds[_box_cells(two, WOOD_ROAD)] = shadows.PAVED
    two_band = np.full(two.shape, 0.30, np.float32)
    for box in [WOOD_ROAD, spot] + WOOD_HOUSES:
        two_band[_box_cells(two, box)] = 0.03
    two_green = two_band.copy()
    two_green[_box_cells(two, spot)] = 0.30
    two_plans = _plans(two, [(0.0, 0.0, 0.0, 0.0, 0.0)] * 2 + WOOD_HOUSES)
    cells, ok = two.cells()
    surf = shadows.surfaces(two.dsm, two.ground, two.dsm, RES, drawn=two_plans)
    sun = [shadows.Sun(*SUN, None, None)]
    looser, looser_as_lawn = (shadows.build_model(cells, ok, surf, two.kinds, sun, RES, two.origin, roofs=two_plans,
                                                  relight_roofs=True, ndvi=b) for b in (two_band, two_green))
    assert looser.firm[_box_cells(two, spot)].mean() > 150 and looser_as_lawn.firm[_box_cells(two, spot)].max() == 0
    assert np.array_equal(looser.fields[..., 3:6], looser_as_lawn.fields[..., 3:6]), "the lawns' gain is measured as before"
    # the light is measured on the land cover's kinds, as before: the same rim gains with and without the yard
    assert model.report["strips"] == as_lawn.report["strips"]
    # ... and a lawn's shade is confirmed on the land cover's kinds, as before: where the grass is worn off in
    # the sun (no signal there: judged as paving), the shaded lawn beside it still has that ground to be
    # darker than, and is relit as it was
    worn = band.copy()
    e0, n0, e1, n1 = WOOD_LAWN
    sunny_half = (e0, -14.0, e1, n1)  # from just inside the shadow's end northward: no sunlit lawn is left
    worn[_box_cells(scene, sunny_half)] = 0.03
    with_worn, relit_worn, _ = _wood_relit(scene, plans, worn)
    assert (with_worn.kind[_box_cells(scene, sunny_half)][2:-2, 2:-2] == shadows.PAVED).all()
    deep = _on_box(scene, (e0, n0, e1, -17.0, 0.0), 1.5)  # the shaded lawn, 4 m and more from the worn ground
    assert (scene.shade_share[deep] == 1.0).all()
    ratio = float(shadows.luminance(relit_worn[deep]).mean() / shadows.luminance(scene.truth_albedo[deep]).mean())
    assert abs(ratio - 1.0) < 0.06, ratio


def test_beside_a_roof_the_band_shows_the_roof_that_leaned_there_and_decides_nothing():
    # The band is not true-ortho corrected: the roof's picture lies beside the roof in it, up to BAND_LEAN
    # times its height, on ground the true-ortho step made up from the lawn around. A strip of lawn without a
    # signal that lies within that reach is the roof in the band, not bare ground (144,074 of Media's 559,526
    # such cells lie on made-up ground); a piece that reaches beyond it by half is ground
    scene, plans, band = _wood_scene()
    e0, n1 = scene.origin
    b0, c0, b1, c1, height = WOOD_HOUSES[0]  # 9 m high: its picture may lie 4 m beside it
    strip = (b1, c0, b1 + 3.0, c1)  # 3 m of lawn east of it, where the band shows the roof
    lot = (b0 - 14.0, c0, b0, c1)  # a car park the land cover calls lawn, from the west wall 14 m out
    for box in (strip, lot):
        band[_box_cells(scene, box)] = 0.03
    cells, ok = scene.cells()
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                                roofs=plans, relight_roofs=True, ndvi=band)
    inner = (slice(_box_cells(scene, strip)[0].start + 2, _box_cells(scene, strip)[0].stop - 2), _box_cells(scene, strip)[1])
    assert (model.kind[inner] == shadows.VEGETATION).all(), "the strip within the roof's reach stays what the land cover says"
    rows, cols = _box_cells(scene, lot)
    inside = (slice(rows.start + 1, rows.stop - 1), slice(cols.start + 1, cols.stop))  # (its outer cells mix with the lawn's)
    assert (model.kind[inside] == shadows.PAVED).all(), "the car park is paving up to the wall"
    assert shadows.BAND_LEAN * height > 3.0 and shadows.BAND_LEAN * height < 14.0 * shadows.BARE_BEYOND
    # a speck is no ground to judge: a piece under BARE_MIN_M2 is left
    speck = band.copy()
    r, c = int((n1 + 60.0) / RES), int((40.0 - e0) / RES)  # lawn in the sun, far from every roof
    speck[r:r + 5, c:c + 5] = 0.03  # 5 x 5 cells: the 3 x 3 mean is under BARE_NDVI on the 9 inner ones, 2.25 m2
    small = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                                roofs=plans, relight_roofs=True, ndvi=speck)
    assert (small.kind[r:r + 5, c:c + 5] == shadows.VEGETATION).all()
    speck[r:r + 6, c:c + 6] = 0.03  # 6 x 6 cells: 16 inner ones, 4 m2
    larger = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                                 roofs=plans, relight_roofs=True, ndvi=speck)
    assert (larger.kind[r + 1:r + 5, c + 1:c + 5] == shadows.PAVED).all()
    assert (larger.kind[r, c:c + 6] == shadows.VEGETATION).all(), "its rim, where the mean is mixed, stays lawn"
    assert 9 * RES * RES < shadows.BARE_MIN_M2 <= 16 * RES * RES
    # The scene build knows where the band shows a roof: the ground its true-ortho step made up (made_up=). With
    # that raster the rule comes up to every wall: a yard 3 m wide against the west wall, wholly within the
    # roof's reach, is ground; the strip east of the house, which is made up, stays what the land cover says
    yard = (b0 - 3.0, c0, b0, c1)
    wall = band.copy()
    wall[_box_cells(scene, lot)] = 0.30
    wall[_box_cells(scene, yard)] = 0.03
    made = np.zeros(scene.shape, dtype=bool)
    made[_box_cells(scene, strip)] = True
    sun = [shadows.Sun(*SUN, None, None)]
    by_reach = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True, ndvi=wall)
    by_mask = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True, ndvi=wall,
                                  made_up=made)
    rows, cols = _box_cells(scene, yard)
    inside = (slice(rows.start + 1, rows.stop - 1), slice(cols.start + 1, cols.stop))
    assert (by_reach.kind[inside] == shadows.VEGETATION).all(), "within the roof's reach: left, without the mask"
    assert (by_mask.kind[inside] == shadows.PAVED).all(), "with the mask: ground up to the wall"
    assert (by_mask.kind[inner] == shadows.VEGETATION).all(), "made-up ground shows the roof in the band"
    counted = by_mask.report["ground_without_vegetation"]
    assert counted["cells_the_land_cover_calls_vegetation"] >= by_mask.kind[inside].size
    assert counted["vegetation_cells_without_a_signal_left_as_they_are"] >= made[_box_cells(scene, strip)].sum() // 2
    with pytest.raises(ValueError, match="made_up"):
        shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True, ndvi=wall,
                            made_up=made[:-1])
    # on a photo whose roofs lean (lean over 0) the car park's cells beside the wall keep the flag that says so
    leaning = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, ndvi=band, lean=0.45)
    rows, cols = _box_cells(scene, lot)
    assert (leaning.kind[rows.start + 1:rows.stop - 1, cols.stop - 4:cols.stop] == shadows.PAVED | shadows.STRICT).all()


def test_a_piece_the_land_cover_calls_lawn_keeps_the_lawns_word_for_its_shade():
    # A patch of asphalt in a lawn, which the land cover calls lawn, under the lace of a row of bare trees:
    # 45 % of its light is gone, too little to be told from dark paving by its darkness (BARE_SHADE_DARK).
    # As a lawn it was read against the lawn's colour and came out a cream patch, a fifth too light and
    # yellow (Media: frame_03_03 (815,781), a car park at 171/175/152 beside asphalt at 128/135/133). Judged
    # as paving it has no sunlit ground of its kind within reach to vouch for its shade, and the lace would
    # stay; so the lawn around it vouches as before (the sunlit lawn beyond the shadow's edge, within
    # LIT_RADIUS_M), and the patch is lifted by its darkness against paving
    at = (-30.0, -20.0, -14.0, -13.0)  # the shadow ends at north -12.5: sunlit lawn within 6 m of the patch
    scene, plans, band = _wood_scene(wood=WOOD_ROW, at=at)
    scene.kinds[_box_cells(scene, at)] = shadows.VEGETATION
    assert (scene.shade_share[_on_box(scene, at + (0.0,), 0.5)] == 1.0).all()
    gain = np.asarray(GAIN, np.float32)
    photo = scene.rgb.astype(np.float32)
    photo[_on_box(scene, at + (0.0,), -0.5)] *= (1.0 - 0.45 * (1.0 - 1.0 / gain)) / (1.0 / gain)
    scene.rgb = np.clip(np.rint(photo), 0, 255).astype(np.uint8)
    model, relit, mask = _wood_relit(scene, plans, band)
    inner = _on_box(scene, at + (0.0,), 1.5)
    was = scene.rgb[inner].astype(float).mean(axis=0) / scene.truth_albedo[inner].mean(axis=0)
    now = relit[inner].astype(float).mean(axis=0) / scene.truth_albedo[inner].mean(axis=0)
    assert np.all(was < 0.85), was
    assert np.all(now > 0.86) and np.all(now < 1.02), now  # (as a lawn: 1.24, 1.20, 1.13; without the lawn's word: as it was)
    assert now[0] / now[2] < 1.02, "no yellow cast"
    said = model.report["ground_without_vegetation"]
    assert said["vegetation_cells_without_a_signal_vouched_for_by_the_lawn_around"] >= 300
    assert said["cells_in_cast_shade_confirmed_by_their_darkness"] == 0, "the lace is not as dark as shade"
    # the lawn's word reaches no further than shade may be: a like patch in the sun is left as it is
    sunny = (-30.0, 0.0, -14.0, 7.0)
    scene, plans, band = _wood_scene(wood=WOOD_ROW, at=sunny)
    scene.kinds[_box_cells(scene, sunny)] = shadows.VEGETATION
    model, relit, mask = _wood_relit(scene, plans, band)
    out = _on_box(scene, sunny + (0.0,), 1.5)
    assert (model.kind[_box_cells(scene, sunny)][2:-2, 2:-2] == shadows.PAVED).all()
    assert mask[out].max() == 0 and np.array_equal(relit[out], scene.rgb[out])
    assert (model.firm <= model.zone).all(), "the geometry's word is never louder than where shade may be"


def test_where_ground_is_judged_as_paving_the_light_is_still_measured_on_the_land_covers_kinds():
    # A slab of gravel that the land cover calls lawn lies across a house's shadow: in its core, on its rim
    # and in the sun beyond. If the light were measured on the new kinds, the slab would move the lawns' rim
    # gain and the level of the lawns' shade, and with them every lawn of the strip that the band shows green.
    # It is measured on the land cover's kinds, as before, and so is the sunlit colour of the paving, which the
    # slab is read against; only the level of the paving's shade takes the slab in: its shade is the paving's to lift
    b0, c0, b1, c1, height = WOOD_HOUSES[1]
    slab = (b0 + 6.0, c1, b1 + 2.0, c1 + 12.0)  # 14 m x 12 m north of the wall: three quarters beyond the roof's reach
    scene, plans, band = _wood_scene(patch=GRAVEL, at=slab)
    scene.kinds[_box_cells(scene, slab)] = shadows.VEGETATION
    inner = (slice(_box_cells(scene, slab)[0].start + 2, _box_cells(scene, slab)[0].stop - 2),
             slice(_box_cells(scene, slab)[1].start + 2, _box_cells(scene, slab)[1].stop - 2))
    shaded = scene.shade_share[_on_box(scene, slab + (0.0,), 0.5)]
    assert (shaded == 1.0).mean() > 0.3 and (shaded == 0.0).mean() > 0.05, "the shadow's outline crosses the slab"
    cells, ok = scene.cells()
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    sun = [shadows.Sun(*SUN, None, None)]
    green = band.copy()
    green[_box_cells(scene, slab)] = 0.30
    as_paving = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True, ndvi=band)
    as_lawn = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True, ndvi=green)
    assert (as_paving.kind[inner] & 3 == shadows.PAVED).all() and (as_lawn.kind[inner] & 3 == shadows.VEGETATION).all()
    assert as_paving.report["strips"] == as_lawn.report["strips"], "the rim gains, the sunlit and the shade levels of each kind"
    for band_of in (shadows.FIELD_GAIN, shadows.FIELD_LIT):
        lawns = slice(band_of[shadows.VEGETATION], band_of[shadows.VEGETATION] + 3)
        assert np.array_equal(as_paving.fields[..., lawns], as_lawn.fields[..., lawns]), "the lawns' fields"
    lit = slice(shadows.FIELD_LIT[shadows.PAVED], shadows.FIELD_LIT[shadows.PAVED] + 3)
    assert np.array_equal(as_paving.fields[..., lit], as_lawn.fields[..., lit]), "the paving's sunlit colour"
    level = slice(shadows.FIELD_GAIN[shadows.PAVED], shadows.FIELD_GAIN[shadows.PAVED] + 3)
    assert not np.array_equal(as_paving.fields[..., level], as_lawn.fields[..., level]), "the paving's shade takes the slab in"


TAN =(172, 160, 134)  # bare ground of another colour than paving: the infield of Media's ball field in the sun


def test_sunlit_paving_beside_bare_ground_of_another_colour_is_read_against_the_pavings_own_colour():
    # Ground judged as paving is READ against the paving's sunlit colour; it is no part of that colour. Paving
    # all over, and a row of trees that the LiDAR sees and the photo does not (bare crowns, or trees grown since
    # the flight): a looser shadow by the geometry, over asphalt that lies in the sun. North of that outline and
    # south of the row, in the sun, two fields of tan bare ground that the land cover calls lawn and whose band
    # shows no vegetation. With such ground in the paving's sunlit colour (the rule's first form) the colour
    # between the fields read 157/150/131 for asphalt at 118/122/120: the asphalt looked dark and blue against
    # it and was lifted by a tenth, past its sunlit colour (Media, frame_06_03 (394,869): 136/143/141 before,
    # 172/176/164 then; cream smears on the roads round the ball field: the review of Nov. 25, R-shadows3-01)
    fields = [(-40.0, -10.5, 20.0, 8.0), (-40.0, -52.0, 20.0, -35.0)]  # the row's cast outline ends at north -12.5
    road = (-40.0, -24.0, 20.0, -14.0)  # the asphalt between them, inside the outline
    scene = Scene((-100, -80, 100, 80), WOOD_HOUSES, [SUN], lawn_from_e=1000.0, extras=[f + (TAN,) for f in fields])
    row = _box_cells(scene, WOOD_ROW)
    scene.dsm[row] = GROUND_Z + WOOD_ROW[4]  # the LiDAR sees the trees; the photo was painted without them
    for f in fields:
        scene.kinds[_box_cells(scene, f)] = shadows.VEGETATION
    band = np.full(scene.shape, 0.03, np.float32)
    band[row] = 0.30
    plans = _plans(scene, WOOD_HOUSES)
    cells, ok = scene.cells()
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    sun = [shadows.Sun(*SUN, None, None)]
    _, _, shade, _, loose = shadows.cast_shadows(surf, sun, shadows.luminance(cells), ok, RES)
    assert loose[_box_cells(scene, road)].mean() > 0.95 and not shade[_box_cells(scene, road)].any()
    on = _on_box(scene, road + (0.0,), 1.5)
    assert (scene.shade_share[on] == 0.0).all(), "the photo shows the asphalt in the sun"
    model = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True, ndvi=band)
    assert (model.kind[_box_cells(scene, fields[0])][2:-2, 2:-2] == shadows.PAVED).all(), "the fields are judged as paving"
    relit, mask = shadows.relight(scene.rgb, scene.grid, model)
    ratio = relit[on].astype(float).mean(axis=0) / scene.rgb[on].astype(float).mean(axis=0)
    assert np.all(np.abs(ratio - 1.0) < 0.03), ratio  # (the first form: 1.120, 1.106, 1.072)
    assert (np.abs(relit[on].astype(int) - scene.rgb[on]).max(axis=1) > 10).mean() < 0.02  # (the first form: 0.535)
    # the paving's sunlit colour between the fields is the asphalt's, and the field of that colour is the one
    # the same scene gives when the band calls the fields lawn
    r, c = ((s.start + s.stop) // 2 // shadows.FIELD_STEP for s in _box_cells(scene, road))
    paved = slice(shadows.FIELD_LIT[shadows.PAVED], shadows.FIELD_LIT[shadows.PAVED] + 3)
    between = np.exp(model.fields[r, c, paved])
    assert np.all(np.abs(between / np.asarray(ASPHALT, float) - 1.0) < 0.03), between  # (the first form: 157/150/131)
    green = band.copy()
    for f in fields:
        green[_box_cells(scene, f)] = 0.30
    as_lawn = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True, ndvi=green)
    assert np.array_equal(model.fields[..., paved], as_lawn.fields[..., paved])


# ---------------------------------------------------------------- shade that is not one darkness


def _deep_shadow_scene(deeper=1.35):
    """One block 30 m high with the sun due south, 30 degrees up: a shadow 52 m deep and 120 m wide on paving,
    whose shade is `deeper` times darker from 8 m inside than at its outline (Media's roads: 2.2 times darker
    than sunlit 1.5 m inside the outline, 2.6 times 10 m inside). Returns (rgb, grid, model inputs, truth
    luminance, in_shade, depth): the last three per photo pixel, depth in metres from sunlit ground."""
    e0, n0, e1, n1 = -140.0, -110.0, 140.0, 110.0
    box, sun = (-60.0, -70.0, 60.0, -50.0, 30.0), (180.0, 30.0)
    grid = _grid_for((e0, n0, e1, n1))
    shape = (int(round((n1 - n0) / RES)), int(round((e1 - e0) / RES)))
    origin = (e0, n1)
    ce, cn = np.meshgrid(e0 + (np.arange(shape[1]) + 0.5) * RES, n1 - (np.arange(shape[0]) + 0.5) * RES)
    roof = (ce > box[0]) & (ce < box[2]) & (cn > box[1]) & (cn < box[3])
    dsm = np.where(roof, GROUND_Z + box[4], GROUND_Z).astype(np.float32)
    ground = np.where(roof, np.nan, GROUND_Z).astype(np.float32)
    kinds = np.full(shape, shadows.PAVED, np.uint8)
    gx, gy = np.meshgrid(np.arange(grid.width) + 0.5, np.arange(grid.height) + 0.5)
    pe, pn = grid.px_to_local(gx, gy)
    reach = box[4] / math.tan(math.radians(sun[1]))
    in_shade = (pe > box[0]) & (pe < box[2]) & (pn >= box[3]) & (pn < box[3] + reach)
    on_roof = (pe > box[0]) & (pe < box[2]) & (pn > box[1]) & (pn < box[3])
    depth = np.minimum(np.minimum(pe - box[0], box[2] - pe), box[3] + reach - pn)
    gain = np.asarray(GAIN)[None, None, :] * (1.0 + (deeper - 1.0) * np.clip(depth / 8.0, 0.0, 1.0))[..., None]
    albedo = np.empty(pe.shape + (3,), np.float32)
    albedo[:] = ASPHALT
    albedo[on_roof] = ROOF_LIGHT
    photo = np.where(in_shade[..., None], albedo / gain, albedo)
    photo += np.random.default_rng(1).normal(0, 1.2, photo.shape)
    rgb = np.clip(np.rint(photo), 0, 255).astype(np.uint8)
    cells = np.nan_to_num(photogrid.mosaic_to_lidar(rgb, grid, origin, shape, method="bilinear"))
    surf = shadows.surfaces(dsm, ground, dsm, RES)
    # away from the building's foot (the lattice's roof edge) and from the shadow's far end
    judged = in_shade & (pn > box[3] + 3.0) & (pn < box[3] + reach - 1.0)
    inputs = (cells, np.ones(shape, bool), surf, kinds, [shadows.Sun(*sun, None, None)], RES, origin)
    return rgb, grid, inputs, shadows.luminance(albedo), judged, depth


def test_deep_in_a_large_shadow_the_shades_own_level_takes_over():
    # The rim gain is measured 1 to 3 m inside the outline, where shade is lightest. Further in, the gain must
    # follow the level of the shade itself, fully from LEVEL_FULL_M: with the rim gain alone the middle of this
    # shadow stays at 0.82 of the sunlit level, and at 0.92 while the level counted for three quarters at any
    # depth (the review's RP-01: the depth raster's name was reused for a mask before it was read)
    rgb, grid, inputs, truth, judged, depth = _deep_shadow_scene()
    model = shadows.build_model(*inputs)
    relit, _ = shadows.relight(rgb, grid, model)
    ratio = shadows.luminance(relit) / truth
    middle = np.median(ratio[judged & (depth >= 8.0) & (depth < 15.0)])
    heart = np.median(ratio[judged & (depth >= 15.0)])
    assert middle > 0.95 and heart > 0.965, (middle, heart)
    assert max(middle, heart) < 1.03
    # near the outline the two estimates share the work, and nothing is overdone there
    rim = np.median(ratio[judged & (depth >= 2.0) & (depth < 4.0)])
    assert 0.97 < rim < 1.06, rim
    # the gain field itself: 2.4 x 1.35 in red deep inside, within a twentieth
    e0, n1 = inputs[6]
    row, col = int((n1 - (-25.0)) / RES) // shadows.FIELD_STEP, int((0.0 - e0) / RES) // shadows.FIELD_STEP
    assert math.exp(model.fields[row, col, 0]) == pytest.approx(GAIN[0] * 1.35, rel=0.05)


def test_the_gain_field_is_flat_where_all_shade_is_one_darkness(model):
    # One gain was painted everywhere, so the right gain field is flat. The level of the shade is a mean over
    # the shaded cells around a place; a block that holds none has no level, and must not be read as "as dark
    # as a luminance of 1" when the field is interpolated between blocks (the review's RP-08: a ring of gain
    # up to 1.29 times too large, 4 to 8 m outside every shadow)
    for name, band in (("paved", shadows.FIELD_GAIN[shadows.PAVED]), ("vegetation", shadows.FIELD_GAIN[shadows.VEGETATION])):
        rim = model.report["strips"][0][name]["rim_gain_rgb"]
        field = np.exp(model.fields[..., band:band + 3])
        for c in range(3):
            assert field[..., c].max() < 1.02 * rim[c], (name, c, field[..., c].max(), rim[c])
            assert field[..., c].min() > 0.98 * rim[c], (name, c, field[..., c].min(), rim[c])


GRID_BOUNDS = (-128, -96, 128, 96)
GRID_BOXES = [(e, n, e + 12.0, n + 10.0, 8.0) for e in range(-118, 110, 36) for n in range(-88, 80, 34)]


def test_the_local_gain_lies_where_it_was_measured():
    # Shade is darker in a narrow yard than on an open street: each 16 m window's own gain, against its
    # strip's, is kept as a local field. Here the shade of one quarter of the town is 1.3 times darker. The
    # field must say so there and not elsewhere, and it must lie on that quarter: a window of 2 x 2 blocks is
    # centred on the corner the four share, not on its first block (the review's RP-15: the field lay 4 m to
    # the north-west of what it was measured on)
    zone = (-50.0, -40.0, 46.0, 44.0)
    scene = Scene(GRID_BOUNDS, GRID_BOXES, [SUN], lawn_from_e=1e9, sub=1,
                  darker=lambda e, n: np.where((e > zone[0]) & (e < zone[2]) & (n > zone[1]) & (n < zone[3]), 1.3, 1.0))
    cells, ok = scene.cells()
    model = shadows.build_model(cells, ok, scene.surfaces(), scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin)
    rim = model.report["strips"][0]["paved"]["rim_gain_rgb"]
    assert rim == pytest.approx(GAIN, rel=0.03)
    # The scene is all paving: no vegetation is in shade, so the vegetation gain is the (borrowed) rim gain
    # and the local field, with nothing of the shade's own level in it
    assert model.report["strips"][0]["vegetation"]["rim_gain_rgb_borrowed"] == rim
    excess = model.fields[..., shadows.FIELD_GAIN[shadows.VEGETATION]] - math.log(rim[0])
    rows, cols = np.mgrid[0:excess.shape[0], 0:excess.shape[1]]
    step = RES * shadows.FIELD_STEP
    east, north = scene.origin[0] + (cols + 0.5) * step, scene.origin[1] - (rows + 0.5) * step
    middle = (np.abs(east + 2.0) < 25.0) & (np.abs(north - 2.0) < 20.0)
    away = (east < zone[0] - 35.0) | (east > zone[2] + 35.0) | (north < zone[1] - 35.0) | (north > zone[3] + 35.0)
    assert math.log(1.15) < float(np.median(excess[middle])) < math.log(1.32)  # most of the 1.3: windows lean on neighbours
    assert float(np.median(np.abs(excess[away]))) < 0.02 and float(np.abs(excess[away]).max()) < 0.13
    # the field's centre against the centre of the dark shade it was measured on (the shaded rims of the outlines)
    weight = np.clip(excess, 0.0, None)
    field_e, field_n = float((weight * east).sum() / weight.sum()), float((weight * north).sum() / weight.sum())
    rr, cc = np.nonzero(shadows._rims(model.shade, model.loose)[0] & model.open)
    e, n = scene.origin[0] + (cc + 0.5) * RES, scene.origin[1] - (rr + 0.5) * RES
    dark = (e > zone[0]) & (e < zone[2]) & (n > zone[1]) & (n < zone[3])
    assert abs(field_e - e[dark].mean()) < 1.5 and abs(field_n - n[dark].mean()) < 1.5, (
        field_e - e[dark].mean(), field_n - n[dark].mean())


# ---------------------------------------------------------------- dense canopy


def test_an_evergreen_keeps_its_rim_dark_and_a_trunk_does_not(scene):
    # Dense canopy (4 m up, no ground return around it) is a dark thing that is not shade: it is left alone,
    # with 3 m of ground around it, because a crown's picture is wider than its LiDAR cells. But a trunk, a
    # fork of branches or a bare crown over a parked car gives such cells too, one to four at a time, and the
    # 6.5 m square around each stayed dark inside relit shade (the review's RP-02: 1,274 squares in Media's
    # frames). Only a piece of DENSE_PAD_MIN_M2 or more, a crown, keeps its rim
    e0, n1 = scene.origin
    dsm, ground = scene.dsm.copy(), scene.ground.copy()
    # a trunk in the shadow of the first box (9 m high at east -70..-50, north 20..40): one cell 6 m high,
    # over a shrub or a parked car (5 x 5 cells without a ground return, 1 m high)
    r, c = int((n1 - 47.0) / RES), int((-55.0 - e0) / RES)
    ground[r - 2:r + 3, c - 2:c + 3] = np.nan
    dsm[r - 2:r + 3, c - 2:c + 3] = GROUND_Z + 1.0
    dsm[r, c] = GROUND_Z + 6.0
    # an evergreen in the shadow of the second box (6 m high at east -30..-12, north 30..50): a rough crown of
    # 6 x 6 m, 5 to 12 m high, that no pulse gets through. Its cells 1 m or more inside are dense canopy
    crown = (slice(int((n1 - 58.0) / RES), int((n1 - 52.0) / RES)), slice(int((-25.0 - e0) / RES), int((-19.0 - e0) / RES)))
    ground[crown] = np.nan
    dsm[crown] = GROUND_Z + np.random.default_rng(6).uniform(5.0, 12.0, dsm[crown].shape)
    rows, cols = slice(crown[0].start + 2, crown[0].stop - 2), slice(crown[1].start + 2, crown[1].stop - 2)
    surf = shadows.surfaces(dsm, ground, dsm, RES)
    assert surf.dense[r, c] and int(surf.dense[r - 4:r + 5, c - 4:c + 5].sum()) == 1
    assert surf.dense[rows, cols].all() and int(surf.dense[crown].sum()) * RES * RES >= shadows.DENSE_PAD_MIN_M2
    assert not surf.roof[crown].any()
    cells, ok = scene.cells()
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin)
    relit, mask = shadows.relight(scene.rgb, scene.grid, model)
    pad = shadows.DENSE_PAD_CELLS
    # the trunk: its own cell is left, the ground around it is relit like the rest of the shadow
    assert model.kind[r, c] == 0 and int((model.kind[r - pad:r + pad + 1, c - pad:c + pad + 1] == 0).sum()) == 1
    x, y = (int(v) for v in scene.grid.local_to_px(-55.0, 47.0))
    half = int(1.5 / scene.grid.pixel_m)
    square = (slice(y - half, y + half), slice(x - half, x + half))
    assert (scene.shade_share[square] == 1.0).all(), "the trunk stands in full shade"
    ratio = shadows.luminance(relit[square]) / shadows.luminance(scene.truth_albedo[square])
    assert abs(float(np.median(ratio)) - 1.0) < 0.05, np.median(ratio)
    assert float(np.mean(mask[square] > 200)) > 0.9
    # the evergreen: nothing within 3 m of it is touched, though it stands in a shadow that is relit
    grown = (slice(rows.start - pad, rows.stop + pad), slice(cols.start - pad, cols.stop + pad))
    assert (model.kind[grown] == 0).all()
    x0, y0 = (int(v) for v in scene.grid.local_to_px(-24.0 - 2.5, 57.0 + 2.5))  # 2.5 m around the dense cells
    x1, y1 = (int(v) for v in scene.grid.local_to_px(-20.0 + 2.5, 53.0 - 2.5))
    around = (slice(y0, y1), slice(x0, x1))
    assert np.array_equal(relit[around], scene.rgb[around]) and not mask[around].any()
    xa, ya = (int(v) for v in scene.grid.local_to_px(-16.5, 57.0))  # 3.5 to 7.5 m east of it, in the same shadow
    xb, yb = (int(v) for v in scene.grid.local_to_px(-12.5, 53.0))
    beyond = (slice(ya, yb), slice(xa, xb))
    assert (scene.shade_share[beyond] == 1.0).all() and float(np.mean(mask[beyond] > 200)) > 0.9


# ---------------------------------------------------------------- the scene's plans are the roofs


def _plans(scene, boxes=None):
    """The plans of a scene's boxes as the scene build hands them over: int32 on the LiDAR lattice, the box's
    number (from 1) in every cell whose centre lies in it, 0 elsewhere."""
    e0, n1 = scene.origin
    ce, cn = np.meshgrid(e0 + (np.arange(scene.shape[1]) + 0.5) * RES, n1 - (np.arange(scene.shape[0]) + 0.5) * RES)
    plans = np.zeros(scene.shape, np.int32)
    for i, (b0, c0, b1, c1, _) in enumerate(scene.boxes if boxes is None else boxes):
        plans[(ce > b0) & (ce < b1) & (cn > c0) & (cn < c1)] = i + 1
    return plans


def test_plan_labels_puts_every_plan_on_the_lattice_under_its_number(scene):
    from shapely.geometry import Polygon, box

    plans = [box(b0, c0, b1, c1) for b0, c0, b1, c1, _ in scene.boxes]
    got = shadows.plan_labels(plans, scene.origin, scene.shape, RES)
    assert got.dtype == np.int32 and np.array_equal(got, _plans(scene)), "a cell belongs to the plan its centre lies in"
    # an empty plan and a missing one keep their numbers free; nothing to draw is all zero
    some = shadows.plan_labels([None, Polygon(), plans[2]], scene.origin, scene.shape, RES)
    assert set(np.unique(some)) == {0, 3} and np.array_equal(some == 3, got == 3)
    assert not shadows.plan_labels([], scene.origin, scene.shape, RES).any()


def _box_slices(scene, e_lo, n_lo, e_hi, n_hi):
    """Photo pixels of the local box (e_lo..e_hi, n_lo..n_hi) as (rows, cols) slices."""
    x0, y0 = scene.grid.local_to_px(e_lo, n_hi)
    x1, y1 = scene.grid.local_to_px(e_hi, n_lo)
    return slice(int(math.ceil(y0)), int(y1)), slice(int(math.ceil(x0)), int(x1))


def test_a_roof_the_lidar_sees_short_is_not_relit_once_the_plans_are_given(scene):
    # The LiDAR's roof rule stops short of the eaves: a cell the roof's edge runs through has a ground return
    # too. Here it sees a light roof (box 0) and a dark one (box 1) a metre short on the north side, where each
    # building's own shadow begins. The photo shows roof there, and the scene draws it from the plan. Without
    # the plans the step takes that metre of roof for shaded ground and relights it (the dark roof from
    # 46/50/55 to 99/97/85: the review's RP-03); with them no roof is relit, and the ground beyond still is
    e0, n1 = scene.origin
    dsm, ground = scene.dsm.copy(), scene.ground.copy()
    for b0, c0, b1, c1, _ in scene.boxes[:2]:
        rows = slice(int((n1 - c1) / RES), int((n1 - (c1 - 1.0)) / RES))
        cols = slice(int((b0 - e0) / RES), int((b1 - e0) / RES))
        dsm[rows, cols] = GROUND_Z
        ground[rows, cols] = GROUND_Z
    plans = _plans(scene)
    cells, ok = scene.cells()
    sun = [shadows.Sun(*SUN, None, None)]
    blind = shadows.build_model(cells, ok, shadows.surfaces(dsm, ground, dsm, RES), scene.kinds, sun, RES, scene.origin)
    told = shadows.build_model(cells, ok, shadows.surfaces(dsm, ground, dsm, RES, drawn=plans > 0), scene.kinds, sun, RES,
                               scene.origin, roofs=plans)
    assert not (told.kind[plans > 0] > 0).any() and (blind.kind[plans > 0] > 0).any()
    assert told.report["roofs_given"]["plan_cells_the_roof_rule_misses"] == 2 * (20 + 18) * 2
    before = scene.rgb
    relit_blind, _ = shadows.relight(before, scene.grid, blind)
    relit_told, mask = shadows.relight(before, scene.grid, told)
    for (b0, c0, b1, c1, _), colour in zip(scene.boxes[:2], (ROOF_LIGHT, ROOF_DARK)):
        strip = _box_slices(scene, b0 + 2.0, c1 - 0.85, b1 - 2.0, c1 - 0.15)  # the roof's northernmost metre
        assert np.abs(before[strip].reshape(-1, 3).mean(axis=0) - colour).max() < 1.0, "the photo shows roof there"
        # without the plans it is relit: the dark roof to twice its colour, the light one as far as the photo's white
        assert relit_blind[strip].mean() > (1.5 if colour == ROOF_DARK else 1.0) * before[strip].mean()
        assert np.array_equal(relit_told[strip], before[strip]) and not mask[strip].any()
        whole = _box_slices(scene, b0 + 0.3, c0 + 0.3, b1 - 0.3, c1 - 0.3)
        assert np.array_equal(relit_told[whole], before[whole])
        beyond = _box_slices(scene, b0 + 4.0, c1 + 0.5, b1 - 1.0, c1 + 3.0)  # ground in the building's shadow
        assert (scene.shade_share[beyond] == 1.0).all()
        ratio = shadows.luminance(relit_told[beyond]) / shadows.luminance(scene.truth_albedo[beyond])
        assert abs(float(np.median(ratio)) - 1.0) < 0.05


def test_with_the_plans_the_ground_beside_a_wall_is_relit_in_full(scene):
    # After the true-ortho step (lean 0) the pixels beside a roof show ground. At the foot of a north wall
    # that ground lies deepest in the building's shadow, and it was relit least: every cell beside a roof took
    # two thirds of the correction or less (the review's S-12: pavement within 2 m of a building stayed a
    # fifth darker than 5 m out). With the plans given it is ground like any other
    cells, ok = scene.cells()
    sun = [shadows.Sun(*SUN, None, None)]
    surf = scene.surfaces()
    plans = _plans(scene)
    near = shadows._dilate(scene.on_roof, 2) & ~scene.on_roof & (scene.shade_share == 1.0)
    assert near.sum() > 2000  # the first two pixels (half a metre) of shaded ground beside the roofs
    truth = shadows.luminance(scene.truth_albedo)
    got = {}
    for name, kwargs in (("as before", {}), ("plans", {"roofs": plans}),
                         ("plans, leaning photo", {"roofs": plans, "lean": 0.4})):
        model = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, **kwargs)
        relit, _ = shadows.relight(scene.rgb, scene.grid, model)
        ratio = shadows.luminance(relit)[near] / truth[near]
        got[name] = (float(np.median(ratio)), float(np.percentile(ratio, 10)))
    assert abs(got["plans"][0] - 1.0) < 0.04 and got["plans"][1] > 0.9, got
    assert got["as before"][0] < 0.9, got  # it stayed a sixth too dark
    # on a photo whose roofs lean over the ground beside them, that ground is still handled with care
    assert got["plans, leaning photo"][0] < 0.9, got


def test_a_rough_roof_under_a_plan_keeps_no_ground_dark(scene):
    # A roof too rough for the roof rule (dormers, plant, a branch over it) is "dense canopy" to the LiDAR:
    # 4 m up, no ground return. As a crown it kept 3 m of ground around it dark, here the foot of the north
    # wall. Under a plan it is roof, and the ground beside the building is relit
    e0, n1 = scene.origin
    b0, c0, b1, c1, h = scene.boxes[2]  # 12 m high at east -65..-40, north -55..-35
    rows = slice(int((n1 - c1) / RES), int((n1 - (c1 - 3.0)) / RES))
    cols = slice(int((b0 + 6.0 - e0) / RES), int((b0 + 14.0 - e0) / RES))
    dsm = scene.dsm.copy()
    dsm[rows, cols] = GROUND_Z + np.random.default_rng(8).uniform(8.0, 14.0, dsm[rows, cols].shape)
    surf = shadows.surfaces(dsm, scene.ground, dsm, RES, drawn=_plans(scene) > 0)
    assert int(surf.dense[rows, cols].sum()) * RES * RES >= shadows.DENSE_PAD_MIN_M2 and not surf.roof[rows, cols].all()
    cells, ok = scene.cells()
    sun = [shadows.Sun(*SUN, None, None)]
    beside = (slice(rows.start - 4, rows.start - 1), cols)  # ground 0.5 to 2 m north of the wall there
    assert (scene.ground[beside] == GROUND_Z).all()
    blind = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin)
    told = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=_plans(scene))
    assert (blind.kind[beside] == 0).all(), "taken for a crown, the rough roof keeps the ground beside it dark"
    assert (told.kind[beside] == shadows.PAVED).all() and (told.kind[rows, cols] == 0).all()


# ---------------------------------------------------------------- shadows that fall on roofs

# A town for the roofs: boxes 0 to 4 give the light its shadow rims on open ground; then
#   5  a 13 m block, and 6 a low light flat roof north of it, half in its shadow
#   7  a dark flat roof in the sun
#   8  a gable of 35 degrees in the sun: its north slope is turned from the sun and as dark as shade
#   9  a gable of 20 degrees, and 10 a 16 m block south of it whose shadow crosses both slopes
#   11 a 12 m block, and 12 a low dark flat roof north of it, most of it in its shadow
#   13 a small roof wholly in the shadow of box 2: it has no sunlit cell
TOWN = [(-70, 20, -50, 40, 9.0), (-30, 30, -12, 50, 6.0), (-65, -55, -40, -35, 12.0), (50, 35, 68, 55, 6.0),
        (55, -50, 70, -30, 4.5), (-12, -40, 12, -28, 13.0), (-16, -28, 22, 0, 4.0), (20, 20, 40, 42, 5.0),
        (-95, -20, -78, -6, 5.0), (66, -14, 98, 8, 4.0), (72, -26, 88, -14, 16.0), (-60, -10, -40, 0, 12.0),
        (-64, 0, -36, 16, 3.5), (-58, -33, -48, -27, 3.0)]
TOWN_ROOFS = {6: {"color": ROOF_LIGHT}, 7: {"color": ROOF_DARK}, 8: {"color": ROOF_MID, "pitch": 35.0},
              9: {"color": ROOF_MID, "pitch": 20.0}, 12: {"color": ROOF_DARK}, 13: {"color": (150, 150, 152)}}


@pytest.fixture(scope="module")
def town():
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=TOWN_ROOFS)
    cells, ok = scene.cells()
    plans = _plans(scene)
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans > 0)
    sun = [shadows.Sun(*SUN, None, None)]
    plain = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans)
    model = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True)
    relit, mask = shadows.relight(scene.rgb, scene.grid, model)
    return scene, plans, model, relit, mask, plain


def _on_box(scene, box, margin=0.8, north=None, west=None):
    """bool per photo pixel: inside the box, `margin` metres from its edges; north=True / False keeps the half
    north / south of its middle (a gable's slopes), a further margin from the ridge; west=True / False the
    half west / east of it (a gable whose ridge runs north-south)."""
    g = scene.grid
    gx, gy = np.meshgrid(np.arange(g.width) + 0.5, np.arange(g.height) + 0.5)
    e, n = g.px_to_local(gx, gy)
    b0, c0, b1, c1 = box[:4]
    inside = (e > b0 + margin) & (e < b1 - margin) & (n > c0 + margin) & (n < c1 - margin)
    if north is not None:
        mid = (c0 + c1) / 2.0
        inside &= (n > mid + margin) if north else (n < mid - margin)
    if west is not None:
        mid = (b0 + b1) / 2.0
        inside &= (e < mid - margin) if west else (e > mid + margin)
    return inside


def _halves(scene, on, gap_px=5):
    """(in the cast shadow, in the sun): the pixels of `on` wholly on one side, gap_px from the other."""
    shaded, lit = on & (scene.shade_share == 1.0), on & (scene.shade_share == 0.0)
    return shaded & ~shadows._dilate(scene.shade_share < 1.0, gap_px), lit & ~shadows._dilate(scene.shade_share > 0.0, gap_px)


def test_a_flat_roof_half_in_a_neighbours_shadow_comes_out_even(town):
    scene, plans, model, relit, mask, plain = town
    assert model.report["roofs_relit"]["roofs"] == len(TOWN) and model.roof_core is not None and plain.roof_core is None
    for box, colour in ((TOWN[6], ROOF_LIGHT), (TOWN[12], ROOF_DARK)):
        shaded, lit = _halves(scene, _on_box(scene, box))
        assert shaded.sum() > 3000 and lit.sum() > 1000
        was = scene.rgb[shaded].mean(axis=0) / scene.rgb[lit].mean(axis=0)
        assert np.all(was < 0.66), "the photo shows the shadow on the roof"
        now = relit[shaded].mean(axis=0) / relit[lit].mean(axis=0)
        assert np.all(np.abs(now - 1.0) < 0.05), (colour, now)
        assert np.abs(relit[lit].mean(axis=0) - colour).max() < 1.0, "the sunlit part is as it was"
        assert np.array_equal(relit[lit], scene.rgb[lit])
        # no relit pixel ends brighter than the well-lit cells of its own roof (but for the photo's noise)
        assert np.percentile(shadows.luminance(relit[shaded]), 99) < 1.1 * np.median(shadows.luminance(relit[lit]))
        assert np.percentile(mask[shaded], 5) > 200
    # the wall a shadow comes from is no outline of it: the two blocks whose shadows lie on the low roofs
    # against them have no cell on a shadow's rim
    assert not model.roof_core[np.isin(plans, (6, 12))].any()


def test_without_plans_the_lidars_own_roofs_are_the_roofs_to_relight(town):
    scene, plans, model, relit, mask, plain = town
    cells, ok = scene.cells()
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=np.zeros(scene.shape, bool))
    alone = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                                relight_roofs=True)
    # each connected piece of the roof rule's mask is a roof: the block and the low roof beside it are one
    assert 9 <= alone.report["roofs_relit"]["roofs"] < len(TOWN) and "roofs_given" not in alone.report
    out, _ = shadows.relight(scene.rgb, scene.grid, alone)
    shaded, lit = _halves(scene, _on_box(scene, TOWN[6]))
    now = out[shaded].mean(axis=0) / out[lit].mean(axis=0)
    assert np.all(np.abs(now - 1.0) < 0.06), now
    on = _on_box(scene, TOWN[7], 0.5)
    assert np.array_equal(out[on], scene.rgb[on]), "the dark roof in the sun stays as it is"


def test_relit_roofs_take_no_colour_cast(town):
    scene, plans, model, relit, mask, plain = town
    # skylight is blue: the shade's blue-to-red ratio is half as large again as the sunlit roof's. Relit, it is
    # the roof's own again, within a twentieth
    for box in (TOWN[6], TOWN[12]):
        shaded, lit = _halves(scene, _on_box(scene, box))
        in_shade = scene.rgb[shaded].mean(axis=0)
        sunlit, after = relit[lit].mean(axis=0), relit[shaded].mean(axis=0)
        assert (in_shade[2] / in_shade[0]) / (sunlit[2] / sunlit[0]) > 1.3
        assert abs((after[2] / after[0]) / (sunlit[2] / sunlit[0]) - 1.0) < 0.05
        assert abs((after[1] / after[0]) / (sunlit[1] / sunlit[0]) - 1.0) < 0.05


def test_a_dark_roof_in_the_sun_is_left_as_it_is(town):
    scene, plans, model, relit, mask, plain = town
    on = _on_box(scene, TOWN[7], 0.3)
    assert scene.shade_share[on].max() == 0.0 and scene.rgb[on].mean() < 55
    assert np.array_equal(relit[on], scene.rgb[on]) and not mask[on].any()
    # nor is any roof touched outside the shadows cast on it, but for the 2 m along their outlines where the
    # photo decides (there a sunlit pixel moves by the photo's noise at most)
    whole = ~shadows._dilate(~scene.on_roof, 1)
    clear = whole & ~shadows._dilate(scene.shade_share > 0.0, 10)
    assert clear.sum() > 50000 and np.array_equal(relit[clear], scene.rgb[clear]) and not mask[clear].any()
    sunlit = whole & (scene.shade_share == 0.0) & ~shadows._dilate(scene.shade_share > 0.0, 2)
    moved = np.abs(relit[sunlit].astype(int) - scene.rgb[sunlit]).max(axis=1)
    assert moved.max() <= 6 and np.mean(moved > 0) < 0.01


def test_a_slope_turned_from_the_sun_keeps_its_shade(town):
    scene, plans, model, relit, mask, plain = town
    # box 8, 35 degrees: the sun (29 degrees up) does not reach the north slope. The LiDAR says the ridge
    # shades it, and so it does; but that dark is the roof's own, the only cue of its pitch, and it stays
    north, south = _on_box(scene, TOWN[8], 1.0, north=True), _on_box(scene, TOWN[8], 1.0, north=False)
    assert scene.rgb[north].mean() < 0.4 * scene.rgb[south].mean()
    assert np.array_equal(relit[north], scene.rgb[north]) and not mask[north].any()
    assert np.array_equal(relit[south], scene.rgb[south])
    # box 9, 20 degrees, with a block's shadow across both slopes: the south slope's shaded part comes back
    # to that slope's sunlit colour. The north slope gets 0.36 of flat ground's direct light: its shading is
    # nearly all its own, and of the gain its slope would have only the little that ROOF_GRAZE leaves is given
    truth = shadows.luminance(scene.truth_lit)
    levels = {}
    for name, is_north in (("south", False), ("north", True)):
        shaded, lit = _halves(scene, _on_box(scene, TOWN[9], 1.2, north=is_north))
        assert shaded.sum() > 1000 and lit.sum() > 300, (name, shaded.sum(), lit.sum())
        before = np.median(shadows.luminance(scene.rgb[shaded]) / truth[shaded])
        after = np.median(shadows.luminance(relit[shaded]) / truth[shaded])
        levels[name] = (float(before), float(after), float(np.median(shadows.luminance(relit[lit]))),
                        float(np.median(shadows.luminance(relit[shaded]))))
        assert np.array_equal(relit[lit], scene.rgb[lit])
    assert levels["south"][0] < 0.45 and abs(levels["south"][1] - 1.0) < 0.07, levels
    share = _sun_share(20.0, False, *SUN)
    kept = share * (share - shadows.ROOF_GRAZE[0]) / (shadows.ROOF_GRAZE[1] - shadows.ROOF_GRAZE[0])
    assert 0.3 < share < 0.4 and kept < 0.08
    in_shade = np.asarray(ROOF_MID, float) / np.asarray(GAIN)
    lifted = float(shadows.luminance(in_shade * (1.0 + (np.asarray(GAIN) - 1.0) * kept)) / shadows.luminance(in_shade))
    assert levels["north"][0] < 0.85 and abs(levels["north"][1] / levels["north"][0] - lifted) < 0.03, (levels, lifted)
    assert levels["north"][3] < 0.6 * levels["south"][3], "the north slope is still the darker one"


def test_a_slope_in_grazing_light_keeps_the_photos_shading():
    # At Media's sun (29 to 30 degrees up) an ordinary north slope of 25 to 30 degrees gets a tenth or two of
    # flat ground's direct light: its shading is its own, the only cue of the roof's pitch, and whether a
    # shadow lies on it besides is read off heights that are good to centimetres. Lifted by its slope's
    # share of the gain wherever the cast said shadow, such slopes came out in cell-shaped blotches: 9,019 m2
    # on 260 of Media's buildings (the diff review's R-shadows-04). Under ROOF_GRAZE[0] of flat ground's
    # light a slope is left as the photo has it; from ROOF_GRAZE[1] on a shadow on it is lifted in full
    sun = [shadows.Sun(*SUN, None, None)]
    lum = shadows.luminance
    boxes = TOWN[:10] + [TOWN[10][:4] + (24.0,)] + TOWN[11:]  # the block south of the gable, tall enough to shade both slopes
    for pitch in (27.0, 6.0):
        scene = Scene((-100, -80, 100, 80), boxes, [SUN], roof_shade=True,
                      roofs={**TOWN_ROOFS, 9: {"color": ROOF_MID, "pitch": pitch}})
        plans = _plans(scene)
        dsm = scene.dsm.copy()
        gable = plans == 10
        dsm[gable] += np.random.default_rng(41).normal(0.0, 0.05, dsm.shape).astype(np.float32)[gable]  # the LiDAR's ripple
        surf = shadows.surfaces(dsm, scene.ground, dsm, RES, drawn=plans)
        cells, ok = scene.cells()
        model = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True)
        relit, mask = shadows.relight(scene.rgb, scene.grid, model)
        truth = lum(scene.truth_lit)
        north = _on_box(scene, TOWN[9], 1.2, north=True)
        shaded, lit = _halves(scene, north)
        assert shaded.sum() > 1000, "the block's shadow lies across the north slope"
        share = _sun_share(pitch, False, *SUN)
        if pitch == 27.0:
            assert share < 0.15
            assert np.array_equal(relit[north], scene.rgb[north]) and not mask[north].any()
            assert model.report["roofs_relit"]["roof_cells_in_shadow_on_slopes_in_grazing_light_and_left"] > 300
        else:
            assert share > shadows.ROOF_GRAZE[1]
            after = float(np.median(lum(relit[shaded]) / truth[shaded]))
            assert float(np.median(lum(scene.rgb[shaded]) / truth[shaded])) < 0.6 and abs(after - 1.0) < 0.08, after
            assert np.array_equal(relit[lit], scene.rgb[lit])
        # the south slope's part of the same shadow is lifted in full either way
        shaded, lit = _halves(scene, _on_box(scene, TOWN[9], 1.2, north=False))
        after = float(np.median(lum(relit[shaded]) / truth[shaded]))
        assert shaded.sum() > 1000 and abs(after - 1.0) < 0.08, (pitch, after)


def test_a_roof_without_a_sunlit_cell_is_relit_by_its_darkness_as_far_as_sunlit_paving(town):
    scene, plans, model, relit, mask, plain = town
    # No colour of its own in the sun to be judged by. How dark the roof is against sunlit paving is then all
    # that is asked of the photo: nobody knows how light the roof would be in the sun, and how blue it is
    # says nothing (slate is blue in the sun). This grey roof, a quarter lighter than paving, comes back as
    # far as sunlit paving and no further
    on = _on_box(scene, TOWN[13], 0.8)
    assert scene.shade_share[on].min() == 1.0
    lum = shadows.luminance
    paving = float(lum(np.asarray(ASPHALT, np.float32)))
    before, after = float(lum(scene.rgb[on]).mean()), float(lum(relit[on]).mean())
    assert before < 0.62 * paving and abs(after / paving - 1.0) < 0.05, (before / paving, after / paving)
    assert after < float(lum(scene.truth_lit[on]).mean())
    # ... with a part of the shade's blue still on it (1.17 times its own blue over red, where the shade had
    # 1.5 times): the fraction that the luminance says, in every channel
    was, now, own = (a[on].astype(float).mean(axis=0) for a in (scene.rgb, relit, scene.truth_lit))
    assert (was[2] / was[0]) / (own[2] / own[0]) > 1.4 and 1.05 < (now[2] / now[0]) / (own[2] / own[0]) < 1.25, now
    assert model.report["roofs_relit"]["roofs_with_sunlit_cells"] == len(TOWN) - 1


# Other looks for the town's roof without a sunlit cell (box 13, wholly inside the shadow of box 2). "shade":
# the shadow on that roof takes only this share of its direct light (a roof sees more of the sky than a yard)
ROOF_13_LOOKS = {"slate, half shade": {"color": (120, 135, 160), "shade": 0.5},
                 "light blue-grey, half shade": {"color": (170, 185, 205), "shade": 0.5},
                 "red tile, full shade": {"color": (150, 90, 75)},
                 "red tile, half shade": {"color": (150, 90, 75), "shade": 0.5},
                 "dark membrane, half shade": {"color": ROOF_DARK, "shade": 0.5}}
_ROOF_13 = {}


def _town_with_roof_13(name):
    """The town with ROOF_13_LOOKS[name] on its roof without a sunlit cell, relit: (photo, relit, true sunlit
    colour) of that roof's pixels, float (n, 3); made once per look."""
    if name not in _ROOF_13:
        scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs={**TOWN_ROOFS, 13: ROOF_13_LOOKS[name]})
        cells, ok = scene.cells()
        plans = _plans(scene)
        surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
        model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                                    roofs=plans, relight_roofs=True)
        assert not model.roof_lit[plans == 14].any(), "the roof has no colour of its own"
        relit, _ = shadows.relight(scene.rgb, scene.grid, model)
        on = _on_box(scene, TOWN[13], 0.8)
        _ROOF_13[name] = (scene.rgb[on].astype(float), relit[on].astype(float), scene.truth_lit[on].astype(float))
    return _ROOF_13[name]


@pytest.mark.parametrize("name", ["slate, half shade", "light blue-grey, half shade", "red tile, full shade",
                                  "red tile, half shade", "dark membrane, half shade"])
def test_a_roof_with_no_colour_of_its_own_never_ends_past_sunlit_paving(name):
    # Judged against sunlit paving by how blue it was, a blue-grey roof read as full shade whatever the shade:
    # slate in a shade half as deep as the ground's came out at 1.67 / 1.52 / 1.28 of its sunlit colour and
    # 1.7 times as light as paving, pale beside the rest of the town (the diff review's R-shadows-01). Read
    # by its darkness alone, such a roof is lifted as far as sunlit paving at most
    photo, relit, truth = _town_with_roof_13(name)
    lum = shadows.luminance
    paving = float(lum(np.asarray(ASPHALT, np.float32)))
    # (a roof that is lighter than sunlit paving as it stands in its shade is left as it is)
    assert float(lum(relit).mean()) < max(1.03 * paving, float(lum(photo).mean()) + 1.0), float(lum(relit).mean()) / paving
    ratio = relit.mean(axis=0) / truth.mean(axis=0)
    assert np.all(relit.mean(axis=0) < 1.03 * photo.mean(axis=0) * np.asarray(GAIN)), "never more than full shade's gain"
    if name == "red tile, full shade":  # as dark as shaded paving or darker: the whole gain, each channel its own
        assert np.all(np.abs(ratio - 1.0) < 0.05), ratio
    elif name == "red tile, half shade":
        # Darkness ALONE: a roof that is not blue is read like one that is. (By the ground's rule, which wants
        # shade to be blue, this one stayed at 0.70 of paving's level and 0.78 of its own colour.) Darker than
        # paving in the sun and in a lighter shade, it comes back to paving's level, which is past its own
        # colour by 14 / 11 / 7 %: what darkness cannot tell, as with the membrane below
        assert float(lum(relit).mean()) > 0.93 * paving and np.all(ratio < 1.2), (float(lum(relit).mean()) / paving, ratio)
    elif name != "dark membrane, half shade":
        assert np.all(ratio < 1.03), ratio  # as light as paving or lighter: never past its own colour


@pytest.mark.xfail(strict=True, reason="darkness cannot tell a dark roof in light shade from a lighter roof in deep shade")
def test_a_dark_roof_with_no_colour_of_its_own_in_lighter_shade_does_not_pass_its_sunlit_colour():
    # What the rule above cannot do (R-shadows-01's second case): a membrane that is dark in the sun, in a
    # shade half as deep as the ground's, is as dark as shaded paving. It takes the whole gain and ends at
    # 1.70 / 1.55 / 1.30 of its sunlit colour (under sunlit paving still: 0.64 of it). Only a roof with
    # sunlit cells of its own is safe from this (test_a_dark_roof_in_the_sun_is_left_as_it_is)
    photo, relit, truth = _town_with_roof_13("dark membrane, half shade")
    assert np.all(relit.mean(axis=0) / truth.mean(axis=0) < 1.03)


def test_a_roof_with_no_colour_of_its_own_is_held_at_sunlit_paving_beside_a_light_thing_on_it():
    # The pixel rule reads a pixel's darkness against the sunlit surface beside it, and a light thing on the roof
    # that is not blue passes for that: around it the darkness alone asks for a lift past paving's level (to
    # 1.14 times it here). ROOF_UNKNOWN_CAP holds the roof at sunlit paving there too
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=TOWN_ROOFS)
    b0, c0, b1, c1, h = TOWN[13]  # the grey roof wholly inside another's shadow: 10 m by 6 m
    rgb = scene.rgb.copy()
    thing = np.zeros(rgb.shape[:2], bool)
    thing[_box_slices(scene, b0 + 4.0, c0 + 2.0, b0 + 6.0, c0 + 4.0)] = True  # 2 m by 2 m, 1.3 times as light as paving
    rgb[thing] = (156, 156, 152)
    plans = _plans(scene)
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    cells = np.nan_to_num(photogrid.mosaic_to_lidar(rgb, scene.grid, scene.origin, scene.shape, method="bilinear"))
    model = shadows.build_model(cells, np.ones(scene.shape, bool), surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES,
                                scene.origin, roofs=plans, relight_roofs=True)
    assert not model.roof_lit[plans == 14].any(), "the roof has no colour of its own"
    relit, _ = shadows.relight(rgb, scene.grid, model)
    lum = shadows.luminance
    paving = float(lum(np.asarray(ASPHALT, np.float32)))
    around = shadows._dilate(thing, 6) & ~shadows._dilate(thing, 1) & _on_box(scene, TOWN[13], 0.8)  # a metre and a half around it
    assert around.sum() > 200 and float(lum(rgb[around]).mean()) < 0.65 * paving
    assert 0.9 * paving < float(lum(relit[around]).mean()) < 1.06 * paving, float(lum(relit[around]).mean()) / paving
    assert np.abs(relit[thing].astype(int) - rgb[thing]).max() <= 2, "the light thing itself is left"


def test_on_a_roof_with_no_colour_of_its_own_solid_and_looser_shade_are_lifted_alike():
    # A small roof, two thirds of it in the solid shadow of a block and the rest under the shade of a mass of
    # bare trees: no cell of it is well lit, so it has no colour of its own. Its solid shadow was lifted and
    # the trees' shade left (only a roof with a colour of its own was asked about looser shade): a pale patch
    # with a hard edge beside a dark remainder, on 38 of 61 such roofs in Media's frames (R-shadows-01)
    block, roof, crown = (22.5, -76.0, 28.5, -68.0, 11.0), (27.0, -65.0, 35.5, -59.5, 3.0), (29.0, -75.0, 38.0, -67.5, 12.0)
    boxes = TOWN + [block, roof]
    scene = Scene((-100, -80, 100, 80), boxes, [SUN], roof_shade=True, roofs={**TOWN_ROOFS, len(TOWN) + 1: {"color": ASPHALT}})
    dsm, rgb = scene.dsm.copy(), scene.rgb.copy()
    lines, between = _bare_tree_over(scene, dsm, roof, crown, rgb, lace=0.0)  # (the shade is painted below, all over)
    under = lines | between
    solid = _on_box(scene, roof) & (scene.shade_share == 1.0) & ~shadows._dilate(scene.shade_share < 1.0, 3)
    under &= (scene.shade_share == 0.0) & ~shadows._dilate(scene.shade_share > 0.0, 3)
    assert solid.sum() > 250 and under.sum() > 40
    tree_shade = 0.8  # the share of the direct light the trees take
    rgb[under] = np.clip(np.rint(rgb[under] * (1.0 - tree_shade * (1.0 - 1.0 / np.asarray(GAIN)))), 0, 255).astype(np.uint8)
    plans = _plans(scene)
    surf = shadows.surfaces(dsm, scene.ground, dsm, RES, drawn=plans)
    cells = np.nan_to_num(photogrid.mosaic_to_lidar(rgb, scene.grid, scene.origin, scene.shape, method="bilinear"))
    model = shadows.build_model(cells, np.ones(scene.shape, bool), surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES,
                                scene.origin, roofs=plans, relight_roofs=True)
    mine = plans == len(TOWN) + 2
    assert not model.roof_lit[mine].any(), "the roof has no colour of its own"
    relit, mask = shadows.relight(rgb, scene.grid, model)
    lum = shadows.luminance
    truth = float(lum(np.asarray(ASPHALT, np.float32)))
    was = [float(np.median(lum(rgb[part]))) / truth for part in (solid, under)]
    now = [float(np.median(lum(relit[part]))) / truth for part in (solid, under)]
    assert was[0] < 0.55 and was[1] < 0.65, was
    assert abs(now[0] - 1.0) < 0.08 and abs(now[1] - 1.0) < 0.08, now  # each part back at the roof's colour (paving's)
    assert abs(now[0] / now[1] - 1.0) < 0.08, now  # ... and no part brighter than the rest
    assert np.percentile(mask[under], 10) > 100
    assert model.report["roofs_relit"]["roof_cells_in_looser_shade_on_roofs_without_sunlit_cells"] > 30


def test_roof_labels_are_the_plans_with_the_eaves_that_continue_them():
    roof, z, plans = np.zeros((40, 60), bool), np.zeros((40, 60), np.float32), np.zeros((40, 60), np.int32)
    plans[10:20, 10:30] = 700  # a plan, under whatever number the build gives it
    roof[8:22, 8:32], z[8:22, 8:32] = True, 6.0  # its roof: eaves of two cells all round, on the plan's surface
    roof[22:30, 10:30], z[22:30, 10:30] = True, 3.0  # a porch roof against the south eaves, 3 m lower
    roof[5:9, 45:52], z[5:9, 45:52] = True, 2.5  # a shed by itself
    labels = shadows._roof_labels(plans, roof, z)
    assert labels.dtype == np.int32 and set(np.unique(labels)) == {0, 700}
    assert np.all(labels[8:22, 8:32] == 700), "the eaves belong to the plan whose surface they continue"
    assert not labels[22:30, 10:30].any(), "a roof a storey lower is no eave, from the wall on"
    assert not labels[5:9, 45:52].any() and not labels[~roof].any()
    # an eave is at most ROOF_EAVE_CELLS wide: a LiDAR roof that runs on beyond the plan is not the plan's
    wide = roof.copy()
    wide[8:22, 32:40], z[8:22, 32:40] = True, 6.0
    labels = shadows._roof_labels(plans, wide, z)
    assert np.all(labels[8:22, 30:33] == 700) and not labels[8:22, 33:40].any()
    # without plans every connected piece of the roof mask is a roof: house and porch touch, and are one
    alone = shadows._roof_labels(None, roof, z)
    assert len(np.unique(alone)) == 3 and alone[15, 15] == alone[25, 20] != alone[6, 48]


def _flat_roofs(layout, shape=(40, 150)):
    """Flat roofs 5 m up on a lattice, for _roof_light: `layout` is a list of (rows, cols, shaded rows or None,
    loose rows or None), slices; each roof is 140 / 146 / 150 in the sun and that over GAIN where `shaded`.
    Returns (cells, labels, receiver, roof_shade, roof_loose)."""
    cells = np.zeros(shape + (3,), np.float32)
    labels = np.zeros(shape, np.int32)
    roof_shade, roof_loose = np.zeros(shape, bool), np.zeros(shape, bool)
    for k, (rows, cols, shaded, loose) in enumerate(layout):
        labels[rows, cols] = k + 1
        cells[rows, cols] = (140.0, 146.0, 150.0)
        if shaded is not None:
            roof_shade[shaded, cols] = True
            cells[shaded, cols] /= np.asarray(GAIN, np.float32)
        if loose is not None:
            roof_loose[loose, cols] = True
    receiver = np.where(labels > 0, GROUND_Z + 5.0, GROUND_Z).astype(np.float32)
    return cells, labels, receiver, roof_shade | roof_loose * False, roof_loose | roof_shade


def test_a_roofs_own_colour_needs_enough_well_lit_cells_away_from_every_shadow():
    # The values behind "a colour of its own": ROOF_LIT_MIN_CELLS well-lit cells, ROOF_LIT_GAP_CELLS from any
    # shadow on the roof; or, failing that, ROOF_BRIGHT_MIN_CELLS cells outside the solid shadows to take the
    # brightest of. A roof on each side of each value (20 of 30 single-line changes of the round's rules and
    # values passed every test: the diff review's R-shadows-08)
    from types import SimpleNamespace

    gap, need, bright = shadows.ROOF_LIT_GAP_CELLS, shadows.ROOF_LIT_MIN_CELLS, shadows.ROOF_BRIGHT_MIN_CELLS
    assert (gap, need, bright) == (2, 24, 80), "the layout below is laid out for these"
    rows = slice(10, 30)  # every roof 20 rows deep, its southern 10 rows in a solid shadow
    shaded = slice(20, 30)
    layout = [
        (rows, slice(5, 9), shaded, None),      # 0: 4 wide: 10 sunlit rows less 2 beside the shadow = 32 well-lit cells
        (rows, slice(15, 17), shaded, None),    # 1: 2 wide: 16 well-lit cells, 20 outside the solid shadow: no colour
        (rows, slice(25, 27), slice(22, 30), None),  # 2: 2 wide, 12 sunlit rows: 20 well lit with the gap, 24 without it
        (rows, slice(35, 44), shaded, slice(10, 20)),  # 3: 9 wide, its sunlit half under loose shade: 90 cells to rank
        (rows, slice(55, 62), shaded, slice(10, 20)),  # 4: 7 wide, the same: 70 cells, too few to rank
    ]
    cells, labels, receiver, roof_shade, roof_loose = _flat_roofs(layout)
    cells[10:20, 35:44] *= np.linspace(0.5, 1.0, 9, dtype=np.float32)[None, :, None]  # roof 3: a lace, lighter eastward
    surf = SimpleNamespace(receiver=receiver, borrowed=None)
    sun = [shadows.Sun(*SUN, None, None)]
    core, light, lit, _, numbers = shadows._roof_light(
        cells, np.ones(labels.shape, bool), surf, labels, np.zeros(labels.shape, np.uint8), sun, roof_shade, roof_loose,
        lambda rr, cc: np.tile(np.asarray(GAIN, np.float32), (rr.size, 1)), RES)
    has = [bool(lit[labels == k + 1].any()) for k in range(len(layout))]
    assert has == [True, False, False, True, False], has
    assert numbers["roofs_with_sunlit_cells"] == 1 and numbers["roofs_judged_by_their_brightest_cells"] == 1
    assert np.abs(lit[12, 6].astype(float) - (140, 146, 150)).max() <= 1, "the median of the well-lit cells"
    # roof 3's colour is that of the brightest of its cells outside the solid shadow: the band from 0.8 to 0.9
    assert np.abs(lit[12, 40].astype(float) / (140, 146, 150) - 0.9375).max() < 0.07, lit[12, 40]
    assert (light[labels > 0] == 101).all(), "flat roofs get flat ground's light"
    # a slope that gets under ROOF_LIT_SUN of flat ground's light has no well-lit cell however large it is
    north = np.zeros((40, 60), np.int32)
    north[5:35, 10:50] = 1
    # (rises to the south: 27 degrees)
    tilt = np.where(north > 0, GROUND_Z + 5.0 + 0.5 * RES * np.arange(40)[:, None], GROUND_Z).astype(np.float32)
    flat_cells = np.where(north[..., None] > 0, np.float32(120.0), np.float32(0.0)) * np.ones(3, np.float32)
    surf = SimpleNamespace(receiver=tilt, borrowed=None)
    nothing = np.zeros(north.shape, bool)
    core, light, lit, _, numbers = shadows._roof_light(
        flat_cells, ~nothing, surf, north, np.zeros(north.shape, np.uint8), sun, nothing, nothing,
        lambda rr, cc: np.tile(np.asarray(GAIN, np.float32), (rr.size, 1)), RES)
    share = (float(np.median(light[north > 0])) - 1.0) / 100.0
    assert 0.05 < share < shadows.ROOF_LIT_SUN and not lit.any() and numbers["roofs_with_sunlit_cells"] == 0, share


def test_a_roof_level_without_sunlit_cells_takes_the_roofs_colour_by_the_light_each_slope_gets():
    # One roof, two levels: a slope toward the sun, well lit, and 3 m under its eave a flat part that lies in a
    # solid shadow all over. The flat part has no sunlit cell of its own to go by: its colour in the sun is the
    # slope's by the light a flat roof gets against the light the slope gets, a quarter less, not the same
    from types import SimpleNamespace

    sun = [shadows.Sun(*SUN, None, None)]
    gain = np.asarray(GAIN, np.float32)
    labels = np.zeros((50, 40), np.int32)
    labels[5:45, 8:32] = 1
    rows = np.arange(50)[:, None] * np.ones((1, 40))
    rise = math.tan(math.radians(20.0)) * RES  # metres per cell: the slope rises to the north, and faces south
    z = np.where(labels > 0, np.where(rows < 25, GROUND_Z + 9.0 + rise * (25 - rows), GROUND_Z + 6.0), GROUND_Z).astype(np.float32)
    slope, flat = (labels > 0) & (rows < 25), (labels > 0) & (rows >= 25)
    light = shadows._roof_sun(z, labels, np.zeros(labels.shape, np.uint8), sun, RES)
    share = (float(np.median(light[slope])) - 1.0) / 100.0
    assert share > 1.3 and (light[flat] == 101).all(), share  # the slope gets half as much light again as a flat roof
    roofing = np.array([120.0, 126.0, 130.0], np.float32)  # what the roofing shows under a flat roof's light
    cells = np.zeros(labels.shape + (3,), np.float32)
    cells[slope] = roofing * (1.0 + (gain - 1.0) * share) / gain
    cells[flat] = roofing / gain
    surf = SimpleNamespace(receiver=z, borrowed=None)
    _, _, lit, _, numbers = shadows._roof_light(cells, np.ones(labels.shape, bool), surf, labels,
                                               np.zeros(labels.shape, np.uint8), sun, flat, flat,
                                               lambda rr, cc: np.tile(gain, (rr.size, 1)), RES)
    assert numbers["roofs_with_sunlit_cells"] == 1
    assert np.abs(lit[10:20, 12:28].reshape(-1, 3).mean(axis=0) / cells[12, 12] - 1.0).max() < 0.02, (
        "the slope: as the photo shows it")
    got = lit[30:40, 12:28].reshape(-1, 3).astype(float).mean(axis=0)
    assert np.abs(got / roofing - 1.0).max() < 0.05, (got, roofing)


def test_a_wall_or_a_neighbours_roof_is_no_slope_and_no_outline():
    # A roof's slope is read between neighbours on the same roof no more than ROOF_STEP_M apart: the step at a
    # parapet or a penthouse is a wall, and the step to the roof next door is nobody's slope
    sun = [shadows.Sun(*SUN, None, None)]
    labels = np.zeros((40, 60), np.int32)
    labels[5:35, 5:30], labels[5:35, 30:55] = 1, 2
    z = np.full(labels.shape, GROUND_Z, np.float32)
    z[5:35, 5:30], z[5:35, 30:55] = GROUND_Z + 6.0, GROUND_Z + 6.6  # the neighbour's roof 0.6 m higher: under ROOF_STEP_M
    z[15:25, 10:20] = GROUND_Z + 7.5  # a penthouse on the first roof: a step of 1.5 m all round
    # ... and a parapet along the second roof's outer sides, one cell wide and 1.5 m high: beside a straight wall
    # the cells that see the step are a minority of those a cell's slope is read from, between a parapet and the
    # roof's edge they are most of them
    z[5:35, 54] = z[5, 30:55] = z[34, 30:55] = GROUND_Z + 8.1
    light = shadows._roof_sun(z, labels, np.zeros(labels.shape, np.uint8), sun, RES)
    assert (light[labels > 0] == 101).all() and not light[labels == 0].any(), np.unique(light)
    # ... and in the town the wall a shadow comes from is no outline of it: block 11, whose shadow lies on
    # the low roof against its north side, has no cell on that shadow's rim (test_a_flat_roof_half_in_...)


def test_a_dense_piece_keeps_its_rim_from_five_square_metres_on(scene):
    # DENSE_PAD_MIN_M2 from both sides: 3 m2 of dense canopy keep only their own cells, 6.5 m2 keep 3 m around
    surf = scene.surfaces()
    dense = np.zeros(scene.shape, bool)
    small, large = (slice(250, 253), slice(40, 44)), (slice(150, 154), slice(190, 196))  # on open paving: 12 and 24 cells
    dense[small] = dense[large] = True
    dense[154, 190:192] = True  # ... plus two: 6.5 m2
    assert dense[small].sum() * RES * RES == 3.0 and dense[150:155, 190:196].sum() * RES * RES == 6.5
    assert not surf.roof[240:265, 30:55].any() and not surf.roof[140:165, 180:205].any()
    cells, ok = scene.cells()
    model = shadows.build_model(cells, ok, surf._replace(dense=dense), scene.kinds, [shadows.Sun(*SUN, None, None)], RES,
                                scene.origin)
    pad = shadows.DENSE_PAD_CELLS
    around = (slice(250 - pad, 253 + pad), slice(40 - pad, 44 + pad))
    assert int((model.kind[around] == 0).sum()) == 12, "the small piece: its own cells and no more"
    grown = np.zeros(scene.shape, bool)
    grown[150:155, 190:196] = dense[150:155, 190:196]
    grown = shadows._dilate(grown, pad)
    assert grown.sum() > 250 and (model.kind[grown] == 0).all(), "the large one: 3 m around it"
    assert (model.kind[150 - pad - 2, 190:196] > 0).all()


def test_a_roof_the_scene_does_not_draw_is_left_whole(town):
    scene, plans, model, relit, mask, plain = town
    # A shed, a porch, a carport: the LiDAR finds a roof where the scene draws no building. Such roofs are
    # not relit (many of them are crowns: _roof_labels), and not in part either: box 12 stands against the
    # drawn block 11, 8.5 m lower, and its first metre and a half is no eave of that block. Boxes 12 and 13
    # lose their plans here; both lie in a shadow
    some = np.where(np.isin(plans, (13, 14)), 0, plans)
    cells, ok = scene.cells()
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=some > 0)
    got = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                              roofs=some, relight_roofs=True)
    assert got.report["roofs_given"]["plans"] == got.report["roofs_relit"]["roofs"] == len(TOWN) - 2
    out, changed = shadows.relight(scene.rgb, scene.grid, got)
    for box in (TOWN[12], TOWN[13]):
        on = _on_box(scene, box, 1.2)  # (the roof rule stops a cell short of the eaves)
        assert shadows.luminance(scene.rgb[on]).mean() < 0.75 * shadows.luminance(relit[on]).mean(), "it lies in a shadow"
        assert np.array_equal(out[on], scene.rgb[on]) and not changed[on].any()
    # the drawn roofs come out as they do when every roof is drawn
    for box in (TOWN[6], TOWN[9]):
        on = _on_box(scene, box, 1.2)
        assert np.abs(out[on].astype(int) - relit[on]).max() <= 2


def test_a_low_roof_the_scene_does_not_draw_is_relit_as_the_ground_beside_it_when_it_shows_no_vegetation():
    # Sheds, porch roofs, carports: the LiDAR's roof rule finds them, the scene draws no building there, and
    # nothing relit them. With the ground round them relit they stood as dark holes, 1,245 in Media's frames
    # (the diff review's R-shadows-05). Hedges and smooth evergreens pass for roofs too, and those must stay
    # as they are; the photo's near-infrared band tells the two apart. Here boxes 12 and 13 lose their plans
    # (a low dark roof against block 11, most of it in the block's shadow; a small grey one wholly in a
    # shadow), and three more things are not drawn:
    shed = (-50.0, -18.3, -45.0, -15.3, 2.5)  # dark; the ground it stands on lies in box 2's shadow, its roof in the sun
    hedge = (-45.0, -31.0, -41.0, -27.0, 2.5)  # in box 2's shadow, green in the near-infrared
    tall = (-66.0, 41.0, -60.0, 45.0, 6.0)  # two storeys, in box 0's shadow: not low
    boxes = TOWN + [shed, hedge, tall]
    looks = {**TOWN_ROOFS, 14: {"color": ROOF_DARK}, 15: {"color": (40, 62, 38)}, 16: {"color": ROOF_MID}}
    scene = Scene((-100, -80, 100, 80), boxes, [SUN], roof_shade=True, roofs=looks)
    every = _plans(scene)
    plans = np.where(np.isin(every, (13, 14, 15, 16, 17)), 0, every)
    green = np.where(scene.kinds == shadows.VEGETATION, np.float32(0.30), np.float32(0.03))  # lawn, and paving and roofs
    green[every == 16] = 0.6
    cells, ok = scene.cells()
    # ... and a van that the LiDAR saw and the photo did not, parked on the same shaded paving as the shed
    van = (-57.0, -17.8, -52.0, -15.5)
    e0, n1 = scene.origin
    parked = (slice(int((n1 - van[3]) / RES), int((n1 - van[1]) / RES)), slice(int((van[0] - e0) / RES), int((van[2] - e0) / RES)))
    dsm, ground = scene.dsm.copy(), scene.ground.copy()
    dsm[parked], ground[parked] = GROUND_Z + 2.5, np.nan
    scene.dsm, scene.ground = dsm, ground
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    sun = [shadows.Sun(*SUN, None, None)]
    plain = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True)
    told = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True, ndvi=green)
    assert "roofs_not_drawn" not in plain.report
    van_cells = dsm[parked].size
    assert told.report["roofs_not_drawn"] == {
        "pieces": 6, "cells": int((every >= 13).sum()) + van_cells, "low_without_vegetation": 4,
        "cells_of_them": int(np.isin(every, (13, 14, 15)).sum()) + van_cells, "of_them_shown_as_the_ground_beside_them": 1,
        "left_taller": 1, "left_with_vegetation": 1, "left_without_a_known_ndvi": 0}
    before = scene.rgb
    as_it_was, _ = shadows.relight(before, scene.grid, plain)
    relit, mask = shadows.relight(before, scene.grid, told)
    lum = shadows.luminance
    # without the band nothing of it is touched, as before
    for box in (TOWN[12], TOWN[13], shed, hedge, tall):
        on = _on_box(scene, box, 1.2)
        assert np.array_equal(as_it_was[on], before[on])
    # the small grey roof, wholly in a shadow: back at its colour, by the gain of the ground beside it
    on = _on_box(scene, TOWN[13], 0.8)
    assert scene.shade_share[on].min() == 1.0 and lum(before[on]).mean() < 0.55 * lum(scene.truth_lit[on]).mean()
    ratio = relit[on].astype(float).mean(axis=0) / scene.truth_lit[on].mean(axis=0)
    assert np.all(np.abs(ratio - 1.0) < 0.06), ratio
    assert np.percentile(mask[on], 5) > 200
    # the low dark roof: its shaded part comes out as its sunlit part, which is left
    shaded, lit = _halves(scene, _on_box(scene, TOWN[12]))
    assert shaded.sum() > 3000 and lit.sum() > 1000
    now = relit[shaded].mean(axis=0) / relit[lit].mean(axis=0)
    assert np.all(np.abs(now - 1.0) < 0.06), now
    assert np.abs(relit[lit].astype(int) - before[lit]).max() <= 2
    # the shed stands on shaded ground with its roof in the sun: what counts is what falls on the roof
    on = _on_box(scene, shed, 0.6)
    x, y = (int(v) for v in scene.grid.local_to_px(shed[0] - 1.5, (shed[1] + shed[3]) / 2.0))
    assert scene.shade_share[y, x] == 1.0 and mask[y, x] > 200, "the ground beside the shed is in shade, and relit"
    assert scene.shade_share[on].max() == 0.0 and lum(before[on]).mean() < 60.0
    assert np.array_equal(relit[on], before[on]) and not mask[on].any()
    # the van is not in the photo: the photo shows there what it shows beside it, shaded paving, and that is
    # relit with the paving beside it although the shadow passes under the van's top
    x0, y0 = (int(v) for v in scene.grid.local_to_px(van[0] + 0.6, van[3] - 0.6))
    x1, y1 = (int(v) for v in scene.grid.local_to_px(van[2] - 0.6, van[1] + 0.6))
    under = (slice(y0, y1), slice(x0, x1))
    assert (scene.shade_share[under] == 1.0).all() and np.array_equal(as_it_was[under], before[under])
    ratio = lum(relit[under]) / lum(scene.truth_albedo[under])
    assert abs(float(np.median(ratio)) - 1.0) < 0.05 and float(np.mean(mask[under] > 200)) > 0.9, np.median(ratio)
    # the hedge and the two-storey roof stay as they are, each in its shadow
    for box in (hedge, tall):
        on = _on_box(scene, box, 0.6)
        assert scene.shade_share[on].mean() > 0.9
        assert np.array_equal(relit[on], before[on]) and not mask[on].any()
    # the drawn roofs and the open ground come out as without the band
    drawn = shadows._dilate(scene.on_roof, 0) & ~_on_box(scene, TOWN[12], -1.5) & ~_on_box(scene, TOWN[13], -1.5)
    for box in (shed, hedge, tall):
        drawn &= ~_on_box(scene, box, -1.5)
    assert np.abs(relit[drawn].astype(int) - as_it_was[drawn]).max() <= 2
    # a piece the band says nothing of is left: no value on the grey roof's cells
    blind = green.copy()
    blind[every == 14] = np.nan
    unknown = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True,
                                  ndvi=blind)
    assert unknown.report["roofs_not_drawn"]["left_without_a_known_ndvi"] == 1
    assert unknown.report["roofs_not_drawn"]["low_without_vegetation"] == 3
    assert not unknown.kind[every == 14].any() and (told.kind[every == 14] > 0).all()
    with pytest.raises(ValueError, match="ndvi"):
        shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, ndvi=green[:-1])


def _lidar_short_on_the_north_side(scene, box, metres=1.0):
    """(dsm, ground, rows, cols): the scene's LiDAR with the northernmost `metres` of the box at the ground (a
    ground return and nothing over it: the plan is wider than the roof the LiDAR saw); rows, cols: those cells."""
    e0, n1 = scene.origin
    b0, c0, b1, c1 = box[:4]
    dsm, ground = scene.dsm.copy(), scene.ground.copy()
    rows = slice(int((n1 - c1) / RES), int((n1 - (c1 - metres)) / RES))
    cols = slice(int((b0 - e0) / RES), int((b1 - e0) / RES))
    dsm[rows, cols] = GROUND_Z
    ground[rows, cols] = GROUND_Z
    return dsm, ground, rows, cols


def test_ground_inside_a_plans_north_edge_is_no_flat_roof_in_its_own_buildings_shadow(town):
    scene, plans = town[:2]
    # The roof rule stops short of the eaves, and a plan may be wider than the roof the LiDAR saw: inside the
    # plan's north edge the LiDAR then shows the ground. The scene draws roof there and the photo shows the
    # north slope, dark by itself. Read as a flat roof 4 m down in the solid shadow of its own building, that
    # strip took the whole gain: 1.8 times the slope behind it on the 35 degree gable, whose north slope is
    # turned from the sun, and 1.47 times on the 20 degree one (the bright north fringe of RP-03 made again
    # by the roofs' own relighting: the diff review's R-shadows-02). Such a cell stands as high as the roof
    # beside it and has that roof's slope
    cells, ok = scene.cells()
    sun = [shadows.Sun(*SUN, None, None)]
    lum = shadows.luminance
    for i, share in ((8, 0.0), (9, _sun_share(20.0, False, *SUN))):
        b0, c0, b1, c1, h = TOWN[i]
        dsm, ground, rows, cols = _lidar_short_on_the_north_side(scene, TOWN[i])
        surf = shadows.surfaces(dsm, ground, dsm, RES, drawn=plans)
        assert not surf.roof[rows, cols].any() and (plans[rows, cols] == i + 1).all()
        assert (surf.receiver[rows, cols] > GROUND_Z + h - 0.1).all(), "the strip stands at the roof's height"
        assert surf.borrowed[rows, cols].all() and not surf.borrowed[rows.stop:rows.stop + 4, cols].any()
        model = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True)
        light = (model.roof_sun[rows, cols].astype(float) - 1.0) / 100.0
        assert np.abs(light - share).max() < 0.06, (i, light.min(), light.max(), share)  # the slope of the roof beside it
        assert not (model.roof_core[rows, cols] == 255).any(), "no solid shadow of its own building lies on it"
        relit, _ = shadows.relight(scene.rgb, scene.grid, model)
        strip = _box_slices(scene, b0 + 2.0, c1 - 0.85, b1 - 2.0, c1 - 0.15)  # the plan's northernmost metre
        behind = _box_slices(scene, b0 + 2.0, c1 - 3.0, b1 - 2.0, c1 - 1.5)  # the north slope behind it
        assert abs(lum(relit[strip]).mean() / lum(relit[behind]).mean() - 1.0) < 0.03, i
        assert abs(lum(relit[strip]).mean() / lum(scene.rgb[strip]).mean() - 1.0) < 0.03, i
    # ... and so has a cell of that strip where the pulse hit the wall on its way down (one return 2.5 m up,
    # under the eaves): it stands where it was hit, in the shadow of its own roof, and has no step of its own
    # to a neighbour. It takes the light of the slope beside it, turned from the sun, and is left like it
    b0, c0, b1, c1, h = TOWN[8]
    dsm, ground, rows, cols = _lidar_short_on_the_north_side(scene, TOWN[8])
    hits = (rows.stop - 1, slice(cols.start + 2, cols.stop - 2, 4))
    dsm[hits], ground[hits] = GROUND_Z + 2.5, np.nan
    surf = shadows.surfaces(dsm, ground, dsm, RES, drawn=plans)
    assert not surf.roof[hits].any() and not surf.borrowed[hits].any() and np.allclose(surf.receiver[hits], GROUND_Z + 2.5)
    model = shadows.build_model(cells, ok, surf, scene.kinds, sun, RES, scene.origin, roofs=plans, relight_roofs=True)
    assert (model.roof_sun[hits] <= 7).all(), model.roof_sun[hits]
    assert not (model.roof_core[rows, cols] == 255).any(), "no solid shadow of its own building lies on the strip"


def test_a_plan_cell_that_shows_the_ground_takes_the_height_of_its_own_plans_roof():
    # Plan 1: a roof 6 m up whose northernmost three cells show the ground, with a lower flat part (3 m) on
    # its east side and a hole without a return; plan 2: a roof 9 m up against plan 1's west side
    shape = (60, 80)
    ground = np.full(shape, GROUND_Z, np.float32)
    dsm = ground.copy()
    plans = np.zeros(shape, np.int32)
    plans[20:40, 20:40], plans[23:40, 40:50], plans[20:40, 10:20] = 1, 1, 2
    dsm[23:40, 20:40], dsm[23:40, 40:50], dsm[20:40, 10:20] = GROUND_Z + 6.0, GROUND_Z + 3.0, GROUND_Z + 9.0
    seen_ground = np.ones(shape, bool)
    seen_ground[23:40, 20:40] = seen_ground[23:40, 40:50] = seen_ground[20:40, 10:20] = False
    dsm[30:33, 28:31] = np.nan  # a patch of the roof that swallowed the pulse
    lidar_ground = np.where(seen_ground, ground, np.nan).astype(np.float32)
    plain = shadows.surfaces(dsm, lidar_ground, dsm, RES)
    assert plain.borrowed is None and np.allclose(plain.receiver[20:23, 20:40], GROUND_Z)
    surf = shadows.surfaces(dsm, lidar_ground, dsm, RES, drawn=plans)
    strip = (slice(20, 23), slice(20, 40))
    assert np.allclose(surf.receiver[strip], GROUND_Z + 6.0), "the roof of its own plan, not the neighbour's 9 m"
    assert np.allclose(surf.receiver[30:33, 28:31], GROUND_Z + 6.0, atol=0.01), "a cell without a return, as before"
    assert np.allclose(surf.receiver[23:40, 40:50], GROUND_Z + 3.0), "a lower roof keeps its height: shadows fall on it"
    assert np.allclose(surf.receiver[20:40, 10:20], GROUND_Z + 9.0)
    borrowed = np.zeros(shape, bool)
    borrowed[strip] = borrowed[30:33, 28:31] = True
    assert np.array_equal(surf.borrowed, borrowed)
    # what throws the shadows is as it was, and so is everything off the plans
    for name in ("ground", "height", "roof", "solid", "loose", "dense"):
        assert np.array_equal(getattr(surf, name), getattr(plain, name)), name
    assert np.array_equal(surf.receiver[plans == 0], plain.receiver[plans == 0])
    # a bool raster knows no plan from the next: beside the neighbour's wall the strip takes the higher roof
    merged = shadows.surfaces(dsm, lidar_ground, dsm, RES, drawn=plans > 0)
    assert np.allclose(merged.receiver[20:23, 24:40], GROUND_Z + 6.0) and merged.receiver[21, 20] == pytest.approx(GROUND_Z + 9.0)
    # a cell that holds two surfaces stands at the one that continues the roof beside it: the roof's edge
    # over a ground return (the eaves along the roof's east side), the roof under a branch 6 m over it
    lowest = dsm.copy()
    eaves = (slice(23, 40), 39)
    lowest[eaves], lidar_ground[eaves] = GROUND_Z + 0.3, GROUND_Z
    dsm[36, 25] = GROUND_Z + 12.0
    two = shadows.surfaces(dsm, lidar_ground, lowest, RES, drawn=plans)
    assert not two.roof[eaves].any() and np.allclose(two.receiver[eaves], GROUND_Z + 6.0) and not two.borrowed[eaves].any()
    assert two.receiver[36, 25] == pytest.approx(GROUND_Z + 6.0) and not two.borrowed[36, 25]
    assert np.array_equal(two.borrowed, borrowed)
    # a lower part of the building keeps its own height under a branch too, where the roof rule passes it over
    # (a rough one, every second cell 0.6 m higher) and the higher roof stands right beside the cell: what
    # lies under the branch is no ground, and the higher part's shadow on it is one to lift
    top, under = dsm.copy(), dsm.copy()
    under[36, 25] = GROUND_Z + 6.0
    rr, cc = np.mgrid[23:40, 40:50]
    top[23:40, 40:50] = under[23:40, 40:50] = GROUND_Z + 3.0 + 0.6 * ((rr + cc) % 2)
    twigs = [(25, 40), (29, 40), (33, 40), (27, 45), (31, 47)]
    for r, c in twigs:
        top[r, c] = GROUND_Z + 12.0
    rough = shadows.surfaces(top, np.where(seen_ground, ground, np.nan).astype(np.float32), under, RES, drawn=plans)
    for r, c in twigs:
        assert not rough.roof[r, c] and not rough.borrowed[r, c], (r, c)
        assert rough.receiver[r, c] == pytest.approx(float(under[r, c])), (r, c, rough.receiver[r, c])
    # a low thing beside a low roof is no step under it: a 1.6 m bin against a 2.4 m shed keeps its height
    low = ground.copy()
    low[50:54, 60:66], low[50:54, 66:68] = GROUND_Z + 2.4, GROUND_Z + 1.6
    shed = np.zeros(shape, np.int32)
    shed[50:54, 60:68] = 7
    seen_ground[50:54, 60:66] = False
    got = shadows.surfaces(low, np.where(seen_ground, ground, np.nan).astype(np.float32), low, RES, drawn=shed)
    assert np.allclose(got.receiver[50:54, 66:68], GROUND_Z + 1.6) and not got.borrowed.any()


def test_the_edge_of_a_shadow_on_a_roof_is_soft_and_the_ground_is_relit_as_without(town):
    scene, plans, model, relit, mask, plain = town
    truth = shadows.luminance(scene.truth_lit)
    # along the outline of the shadow on the low light roof: no dark line, no bright one
    on = _on_box(scene, TOWN[6], 1.0)
    outline = on & shadows._dilate((scene.shade_share > 0.05) & (scene.shade_share < 0.95), 2)
    assert outline.sum() > 1000
    ratio = shadows.luminance(relit[outline]) / truth[outline]
    assert abs(np.median(ratio) - 1.0) < 0.04 and np.percentile(ratio, 3) > 0.85 and np.percentile(ratio, 97) < 1.12, (
        np.median(ratio), np.percentile(ratio, [3, 97]))
    assert np.percentile(shadows.luminance(scene.rgb[outline]) / truth[outline], 20) < 0.7
    # without relight_roofs no roof pixel changes; with it the ground comes out as without
    plain_relit, plain_mask = shadows.relight(scene.rgb, scene.grid, plain)
    whole = ~shadows._dilate(~scene.on_roof, 1)  # pixels that are all roof
    assert np.array_equal(plain_relit[whole], scene.rgb[whole]) and not plain_mask[whole].any()
    ground = ~shadows._dilate(scene.on_roof, 1)
    assert np.array_equal(relit[ground], plain_relit[ground]) and np.array_equal(mask[ground], plain_mask[ground])
    # roofs too come out the same in small blocks (no seams), and at half strength half-way
    blocks, _ = shadows.relight(scene.rgb, scene.grid, model, block_px=200)
    assert np.abs(blocks.astype(int) - relit.astype(int)).max() <= 2
    half, _ = shadows.relight(scene.rgb, scene.grid, model, strength=0.5)
    shaded, lit = _halves(scene, on)
    a, b, c = (float(x[shaded].mean()) for x in (scene.rgb, half, relit))
    assert a < b < c and abs((b - a) / (c - a) - 0.4) < 0.15  # half the shade fraction: 1 / (1 - 0.5 (1 - 1 / g))


def test_a_roofs_lighter_shade_is_lifted_to_the_roofs_own_colour_and_no_further():
    # A roof sees more sky than the ground between buildings: its shade is lighter than the ground's, whose
    # gain would carry it past the roof's own colour. Here the shadows on the two low roofs take only three
    # quarters of their direct light. Judged by its sunlit part, each roof comes out even, and its colour too
    looks = {**TOWN_ROOFS, 6: {"color": ROOF_LIGHT, "shade": 0.75}, 12: {"color": ROOF_DARK, "shade": 0.75}}
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=looks)
    cells, ok = scene.cells()
    plans = _plans(scene)
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans > 0)
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    relit, mask = shadows.relight(scene.rgb, scene.grid, model)
    for box in (TOWN[6], TOWN[12]):
        shaded, lit = _halves(scene, _on_box(scene, box))
        was = scene.rgb[shaded].mean(axis=0) / scene.rgb[lit].mean(axis=0)
        assert 0.5 < was[1] < 0.7, "three quarters of the shade of the ground"
        now = relit[shaded].mean(axis=0) / relit[lit].mean(axis=0)
        assert np.all(np.abs(now - 1.0) < 0.05), now  # the ground's gain alone would leave it a third too bright
        assert abs((now[2] / now[0]) - 1.0) < 0.05
        # held back by the roof's own colour, the roof keeps its grain: the photo's noise, times the gain applied
        grain = np.std(shadows.luminance(relit[shaded]))
        assert 1.2 * np.std(shadows.luminance(scene.rgb[shaded])) < grain < 3.0 * np.std(shadows.luminance(scene.rgb[shaded]))
        assert 100 < np.median(mask[shaded]) < 230, "less than full shade"


def test_a_roofs_shade_as_blue_as_the_grounds_and_lighter_is_held_at_the_roofs_own_colour():
    # The shade on the two low roofs is as blue as the ground's here and a quarter lighter in every channel
    # (a roof sees more of the sky than a yard between walls). Every pixel of it reads as full shade, and the
    # ground's gain carries it a third past the roof's own colour: the dark roof's shaded half came out 28 %
    # brighter than its sunlit half. No roof is relit past its own colour in the sun
    light = tuple(0.75 * g for g in GAIN)
    looks = {**TOWN_ROOFS, 6: {"color": ROOF_LIGHT, "gain": light}, 12: {"color": ROOF_DARK, "gain": light}}
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=looks)
    cells, ok = scene.cells()
    plans = _plans(scene)
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans > 0)
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    relit, _ = shadows.relight(scene.rgb, scene.grid, model)
    for box in (TOWN[6], TOWN[12]):
        shaded, lit = _halves(scene, _on_box(scene, box))
        was = scene.rgb[shaded].mean(axis=0) / scene.rgb[lit].mean(axis=0)
        assert np.all(np.abs(was * GAIN - 1.0 / 0.75) < 0.05), "a quarter lighter than the ground's shade, and as blue"
        now = relit[shaded].mean(axis=0) / relit[lit].mean(axis=0)
        assert np.all(np.abs(now - 1.0) < 0.05), now
        # the limit holds the mean of the shaded pixels around, not every pixel: the roof keeps its grain
        grain = [float(np.std(shadows.luminance(a[shaded])) / np.mean(shadows.luminance(a[shaded])))
                 for a in (scene.rgb, relit)]
        assert grain[1] > 0.7 * grain[0], grain


def test_a_roof_whose_shade_is_deeper_than_the_grounds_is_lifted_by_its_own_gain():
    # The gain of a roof's shade was the paving's, measured on the rims of the ground's shadows, where shade
    # is lightest. Under a tall wall a roof sees less sky than that: with one colour per roof and the paving's
    # gain, relit shadows on Media's roofs ended at 0.85 of the sunlit roof beside them in the median (the
    # diff review's R-shadows-03). Here the shade on the two low roofs is 1.3 times as deep as the ground's;
    # each has sunlit cells and shaded ones, and measures its own gain
    deep = tuple(1.3 * g for g in GAIN)
    looks = {**TOWN_ROOFS, 6: {"color": ROOF_LIGHT, "gain": deep}, 12: {"color": ROOF_DARK, "gain": deep}}
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=looks)
    cells, ok = scene.cells()
    plans = _plans(scene)
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    numbers = model.report["roofs_relit"]
    want = (1.3 * np.dot(shadows.LUMA, GAIN) - 1.0) / (np.dot(shadows.LUMA, GAIN) - 1.0)  # of the paving's gain less 1
    assert (numbers["roofs_with_a_gain_of_their_own"] >= 2
            and numbers["their_gain_over_the_grounds_p25_p50_p75"][2] == pytest.approx(want, abs=0.08))
    for i in (6, 12):
        got = model.roof_gain[plans == i + 1].astype(float) / shadows.ROOF_GAIN_UNIT
        assert got.min() == got.max() and got[0] == pytest.approx(want, abs=0.08), (i, got[0], want)
    assert not model.roof_gain[plans == 0].any() and not model.roof_gain[plans == 8].any(), (
        "none off the roofs, none without a shadow")
    relit, _ = shadows.relight(scene.rgb, scene.grid, model)
    for i in (6, 12):
        shaded, lit = _halves(scene, _on_box(scene, TOWN[i]))
        was = scene.rgb[shaded].mean(axis=0) / scene.rgb[lit].mean(axis=0)
        assert np.all(np.abs(was * np.asarray(deep) - 1.0) < 0.06), was
        now = relit[shaded].mean(axis=0) / relit[lit].mean(axis=0)
        assert np.all(np.abs(now - 1.0) < 0.05), (i, now)  # (with the paving's gain: 0.77)
        assert np.array_equal(relit[lit], scene.rgb[lit])


def test_on_a_roof_of_two_materials_a_shadow_is_lifted_to_the_colour_of_the_sunlit_roof_beside_it():
    # One colour per roof, the median of its well-lit cells: on a roof of two materials it is the larger
    # one's, and the shadow on the other was held under it (1,466 m2 of Media's roofs: R-shadows-03; a white
    # membrane with dark panels, a light half and a dark half). Here the low flat roof is dark east of
    # east 0 and light west of it, and the block's shadow lies across both: each part of it comes back to
    # the colour of the sunlit roof near it
    dark_part = (0.0, -28.0, 22.0, 0.0, ROOF_DARK)
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=TOWN_ROOFS, extras=[dark_part])
    cells, ok = scene.cells()
    plans = _plans(scene)
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    relit, _ = shadows.relight(scene.rgb, scene.grid, model)
    g = scene.grid
    gx, gy = np.meshgrid(np.arange(g.width) + 0.5, np.arange(g.height) + 0.5)
    e, n = g.px_to_local(gx, gy)
    on = _on_box(scene, TOWN[6])
    full = on & (scene.shade_share == 1.0) & ~shadows._dilate(scene.shade_share < 1.0, 4)
    band = full & (n > -16.5)  # the shadow's last few metres, within reach of the sunlit roof north of it
    lum = shadows.luminance
    # (4 m from where the two meet: nearer, the sunlit roof within reach is of both)
    for name, part, colour in (("light", e < -4.0, ROOF_LIGHT), ("dark", e > 4.0, ROOF_DARK)):
        where = band & part
        assert where.sum() > 60, (name, where.sum())
        was = float(lum(scene.rgb[where]).mean() / lum(np.asarray(colour, float)))
        now = relit[where].astype(float).mean(axis=0) / np.asarray(colour, float)
        assert was < 0.55 and np.all(np.abs(now - 1.0) < 0.08), (name, was, now)  # (the light part stayed at 0.48)
    # the sunlit parts of both are as they were
    sunlit = on & (scene.shade_share == 0.0) & ~shadows._dilate(scene.shade_share > 0.0, 8)
    assert sunlit.sum() > 3000 and np.array_equal(relit[sunlit], scene.rgb[sunlit])


def test_sunlit_roof_within_a_cast_outline_that_overshoots_is_left_alone(town):
    scene, plans, fitting = town[:3]
    # LiDAR and photo are years apart, and a cast outline is good to a metre at best. Here the two blocks
    # stand 1.5 m taller in the LiDAR than in the photo: on the low roofs their cast outlines reach 2.7 m
    # beyond the photo's shadows. Well inside a cast outline the ground's rule goes by the blueness of a
    # pixel's neighbourhood, so the sunlit pixels along the photo's edge were lifted with their blue
    # neighbours: a bright line, 5 % on average on the dark roof and 18 % for a tenth of its pixels. A pixel
    # as light as its own roof in the sun is in the sun
    dsm = scene.dsm.copy()
    dsm[np.isin(plans, (6, 12))] += 1.5  # boxes 5 and 11, whose shadows fall on the low roofs 6 and 12
    surf = shadows.surfaces(dsm, scene.ground, dsm, RES, drawn=plans > 0)
    cells, ok = scene.cells()
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    relit, _ = shadows.relight(scene.rgb, scene.grid, model)
    in_shade = scene.shade_share > 0.0
    for i in (6, 12):
        roof = plans == i + 1
        assert (model.roof_core[roof] == 255).sum() > (fitting.roof_core[roof] == 255).sum() + 40, "the outline overshoots"
        on = _on_box(scene, TOWN[i])
        sunlit = on & (scene.shade_share == 0.0)
        beside = sunlit & shadows._dilate(in_shade, 2)
        lifted = shadows.luminance(relit[beside]) / shadows.luminance(scene.rgb[beside])
        assert beside.sum() > 300 and lifted.mean() < 1.01 and np.percentile(lifted, 90) < 1.04, (
            lifted.mean(), np.percentile(lifted, 90))
        further = sunlit & ~shadows._dilate(in_shade, 2)
        assert np.abs(relit[further].astype(int) - scene.rgb[further]).max() <= 2
        # the shadow itself comes out as it does under an outline that fits
        shaded, lit = _halves(scene, on)
        now = relit[shaded].mean(axis=0) / relit[lit].mean(axis=0)
        assert np.all(np.abs(now - 1.0) < 0.05), now


def test_a_roofs_shade_that_is_less_blue_than_the_grounds_takes_no_yellow_cast():
    # The gain of each channel is measured on the ground: how much bluer shade is there. A shadow on a roof may
    # be less blue (a sunlit wall beside it, a branch's thin shadow whose colour the JPEG has smeared). Relit
    # with the ground's gains its blue came out a quarter short of its red. Judged by the roof's own colour,
    # a pixel's hue moves toward that colour and never past it
    warm = (2.4, 2.25, 2.1)  # as dark as the ground's shade in red, half as blue
    looks = {**TOWN_ROOFS, 6: {"color": ROOF_LIGHT, "gain": warm}, 12: {"color": ROOF_DARK, "gain": warm}}
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=looks)
    cells, ok = scene.cells()
    plans = _plans(scene)
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans > 0)
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    relit, _ = shadows.relight(scene.rgb, scene.grid, model)
    for box in (TOWN[6], TOWN[12]):
        shaded, lit = _halves(scene, _on_box(scene, box))
        sunlit, after = relit[lit].mean(axis=0), relit[shaded].mean(axis=0)
        assert abs((after[2] / after[0]) / (sunlit[2] / sunlit[0]) - 1.0) < 0.05, (after, sunlit)
        # (this shade is 7 % darker than the ground's gain lifts: the roof ends that much short of its sunlit part)
        assert 0.9 < shadows.luminance(after) / shadows.luminance(sunlit) < 1.02
    assert (GAIN[2] / warm[2]) / (GAIN[0] / warm[0]) < 0.8, "the ground's gains alone leave the blue a quarter short of the red"


def test_a_black_roof_without_returns_and_a_rough_one_stay_as_they_are():
    # A dark membrane swallows the LiDAR's pulse: half the cells of Media's largest black roof hold no return,
    # and their height read as the ground's. Every such cell lay "in the shadow" of its neighbours 14 m up,
    # the roof had no sunlit cell left to be judged by, and came out speckled grey. And a rough roof (plant,
    # ballast, the LiDAR's ripple) throws specks of "shadow" on itself. Both roofs stand in the sun here
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=TOWN_ROOFS)
    rng = np.random.default_rng(21)
    plans = _plans(scene)
    dsm, ground = scene.dsm.copy(), scene.ground.copy()
    black = plans == 8  # box 7: the dark flat roof in the sun, 5 m up
    dsm[black & (rng.random(dsm.shape) < 0.5)] = np.nan  # no return at all from half of its cells
    rough = plans == 1  # box 0: a light roof 9 m up
    spikes = rough & (rng.random(dsm.shape) < 0.3)
    dsm[spikes] += rng.uniform(0.4, 1.2, dsm.shape).astype(np.float32)[spikes]
    low = np.where(np.isnan(dsm), np.nan, dsm).astype(np.float32)
    surf = shadows.surfaces(dsm, ground, low, RES, drawn=plans > 0)
    assert (surf.receiver[black] > GROUND_Z + 4.5).all(), "a cell without a return stands as high as the roof around it"
    assert not surf.roof[black].all() and not surf.roof[rough].all(), "the roof rule alone does not find these roofs whole"
    cells, ok = scene.cells()
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    relit, mask = shadows.relight(scene.rgb, scene.grid, model)
    for box in (TOWN[7], TOWN[0]):
        on = _on_box(scene, box, 0.5)
        assert scene.shade_share[on].max() == 0.0
        moved = np.abs(relit[on].astype(int) - scene.rgb[on]).max(axis=1)
        assert np.mean(moved > 0) < 0.002 and moved.max() <= 3, (box, np.mean(moved > 0), moved.max())
    # and each still has its own colour in the sun to be judged by
    assert model.roof_lit[black].any(axis=1).all() and model.roof_lit[rough].any(axis=1).all()
    # nor does the model take either roof to lie in shade: what is narrower than three cells is no shadow to
    # lift (with the specks counted, nine tenths of the rough roof's cells were shadow outline, where every
    # dark and blue pixel of a roof's own texture is taken for shade)
    assert (model.roof_core[rough] > 0).mean() < 0.05 and not (model.roof_core[black] > 0).any()


def test_a_rippled_roof_in_a_shadow_is_relit_without_black_specks():
    # The LiDAR's ripple on a flat roof (a few centimetres between half-metre cells) and its vents read as
    # slopes; a cell that reads as turned from the sun gets no gain. Left dark one by one inside a relit
    # shadow, such cells were black specks. A cell's slope is judged with the cells around it
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=TOWN_ROOFS)
    rng = np.random.default_rng(31)
    plans = _plans(scene)
    dsm = scene.dsm.copy()
    low = plans == 7  # box 6: the low light roof, half in its neighbour's shadow
    dsm[low] += rng.normal(0.0, 0.06, dsm.shape).astype(np.float32)[low]
    vents = low & (rng.random(dsm.shape) < 0.04)
    dsm[vents] += rng.uniform(0.4, 0.9, dsm.shape).astype(np.float32)[vents]
    surf = shadows.surfaces(dsm, scene.ground, dsm, RES, drawn=plans > 0)
    cells, ok = scene.cells()
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    relit, _ = shadows.relight(scene.rgb, scene.grid, model)
    shaded, lit = _halves(scene, _on_box(scene, TOWN[6]))
    level = np.median(shadows.luminance(relit[lit]))
    ratio = shadows.luminance(relit[shaded]) / level
    assert abs(np.median(ratio) - 1.0) < 0.05 and np.percentile(ratio, 2) > 0.85, (
        np.median(ratio), np.percentile(ratio, [1, 2, 5]))
    assert np.mean(ratio < 0.7) < 0.003


def _bare_tree_over(scene, dsm, box, crown, rgb, lace=0.7):
    """A bare tree south of a roof: `crown` (e0, n0, e1, n1, height) becomes bulky in the LiDAR (dsm, with its
    ground returns kept: a bare crown lets the pulse through), and where its shadow falls on the box's flat roof
    the photo gets a lace of branch shadows, two pixels in six, each taking `lace` of the direct light. Returns
    (on the lace's lines, between them): photo pixels of that roof in the crown's shadow."""
    e0, n1 = scene.origin
    rows = slice(int((n1 - crown[3]) / RES), int((n1 - crown[1]) / RES))
    cols = slice(int((crown[0] - e0) / RES), int((crown[2] - e0) / RES))
    dsm[rows, cols] = GROUND_Z + crown[4]
    g = scene.grid
    gx, gy = np.meshgrid(np.arange(g.width) + 0.5, np.arange(g.height) + 0.5)
    e, n = g.px_to_local(gx, gy)
    b0, c0, b1, c1, h = box
    on = (e > b0 + 0.8) & (e < b1 - 0.8) & (n > c0 + 0.8) & (n < c1 - 0.8)
    under = on & _ray_hits(e, n, [crown], *SUN, z=h)
    lines = under & ((np.arange(g.width)[None, :] + np.arange(g.height)[:, None]) % 6 < 2)
    rgb[lines] = np.clip(np.rint(rgb[lines] * (1.0 - lace * (1.0 - 1.0 / np.asarray(GAIN)))), 0, 255).astype(np.uint8)
    return lines, under & ~lines


def test_the_shade_of_bare_trees_on_a_roof_is_lifted_by_what_it_took():
    # Only a looser shadow speaks here (a bare crown throws a lace, and the LiDAR cannot say how dark it is).
    # On a roof with a colour of its own in the sun the photo is asked pixel by pixel: dark and blue against
    # that colour is shade, and gets back what it lost. A dark thing on the roof that is not blue stays dark
    scene = Scene((-100, -80, 100, 80), TOWN, [SUN], roof_shade=True, roofs=TOWN_ROOFS)
    dsm, rgb = scene.dsm.copy(), scene.rgb.copy()
    # box 7, the dark flat roof in the sun: a crown over its southern half; the rest of the roof stays well lit
    lines7, between7 = _bare_tree_over(scene, dsm, TOWN[7], (22.0, 6.0, 36.0, 18.0, 13.0), rgb)
    # box 1, a dark roof 6 m up: a crown that shades all of it, so that it has no well-lit cell
    lines1, between1 = _bare_tree_over(scene, dsm, TOWN[1], (-40.0, 10.0, -8.0, 28.0, 30.0), rgb)
    assert lines7.sum() > 800 and between7.sum() > 1500 and lines1.sum() > 1500
    whole1 = _on_box(scene, TOWN[1], 0.8)
    assert (lines1 | between1)[whole1].mean() > 0.97, "the second roof lies under its tree all over"
    skylight = _box_slices(scene, 26.0, 21.5, 28.0, 23.5)  # a dark skylight under the first crown, not blue
    rgb[skylight] = (24, 23, 21)
    plans = _plans(scene)
    surf = shadows.surfaces(dsm, scene.ground, dsm, RES, drawn=plans > 0)
    cells = np.nan_to_num(photogrid.mosaic_to_lidar(rgb, scene.grid, scene.origin, scene.shape, method="bilinear"))
    ok = np.ones(scene.shape, bool)
    model = shadows.build_model(cells, ok, surf, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin, roofs=plans,
                                relight_roofs=True)
    numbers = model.report["roofs_relit"]
    assert numbers["roofs_judged_by_their_brightest_cells"] == 1
    assert numbers["roof_cells_in_looser_shade_judged_by_the_photo"] > 500
    relit, mask = shadows.relight(rgb, scene.grid, model)
    for lines, between in ((lines7, between7), (lines1, between1)):
        was = rgb[lines].mean() / rgb[between].mean()
        now = relit[lines].mean() / relit[between].mean()
        assert was < 0.72, was
        assert now > 0.5 * (1.0 + was), (was, now)  # at least half of what the lines took is back
        assert now < 1.05
        # the roof between the lines is left: it is its colour in the sun
        assert abs(relit[between].mean() / rgb[between].mean() - 1.0) < 0.04
    assert relit[skylight].mean() < 1.15 * rgb[skylight].mean(), "a dark thing that is not blue is no shade"
    # A tree's shadow is good to a metre at best. On a roof judged by its own colour the shade a cell past the
    # marked cells is still lifted, the photo deciding: with the outermost marked cells of the looser shadows
    # taken off the model, the lace on them gets back over a third of what it got with them (0.55 of it: the
    # zone fades out over a cell and a half; ending at the marked cells it would be 0.04)
    ring = (model.roof_core == shadows.ROOF_MAYBE) & ~shadows._erode(model.roof_core > 0, 1)
    short = model._replace(roof_core=np.where(ring, 0, model.roof_core).astype(np.uint8))
    less, _ = shadows.relight(rgb, scene.grid, short)
    there = lines7 & photogrid.lidar_to_mosaic(ring.astype(np.uint8), scene.origin, scene.grid, method="nearest", fill=0,
                                               res=RES).astype(bool)
    assert there.sum() > 40, there.sum()
    full, part = relit[there].mean() - rgb[there].mean(), less[there].mean() - rgb[there].mean()
    assert full > 5.0 and 0.33 * full < part < 0.9 * full, (full, part)
    # the same roofs, no trees in the LiDAR: nothing says shade there, and the lace stays
    treeless = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans > 0)
    bare = shadows.build_model(cells, ok, treeless, scene.kinds, [shadows.Sun(*SUN, None, None)], RES, scene.origin,
                               roofs=plans, relight_roofs=True)
    kept, _ = shadows.relight(rgb, scene.grid, bare)
    assert np.array_equal(kept[lines7], rgb[lines7])


# ---------------------------------------------------------------- roofs under two suns

SUN_WEST, SUN_EAST = (199.0, 28.8), (191.0, 30.3)  # the suns of two strips, as on Media: west of the seam, east of it


def _two_suns(bounds, boxes, roofs, seam_e, sub=2):
    """A town photographed in two strips, west of `seam_e` under SUN_WEST and east of it under SUN_EAST, with
    the shadows on its roofs: two paintings of the same boxes joined at the seam (the painter itself shades
    roofs under one sun only). Returns (scene, rgb, shade_share, truth_lit, cells, strips): `scene` holds the
    LiDAR and the grid; strips is the other step's raster, 7 west and 3 east."""
    west = Scene(bounds, boxes, [SUN_WEST], roof_shade=True, roofs=roofs, sub=sub)
    east = Scene(bounds, boxes, [SUN_EAST], roof_shade=True, roofs=roofs, sub=sub)
    g = west.grid
    gx, gy = np.meshgrid(np.arange(g.width) + 0.5, np.arange(g.height) + 0.5)
    pe, _ = g.px_to_local(gx, gy)
    is_west = pe < seam_e
    rgb = np.where(is_west[..., None], west.rgb, east.rgb)
    share = np.where(is_west, west.shade_share, east.shade_share)
    truth = np.where(is_west[..., None], west.truth_lit, east.truth_lit)
    cells = np.nan_to_num(photogrid.mosaic_to_lidar(rgb, g, west.origin, west.shape, method="bilinear"))
    cols_e = west.origin[0] + (np.arange(west.shape[1]) + 0.5) * RES
    strips = np.broadcast_to(np.where(cols_e < seam_e, 7, 3).astype(np.int32), west.shape)
    return west, rgb, share, truth, cells, strips


def test_roofs_in_two_strips_take_each_its_own_strips_sun():
    # What the scene build runs: two strips, the lean model's strip raster, and roofs to relight. A town in
    # each strip; in each a gable whose ridge runs north-south (35 degrees: its slopes get 1.16 and 0.48 of
    # flat ground's light under the western sun, 1.01 and 0.63 under the eastern one, where a ridge that runs
    # east-west cannot tell the two suns apart) and two low roofs half in a neighbour's shadow
    boxes = [(b0 + de, c0, b1 + de, c1, h) for de in (-105.0, 105.0) for b0, c0, b1, c1, h in TOWN]
    one = {**TOWN_ROOFS, 9: {"color": ROOF_MID, "pitch": 35.0, "ridge": "ns"}}
    looks = {**one, **{k + len(TOWN): v for k, v in one.items()}}
    scene, rgb, share, truth, cells, strips = _two_suns((-210, -80, 210, 80), boxes, looks, 0.0)
    plans = _plans(scene)
    found = [shadows.Sun(*SUN_EAST, None, None), shadows.Sun(*SUN_WEST, None, None)]  # by azimuth, as find_suns orders them
    surf = shadows.surfaces(scene.dsm, scene.ground, scene.dsm, RES, drawn=plans)
    ok = np.ones(scene.shape, bool)
    model = shadows.build_model(cells, ok, surf, scene.kinds, found, RES, scene.origin, roofs=plans, strips=strips,
                                relight_roofs=True)
    assert model.report["strips_given"]["sun_of_strip"] == {"3": 0, "7": 1}
    assert model.report["strips_given"]["strips_without_enough_shadows"] == []
    relit, _ = shadows.relight(rgb, scene.grid, model)
    lum = shadows.luminance
    col_e = scene.origin[0] + (np.arange(scene.shape[1]) + 0.5) * RES
    row_n = scene.origin[1] - (np.arange(scene.shape[0]) + 0.5) * RES
    px, py = scene.grid.local_to_px(*np.meshgrid(col_e, row_n))
    painted = share[np.clip(py.astype(int), 0, share.shape[0] - 1), np.clip(px.astype(int), 0, share.shape[1] - 1)]  # per cell
    for off, sun in ((0, SUN_WEST), (len(TOWN), SUN_EAST)):
        # each slope of the gable gets the light of its own strip's sun (the other sun's is 0.15 off)
        b0, c0, b1, c1, _ = boxes[9 + off]
        mid = (b0 + b1) / 2.0
        for aspect, side in ((270.0, (col_e > b0 + 2.0) & (col_e < mid - 2.0)), (90.0, (col_e > mid + 2.0) & (col_e < b1 - 2.0))):
            got = (model.roof_sun[(plans == 10 + off) & side[None, :]].astype(float) - 1.0) / 100.0
            want = _slope_share(35.0, aspect, *sun)
            assert abs(float(np.median(got)) - want) < 0.05, (off, aspect, float(np.median(got)), want)
        # every low roof half in a neighbour's shadow comes out even, under the shadow of its own strip's sun
        for i in (6, 12):
            on = _on_box(scene, boxes[i + off])
            shaded = on & (share == 1.0) & ~shadows._dilate(share < 1.0, 5)
            lit = on & (share == 0.0) & ~shadows._dilate(share > 0.0, 8)
            ratio = lum(relit[shaded]) / lum(truth[shaded])
            assert shaded.sum() > 2000 and float(np.median(lum(rgb[shaded]) / lum(truth[shaded]))) < 0.6
            assert abs(float(np.median(ratio)) - 1.0) < 0.05 and np.percentile(ratio, 5) > 0.85, (
                off, i, np.percentile(ratio, [5, 50]))
            assert np.array_equal(relit[lit], rgb[lit])
            # ... and the solid shadow the model puts on it is the one its own strip's sun casts: under the other
            # sun the outline lies up to 2.3 m aside (the looser shadow would still lift what the photo shows)
            roof = plans == i + 1 + off
            solid = model.roof_core[roof & (painted == 1.0)]
            assert (solid >= round(shadows.CORE_EDGE * 255)).mean() > 0.97, (off, i, (solid >= 64).mean())
            assert (model.roof_core[roof & (painted == 0.0)] == 255).mean() < 0.005
    # without the strip raster the photo's own votes draw the seam, and within 30 m of it a roof is in a solid
    # shadow where every strip's sun casts one: the gable beside the seam still has its shadow
    own = shadows.build_model(cells, ok, surf, scene.kinds, found, RES, scene.origin, roofs=plans, relight_roofs=True)
    beside = (plans == 10) & ~own.sure
    assert beside.sum() > 1000 and (own.roof_core[beside] == 255).sum() > 100
    assert (own.roof_core[beside] == 255).sum() <= (model.roof_core[beside] == 255).sum()


def test_a_strip_with_few_shadows_takes_the_sun_that_is_left_and_the_report_says_so():
    # match_strips gave a strip the sun with the most votes however few they were. The town cut at east 4: the
    # east strip holds five low roofs and 53 cells where the two suns' shadows differ, 13 votes of them for
    # the western sun, and it took that one without a word (the diff review's R-shadows-07). A strip without
    # STRIP_MIN_CELLS such cells, or with a margin under STRIP_MIN_MARGIN, is not sure of its sun: the only
    # such strip takes the sun the sure strips leave, and the report and the log say how it was decided
    import json

    scene, rgb, share, truth, cells, strips = _two_suns((-100, -80, 100, 80), TOWN, TOWN_ROOFS, 4.0)
    surf = scene.surfaces()
    ok = np.ones(scene.shape, bool)
    lum, open_ = shadows.luminance(cells), shadows.open_ground(surf, ok)
    found = [shadows.Sun(*SUN_EAST, None, None), shadows.Sun(*SUN_WEST, None, None)]
    evidence = {}
    label, sun_of = shadows.match_strips(strips, surf, found, lum, open_, RES, evidence=evidence)
    assert sun_of == {7: 1, 3: 0} and np.array_equal(label, np.where(strips == 7, 1, 0))
    west, east = evidence[7], evidence[3]
    assert west["sure"] and west["by"] == "its shadows" and west["sun"] == 1
    assert west["cells"] >= shadows.STRIP_MIN_CELLS and west["margin"] > 1.0
    assert not east["sure"] and east["by"] == "the sun that is left" and east["sun"] == 0
    assert 20 < east["cells"] < shadows.STRIP_MIN_CELLS and east["votes"][0] < east["votes"][1], (
        "its few votes were for the wrong sun")
    said = []
    model = shadows.build_model(cells, ok, surf, scene.kinds, found, RES, scene.origin, strips=strips, log=said.append)
    given = model.report["strips_given"]
    assert given["sun_of_strip"] == {"3": 0, "7": 1} and given["strips_without_enough_shadows"] == ["3"]
    assert given["evidence"]["3"] == east and given["evidence"]["7"] == west
    assert any("WARNING" in line and "strip 3" in line for line in said)
    json.dumps(model.report)
    # two strips that are not sure: neither can take what the other leaves, and each keeps the votes it has
    split = np.where(strips == 3, np.where(np.arange(scene.shape[0])[:, None] < scene.shape[0] // 2, 3, 5), 7)
    evidence = {}
    _, sun_of = shadows.match_strips(split, surf, found, lum, open_, RES, evidence=evidence)
    assert (not evidence[3]["sure"] and not evidence[5]["sure"]
            and {evidence[3]["by"], evidence[5]["by"]} <= {"its shadows", "the whole photo"})
    assert sun_of[7] == 1 and all(sun_of[k] == int(np.argmax(evidence[k]["votes"]))
                                  for k in (3, 5) if evidence[k]["by"] == "its shadows")


# ---------------------------------------------------------------- a strip map made elsewhere


def test_a_strip_raster_from_elsewhere_is_the_label_whatever_the_shadows_vote(two_strips):
    scene, suns = two_strips  # west of east 30 the sun stood at 199.0 / 28.8 (suns[0]), east of it at 191.0 / 30.3
    cells, ok = scene.cells()
    surf = scene.surfaces()
    lum = shadows.luminance(cells)
    open_ = shadows.open_ground(surf, ok)
    found = [shadows.Sun(*suns[1], None, None), shadows.Sun(*suns[0], None, None)]  # by azimuth, as find_suns orders them
    cols_e = scene.origin[0] + (np.arange(scene.shape[1]) + 0.5) * RES
    # the other step's numbers follow no order of ours: 7 is its western strip, 3 its eastern one
    true_map = np.broadcast_to(np.where(cols_e < 30.0, 7, 3).astype(np.int32), scene.shape)
    label, sun_of = shadows.match_strips(true_map, surf, found, lum, open_, RES)
    assert sun_of == {7: 1, 3: 0}, "each strip takes the sun whose shadows the photo shows on it"
    assert np.array_equal(label, np.where(true_map == 7, 1, 0)) and label.dtype == np.uint8
    # a seam drawn 90 m west of where the shadows put it: the strips keep their suns (the votes of the whole
    # strip), and every cell takes its strip's, also the 90 m where the photo shows the other sun's shadows
    moved = np.broadcast_to(np.where(cols_e < -60.0, 7, 3).astype(np.int32), scene.shape)
    model = shadows.build_model(cells, ok, surf, scene.kinds, found, RES, scene.origin, strips=moved)
    assert model.report["strips_given"]["sun_of_strip"] == {"3": 0, "7": 1}
    assert np.array_equal(model.label, np.where(moved == 7, 1, 0)), "no cell is given another strip: no islands"
    own = shadows.build_model(cells, ok, surf, scene.kinds, found, RES, scene.origin)
    between = (cols_e > -40.0) & (cols_e < 10.0)
    assert np.mean(own.label[:, between] == 1) > 0.98 and not (model.label[:, between] == 1).any()
    # sure is False within 30 m of the seam handed in, and nowhere else
    assert not model.sure[:, np.abs(cols_e + 60.0) < 20.0].any() and model.sure[:, np.abs(cols_e + 60.0) > 45.0].all()
    # a third strip without a single shadow, beside two that are sure: no sun is left for it, and it takes the
    # one the whole photo votes for (the western strip is the larger); the evidence says so
    corner = np.array(true_map)
    corner[:10, :10] = 9
    evidence = {}
    _, sun_of3 = shadows.match_strips(corner, surf, found, lum, open_, RES, evidence=evidence)
    assert sun_of3 == {3: 0, 7: 1, 9: 1} and evidence[9] == {"sun": 1, "cells": 0, "votes": [0.0, 0.0], "margin": 0.0,
                                                             "sure": False, "by": "the whole photo"}
    assert evidence[7]["sure"] and evidence[3]["sure"] and evidence[7]["cells"] > 1000 and evidence[3]["margin"] > 0.5
    # one sun: nothing to match; a raster of the wrong shape is refused
    label1, sun_of1 = shadows.match_strips(true_map, surf, found[:1], lum, open_, RES)
    assert not label1.any() and sun_of1 == {3: 0, 7: 0}
    with pytest.raises(ValueError, match="strip raster"):
        shadows.match_strips(true_map[:, :-1], surf, found, lum, open_, RES)


def test_near_a_seam_only_shade_that_every_strips_sun_casts_is_solid(two_strips):
    scene, suns = two_strips
    cells, ok = scene.cells()
    surf = scene.surfaces()
    found = [shadows.Sun(*suns[1], None, None), shadows.Sun(*suns[0], None, None)]
    label, sure, shade, thick, loose = shadows.cast_shadows(surf, found, shadows.luminance(cells),
                                                            shadows.open_ground(surf, ok), RES)
    casts = [shadows.cast(surf.solid, sun.azimuth, sun.elevation, RES) - surf.ground > shadows.SHADE_TOL_M for sun in found]
    assert (~sure).sum() > 20000 and (casts[0] != casts[1])[~sure].sum() > 1000
    # in doubt, a cell is in solid shade only if it is under either sun; elsewhere its own strip's sun decides
    assert np.array_equal(shade[~sure], (casts[0] & casts[1])[~sure])
    for k in (0, 1):
        mine = sure & (label == k)
        assert np.array_equal(shade[mine], casts[k][mine])
    # the looser shadows hold there where any sun casts them (they are cast on every second cell)
    either = (casts[0] | casts[1]) & ~sure
    assert np.mean(loose[either]) > 0.9 and np.mean(shade[either]) < 0.9


# ---------------------------------------------------------------- white: the cap and the knee


def test_nothing_is_relit_past_the_cap():
    # shade_fraction holds a relit pixel under `cap` times the sunlit level of its ground: twice by default
    # (white paint and white cars are about twice as light as paving), the level itself for a roof judged by
    # its own colour in the sun
    h, w = 60, 90
    gain = np.broadcast_to(np.asarray(GAIN, np.float32), (h, w, 3)).copy()
    lit = np.broadcast_to(np.asarray(ASPHALT, np.float32), (h, w, 3)).copy()
    kind = np.full((h, w), shadows.PAVED, np.uint8)
    ones = np.ones((h, w), np.float32)
    rgb = lit / gain  # paving in full shade
    rgb[10:50, 10:40] = np.asarray((200, 200, 200), np.float32) / np.asarray(GAIN, np.float32)  # light concrete in the shade
    rgb[10:50, 50:80] = np.asarray((255, 255, 255), np.float32) / np.asarray(GAIN, np.float32)  # white paint in the shade
    level = float(shadows.luminance(np.asarray(ASPHALT, np.float32)))

    def relit(**kwargs):
        alpha = shadows.shade_fraction(rgb, kind, ones, ones, ones, gain, lit, **kwargs)
        return shadows.luminance(rgb / (1.0 - alpha[..., None] * (1.0 - 1.0 / gain)))

    out = relit()
    assert out[30, 25] == pytest.approx(200.0, rel=0.03), "under the cap: back to its own colour"
    assert out[30, 65] == pytest.approx(shadows.RELIT_CAP * level, rel=0.01), "white paint stops at the cap, short of 255"
    assert out[5, 5] == pytest.approx(level, rel=0.02)
    low = relit(cap=1.2)
    assert low[30, 25] == pytest.approx(1.2 * level, rel=0.01) and low[30, 65] == pytest.approx(1.2 * level, rel=0.01)
    assert low[5, 5] == pytest.approx(level, rel=0.02), "what ends under the cap is not held back"
    assert relit(cap=10.0)[30, 65] > 245.0
    # a cap that differs from pixel to pixel
    each = np.where(np.arange(w)[None, :] < 45, 1.2, 10.0).astype(np.float32) * ones
    mixed = relit(cap=each)
    assert mixed[30, 25] == pytest.approx(1.2 * level, rel=0.01) and mixed[30, 65] > 245.0
    # cap_px: the cap holds the mean of the shaded pixels around, so the surface keeps its grain under it
    rng = np.random.default_rng(12)
    grain = (1.0 + rng.normal(0.0, 0.05, (h, w))).astype(np.float32)
    rgb *= grain[..., None]
    flat, kept = relit(cap=1.2), relit(cap=1.2, cap_px=2)
    patch = (slice(15, 45), slice(15, 35))
    assert np.mean(kept[patch]) == pytest.approx(1.2 * level, rel=0.02)
    assert np.std(kept[patch]) > 3.0 * np.std(flat[patch])
    assert np.std(kept[patch]) == pytest.approx(0.05 * 1.2 * level, rel=0.25)


def test_what_relighting_carries_past_the_photos_white_is_bent_back_under_it(scene):
    # A light thing in shade times a gain of 2 to 3 passes what 8 bits hold: Media's photo had 43 pixels
    # with a channel at 255 before the step and 16,844 after it (the review's RP-18). The photo's own white
    # is the limit: from nine tenths of it on a relit pixel is bent toward it, all channels by one factor
    white = 210.0
    patch = (-63.0, 41.5, -56.0, 46.0)  # in the shadow of the first box, on paving
    town = Scene((-100, -80, 100, 80), BOXES, [SUN], extras=[(*patch, (236, 236, 240)),  # a light slab in the shade
                                                              (-90.0, 60.0, -86.0, 63.0, (252, 252, 252))])  # white, in the sun
    cells, ok = town.cells()
    sun = [shadows.Sun(*SUN, None, None)]
    model = shadows.build_model(cells, ok, town.surfaces(), town.kinds, sun, RES, town.origin, white=white)
    assert model.white == white and model.report["white_level"] == white
    measured = shadows.build_model(cells, ok, town.surfaces(), town.kinds, sun, RES, town.origin)
    assert 205.0 < measured.white < 256.0, "by default the white is measured on the photo handed in"
    bent, mask = shadows.relight(town.rgb, town.grid, model)
    plain, _ = shadows.relight(town.rgb, town.grid, model._replace(white=None))
    slab = _box_slices(town, patch[0] + 0.6, patch[1] + 0.6, patch[2] - 0.6, patch[3] - 0.6)
    assert (town.shade_share[slab] == 1.0).all() and mask[slab].min() > 200
    assert plain[slab].max(axis=2).mean() > white + 8.0, "without the knee the slab passes the photo's white"
    assert bent[slab].max() <= white + 1 and bent[slab].max(axis=2).mean() > shadows.KNEE_START * white
    # one factor for all channels: the slab keeps its hue
    hue_plain = plain[slab].reshape(-1, 3).mean(axis=0) / plain[slab].mean()
    hue_bent = bent[slab].reshape(-1, 3).mean(axis=0) / bent[slab].mean()
    assert hue_bent == pytest.approx(hue_plain, rel=0.01)
    # nothing under the knee's start changes, and nothing that was brighter than the white before is darkened
    below = plain.max(axis=2) < shadows.KNEE_START * white - 1.0
    assert np.array_equal(bent[below], plain[below])
    sunny = _box_slices(town, -89.5, 60.5, -86.5, 62.5)
    assert town.rgb[sunny].min() > 240 and np.array_equal(bent[sunny], town.rgb[sunny])
    assert (bent.max(axis=2) > white + 1).sum() <= (town.rgb.max(axis=2) > white + 1).sum()
    assert np.all(bent.astype(int) >= np.minimum(plain, town.rgb).astype(int) - 1)


# ---------------------------------------------------------------- the whole photo


def test_correct_runs_the_chain_on_an_areas_data(scene, monkeypatch):
    surf_ground = scene.ground
    layers = {"dsm": scene.dsm, "ground": surf_ground, "low": scene.dsm, "origin": scene.origin, "res": RES}
    monkeypatch.setattr(lidar, "load_layers", lambda cfg, members=None: {k: layers[k] for k in (*members, "origin", "res")})
    codes = np.where(scene.kinds == shadows.PAVED, 9, 5).astype(np.uint8)

    def class_grid(cfg, res_m, bounds, lc=None):
        step = int(round(res_m / RES))
        assert bounds == pytest.approx((scene.origin[0], scene.origin[1] - scene.shape[0] * RES,
                                        scene.origin[0] + scene.shape[1] * RES, scene.origin[1]))
        return codes[::step, ::step]

    monkeypatch.setattr(landcover, "class_grid_local", class_grid)
    cfg = {"name": "t_shadows", "shadows": {"sun": [list(SUN)], "lean": 0.0, "flight_date": "2021-01-24"}}
    said = []
    result = shadows.correct(scene.rgb, scene.grid, cfg, log=said.append)
    assert result.rgb.shape == scene.rgb.shape and result.mask.shape == scene.rgb.shape[:2]
    full = (scene.shade_share == 1.0) & ~shadows._dilate(scene.on_roof, 5)
    ratio = result.rgb[full].astype(float).mean(axis=0) / scene.truth_albedo[full].mean(axis=0)
    assert np.all(np.abs(ratio - 1.0) < 0.06)
    report = result.report
    assert report["lean"] == 0.0 and report["flight_date"] == "2021-01-24" and len(report["suns"]) == 1
    assert report["suns"][0]["azimuth"] == SUN[0] and "time_utc" in report["suns"][0]
    assert abs(report["edges"]["paved"]["ratio_after"]["median"] - 1.0) < 0.04
    assert 0.02 < report["relit_share_of_pixels"] < 0.5 and "total" in report["seconds"] and said
    # the white that relighting may not pass is the photo's own, measured on its pixels as the build measures it
    white = float(np.percentile(scene.rgb[::4, ::4].max(axis=2), shadows.WHITE_PERCENTILE))
    cells, ok = scene.cells()
    on_cells = float(np.percentile(cells.max(axis=2)[ok], shadows.WHITE_PERCENTILE))
    assert result.model.white == white == report["white_level"] and abs(on_cells - white) > 0.05
    import json
    json.dumps(report)  # the report is plain data
    # the model can be used again: same pixels, no casting
    again = shadows.correct(scene.rgb, scene.grid, cfg, model=result.model, measure=False, log=None)
    assert np.array_equal(again.rgb, result.rgb) and "edges" not in again.report
    # config defaults and overrides
    weak = shadows.correct(scene.rgb, scene.grid, {**cfg, "shadows": {**cfg["shadows"], "strength": 0.5}},
                           model=result.model, measure=False, log=None)
    assert weak.report["strength"] == 0.5 and weak.rgb[full].mean() < result.rgb[full].mean()


def test_correct_leaves_alone_the_ground_it_is_told_to(scene, monkeypatch):
    # Water the land cover takes for vegetation (a pond, a pool) is dark and bluish like shade. The scene
    # build hands over where it is; nothing there may be relit, and nothing else may change
    layers = {"dsm": scene.dsm, "ground": scene.ground, "low": scene.dsm, "origin": scene.origin, "res": RES}
    monkeypatch.setattr(lidar, "load_layers", lambda cfg, members=None: {k: layers[k] for k in (*members, "origin", "res")})
    codes = np.where(scene.kinds == shadows.PAVED, 9, 5).astype(np.uint8)
    monkeypatch.setattr(landcover, "class_grid_local",
                        lambda cfg, res_m, bounds, lc=None: codes[::int(round(res_m / RES)), ::int(round(res_m / RES))])
    cfg = {"name": "t_shadows", "shadows": {"sun": [list(SUN)], "lean": 0.0, "flight_date": "2021-01-24"}}
    plain = shadows.correct(scene.rgb, scene.grid, cfg, measure=False, log=None)
    # a patch of ground that is relit: in the shadow of the 12 m box (east -65..-40, north -55..-35), north of it
    e0, n1 = scene.origin
    rows, cols = slice(int((n1 - (-22.0)) / RES), int((n1 - (-32.0)) / RES)), slice(int((-62.0 - e0) / RES),
                                                                                  int((-45.0 - e0) / RES))
    pond = np.zeros(scene.shape, bool)
    pond[rows, cols] = True
    left = shadows.correct(scene.rgb, scene.grid, cfg, measure=False, leave=pond, log=None)
    on_photo = photogrid.lidar_to_mosaic(pond.astype(np.uint8), scene.origin, scene.grid, fill=0, res=RES).astype(bool)
    inner, outer = ~shadows._dilate(~on_photo, 4), shadows._dilate(on_photo, 12)
    changed_plain = np.abs(plain.rgb.astype(int) - scene.rgb).max(axis=2) > 12
    assert changed_plain[inner].mean() > 0.9, "the patch lies in a shadow the plain run lifts"
    assert np.array_equal(left.rgb[inner], scene.rgb[inner]) and (left.mask[inner] == 0).all()
    # the rest of the photo is relit as before (the light is measured without the patch: a level or two may move)
    elsewhere = np.abs(left.rgb[~outer].astype(int) - plain.rgb[~outer])
    assert elsewhere.max() <= 12 and (elsewhere > 2).mean() < 0.001, (elsewhere.max(), (elsewhere > 2).mean())
    with pytest.raises(ValueError, match="leave"):
        shadows.correct(scene.rgb, scene.grid, cfg, measure=False, leave=pond[:10], log=None)


def test_correct_takes_the_scenes_plans_a_strip_raster_and_relights_roofs(town, monkeypatch):
    scene, plans, model, relit, mask, plain = town
    layers = {"dsm": scene.dsm, "ground": scene.ground, "low": scene.dsm, "origin": scene.origin, "res": RES}
    monkeypatch.setattr(lidar, "load_layers", lambda cfg, members=None: {k: layers[k] for k in (*members, "origin", "res")})
    codes = np.where(scene.kinds == shadows.PAVED, 9, 5).astype(np.uint8)
    monkeypatch.setattr(landcover, "class_grid_local",
                        lambda cfg, res_m, bounds, lc=None: codes[::int(round(res_m / RES)), ::int(round(res_m / RES))])
    cfg = {"name": "t_shadows", "shadows": {"sun": [list(SUN)], "lean": 0.0, "flight_date": "2021-01-24"}}
    strips = np.full(scene.shape, 5, np.int32)  # one strip, under the other step's number
    # the photo's NDVI: the lawn, and nothing green on the paving and the roofs (and here no roof that is not drawn)
    green = np.where(scene.kinds == shadows.VEGETATION, np.float32(0.30), np.float32(0.05))
    got = shadows.correct(scene.rgb, scene.grid, cfg, roofs=plans, strips=strips, relight_roofs=True, ndvi=green,
                          measure=False, log=None)
    report = got.report
    assert report["roofs_given"]["plans"] == len(TOWN) and report["strips_given"]["sun_of_strip"] == {"5": 0}
    assert report["roofs_not_drawn"]["pieces"] == 0
    assert report["roofs_relit"]["roofs_with_sunlit_cells"] == len(TOWN) - 1 and report["white_level"] > 200
    import json
    json.dumps(report)
    # the low roof half in its neighbour's shadow comes out even, as through build_model
    shaded, lit = _halves(scene, _on_box(scene, TOWN[6]))
    assert np.all(np.abs(got.rgb[shaded].mean(axis=0) / got.rgb[lit].mean(axis=0) - 1.0) < 0.05)
    # without relight_roofs (the default) the plans only keep the roofs from being relit
    kept = shadows.correct(scene.rgb, scene.grid, cfg, roofs=plans, measure=False, log=None)
    whole = ~shadows._dilate(~scene.on_roof, 1)
    assert np.array_equal(kept.rgb[whole], scene.rgb[whole]) and "roofs_relit" not in kept.report
    assert "roofs_not_drawn" not in kept.report
    assert kept.model.roof_core is None and got.model.roof_core is not None
    # the ground the true-ortho step made up goes on to the model (made_up=): a yard without a signal that lies
    # wholly within a roof's reach stays what the land cover says without the raster, and is ground with it
    b0, c0, b1, c1, _ = TOWN[3]  # 6 m high, on the lawn: its picture may lie 3 m beside it
    yard = _box_cells(scene, (b0 - 3.0, c0 + 2.0, b0, c1 - 2.0))
    bare = green.copy()
    bare[yard] = bare[_box_cells(scene, TOWN[3])] = 0.03
    inner = (slice(yard[0].start + 1, yard[0].stop - 1), slice(yard[1].start + 1, yard[1].stop))
    by_reach = shadows.correct(scene.rgb, scene.grid, cfg, roofs=plans, relight_roofs=True, ndvi=bare, measure=False, log=None)
    by_mask = shadows.correct(scene.rgb, scene.grid, cfg, roofs=plans, relight_roofs=True, ndvi=bare,
                              made_up=np.zeros(scene.shape, bool), measure=False, log=None)
    assert (by_reach.model.kind[inner] == shadows.VEGETATION).all() and (by_mask.model.kind[inner] == shadows.PAVED).all()
    with pytest.raises(ValueError, match="made_up"):
        shadows.correct(scene.rgb, scene.grid, cfg, roofs=plans, ndvi=bare, made_up=np.zeros(scene.shape, bool)[1:],
                        measure=False, log=None)
    # rasters of the wrong shape, and roofs on a photo whose roofs lean, are refused
    with pytest.raises(ValueError, match="roofs"):
        shadows.correct(scene.rgb, scene.grid, cfg, roofs=plans[:-1], measure=False, log=None)
    with pytest.raises(ValueError, match="strips"):
        shadows.correct(scene.rgb, scene.grid, cfg, strips=strips[:, :-1], measure=False, log=None)
    with pytest.raises(ValueError, match="ndvi"):
        shadows.correct(scene.rgb, scene.grid, cfg, roofs=plans, ndvi=green[1:], measure=False, log=None)
    # the docstring says what the wiring must not forget: a scene that draws its roofs from plans hands them over
    assert "NEVER call this step without it for a scene that draws its roofs" in shadows.correct.__doc__
    with pytest.raises(ValueError, match="lean"):
        shadows.correct(scene.rgb, scene.grid, cfg, lean=0.45, roofs=plans, relight_roofs=True, measure=False, log=None)


def test_ground_kinds_and_photo_gaps():
    codes = np.array([[1, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 15]], np.uint8)
    kinds, pure = shadows.ground_kinds(codes)
    assert kinds.tolist() == [[shadows.LEAVE, 2, 2, 2, 2, 0], [1, 1, 0, 1, 1, 0]]
    assert pure.tolist() == [[False, False, False, True, False, False], [True, True, False, False, False, False]]
    cells = np.full((40, 40, 3), 90.0, np.float32)
    cells[5:25, 5:25] = 128.0  # a tile that was never fetched: the grid's grey
    cells[30, 30] = 128.0  # one grey pixel of photo
    cells[:, 38:] = np.nan  # beyond the photo
    ok = shadows._photo_ok(cells, (128, 128, 128))
    assert not ok[10, 10] and not ok[5, 5] and ok[30, 30] and ok[2, 2] and not ok[10, 39]


def test_flight_date_comes_from_the_config_or_the_manifest(tmp_path, monkeypatch):
    import json

    from pixelmedia import imagery, sources

    cfg = {"name": "t_shadows", "bbox_wgs84": [-75.4, 39.91, -75.38, 39.93], "imagery_zoom": 19,
           "imagery": {"service": "TEST_2021"}}
    monkeypatch.setattr(sources, "RAW", tmp_path)
    assert shadows.flight_date(cfg) is None
    (tmp_path / "MANIFEST.json").write_text(json.dumps({imagery.manifest_key(cfg): {"flight_date": "2021-01-24"}}))
    assert shadows.flight_date(cfg) == "2021-01-24"
    assert shadows.flight_date({**cfg, "shadows": {"flight_date": "2020-03-01"}}) == "2020-03-01"


def test_media_shadows_point_where_the_january_sun_puts_them():
    """Real data: the sun fitted on a block of Media's west strip lies on the flight day's path."""
    cfg = load_config("media_borough")
    try:
        grid = MosaicGrid.for_area(cfg)
    except (KeyError, OSError):
        pytest.skip("Media's imagery manifest is not on this machine")
    if not lidar.grid_cache_path(cfg).exists() or not (grid.tiles_dir / "198634_152350.jpg").parent.exists():
        pytest.skip("Media's LiDAR grid or tiles are not on this machine")
    layers = lidar.load_layers(cfg, ("dsm", "ground", "low"))
    origin, res = layers["origin"], layers["res"]
    e, n = grid.frame.to_local(-75.39170, 39.91965)  # the courthouse
    c0, r0 = int((e - 190 - origin[0]) / res), int((origin[1] - (n + 190)) / res)
    box = (slice(r0, r0 + 760), slice(c0, c0 + 760))
    surf = shadows.surfaces(layers["dsm"][box], layers["ground"][box], layers["low"][box], res)
    del layers
    box_origin = (origin[0] + c0 * res, origin[1] - r0 * res)
    win = grid.window_of_bounds((box_origin[0], box_origin[1] - 380, box_origin[0] + 380, box_origin[1]))
    try:
        rgb = win.read()
    except FileNotFoundError:
        pytest.skip("Media's tiles are not on this machine")
    if (rgb == 128).all():
        pytest.skip("Media's tiles are not on this machine")
    cells = photogrid.mosaic_to_lidar(rgb, win, box_origin, surf.ground.shape, method="bilinear")
    ok = shadows._photo_ok(cells, win.fill)
    valid = shadows.open_ground(surf, ok)
    margin = 180  # cells: shadows come from beyond the block's sunny edges
    valid[:margin] = valid[-margin:] = False
    valid[:, :margin] = valid[:, -margin:] = False
    fit = shadows.estimate_sun(shadows.luminance(np.nan_to_num(cells)), valid, surf.solid, surf.ground, res,
                               azimuths=np.arange(185.0, 212.0, 3.0), elevations=np.arange(22.0, 36.01, 0.25),
                               max_height_m=25.0)
    assert fit is not None and not fit.at_edge and fit.score > 0.3
    when = shadows.sun_time("2021-01-24", LON0, LAT0, fit.azimuth)
    assert abs(fit.elevation - shadows.sun_position(when, LON0, LAT0)[1]) < 1.0
    assert 197.0 < fit.azimuth < 201.5  # the west strip: about 13:25 local time
