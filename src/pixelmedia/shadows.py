"""Shadows baked into the photo: find the sun, cast the shadows from the
LiDAR surface, and relight what the photo shows in shade.

The ground texture is an aerial photo, and a photo has its own light. Media's
was flown on 24 January 2021 with the sun 29 to 30 degrees up: every house
throws a shadow twice its height to the north-north-east, and half of each
street is dark. The renderer has its own fixed sun and casts no shadows, so
shadows in the texture are wrong twice: they point the wrong way and they
make the ground uneven. This module takes the photo on a photogrid.MosaicGrid
and returns it evenly lit, with the mask of what it changed and the measures
that say how well it worked.

How it works, in the order of the code:

1. The sun. sun_position() is the sun's place in the sky for a time and a
   place (NOAA's formulas). estimate_sun() finds the direction from the
   shadows themselves: it casts the roofs' shadow for candidate directions
   and keeps the one whose shadow lies best on the photo's dark ground.
   find_suns() does that in windows across the area and groups the fits: an
   orthophoto is a mosaic of flight strips, each exposed at its own time
   (Media's two half an hour apart, 8 degrees of azimuth). With the flight
   date, each strip's sun is the day's sun at the azimuth fitted, and
   sun_time() names the moment; the elevation the shadows give is the check.
2. Geometry. surfaces() tells solid roofs from everything else on the LiDAR
   height grids; cast() throws a surface's shadow. cast_shadows() decides
   which strip photographed each place (assign_strips: where the candidate
   shadows differ, the photo says which is there) and casts three shadows:
   the solid one (roofs and dense canopy), whose outline is good to half a
   metre; the thick canopy's, which is certainly shade but has no outline to
   speak of; and the loose one (anything bulky that stands 2.5 m over the
   ground, mostly bare trees), which only says where shade may be.
3. Light. build_model() measures on the photo itself how much darker and how
   much bluer shade is than sunlit ground of the same kind (paving,
   vegetation; the land cover names them), per strip and colour channel,
   across the solid shadows' outlines; then, inside the shadows, the level
   of the shade itself, so that the gain is the one that brings each shadow
   to the sunlit ground around it. Skylight is blue: in this photo shade has
   a blue-to-red ratio half as large again as sunlit ground, and that, not
   darkness, is what tells shade from a dark car, a dark roof or a tennis
   court.
4. Relighting. relight() works on the photo's own pixels (shade_fraction).
   Well inside a solid shadow a pixel is in shade unless the photo shows it
   is not. On a shadow's rim, and wherever only a thick or a loose shadow
   speaks, the correction is in proportion to how dark and how blue the
   pixel really is: a pixel half in a shadow's edge gets back the half it
   lost, a branch's thin shadow what it took. Nothing outside the cast
   shadows is touched, nor are water, dense canopy and the ground under
   closed woods; nor roofs, unless asked.
5. Roofs (relight_roofs, for a photo whose roofs lie on their roofs). A
   shadow that something else throws on a roof (a neighbour, a higher part
   of the same building, a tree) is lifted with the gain of open ground at
   that place, or with the roof's own where the roof can measure it, by the
   share of direct light the roof's slope gets. The roof's own shading
   stays, a slope turned from the sun or in grazing light as dark as it is:
   with the photo on a pitched roof's sides it is the only cue of the
   pitch. A roof is judged by its own colour in the sun where it has
   well-lit cells, the colour of the sunlit roof near the shadow, and is
   never relit past it: a roof that is dark in the sun stays dark. A roof
   without such cells is read by its darkness against sunlit paving, and
   never relit past that.

correct() runs all of it for an area's config and is what the scene build
calls; measure_edges() is the measure of the result. Everything else is a
pure function of arrays, tested on synthetic scenes (tests/test_shadows.py).

What the scene build may hand over, each optional and without it the step
works as before: the plans of its buildings (roofs=: the scene's roofs are
then this step's roofs; a build that draws its roofs from plans MUST hand
them over, see correct()), the strip map of the lean model (strips=: one
strip map for every step), water the land cover does not know (leave=),
and the photo's NDVI (ndvi=: sheds and vans the scene does not draw are
then told from hedges, and relit with the ground beside them; and ground
that shows no vegetation in the band is judged as paving whatever the land
cover calls it, with a cast shadow on it believed by its darkness: BARE_*).

Coordinates and lattices are those of pixelmedia.lidar and
pixelmedia.photogrid: LiDAR grids are [row, col] with row 0 at the north
edge, `res` metres per cell, `origin` = (west edge, north edge) in local
metres; photo arrays are (height, width, 3) uint8 on a MosaicGrid. Azimuths
are degrees clockwise from north, as seen from the ground looking at the sun;
a shadow points the opposite way. numpy and rasterio only (no scipy).
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from typing import NamedTuple

import numpy as np

RES_M = 0.5

# ---------------------------------------------------------------- the sun


def sun_position(when: datetime, lon: float, lat: float) -> tuple[float, float]:
    """(azimuth, elevation) of the sun in degrees at `when`, seen from
    longitude/latitude (degrees, east and north positive).

    azimuth is clockwise from north (180 = due south); elevation is above the
    horizon and includes atmospheric refraction (0.03 degree at 30 degrees
    up). `when` is a datetime; one without a time zone is read as UTC.

    NOAA's solar calculator formulas (after Meeus, Astronomical Algorithms):
    within a few hundredths of a degree for dates between 1900 and 2100,
    which at Media's winter sun is a centimetre of shadow per metre of
    height."""
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    when = when.astimezone(timezone.utc)
    jd = when.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0  # Julian centuries since J2000
    mean_long = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360.0
    anomaly = math.radians(357.52911 + t * (35999.05029 - 0.0001537 * t))
    ecc = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    center = (math.sin(anomaly) * (1.914602 - t * (0.004817 + 0.000014 * t))
              + math.sin(2 * anomaly) * (0.019993 - 0.000101 * t) + math.sin(3 * anomaly) * 0.000289)
    node = math.radians(125.04 - 1934.136 * t)
    apparent_long = math.radians(mean_long + center - 0.00569 - 0.00478 * math.sin(node))
    obliquity = math.radians(23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0
                             + 0.00256 * math.cos(node))
    declination = math.asin(math.sin(obliquity) * math.sin(apparent_long))
    y = math.tan(obliquity / 2.0) ** 2
    l0 = math.radians(mean_long)
    equation_of_time = 4.0 * math.degrees(
        y * math.sin(2 * l0) - 2 * ecc * math.sin(anomaly) + 4 * ecc * y * math.sin(anomaly) * math.cos(2 * l0)
        - 0.5 * y * y * math.sin(4 * l0) - 1.25 * ecc * ecc * math.sin(2 * anomaly))  # minutes
    minutes = when.hour * 60.0 + when.minute + when.second / 60.0 + when.microsecond / 6e7
    hour_angle = math.radians(((minutes + equation_of_time + 4.0 * lon) % 1440.0) / 4.0 - 180.0)
    phi = math.radians(lat)
    sin_el = math.sin(phi) * math.sin(declination) + math.cos(phi) * math.cos(declination) * math.cos(hour_angle)
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))
    azimuth = (math.degrees(math.atan2(math.sin(hour_angle), math.cos(hour_angle) * math.sin(phi)
                                       - math.tan(declination) * math.cos(phi))) + 180.0) % 360.0
    if elevation > 85.0:
        refraction = 0.0
    elif elevation > 5.0:
        te = math.tan(math.radians(elevation))
        refraction = 58.1 / te - 0.07 / te**3 + 0.000086 / te**5
    elif elevation > -0.575:
        refraction = 1735.0 + elevation * (-518.2 + elevation * (103.4 + elevation * (-12.79 + elevation * 0.711)))
    else:
        refraction = -20.772 / math.tan(math.radians(elevation))
    return azimuth, elevation + refraction / 3600.0


def sun_time(day, lon: float, lat: float, azimuth_deg: float) -> datetime | None:
    """The moment (UTC) of the calendar day `day` (a date, or "YYYY-MM-DD")
    at which the sun, above the horizon, stands at `azimuth_deg` as seen from
    lon/lat; None if it never does that day. The day is the local solar day:
    it runs from solar midnight to solar midnight at the given longitude.

    This is the check on a sun direction found from shadows: the elevation
    sun_position gives for that moment should be the elevation found."""
    if isinstance(day, str):
        day = date.fromisoformat(day)
    midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(hours=lon / 15.0)

    def off(minutes):
        az, el = sun_position(midnight + timedelta(minutes=minutes), lon, lat)
        return (az - azimuth_deg + 180.0) % 360.0 - 180.0, el

    step = 10.0
    prev_m, (prev_d, prev_el) = 0.0, off(0.0)
    for i in range(1, int(1440 / step) + 1):
        m = i * step
        d, el = off(m)
        # a crossing of the wanted azimuth with the sun up, not the wrap-around at +-180
        if prev_d * d <= 0 and abs(prev_d - d) < 90.0 and max(prev_el, el) > 0.0:
            a, b, da = prev_m, m, prev_d
            for _ in range(40):
                mid = (a + b) / 2.0
                dm, _ = off(mid)
                if da * dm <= 0:
                    b = mid
                else:
                    a, da = mid, dm
            when = midnight + timedelta(minutes=(a + b) / 2.0)
            if sun_position(when, lon, lat)[1] > 0.0:
                return when
        prev_m, prev_d, prev_el = m, d, el
    return None


# ---------------------------------------------------------------- small array tools
# numpy only: the project has no scipy.


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Sum over the (2r + 1) x (2r + 1) window around each cell, cut at the
    array's edge; float32. Two running sums, along the rows and along the
    columns. float32 is enough: the difference of two running sums a window
    apart carries only the rounding of the window's own cells."""
    out = np.asarray(a, dtype=np.float32)
    if r <= 0:
        return out.copy()
    for axis in (0, 1):
        n = out.shape[axis]
        c = np.cumsum(out, axis=axis, dtype=np.float32)
        hi = np.minimum(np.arange(n) + r, n - 1)
        lo = np.arange(n) - r - 1
        out = np.take(c, hi, axis=axis)
        lower = np.take(c, np.maximum(lo, 0), axis=axis)
        if axis == 0:
            lower[lo < 0, :] = 0.0
        else:
            lower[:, lo < 0] = 0.0
        out -= lower
    return out


def _dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Binary dilation by a (2r + 1) square (r passes of the 3 x 3 square,
    each as a pass along the rows and one along the columns)."""
    out = np.asarray(mask, dtype=bool)
    for _ in range(int(r)):
        tall = out.copy()
        tall[1:] |= out[:-1]
        tall[:-1] |= out[1:]
        out = tall.copy()
        out[:, 1:] |= tall[:, :-1]
        out[:, :-1] |= tall[:, 1:]
    return out


def _erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Binary erosion by a (2r + 1) square; cells off the array count as set."""
    return ~_dilate(~np.asarray(mask, dtype=bool), r)


def _median3(a: np.ndarray, rows: int = 512) -> np.ndarray:
    """Median of each cell's 3 x 3 neighbourhood (edge cells repeat), in row
    strips so that the nine-fold copy stays small."""
    a = np.asarray(a)
    p = np.pad(a, 1, mode="edge")
    out = np.empty_like(a)
    h, w = a.shape
    for r0 in range(0, h, rows):
        r1 = min(r0 + rows, h)
        stack = np.stack([p[r0 + i:r1 + i, j:j + w] for i in range(3) for j in range(3)], axis=-1)
        stack.partition(4, axis=-1)
        out[r0:r1] = stack[..., 4]
    return out


def _plane_residual(z: np.ndarray) -> np.ndarray:
    """RMS residual (m) of the least-squares plane through each cell's 3 x 3
    neighbourhood; NaN where any of the nine is NaN. A roof, flat or pitched,
    gives a few centimetres; a tree crown decimetres to metres."""
    z = np.asarray(z, dtype=np.float32)
    h, w = z.shape
    p = np.pad(z, 1, constant_values=np.nan)
    n = [[p[i:i + h, j:j + w] for j in range(3)] for i in range(3)]
    mean = sum(n[i][j] for i in range(3) for j in range(3)) / np.float32(9.0)
    bx = (sum(n[i][2] for i in range(3)) - sum(n[i][0] for i in range(3))) / np.float32(6.0)
    by = (sum(n[2][j] for j in range(3)) - sum(n[0][j] for j in range(3))) / np.float32(6.0)
    ss = np.zeros_like(z)
    for i in range(3):
        for j in range(3):
            d = n[i][j] - (mean + bx * (j - 1) + by * (i - 1))
            ss += d * d
    return np.sqrt(ss / np.float32(9.0))


def _sieve(mask: np.ndarray, min_cells: int) -> np.ndarray:
    """`mask` without its 8-connected pieces of fewer than min_cells cells."""
    if min_cells <= 1 or not mask.any():
        return mask
    from rasterio.features import sieve

    return sieve(mask.astype(np.uint8), size=int(min_cells), connectivity=8).astype(bool) & mask


# ---------------------------------------------------------------- surfaces

# The roof rule of the registration audit (output/media_borough/audit/
# scripts/a02_roofmask.py), which it checked by eye at about 60 places: a cell
# is roof when it has no ground return, stands ROOF_MIN_H_M over the filled
# ground, and a plane through its 3 x 3 neighbourhood fits within
# ROOF_MAX_RESID_M, or it adjoins such a cell; pieces under ROOF_MIN_PIECE_M2
# are dropped. Applied to the highest return and to the lowest class-1 return
# (a roof under bare branches).
ROOF_MIN_H_M = 2.0
ROOF_MAX_RESID_M = 0.15
ROOF_MIN_PIECE_M2 = 6.0
# That rule stops one cell short of the eaves: a cell the roof's edge runs
# through has a ground return too. Cast from there, shadows end 0.3 m inside
# the photo's (measured on Media's roads: the first row of cells outside the
# cast outline was at 89 of 118 counts, with the eaves at 104). A cell next
# to a roof joins the shadow-throwing surface when it stands ROOF_MIN_H_M up
# and no more than EAVE_BELOW_M under the roof beside it, at no more than
# that roof's height plus EAVE_ABOVE_M (a branch over the eaves is not roof).
EAVE_BELOW_M = 1.5
EAVE_ABOVE_M = 0.3
# What can throw a shadow worth knowing about, other than a roof: anything
# that stands this far over the ground and is not a thread. Parked cars and
# hedges are lower (and the cars of December 2024 were not there in January
# 2021); wires and poles are one cell wide and go with the 3 x 3 median.
LOOSE_MIN_H_M = 2.5
# An evergreen is a dark thing that is not a shadow: no pulse reaches the
# ground through it, where a bare crown lets most through (85 % of Media's
# elevated cells that are not roof have a ground return). Dense canopy is a
# cell DENSE_MIN_H_M up whose 5 x 5 neighbourhood has at most DENSE_MAX_GROUND
# ground returns.
DENSE_MIN_H_M = 4.0
DENSE_MAX_GROUND = 2
# and the ground this close to it (cells: 3 m) is left alone with it: the
# crown's picture is wider than its LiDAR cells and leans like a roof's
DENSE_PAD_CELLS = 6
# ... when it is a crown: a piece of dense canopy of this size or more
# (8-connected). A trunk, a fork of branches, a bare crown over a parked car
# or a rough roof edge gives such cells too, one to a few at a time: 68 % of
# Media's 26,444 dense pieces have 1 to 4 cells and 87 % fewer than 20, and
# of the 1,274 squares that their padding left dark inside relit shade in the
# frames, 4 were evergreens by the LiDAR and the near-infrared band (the
# review of Nov. 24, RP-02, which proposed the size). A small piece keeps
# only its own cells. (A changed rule, not a bug fix, and the largest change
# of the step's result without any option: alone it moves 4.65 % of the
# pixels of three 300 m windows of Media by over 4 levels. And it needs the
# plans: rough roof parts that the roof rule misses were dense canopy with
# padding, and without `roofs` they are relit as ground, 22,270 m2 on 1,484
# of Media's buildings against 15,758 m2 before: the diff review, R-shadows-06.)
DENSE_PAD_MIN_M2 = 5.0


class Surfaces(NamedTuple):
    """The height grids the shadow code works on, all float32 [row, col] on
    the LiDAR lattice, metres, no NaN (bool for the masks)."""

    ground: np.ndarray  # terrain: lidar.filled_ground
    height: np.ndarray  # the highest return above the terrain (0 where a cell has no return)
    roof: np.ndarray  # bool: solid roof cells
    solid: np.ndarray  # terrain with the roofs (and their eaves) on it: throws the shadows to be trusted
    loose: np.ndarray  # terrain with everything bulky on it, 2.5 m up or more: roofs, crowns, bare or not
    receiver: np.ndarray  # what the photo shows a shadow lying on: the roof on roof (and drawn) cells, else the terrain
    dense: np.ndarray  # bool: canopy no pulse gets through (evergreens), not roof
    # bool, with `drawn` only: roof cells whose height in `receiver` is that of the roof beside them and not a
    # return of their own (no pulse came back, or the LiDAR shows the ground inside a plan): they have no slope
    # of their own either
    borrowed: np.ndarray | None = None


def _neighbour_max(a: np.ndarray) -> np.ndarray:
    """The largest value in each cell's 3 x 3 neighbourhood."""
    low = -np.inf if np.issubdtype(a.dtype, np.floating) else np.iinfo(a.dtype).min
    p = np.pad(a, 1, constant_values=low)
    out = np.full(a.shape, low, dtype=a.dtype)
    for i in range(3):
        for j in range(3):
            np.maximum(out, p[i:i + a.shape[0], j:j + a.shape[1]], out=out)
    return out


def _neighbour_min(a: np.ndarray) -> np.ndarray:
    """The smallest value in each cell's 3 x 3 neighbourhood."""
    high = np.inf if np.issubdtype(a.dtype, np.floating) else np.iinfo(a.dtype).max
    p = np.pad(a, 1, constant_values=high)
    out = np.full(a.shape, high, dtype=a.dtype)
    for i in range(3):
        for j in range(3):
            np.minimum(out, p[i:i + a.shape[0], j:j + a.shape[1]], out=out)
    return out


def _plan_tops(top: np.ndarray, under: np.ndarray | None, ground: np.ndarray, plan: np.ndarray, roof: np.ndarray,
               roof_z: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(height, borrowed): how high the roof stands on every cell the scene
    draws one on, and where that height is the roof's beside the cell and
    not a return of its own. float32 and bool; the height is `top` off the
    plans.

    top      the highest return (the terrain where a cell has none)
    under    the lowest class-1 return, NaN where there is none; or None
    ground   the terrain
    plan     the plans' numbers (0: no roof drawn); a cell looks only at
             cells of its own plan (a bool raster counts as one plan)
    roof, roof_z  the roof rule's cells and their heights
    seen     bool: cells that hold a return

    The roof rule's own cells stand where the rule found them. A drawn cell
    the rule does not call roof stands at its highest return when that is
    all it holds and it is ROOF_MIN_H_M over the terrain: a rough roof, a
    lower one. The rest is decided from the roof outward, ring by ring, each
    cell against the highest cell of its own plan beside it:
    - a cell that holds two surfaces LOOSE_MIN_H_M apart (the roof's edge
      over a wall or the ground, a branch over the roof) stands at the one
      that continues the roof beside it (within ROOF_STEP_M), the highest
      first;
    - a cell that shows the ground (less than ROOF_MIN_H_M over the terrain)
      ROOF_STEP_M or more under the roof beside it takes that roof's height,
      and is `borrowed`: the roof rule stops short of the eaves, and a plan
      may be wider than the roof the LiDAR saw. The photo (after the
      true-ortho step) and the scene show roof there. Left at the ground,
      such a cell on a plan's north side read as a flat roof in the solid
      shadow of its own building and took the whole gain, beside a north
      slope that is left as it is: the bright north fringe of the review of
      Nov. 24 (RP-03) again, 3.5 km of it on 138 of Media's buildings (the
      diff review, R-shadows-02);
    - anything else keeps the lower of its surfaces: a lower part of the
      building, on which the shadow of the higher part is one to lift.
    A cell the rings never reach (a plan without a roof in the LiDAR) keeps
    the lower of its surfaces too."""
    drawn = plan > 0
    two = np.zeros(top.shape, dtype=bool) if under is None else np.isfinite(under) & (top - under >= LOOSE_MIN_H_M)
    lower = top if under is None else np.where(two, under, top)
    stands = drawn & seen & ~roof & ~two & (top - ground >= ROOF_MIN_H_M)
    height = np.where(roof, roof_z, lower).astype(np.float32)
    level = np.where((drawn & roof) | stands, height, -np.inf).astype(np.float32)
    borrowed = np.zeros(top.shape, dtype=bool)
    rr, cc = np.nonzero(drawn & seen & ~roof & ~stands)
    del stands, two
    rows, cols = top.shape
    while rr.size:
        mine = plan[rr, cc]
        beside = np.full(rr.size, -np.inf, dtype=np.float32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    r2, c2 = np.clip(rr + dr, 0, rows - 1), np.clip(cc + dc, 0, cols - 1)
                    np.maximum(beside, np.where(plan[r2, c2] == mine, level[r2, c2], -np.inf), out=beside)
        reached = np.isfinite(beside)
        if not reached.any():
            break
        high, low = top[rr, cc], lower[rr, cc]
        continues = np.abs(high - beside) < ROOF_STEP_M
        shows_ground = ~continues & (low <= beside - ROOF_STEP_M) & (low - ground[rr, cc] < ROOF_MIN_H_M)
        value = np.where(continues, high, np.where(shows_ground, beside, low))[reached]
        level[rr[reached], cc[reached]] = value
        height[rr[reached], cc[reached]] = value
        took = reached & shows_ground
        borrowed[rr[took], cc[took]] = True
        rr, cc = rr[~reached], cc[~reached]
    return height, borrowed


def surfaces(dsm: np.ndarray, ground: np.ndarray, low: np.ndarray | None = None, res: float = RES_M, *,
             filled: np.ndarray | None = None, roof: np.ndarray | None = None,
             drawn: np.ndarray | None = None) -> Surfaces:
    """Sort the LiDAR height grids into what throws shadows and what they
    fall on.

    dsm     highest return per cell (lidar.load_layers "dsm"), NaN where empty
    ground  lowest ground-class return ("ground"), NaN where there is none
    low     lowest class-1 return ("low"), or None: with it, a roof under
            bare branches is found (the highest return there is a twig)
    filled  the terrain, if already computed (lidar.filled_ground(ground))
    roof    a roof mask to use instead of the rule above (the roofs module's,
            for example); the roof's height is then the highest return, or
            `low` where that stands LOOSE_MIN_H_M above it (a branch)
    drawn   the cells on which the scene draws a roof: the plans of its
            buildings as their numbers (an integer raster, 0 where no roof
            is drawn: build_model's `roofs`), or a bool raster, which knows
            no plan from the next (all False for "none, but shadows on
            roofs matter"). What throws a solid shadow is still decided by
            the roof rule; `drawn` only says what the photo shows on those
            cells, a roof. `receiver` then holds, on every roof cell (the
            rule's and the drawn ones), the top of the roof as a shadow
            meets it: on the rule's cells where the rule found the roof,
            on the other drawn cells the highest return, or `low` under a
            branch, or, where no pulse came back (a black membrane), the
            level of the roof cells around, or, where the LiDAR shows the
            ground on a drawn cell, the height of its own plan's roof
            beside it (_plan_tops). The last two kinds of cell are marked
            in `borrowed`. A plan reaches to the eaves and over rough, low
            and black roofs, where the rule stops short

    Trees are not told from poles or cranes: `loose` is everything bulky that
    is LOOSE_MIN_H_M over the ground. The lidar is leaf-off, and a bare crown
    is a lace of cells with branch returns between cells where the pulse
    reached the ground, so `loose` overstates how much light a crown stops:
    its shadow says where shade may be, never how dark it is."""
    from . import lidar

    dsm = np.asarray(dsm, dtype=np.float32)
    ground = np.asarray(ground, dtype=np.float32)
    g = lidar.filled_ground(ground, res) if filled is None else np.asarray(filled, dtype=np.float32)
    no_ground = np.isnan(ground)
    top = np.where(np.isfinite(dsm), dsm, g)
    height = (top - g).astype(np.float32)
    if roof is None:
        min_cells = int(round(ROOF_MIN_PIECE_M2 / (res * res)))
        parts = []
        for surf in (dsm,) if low is None else (dsm, np.asarray(low, dtype=np.float32)):
            elevated = np.isfinite(surf) & no_ground & (surf - g >= ROOF_MIN_H_M)
            flat = elevated & (_plane_residual(surf) < ROOF_MAX_RESID_M)
            parts.append(elevated & _dilate(flat, 1))
        roof = _sieve(parts[0] | parts[-1], min_cells)
        roof_z = np.where(parts[0], top, np.asarray(low, dtype=np.float32) if low is not None else top)
        roof_z = np.where(np.isfinite(roof_z), roof_z, top)
    else:
        roof = np.asarray(roof, dtype=bool)
        roof_z = top
        if low is not None:
            under = np.asarray(low, dtype=np.float32)
            roof_z = np.where(np.isfinite(under) & (top - under >= LOOSE_MIN_H_M), under, top)
    receiver = np.where(roof, roof_z, g).astype(np.float32)
    beside = _neighbour_max(np.where(roof, roof_z, -np.inf).astype(np.float32))
    eaves = ~roof & np.isfinite(beside) & (height >= ROOF_MIN_H_M) & (top >= beside - EAVE_BELOW_M)
    solid = np.where(eaves, np.minimum(top, beside + EAVE_ABOVE_M), receiver).astype(np.float32)
    borrowed = None
    if drawn is not None:  # after `solid`: a plan changes what shadows fall on, not what throws them
        plan = np.asarray(drawn)
        if plan.dtype == bool:
            plan = plan.astype(np.uint8)
        cover = roof | (plan > 0)
        there = np.isfinite(dsm)
        on_top, borrowed = _plan_tops(top, None if low is None else np.asarray(low, dtype=np.float32), g, plan, roof,
                                      roof_z, there)
        # a dark membrane swallows the pulse: half the cells of Media's largest black roof have no return at
        # all. A roof cell without one stands as high as the roof around it, not on the ground under it
        seen = cover & there & ~borrowed
        gaps = cover & ~there
        del there
        if gaps.any() and seen.any():
            on_top = np.where(gaps, lidar.filled_ground(np.where(seen, on_top, np.nan).astype(np.float32), res), on_top)
        receiver = np.where(cover, on_top, receiver).astype(np.float32)
        borrowed |= gaps
        del on_top, seen, gaps
    bulky = (height >= LOOSE_MIN_H_M) & (_median3(height) >= LOOSE_MIN_H_M)
    loose = np.maximum(np.where(bulky, top, g), solid).astype(np.float32)
    blind = no_ground & ~roof & (height >= DENSE_MIN_H_M)
    dense = blind & (_box_sum(~no_ground, 2) <= DENSE_MAX_GROUND + 0.5)
    return Surfaces(g, height, roof, solid, loose, receiver, dense, borrowed)


# ---------------------------------------------------------------- casting


def _ray_steps(azimuth_deg: float, res: float):
    """How to walk from a cell toward the sun one row (or one column) at a
    time: (transpose, row_step, cols_per_step, metres_per_step). The array
    is transposed first when the sun is nearer east or west than north or
    south, so that the walk always advances one whole row per step and only
    the column offset is fractional."""
    a = math.radians(azimuth_deg % 360.0)
    east, north = math.sin(a), math.cos(a)
    transpose = abs(east) > abs(north)
    if transpose:  # rows become columns: "north" is then minus the old east
        east, north = -north, -east
    row_step = 1 if north < 0 else -1  # rows run south
    return transpose, row_step, east / abs(north), res / abs(north)


def _shifted_rows(a: np.ndarray, dr: int, dcf: float, out: np.ndarray, tmp: np.ndarray) -> bool:
    """out[r, c] = a[r + dr, c + dcf], interpolated between the two columns
    around the fractional offset; cells whose source lies off the array keep
    what `out` held. False when nothing lies on the array any more."""
    h, w = a.shape
    dc0 = int(math.floor(dcf))
    f = dcf - dc0
    r0, r1 = max(0, -dr), min(h, h - dr)
    if r1 <= r0:
        return False
    c0, c1 = max(0, -dc0), min(w, w - dc0)
    if f < 1e-6:
        if c1 <= c0:
            return False
        out[r0:r1, c0:c1] = a[r0 + dr:r1 + dr, c0 + dc0:c1 + dc0]
        return True
    c1 = min(c1, w - dc0 - 1)  # both columns must exist
    if c1 <= c0:
        return False
    np.multiply(a[r0 + dr:r1 + dr, c0 + dc0:c1 + dc0], np.float32(1.0 - f), out=out[r0:r1, c0:c1])
    np.multiply(a[r0 + dr:r1 + dr, c0 + dc0 + 1:c1 + dc0 + 1], np.float32(f), out=tmp[r0:r1, c0:c1])
    out[r0:r1, c0:c1] += tmp[r0:r1, c0:c1]
    return True


def cast(surface: np.ndarray, azimuth_deg: float, elevation_deg: float, res: float = RES_M,
         max_height_m: float = 60.0) -> np.ndarray:
    """The top of the shadow that `surface` throws with the sun at the given
    azimuth and elevation: float32, the surface's units and shape. A point at
    height z over a cell is in shade when the value there is above z, so
    `cast(s, ...) - receiver` is how deep the receiver lies in shadow
    (metres; zero or less in the sun).

    surface is a height grid without NaN (Surfaces.solid, Surfaces.loose).
    Each cell looks toward the sun, one row at a time (one column when the
    sun is nearer east or west), and takes the highest thing along the ray
    after allowing for the ray's climb; between two cells the surface is
    interpolated, so an edge throws its shadow from where it is to within
    half a cell. Nothing is taller than `max_height_m` over the lowest ground
    it shades: the walk stops there. Beyond the array's edge there is
    nothing, so the first max_height_m / tan(elevation) metres on the sunny
    side of a grid see too little: cast with a margin.

    About 5 s for Media's whole 5,108 x 5,063 lattice at 29 degrees."""
    if not 0.5 <= elevation_deg <= 89.5:
        raise ValueError(f"the sun's elevation must be between 0.5 and 89.5 degrees, got {elevation_deg}")
    transpose, row_step, cols_per_step, m_per_step = _ray_steps(azimuth_deg, res)
    surf = np.asarray(surface, dtype=np.float32)
    if transpose:
        surf = np.ascontiguousarray(surf.T)
    drop = m_per_step * math.tan(math.radians(elevation_deg))
    steps = int(math.ceil(max_height_m / drop))
    top = np.full(surf.shape, -np.inf, dtype=np.float32)
    buf = np.empty_like(surf)
    tmp = np.empty_like(surf)
    for k in range(1, steps + 1):
        buf.fill(-np.inf)
        if not _shifted_rows(surf, row_step * k, k * cols_per_step, buf, tmp):
            break
        buf -= np.float32(k * drop)
        np.maximum(top, buf, out=top)
    return np.ascontiguousarray(top.T) if transpose else top


def horizon(surface: np.ndarray, receiver: np.ndarray, azimuth_deg: float, res: float = RES_M,
            max_height_m: float = 60.0, min_elevation_deg: float = 10.0) -> np.ndarray:
    """The tangent of the sky line's elevation in the direction `azimuth_deg`
    as seen from every cell of `receiver` looking over `surface`: float32. A
    cell is in shade for a sun at that azimuth exactly when the sun's
    tangent is below it, so one pass answers every elevation, which is what
    the search for the sun needs. Rays are followed as far as a
    max_height_m obstacle can shade at min_elevation_deg."""
    transpose, row_step, cols_per_step, m_per_step = _ray_steps(azimuth_deg, res)
    surf = np.asarray(surface, dtype=np.float32)
    recv = np.asarray(receiver, dtype=np.float32)
    if transpose:
        surf, recv = np.ascontiguousarray(surf.T), np.ascontiguousarray(recv.T)
    steps = int(math.ceil(max_height_m / (m_per_step * math.tan(math.radians(min_elevation_deg)))))
    best = np.full(surf.shape, -np.inf, dtype=np.float32)
    buf = np.empty_like(surf)
    tmp = np.empty_like(surf)
    for k in range(1, steps + 1):
        buf.fill(-np.inf)
        if not _shifted_rows(surf, row_step * k, k * cols_per_step, buf, tmp):
            break
        buf -= recv
        buf *= np.float32(1.0 / (k * m_per_step))
        np.maximum(best, buf, out=best)
    return np.ascontiguousarray(best.T) if transpose else best


# ---------------------------------------------------------------- finding the sun

# Luminance weights (Rec. 601), as elsewhere in the pipeline
LUMA = (0.299, 0.587, 0.114)
# The darkest value a logarithm is taken of (8-bit counts): keeps log() finite
# and JPEG noise near black from dominating
LOG_FLOOR = 4.0
# Open ground for measuring: this far (cells) from any roof, because roofs and
# walls lean over the ground beside them in a photo that is not a true
# orthophoto (up to 3 m at Media), and with nothing in the LiDAR standing
# higher than this over the ground (cars, hedges)
OPEN_ROOF_GAP_CELLS = 6
OPEN_MAX_HEIGHT_M = 0.5
# Solid things (roofs, dense canopy) are cast no further than this height
# allows (Media's tallest roofs are two 31 m water tanks)
SOLID_MAX_HEIGHT_M = 45.0


class SunFit(NamedTuple):
    """A sun direction found from shadows."""

    azimuth: float  # degrees clockwise from north
    elevation: float  # degrees above the horizon
    score: float  # correlation of the cast shadow with the photo's darkness (0 none, 1 perfect)
    cells: int  # open-ground cells it was measured on
    at_edge: bool  # the best direction lay on the rim of the range searched: not a fit


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 601 luminance of an (..., 3) array, float32."""
    return np.asarray(rgb, dtype=np.float32) @ np.asarray(LUMA, dtype=np.float32)


def open_ground(surf: Surfaces, extra: np.ndarray | None = None) -> np.ndarray:
    """Cells where the photo shows plain ground whatever the lean: nothing
    higher than OPEN_MAX_HEIGHT_M in the LiDAR, and OPEN_ROOF_GAP_CELLS from
    any roof. `extra` is and-ed in (cells where the photo exists)."""
    out = (surf.height < OPEN_MAX_HEIGHT_M) & ~_dilate(surf.roof | surf.dense, OPEN_ROOF_GAP_CELLS)
    return out if extra is None else out & extra


def _shade_scores(tangent: np.ndarray, y: np.ndarray, y_std: float, elevations) -> np.ndarray:
    """For each elevation, the correlation between "in shade" (the sky line
    stands above the sun) and darkness (y: minus log luminance, zero mean)."""
    out = np.full(len(elevations), np.nan, dtype=np.float64)
    n = y.size
    for j, el in enumerate(elevations):
        shade = tangent > math.tan(math.radians(el))
        k = int(np.count_nonzero(shade))
        if k < 0.02 * n or k > 0.98 * n:
            continue
        share = k / n
        out[j] = float(y[shade].sum()) / n / (math.sqrt(share * (1.0 - share)) * y_std)
    return out


def _parabola_peak(xs, values, i: int) -> float:
    """The abscissa of the peak of the parabola through the points i - 1, i,
    i + 1 of an evenly spaced series; xs[i] when there is no interior peak."""
    if not 0 < i < len(values) - 1:
        return float(xs[i])
    a, b, c = values[i - 1], values[i], values[i + 1]
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
        return float(xs[i])
    curve = a - 2.0 * b + c
    if curve >= 0:
        return float(xs[i])
    return float(xs[i] + 0.5 * (a - c) / curve * (xs[i + 1] - xs[i]))


def estimate_sun(lum: np.ndarray, valid: np.ndarray, solid: np.ndarray, ground: np.ndarray, res: float = RES_M, *,
                 azimuths, elevations, finest_deg: float = 0.5,
                 max_height_m: float = SOLID_MAX_HEIGHT_M) -> SunFit | None:
    """The sun direction under which the shadow of `solid` lies best on the
    dark cells of a photo.

    lum         the photo's luminance on the LiDAR lattice, [row, col]
    valid       bool, the cells to judge on: open ground the photo shows
                (open_ground). Cells within max_height_m / tan(lowest
                elevation) of the array's sunny edges should be False: their
                shadow may come from beyond the array
    solid, ground   Surfaces.solid and Surfaces.ground on the same lattice
    azimuths    candidate azimuths, evenly spaced and ascending (degrees);
                the best is refined by halving the step down to finest_deg,
                then by a parabola
    elevations  candidate elevations, evenly spaced and ascending; all are
                tried at every azimuth (one pass over the grid gives the sky
                line for an azimuth, and with it the shade for any elevation)

    The measure is the correlation between "in the cast shadow" and minus
    log luminance over the valid cells. It peaks where shadow outlines meet
    the photo's, and needs no threshold on what counts as dark. Buildings
    that changed between photo and LiDAR lower the score but do not move the
    peak. Returns None when fewer than 2,000 valid cells are left or no
    candidate puts between 2 % and 98 % of them in shade."""
    valid = np.asarray(valid, dtype=bool)
    if int(np.count_nonzero(valid)) < 2000:
        return None
    y = -np.log(np.maximum(np.asarray(lum, dtype=np.float32)[valid], LOG_FLOOR)).astype(np.float64)
    y -= y.mean()
    y_std = float(y.std())
    if y_std <= 0:
        return None
    elevations = np.asarray(elevations, dtype=float)
    low_el = max(float(elevations.min()) - 0.5, 1.0)
    cache: dict[float, np.ndarray] = {}

    def scores(az: float) -> np.ndarray:
        key = round(float(az), 4)
        if key not in cache:
            tangent = horizon(solid, ground, az, res, max_height_m, low_el)[valid]
            cache[key] = _shade_scores(tangent, y, y_std, elevations)
        return cache[key]

    azimuths = [float(a) for a in azimuths]
    best_az = max(azimuths, key=lambda a: np.nanmax(scores(a)) if np.isfinite(scores(a)).any() else -np.inf)
    if not np.isfinite(scores(best_az)).any():
        return None
    step = azimuths[1] - azimuths[0] if len(azimuths) > 1 else finest_deg
    while step > finest_deg + 1e-9:
        step /= 2.0
        best_az = max((best_az - step, best_az, best_az + step), key=lambda a: np.nanmax(scores(a)))
    trio = (best_az - step, best_az, best_az + step)
    tops = [float(np.nanmax(scores(a))) if np.isfinite(scores(a)).any() else np.nan for a in trio]
    azimuth = _parabola_peak(trio, tops, 1)
    row = scores(best_az)
    j = int(np.nanargmax(row))
    # on the rim of what was searched: the peak may lie beyond it
    at_edge = (len(azimuths) > 1 and not azimuths[0] < azimuth < azimuths[-1]) or j in (0, len(elevations) - 1)
    elevation = _parabola_peak(elevations, row, j)
    return SunFit(azimuth % 360.0, elevation, float(row[j]), int(y.size), bool(at_edge))


def sun_path(day, lon: float, lat: float, min_elevation_deg: float = 12.0, step_min: float = 20.0) -> list:
    """[(azimuth, elevation)] of the sun through the local solar day `day`
    at lon/lat, every `step_min` minutes while it stands min_elevation_deg
    or more above the horizon: where to look for the sun of a photo whose
    date is known and whose hour is not."""
    if isinstance(day, str):
        day = date.fromisoformat(day)
    midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(hours=lon / 15.0)
    out = []
    for i in range(int(1440 / step_min) + 1):
        az, el = sun_position(midnight + timedelta(minutes=i * step_min), lon, lat)
        if el >= min_elevation_deg:
            out.append((az, el))
    return out


class Sun(NamedTuple):
    """The sun of one flight strip."""

    azimuth: float  # degrees clockwise from north: the direction the shadows are cast with
    elevation: float  # degrees above the horizon
    when: datetime | None  # the moment (UTC) the day's sun stood at that azimuth, when the flight date is known
    fit: SunFit | None  # what the shadows alone said, free of the calendar


def _path_gap(azimuth: float, elevation: float, path) -> float:
    """How far (degrees of arc, roughly) a direction lies from the nearest
    point of a sun path [(azimuth, elevation)]."""
    best = math.inf
    for az, el in path:
        d_az = ((azimuth - az + 180.0) % 360.0 - 180.0) * math.cos(math.radians(el))
        best = min(best, math.hypot(d_az, elevation - el))
    return best


# The search for the sun casts roofs no higher than this: nearly all are, and
# the rays followed are half as long as for SOLID_MAX_HEIGHT_M
SEARCH_MAX_HEIGHT_M = 25.0
# A fit this far (degrees) from the flight day's sun path is not the sun
PATH_TOLERANCE_DEG = 1.5


def find_suns(lum: np.ndarray, valid: np.ndarray, surf: Surfaces, res: float = RES_M, *, day=None, lonlat=None,
              window_m: float = 640.0, fit_m: float = 320.0, margin_m: float = 90.0, coarse: int = 2,
              group_gap_deg: float = 1.5, min_score: float = 0.2, log=None):
    """The sun of every flight strip of a photo, from its shadows: (suns,
    windows). suns is a list of Sun, one per strip, ordered by azimuth;
    windows is the list of window fits behind them, for the report.

    lum, valid   the photo's luminance and the cells to judge on (open_ground)
                 on the LiDAR lattice
    surf         surfaces()
    day, lonlat  the flight date ("YYYY-MM-DD" or a date) and the area's
                 (lon, lat). With them the search follows the sun's path of
                 that day, a fit further than PATH_TOLERANCE_DEG from the
                 path is dropped, and each strip's sun is the day's sun at
                 the azimuth fitted (a single unknown, the time, where the
                 fit alone has two). Without them every direction between 10
                 and 75 degrees of elevation is tried and the fit is used as
                 it is

    The lattice is cut into windows of about window_m, and the middle fit_m
    of each is fitted on every `coarse`-th cell (estimate_sun), after a scan
    of the whole day (or sky) in the three windows with the most open ground
    beside roofs. Fits are grouped by azimuth: windows whose azimuths chain
    within group_gap_deg of each other are one strip if they are at least
    two and at least 15 % of the windows fitted (a window that straddles two
    strips fits neither sun and stands alone or nearly). Each strip's
    direction is fitted again at full resolution in its three best windows,
    the median of which is the `fit` of its Sun.

    Raises ValueError when no window gives a fit."""
    say = log or (lambda *_: None)
    rows, cols = lum.shape
    step = max(1, int(round(window_m / res)))
    half_fit = max(1, int(round(fit_m / res / 2)))
    margin = int(round(margin_m / res))
    path = None
    if day is not None and lonlat is not None:
        path = sun_path(day, lonlat[0], lonlat[1], min_elevation_deg=8.0, step_min=4.0)
    # every fourth cell is enough to count the open ground that has a roof within about 20 m
    useful_map = valid[::4, ::4] & (_box_sum(surf.roof[::4, ::4], 10) > 0)
    windows = []
    n_r, n_c = max(1, round(rows / step)), max(1, round(cols / step))
    for i in range(n_r):
        for j in range(n_c):
            mid_r, mid_c = int((i + 0.5) * rows / n_r), int((j + 0.5) * cols / n_c)
            r0, r1 = max(0, mid_r - half_fit), min(rows, mid_r + half_fit)
            c0, c1 = max(0, mid_c - half_fit), min(cols, mid_c + half_fit)
            useful = int(np.count_nonzero(useful_map[r0 // 4:r1 // 4, c0 // 4:c1 // 4]))
            windows.append({"rows": (r0, r1), "cols": (c0, c1), "useful": useful, "fit": None, "fine": None,
                            "strip": None})

    def arrays(w, dec):
        (r0, r1), (c0, c1) = w["rows"], w["cols"]
        big = (max(0, r0 - margin), min(rows, r1 + margin), max(0, c0 - margin), min(cols, c1 + margin))
        v = np.zeros((big[1] - big[0], big[3] - big[2]), dtype=bool)
        v[r0 - big[0]:r1 - big[0], c0 - big[2]:c1 - big[2]] = valid[r0:r1, c0:c1]
        sl = (slice(big[0], big[1], dec), slice(big[2], big[3], dec))
        return lum[sl], v[::dec, ::dec], surf.solid[sl], surf.ground[sl]

    def candidates(az_lo=None, az_hi=None, az_step=3.0):
        if path is not None:
            pts = [(a, e) for a, e in path if e >= 15.0 and (az_lo is None or az_lo <= a <= az_hi)]
            pts = pts or [(a, e) for a, e in path if e >= 15.0] or list(path)
            a0, a1 = min(a for a, _ in pts), max(a for a, _ in pts)
            e0, e1 = min(e for _, e in pts) - 3.0, max(e for _, e in pts) + 3.0
            return np.arange(a0, a1 + az_step / 2, az_step), np.arange(max(e0, 5.0), e1 + 0.01, 0.25)
        if az_lo is None:
            return np.arange(0.0, 360.0, 6.0), np.arange(10.0, 75.01, 1.0)
        return np.arange(az_lo, az_hi + az_step / 2, az_step), np.arange(10.0, 75.01, 0.5)

    def acceptable(fit):
        return (fit is not None and not fit.at_edge and fit.score >= min_score
                and (path is None or _path_gap(fit.azimuth, fit.elevation, path) <= PATH_TOLERANCE_DEG))

    usable = [k for k, w in enumerate(windows) if w["useful"] >= 300]
    scanned = []
    for k in sorted(usable, key=lambda k: (-windows[k]["useful"], k))[:3]:
        azs, els = candidates(az_step=6.0)
        fit = estimate_sun(*arrays(windows[k], 2 * coarse), res * 2 * coarse, azimuths=azs, elevations=els,
                           finest_deg=1.5, max_height_m=SEARCH_MAX_HEIGHT_M)
        say(f"    scan in window {k}: {fit}")
        if fit is not None and not fit.at_edge and (path is None or _path_gap(fit.azimuth, fit.elevation, path) <= 3.0):
            scanned.append(fit.azimuth)
    if not scanned:
        raise ValueError("no sun direction could be found from the shadows: no window of the photo gave a fit")
    azs, els = candidates(min(scanned) - 12.0, max(scanned) + 12.0, 3.0)
    for k in usable:
        windows[k]["fit"] = estimate_sun(*arrays(windows[k], coarse), res * coarse, azimuths=azs, elevations=els,
                                         finest_deg=0.75, max_height_m=SEARCH_MAX_HEIGHT_M)
    good = sorted((k for k in usable if acceptable(windows[k]["fit"])), key=lambda k: (windows[k]["fit"].azimuth, k))
    if not good:
        raise ValueError("no sun direction could be found from the shadows: every window's fit was rejected")
    groups, current = [], [good[0]]
    for k in good[1:]:
        if windows[k]["fit"].azimuth - windows[current[-1]]["fit"].azimuth <= group_gap_deg:
            current.append(k)
        else:
            groups.append(current)
            current = [k]
    groups.append(current)
    need = max(2, math.ceil(0.15 * len(good)))
    kept = [g for g in groups if len(g) >= need]
    if not kept:  # a small area: its best window speaks for it
        kept = [max(groups, key=lambda g: max(windows[k]["fit"].score for k in g))]
    suns = []
    for g in kept:
        best = sorted(g, key=lambda k: (-windows[k]["fit"].score * math.sqrt(windows[k]["fit"].cells), k))[:3]
        az0 = float(np.median([windows[k]["fit"].azimuth for k in g]))
        el0 = float(np.median([windows[k]["fit"].elevation for k in g]))
        fine = []
        for k in best:
            fit = estimate_sun(*arrays(windows[k], 1), res, azimuths=az0 + 0.75 * np.arange(-3, 4),
                               elevations=np.arange(el0 - 2.5, el0 + 2.51, 0.125), finest_deg=0.375,
                               max_height_m=SEARCH_MAX_HEIGHT_M)
            windows[k]["fine"] = fit
            if fit is not None and not fit.at_edge:
                fine.append(fit)
        if fine:
            fit = SunFit(float(np.median([f.azimuth for f in fine])), float(np.median([f.elevation for f in fine])),
                         float(np.median([f.score for f in fine])), int(sum(f.cells for f in fine)), False)
        else:
            fit = SunFit(az0, el0, float(np.median([windows[k]["fit"].score for k in g])),
                         int(sum(windows[k]["fit"].cells for k in g)), False)
        when = sun_time(day, lonlat[0], lonlat[1], fit.azimuth) if path is not None else None
        if when is not None:
            suns.append(Sun(fit.azimuth, sun_position(when, lonlat[0], lonlat[1])[1], when, fit))
        else:
            suns.append(Sun(fit.azimuth, fit.elevation, None, fit))
        for k in g:
            windows[k]["strip"] = len(suns) - 1
        say(f"    strip {len(suns) - 1}: {len(g)} windows; the shadows say azimuth {fit.azimuth:.2f}, elevation "
            f"{fit.elevation:.2f}; used: {suns[-1].azimuth:.2f}, {suns[-1].elevation:.2f}"
            + (f" (the sun at {when:%H:%M:%S} UTC)" if when is not None else ""))
    return suns, windows


def _strip_darkness(lum: np.ndarray, valid: np.ndarray, shades) -> np.ndarray | None:
    """What the photo says where the candidate suns' solid shadows differ:
    float32, +1 where a valid cell is as dark as shade, -1 where it is as
    light as sunlit ground, 0 where the candidates agree (or the cell is not
    valid). A cell that is dark where only one candidate has shade speaks
    for that one: its vote for a candidate is this value where the candidate
    has shade and minus this value where it has none. None when there is
    nothing to tell the candidates by (one candidate, no cell where they
    differ, or shade that is not darker than sunlit ground)."""
    if len(shades) == 1:
        return None
    any_shade = np.logical_or.reduce(shades)
    all_shade = np.logical_and.reduce(shades)
    differ = any_shade & ~all_shade & valid
    log_lum = np.log(np.maximum(np.asarray(lum, dtype=np.float32), LOG_FLOOR))
    in_shade, in_sun = valid & all_shade, valid & ~any_shade
    if not in_shade.any() or not in_sun.any() or not differ.any():
        return None
    lo, hi = _median(log_lum[in_shade]), _median(log_lum[in_sun])
    if hi - lo < 0.1:
        return None
    dark = np.clip(((lo + hi) / 2.0 - log_lum) / ((hi - lo) / 2.0), -1.0, 1.0)  # +1 as dark as shade, -1 as sunlit
    dark[~differ] = 0.0
    return dark


def _seam_sure(label: np.ndarray, res: float = RES_M, radius_m: float = 30.0) -> np.ndarray:
    """bool: False within radius_m of a change of `label` (a seam between
    strips), where a shadow may have been exposed under either sun."""
    block = max(1, int(round(radius_m / res / 10.0)))
    edge = np.zeros(label.shape, dtype=bool)
    edge[1:, :] |= label[1:, :] != label[:-1, :]
    edge[:, 1:] |= label[:, 1:] != label[:, :-1]
    if not edge.any():
        return np.ones(label.shape, dtype=bool)
    near = _box_sum(_block_sums(edge, block) > 0, max(1, int(round(radius_m / res / block)))) > 0.5
    rows = np.minimum(np.arange(label.shape[0]) // block, near.shape[0] - 1)
    cols = np.minimum(np.arange(label.shape[1]) // block, near.shape[1] - 1)
    return ~near[rows][:, cols]


# A strip's shadows say which sun lit it when they are enough to say it: the
# cells of its open ground where the suns' solid shadows differ (counted on
# every second cell, as they are cast), STRIP_MIN_CELLS of them or more, and
# the best sun's votes ahead of the next sun's by STRIP_MIN_MARGIN per cell.
# Media's two strips have 30,732 and 24,706 such cells and margins of 0.50
# and 0.62; a town of fourteen boxes cut in two had 53 on one side, 13 votes
# of them for the wrong sun (the diff review, R-shadows-07, whose numbers
# these are: a few hundred cells, a fifth of them)
STRIP_MIN_CELLS = 200
STRIP_MIN_MARGIN = 0.2


def match_strips(strips: np.ndarray, surf: "Surfaces", suns, lum: np.ndarray, valid: np.ndarray,
                 res: float = RES_M, *, evidence: dict | None = None) -> tuple[np.ndarray, dict]:
    """A strip raster made elsewhere, as this module's label: (label, suns
    of the strips). label is uint8, the index into `suns` of the sun that
    lit each cell; the dict gives that index for every value of `strips`.

    strips  an integer raster on the LiDAR lattice: which flight strip
            photographed each cell (trueortho.strip_raster of the lean
            model, which the true-ortho step moved the roofs by). Its values
            are that module's strip numbers, in no order this module knows
    suns    one Sun per strip found here, in this module's order (azimuth)
    evidence  a dict to fill, or None: per value of `strips` what decided
            its sun: {"sun": index, "cells": the cells where the suns'
            shadows differ, "votes": [per sun], "margin": the best sun's
            votes less the next one's, per cell, "sure": whether that was
            enough (STRIP_*), "by": "its shadows", "the sun that is left",
            "the whole photo" or "one sun"}. JSON-ready

    Which sun belongs to which strip is asked of the photo, as assign_strips
    asks it of every neighbourhood, but once for a whole strip: over all the
    open ground of a strip, the cells where the suns' solid shadows differ
    vote (a dark cell for the sun that has shade there, a bright one against
    it), and the strip takes the sun with the most votes. Millions of cells
    decide it, so no patch of woods or a rail yard gets a sun of its own
    (the review of Nov. 24, RP-06: seven islands of the wrong strip, up to
    900 m from the seam, where the votes of a neighbourhood were noise).

    A strip with few shadows has few votes, and the most of a few is noise
    (STRIP_*). Such a strip is not `sure`. If it is the only one, and the
    sure strips leave one sun untaken, it takes that sun: every sun was
    found on some strip's shadows. Otherwise it keeps what votes it has, or
    without a single one the sun the whole photo votes for; `evidence` says
    which, and build_model warns and puts it in the report. Two strips may
    share a sun; the shadows are cast on every second cell, as in
    cast_shadows."""
    suns = tuple(suns)
    strips = np.asarray(strips)
    if strips.shape != surf.ground.shape:
        raise ValueError(f"the strip raster is {strips.shape}, the LiDAR grid {surf.ground.shape}")
    step = 512  # in strips of rows: the raster's values are few, but a sorted copy of all of it is large
    ids = np.unique(np.concatenate([np.unique(strips[r:r + step]) for r in range(0, strips.shape[0], step)]))
    if len(suns) == 1:
        if evidence is not None:
            evidence.update({int(i): {"sun": 0, "cells": 0, "votes": [0.0], "margin": 0.0, "sure": True, "by": "one sun"}
                             for i in ids})
        return np.zeros(strips.shape, dtype=np.uint8), {int(i): 0 for i in ids}
    thin = (slice(None, None, 2), slice(None, None, 2))
    quick = [cast(surf.solid[thin], sun.azimuth, sun.elevation, 2 * res, SOLID_MAX_HEIGHT_M) - surf.ground[thin]
             > SHADE_TOL_M for sun in suns]
    dark = _strip_darkness(lum[thin], valid[thin], quick)
    votes = np.zeros((len(suns), len(ids)))
    cells = np.zeros(len(ids))
    if dark is not None:
        index = np.searchsorted(ids, strips[thin]).ravel()
        for s_i, shade in enumerate(quick):
            votes[s_i] = np.bincount(index, weights=np.where(shade, dark, -dark).ravel(), minlength=len(ids))
        differ = np.logical_or.reduce(quick) & ~np.logical_and.reduce(quick) & valid[thin]
        cells = np.bincount(index, weights=differ.ravel(), minlength=len(ids))
        del index, differ
    whole = int(np.argmax(votes.sum(axis=1)))
    voted = np.ptp(votes, axis=0) > 0
    sun_of = np.where(voted, np.argmax(votes, axis=0), whole).astype(np.uint8)
    ranked = np.sort(votes, axis=0)
    margin = (ranked[-1] - ranked[-2]) / np.maximum(cells, 1.0)
    sure = (cells >= STRIP_MIN_CELLS) & (margin >= STRIP_MIN_MARGIN)
    by = np.where(voted, "its shadows", "the whole photo").astype(object)
    left = sorted(set(range(len(suns))) - {int(k) for k in sun_of[sure]})
    if int((~sure).sum()) == 1 and len(left) == 1:
        sun_of[~sure] = left[0]
        by[~sure] = "the sun that is left"
    if evidence is not None:
        evidence.update({int(i): {"sun": int(sun_of[k]), "cells": int(cells[k]),
                                  "votes": [round(float(v), 1) for v in votes[:, k]],
                                  "margin": round(float(margin[k]), 3), "sure": bool(sure[k]), "by": str(by[k])}
                         for k, i in enumerate(ids)})
    label = np.empty(strips.shape, dtype=np.uint8)
    for r in range(0, strips.shape[0], step):
        label[r:r + step] = sun_of[np.searchsorted(ids, strips[r:r + step])]
    return label, {int(i): int(k) for i, k in zip(ids, sun_of)}


def assign_strips(lum: np.ndarray, valid: np.ndarray, shades, res: float = RES_M,
                  radius_m: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Which strip's sun lit each cell: (label, sure). label is uint8, an
    index into `shades`; sure is False within radius_m of a change of label,
    where a shadow may have been exposed under either sun.

    shades is one bool array per candidate sun: the solid shadow on the
    ground under it. Where the candidates' shadows differ, the photo says
    which is there: a cell that is dark where only one of them has shade
    speaks for that one, a bright cell against it. A strip is one piece of
    ground, so the votes are first summed over three times radius_m, which
    gives each strip its territory without islands; only near the border
    between two territories do the votes within radius_m decide, and a
    majority filter then straightens what is left. Media's seam shows as one
    clean line this way, to about 30 m."""
    shades = [np.asarray(s, dtype=bool) for s in shades]
    shape = shades[0].shape
    alone = np.zeros(shape, dtype=np.uint8), np.ones(shape, dtype=bool)
    dark = _strip_darkness(lum, valid, shades)
    if dark is None:
        return alone
    # the votes, summed over blocks of a tenth of the radius: every later sum is a sum of blocks
    block = max(1, int(round(radius_m / res / 10.0)))
    votes = [_block_sums(np.where(s, dark, -dark), block).astype(np.float32) for s in shades]
    del dark
    r = max(1, int(round(radius_m / res / block)))

    def winner(radius):
        return np.argmax(np.stack([_box_sum(_box_sum(v, radius), radius) for v in votes]), axis=0).astype(np.uint8)

    def border(lab, radius):
        edge = np.zeros(lab.shape, dtype=bool)
        edge[1:, :] |= lab[1:, :] != lab[:-1, :]
        edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
        return _box_sum(edge, radius) > 0.5

    wide = winner(3 * r)
    near = border(wide, 3 * r)
    lab = np.where(near, winner(r), wide)
    counts = np.stack([_box_sum(lab == k, max(1, r // 2)) for k in range(len(shades))])
    lab = np.argmax(counts, axis=0).astype(np.uint8)
    unsure = border(lab, r)
    rows = np.minimum(np.arange(shape[0]) // block, lab.shape[0] - 1)
    cols = np.minimum(np.arange(shape[1]) // block, lab.shape[1] - 1)
    return lab[rows][:, cols], ~unsure[rows][:, cols]


# ---------------------------------------------------------------- the model: where shade is, and how dark

# A ground cell is in a cast shadow when the shadow's top passes this far
# over it. With the eaves on the surface, 0.1 m puts the cast outline on the
# photo's (see EAVE_BELOW_M); the terrain's own ripple is a few centimetres.
SHADE_TOL_M = 0.1
# ... and a roof cell when the shadow's top passes this far over the roof:
# the same. (A larger margin would cut every shadow's far end short by the
# margin over the sun's tangent, half a metre for 0.3 m. A roof's own
# ripple throws no shadow on it anyway: the ray toward the sun climbs 0.29 m
# per cell at Media's sun, so the next cell must stand 0.4 m higher.)
ROOF_SHADE_TOL_M = SHADE_TOL_M
# Trees and other loose things are cast as far as a 45 m crown reaches (one
# cell in a thousand of Media's stands higher over its ground)
LOOSE_MAX_HEIGHT_M = 45.0
# A shadow is followed as far as the tallest thing over its own ground could
# throw it onto ground this much lower (m)
CAST_FALL_M = 8.0
# The outermost cells of a solid shadow, where its outline is not trusted and
# the photo decides pixel by pixel: full trust from the second cell in
# (0.5 m; the cast outline lies within 0.3 m of the photo's on average).
# ShadowModel.core is CORE_EDGE (of 1) on the first row of cells inside the
# cast outline, 1 from CORE_RAMP_CELLS further in
CORE_RAMP_CELLS = 1
CORE_EDGE = 0.25
# Shade may lie this far (cells) beyond a cast outline: crowns have grown in
# the four years between photo and LiDAR, and outlines are good to a metre
ZONE_GROW_CELLS = 3
# ... and this far beyond a solid shadow's outline the geometry itself is
# taken to say shade (ShadowModel.firm)
FIRM_GROW_CELLS = ZONE_GROW_CELLS
# Where the light is measured first: cells 1 to 3 m inside a solid shadow's
# outline against cells 1 to 3 m outside it (and outside every loose
# shadow), the same kind of ground, within one window of 2 x 2 blocks of
# RIM_BLOCK_CELLS (16 m)
RIM_CELLS = (2, 6)
RIM_BLOCK_CELLS = 16
RIM_MIN_CELLS = 8
# A window's gain further than this (natural log) from its strip's is a
# change of material across the edge, not light; and the local field (each
# window's own gain, leaning on the windows around it by half their weight)
# may move the gain by no more than LOCAL_LIMIT
LOCAL_OUTLIER = 0.6
LOCAL_LIMIT = 0.5
# Shade is not one darkness. Deep in a big shadow less sky is seen (Media's
# roads are 2.2 times darker than sunlit 1.5 m inside the outline and 2.6
# times 10 m inside); in a street between sunlit brick fronts it is lighter
# and warmer. So inside a shadow the gain is what brings the shade there, on
# average over LEVEL_BLOCK_CELLS blocks and their neighbours (about 12 m),
# to the sunlit level of the same kind of ground around it, channel by
# channel. It may differ from the rim gain by no more than LEVEL_LIMIT in
# brightness (natural log: 1.8 times) and LEVEL_TINT_LIMIT per channel
# beyond that, and counts in proportion to the shaded cells it rests on
# (half at LEVEL_HALF_CELLS)
LEVEL_BLOCK_CELLS = 8
LEVEL_LIMIT = 0.6
LEVEL_TINT_LIMIT = 0.25
LEVEL_HALF_CELLS = 60.0
# ... and with the distance from sunlit ground: by LEVEL_RIM_SHARE up to
# LEVEL_FROM_M (there the rim gain was measured, on the very ground the
# outline crosses; the two estimates err differently, and their mean is
# closer than either), fully from LEVEL_FULL_M
LEVEL_RIM_SHARE = 0.75
LEVEL_FROM_M = 2.0
LEVEL_FULL_M = 6.0
# The shade whose level is taken: cells well inside a solid shadow, and
# cells in a thick canopy's shadow that the photo shows as dark as
# LEVEL_SEEN_DARK of the way to rim shade (in logarithms) and as blue as
# LEVEL_SEEN_BLUE of the way
LEVEL_SEEN_DARK = 0.7
LEVEL_SEEN_BLUE = 0.5
# ... and only cells whose luminance is no more than LEVEL_BAND[0] (natural
# log) under and LEVEL_BAND[1] over what the rim gain predicts for shade
# there: a white car parked in the shade is not shaded ground
LEVEL_BAND = (0.8, 0.5)
# The smooth fields (gains, sunlit reference levels) are kept on every
# FIELD_STEP-th cell of the lattice (2 m); the sunlit references are
# measured in blocks of LIT_BLOCK_CELLS (16 m)
FIELD_STEP = 4
LIT_BLOCK_CELLS = 32
LIT_MIN_CELLS = 40
# A cell is a sample of sunlit ground when no cast shadow is near and it is
# no more than this much darker or lighter (natural log of luminance) or
# bluer (of blue / red) than the median sunlit ground of its kind in its
# strip: not a half-shaded gap between trees, a white car or a painted line
SUNLIT_DARKER = 0.35
SUNLIT_LIGHTER = 0.35
SUNLIT_BLUER = 0.15
# Roofs (build_model(relight_roofs=True)). A shadow that something else
# throws on a roof is relit with the gain of open ground at that place; the
# roof's own shading stays. What tells the two apart is the direct light a
# cell's slope gets, per unit of what flat ground gets: the cosine of the
# sun's angle to the roof's normal over the sine of its elevation. It is 1 on
# a flat roof, up to 2 on a slope that faces the sun, 0 on one turned from
# it. Under the sky alone every slope gets about the same, so the shade gain
# of a slope is 1 + (gain - 1) x that share: none for a slope turned from
# the sun, whose dark is its own (with roof_tier_sides photo the only cue of
# a roof's pitch), the whole gain for a flat roof.
# The slope is read off the LiDAR roof between neighbours on the same roof
# no more than ROOF_STEP_M apart in height (a wall or a parapet is no
# slope): a cell's own is the mean of its steps to both neighbours, or the
# steeper step where the two differ by more than ROOF_CREASE_M (the cell
# beside a ridge belongs to the facet it lies on, not half to the one
# across); and a cell's slope is the median of the own slopes of the
# 2 x ROOF_SLOPE_CELLS + 1 cells around on the same roof. (The LiDAR's
# ripple of a few centimetres between half-metre cells is a slope of 10 %;
# the median keeps a facet's slope up to its ridge and passes over a vent.)
ROOF_STEP_M = 1.0
ROOF_CREASE_M = ROOF_MAX_RESID_M  # what a roof's own ripple may be
ROOF_SLOPE_CELLS = 2
ROOF_SUN_MAX = 2.0
# ... but not for a slope in grazing light. Under Media's sun, 29 to 30
# degrees up, an ordinary north slope of 25 to 30 degrees gets a tenth or two
# of flat ground's direct light: nearly all of its dark is its own, and
# whether something else's shadow lies on it besides is read off heights good
# to centimetres, a ridge that shades it or does not. Lifted by its slope's
# share wherever the cast said shadow, such slopes came out in cell-shaped
# blotches: 9,019 m2 on 260 of Media's buildings were lifted by 15 % or more
# (the diff review, R-shadows-04). A slope that gets under ROOF_GRAZE[0] of
# flat ground's light keeps the photo's shading like one turned from the
# sun, and is no part of a shadow to be lifted; from ROOF_GRAZE[1] on a
# shadow on it is lifted by the slope's whole share; between the two by the
# share times how far it has come from the one to the other (_gain_share).
# The lead's numbers for the fix round's repair; one town under one sun
ROOF_GRAZE = (0.3, 0.6)
# LiDAR roof cells this close (cells: 1.5 m) to a plan belong to its roof
# where they continue its surface (no step of ROOF_STEP_M): the eaves, which
# a plan drawn at the walls leaves out. A porch roof a storey lower is none
ROOF_EAVE_CELLS = 3
# No relit roof cell ends brighter than the well-lit cells of its own roof:
# cells ROOF_LIT_GAP_CELLS from any shadow cast on the roof (of anything,
# trees too) whose slope gets ROOF_LIT_SUN or more of flat ground's direct
# light. Their median colour is the roof's colour in the sun, if there are
# ROOF_LIT_MIN_CELLS (6 m2) of them; a cell's own is that colour times the
# ratio of the light its slope gets to theirs
ROOF_LIT_GAP_CELLS = 2
ROOF_LIT_SUN = 0.5
ROOF_LIT_MIN_CELLS = 24
# ... averaged over 2 x ROOF_CAP_PX + 1 pixels (a metre), so that the roof's
# grain is kept where the limit holds the gain back
ROOF_CAP_PX = 2
# ... and a pixel that is itself as light as that colour is left alone: its
# share of shade counts in full only from ROOF_DARK_FULL of the way (in
# luminance) from that colour to full shade. (Well inside a cast outline
# the ground's rule goes by the blueness of a pixel's neighbourhood; on a
# roof judged by its own colour, a sunlit pixel beside a shadow's true edge
# would be lifted with it.)
ROOF_DARK_FULL = 0.5
# Shade that only a looser shadow promises (thick canopy, bare crowns) is
# lifted on a roof that has its own colour in the sun to be judged by, by
# the rule of a shadow's rim: as dark as the pixel is against that colour,
# held near the blueness of its neighbourhood. ROOF_MAYBE marks such cells
# in ShadowModel.roof_core (under CORE_EDGE: they are not within a solid
# shadow's outline, where a dark pixel alone counts as shaded)
ROOF_TREE_SHADE = True
ROOF_MAYBE = 16
# A roof without a colour of its own (no well-lit cells, and too few cells
# outside the solid shadows to take the brightest of: 168 of Media's 3,012)
# is read against sunlit paving, and by its darkness alone, in a solid
# shadow and in a looser one alike. Nobody knows how light such a roof is
# in the sun, and how blue it is says nothing: slate and membranes are blue
# in the sun, so against paving they read as full shade whatever the shade,
# and took the whole gain up to twice the level of paving (the diff review,
# R-shadows-01: pale patches with a hard edge beside the rest of the roof,
# whose looser shade was left). So such a roof is lifted as far as its
# darkness says and never past ROOF_UNKNOWN_CAP times sunlit paving: a roof
# as light as paving or lighter comes back to paving's level at most, a
# darker one takes the gain of full shade. (What darkness cannot tell: a
# roof that is dark in the sun, in a shade lighter than the ground's, is
# lifted past its colour, to under paving's level still.) How much of the
# shade's blue goes follows the same fraction: a roof lighter than paving,
# held at paving's level, keeps a part of the shade's blue (the relit parts
# of Media's 88 such roofs in frames are 7 % bluer than its sunlit roofs in
# the median). Taking all of the blue off wherever a solid shadow is sure
# was tried and taken out again: pixel by pixel it left olive patches
# beside blue ones.
ROOF_UNKNOWN_CAP = 1.0
# A roof is not of one colour (a membrane and its panels, two kinds of
# shingle, a weathered half), and its shade is not the ground's (a roof sees
# more of the sky than a yard between walls, and less under a tall wall).
# With one colour per roof and the paving's gain, a shadow lifted on Media's
# roofs ended at 0.85 of the sunlit roof beside it in the median, under 0.8
# on 2,810 of 6,544 m2 judged: 1,466 m2 held under the roof's one colour,
# 1,195 m2 short of gain (the diff review, R-shadows-03). So:
# - a cell's colour in the sun is that of the well-lit cells of its own
#   level of its roof (the roof's cells that hang together without a step of
#   ROOF_STEP_M: a penthouse and the roof it stands on are two levels, often
#   of two materials) within ROOF_NEAR_CELLS (5 m, the review's reach), each
#   by the light its slope gets, where ROOF_NEAR_MIN_CELLS of them lie that
#   near; further from them the nearest such colour; the roof's one colour
#   where its level has no well-lit cells, or the roof none (a roof judged
#   by its brightest cells);
# - a roof's own gain is measured on the roof: what its cells well inside a
#   solid shadow, on slopes that take their whole share (ROOF_GRAZE[1]), need
#   to come to their colour in the sun, over what the paving's gain gives
#   them: the median, if the roof has ROOF_GAIN_MIN_CELLS such cells (6 m2),
#   held within ROOF_GAIN_RANGE: never under the paving's gain (where shade
#   on a roof is lighter than on the ground the roof's own colour stops the
#   lift, and the paving's gain leaves room for the photo's reading to fall
#   short) and at most twice it (a skylight or a panel in the shadow is no
#   measure of the shade). ShadowModel.roof_gain holds it; a roof without
#   one takes the paving's gain as before
ROOF_NEAR_CELLS = 10
ROOF_NEAR_MIN_CELLS = 6
ROOF_GAIN_MIN_CELLS = 24
ROOF_GAIN_RANGE = (1.0, 2.0)
ROOF_GAIN_UNIT = 64  # ShadowModel.roof_gain: this many counts are a gain of 1 (0: none measured)
# ... or, without well-lit cells, has ROOF_BRIGHT_MIN_CELLS cells (20 m2)
# outside the solid shadows whose slope gets ROOF_LIT_SUN: its colour in
# the sun is then that of the brightest of them, the band between these
# two quantiles of their luminance (_roof_light)
ROOF_BRIGHT_BAND = (0.8, 0.9)
ROOF_BRIGHT_MIN_CELLS = 80
# LiDAR roofs the scene does not draw (build_model(roofs=..., ndvi=...)). The
# roof rule finds more than the plans hold: sheds, porch roofs, carports,
# vans (the LiDAR is four years younger than the photo), and hedges and
# smooth evergreens that pass for roofs. None of it was ever relit, and with
# the ground round it relit it stood as dark holes: 1,245 in Media's frames
# (the diff review, R-shadows-05; 788 before the fix round, which took the
# padding off them). With the photo's near-infrared band a piece of such
# roof (4-connected, off the plans and their eaves) is told from foliage: it
# is relit as the ground beside it when it is low, its median height over
# the terrain under UNDRAWN_LOW_M (one storey: a shed, a porch, a garage; the
# band is not true-ortho corrected, and at 4 m a roof's picture lies 1.8 m
# beside it), and shows no vegetation, the median NDVI of its cells under
# UNDRAWN_NDVI (roofs and paving measure 0.03 to 0.04, lawns 0.30; of
# Media's low pieces, those under 0.3 were sheds, vans and shaded ground in
# every one of 36 looked at, those from 0.4 on hedges and evergreens in 12
# of 15 and dark patches nobody could name in 3, and between the two it was
# either: they are left), on half its cells or more. Hedges, crowns and
# anything taller stay as they are
UNDRAWN_LOW_M = 4.0
UNDRAWN_NDVI = 0.3
# Which shadows lie on such a piece depends on what the photo shows there.
# A shed stands as high as the LiDAR says, and the shadows on its roof are
# those cast at that height; at the ground under it every cell lies in the
# shed's own shadow, and a dark shed in the sun would be lifted as shade. A
# van that parked there four years after the flight is not in the photo at
# all: the photo shows the ground, and the ground's shadows. The photo says
# which: a piece shows what the ground beside it shows when UNDRAWN_LIKE[2]
# of the ground cells 1.5 to 2 m around it (UNDRAWN_RING_CELLS) have the
# piece's median colour, within UNDRAWN_LIKE[0] in the natural logarithm of
# luminance and UNDRAWN_LIKE[1] in that of blue over red (a share of the
# cells, not their median: a shadow's edge often runs through the ring).
# Such a piece takes the ground's shadows; any other shows something of its
# own and takes those that fall on its top. (Shade is half as blue again as
# sunlit ground: a dark roof in the sun is as dark as shaded paving and a
# quarter less blue.)
UNDRAWN_RING_CELLS = (2, 4)
UNDRAWN_LIKE = (0.2, 0.1, 1.0 / 3.0)
# Ground that shows no vegetation in the band (build_model(roofs=..., ndvi=...)). The land cover calls car
# parks, yards, drives and a railway's bed Low Vegetation, and as a lawn such ground is brought to the lawn's
# level and asked for the lawn's proof of shade; the lawn step, which reads the band, no longer paints it
# green, so what this step leaves dark on it shows (the first verification of the ground, V2-01: 130 regions
# in Media's frames over 25 levels darker than under the old paint). A cell whose NDVI over its 3 x 3 cells is
# under BARE_NDVI is judged as paving, whatever the land cover calls it: its pixels are read against the
# sunlit paving and lifted by the paving's gain, and its own shade takes part in the level of the paving's
# shade there. All else of the light is measured on the land cover's kinds as before: the rim gains, both
# fields of the lawns and the paving's sunlit colour (such ground is read against that colour, it is no part
# of it: tan bare ground in the sun made it light and warm, and sunlit asphalt beside it was lifted past its
# own colour). Lawn that shows vegetation is judged as before, yet within LIT_RADIUS_M of such ground its
# pixels can come out a little different, because the pixel rule counts the sunlit ground of a pixel's own
# kind around it: of Media's 6.8 million such cells in frames 5,270 move by over 10 levels and 525 by over
# 25, all but 110 and 5 of them within 6 m of ground that changed its kind (and those few on or beside a
# cell of paving whose shade is newly believed).
# Where the number comes from: Media's sunlit Low Vegetation cells by that NDVI are, in the two strips,
# 105/110/111 and 115/121/122 under 0.05 and 125/126/117 and 133/135/127 from 0.05 to 0.10, as neutral as
# paving (123/129/127; blue over red 0.96 to 1.08); from 0.10 to 0.15 they are 138/129/111 and 145/138/123
# (blue over red 0.82 to 0.85), the colour of dormant grass, as all above. In a solid shadow 9 % of the
# vegetation cells read under 0.10 and 75 % of the paved ones; the lawn step paints nothing under the same
# value (lawns.LANDCOVER "ndvi_paint"). Working range on Media's whole area 0.08 to 0.12 (445,000 to 691,000
# cells of its vegetation without a signal; 560,000 at 0.10; at 0.08 seven regions of 18 m2 or more move by
# over 25 levels, 272 m2, four of them paving left dark again; at 0.12 six, 177 m2, three of them paving
# relit); the tests pin the value itself, at 0.09 and 0.11. Dark things read high in this band whatever they
# are (water 0.12 in the median, a pond 0.21, a pool's cover 0.28), and so does bare ground in deep shade
# (Media's tennis courts under trees 0.26, the bed of its railway in a wood's shade 0.17 to 0.26): what reads
# over the value in the shade is never taken for bare by itself (it is believed only with the paving of a
# window whose cells without a signal are as dark as shade). The other way round the band can fail: a
# dormant lawn reads 0.11 to 0.16 in the sun and under 0.10 in part of a shadow, and that part is then
# judged as paving and comes out grey in a tan lawn (Media: the shadow of a crown at frame_09_03 (964,240),
# 1,280 px of a frame; 130 of the 795 pieces of 10 m2 judged against the land cover lie as islands in lawn
# with a signal, most of them pads, drives and paths, a few of them lawn: the review of Nov. 25,
# R-shadows3-03. Not repaired: to tell them apart the sunlit ground round a piece would have to be asked,
# and a lot under trees has lawn round it too)
BARE_NDVI = 0.10
# ... but the band is not true-ortho corrected: a roof's picture lies beside its roof in it, up to BAND_LEAN
# metres per metre of the roof's height (the lean of Media's photo as fetched: correct()'s default `lean`),
# on ground the true-ortho step made up from what lies around. Of Media's 559,526 vegetation cells without a
# signal 144,074 lie on such ground: lawn beside a house, where the band shows the house. So a piece
# (4-connected) of vegetation without a signal counts only when BARE_BEYOND of it lies beyond that reach of
# every roof (the plans and the LiDAR's; the reach by the roof's height in steps of BAND_REACH_STEP_M, on
# every side: this step does not know which way the photo leaned): that keeps 6,692 of those cells and lets
# 137,382 go, with 158,769 cells of real ground beside buildings, which stay what the land cover says (at 0.3
# of a piece it keeps 16,037 and lets 119,122 of the real ones go; with the reach in steps of 4 to 25 m,
# LEAN_BANDS_M, 4,008 and 200,489). And a piece under BARE_MIN_M2 is a stepping stone or the band's noise.
# With the true-ortho step's own mask of the ground it made up (made_up=) the reach is not needed, and the
# rule comes up to every wall: a piece counts with its cells off that ground and a cell from it.
# (BAND_LEAN has no working range of its own: it is the photo's lean. The others, with the regions of 18 m2
# or more that move by over 25 levels at their ends on Media: BAND_REACH_STEP_M 1 to 4, three and four
# regions, 82 and 101 m2; BARE_BEYOND 0.3 to 0.6, nine and four, 491 and 133 m2 (at 0.3 a car park under a
# tall wall is relit, frame_06_05 (936,184)); BARE_MIN_M2 1 to 5, none)
BAND_LEAN = 0.45
BAND_REACH_STEP_M = 2.0
BARE_BEYOND = 0.5
BARE_MIN_M2 = 2.5
# A cast shadow on such ground needs no sunlit ground of its kind in the same window to be believed
# (THICK_CONFIRM), and no thick canopy: the cells of a 16 m window that lie in a thick canopy's shade or, under
# open sky, in any looser shadow, THICK_MIN_CELLS / 2 or more, are believed in shade when they are on average
# BARE_SHADE_DARK darker (natural log) than their strip's sunlit paving. A paved drive wholly in a wood's
# shade has no window with sunlit paving within reach, and was relit or not by a chain of windows from one
# that had: at Media's frame_09_03 (260,434) that one window measured 0.25, exactly THICK_CONFIRM, with the
# suns of bd42b21 and 0.24 with a sun 0.15 degrees further (the first verification, V2-02). The number lies
# between what still counts as sunlit ground (SUNLIT_DARKER, 0.35) and the shade itself (the paving's rim
# gains: 0.69 and 0.96 in Media's strips): the lace under bare crowns, a third darker, stays with the pixel
# rule, and that rule still asks every pixel for its blue, so dark paving in the sun is lifted by a window's
# word only where it is as blue as shade besides (the darkness is read against the STRIP's sunlit paving,
# not the window's own: fresh asphalt at 63/72/80 in the sun, under a looser shadow's outline, ends at
# 87/96/99 on 12 m2 of Media's frame_04_06 (504,685), the one such place found: the review of Nov. 25,
# R-shadows3-04, not repaired). Working range 0.4 to 0.65 (at 0.4 four regions of 18 m2 or more are relit
# besides, 269 m2, and none is left; at 0.65 seven are left dark again, 580 m2)
BARE_SHADE_DARK = 0.5
# The photo's own white: this percentile of its pixels' largest channel (233
# on Media's photo as fetched; phototone.WHITE_PERCENTILE). Relighting a
# light thing that stood in shade by a gain of 2 to 3 passes 255: Media had
# 43 pixels with a channel at 255 before the step and 16,844 after it (the
# review of Nov. 24, RP-18). From KNEE_START of that white on, a relit pixel
# is bent toward it and never passes it; no pixel is made darker than it was
WHITE_PERCENTILE = 99.99
KNEE_START = 0.9
# Kinds of ground the relighting knows. LEAVE is ground never to be touched
# (water); 0 is "not known", which takes the kind of the ground beside it
PAVED, VEGETATION, LEAVE = 1, 2, 3
STRICT = 4  # flag on a kind: a roof or wall may be pictured here (lean), so the cast outline is not trusted
# Under a closed canopy the photo shows a tangle of branches, trunks and their
# shadows, and the map draws trees there: loose shade is relit under open sky
# (less than CANOPY_OPEN of the cells within CANOPY_RADIUS_CELLS stand
# LOOSE_MIN_H_M high), not at all from CANOPY_CLOSED on
CANOPY_RADIUS_CELLS = 6
CANOPY_OPEN, CANOPY_CLOSED = 0.3, 0.7
# Thick canopy: where at least THICK_COVER of the cells within
# THICK_RADIUS_CELLS stand LOOSE_MIN_H_M high. A row of bare trees seen
# along the sun throws shade as sure as a wall's, though without its
# outline: the wide dark bands on a lawn beside woods
THICK_RADIUS_CELLS = 2
THICK_COVER = 0.6
# ... where the photo confirms it: in a 16 m window, the ground of one kind
# in the thick shade is on average this much darker (natural log) than the
# sunlit ground of that kind, each on THICK_MIN_CELLS or more; a window so
# confirmed vouches for the windows that continue its shade over the same
# kind of ground, up to THICK_SPREAD_WINDOWS away
THICK_CONFIRM = 0.25
THICK_MIN_CELLS = 40
THICK_SPREAD_WINDOWS = 8
# Heights (m) by which roofs are sorted to grow the band in which their
# leaning picture may lie
LEAN_BANDS_M = (4.0, 8.0, 12.0, 20.0, 45.0)
# EPA land-cover codes (pixelmedia.landcover) per kind. The canopy classes are
# leaf-on crowns; the January photo shows the ground under them
PAVED_CODES = (8, 9, 11, 12)
VEGETATION_CODES = (3, 4, 5, 6)
PURE_PAVED_CODES = (8, 9)
PURE_VEGETATION_CODES = (5,)
# A structure in the land cover with no roof in the LiDAR is ground, of the
# kind beside it, up to this many cells in (10 m)
KIND_GROW_CELLS = 20


class ShadowModel(NamedTuple):
    """Everything relight() needs, on the LiDAR lattice (`origin`, `res`)
    and on the lattice FIELD_STEP times coarser that shares its corner."""

    origin: tuple  # (west edge, north edge) in local metres
    res: float
    suns: tuple  # Sun per strip
    label: np.ndarray  # uint8 [row, col]: the strip each cell was photographed in
    sure: np.ndarray  # bool: False near a seam between strips
    shade: np.ndarray  # bool: the solid shadow on the ground (roofs, dense canopy)
    loose: np.ndarray  # bool: every shadow that may be: solid, thick canopy, anything bulky
    open: np.ndarray  # bool: open ground the photo shows (open_ground)
    core: np.ndarray  # uint8, 0..255: how surely a cell lies inside a solid shadow
    zone: np.ndarray  # uint8, 0..255: where shade may be at all
    firm: np.ndarray  # uint8, 0..255: where the geometry itself says shade (a solid shadow and its rim)
    kind: np.ndarray  # uint8: 0 leave alone, PAVED, VEGETATION, plus STRICT
    fields: np.ndarray  # float32 [row / step, col / step, 15]: see FIELD_* below
    report: dict  # the numbers measured: suns, gains, sunlit levels, counts
    white: float | None = None  # the photo's own white: the brightest it shows (WHITE_PERCENTILE); None: no knee
    # roofs in a shadow cast on them (build_model(relight_roofs=True)), else None:
    roof_core: np.ndarray | None = None  # uint8: like core, for a roof cell in a shadow that falls on the roof
    roof_sun: np.ndarray | None = None  # uint8: 0 off the roofs, else 1 + 100 x the direct light of the cell's slope
    roof_lit: np.ndarray | None = None  # uint8 [row, col, 3]: the cell's colour in the sun, by its own roof (0: not known)
    # uint8: the shade on the cell's roof against the ground's, measured on the roof (ROOF_GAIN_UNIT = as the
    # ground's: the paving's gain less 1 is taken this many times); 0 where none was measured
    roof_gain: np.ndarray | None = None


# bands of ShadowModel.fields, three (red, green, blue) from each index: the
# natural-log gains per kind, then the natural log of the sunlit level per
# kind, then the natural-log gain for roofs: the paving's rim gain with the
# local field, without the level of the shade on the ground beside the
# building (a roof sees the whole sky, a yard between walls does not)
FIELD_GAIN = {PAVED: 0, VEGETATION: 3}
FIELD_LIT = {PAVED: 6, VEGETATION: 9}
FIELD_ROOF = 12
FIELD_BANDS = 15
KIND_NAMES = {PAVED: "paved", VEGETATION: "vegetation"}


def ground_kinds(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EPA land-cover codes -> (kinds, pure). kinds is the kind of ground
    under each cell, uint8: PAVED, VEGETATION, LEAVE for water, or 0 for
    structures and no data (ground, if the LiDAR has no roof there, of the
    kind beside it). pure is True where the class is plain road, other
    paving or low vegetation: the cells the light is measured on (not ground
    under a leaf-on crown, which may be lawn, mulch or leaf litter)."""
    codes = np.asarray(codes)
    kinds = np.zeros(codes.shape, dtype=np.uint8)
    kinds[np.isin(codes, PAVED_CODES)] = PAVED
    kinds[np.isin(codes, VEGETATION_CODES)] = VEGETATION
    kinds[codes == 1] = LEAVE
    return kinds, np.isin(codes, PURE_PAVED_CODES + PURE_VEGETATION_CODES)


def _block_sums(a: np.ndarray, size: int) -> np.ndarray:
    """Sums over size x size blocks (the last row and column of blocks may
    be partial); float64."""
    rows, cols = a.shape
    full_r, full_c = rows - rows % size, cols - cols % size
    out = np.zeros((-(-rows // size), -(-cols // size)), dtype=np.float64)
    if full_r and full_c:
        out[:full_r // size, :full_c // size] = a[:full_r, :full_c].reshape(
            full_r // size, size, full_c // size, size).sum(axis=(1, 3), dtype=np.float64)
    if full_c < cols and full_r:
        out[:full_r // size, -1] = a[:full_r, full_c:].reshape(full_r // size, -1).sum(axis=1, dtype=np.float64)
    if full_r < rows:
        tail = a[full_r:]
        if full_c:
            out[-1, :full_c // size] = tail[:, :full_c].reshape(tail.shape[0], full_c // size, size).sum(
                axis=(0, 2), dtype=np.float64)
        if full_c < cols:
            out[-1, -1] = tail[:, full_c:].sum(dtype=np.float64)
    return out


def _box_count(shape, r: int) -> np.ndarray:
    """How many cells the (2r + 1) square around each cell of an array of
    the given shape holds (fewer at the edges); float32."""
    def along(n):
        i = np.arange(n)
        return (np.minimum(i + r, n - 1) - np.maximum(i - r, 0) + 1).astype(np.float32)

    return along(shape[0])[:, None] * along(shape[1])[None, :]


def _box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over the (2r + 1) square around each cell, cut at the edge."""
    out = _box_sum(a, r)
    out /= _box_count(out.shape, r)
    return out


def _fill_and_smooth(coarse: np.ndarray, fallback: float) -> np.ndarray:
    """A block field with its NaN blocks filled from the blocks around them
    (the pyramid fill of lidar.filled_ground) and smoothed over 3 x 3 blocks."""
    from . import lidar

    if not np.isfinite(coarse).any():
        return np.full(coarse.shape, fallback, dtype=np.float32)
    return _box_mean(lidar.filled_ground(coarse.astype(np.float32)), 1)


def _upsample(coarse: np.ndarray, shape, factor: int, at: float = 0.5) -> np.ndarray:
    """A block field brought to a lattice `factor` times finer of the given
    shape, bilinear between the points its values stand for: block centres
    (at = 0.5), or, for the windows of _pair_sums, the corner each block
    shares with the next one down and to the right (at = 1.0)."""
    def axis(n, nc):
        pos = (np.arange(n) + 0.5) / factor - at
        i0 = np.clip(np.floor(pos).astype(np.intp), 0, nc - 1)
        i1 = np.clip(i0 + 1, 0, nc - 1)
        return i0, i1, np.clip(pos - i0, 0.0, 1.0).astype(np.float32)

    r0, r1, fr = axis(shape[0], coarse.shape[0])
    c0, c1, fc = axis(shape[1], coarse.shape[1])
    rows = coarse[r0] + (coarse[r1] - coarse[r0]) * fr[:, None]
    return (rows[:, c0] + (rows[:, c1] - rows[:, c0]) * fc[None, :]).astype(np.float32)


def _depth_m(inside: np.ndarray, res: float, max_m: float) -> np.ndarray:
    """How far (m, up to max_m) each cell of `inside` lies from the nearest
    cell outside it, counted on a lattice of about 1 m (float32, zero
    outside): the distance from sunlit ground, when `inside` is shade and
    the things that throw it."""
    step = max(1, int(round(1.0 / res)))
    rows, cols = inside.shape
    m = np.pad(inside, ((0, (-rows) % step), (0, (-cols) % step)), constant_values=True)
    m = m.reshape(m.shape[0] // step, step, m.shape[1] // step, step).all(axis=(1, 3))
    depth = np.zeros(m.shape, dtype=np.float32)
    cell_m = res * step
    for k in range(1, int(math.ceil(max_m / cell_m)) + 1):
        if not m.any():
            break
        depth[m] = k * cell_m
        m = _erode(m, 1)
    return np.repeat(np.repeat(depth, step, axis=0), step, axis=1)[:rows, :cols]


def _median(values: np.ndarray, limit: int = 300_000) -> float:
    """The median of a 1-D sample, on an even subsample when it is large."""
    if values.size > limit:
        values = values[::values.size // limit]
    return float(np.median(values))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The value below which half of the weight lies."""
    order = np.argsort(values, kind="stable")
    total = np.cumsum(np.asarray(weights, dtype=np.float64)[order])
    return float(np.asarray(values)[order][int(np.searchsorted(total, total[-1] / 2.0))])


def _rims(shade: np.ndarray, loose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(inside, outside): the cells RIM_CELLS from a solid shadow's outline
    on its shaded side, and on its sunlit side where no loose shadow is
    near either."""
    near_in = _erode(shade, RIM_CELLS[0])
    inside = near_in & ~_erode(near_in, RIM_CELLS[1] - RIM_CELLS[0])
    outside = _dilate(shade, RIM_CELLS[1]) & ~_dilate(loose, RIM_CELLS[0])
    return inside, outside


def _pair_sums(a: np.ndarray) -> np.ndarray:
    """Sums over windows of 2 x 2 rim blocks, one per block: wide enough
    (16 m) that both rims of an outline lie in one of them. The window of
    block (i, j) holds the blocks i..i + 1, j..j + 1: its middle is the
    corner the four share, not block (i, j)'s (bring a field of windows to
    a finer lattice with _upsample(..., at=1.0))."""
    s = np.pad(_block_sums(a, RIM_BLOCK_CELLS), ((0, 1), (0, 1)))
    return s[:-1, :-1] + s[1:, :-1] + s[:-1, 1:] + s[1:, 1:]


def _pool2(a: np.ndarray, how) -> np.ndarray:
    """`a` on a lattice twice as coarse: `how` (np.max, np.any, ...) over 2 x 2
    cells; an odd last row or column is repeated."""
    rows, cols = a.shape
    if rows % 2 or cols % 2:
        a = np.pad(a, ((0, rows % 2), (0, cols % 2)), mode="edge")
    return how(a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2), axis=(1, 3))


def _unpool2(a: np.ndarray, shape) -> np.ndarray:
    """A coarse array repeated back onto the lattice of the given shape."""
    return np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)[:shape[0], :shape[1]]


def cast_shadows(surf: Surfaces, suns, lum: np.ndarray, valid: np.ndarray, res: float = RES_M, *,
                 label: np.ndarray | None = None, on_roofs: bool = False):
    """The cast shadows of a photo with one or more strips: (label, sure,
    shade, thick, loose), bool arrays but for the uint8 label.

    label, sure  assign_strips: which strip's sun lit each cell, and where
                 that is not in doubt. Decided on every second cell, where
                 casting costs an eighth. With `label` given (match_strips:
                 a strip raster made elsewhere) that label is used as it
                 is, and sure is False within 30 m of its seams
    shade        the solid shadow on the ground (of roofs and of dense
                 canopy), under each cell's own sun; near a seam only where
                 every strip's sun casts it
    thick        the shadow of solid things and of thick canopy (THICK_*):
                 shade that is certainly there, without a sharp outline
    loose        the shadow of everything bulky: where shade may be

    thick and loose are cast on every second cell (their outlines are not
    used as outlines); near a seam they hold where any strip's sun casts
    them. Each strip's shadows are cast only over the rows and columns its
    territory spans, plus the reach of a shadow.

    With on_roofs=True three more arrays follow, for the roofs: (roof_shade,
    roof_loose, roof_thick), the same solid shadow, the same any-shadow and
    the same thick-canopy shadow where they fall on Surfaces.receiver (the
    roof, on roof cells) rather than on the ground under it, by
    ROOF_SHADE_TOL_M. A roof is photographed whole in one strip, so with
    `label` given its cells take their own strip's sun whatever the seam;
    without it they follow the rule of the ground."""
    suns = tuple(suns)
    rows, cols = surf.ground.shape
    given = label is not None
    if len(suns) == 1:
        label, sure = np.zeros((rows, cols), dtype=np.uint8), np.ones((rows, cols), dtype=bool)
    elif given:
        label = np.asarray(label, dtype=np.uint8)
        if label.shape != (rows, cols):
            raise ValueError(f"the label is {label.shape}, the LiDAR grid {(rows, cols)}")
        sure = _seam_sure(label, res)
    else:
        thin = (slice(None, None, 2), slice(None, None, 2))
        quick = [cast(surf.solid[thin], sun.azimuth, sun.elevation, 2 * res, SOLID_MAX_HEIGHT_M) - surf.ground[thin]
                 > SHADE_TOL_M for sun in suns]
        lab, ok = assign_strips(lum[thin], valid[thin], quick, 2 * res)
        del quick
        label, sure = _unpool2(lab, (rows, cols)), _unpool2(ok, (rows, cols))
    top = surf.ground + surf.height
    canopy = (surf.height >= LOOSE_MIN_H_M) & ~surf.roof
    dense_thick = canopy & (_box_mean(canopy, THICK_RADIUS_CELLS) >= THICK_COVER)
    firm_surface = np.where(surf.dense, top, surf.solid)
    ground2 = _pool2(surf.ground, np.min)
    thick2 = _pool2(np.where(dense_thick, top, firm_surface), np.max)
    loose2 = _pool2(surf.loose, np.max)
    del top, canopy, dense_thick
    label2, sure2 = _pool2(label, np.max), _pool2(sure, np.all)
    shade = np.zeros((rows, cols), dtype=bool)
    thick = np.zeros(ground2.shape, dtype=bool)
    loose = np.zeros(ground2.shape, dtype=bool)
    if on_roofs:
        receiver2 = _pool2(surf.receiver, np.max)
        roof_shade = np.zeros((rows, cols), dtype=bool)
        roof_loose = np.zeros(ground2.shape, dtype=bool)
        roof_thick = np.zeros(ground2.shape, dtype=bool)
        if len(suns) > 1 and not given:
            roof_shade[~sure] = True
    if len(suns) > 1:
        shade[~sure] = True  # and-ed down below
    for s_i, sun in enumerate(suns):
        mine = (label2 == s_i) | ~sure2
        if not mine.any():
            continue
        rr, cc = np.nonzero(mine.any(axis=1))[0], np.nonzero(mine.any(axis=0))[0]
        reach = int(math.ceil(LOOSE_MAX_HEIGHT_M / math.tan(math.radians(sun.elevation)) / (2 * res))) + 2
        r0, r1 = max(0, rr[0] - reach), min(mine.shape[0], rr[-1] + 1 + reach)
        c0, c1 = max(0, cc[0] - reach), min(mine.shape[1], cc[-1] + 1 + reach)
        box2 = (slice(r0, r1), slice(c0, c1))
        here = mine[box2]
        for surface, out in ((thick2, thick), (loose2, loose)):
            tallest = min(LOOSE_MAX_HEIGHT_M, float((surface[box2] - ground2[box2]).max()) + CAST_FALL_M)
            top2 = cast(surface[box2], sun.azimuth, sun.elevation, 2 * res, tallest)
            out[box2] |= (top2 - ground2[box2] > SHADE_TOL_M) & here
            if on_roofs:
                (roof_thick if out is thick else roof_loose)[box2] |= (top2 - receiver2[box2] > ROOF_SHADE_TOL_M) & here
            del top2
        box = (slice(2 * r0, min(rows, 2 * r1)), slice(2 * c0, min(cols, 2 * c1)))
        tallest = min(SOLID_MAX_HEIGHT_M, float((firm_surface[box] - surf.ground[box]).max()) + CAST_FALL_M)
        top = cast(firm_surface[box], sun.azimuth, sun.elevation, res, tallest)
        solid = top - surf.ground[box] > SHADE_TOL_M
        own = (label[box] == s_i) & sure[box]
        shade[box] = np.where(own, solid, shade[box] & (solid | sure[box]))
        if on_roofs:
            solid = top - surf.receiver[box] > ROOF_SHADE_TOL_M
            if given:  # a roof is whole in one strip: its own sun, seam or not
                roof_shade[box] = np.where(label[box] == s_i, solid, roof_shade[box])
            else:
                roof_shade[box] = np.where(own, solid, roof_shade[box] & (solid | sure[box]))
        del top, solid
    thick = _unpool2(thick, (rows, cols)) | shade
    loose = _unpool2(loose, (rows, cols)) | thick
    if on_roofs:
        roof_thick = _unpool2(roof_thick, (rows, cols)) | roof_shade
        return label, sure, shade, thick, loose, roof_shade, _unpool2(roof_loose, (rows, cols)) | roof_thick, roof_thick
    return label, sure, shade, thick, loose


def plan_labels(plans, origin, shape, res: float = RES_M) -> np.ndarray:
    """The scene's plans as build_model's and correct()'s `roofs`: int32
    (rows, cols) on the LiDAR lattice whose north-west corner is `origin`
    (west edge, north edge, local metres), 0 where no building is drawn,
    else the building's number: its place in `plans`, from 1.

    plans  shapely polygons (or multipolygons) in local metres, one per
           building; None and empty ones are passed over (their numbers
           stay free)

    A cell belongs to a plan when its centre lies in it; where plans
    overlap the later one has the cell."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    rows, cols = int(shape[0]), int(shape[1])
    shapes = [(plan, i + 1) for i, plan in enumerate(plans) if plan is not None and not plan.is_empty]
    if not shapes:
        return np.zeros((rows, cols), dtype=np.int32)
    return rasterize(shapes, out_shape=(rows, cols), transform=Affine(res, 0.0, float(origin[0]), 0.0, -res, float(origin[1])),
                     fill=0, dtype="int32")


def _pieces(mask: np.ndarray) -> np.ndarray:
    """int32: the 4-connected pieces of `mask` numbered from 1, 0 elsewhere."""
    from rasterio.features import rasterize, shapes

    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(mask.shape, dtype=np.int32)
    if not mask.any():
        return out
    geoms = [(geom, i + 1) for i, (geom, _) in enumerate(shapes(mask.astype(np.uint8), mask=mask, connectivity=4))]
    rasterize(geoms, out_shape=mask.shape, fill=0, out=out, dtype="int32")
    out[~mask] = 0
    return out


def _roof_labels(roofs: np.ndarray | None, roof: np.ndarray, z: np.ndarray) -> np.ndarray:
    """int32, the roof every cell belongs to (0: none), for relighting roofs.

    roofs  the scene's plans (build_model), or None
    roof   the LiDAR's roof mask (Surfaces.roof)
    z      the height of what a shadow falls on (Surfaces.receiver)

    Without plans the roofs are the connected pieces of the LiDAR's roof
    mask. With them: each plan, with the LiDAR roof cells within
    ROOF_EAVE_CELLS of it that continue its surface (its eaves: no step of
    ROOF_STEP_M on the way from the plan). The other LiDAR roofs, which the
    scene does not draw, are no roofs to relight, a porch against its house
    from the wall on. Many of them are smooth crowns and hedges that the
    roof rule takes for roofs, and nothing here tells those from a shed.
    Relit as roofs (tried on Media: 16,331 such pieces), a crown in its own
    shade came out in grey blocks, judged as it was against sunlit paving.
    (With the photo's NDVI build_model tells them apart and relights the low
    ones without vegetation as ground: UNDRAWN_*.)"""
    if roofs is None:
        return _pieces(roof)
    labels = np.array(roofs, dtype=np.int32)
    rows, cols = labels.shape
    for _ in range(ROOF_EAVE_CELLS):
        rr, cc = np.nonzero((labels == 0) & roof)  # (the cells still without a roof: a small part of the lattice)
        if not rr.size:
            break
        reached = np.zeros(rr.size, dtype=np.int32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    r2, c2 = np.clip(rr + dr, 0, rows - 1), np.clip(cc + dc, 0, cols - 1)
                    np.maximum(reached, np.where(np.abs(z[r2, c2] - z[rr, cc]) < ROOF_STEP_M, labels[r2, c2], 0), out=reached)
        labels[rr, cc] = reached
        del rr, cc, reached
    return labels


def _low_built(undrawn: np.ndarray, above: np.ndarray, ndvi: np.ndarray, cells: np.ndarray,
               ground: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(mask, like, numbers): the cells of the LiDAR roof pieces the scene
    does not draw that are low and show no vegetation (UNDRAWN_*), those
    of them on which the photo shows what it shows on the ground beside
    them (both bool), and the count of what was found, for the report.

    undrawn  bool: the roof rule's cells off the plans and their eaves
    above    how high each cell's roof stands over the terrain, metres
    ndvi     the photo's NDVI on the lattice, NaN where unknown
    cells    the photo on the lattice, float32 [row, col, 3]
    ground   bool: cells where the photo shows plain ground (no roof, no
             dense canopy, photo there): what a piece is compared with"""
    lab = _pieces(undrawn)
    n = int(lab.max())
    numbers = {"pieces": n, "cells": int(undrawn.sum()), "low_without_vegetation": 0, "cells_of_them": 0,
               "of_them_shown_as_the_ground_beside_them": 0, "left_taller": 0, "left_with_vegetation": 0,
               "left_without_a_known_ndvi": 0}
    if n == 0:
        return np.zeros(undrawn.shape, dtype=bool), np.zeros(undrawn.shape, dtype=bool), numbers
    at = np.flatnonzero(lab)
    piece = lab.ravel()[at]
    size = np.bincount(piece, minlength=n + 1)

    def medians(values, of):
        """The median of `values` per piece (NaN for a piece without any): `of` gives each value's piece."""
        count = np.bincount(of, minlength=n + 1)
        start = np.concatenate(([0], np.cumsum(count)[:-1]))
        ranked = values[np.lexsort((values, of))]
        out = np.full(n + 1, np.nan, dtype=np.float32)
        has = count > 0
        out[has] = ranked[(start + count // 2)[has]]
        return out, count

    height, _ = medians(above.ravel()[at].astype(np.float32), piece)
    green = np.asarray(ndvi, dtype=np.float32).ravel()[at]
    known = np.isfinite(green)
    index, seen = medians(green[known], piece[known])
    low = height < UNDRAWN_LOW_M
    sure = seen * 2 >= size  # the band covers half the piece or more
    with np.errstate(invalid="ignore"):
        bare = sure & (index < UNDRAWN_NDVI)
    take = low & bare
    take[0] = False
    # what the photo shows on each piece against the ground around it: the cells UNDRAWN_RING_CELLS from the
    # piece (of the piece with the higher number where two are near), in luminance and in blue over red
    near = _neighbour_max(lab)
    for _ in range(UNDRAWN_RING_CELLS[0] - 1):
        near = _neighbour_max(near)
    beyond = near
    for _ in range(UNDRAWN_RING_CELLS[1] - UNDRAWN_RING_CELLS[0]):
        beyond = _neighbour_max(beyond)
    ring = np.flatnonzero((beyond > 0) & (near == 0) & ground)
    owner = beyond.ravel()[ring]
    del near, beyond
    lum = np.log(np.maximum(luminance(cells), LOG_FLOOR)).ravel()
    blue = (np.log(np.maximum(cells[..., 2], LOG_FLOOR)) - np.log(np.maximum(cells[..., 0], LOG_FLOOR))).ravel()
    alike = np.ones(ring.size, dtype=bool)
    for values, limit in ((lum, UNDRAWN_LIKE[0]), (blue, UNDRAWN_LIKE[1])):
        own, _ = medians(values[at], piece)
        alike &= np.abs(values[ring] - own[owner]) < limit
    found = np.bincount(owner, minlength=n + 1)
    like = take & (found >= RIM_MIN_CELLS) & (np.bincount(owner, weights=alike, minlength=n + 1) >= UNDRAWN_LIKE[2] * found)
    real = np.arange(n + 1) > 0
    numbers.update({"low_without_vegetation": int(take.sum()), "cells_of_them": int(size[take].sum()),
                    "of_them_shown_as_the_ground_beside_them": int(like.sum()),
                    "left_taller": int((real & ~low).sum()), "left_with_vegetation": int((real & low & sure & ~bare).sum()),
                    "left_without_a_known_ndvi": int((real & low & ~sure).sum())})
    return take[lab], like[lab], numbers


def _mean_known(a: np.ndarray, r: int = 1) -> np.ndarray:
    """Mean of the known (finite) values in the (2r + 1) square around each cell, float32; NaN where the
    square holds none."""
    a = np.asarray(a, dtype=np.float32)
    known = np.isfinite(a)
    total = _box_sum(np.where(known, a, np.float32(0.0)), r)
    count = _box_sum(known, r)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0.5, total / np.maximum(count, 1.0), np.float32(np.nan)).astype(np.float32)


def _bare_ground(kind: np.ndarray, ndvi: np.ndarray, roofed: np.ndarray, above: np.ndarray,
                 res: float, made_up: np.ndarray | None = None) -> tuple[np.ndarray | None, dict]:
    """(bare, numbers): the ground cells that show no vegetation in the band (BARE_NDVI on the 3 x 3 cells
    around, known cells only), bool, or None when there are none; and the count of them for the report.

    kind    the kinds of the ground that may be relit (0: none; PAVED, VEGETATION, with or without STRICT)
    ndvi    the photo's NDVI on the lattice, NaN where unknown
    roofed  bool: what the scene or the LiDAR calls roof (never ground)
    above   how high each cell's roof stands over the terrain, metres (read on `roofed` cells)
    made_up bool, or None: the ground the true-ortho step made up, where the band shows the roof that leaned
            there (build_model's `made_up`)

    Paving without a signal is what the land cover says already. Vegetation without one counts in pieces
    (4-connected) of BARE_MIN_M2 or more: with `made_up`, the cells off that ground and a cell from it; without
    it, the pieces of which BARE_BEYOND lies beyond the reach of every roof's leaning picture in the band
    (BAND_LEAN times the roof's height, on every side: this step does not know which way the photo leaned)."""
    signal = _mean_known(ndvi, 1)
    with np.errstate(invalid="ignore"):
        low = (signal < BARE_NDVI) & ~roofed
    del signal
    which = kind & 3
    bare = low & (which == PAVED)
    numbers = {"cells": int(bare.sum()), "cells_the_land_cover_calls_vegetation": 0,
               "vegetation_cells_without_a_signal_left_as_they_are": 0, "cells_in_cast_shade": 0,
               "cells_in_cast_shade_confirmed_by_their_darkness": 0,
               "vegetation_cells_without_a_signal_vouched_for_by_the_lawn_around": 0}
    lawn = low & (which == VEGETATION)
    del low, which
    if lawn.any():
        if made_up is not None:  # the scene build says where the band shows a roof (and a cell more: two lattices)
            pieces = _pieces(lawn & ~_dilate(np.asarray(made_up, dtype=bool), 1))
            n = int(pieces.max())
            keep = np.bincount(pieces.ravel(), minlength=n + 1) * res * res >= BARE_MIN_M2
        else:
            reach = np.zeros(kind.shape, dtype=bool)  # where the band may show a roof that leaned there
            floor = 0.0
            for high in np.arange(BAND_REACH_STEP_M, SOLID_MAX_HEIGHT_M + BAND_REACH_STEP_M, BAND_REACH_STEP_M):
                band = roofed & (above > floor) & (above <= high)
                if band.any():
                    reach |= _box_sum(band, int(math.ceil(BAND_LEAN * high / res))) > 0.5
                floor = float(high)
            pieces = _pieces(lawn)
            n = int(pieces.max())
            size = np.bincount(pieces.ravel(), minlength=n + 1)
            within = np.bincount(pieces.ravel(), weights=reach.ravel(), minlength=n + 1)
            keep = (size * res * res >= BARE_MIN_M2) & (size - within >= BARE_BEYOND * size)
            del reach
        keep[0] = False
        taken = keep[pieces]
        del pieces
        numbers["cells_the_land_cover_calls_vegetation"] = int(taken.sum())
        numbers["vegetation_cells_without_a_signal_left_as_they_are"] = int(lawn.sum()) - int(taken.sum())
        bare |= taken
        numbers["cells"] = int(bare.sum())
    return (bare if bare.any() else None), numbers


def _roof_sun(receiver: np.ndarray, labels: np.ndarray, strip: np.ndarray, suns, res: float,
              borrowed: np.ndarray | None = None) -> np.ndarray:
    """uint8: 0 off the roofs; on a roof cell 1 + 100 x the direct light its
    slope gets per unit of flat ground's under its strip's sun (ROOF_*): 101
    on a flat roof, 1 on a slope turned from the sun, at most 1 + 100 x
    ROOF_SUN_MAX. In strips of rows, to keep the float arrays small.

    borrowed  bool, or None: roof cells whose height is not their own
              (Surfaces.borrowed): the step to such a cell is no slope

    A cell has a slope of its own when it has a step to a neighbour on its
    roof both east-west and north-south. One that has not (a borrowed cell,
    a cell alone between two walls, the last cell of a roof's corner) has
    no say in the slope of the cells around it, and its light is that of the
    roof cells beside it: the mean of its neighbours' on the same roof, ring
    by ring from the cells that have a slope; a flat roof's where its roof
    has none. (Before, such a cell read as flat. On the north edge of a
    plan it then lay in the shadow of its own roof with a flat roof's
    light, beside a slope turned from the sun: R-shadows-02.)"""
    rows, cols = receiver.shape
    out = np.zeros((rows, cols), dtype=np.uint8)
    own_height = np.ones((rows, cols), dtype=bool) if borrowed is None else ~np.asarray(borrowed, dtype=bool)
    halo = ROOF_SLOPE_CELLS + 1
    aims = []
    for sun in suns:
        az, el = math.radians(sun.azimuth), math.radians(sun.elevation)
        aims.append((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    for r0 in range(0, rows, 1024):
        r1 = min(r0 + 1024, rows)
        a0, a1 = max(0, r0 - halo), min(rows, r1 + halo)
        lab, z, real = labels[a0:a1], receiver[a0:a1], own_height[a0:a1]
        on = lab > 0
        if not on[r0 - a0:r1 - a0].any():
            continue
        # each cell's own slope, east and north: the mean of its two steps to the neighbours on the same roof;
        # where the two differ (the cell lies beside a ridge or in a valley) the steeper one, which is its facet's
        own = []
        sloped = on & real  # ... if it has a step along either axis
        for axis in (1, 0):  # toward the east, toward the north (rows run south)
            first = (slice(None), slice(None, -1)) if axis == 1 else (slice(1, None), slice(None))
            second = (slice(None), slice(1, None)) if axis == 1 else (slice(None, -1), slice(None))
            step = z[second] - z[first]
            ok = on[first] & (lab[first] == lab[second]) & (np.abs(step) <= ROOF_STEP_M) & real[first] & real[second]
            ahead, behind = np.zeros(z.shape, np.float32), np.zeros(z.shape, np.float32)
            has_ahead, has_behind = np.zeros(z.shape, bool), np.zeros(z.shape, bool)
            ahead[first], has_ahead[first] = np.where(ok, step, 0.0), ok
            behind[second], has_behind[second] = np.where(ok, step, 0.0), ok
            both = has_ahead & has_behind
            sloped &= has_ahead | has_behind
            steeper = np.where(np.abs(ahead) >= np.abs(behind), ahead, behind)
            mean = (ahead + behind) / np.maximum(has_ahead.astype(np.float32) + has_behind, 1.0)
            own.append(np.where(both & (np.abs(ahead - behind) > ROOF_CREASE_M), steeper, mean) / np.float32(res))
            del ahead, behind, has_ahead, has_behind, both, steeper, mean, step, ok
        # ... and the slope of its facet: the median of those of the cells around it on the same roof. The
        # median, not the mean: beside a ridge most of them lie on the cell's own side, and a vent or the
        # LiDAR's ripple is a few cells among them. (A place without a cell that has a slope counts as the
        # cell itself.)
        rr, cc = np.nonzero(sloped)
        h, w = z.shape
        offsets = [(dr, dc) for dr in range(-ROOF_SLOPE_CELLS, ROOF_SLOPE_CELLS + 1)
                   for dc in range(-ROOF_SLOPE_CELLS, ROOF_SLOPE_CELLS + 1)]
        slope = [np.zeros(z.shape, np.float32), np.zeros(z.shape, np.float32)]
        around = np.empty((rr.size, len(offsets)), np.float32)
        for comp in (0, 1):
            mine = own[comp][rr, cc]
            for k, (dr, dc) in enumerate(offsets):
                r2, c2 = np.clip(rr + dr, 0, h - 1), np.clip(cc + dc, 0, w - 1)
                around[:, k] = np.where((lab[r2, c2] == lab[rr, cc]) & sloped[r2, c2], own[comp][r2, c2], mine)
            slope[comp][rr, cc] = np.median(around, axis=1)
        del own, around, rr, cc
        east, north = slope
        length = np.sqrt(1.0 + east * east + north * north)
        part = np.zeros(z.shape, np.float32)
        for s_i, (se, sn, sz) in enumerate(aims):
            share = np.clip((sz - east * se - north * sn) / (length * sz), 0.0, ROOF_SUN_MAX)
            part = np.where(strip[a0:a1] == s_i, share, part) if len(aims) > 1 else share
        code = (1.0 + np.rint(100.0 * part)).astype(np.uint8)
        out[r0:r1] = np.where(sloped, code, 0)[r0 - a0:r1 - a0]
    # the cells without a slope of their own: the light of the roof beside them, ring by ring
    rr, cc = np.nonzero((labels > 0) & (out == 0))
    while rr.size:
        mine = labels[rr, cc]
        total, count = np.zeros(rr.size, dtype=np.float32), np.zeros(rr.size, dtype=np.float32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    r2, c2 = np.clip(rr + dr, 0, rows - 1), np.clip(cc + dc, 0, cols - 1)
                    known = (labels[r2, c2] == mine) & (out[r2, c2] > 0)
                    total += np.where(known, out[r2, c2], 0)
                    count += known
        reached = count > 0
        if not reached.any():
            out[rr, cc] = 101  # a roof of such cells alone: flat
            break
        out[rr[reached], cc[reached]] = np.rint(total[reached] / count[reached]).astype(np.uint8)
        rr, cc = rr[~reached], cc[~reached]
    return out


def _gain_share(share):
    """The part of a roof slope's direct light (per unit of flat ground's)
    by which a shadow on it is lifted: none under ROOF_GRAZE[0], all of it
    from ROOF_GRAZE[1], in between the share times how far it has come from
    the one to the other. A number or an array; float32 for an array."""
    low, high = ROOF_GRAZE
    return share * np.clip((share - np.float32(low)) / np.float32(high - low), 0.0, 1.0)


def _roof_levels(labels: np.ndarray, z: np.ndarray) -> np.ndarray:
    """int32: the level of its roof every roof cell lies on, numbered from
    1 over all roofs (0 off the roofs, and on a cell alone between two
    steps): the cells of one roof that hang together, edge to edge, without
    a step of ROOF_STEP_M in the height `z` of what a shadow falls on."""
    member = labels > 0
    edge = np.zeros(member.shape, dtype=bool)  # cells that have a step, or another roof, on one of their four sides
    for a, b in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                 ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
        cut = member[a] & member[b] & ((labels[a] != labels[b]) | (np.abs(z[a] - z[b]) >= ROOF_STEP_M))
        edge[a] |= cut
        edge[b] |= cut
    level = _pieces(member & ~edge)
    rows, cols = member.shape
    for _ in range(2):  # a cell along a step takes the level of a neighbour on its own side of it
        rr, cc = np.nonzero(member & (level == 0))
        if not rr.size:
            break
        best = np.zeros(rr.size, dtype=np.int32)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r2, c2 = np.clip(rr + dr, 0, rows - 1), np.clip(cc + dc, 0, cols - 1)
            same = (labels[r2, c2] == labels[rr, cc]) & (np.abs(z[r2, c2] - z[rr, cc]) < ROOF_STEP_M)
            np.maximum(best, np.where(same, level[r2, c2], 0), out=best)
        level[rr, cc] = best
    return level


def _roof_light(cells: np.ndarray, photo_ok: np.ndarray, surf: Surfaces, labels: np.ndarray, strip: np.ndarray, suns,
                roof_shade: np.ndarray, roof_loose: np.ndarray, gain, res: float):
    """What relight() needs to lift the shadows that fall on roofs:
    (roof_core, roof_sun, roof_lit, roof_gain, numbers for the report); see
    ShadowModel and the ROOF_* constants.

    labels      _roof_labels(): the roof of every cell, 0 off the roofs
    strip       the strip label (ShadowModel.label)
    roof_shade  the solid shadow where it falls on the roof (cast_shadows
                with on_roofs), roof_loose the same of any shadow
    gain        gain(rows, cols): the roofs' shade gain (not its logarithm)
                at lattice cells, float32 (n, 3)

    roof_core is 255 on a roof cell in solid shadow and CORE_EDGE (of 1) on
    the cells along the shadow's outline: the first row inside it, and,
    where the roof has a colour of its own to be judged by, the two rows
    outside it (a metre: the cast outline is good to a cell). There the
    photo decides pixel by pixel how much of the shade is on it. A cell
    across a step of ROOF_STEP_M (the wall the shadow comes from) is no
    outline."""
    from . import lidar

    member = labels > 0
    if member.any():  # the roofs numbered 1, 2, ... whatever numbers the plans came with (a building's id, say)
        _, numbered = np.unique(labels[member], return_inverse=True)
        labels = np.zeros(labels.shape, dtype=np.int32)
        labels[member] = numbered + 1
        del numbered
    sun = _roof_sun(surf.receiver, labels, strip, suns, res, getattr(surf, "borrowed", None))

    def pieces(shadow):
        """A shadow on the roofs without what is narrower than three cells: a vent's, a railing's, and the
        specks the LiDAR's ripple makes on a rough roof. (A roof's own edge does not narrow a shadow.)"""
        return _dilate(_erode(shadow | ~member, 1), 1) & shadow & member

    roof_shade, roof_loose = pieces(roof_shade), pieces(roof_loose)
    # (a slope turned from the sun or in grazing light gets no gain, whatever shades it: it is no part of a
    # shadow to be lifted, and the ridge above it is no outline of one)
    graze = 1 + int(round(100.0 * ROOF_GRAZE[0]))
    shaded = roof_shade & photo_ok & (sun > graze)
    # --- the colour of each roof in the sun: the median of its well-lit cells
    lit = member & photo_ok & ~_dilate(roof_loose, ROOF_LIT_GAP_CELLS) & (sun > 100.0 * ROOF_LIT_SUN)
    at = np.flatnonzero(lit)
    top = int(labels.max()) + 1
    ref, ref_sun, has = np.zeros((top, 3), np.float32), np.ones(top, np.float32), np.zeros(top, bool)
    if at.size:
        lab = labels.ravel()[at]
        ids, count = np.unique(lab, return_counts=True)
        mid = np.concatenate(([0], np.cumsum(count)[:-1])) + count // 2  # each roof's median, once sorted by roof and value
        has[ids[count >= ROOF_LIT_MIN_CELLS]] = True
        for c, values in enumerate([cells[..., 0].ravel()[at], cells[..., 1].ravel()[at], cells[..., 2].ravel()[at],
                                    (sun.ravel()[at].astype(np.float32) - 1.0) / 100.0]):
            median = values[np.lexsort((values, lab))][mid]
            if c < 3:
                ref[ids, c] = median
            else:
                ref_sun[ids] = median
        del lab
    well_lit = int(has.sum())
    by_lit = has.copy()  # the roofs whose colour is that of well-lit cells
    if ROOF_TREE_SHADE:
        # A roof with no well-lit cells may still show its colour in the sun: under bare trees the sunlit roof
        # lies between the branches' shadows. It is the colour of its brightest cells outside the solid shadows
        # (the mean of the ROOF_BRIGHT_BAND of their luminance; the very brightest are vents and skylights).
        # Under shade without a gap those cells are shade too, and the roof is then held where it is
        at = np.flatnonzero(member & photo_ok & ~roof_shade & (sun > 100.0 * ROOF_LIT_SUN) & ~has[labels])
        if at.size:
            lab = labels.ravel()[at]
            rgb = cells.reshape(-1, 3)[at]
            order = np.lexsort((luminance(rgb), lab))
            ids, start, count = np.unique(lab[order], return_index=True, return_counts=True)
            group = np.repeat(np.arange(len(ids)), count)
            rank, size = np.arange(order.size) - start[group], count[group]
            low = np.floor(ROOF_BRIGHT_BAND[0] * size)
            band = (rank >= low) & (rank < np.maximum(np.floor(ROOF_BRIGHT_BAND[1] * size), low + 1))
            cells_in = np.bincount(group[band], minlength=len(ids))
            enough = count >= ROOF_BRIGHT_MIN_CELLS
            for c in range(3):
                mean = np.bincount(group[band], weights=rgb[order][band, c], minlength=len(ids)) / np.maximum(cells_in, 1)
                ref[ids[enough], c] = mean[enough]
            share = (sun.ravel()[at][order].astype(np.float32) - 1.0) / 100.0
            mean = np.bincount(group[band], weights=share[band], minlength=len(ids)) / np.maximum(cells_in, 1)
            ref_sun[ids[enough]] = mean[enough]
            has[ids[enough]] = True
            del lab, rgb, order, group, rank, size, low, band, share
    # --- every roof cell's own colour in the sun: its roof's, by the light its slope gets against theirs
    roof_lit = np.zeros(member.shape + (3,), dtype=np.uint8)
    roof_gain = np.zeros(member.shape, dtype=np.uint8)
    measured = np.zeros(0, dtype=np.float32)
    rr, cc = np.nonzero(member & has[labels])
    if rr.size:
        g = np.asarray(gain(rr, cc), dtype=np.float32)
        own = ((sun[rr, cc].astype(np.float32) - 1.0) / 100.0)[:, None]
        lab = labels[rr, cc]
        colour = ref[lab] * (1.0 + (g - 1.0) * own) / (1.0 + (g - 1.0) * ref_sun[lab][:, None])
        # ... or, better, that of the well-lit cells of its own level of the roof near it (ROOF_NEAR_*): level by
        # level, on the level's own box of cells, their mean colour and the mean light their slopes get in place
        # of the roof's
        level = _roof_levels(labels, surf.receiver)
        part = level[rr, cc]
        order = np.argsort(part, kind="stable")
        cut = np.concatenate(([0], np.flatnonzero(np.diff(part[order])) + 1, [part.size]))
        rows, cols = member.shape
        for a, e in zip(cut[:-1], cut[1:]):
            mine = order[a:e]
            if part[mine[0]] == 0 or not by_lit[lab[mine[0]]]:
                continue  # (a cell between two steps; a roof judged by its brightest cells: the roof's one colour)
            r0, r1 = max(0, int(rr[mine].min()) - ROOF_NEAR_CELLS), min(rows, int(rr[mine].max()) + ROOF_NEAR_CELLS + 1)
            c0, c1 = max(0, int(cc[mine].min()) - ROOF_NEAR_CELLS), min(cols, int(cc[mine].max()) + ROOF_NEAR_CELLS + 1)
            lr, lc = np.nonzero(lit[r0:r1, c0:c1] & (level[r0:r1, c0:c1] == part[mine[0]]))
            if lr.size < ROOF_NEAR_MIN_CELLS:
                continue
            values = np.concatenate([cells[lr + r0, lc + c0],
                                     ((sun[lr + r0, lc + c0].astype(np.float32) - 1.0) / 100.0)[:, None]], axis=1)
            count = np.zeros((r1 - r0, c1 - c0), dtype=np.float32)
            count[lr, lc] = 1.0
            count = _box_sum(count, ROOF_NEAR_CELLS)
            near = np.empty((mine.size, 4), dtype=np.float32)  # red, green, blue, and the light the slopes get
            for c in range(4):
                total = np.zeros(count.shape, dtype=np.float32)
                total[lr, lc] = values[:, c]
                with np.errstate(invalid="ignore", divide="ignore"):
                    local = np.where(count >= ROOF_NEAR_MIN_CELLS - 0.5, _box_sum(total, ROOF_NEAR_CELLS) / count, np.nan)
                if np.isnan(local).all():
                    break
                near[:, c] = lidar.filled_ground(local.astype(np.float32))[rr[mine] - r0, cc[mine] - c0]
            else:
                colour[mine] = near[:, :3] * (1.0 + (g[mine] - 1.0) * own[mine]) / (1.0 + (g[mine] - 1.0) * near[:, 3:])
        del level, part, order, cut
        roof_lit[rr, cc] = np.clip(np.rint(colour), 1, 255).astype(np.uint8)
        # ... and each roof's own gain: what its cells well inside a solid shadow need to come to that colour,
        # over what the paving's gain gives them (ROOF_GAIN_*)
        full = (own[:, 0] >= ROOF_GRAZE[1]) & _erode(shaded, 1)[rr, cc] & by_lit[lab]
        if full.any():
            pixel = np.maximum(cells[rr[full], cc[full]], 1.0)
            dark = luminance(pixel)
            given = luminance(pixel * (1.0 + (g[full] - 1.0) * own[full])) / dark
            need = luminance(colour[full]) / dark
            ratio = (need - 1.0) / np.maximum(given - 1.0, 0.05)
            # (the roofs by their numbers; the cells come in the lattice's order, hence the sort by roof below)
            ids, start, count = np.unique(lab[full], return_index=True, return_counts=True)
            ranked = ratio[np.lexsort((ratio, lab[full]))]
            first = np.concatenate(([0], np.cumsum(count)[:-1]))
            enough = count >= ROOF_GAIN_MIN_CELLS
            factor = np.zeros(top, dtype=np.float32)
            measured = np.clip(ranked[(first + count // 2)[enough]], *ROOF_GAIN_RANGE)
            factor[ids[enough]] = measured
            roof_gain[rr, cc] = np.rint(factor[lab] * ROOF_GAIN_UNIT).astype(np.uint8)
            del pixel, dark, given, need, ratio, ranked, factor
        del g, own, lab, colour, full
    # --- where a shadow lies on a roof, and its outline on the roof
    core = np.where(shaded, 255, 0).astype(np.uint8)
    edge = np.uint8(round(CORE_EDGE * 255.0))
    z = surf.receiver
    lit_side = member & ~roof_shade & photo_ok
    rows, cols = member.shape
    along = np.zeros(member.shape, dtype=bool)  # cells with a neighbour on the other side of a shadow's outline
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            a = (slice(max(dr, 0), rows + min(dr, 0)), slice(max(dc, 0), cols + min(dc, 0)))
            b = (slice(max(-dr, 0), rows + min(-dr, 0)), slice(max(-dc, 0), cols + min(-dc, 0)))
            level = np.abs(z[a] - z[b]) < ROOF_STEP_M
            along[a] |= shaded[a] & lit_side[b] & level
            along[b] |= lit_side[b] & shaded[a] & level & has[labels[b]]
    outside = along & ~shaded
    for dr in (-1, 0, 1):  # the second row out
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            a = (slice(max(dr, 0), rows + min(dr, 0)), slice(max(dc, 0), cols + min(dc, 0)))
            b = (slice(max(-dr, 0), rows + min(-dr, 0)), slice(max(-dc, 0), cols + min(-dc, 0)))
            along[b] |= lit_side[b] & outside[a] & (np.abs(z[a] - z[b]) < ROOF_STEP_M) & (labels[a] == labels[b])
    del outside
    core[along] = edge
    if ROOF_TREE_SHADE:
        # where only a looser shadow falls (a mass of bare trees, a crown): shade may be there, and the photo is
        # asked pixel by pixel: on a roof that has a colour of its own in the sun as it is asked on the ground,
        # on one that has none by its darkness against sunlit paving, as in its solid shadows (ROOF_UNKNOWN_CAP)
        maybe = roof_loose & photo_ok & (sun > graze) & (core == 0)
        core[maybe] = ROOF_MAYBE
    numbers = {"roofs": int(len(np.unique(labels[member]))) if member.any() else 0,
               "roofs_with_sunlit_cells": well_lit,
               "roofs_judged_by_their_brightest_cells": int(has.sum()) - well_lit,
               "roof_cells_in_looser_shade_judged_by_the_photo": int(maybe.sum()) if ROOF_TREE_SHADE else 0,
               "roof_cells_in_looser_shade_on_roofs_without_sunlit_cells": (int((maybe & ~has[labels]).sum())
                                                                              if ROOF_TREE_SHADE else 0),
               "roof_cells": int(member.sum()), "roof_cells_in_cast_shadow": int(shaded.sum()),
               "roof_cells_in_cast_shadow_on_roofs_without_sunlit_cells": int((shaded & ~has[labels]).sum()),
               "roof_cells_in_shadow_turned_from_the_sun_and_left": int((roof_shade & photo_ok & (sun == 1)).sum()),
               "roof_cells_in_shadow_on_slopes_in_grazing_light_and_left": int(
                   (roof_shade & photo_ok & (sun > 1) & (sun <= graze)).sum())}
    numbers["roofs_with_a_gain_of_their_own"] = int(measured.size)
    numbers["their_gain_over_the_grounds_p25_p50_p75"] = ([round(float(v), 2) for v in np.percentile(measured, [25, 50, 75])]
                                                          if measured.size else None)
    return core, sun, roof_lit, roof_gain, numbers


def build_model(cells: np.ndarray, photo_ok: np.ndarray, surf: Surfaces, kinds: np.ndarray, suns, res: float = RES_M,
                origin=(0.0, 0.0), *, pure: np.ndarray | None = None, lean: float = 0.0, roofs: np.ndarray | None = None,
                strips: np.ndarray | None = None, relight_roofs: bool = False, white: float | None = None,
                ndvi: np.ndarray | None = None, made_up: np.ndarray | None = None, log=None) -> ShadowModel:
    """Cast the shadows and measure the light: everything relight() needs.

    cells     the photo on the LiDAR lattice, float32 [row, col, 3]
              (photogrid.mosaic_to_lidar, bilinear)
    photo_ok  bool: the cells the photo covers
    surf      surfaces()
    kinds     uint8: the kind of ground per cell: PAVED, VEGETATION, LEAVE
              (water: never touched) or 0 (unknown: takes the kind of the
              ground beside it, up to KIND_GROW_CELLS in)
    pure      bool: the cells whose kind is certain enough to measure on
              (ground_kinds gives both); default every cell that has a kind
    suns      one Sun (or anything with .azimuth and .elevation) per strip
    origin    (west edge, north edge) of the lattice in local metres
    lean      how far a roof's picture may lie beside its roof, metres per
              metre of height (0.45 for Media's photo as fetched, 0 for a
              true orthophoto). On ground that close to a roof, on any
              side, the cast outline is not trusted, because the pixels
              there may show the roof: the photo decides pixel by pixel
    roofs     an integer raster on the lattice: the plans of the scene's
              buildings, each cell with the number of its building, 0 where
              no building is drawn (int32; a cell belongs to a plan when its
              centre lies in it). The scene draws a roof on these cells
              whatever the LiDAR's roof rule says of them, so they are roof
              here too: never relit as ground. (The rule stops a cell short
              of the eaves and misses rough and low roofs; the roof's
              picture beyond it lay where the step is surest of shade, in
              the building's own shadow, and came out as a bright north
              fringe on 1,186 of Media's buildings: the review of Nov. 24,
              RP-03.) With the plans and lean 0 the ground beside a roof is
              relit in full: it shows ground, not a leaning wall. And dense
              canopy inside a plan (a rough roof, a branch over it) is not
              a crown: it keeps no rim of ground dark. Pass surfaces() the
              same raster as `drawn`
    strips    an integer raster on the lattice: the flight strip that
              photographed each cell, made elsewhere (match_strips). The
              photo then only says which sun belongs to which strip
    relight_roofs  also lift the shadows that fall on roofs: of a
              neighbour, of dense canopy, of a higher part of the same
              building. For a photo whose roofs' pictures lie on their
              roofs (after the true-ortho step: lean 0). A roof cell in
              such a shadow takes the gain open ground has at that place
              (or its roof's own, measured on the roof: ROOF_GAIN_*), by
              the share of direct light its slope gets (ROOF_*): a slope
              turned from the sun or in grazing light keeps its own dark
              (ROOF_GRAZE), and so does every roof that is dark in the
              sun. The photo decides how much of the shade is on a pixel
              as it does on the ground, read against the roof's own colour
              in the sun where the roof has well-lit cells (the sunlit
              roof near the shadow: ROOF_NEAR_*; and never past it), else
              by its darkness alone against sunlit paving (and never past
              that: ROOF_UNKNOWN_CAP). The roofs are the plans in `roofs`
              with their eaves (_roof_labels), or without `roofs` the
              pieces of the LiDAR's roof mask. Where only a looser shadow
              falls (bare trees, a crown), the photo is asked pixel by
              pixel on every roof (ROOF_TREE_SHADE)
    white     the photo's white level (WHITE_PERCENTILE of the largest
              channel of its pixels), which relight() will not pass;
              default: measured on `cells`
    ndvi      the photo's NDVI on the lattice (float, NaN where unknown:
              pixelmedia.ndvi), with `roofs`: the LiDAR's roofs that the
              scene does not draw are then sorted (UNDRAWN_*). A low one
              that shows no vegetation (a shed, a porch roof, a van) is
              relit as the ground beside it: by the ground's kind, gain and
              rule, under the shadows that fall on its top, or under the
              ground's where the photo shows nothing but ground there.
              Hedges, crowns and taller roofs stay as they are. Without it
              (or without `roofs`) none of them is ever relit.
              And ground without a vegetation signal (BARE_NDVI over a
              cell's 3 x 3) is judged as paving: paved cells as they are,
              and pieces the land cover calls vegetation that lie beyond
              the reach of the roofs' pictures in the band (BAND_*,
              BARE_BEYOND, BARE_MIN_M2); ShadowModel.kind says PAVED there.
              On such ground a thick canopy's shade, or any looser shadow
              under open sky, is believed where a 16 m window of it is
              BARE_SHADE_DARK darker than the strip's sunlit paving,
              without sunlit ground of its kind beside it (THICK_CONFIRM
              asks for that); the window's word holds for all the paving
              in it. A piece that the land cover calls vegetation keeps
              the lawn's word besides: under a looser shadow it is
              believed as far as sunlit lawn shows within LIT_RADIUS_M.
              The rim gains, the lawns' fields, the paving's sunlit
              colour and the lawns' own proof of shade are measured on
              the land cover's kinds as before; of the fields only the
              level of the paving's shade takes such ground in.
              report["ground_without_vegetation"] counts it
    made_up   bool on the lattice, with `ndvi` and `roofs`: the ground the
              true-ortho step made up, where the photo as fetched showed
              a leaning roof, and where the band (which is not corrected)
              still shows it. With it, vegetation without a signal is
              judged as paving up to every wall, but for that ground and a
              cell from it; without it, only pieces that reach beyond the
              roofs' pictures (BAND_LEAN, BARE_BEYOND): at Media 158,769
              cells of real ground beside buildings stay what the land
              cover says, a car park under a tall wall among them

    Never relit, whatever the shadows: roofs (the LiDAR's where they
    stand, but for those that `ndvi` makes ground, and the plans in
    `roofs`: a roof's own shade stays, and without relight_roofs so do the
    shadows that fall on roofs), water, dense canopy (and 3 m around every
    piece of it of DENSE_PAD_MIN_M2 or more: a crown), and what the photo
    does not cover. Loose and thick shade count only under open sky
    (CANOPY_*), thick shade only where the photo confirms it (THICK_*).

    What is measured (all of it lands in the report):
    - which strip each cell belongs to (assign_strips; with `strips`, which
      sun each strip takes and on how much evidence: match_strips);
    - per strip, kind of ground and channel, how many times brighter sunlit
      ground is than shade (the rim gain): the median, over 16 m windows
      weighted by the length of outline in them, of the ratio between the
      rim cells just outside a solid shadow's outline and those just inside
      it. Same ground on both sides, a few metres apart;
    - a local correction to that gain (each window's own luminance ratio
      against the strip's, leaning on the windows around it): shade is
      darker in a narrow yard than on an open street;
    - the sunlit colour of each kind of ground in 16 m blocks: what "as
      bright as sunlit" and "no bluer than sunlit" mean at a place;
    - inside the shadows, the level of the shade itself (LEVEL_*): away from
      a shadow's rim the gain is the one that brings its shade to the sunlit
      level, channel by channel.

    Raises ValueError when no solid shadow edge crosses open ground of a
    known kind: nothing to measure the light on."""
    say = log or (lambda *_: None)
    suns = tuple(suns)
    n_strips = len(suns)
    rows, cols = surf.ground.shape
    cells = np.asarray(cells, dtype=np.float32)
    photo_ok = np.asarray(photo_ok, dtype=bool)
    lum = luminance(cells)
    open_ = open_ground(surf, photo_ok)

    # --- kinds of ground
    kind = np.array(kinds, dtype=np.uint8)
    pure = (kind > 0) if pure is None else np.asarray(pure, dtype=bool)
    pure = pure & ((kind == PAVED) | (kind == VEGETATION))
    plan = None
    if roofs is not None:
        plan = np.asarray(roofs) > 0
        if plan.shape != (rows, cols):
            raise ValueError(f"the roofs raster is {plan.shape}, the LiDAR grid {(rows, cols)}")
    roofed = surf.roof if plan is None else surf.roof | plan  # what the scene, or failing it the LiDAR, calls roof
    # the roof every cell belongs to, for the relighting of roofs and for telling the roofs the scene does not draw
    roof_labels = None
    if relight_roofs or (ndvi is not None and plan is not None):
        roof_labels = _roof_labels(roofs, surf.roof, surf.receiver)
    # LiDAR roofs the scene does not draw, low and without vegetation: ground. `on_top`: those of them on which
    # the photo shows something of its own, where the shadows that count are the ones that fall on the top
    low_built, on_top, undrawn_numbers = None, None, None
    if ndvi is not None and plan is not None:
        if np.shape(ndvi) != (rows, cols):
            raise ValueError(f"the ndvi raster is {np.shape(ndvi)}, the LiDAR grid {(rows, cols)}")
        low_built, like_ground, undrawn_numbers = _low_built(surf.roof & (roof_labels == 0), surf.receiver - surf.ground,
                                                             ndvi, cells, ~roofed & ~surf.dense & photo_ok)
        low_built &= photo_ok
        on_top = low_built & ~like_ground
        del like_ground
        if not low_built.any():
            low_built = on_top = None
        elif not on_top.any():
            on_top = None
    blocked = (roofed if low_built is None else roofed & ~low_built) | ~photo_ok
    for _ in range(KIND_GROW_CELLS):
        todo = (kind == 0) & ~blocked
        if not todo.any():
            break
        near = np.where(kind == LEAVE, 0, kind)
        kind[todo] = _neighbour_max(near)[todo]
    crowns = _sieve(surf.dense if plan is None else surf.dense & ~plan, int(round(DENSE_PAD_MIN_M2 / (res * res))))
    leave = blocked | (kind == LEAVE) | surf.dense | _dilate(crowns, DENSE_PAD_CELLS)
    del crowns
    if lean > 0:  # a roof's picture may lie up to lean x height beside it
        above = surf.receiver - surf.ground
        beside = np.zeros((rows, cols), dtype=bool)
        low = 0.0
        for high in LEAN_BANDS_M:
            band = surf.roof & (above > low) & (above <= high)
            if band.any():
                beside |= _box_sum(band, int(math.ceil(lean * high / res))) > 0.5
            low = high
        kind[beside & (kind > 0) & ~leave] |= STRICT
        del beside, above
    kind[leave] = 0
    # Beside ground that is never relit the correction is softened: a share of it by the cells of known
    # ground around each cell. Not beside a roof when the plans are given and the photo is a true orthophoto
    # (lean 0): there the cell next to a wall shows ground in the building's shadow, and at two thirds of
    # the gain it stayed a fifth darker than the ground 5 m out (the review of Nov. 24, S-12)
    touch = _box_mean((kind > 0) | roofed if plan is not None and lean == 0 else kind > 0, 1)
    del leave, blocked
    # Ground without a vegetation signal in the band is judged as paving (BARE_*). `land` keeps the kinds as
    # the land cover has them: the light is measured on those, as before
    land, bare, bare_numbers = kind, None, None
    if ndvi is not None and plan is not None:
        if made_up is not None and np.shape(made_up) != (rows, cols):
            raise ValueError(f"the made_up raster is {np.shape(made_up)}, the LiDAR grid {(rows, cols)}")
        bare, bare_numbers = _bare_ground(kind, ndvi, roofed, surf.receiver - surf.ground, res, made_up)
        if bare is not None:
            land = kind.copy()
            kind[bare] = PAVED | (kind[bare] & STRICT)

    # --- geometry
    given, sun_of_strip, strip_evidence = None, None, {}  # the strip raster handed in, as this module's label
    if strips is not None:
        given, sun_of_strip = match_strips(strips, surf, suns, lum, open_, res, evidence=strip_evidence)
        for strip_id, found in strip_evidence.items():
            if not found["sure"]:
                say(f"    WARNING: strip {strip_id} has too few shadows to say which sun lit it ({found['cells']} cells where "
                    f"the suns differ, margin {found['margin']}): it takes sun {found['sun']} by {found['by']}")
    roof_shade = roof_loose = None
    if relight_roofs or on_top is not None:
        label, sure, shade, thick, loose, roof_shade, roof_loose, roof_thick = cast_shadows(
            surf, suns, lum, open_, res, label=given, on_roofs=True)
    else:
        label, sure, shade, thick, loose = cast_shadows(surf, suns, lum, open_, res, label=given)
        roof_thick = None
    del given
    if on_top is not None:
        # What the photo shows on such a piece stands as high as the piece: the shadows that count on it are
        # those that fall on its top (UNDRAWN_LIKE). The rest is the ground's: its kind, its gain, its rule
        shade = np.where(on_top, roof_shade, shade)
        thick = np.where(on_top, roof_thick, thick)
        loose = np.where(on_top, roof_loose, loose)
        if not relight_roofs:
            roof_shade = roof_loose = None
    del roof_thick
    built = shade | roofed | surf.dense  # shade and what stands in it: sunlit ground begins at its rim
    inner = _erode(built, 1)
    core = (shade.astype(np.uint8) * 64 + (inner & shade).astype(np.uint8) * 96
            + (_erode(inner, CORE_RAMP_CELLS - 1) & shade).astype(np.uint8) * 95)
    core = np.round(core * touch).astype(np.uint8)
    deep = _depth_m(built, res, LEVEL_FULL_M)  # metres from sunlit ground
    del inner, built
    canopy = _box_mean((surf.height >= LOOSE_MIN_H_M) & ~surf.roof, CANOPY_RADIUS_CELLS)
    open_sky = np.clip((CANOPY_CLOSED - canopy) / (CANOPY_CLOSED - CANOPY_OPEN), 0.0, 1.0)
    del canopy
    sunlit = ~_dilate(loose, ZONE_GROW_CELLS)
    log_l = np.log(np.maximum(lum, LOG_FLOOR))
    b_shape = (-(-rows // RIM_BLOCK_CELLS), -(-cols // RIM_BLOCK_CELLS))
    # a thick canopy's shade counts where the photo confirms it: the ground in it darker than the sunlit ground
    # of the same kind in the same window. A dark court or pond under trees is dark outside their shade too
    thick &= open_sky > 0.5
    confirmed = np.zeros((rows, cols), dtype=np.float32)
    for k in (PAVED, VEGETATION):
        base = open_ & (land == k)
        m_in, m_out = (thick & ~shade & base).astype(np.float32), (sunlit & base).astype(np.float32)
        n_in, n_out = _pair_sums(m_in), _pair_sums(m_out)
        with np.errstate(invalid="ignore", divide="ignore"):
            darker = _pair_sums(log_l * m_out) / n_out - _pair_sums(log_l * m_in) / n_in
        seen = (n_in >= THICK_MIN_CELLS) & (n_out >= THICK_MIN_CELLS) & (darker >= THICK_CONFIRM)
        # the middle of a wide band has no sunlit ground in its own window: a confirmed window vouches for the
        # windows that continue its shade over the same kind of ground
        more = n_in >= THICK_MIN_CELLS / 2
        for _ in range(THICK_SPREAD_WINDOWS):
            seen |= _dilate(seen, 1) & more
        seen = _upsample(_box_mean(_dilate(seen, 1), 1), (rows, cols), RIM_BLOCK_CELLS)  # soft at its borders
        confirmed = np.where((land & 3) == k, seen, confirmed)
    thick_land = None  # the thick shade as the land cover's kinds confirm it: what the lawns' level reads
    if bare is not None:
        # ... and on ground without a vegetation signal any cast shadow under open sky, a thick canopy's or a
        # looser one, where the cells in it are as dark as shade against the strip's sunlit paving
        # (BARE_SHADE_DARK): no sunlit ground of its kind need be near. The darkness is read on the cells
        # without a signal; what it confirms is the shade of the window, for all the paving in it, as a window
        # with sunlit paving confirms it (in deep shade the band reads high on bare ground too, 0.17 to 0.26 on
        # the bed of Media's railway: believed cell by cell, the shade there came back in dashes)
        level = np.full(n_strips, np.nan)
        for s_i in range(n_strips):
            lit = open_ & pure & (land == PAVED) & sure & sunlit & (label == s_i)
            if int(lit.sum()) >= 200:
                level[s_i] = _median(log_l[lit])
        del lit
        if np.isfinite(level).any():
            level = np.where(np.isfinite(level), level, np.nanmedian(level)).astype(np.float32)
            paving = (kind & 3) == PAVED
            cast = (thick | (loose & (open_sky > 0.5))) & paving
            m_in = cast & ~shade & open_ & bare
            n_in = _pair_sums(m_in.astype(np.float32))
            under = level[label]
            under -= log_l
            under *= m_in
            with np.errstate(invalid="ignore", divide="ignore"):
                darker = _pair_sums(under) / n_in
            del under
            seen = (n_in >= THICK_MIN_CELLS / 2) & (darker >= BARE_SHADE_DARK)
            # (laid and softened as a window's word is above, THICK_CONFIRM's idiom: the cells believed for a
            # lone window reach 8 m north and west of it and stop short of its south and east sides; no edge
            # from it was found in Media's frames: the review of Nov. 25, R-shadows3-07, left as it is)
            seen = _upsample(_box_mean(_dilate(seen, 1), 1), (rows, cols), RIM_BLOCK_CELLS)
            believed = cast & (seen > 0.5)
            bare_numbers["cells_in_cast_shade"] = int(m_in.sum())
            bare_numbers["cells_in_cast_shade_confirmed_by_their_darkness"] = int(
                (m_in & believed & ~(thick & (confirmed > 0.5))).sum())
            thick_land = thick & (confirmed > 0.5)
            thick |= believed  # (a looser shadow that is as dark as shade is believed like a thick canopy's)
            confirmed = np.where(paving, np.maximum(confirmed, seen), confirmed)
            del m_in, n_in, darker, seen, paving, cast, believed
    firm = np.maximum(_box_mean(_dilate(shade, FIRM_GROW_CELLS), 1), _box_mean(thick, 2) * confirmed)
    zone = np.maximum(firm, _box_mean(_dilate(loose, ZONE_GROW_CELLS), 1) * open_sky)
    if on_top is not None:
        # ... and on such a piece shade is taken to be only where it falls on the piece, by the share of the
        # piece's cells around: the shadow the piece throws on the ground behind it does not reach back onto it
        # (the outline of a shadow on a roof is good to a cell; no crown grows over it unseen). A thick
        # canopy's shade on it counts where the photo confirms that shade on the ground beside it
        among = np.maximum(_box_sum(on_top, 1), 1.0)
        on_piece = np.maximum(_box_sum(shade & on_top, 1) / among, _box_sum(thick & on_top, 1) / among * confirmed)
        firm = np.where(on_top, on_piece, firm)
        zone = np.where(on_top, np.maximum(on_piece, _box_sum(loose & on_top, 1) / among * open_sky), zone)
        del among, on_piece
    thick &= confirmed > 0.5
    del confirmed
    zone = np.round(zone * touch * 255.0).astype(np.uint8)
    firm = np.round(firm * touch * 255.0).astype(np.uint8)
    del touch, open_sky

    # --- the rim gains, strip by strip
    log_c = np.log(np.maximum(cells, LOG_FLOOR))
    measurable = open_ & pure & (land > 0) & (land < STRICT) & sure  # (on the land cover's kinds: `land`)
    rim_in, rim_out = _rims(shade, loose)
    dev_num, dev_den = np.zeros(b_shape), np.zeros(b_shape)
    gains = np.zeros((n_strips, 3, 3))  # natural-log gain [strip, kind, channel]; kinds 1 and 2
    sunny = np.full((n_strips, 3, 2), np.nan)  # sunlit log luminance and log(blue / red) [strip, kind]
    per_strip = []  # what is measured in each strip, for the report (not `strips`: that is the raster handed in)
    for s_i, sun in enumerate(suns):
        here = measurable & (label == s_i)
        info = {"azimuth": round(float(sun.azimuth), 3), "elevation": round(float(sun.elevation), 3)}
        for k in (PAVED, VEGETATION):
            base = here & (land == k)
            m_in, m_out = (rim_in & base).astype(np.float32), (rim_out & base).astype(np.float32)
            n_in, n_out = _pair_sums(m_in), _pair_sums(m_out)
            ok = (n_in >= RIM_MIN_CELLS) & (n_out >= RIM_MIN_CELLS)
            entry = {"rim_windows": int(ok.sum()), "rim_cells_inside": int(m_in.sum()), "rim_cells_outside": int(m_out.sum())}
            lit = base & sunlit
            if int(lit.sum()) >= 200:
                entry["sunlit_rgb"] = [round(math.exp(_median(log_c[..., c][lit])), 1) for c in range(3)]
                sunny[s_i, k] = _median(log_l[lit]), _median((log_c[..., 2] - log_c[..., 0])[lit])
            # (not named `deep`: that is the depth raster, read again below for the level's trust)
            in_core = base & (core >= 250)
            if int(in_core.sum()) >= 200:
                entry["shade_rgb"] = [round(math.exp(_median(log_c[..., c][in_core])), 1) for c in range(3)]
            if int(ok.sum()) >= 20:
                lam = [_pair_sums(v * m_out)[ok] / n_out[ok] - _pair_sums(v * m_in)[ok] / n_in[ok]
                       for v in (log_c[..., 0], log_c[..., 1], log_c[..., 2], log_l)]
                cells_in = np.minimum(n_in[ok], n_out[ok])  # a long outline counts for more than a short one
                med = [_weighted_median(x, cells_in) for x in lam]
                gains[s_i, k] = med[:3]
                entry["rim_gain_rgb"] = [round(math.exp(x), 3) for x in med[:3]]
                entry["rim_gain_luminance"] = round(math.exp(med[3]), 3)
                entry["rim_gain_luminance_quartiles"] = [round(math.exp(float(q)), 3)
                                                         for q in np.percentile(lam[3], [25, 75])]
                dev = lam[3] - med[3]
                weight = np.where(np.abs(dev) <= LOCAL_OUTLIER, cells_in, 0.0)
                dev_num[ok] += dev * weight
                dev_den[ok] += weight
            info[KIND_NAMES[k]] = entry
        per_strip.append(info)
    del rim_in, rim_out
    measured = gains.any(axis=2)
    if not measured.any():
        raise ValueError("the light could not be measured: no solid shadow edge crosses open ground of a known kind")
    for s_i in range(n_strips):  # too few rims: borrow from the strip's other kind, else from the other strips
        for k, other in ((PAVED, VEGETATION), (VEGETATION, PAVED)):
            if measured[s_i, k]:
                continue
            if measured[s_i, other]:
                gains[s_i, k] = gains[s_i, other]
            elif measured[:, k].any():
                gains[s_i, k] = gains[measured[:, k], k].mean(axis=0)
            else:
                gains[s_i, k] = gains[measured].mean(axis=0)
            per_strip[s_i][KIND_NAMES[k]]["rim_gain_rgb_borrowed"] = [round(math.exp(x), 3) for x in gains[s_i, k]]
    if bare is not None:
        # A piece that the land cover calls vegetation had, as a lawn, the lawn around it to vouch for its shade:
        # under a looser shadow the pixel rule believes a dark, blue pixel as far as sunlit ground of its kind
        # shows through within LIT_RADIUS_M (shade_fraction, LIT_*). Judged as paving such a piece has nothing
        # but itself to show, and the lace under bare crowns on it stayed (20 of Media's pieces of 17 m2 or more
        # came out 25 levels darker than as lawns, blue over red 1.13 to 1.29). So the lawn's word is kept for
        # it, after that rule: of the vegetation cells (the land cover's, the piece's own among them, as when
        # the piece was a lawn) within LIT_RADIUS_M, the share that is lighter than the STRIP's sunlit lawn
        # less LIT_DARKNESS of what full shade takes, over LIT_SHARE_FULL; and it counts as far as shade may
        # be there at all (`zone`). (The pixel rule itself reads each pixel against the sunlit lawn of its own
        # 16 m block: where the lawns are a sixth darker than their strip's none of their cells counts here,
        # where they are lighter half-shaded lawn vouches. At Media 53,238 cells are vouched for; without the
        # rule 9 regions of 10 m2 or more in the frames, 211 m2, stay 28 to 56 levels darker; counted on the
        # lawn round a piece alone, 5 regions change, 4 lifted further and 1 left darker: the review of
        # Nov. 25, R-shadows3-08, left as it is)
        called = bare & ((land & 3) == VEGETATION)
        known = np.isfinite(sunny[:, VEGETATION, 0])
        if called.any() and known.any():
            with np.errstate(invalid="ignore"):
                least = sunny[:, VEGETATION, 0] + np.log(1.0 - LIT_DARKNESS * (1.0 - np.exp(-gains[:, VEGETATION, 1])))
            least = np.where(known, least, np.inf).astype(np.float32)
            lawn = open_ & ((land & 3) == VEGETATION)
            reach = max(1, int(round(LIT_RADIUS_M / res)))
            vouched = _box_sum(lawn & (log_l > least[label]), reach) / np.maximum(_box_sum(lawn, reach), 1.0)
            vouched = np.round(np.clip(vouched / LIT_SHARE_FULL, 0.0, 1.0) * 255.0).astype(np.uint8)
            bare_numbers["vegetation_cells_without_a_signal_vouched_for_by_the_lawn_around"] = int(
                (called & (np.minimum(vouched, zone) > np.maximum(firm, 127))).sum())
            firm = np.where(called, np.maximum(firm, np.minimum(vouched, zone)), firm)
            del least, lawn, vouched
        del called, known

    # --- the local field: the windows' own luminance gains against their strip's, spread over about 25 m
    around_num, around_den = _box_sum(dev_num, 1) - dev_num, _box_sum(dev_den, 1) - dev_den
    local = (dev_num + 0.5 * around_num) / (dev_den + 0.5 * around_den + 2.0 * RIM_MIN_CELLS)
    local = np.clip(local, -LOCAL_LIMIT, LOCAL_LIMIT).astype(np.float32)

    # --- the fields: rim gain everywhere, then the shade's own level inside the solid shadows
    f_shape = (-(-rows // FIELD_STEP), -(-cols // FIELD_STEP))
    fields = np.empty(f_shape + (FIELD_BANDS,), dtype=np.float32)
    thin = (slice(None, None, FIELD_STEP), slice(None, None, FIELD_STEP))
    weights = [(label[thin] == s_i).astype(np.float32) for s_i in range(n_strips)]
    if n_strips > 1:  # strips blend into each other over 20 m
        weights = [_box_sum(w, max(1, int(round(20.0 / (res * FIELD_STEP))))) for w in weights]
        total = np.maximum(sum(weights), 1e-6)
        weights = [w / total for w in weights]
    near = _upsample(local, f_shape, RIM_BLOCK_CELLS // FIELD_STEP, at=1.0)  # a window's middle is a block corner
    f_rows = np.arange(rows) // FIELD_STEP
    f_cols = np.arange(cols) // FIELD_STEP
    blue = log_c[..., 2] - log_c[..., 0]
    # at a shadow's rim the rim gain counts as much as the shade's own level (it was measured there, on the ground
    # the outline crosses); the level takes over with the distance from sunlit ground
    far_in = LEVEL_RIM_SHARE + (1.0 - LEVEL_RIM_SHARE) * np.clip((deep[thin] - LEVEL_FROM_M)
                                                                   / (LEVEL_FULL_M - LEVEL_FROM_M), 0.0, 1.0)
    del deep
    for k in (PAVED, VEGETATION):
        # (the lawns' fields on the land cover's kinds, as before; of the paving's, the level of its shade takes
        # the ground judged as paving in, its sunlit colour does not: below)
        of_kind = photo_ok & (((kind if k == PAVED else land) & 3) == k)
        # sunlit ground of this kind: outside every cast shadow, and looking it. Between trees the cast shadows
        # leave gaps that are half shade: darker and bluer than the strip's sunlit ground, they are no reference
        ok = np.isfinite(sunny[:, k, 0])
        fill = np.nanmedian(sunny[:, k], axis=0) if ok.any() else np.array([math.log(100.0), 0.0])
        level = np.where(ok, sunny[:, k, 0], fill[0]).astype(np.float32)[label]
        tone = np.where(ok, sunny[:, k, 1], fill[1]).astype(np.float32)[label]
        # (the sunlit colour of each kind on the land cover's kinds: ground judged as paving is read against
        # the paving's colour, it is no part of it. Tan bare ground in the sun made that colour light and warm,
        # and sunlit asphalt beside it, inside a looser shadow's outline, read dark and blue against it and was
        # lifted past its sunlit colour: Media, frame_06_03 (394,869), the review of Nov. 25, R-shadows3-01)
        base = (open_ & photo_ok & ((land & 3) == k) & sunlit & (log_l >= level - SUNLIT_DARKER)
                & (log_l <= level + SUNLIT_LIGHTER) & (blue <= tone + SUNLIT_BLUER))
        del level, tone
        n_lit = _block_sums(base.astype(np.float32), LIT_BLOCK_CELLS)
        lits, rims = [], []
        for c in range(3):
            v = log_c[..., c]
            with np.errstate(invalid="ignore", divide="ignore"):
                block = np.where(n_lit >= LIT_MIN_CELLS, _block_sums(v * base, LIT_BLOCK_CELLS) / n_lit, np.nan)
            whole = _median(v[base]) if base.any() else math.log(100.0)
            lits.append(_upsample(_fill_and_smooth(block, whole), f_shape, LIT_BLOCK_CELLS // FIELD_STEP))
            fields[..., FIELD_LIT[k] + c] = lits[c]
            rim = near.copy()
            for s_i in range(n_strips):
                rim += weights[s_i] * np.float32(gains[s_i, k, c])
            rims.append(np.maximum(rim, 0.05))
            if k == PAVED:
                fields[..., FIELD_ROOF + c] = rims[c]
        # cells in shade: well inside a solid shadow, or in a thick canopy's where the photo is as dark and as
        # blue as shade (LEVEL_SEEN_*)
        inside = of_kind & (kind < STRICT) & (core >= 250)
        if low_built is not None:
            inside &= ~low_built  # (a roof the scene does not draw is relit as ground, not measured as ground)
        lit_l = np.log(sum(w * np.exp(x) for w, x in zip(LUMA, lits)))
        spread = np.maximum(rims[0] - rims[2], 0.05)
        for r0 in range(0, rows, 512):
            r1 = min(r0 + 512, rows)
            at = (f_rows[r0:r1][:, None], f_cols[None, :])
            seen_thick = thick if k == PAVED or thick_land is None else thick_land
            maybe = seen_thick[r0:r1] & of_kind[r0:r1] & (kind[r0:r1] < STRICT) & ~inside[r0:r1]
            below = lit_l[at] - log_l[r0:r1]  # how far under the sunlit level, in logarithms
            bluer = (blue[r0:r1] - (lits[2][at] - lits[0][at])) >= LEVEL_SEEN_BLUE * spread[at]
            inside[r0:r1] |= maybe & (below >= LEVEL_SEEN_DARK * rims[1][at]) & bluer
            # shaded ground, not a white car in the shade nor a black one: within a band of the rim's shade level
            inside[r0:r1] &= (below >= rims[1][at] - LEVEL_BAND[1]) & (below <= rims[1][at] + LEVEL_BAND[0])
        n_in = _box_sum(_block_sums(inside.astype(np.float32), LEVEL_BLOCK_CELLS), 1)
        trust = _upsample((n_in / (n_in + LEVEL_HALF_CELLS)).astype(np.float32), f_shape, LEVEL_BLOCK_CELLS // FIELD_STEP)
        trust *= far_in
        # The level of the shade at a place is the mean over the shaded cells around it. Sums and counts are
        # brought to the field's lattice apart, so that a block counts by the shaded cells it holds and a block
        # that holds none has no say (its own mean would read as the logarithm of a luminance of 1, and mixed in
        # between blocks it put a ring of gain up to 1.3 times too large around every shadow). Where no shade
        # is near, the count and the trust are both zero and the rim gain stands
        count = _upsample(n_in.astype(np.float32), f_shape, LEVEL_BLOCK_CELLS // FIELD_STEP)
        known = count > 0.5
        offs = []
        for c in range(3):
            total = _box_sum(_block_sums(log_c[..., c] * inside, LEVEL_BLOCK_CELLS), 1)
            shade_c = _upsample(total.astype(np.float32), f_shape, LEVEL_BLOCK_CELLS // FIELD_STEP) / np.maximum(count, 0.5)
            offs.append(np.where(known, lits[c] - shade_c - rims[c], 0.0))
        # how much brighter or darker than the rim gain predicts, held within limits; then each channel's own rest
        common = sum(w * o for w, o in zip(LUMA, offs))
        for c in range(3):
            off = np.clip(common, -LEVEL_LIMIT, LEVEL_LIMIT) + np.clip(offs[c] - common, -LEVEL_TINT_LIMIT, LEVEL_TINT_LIMIT)
            fields[..., FIELD_GAIN[k] + c] = np.clip(rims[c] + trust * off, 0.05, 2.0)
    del log_c, log_l, blue
    if white is None and photo_ok.any():
        tops = cells.max(axis=2)[photo_ok]
        white = float(np.percentile(tops[::max(1, tops.size // 4_000_000)], WHITE_PERCENTILE))
        del tops
    roof_core = roof_sun = roof_lit = roof_gain = roof_numbers = None
    if relight_roofs:
        del thick

        def gain_at(rr, cc):
            return np.exp(fields[rr // FIELD_STEP, cc // FIELD_STEP, FIELD_ROOF:FIELD_ROOF + 3])

        roof_core, roof_sun, roof_lit, roof_gain, roof_numbers = _roof_light(cells, photo_ok, surf, roof_labels, label, suns,
                                                                             roof_shade, roof_loose, gain_at, res)
        del roof_shade, roof_loose
    del roof_labels
    n_open = max(1, int(open_.sum()))
    report = {"strips": per_strip,
              "strip_share_of_photo": [round(float(np.mean(label[photo_ok] == s_i)), 4) if photo_ok.any() else 0.0
                                       for s_i in range(n_strips)],
              "near_seam_share": round(float(1.0 - sure.mean()), 4),
              "solid_shade_share_of_open_ground": round(float((shade & open_).sum() / n_open), 4),
              "any_shade_share_of_open_ground": round(float((loose & open_).sum() / n_open), 4),
              "local_gain_field_p5_p95": ([round(float(math.exp(x)), 3) for x in np.percentile(local[dev_den > 0], [5, 95])]
                                          if (dev_den > 0).any() else None)}
    if sun_of_strip is not None:
        report["strips_given"] = {"sun_of_strip": {str(k): v for k, v in sun_of_strip.items()},
                                  "evidence": {str(k): v for k, v in strip_evidence.items()},
                                  "strips_without_enough_shadows": [str(k) for k, v in strip_evidence.items() if not v["sure"]]}
    if plan is not None:
        report["roofs_given"] = {"plans": int(len(np.unique(np.asarray(roofs)[plan]))),
                                 "plan_cells": int(plan.sum()),
                                 "plan_cells_the_roof_rule_misses": int((plan & ~surf.roof).sum())}
    if roof_numbers is not None:
        report["roofs_relit"] = roof_numbers
    if undrawn_numbers is not None:
        report["roofs_not_drawn"] = undrawn_numbers
    if bare_numbers is not None:
        report["ground_without_vegetation"] = bare_numbers
    report["white_level"] = None if white is None else round(float(white), 1)
    say(f"    light measured in {n_strips} strip(s): " + "; ".join(
        f"strip {i} paved rim gain {st['paved'].get('rim_gain_rgb', st['paved'].get('rim_gain_rgb_borrowed'))}, "
        f"vegetation {st['vegetation'].get('rim_gain_rgb', st['vegetation'].get('rim_gain_rgb_borrowed'))}"
        for i, st in enumerate(per_strip)))
    return ShadowModel((float(origin[0]), float(origin[1])), float(res), suns, label, sure, shade, loose, open_, core,
                       zone, firm, kind, fields, report, None if white is None else float(white), roof_core, roof_sun,
                       roof_lit, roof_gain)


# ---------------------------------------------------------------- relighting

# The pixel's darkness is read against the sunlit ground right beside it
# where there is any: the mean of the pixels of its kind within
# LOCAL_RADIUS_M that are not blue (blueness under LOCAL_BLUE), which weighs
# against the 16 m block's level as their number against LOCAL_HALF_PX.
# Against a block's level alone, sunlit ground a fifth darker than its block
# reads as two fifths shade, and since sunlit ground cannot read as less
# than no shade the errors do not cancel.
LOCAL_RADIUS_M = 1.8
LOCAL_BLUE = 0.3
LOCAL_HALF_PX = 30.0
# ... and whose luminance is within this band of the block's level: not a
# white car or a painted line, nor anything dark
LOCAL_BAND = (0.7, 1.35)
# What is left of that is the ground's own texture: a tenth of the way to
# shade counts as none
DARK_DEAD = 0.1
# How far apart (in shade fraction) the pixel's darkness may put it from what
# its blueness says. The blueness is noisy pixel by pixel, the darkness
# cannot tell shade from a dark thing: the darkness is believed within
# CHROMA_SLACK of the mean blueness of the 3 x 3 neighbourhood, and as far as
# the bluest (or least blue) pixel of it where that one is clearly in shade
# (or clearly not): on a shadow's edge
CHROMA_SLACK = 0.05
CHROMA_EDGE = (0.35, 0.6)
# Outside the cast outline of a solid shadow, shade must show blue: the
# fraction counts in full when the neighbourhood's mean blueness is
# BLUE_RISE above a floor, which is zero where the geometry says shade
# (firm) and BLUE_FLOOR where only a loose shadow says maybe. A grey stone,
# a black trampoline or a car on a lawn reads 0.3 to 0.45 blue against the
# lawn's yellow, and is dark: half-way is not enough there
BLUE_FLOOR = 0.3
BLUE_RISE = 0.3
# Inside a solid shadow the geometry is believed unless the photo shows the
# pixel sunlit. The fraction there is how blue the pixel's neighbourhood is,
# and full for a pixel that is as dark as shade should be (from
# CORE_DARK_NONE to CORE_DARK_FULL of the way). So shaded brick, which is
# dark and not blue, is relit in full; shaded white paint, which is blue and
# not dark, too; sunlit paving that a changed building's shadow would cover
# is neither, and is left alone. And shade that is lighter than shade
# should be gets the share its blue asks for: the foot of a sunlit wall,
# which throws warm light back into the shadow before it (the north side of
# State Street), or a concrete walk that the land cover calls lawn (a dark
# lawn's full gain made it a cream stripe)
CORE_DARK_NONE, CORE_DARK_FULL = 0.6, 0.9
# Where only a loose shadow says "maybe", dark and blue is believed to be
# shade when sunlit ground of the same kind shows through nearby: a bare
# tree's shade is a lace over sunlit ground, a dark green tennis court or a
# pond is dark all over. A pixel counts as sunlit when its darkness is under
# LIT_DARKNESS; the belief is full when LIT_SHARE_FULL of the pixels of its
# kind within LIT_RADIUS_M are
LIT_DARKNESS = 0.3
LIT_SHARE_FULL = 0.4
LIT_RADIUS_M = 6.0
# Sunlit concrete is 1.3 times as light as the paving around it, a sunlit
# walk 1.6 times as light as a dormant lawn, white paint and white cars
# about twice: nothing on the ground is relit to more than RELIT_CAP times
# the sunlit level of its kind
RELIT_CAP = 2.0
# The smooth fields are read at every FIELD_PX-th pixel of the photo
FIELD_PX = 4


def _lattice_coords(win, origin, res: float, step: int = 64):
    """(x, y): for every pixel centre of the MosaicGrid `win`, its position
    on the LiDAR lattice in cells (x along columns, y along rows; a cell's
    centre at +0.5), float32. Exact every `step` pixels and interpolated
    between: over a block the two lattices differ from an affine map by
    millimetres."""
    def knots(n):
        k = np.arange(0, n, step, dtype=np.float64)
        return np.unique(np.append(k, n - 1.0)) + 0.5

    kx, ky = knots(win.width), knots(win.height)
    gx, gy = np.meshgrid(kx, ky)
    e, n = win.px_to_local(gx, gy)
    x, y = (e - origin[0]) / res, (origin[1] - n) / res

    def spread(knot_values):
        along = np.stack([np.interp(np.arange(win.width) + 0.5, kx, row) for row in knot_values])
        py = np.arange(win.height) + 0.5
        i = np.clip(np.searchsorted(ky, py, side="right") - 1, 0, max(len(ky) - 2, 0))
        if len(ky) == 1:
            return np.repeat(along, win.height, axis=0).astype(np.float32)
        f = ((py - ky[i]) / (ky[i + 1] - ky[i]))[:, None]
        return (along[i] * (1.0 - f) + along[i + 1] * f).astype(np.float32)

    return spread(x), spread(y)


class _Sampler:
    """Values of lattice arrays at the same pixel positions, many arrays in
    turn: the neighbours and weights are worked out once."""

    def __init__(self, x: np.ndarray, y: np.ndarray, shape, scale: float = 1.0):
        xf, yf = x / scale - 0.5, y / scale - 0.5
        c0, r0 = np.floor(xf), np.floor(yf)
        self.fx, self.fy = (xf - c0).astype(np.float32), (yf - r0).astype(np.float32)
        c0, r0 = c0.astype(np.intp), r0.astype(np.intp)
        self.inside = (c0 >= -1) & (c0 < shape[1]) & (r0 >= -1) & (r0 < shape[0])
        self.c0, self.c1 = np.clip(c0, 0, shape[1] - 1), np.clip(c0 + 1, 0, shape[1] - 1)
        self.r0, self.r1 = np.clip(r0, 0, shape[0] - 1), np.clip(r0 + 1, 0, shape[0] - 1)
        self.cn = np.clip(np.floor(x / scale).astype(np.intp), 0, shape[1] - 1)
        self.rn = np.clip(np.floor(y / scale).astype(np.intp), 0, shape[0] - 1)

    def nearest(self, a: np.ndarray) -> np.ndarray:
        out = a[self.rn, self.cn]
        out[~self.inside] = 0
        return out

    def bilinear(self, a: np.ndarray) -> np.ndarray:
        fx, fy = self.fx, self.fy
        if a.ndim == 3:
            fx, fy = fx[..., None], fy[..., None]
        top = a[self.r0, self.c0] * (1.0 - fx) + a[self.r0, self.c1] * fx
        bottom = a[self.r1, self.c0] * (1.0 - fx) + a[self.r1, self.c1] * fx
        out = (top * (1.0 - fy) + bottom * fy).astype(np.float32)
        out[~self.inside] = 0.0
        return out


def shade_fraction(rgb: np.ndarray, kind: np.ndarray, core: np.ndarray, zone: np.ndarray, firm: np.ndarray,
                   gain: np.ndarray, lit: np.ndarray, pixel_m: float = 0.229, *, cap=RELIT_CAP,
                   cap_px: int = 0, dark_only: np.ndarray | None = None) -> np.ndarray:
    """How much of each pixel's light the shade took, 0 (in the sun) to 1
    (in full shade): float32 (height, width). The pixel-level rule of
    relight(), on arrays already brought to the photo's pixels:

    rgb    float32 (h, w, 3), the photo
    kind   uint8: 0 (never touched), PAVED or VEGETATION, plus STRICT
    core   float32 0..1: how far inside a solid shadow's cast outline the
           pixel lies (ShadowModel.core / 255: CORE_EDGE on the first row of
           cells inside it, 1 from the next)
    zone   float32 0..1: whether shade may be here at all
    firm   float32 0..1: whether the geometry itself says shade here (a
           solid shadow and its rim, or a thick canopy's confirmed shade)
    gain   float32 (h, w, 3): how many times brighter than full shade sunlit
           ground is here, per channel (not its logarithm)
    lit    float32 (h, w, 3): the sunlit colour of this kind of ground here
    pixel_m  the size of a pixel on the ground, metres (MosaicGrid.pixel_m)
    cap    nothing is relit to more than `cap` times the luminance of `lit`:
           a number, or float32 (h, w). RELIT_CAP for the ground (see
           there); 1 for a roof whose own colour in the sun is `lit`
    cap_px  the luminance held under the cap is the mean over the shaded
           pixels among the 2 x cap_px + 1 around (0: the pixel's own), so
           that a surface's grain is kept where the cap holds the gain back
    dark_only  bool (h, w), or None: pixels of a surface whose colour in
           the sun is not known, so that `lit` is only a level to be dark
           against (a roof without a sunlit cell, read against paving).
           There the fraction is the pixel's darkness wherever shade may be
           (zone), inside a solid shadow's outline and outside it alike:
           how blue the pixel is against `lit` says nothing of shade

    Two readings of the pixel itself. Darkness: where its luminance stands
    between the sunlit ground beside it (0; LOCAL_*) and that divided by the
    gain (1). Blueness: where its blue-to-red ratio stands between sunlit
    and full shade, which does not depend on how light the material is. A
    shadow is both; a dark car is only the first, a blue car only the second.
    - Well inside a solid shadow (core 1) the fraction is the blueness of
      the pixel's neighbourhood, and 1 for a pixel as dark as shade should
      be (CORE_*): only what is neither dark nor blue is left alone.
    - On the rim of a solid shadow, and wherever a thick canopy's shade is
      confirmed (firm 1), the darkness is the fraction, held near the
      blueness of the 3 x 3 neighbourhood (CHROMA_*): a mixed pixel on a
      shadow's edge is corrected by the part of it that is shaded. Beside a
      roof (STRICT) this rule holds whatever the core.
    - Where only a loose shadow may fall (firm 0) the same fraction counts
      as far as the neighbourhood is clearly blue (BLUE_*) and sunlit ground
      of the same kind shows through nearby (LIT_*): a wide branch's shadow
      is corrected by what it took, a half-metre one by about half of it, a
      surface that is dark all over not at all.
    Nothing is relit to more than `cap` times the sunlit level."""
    rgb = np.asarray(rgb, dtype=np.float32)
    take = 1.0 - 1.0 / np.maximum(np.asarray(gain, dtype=np.float32), 1.0001)  # what full shade removes, per channel
    lum = luminance(rgb)
    block = np.maximum(luminance(lit), 1.0)
    shift = (np.log(np.maximum(rgb[..., 2], LOG_FLOOR) / np.maximum(rgb[..., 0], LOG_FLOOR))
             - np.log(np.maximum(lit[..., 2], LOG_FLOOR) / np.maximum(lit[..., 0], LOG_FLOOR)))
    ratio = np.exp(np.maximum(shift, 0.0))
    # a pixel that is (1 - alpha) sunlit and alpha shaded has blue / red = ratio times the sunlit one: solved for alpha
    blueness = np.clip((ratio - 1.0) / np.maximum(ratio * take[..., 0] - take[..., 2], 1e-3), 0.0, 1.0)
    which = kind & 3
    reference = block.copy()
    belief = np.zeros(lum.shape, dtype=np.float32)
    near_px = max(1, int(round(LOCAL_RADIUS_M / pixel_m)))
    wide_px = max(1, int(round(LIT_RADIUS_M / pixel_m)))
    for k in (PAVED, VEGETATION):
        of_kind = which == k
        if not of_kind.any():
            continue
        # the sunlit ground beside the pixel: of its kind, not blue, about as light as the block's
        beside = of_kind & (blueness < LOCAL_BLUE) & (lum > LOCAL_BAND[0] * block) & (lum < LOCAL_BAND[1] * block)
        n = _box_sum(beside, near_px)
        near = _box_sum(lum * beside, near_px) / np.maximum(n, 1.0)
        weight = n / (n + LOCAL_HALF_PX)
        reference = np.where(of_kind, weight * near + (1.0 - weight) * block, reference)
        n = _box_sum(of_kind, wide_px)
        share = _box_sum(of_kind & (lum > block * (1.0 - LIT_DARKNESS * take[..., 1])), wide_px) / np.maximum(n, 1.0)
        belief = np.where(of_kind, np.clip(share / LIT_SHARE_FULL, 0.0, 1.0), belief)
    dark = np.clip(((1.0 - lum / reference) / take[..., 1] - DARK_DEAD) / (1.0 - DARK_DEAD), 0.0, 1.0)
    mean = _box_mean(blueness, 1)
    most, least = _neighbour_max(blueness), _neighbour_min(blueness)
    edge_lo, edge_hi = CHROMA_EDGE
    high = mean + CHROMA_SLACK + np.clip((most - edge_lo) / (edge_hi - edge_lo), 0.0, 1.0) * np.maximum(most - mean, 0.0)
    low = mean - CHROMA_SLACK - np.clip((1.0 - edge_lo - least) / (edge_hi - edge_lo), 0.0, 1.0) * np.maximum(mean - least, 0.0)
    # within the cast outline of a solid shadow a dark pixel is a shaded one, however little blue it shows;
    # outside it, and wherever only a loose shadow may fall, shade must show some blue in the neighbourhood
    within = np.clip(core / CORE_EDGE, 0.0, 1.0)
    high += within * (1.0 - high)
    rim = np.clip(np.minimum(np.maximum(dark, low), high), 0.0, 1.0)
    # how blue the neighbourhood must be: any blue where the geometry says shade, clearly blue where it only
    # says maybe (a grey thing on a lawn is bluer than the lawn, and dark)
    floor = BLUE_FLOOR * (1.0 - firm)
    rim *= within + (1.0 - within) * np.clip((mean - floor) / BLUE_RISE, 0.0, 1.0)
    calm = _box_mean(blueness, 2)  # over 5 x 5 pixels: a pixel's own blueness is noisy, and shade has no fine grain
    inside = np.clip(np.maximum(calm, (dark - CORE_DARK_NONE) / (CORE_DARK_FULL - CORE_DARK_NONE)), 0.0, 1.0)
    core = np.clip((core - CORE_EDGE) / (1.0 - CORE_EDGE), 0.0, 1.0)
    belief = np.maximum(belief, firm)
    core = np.where(kind >= STRICT, 0.0, core)
    alpha = core * inside + (1.0 - core) * zone * belief * rim
    if dark_only is not None:
        alpha = np.where(dark_only, zone * dark, alpha)
    # no pixel is relit beyond `cap` times the sunlit level of its kind of ground (or of its own roof)
    held = lum
    if cap_px > 0:  # the mean over the shaded pixels around (by their fraction): not across a shadow's edge
        among = _box_sum(alpha, int(cap_px))
        held = np.where(among > 1e-3, _box_sum(lum * alpha, int(cap_px)) / np.maximum(among, 1e-3), lum)
    alpha = np.minimum(alpha, np.clip((1.0 - held / (cap * block)) / take[..., 1], 0.0, 1.0))
    alpha[which == 0] = 0.0
    return alpha.astype(np.float32)


def _knee(px: np.ndarray, before: np.ndarray, white: float) -> None:
    """Bend relit pixels toward the photo's white, in place: a pixel whose
    largest channel has passed KNEE_START x white comes back to
    start + (white - start) x (1 - exp(-excess / (white - start))), all its
    channels by one factor (its hue stays). It never passes `white`, and no
    pixel ends darker than it was (`before`, the pixels as handed in): what
    the photo itself shows brighter than its white is left as it is."""
    start = KNEE_START * white
    span = max(white - start, 1e-3)
    top = px.max(axis=2)
    over = top > np.maximum(start, before.max(axis=2))  # relit beyond the knee's start (and beyond what it was)
    if not over.any():
        return
    t = top[over]
    bent = (start + span * (1.0 - np.exp(-(t - start) / span))) / t
    px[over] = np.maximum(px[over] * bent[:, None], before[over])


def _toward(px: np.ndarray, relit: np.ndarray, own: np.ndarray) -> np.ndarray:
    """What to divide `px` by so that it is relit as `relit` says in
    luminance, with a hue that has moved from the pixel's toward that of
    `own` (the roof's colour in the sun) by as much of the way as its
    luminance has gone toward `own`'s: float32 (h, w, 3), all three arrays
    (h, w, 3).

    The gain of each channel is the ground's: how much bluer full shade is
    there. Shade is not equally blue everywhere. A roof under the open sky is
    bluer in the shade than a yard between walls, and its relit shadow kept
    a blue tint; before a sunlit wall, or where the JPEG has smeared colour
    across a branch's thin shadow, shade is less blue and came out yellow.
    A roof that has a colour of its own in the sun needs no such guess: a
    pixel lifted all the way to that colour's luminance takes its hue, one
    lifted half-way goes half-way, one left alone keeps its own. (A chimney
    or a skylight in the shadow is lifted with the roof and takes part of
    its hue with it.)"""
    def shares(a):
        return a / np.maximum(luminance(a), 1.0)[..., None]

    before, after, goal = luminance(px), luminance(relit), luminance(own)
    way = np.clip((after - before) / np.maximum(goal - before, 1.0), 0.0, 1.0)[..., None]
    held = shares(px) * (1.0 - way) + shares(own) * way
    held *= (after / np.maximum(luminance(held), 1e-3))[..., None]  # the luminance stays the relit one
    return (np.maximum(px, 0.5) / np.maximum(held, 0.5)).astype(np.float32)


def relight(rgb: np.ndarray, grid, model: ShadowModel, *, strength: float = 1.0, block_px: int = 2048,
            log=None) -> tuple[np.ndarray, np.ndarray]:
    """The photo with its shadows lifted: (rgb, mask).

    rgb     uint8 (grid.height, grid.width, 3) on the photogrid.MosaicGrid
            `grid` (the whole area or any window of it)
    model   build_model() for the lattice the photo lies on
    strength  1 removes the shade measured; less leaves part of it

    Returns a new uint8 array of the same shape, and the mask: uint8
    (height, width), 0 where a pixel was left as it is, 255 where it was
    relit as full shade (shade_fraction times strength). A pixel that the
    shade darkened to the fraction f of its light (per channel: f = 1 -
    alpha * (1 - 1 / gain)) is divided by f, so a pixel that is half in a
    shadow's edge gets exactly the half it lost. With a model built with
    relight_roofs, roofs in a shadow cast on them are relit by the same
    rule, on their own (build_model). What relighting carries past the
    photo's own white is bent back under it (_knee). Works block by block (with
    a margin as wide as the pixel rule looks, so that blocks leave no seam);
    about 1.5 s per 2,048 px block."""
    say = log or (lambda *_: None)
    rgb = np.asarray(rgb)
    if rgb.shape != (grid.height, grid.width, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"expected a uint8 ({grid.height}, {grid.width}, 3) photo on its grid, got {rgb.dtype} {rgb.shape}")
    out = rgb.copy()
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    fine_shape, field_shape = model.kind.shape, model.fields.shape[:2]
    pixel_m = grid.pixel_m
    roofs = model.roof_core is not None and model.fields.shape[2] > FIELD_ROOF
    on_roofs = model.roof_sun > 0 if roofs else None
    roof_solid = roof_zone = None
    if roofs:
        # a roof's shadows: the solid ones and their outlines (as ShadowModel.core holds the ground's), and
        # where shade is taken to be at all: every cell in or along a shadow, solid or looser, and, on a roof
        # judged by its own colour, fading out over a cell and a half beyond them (there the photo decides
        # everything, and a tree's shadow is good to a metre at best: an edge between relit and unrelit
        # shade along the lattice's cells shows)
        roof_solid = np.where(model.roof_core > ROOF_MAYBE, model.roof_core, 0).astype(np.uint8)
        marked = model.roof_core > 0
        beyond = _box_mean(_dilate(marked, 1) & on_roofs, 1)
        roof_zone = np.round(np.where(model.roof_lit.any(axis=2), np.maximum(beyond, marked), marked) * 255.0).astype(np.uint8)
        del marked, beyond
    bands = FIELD_BANDS if roofs else FIELD_ROOF
    for win, keep in grid.blocks(block_px, margin=int(round(LIT_RADIUS_M / pixel_m)) + 2):  # as far as the rule looks
        x, y = _lattice_coords(win, model.origin, model.res)
        fine = _Sampler(x, y, fine_shape)
        kind = fine.nearest(model.kind)
        roof = fine.nearest(model.roof_core) > 0 if roofs else None
        if not kind.any() and (roof is None or not roof.any()):
            continue
        zone = fine.bilinear(model.zone) * np.float32(1.0 / 255.0)
        core = fine.bilinear(model.core) * np.float32(1.0 / 255.0)
        firm = fine.bilinear(model.firm) * np.float32(1.0 / 255.0)
        if roof is not None and roof.any():
            # the roof's rasters, between roof cells only: a shadow ends softly on the roof it lies on, and
            # at the roof's own edge it ends where the roof does
            among = np.maximum(fine.bilinear(on_roofs), np.float32(1e-3))
            roof = (fine.nearest(on_roofs),
                    np.maximum(roof, np.clip(fine.bilinear(roof_zone) / (among * np.float32(255.0)), 0.0, 1.0)),
                    fine.bilinear(roof_solid) / (among * np.float32(255.0)),
                    _gain_share(np.clip((fine.bilinear(model.roof_sun) / among - 1.0) * np.float32(0.01), 0.0,
                                        ROOF_SUN_MAX)),
                    fine.nearest(model.roof_lit),
                    None if model.roof_gain is None else fine.nearest(model.roof_gain))
        else:
            roof = None
        # the smooth fields change little over a metre: read them at every fourth pixel and interpolate
        thin = (slice(FIELD_PX // 2, None, FIELD_PX), slice(FIELD_PX // 2, None, FIELD_PX))
        coarse = _Sampler(x[thin], y[thin], field_shape, FIELD_STEP).bilinear(model.fields[..., :bands])
        del fine, x, y
        before = rgb[win.slices_in(grid)]
        px = before.astype(np.float32)
        fields = np.empty(kind.shape + (bands,), dtype=np.float32)
        for band in range(bands):
            fields[..., band] = _upsample(coarse[..., band], kind.shape, FIELD_PX)
        np.exp(fields, out=fields)
        del coarse
        paved = ((kind & 3) == PAVED)[..., None]
        gain = np.where(paved, fields[..., 0:3], fields[..., 3:6])
        lit = np.where(paved, fields[..., 6:9], fields[..., 9:12])
        alpha = shade_fraction(px, kind, core, zone, firm, gain, lit, pixel_m) * np.float32(strength)
        scale = 1.0 - alpha[..., None] * (1.0 - 1.0 / gain)
        del gain, lit, core, zone, firm
        if roof is not None:
            # a roof in a shadow cast on it: the same rule, on the roof's pixels alone, with the roof's gain
            # by its slope and (where it has one) the roof's own colour in the sun to be judged by
            member, zone, core, share, own, deeper = roof
            known = own.any(axis=2)
            # on a roof the geometry is taken at its word wherever shade is taken to be (`zone`, above): in a
            # looser shadow too, which exists only on roofs judged by their own colour. Outside a solid
            # shadow's outline (core 0) the photo then decides as on a shadow's rim, by darkness held near
            # blueness: a dark pixel alone is no shade there
            firm = zone
            lit = np.where(known[..., None], own.astype(np.float32), fields[..., 6:9])
            # the paving's gain, by the roof's own measure of its shade where it has one, by the slope's share
            times = share if deeper is None else share * np.where(deeper > 0, deeper * np.float32(1.0 / ROOF_GAIN_UNIT), 1.0)
            gain = 1.0 + (fields[..., FIELD_ROOF:FIELD_ROOF + 3] - 1.0) * times[..., None]
            del times
            # (a roof without a colour of its own: by its darkness against sunlit paving, and no further than that)
            part = shade_fraction(px, np.where(member, PAVED, 0).astype(np.uint8), core, zone, firm, gain, lit, pixel_m,
                                  cap=np.where(known, 1.0, ROOF_UNKNOWN_CAP).astype(np.float32), cap_px=ROOF_CAP_PX,
                                  dark_only=~known)
            # a pixel as light as its own roof in the sun is in the sun, however blue its neighbours: the
            # fraction counts in full only from ROOF_DARK_FULL of the way to shade
            take = 1.0 - 1.0 / np.maximum(gain[..., 1], 1.0001)
            way = (1.0 - luminance(px) / np.maximum(luminance(lit), 1.0)) / take
            part = np.where(known, np.minimum(part, np.clip(way / ROOF_DARK_FULL, 0.0, 1.0)), part)
            del take, way
            part *= np.float32(strength)
            lifted = 1.0 - part[..., None] * (1.0 - 1.0 / np.maximum(gain, 1.0001))
            if known.any():
                lifted = np.where(known[..., None], _toward(px, px / lifted, lit), lifted)
            scale = np.where(member[..., None], lifted, scale)
            alpha = np.where(member, part * np.minimum(share, 1.0), alpha)  # the mask: nothing where the slope gets no gain
            del member, core, share, own, deeper, known, lit, gain, firm, zone, part, roof, lifted
        del fields
        px /= scale
        del scale
        if model.white is not None:
            _knee(px, before, float(model.white))
        inner = keep.slices_in(win)
        out[keep.slices_in(grid)] = np.clip(np.rint(px[inner]), 0, 255).astype(np.uint8)
        mask[keep.slices_in(grid)] = np.rint(alpha[inner] * 255.0).astype(np.uint8)
    say(f"    relit {float(np.mean(mask > 0)):.1%} of the pixels, {float(np.mean(mask > 127)):.1%} by more than half")
    return out, mask


# ---------------------------------------------------------------- measures


def _spread(values) -> dict:
    """Median and spread of a sample of ratios."""
    q = np.percentile(values, [10, 25, 50, 75, 90])
    return {"p10": round(float(q[0]), 3), "p25": round(float(q[1]), 3), "median": round(float(q[2]), 3),
            "p75": round(float(q[3]), 3), "p90": round(float(q[4]), 3)}


def measure_edges(model: ShadowModel, lum_before: np.ndarray, lum_after: np.ndarray | None = None, *,
                  valid: np.ndarray | None = None, reach_cells: int = 8) -> dict:
    """How even the ground is across the solid shadows' outlines, before and
    after: the measure of whether relighting worked.

    lum_before, lum_after  the photo's luminance on the model's lattice
                           (mosaic_to_lidar of the photo, then luminance()),
                           as handed in and as returned by relight()
    valid                  bool: the cells to measure on, when the photo is
                           a window of the area the model was built for

    Per kind of ground ("paved", "vegetation"), on open ground away from
    roofs and seams:
    - "ratio": sunlit over shaded luminance, rim against rim (cells 1 to 3 m
      outside a solid shadow's outline against cells 1 to 3 m inside it, the
      same kind of ground, in 16 m windows): the median over the windows and
      their spread. 1 is even. "within_10pct" is the share of windows
      between 0.9 and 1.1.
    - "edge_metre_over_rim": the last metre on either side of the outline
      against the rim 1 to 3 m beyond it on the same side, window by window
      ("inside": the shaded metre over the shaded rim; "outside": the sunlit
      metre over the sunlit rim). Before, the cast outline's own error shows
      (lit ground just inside it, shade just outside); after, 1 is clean, a
      bright or a dark fringe is not.
    - "profile": the median luminance at each distance from the cast outline
      (metres, negative inside the shadow) over the median far outside it.
      The rings hold different ground (walks and drives hug the buildings,
      roads lie further out), so a few per cent between rings is the
      ground's, not the light's.
    The windows are the ones the rim gain was measured on, so the median
    ratio after says little by itself; its spread says how well one gain
    field fits every edge."""
    which = (("before", lum_before),) + ((("after", lum_after),) if lum_after is not None else ())
    logs = {name: np.log(np.maximum(np.asarray(lum, dtype=np.float32), LOG_FLOOR)) for name, lum in which}
    measurable = model.open & model.sure
    if valid is not None:
        measurable = measurable & np.asarray(valid, dtype=bool)
    rim_in, rim_out = _rims(model.shade, model.loose)
    # rings of cells by distance from the outline: inside by erosion, outside by dilation (and clear of other shade)
    rings, inner, outer = [], model.shade, model.shade
    clear = ~_dilate(model.loose & ~model.shade, 2)
    for d in range(1, reach_cells + 1):
        smaller = _erode(inner, 1)
        rings.append((-(d - 0.5) * model.res, inner & ~smaller))
        inner = smaller
    for d in range(1, reach_cells + 1):
        larger = _dilate(outer, 1)
        rings.append(((d - 0.5) * model.res, larger & ~outer & clear & ~model.loose))
        outer = larger
    rings.sort(key=lambda ring: ring[0])
    out = {}
    for k in (PAVED, VEGETATION):
        base = measurable & (model.kind == k)
        m_in, m_out = (rim_in & base).astype(np.float32), (rim_out & base).astype(np.float32)
        n_in, n_out = _pair_sums(m_in), _pair_sums(m_out)
        ok = (n_in >= RIM_MIN_CELLS) & (n_out >= RIM_MIN_CELLS)
        entry = {"windows": int(ok.sum())}
        if int(ok.sum()) >= 20:
            for name, log_l in logs.items():
                lam = _pair_sums(log_l * m_out)[ok] / n_out[ok] - _pair_sums(log_l * m_in)[ok] / n_in[ok]
                ratio = np.exp(lam)
                entry[f"ratio_{name}"] = dict(_spread(ratio), within_10pct=round(float(np.mean(np.abs(ratio - 1.0) <= 0.1)), 3))
            # the last metre on either side of the outline against the 1 to 3 m beyond it, window by window
            near_in = (model.shade & ~_erode(model.shade, 2) & base).astype(np.float32)
            near_out = (_dilate(model.shade, 2) & ~model.shade & ~_dilate(model.loose & ~model.shade, 2) & base
                        ).astype(np.float32)
            c_in, c_out = _pair_sums(near_in), _pair_sums(near_out)
            for name, log_l in logs.items():
                step = {}
                for side, near, c_near, far, c_far in (("inside", near_in, c_in, m_in, n_in),
                                                       ("outside", near_out, c_out, m_out, n_out)):
                    both = ok & (c_near >= RIM_MIN_CELLS)
                    if int(both.sum()) >= 20:
                        diff = _pair_sums(log_l * near)[both] / c_near[both] - _pair_sums(log_l * far)[both] / c_far[both]
                        step[side] = _spread(np.exp(diff))
                entry[f"edge_metre_over_rim_{name}"] = step
            profile = {"distance_m": [round(d, 2) for d, _ in rings]}
            cells_at = [np.nonzero(ring & base) for _, ring in rings]
            for name, log_l in logs.items():
                levels = [_median(log_l[rc]) if rc[0].size >= 200 else float("nan") for rc in cells_at]
                far = np.nanmedian(levels[-3:])
                profile[name] = [round(float(math.exp(v - far)), 3) if np.isfinite(v) else None for v in levels]
            entry["profile"] = profile
        out[KIND_NAMES[k]] = entry
    return out


# ---------------------------------------------------------------- the whole photo


class ShadowResult(NamedTuple):
    """What correct() returns."""

    rgb: np.ndarray  # uint8 (height, width, 3): the photo relit
    mask: np.ndarray  # uint8 (height, width): 0 untouched ... 255 relit as full shade
    report: dict  # suns, strips, gains, edge measures, seconds: JSON-ready
    model: ShadowModel  # the casts and fields behind it (pass it back to relight another photo of the area)


def _photo_ok(cells: np.ndarray, fill) -> np.ndarray:
    """Where the photo exists, on the lattice: False outside the grid (NaN)
    and where a patch of at least 5 x 5 cells is exactly the grid's fill
    colour (a tile that was never fetched)."""
    there = np.isfinite(cells[..., 0])
    blank = there & np.all(np.abs(cells - np.asarray(fill, dtype=np.float32)) < 0.5, axis=-1)
    return there & ~_dilate(_erode(blank, 2), 3)


def flight_date(cfg: dict):
    """The date the area's photo was flown, "YYYY-MM-DD", from the config
    ("shadows": {"flight_date": ...}) or from the imagery's entry in
    data/raw/MANIFEST.json; None if neither has it."""
    import json

    from . import imagery, sources

    own = (cfg.get("shadows") or {}).get("flight_date") if isinstance(cfg.get("shadows"), dict) else None
    if own:
        return str(own)
    try:
        manifest = json.loads((sources.RAW / "MANIFEST.json").read_text())
        return manifest[imagery.manifest_key(cfg)].get("flight_date")
    except (OSError, KeyError, ValueError):
        return None


def correct(rgb: np.ndarray, grid, cfg: dict, *, suns=None, lean: float | None = None, strength: float | None = None,
            model: ShadowModel | None = None, measure: bool = True, leave: np.ndarray | None = None,
            roofs: np.ndarray | None = None, strips: np.ndarray | None = None, relight_roofs: bool = False,
            ndvi: np.ndarray | None = None, made_up: np.ndarray | None = None, log=print) -> ShadowResult:
    """The area's photo evenly lit: what the scene build calls.

    rgb    uint8 (grid.height, grid.width, 3): the photo on its
           photogrid.MosaicGrid, as fetched or after the true-ortho step.
           The whole area, or a window (then pass `suns` or `model`: a
           window is too small to find the sun in)
    cfg    the area's config. Its optional "shadows" dict gives defaults:
             "lean"         see below (default 0.45)
             "sun"          [[azimuth, elevation], ...], one per strip, to
                            skip the search
             "flight_date"  "YYYY-MM-DD", if the imagery manifest lacks it
             "strength"     0..1, how much of the shade to remove (default 1)
    suns   the same as "sun", or a list of Sun
    lean   metres a roof's picture may lie beside its roof per metre of
           height: 0.45 for Media's photo as fetched, 0 after the true-ortho
           step (build_model)
    model  a ShadowModel from an earlier call for the same area: skips the
           casting and measuring, so that a corrected variant of the photo
           or a window of it is relit with the same light
    leave  a boolean raster on the LiDAR lattice (lidar.load_layers): ground
           never to be relit, besides the land cover's water. Water the land
           cover does not know is dark and bluish like shade: it calls Glen
           Providence Park's pond low vegetation, and the pond was relit to
           a muddy grey with stepped edges (found when the scene build was
           wired, Nov. 24; the scene build passes the patches the LiDAR got
           no return from). Ignored when a `model` is given: a model already
           holds what it leaves alone
    roofs  an integer raster on the LiDAR lattice: the plans of the scene's
           buildings (int32, the number of its building in every cell
           whose centre lies in a plan, 0 elsewhere). The scene's roofs
           are then this step's roofs: see build_model. Ignored with `model`.
           NEVER call this step without it for a scene that draws its roofs
           from plans (building_shapes: roofs): what the LiDAR's roof rule
           misses of a plan (its eaves, rough and low roof parts: 254,494
           of Media's 2,161,391 plan cells) is then shaded ground to this
           step, and since dense canopy no longer pads small pieces (RP-02)
           more of it is relit than ever: 22,270 m2 of Media's plans on
           1,484 buildings lifted by over 30 %, none with the plans (the
           diff review, R-shadows-06)
    strips an integer raster on the LiDAR lattice: the flight strip that
           photographed each cell, as another step found it
           (trueortho.strip_raster of the lean model): one strip map for
           every step, and no strip decided by a neighbourhood's shadows
           (match_strips). Ignored with `model`
    relight_roofs  also lift the shadows that fall on roofs (build_model).
           Only for a photo that has been through the true-ortho step
           (lean 0): on the photo as fetched a roof's picture lies beside
           its roof, and a ValueError says so. Ignored with `model`. Hand
           the plans over with it: without `roofs` every piece of the
           LiDAR's roof mask is a roof to relight, smooth crowns among them
    ndvi   the photo's NDVI on the LiDAR lattice (float, NaN where unknown:
           pixelmedia.ndvi.for_area(cfg).ndvi), with `roofs`: low LiDAR
           roofs that the scene does not draw and that show no vegetation
           (sheds, porch roofs, vans) are relit as the ground beside them;
           hedges and crowns stay as they are (build_model, UNDRAWN_*).
           And ground that shows no vegetation in the band is judged as
           paving whatever the land cover calls it (a car park, a yard, a
           railway's bed), and a tree's shade on it is believed by its
           darkness (build_model, BARE_*). Ground that shows vegetation
           is judged as before (within 6 m of such ground its pixels
           can come out a little different: BARE_NDVI). Ignored with
           `model`, and without `roofs`
    made_up  bool on the LiDAR lattice, with `ndvi` and `roofs`: the cells
           whose ground the true-ortho step made up (any of the cell's
           pixels that the step filled where a roof leaned). The band is
           not true-ortho corrected and shows the roof there; with this
           raster the rule for ground without vegetation comes up to
           every wall (build_model). Ignored with `model`

    Reads the area's LiDAR grids (lidar.load_layers) and land cover
    (landcover.class_grid_local), finds the sun of each strip (find_suns,
    with the flight date when known), builds the model and relights. For
    Media's 11,264 px mosaic: 2 to 3 minutes on a quiet machine (5 on a busy
    one), of which the sun search is 25 to 40 s, and 3.3 to 4.2 GB at its
    peak, from run to run.

    Returns ShadowResult(rgb, mask, report, model). report["edges"] is
    measure_edges before and after; report["suns"] has, per strip, what the
    shadows said, the sun used, and the time of day it stands for."""
    import time

    from . import landcover, lidar, photogrid

    say = log or (lambda *_: None)
    started = time.time()
    options = cfg.get("shadows") if isinstance(cfg.get("shadows"), dict) else {}
    lean = float(options.get("lean", 0.45) if lean is None else lean)
    strength = float(options.get("strength", 1.0) if strength is None else strength)
    seconds = {}
    cells = None
    if model is None:
        layers = lidar.load_layers(cfg, ("dsm", "ground", "low"))
        origin, res = layers["origin"], layers["res"]
        for name, raster in (("roofs", roofs), ("strips", strips), ("ndvi", ndvi), ("made_up", made_up)):
            if raster is not None and np.shape(raster) != layers["dsm"].shape:
                raise ValueError(f"{name} is {np.shape(raster)}, the LiDAR grid {layers['dsm'].shape}")
        if relight_roofs and lean > 0:
            raise ValueError(f"relight_roofs needs a photo whose roofs lie on their roofs (lean 0), not lean {lean}")
        drawn = None  # with roofs to relight and no plans, the roof rule's own roofs get the roof-top surface too
        if roofs is not None:
            drawn = np.asarray(roofs)
        elif relight_roofs:
            drawn = np.zeros(layers["dsm"].shape, dtype=bool)
        surf = surfaces(layers["dsm"], layers["ground"], layers["low"], res, drawn=drawn)
        del drawn
        del layers
        rows, cols = surf.ground.shape
        cells = photogrid.mosaic_to_lidar(rgb, grid, origin, (rows, cols), method="bilinear", res=res)
        photo_ok = _photo_ok(cells, grid.fill)
        np.nan_to_num(cells, copy=False, nan=0.0)
        bounds = (origin[0], origin[1] - rows * res, origin[0] + cols * res, origin[1])
        coarse = max(1, int(round(1.0 / res)))  # the land cover is a 1 m raster
        codes = landcover.class_grid_local(cfg, res * coarse, bounds)
        codes = np.repeat(np.repeat(codes, coarse, axis=0), coarse, axis=1)[:rows, :cols]
        kinds, pure = ground_kinds(codes)
        del codes
        if leave is not None:
            leave = np.asarray(leave, dtype=bool)
            if leave.shape != kinds.shape:
                raise ValueError(f"leave is {leave.shape}, the LiDAR grid {kinds.shape}")
            kinds[leave] = LEAVE
            pure &= ~leave
        seconds["read"] = round(time.time() - started, 1)
        day = flight_date(cfg)
        lonlat = (grid.frame.lon0, grid.frame.lat0)
        given = suns if suns is not None else options.get("sun")
        mark = time.time()
        if given is not None:
            suns = []
            for item in given:
                az, el = (item.azimuth, item.elevation) if hasattr(item, "azimuth") else (float(item[0]), float(item[1]))
                when = sun_time(day, lonlat[0], lonlat[1], az) if day else None
                suns.append(Sun(float(az), float(el), when, getattr(item, "fit", None)))
            say(f"  shadows: sun given for {len(suns)} strip(s)")
        else:
            say("  shadows: finding the sun" + (f" of {day}" if day else ""))
            suns, _ = find_suns(luminance(cells), open_ground(surf, photo_ok), surf, res, day=day, lonlat=lonlat, log=log)
        seconds["sun"] = round(time.time() - mark, 1)
        mark = time.time()
        say(f"  shadows: casting and measuring the light ({len(suns)} strip(s), lean {lean})")
        # the photo's own white, on its pixels (every fourth, as the scene build measures it for the tone step)
        sample = np.asarray(rgb)[::4, ::4]
        there = np.any(sample != np.asarray(grid.fill, dtype=sample.dtype), axis=2)
        white = float(np.percentile(sample.max(axis=2)[there], WHITE_PERCENTILE)) if there.any() else None
        del sample, there
        model = build_model(cells, photo_ok, surf, kinds, suns, res, origin, pure=pure, lean=lean, roofs=roofs,
                            strips=strips, relight_roofs=relight_roofs, white=white, ndvi=ndvi, made_up=made_up,
                            log=log)
        del surf, kinds, pure, photo_ok
        seconds["model"] = round(time.time() - mark, 1)
    mark = time.time()
    out, mask = relight(rgb, grid, model, strength=strength, log=log)
    seconds["relight"] = round(time.time() - mark, 1)
    report = dict(model.report)
    day = flight_date(cfg)
    lonlat = (grid.frame.lon0, grid.frame.lat0)
    report["suns"] = []
    for sun in model.suns:
        entry = {"azimuth": round(float(sun.azimuth), 3), "elevation": round(float(sun.elevation), 3)}
        if sun.fit is not None:
            entry["from_shadows"] = {"azimuth": round(sun.fit.azimuth, 3), "elevation": round(sun.fit.elevation, 3),
                                     "score": round(sun.fit.score, 3), "cells": int(sun.fit.cells)}
        when = sun.when or (sun_time(day, lonlat[0], lonlat[1], sun.azimuth) if day else None)
        if when is not None:
            computed = sun_position(when, lonlat[0], lonlat[1])
            entry["time_utc"] = when.strftime("%Y-%m-%dT%H:%M:%SZ")
            entry["computed_elevation_at_that_time"] = round(computed[1], 3)
            if sun.fit is not None:
                entry["shadows_minus_computed_elevation"] = round(sun.fit.elevation - computed[1], 3)
        report["suns"].append(entry)
    report["flight_date"] = day
    report["lean"] = lean
    report["strength"] = strength
    report["relit_share_of_pixels"] = round(float(np.mean(mask > 0)), 4)
    report["relit_by_more_than_half_share"] = round(float(np.mean(mask > 127)), 4)
    if measure:
        mark = time.time()
        shape = model.kind.shape
        if cells is None:
            cells = photogrid.mosaic_to_lidar(rgb, grid, model.origin, shape, method="bilinear", res=model.res)
            np.nan_to_num(cells, copy=False, nan=0.0)
        before = luminance(cells)
        del cells
        after = photogrid.mosaic_to_lidar(out, grid, model.origin, shape, method="bilinear", res=model.res)
        there = np.isfinite(after[..., 0])
        np.nan_to_num(after, copy=False, nan=0.0)
        report["edges"] = measure_edges(model, before, luminance(after), valid=there)
        del before, after, there
        seconds["measure"] = round(time.time() - mark, 1)
    seconds["total"] = round(time.time() - started, 1)
    report["seconds"] = seconds
    return ShadowResult(out, mask, report, model)
