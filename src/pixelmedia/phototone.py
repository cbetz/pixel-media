"""The aerial photo's tone: from a dark, bluish winter photo to a neutral
daylight one, with parameters measured on the image itself.

Media's photo (PEMA, January 24, 2021, sun 30 degrees up) is dark and blue:
median RGB 69 / 74 / 76. The blue is not in the materials. Every land-cover
class has it, in the sun and in the shade alike, and it shrinks with
brightness: pixels of luminance 30 have 21 levels more blue than red,
pixels of 120 have 5, white roofs have none (roofs facing the sun at
luminance 52 to 60: +20; pavement in building shadow at the same
luminance: +24). That is a per-channel offset (haze, and how the photo was
processed), a little skylight in the shadows on top, and a slight green
cast through the middle tones. One gain per channel cannot remove it; a
curve per channel can.

What this module does, in order:

1. measure(rgb, classes): histograms of the image through the land cover
   (pixelmedia.landcover codes on the photo's own pixel grid).
2. fit(measured): three lookup tables, one per channel, from two things.
   The neutral locus: roofs, pavement and roads are grey materials, so at
   every brightness the median color of those classes is taken to be grey
   (above the brightness of sunlit asphalt: of roofs alone, because
   brighter pavement is concrete, which is warm), and each channel gets
   the curve that makes it so. The exposure: the level of sunlit road
   pavement (the upper mode of the road class's brightness, so the answer
   is the same whether half the streets are in shade or the shadows have
   been lifted before) goes to a target mid-grey, the darkest pixels to a
   low floor, the brightest roofs to just under white, with a smooth
   monotone curve between (nothing clips).
3. apply(rgb, params): the tables, then an optional saturation factor.

Everything is per pixel: a window of the photo gets the values the whole
photo would get, bit for bit, so there are no seams between blocks, and the
whole-area mosaic (380 MB) is processed in place, a few rows at a time.

tone_photo(cfg, rgb, grid) ties it together for the scene build: config key
"photo_tone" (off unless set; see TONE_DEFAULTS for the keys). For a scene
built in render tiles, measure once (tone_params on the whole area) and
hand the result to every tile's tone_photo.

The curves do not even out the photo: one curve for the whole area keeps
whatever differs from place to place. Media's photo is two flight strips,
and the east one is a seventh brighter than the west one on pavement,
roofs and lawns (sunlit asphalt 141 against 123 after the shadow step),
though no brighter on the whitest roofs (230 and 232). balance_strips, run
before the curves are measured, takes that out with one gain per strip and
channel: each strip's sunlit road level (the upper mode again) is brought
to one level, the gain runs out toward the white level the strips share
(read once for a pixel, from its brightest channel, so that it keeps its
hue), and one strip's curve turns into the next's over 80 m at the seam.
What is
left is what differs inside a strip (sunlit asphalt per 100 m still spans
1.36 from the 10th to the 90th percentile, most of it the streets'
own surfaces) and the ground within some 40 m of the seam, where the strip
map can be on the wrong side.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import landcover

# Rec. 601 luma of the stored 8-bit values, the definition the imagery
# audit uses (output/<area>/audit/imagery_tone.json)
LUMA = (0.299, 0.587, 0.114)

# Land-cover classes taken as grey materials. Up to the brightness of sunlit
# asphalt: roofs, pavement and roads together. Above it: roofs alone (white
# and grey membranes), because brighter pavement is concrete, which is warm;
# taking it for grey turned Media's white roofs lavender (+5 blue at 160).
# The class whose sunlit level sets the exposure is the roads: asphalt has
# one clear sunlit mode, "other impervious" mixes drives, courts and patios.
NEUTRAL_CLASSES = (landcover.STRUCTURES, landcover.OTHER_IMPERVIOUS, landcover.ROADS)
BRIGHT_NEUTRAL_CLASSES = (landcover.STRUCTURES,)
ANCHOR_CLASSES = (landcover.ROADS,)

TONE_DEFAULTS = {
    # Output level of sunlit road pavement (0..255, all three channels): a
    # neutral grey a little over the middle of the scale. 138 is the
    # brightest level Media's asphalt can take without squeezing the roofs
    # above it: from there to the white point the curve's slope is 1.05
    # ((245 - 138) / (232 - 130)); at 150 it would be 0.93, at 160 (the
    # median brightness of Philadelphia's roofs in the committed scenes)
    # 0.83
    "pavement": 138.0,
    # Output level of the darkest 0.1 % of the photo: where they are in
    # Media's photo as fetched (24); only their blue goes
    "black": 22.0,
    # Output level of the brightest 0.01 % (the largest of the three
    # channels): under 255, so white roofs keep their detail
    "white": 245.0,
    # Exponent of the curve below the pavement level: 1 is a straight line,
    # less than 1 lifts the shadows. Judged by eye on renders: at 0.8 a
    # yard in a house's shadow stays near black, at 0.65 shaded streets go
    # flat; with 0.7 a pixel halfway between black and pavement gains 13
    # levels and the photo's median brightness goes from 73 to 89
    "shadow_gamma": 0.7,
    # Chroma factor applied after the curves (1 = none)
    "saturation": 1.0,
    # Every `step`-th pixel in both directions is measured
    "step": 4,
}

# The measured levels a config may fix instead of measuring them
OVERRIDABLE = ("pavement_level", "black_level", "white_level")
# Percentiles that stand for "the darkest" and "the brightest" of the photo.
# On Media's photo the 99.99th is 232 and only 6 of 5.2 million sampled
# values are 255: the photo has headroom, and the curve keeps it.
BLACK_PERCENTILE = 0.1
WHITE_PERCENTILE = 99.99

_ROWS_PER_PASS = 512  # apply(): rows per pass (a few tens of MB of float32 for an 11,264 px mosaic)

# balance_strips. The width over which one strip's gain turns into its
# neighbour's at a seam. The strip map knows the seam only as well as its
# anchors lie: it puts it between the nearest measured roofs of the two
# strips, and at Media's seam those are 64 m apart in the median (79 m at
# the third quartile). The photo agrees: east over west is 1.05 within 40 m
# of the map's seam and 1.15 between the strips, as if the level changed
# over 100 m; no hard line shows. With a blend of 20 m the ground beside
# the seam is over-corrected (east over west within 40 m of it: 0.95 on
# sunlit roads, 0.97 on dormant lawn); with 80 m it comes out at 1.00 and
# 1.02. Fitted on Media's one seam
STRIP_BLEND_M = 80.0
# The gains are laid out on cells of this many cells of the strip map's
# lattice (2 m for the 0.5 m LiDAR lattice), far finer than the blend
STRIP_FIELD_CELLS = 4
# A strip's sunlit pavement is its road pixels within this of the upper
# mode's brightness, as a logarithm (10 %): the width by which modes() tells
# two populations apart, so shade and concrete stay out
STRIP_MODE_SPAN = 0.10
# Fewer measured road pixels than this and a strip is not balanced. 2,000
# pixels put the standard error of the level well under 1 % (asphalt varies
# by about 10 %); every `step`-th pixel is measured, so at step 4 this is
# 1,700 m2 of street
STRIP_MIN_PIXELS = 2000
# A gain further from 1 than this factor is refused: two exposures of one
# flight do not differ by half (Media's by 1.15), so the measurement failed
STRIP_MAX_GAIN = 1.5
# "The brightest" of a photo for the strips' common white level: this
# percentile of each pixel's largest channel. After the shadow step the
# brightest 0.01 % (WHITE_PERCENTILE, the tone curve's) are relit things at
# 255; the brightest 0.1 % are still the white roofs (226 on Media)
STRIP_WHITE_PERCENTILE = 99.9
# Levels handed to balance_strips are taken by the strip raster's index, and
# a list in another order would raise the brighter strip (Media's shadow
# report names the east strip first, strip 0 of the raster is the west one:
# handed over as listed, the difference between the strips doubles). With
# the land cover at hand the strips' roads are measured quickly, on every
# fourth of the pixels a full measure reads, and levels that rank two
# strips the other way than that measure are refused. Two strips the quick
# measure puts less than this factor apart are not ranked: it reads a
# sixteenth of the pixels, and strips that close need no balance
STRIP_RANK_MARGIN = 1.05
# A strip's three channel gains differ a little (Media's west strip: 1.157 /
# 1.144 / 1.123), the strips' difference in color as asphalt shows it. Above
# the pavement level that part of the gain runs out faster than the gain
# itself: with what is left of the gain to this power. Measured on Media's
# bright coloured sunlit roofs, the raised strip's over the other strip's,
# saturation and red over blue: 0.95 and 0.98 (warm roofs), 1.05 and 0.99
# (bluish roofs) before the balance; with the power 1 they come out at 1.01
# and 1.00, 0.99 and 1.00, and the copper-green roof of the courthouse block
# loses 5.9 % of its saturation; with 2 at 0.99 and 1.00, 1.02 and 1.00, and
# the roof loses 3.1 %; with no color part at all (one gain for the three
# channels) the roofs stay as they were and the strips' roads 3.4 % apart in
# red over blue. Fitted on those roofs
STRIP_COLOR_FADE = 2.0


# ---------------------------------------------------------------- helpers


def luma(rgb) -> np.ndarray:
    """Rec. 601 luma of an (..., 3) array, float32."""
    a = np.asarray(rgb)
    return (a[..., 0] * np.float32(LUMA[0]) + a[..., 1] * np.float32(LUMA[1])
            + a[..., 2] * np.float32(LUMA[2])).astype(np.float32)


def luma8(rgb) -> np.ndarray:
    """Luma rounded to 0..255, uint8 (the brightness scale of measure())."""
    return np.clip(np.rint(luma(rgb)), 0, 255).astype(np.uint8)


def tile_mask(grid) -> np.ndarray:
    """(grid.height, grid.width) bool: True where the photo has a tile on
    disk. A clipped area's mosaic is flat grey where no tile was fetched
    (photogrid.MosaicGrid.read); those pixels must not be measured. All
    True for a grid without a tile folder."""
    from .photogrid import TILE_PX

    out = np.ones(grid.shape, bool)
    if grid.tiles_dir is None:
        return out
    x1, y1 = grid.x0 + grid.width, grid.y0 + grid.height
    for ty in range(grid.y0 // TILE_PX, (y1 - 1) // TILE_PX + 1):
        for tx in range(grid.x0 // TILE_PX, (x1 - 1) // TILE_PX + 1):
            if (Path(grid.tiles_dir) / f"{ty}_{tx}.jpg").exists():
                continue
            r0, r1 = max(ty * TILE_PX, grid.y0) - grid.y0, min((ty + 1) * TILE_PX, y1) - grid.y0
            c0, c1 = max(tx * TILE_PX, grid.x0) - grid.x0, min((tx + 1) * TILE_PX, x1) - grid.x0
            out[r0:r1, c0:c1] = False
    return out


def landcover_on_grid(cfg: dict, grid, res_m: float = 1.0) -> np.ndarray:
    """The land cover's class codes (pixelmedia.landcover) for every pixel
    of a photogrid.MosaicGrid: uint8 (grid.height, grid.width), the class
    of the 1 m cell each pixel center falls in; 15 (no data) outside the
    raster. The 1 m cells are laid on whole meters of the local frame, so
    a window gets the same codes as the whole area. 40 s and 130 MB for
    Media's whole mosaic; compute it once and hand it to tone and lawns."""
    from .photogrid import lidar_to_mosaic

    e0, n0, e1, n1 = grid.bounds_local()
    step = float(res_m)
    bounds = (math.floor(e0 / step) * step - step, math.floor(n0 / step) * step - step,
              math.ceil(e1 / step) * step + step, math.ceil(n1 / step) * step + step)
    cells = landcover.class_grid_local(cfg, step, bounds)
    return lidar_to_mosaic(cells, (bounds[0], bounds[3]), grid, method="nearest", fill=landcover.NODATA, res=step)


def _percentile(hist: np.ndarray, q: float) -> float:
    """The q-th percentile (0..100) of a 256-bin histogram of whole values,
    interpolated inside the bin (a value v stands for [v - 0.5, v + 0.5))."""
    total = hist.sum()
    if total <= 0:
        return float("nan")
    c = np.cumsum(hist, dtype=np.float64)
    want = total * q / 100.0
    i = int(np.searchsorted(c, want, side="left"))
    i = min(i, len(hist) - 1)
    before = c[i - 1] if i else 0.0
    frac = (want - before) / hist[i] if hist[i] else 0.5
    return float(min(max(i - 0.5 + frac, 0.0), 255.0))


def _median_rows(joint: np.ndarray) -> np.ndarray:
    """Per row of a (256, 256) joint histogram [row value, column value],
    the interpolated median of the column value; NaN for an empty row."""
    out = np.full(joint.shape[0], np.nan)
    for i in np.nonzero(joint.sum(axis=1) > 0)[0]:
        out[i] = _percentile(joint[i], 50.0)
    return out


def pchip(x, y, xi) -> np.ndarray:
    """Monotone cubic interpolation (Fritsch-Carlson) of the points (x, y),
    x strictly increasing, at xi; outside [x[0], x[-1]] the end values. The
    curve never overshoots: where y is monotone, so is the curve."""
    x, y, xi = np.asarray(x, float), np.asarray(y, float), np.asarray(xi, float)
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("pchip needs at least two points with strictly increasing x")
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros_like(y)
    if len(x) == 2:
        m[:] = d[0]
    else:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = d[:-1] * d[1:] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            inner = (w1 + w2) / (w1 / d[:-1] + w2 / d[1:])
        m[1:-1] = np.where(same, inner, 0.0)
        for end, (h0, h1, d0, d1) in ((0, (h[0], h[1], d[0], d[1])), (-1, (h[-1], h[-2], d[-1], d[-2]))):
            v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            if v * d0 <= 0:
                v = 0.0
            elif d0 * d1 <= 0 and abs(v) > 3 * abs(d0):
                v = 3 * d0
            m[end] = v
    xc = np.clip(xi, x[0], x[-1])
    k = np.clip(np.searchsorted(x, xc, side="right") - 1, 0, len(x) - 2)
    t = (xc - x[k]) / h[k]
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y[k] + (t3 - 2 * t2 + t) * h[k] * m[k]
            + (-2 * t3 + 3 * t2) * y[k + 1] + (t3 - t2) * h[k] * m[k + 1])


def modes(hist: np.ndarray, width: float = 0.10) -> list[tuple[float, float]]:
    """[(value, share)] of a 256-bin histogram's modes, darkest first: the
    peaks of its density on a logarithmic brightness scale smoothed with a
    gaussian of `width` (0.10: 10 % of the brightness), each with the share
    of the pixels that climb to it (mean shift from every bin). Two
    populations a factor of 1.3 or more apart come out as two modes."""
    v = np.arange(256, dtype=np.float64)
    ok = (np.asarray(hist) > 0) & (v > 0)
    if not ok.any():
        return []
    lv, w = np.log(v[ok]), np.asarray(hist)[ok].astype(np.float64)
    m = lv.copy()
    for _ in range(500):
        k = w[None, :] * np.exp(-0.5 * ((lv[None, :] - m[:, None]) / width) ** 2)
        new = (k * lv[None, :]).sum(axis=1) / k.sum(axis=1)
        done = np.abs(new - m).max() < 1e-7
        m = new
        if done:
            break
    order = np.argsort(m)
    groups, start = [], 0
    for i in range(1, len(order) + 1):
        if i == len(order) or m[order[i]] - m[order[i - 1]] > width / 2:
            idx = order[start:i]
            groups.append((float(math.exp(np.average(m[idx], weights=w[idx]))), float(w[idx].sum() / w.sum())))
            start = i
    return groups


def upper_mode(hist: np.ndarray, width: float = 0.10, share: float = 0.5) -> float:
    """The brightness of the upper mode of a 256-bin histogram: of its
    modes (modes()), the brightest that holds at least `share` of the
    largest one's pixels. NaN for an empty histogram.

    For road pavement that is sunlit asphalt, whether a shadow mode lies
    below it or not (the class median moves by a quarter when shadows are
    lifted) and whether or not a strip of concrete lies above it (a mode
    with fewer than half the pixels of the asphalt's)."""
    found = modes(hist, width)
    if not found:
        return float("nan")
    largest = max(mass for _, mass in found)
    return max(value for value, mass in found if mass >= share * largest)


# ---------------------------------------------------------------- measure


def measure(rgb: np.ndarray, classes: np.ndarray, valid: np.ndarray | None = None, *, step: int = 4,
            neutral_classes=NEUTRAL_CLASSES, bright_classes=BRIGHT_NEUTRAL_CLASSES,
            anchor_classes=ANCHOR_CLASSES) -> dict:
    """Histograms of the photo through the land cover: everything fit()
    needs, and the class medians for the record.

    rgb      (H, W, 3) uint8, the photo on its pixel grid
    classes  (H, W) uint8 land-cover codes on the same grid
             (landcover_on_grid)
    valid    (H, W) bool, False where the photo holds no picture
             (tile_mask); None = everything
    step     every step-th pixel in both directions is read, starting at
             step // 2

    Returns a dict of numpy arrays:
      "n"            pixels measured
      "class_luma"   (16, 256) histogram of luma per class code
      "class_rgb"    (16, 3, 256) histogram of each channel per class code
      "neutral"      (3, 256, 256) for the neutral classes: per channel,
                     [luma, channel value] joint histogram
      "bright"       the same for the bright-neutral classes (roofs)
      "anchor_luma"  (256,) luma histogram of the anchor classes
      "all_rgb"      (3, 256) channel histograms of all measured pixels
      "all_luma"     (256,)
    """
    rgb, classes = np.asarray(rgb), np.asarray(classes)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be (H, W, 3) uint8, got {rgb.dtype} {rgb.shape}")
    if classes.shape != rgb.shape[:2]:
        raise ValueError(f"classes are {classes.shape}, the photo is {rgb.shape[:2]}")
    step = max(1, int(step))
    sl = (slice(step // 2, None, step), slice(step // 2, None, step))
    px = rgb[sl].reshape(-1, 3)
    cl = classes[sl].reshape(-1).astype(np.int64)
    if valid is not None:
        if valid.shape != rgb.shape[:2]:
            raise ValueError(f"valid is {valid.shape}, the photo is {rgb.shape[:2]}")
        keep = np.asarray(valid)[sl].reshape(-1)
        px, cl = px[keep], cl[keep]
    cl = np.minimum(cl, 15)
    lum = luma8(px).astype(np.int64)
    out = {"n": int(len(px)), "step": step,
           "neutral_classes": [int(c) for c in neutral_classes], "bright_classes": [int(c) for c in bright_classes],
           "anchor_classes": [int(c) for c in anchor_classes]}
    out["class_luma"] = np.bincount(cl * 256 + lum, minlength=16 * 256).reshape(16, 256)
    out["class_rgb"] = np.stack([np.bincount(cl * 256 + px[:, c], minlength=16 * 256).reshape(16, 256)
                                 for c in range(3)], axis=1)
    for key, codes in (("neutral", neutral_classes), ("bright", bright_classes)):
        sel = np.isin(cl, list(codes))
        out[key] = np.stack([np.bincount(lum[sel] * 256 + px[sel, c], minlength=65536).reshape(256, 256)
                             for c in range(3)])
    out["anchor_luma"] = np.bincount(lum[np.isin(cl, list(anchor_classes))], minlength=256)
    out["all_rgb"] = np.stack([np.bincount(px[:, c], minlength=256) for c in range(3)])
    out["all_luma"] = np.bincount(lum, minlength=256)
    return out


def class_medians(measured: dict) -> dict:
    """{class code: {"share", "rgb": [r, g, b], "luma", "luma_p5", "luma_p95"}}
    for the classes present in a measure() result: the median of each
    channel and of the luma, and the luma's 5th and 95th percentile."""
    total = float(measured["class_luma"].sum()) or 1.0
    out = {}
    for code in range(16):
        n = int(measured["class_luma"][code].sum())
        if n == 0:
            continue
        out[code] = {
            "share": round(n / total, 4),
            "rgb": [round(_percentile(measured["class_rgb"][code, c], 50.0), 1) for c in range(3)],
            "luma": round(_percentile(measured["class_luma"][code], 50.0), 1),
            "luma_p5": round(_percentile(measured["class_luma"][code], 5.0), 1),
            "luma_p95": round(_percentile(measured["class_luma"][code], 95.0), 1),
        }
    return out


# ---------------------------------------------------------------- fit


def neutral_curves(measured: dict, top: float = 255.0, min_count: int | None = None,
                   smooth: int = 4) -> tuple[np.ndarray, dict]:
    """(curves, info): curves is (3, 256) float, the value each channel
    must take so that the grey materials are grey at every brightness.

    For each luma level L with at least `min_count` pixels of the neutral
    classes (up to `top`: roofs and pavement) or of the bright-neutral
    classes (above `top`: roofs alone), the median of each channel is
    found; the channel's curve sends that median to L. The offsets (median
    - L) are smoothed over +-`smooth` levels. Below the darkest measured
    level the offset stays; above the brightest it fades to nothing at
    255, so white stays white. min_count defaults to 200 pixels, fewer for
    a small photo (one in 400 of its neutral pixels, at least 30).

    `top` is the sunlit pavement level in fit(): up to there the pavement
    classes are asphalt, a grey material; brighter pavement is concrete."""
    low, high = np.asarray(measured["neutral"], dtype=np.float64), np.asarray(measured["bright"], dtype=np.float64)
    below = np.arange(256) <= top
    joint = np.where(below[None, :, None], low, high)
    counts = joint[0].sum(axis=1)
    if min_count is None:
        min_count = int(min(200, max(30, counts.sum() // 400)))
    levels = np.nonzero(counts >= min_count)[0]
    if len(levels) < 8 or not below[levels].any():
        raise ValueError(f"too few pixels of the neutral classes to measure a neutral locus "
                         f"({int(counts.sum())} pixels on {len(levels)} brightness levels)")
    lo, hi = int(levels[0]), int(levels[-1])
    curves = np.empty((3, 256))
    offsets = {}
    v = np.arange(256, dtype=np.float64)
    inside = np.arange(lo, hi + 1)
    w = np.where(counts[inside] > 0, counts[inside], 1.0)
    k = 2 * smooth + 1
    for c in range(3):
        med = _median_rows(joint[c])
        # gaps inside [lo, hi] are bridged, then a count-weighted moving average
        off = np.interp(inside, levels, med[levels] - levels)
        sm = (np.convolve(np.pad(off * w, smooth, mode="edge"), np.ones(k), mode="valid")
              / np.convolve(np.pad(w, smooth, mode="edge"), np.ones(k), mode="valid"))
        # the locus: channel value x(L) = L + offset(L), made strictly increasing
        x = np.maximum.accumulate(inside + sm) + np.arange(len(inside)) * 1e-6
        out = np.interp(v, x, inside.astype(np.float64))
        under, over = v < x[0], v > x[-1]
        out[under] = v[under] - (x[0] - lo)
        if over.any():
            out[over] = v[over] - (x[-1] - hi) * (255.0 - v[over]) / max(255.0 - x[-1], 1e-6)
        curves[c] = np.clip(out, 0.0, 255.0)
        offsets["rgb"[c]] = {str(level): round(float(sm[level - lo]), 2) for level in range(lo, hi + 1, 16)}
    info = {"luma_lo": lo, "luma_hi": hi, "levels": int(len(levels)), "pavement_and_roofs_up_to": round(float(top), 2),
            "pixels": int(counts[levels].sum()), "offset_at_luma": offsets}
    return curves, info


def tone_curve(black_level: float, pavement_level: float, white_level: float, *, black: float, pavement: float,
               white: float, shadow_gamma: float) -> np.ndarray:
    """(256,) float: output level for each neutral input level. A power
    curve from (black_level -> black) to (pavement_level -> pavement) with
    exponent `shadow_gamma`, then a smooth monotone run through
    (white_level -> white) to (255 -> 255)."""
    if not (0 <= black_level < pavement_level < white_level <= 255):
        raise ValueError(f"levels must rise: black {black_level:.1f}, pavement {pavement_level:.1f}, "
                         f"white {white_level:.1f}")
    if not (0 <= black < pavement < white <= 255):
        raise ValueError(f"targets must rise: black {black}, pavement {pavement}, white {white}")
    if not 0.2 <= shadow_gamma <= 3.0:
        raise ValueError(f"shadow_gamma {shadow_gamma} is outside 0.2..3")
    t = np.linspace(0.0, 1.0, 13)
    xs = list(black_level + (pavement_level - black_level) * t)
    ys = list(black + (pavement - black) * t**shadow_gamma)
    if black_level > 0:
        xs, ys = [0.0] + xs, [0.0] + ys
    if white_level < 255:
        xs += [white_level, 255.0]
        ys += [white, 255.0]
    else:
        xs += [255.0]
        ys += [white]
    return np.clip(pchip(xs, ys, np.arange(256.0)), 0.0, 255.0)


def fit(measured: dict, *, pavement: float = TONE_DEFAULTS["pavement"], black: float = TONE_DEFAULTS["black"],
        white: float = TONE_DEFAULTS["white"], shadow_gamma: float = TONE_DEFAULTS["shadow_gamma"],
        saturation: float = TONE_DEFAULTS["saturation"], pavement_level: float | None = None,
        black_level: float | None = None, white_level: float | None = None) -> dict:
    """The tone parameters for a photo, from its measure() result.

    pavement, black, white   output levels (0..255) of sunlit road
                             pavement, of the darkest 0.1 % and of the
                             brightest 0.01 %
    shadow_gamma             exponent of the curve below the pavement level
    saturation               chroma factor applied after the curves
    pavement_level, black_level, white_level
                             fix a measured input level instead of
                             measuring it (config overrides)

    Returns a JSON-ready dict: "lut" (three lists of 256 whole numbers, one
    per channel: output value for each input value), "saturation", the
    levels measured ("pavement_level", "black_level", "white_level", on the
    neutral scale), the targets, and "neutral" (how the neutral locus was
    measured). apply() needs only "lut" and "saturation"."""
    measured_levels = {}
    if pavement_level is None:
        pavement_level = upper_mode(np.asarray(measured["anchor_luma"]))
        if not math.isfinite(pavement_level):
            raise ValueError("no pixels of the anchor classes: the pavement level cannot be measured")
        measured_levels["pavement_level"] = "measured"
    curves, info = neutral_curves(measured, top=pavement_level)
    if black_level is None:
        black_level = _percentile(np.asarray(measured["all_luma"]), BLACK_PERCENTILE)
        measured_levels["black_level"] = "measured"
    if white_level is None:
        # the brightest channel after neutralising: no channel may clip
        white_level = max(_percentile(_remap(np.asarray(measured["all_rgb"][c]), curves[c]), WHITE_PERCENTILE)
                          for c in range(3))
        measured_levels["white_level"] = "measured"
    white_level = min(max(white_level, pavement_level + 1.0), 255.0)
    black_level = min(max(black_level, 0.0), pavement_level - 1.0)
    curve = tone_curve(black_level, pavement_level, white_level, black=black, pavement=pavement, white=white,
                       shadow_gamma=shadow_gamma)
    lut = np.empty((3, 256), np.uint8)
    for c in range(3):
        lut[c] = np.clip(np.rint(np.interp(curves[c], np.arange(256.0), curve)), 0, 255).astype(np.uint8)
        lut[c] = np.maximum.accumulate(lut[c])  # rounding must not break the order
    return {
        "lut": lut.tolist(),
        "saturation": float(saturation),
        "pavement_level": round(float(pavement_level), 2),
        "black_level": round(float(black_level), 2),
        "white_level": round(float(white_level), 2),
        "levels_from": {k: measured_levels.get(k, "config") for k in OVERRIDABLE},
        "targets": {"pavement": float(pavement), "black": float(black), "white": float(white),
                    "shadow_gamma": float(shadow_gamma)},
        "neutral": info,
        "pixels_measured": int(measured["n"]),
    }


def _remap(hist: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """The histogram of curve[value] (rounded) given the histogram of value."""
    return np.bincount(np.clip(np.rint(curve), 0, 255).astype(np.int64), weights=hist, minlength=256)


# ---------------------------------------------------------------- apply


def apply(rgb: np.ndarray, params: dict, *, mask: np.ndarray | None = None, out: np.ndarray | None = None) -> np.ndarray:
    """The photo with the tone parameters applied: uint8, same shape.

    params   a fit() result (only "lut" and "saturation" are read)
    mask     (H, W) bool: only these pixels change (tile_mask keeps the
             grey of a clipped mosaic as it is); None = all
    out      where to write; pass `rgb` itself to work in place (the
             whole-area mosaic), default a new array

    Per pixel and deterministic: any window of the photo gets the values
    the whole photo gets."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be (H, W, 3) uint8, got {rgb.dtype} {rgb.shape}")
    lut = np.asarray(params["lut"], dtype=np.uint8)
    if lut.shape != (3, 256):
        raise ValueError(f"params['lut'] must be 3 x 256, got {lut.shape}")
    sat = float(params.get("saturation", 1.0))
    if out is None:
        out = np.empty_like(rgb)
    elif out.shape != rgb.shape or out.dtype != np.uint8:
        raise ValueError("out must be a uint8 array shaped like rgb")
    if mask is not None and mask.shape != rgb.shape[:2]:
        raise ValueError(f"mask is {mask.shape}, the photo is {rgb.shape[:2]}")
    weights = np.asarray(LUMA, np.float32)
    for r0 in range(0, rgb.shape[0], _ROWS_PER_PASS):
        r1 = min(r0 + _ROWS_PER_PASS, rgb.shape[0])
        src = rgb[r0:r1]
        block = np.empty_like(src)
        for c in range(3):
            block[..., c] = lut[c][src[..., c]]
        if sat != 1.0:
            f = block.astype(np.float32)
            y = f @ weights
            f = y[..., None] + (f - y[..., None]) * np.float32(sat)
            block = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        if mask is not None:
            m = mask[r0:r1]
            block[~m] = src[~m]
        out[r0:r1] = block
    return out


# ---------------------------------------------------------------- flight strips


def strip_levels(rgb: np.ndarray, grid, label: np.ndarray, origin, classes: np.ndarray, valid: np.ndarray | None = None,
                 *, res: float | None = None, step: int = 4, anchor_classes=ANCHOR_CLASSES,
                 min_pixels: int = STRIP_MIN_PIXELS) -> list[dict]:
    """The sunlit pavement level of each flight strip, measured on the photo
    through the land cover: one dict per strip index, in order,
    {"pixels", "sunlit_pixels", "level_rgb", "level_luma"}.

    rgb, classes, valid   as for measure(), on `grid` (a photogrid.MosaicGrid)
    label    the strip of every cell of the LiDAR lattice (whole numbers
             from 0; a negative cell is of unknown strip and is not measured)
    origin   (west edge, north edge) of that lattice in local meters; res:
             its cell size (default the LiDAR lattice's 0.5 m)
    step     every step-th pixel in both directions is read

    A strip's level is that of its road pixels (`anchor_classes`) around
    the upper mode of their brightness (upper_mode, within STRIP_MODE_SPAN):
    sunlit asphalt, whether part of the streets is still in shade or the
    shadows have been lifted before. "level_rgb" is the median of each
    channel there, "level_luma" the mode itself; both are None for a strip
    with fewer than `min_pixels` measured road pixels ("pixels")."""
    from .photogrid import LIDAR_RES_M, sample

    rgb, classes, label = np.asarray(rgb), np.asarray(classes), np.asarray(label)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be (H, W, 3) uint8, got {rgb.dtype} {rgb.shape}")
    if rgb.shape[:2] != grid.shape or classes.shape != grid.shape:
        raise ValueError(f"the photo is {rgb.shape[:2]} and its classes {classes.shape}, the grid {grid.shape}")
    res = LIDAR_RES_M if res is None else float(res)
    step = max(1, int(step))
    count = int(label.max()) + 1 if label.size else 0
    wide = label.astype(np.int32)  # a strip index or -1: the lookup's fill must fit
    hist = np.zeros((max(count, 1), 256), np.int64)  # [strip, luma]
    joint = np.zeros((max(count, 1), 3, 256, 256), np.int64)  # [strip, channel, luma, channel value]
    rows = np.arange(step // 2, grid.height, step)
    cols = np.arange(step // 2, grid.width, step)
    anchors = list(anchor_classes)
    for r0 in range(0, len(rows), 256):
        rr = rows[r0:r0 + 256]
        keep = np.isin(classes[np.ix_(rr, cols)], anchors)
        if valid is not None:
            keep &= np.asarray(valid)[np.ix_(rr, cols)]
        ys, xs = np.nonzero(keep)
        if not len(ys):
            continue
        e, n = grid.px_to_local(cols[xs] + 0.5, rr[ys] + 0.5)
        strip = sample(wide, (e - origin[0]) / res, (origin[1] - n) / res, "nearest", fill=-1)
        known = strip >= 0
        px, strip = rgb[rr[ys[known]], cols[xs[known]]], strip[known].astype(np.int64)
        lum = luma8(px).astype(np.int64)
        hist += np.bincount(strip * 256 + lum, minlength=hist.size).reshape(hist.shape)
        for c in range(3):
            joint[:, c] += np.bincount((strip * 256 + lum) * 256 + px[:, c], minlength=joint[:, c].size) \
                .reshape(joint[:, c].shape)
    out = []
    for s in range(count):
        entry = {"pixels": int(hist[s].sum()), "sunlit_pixels": 0, "level_rgb": None, "level_luma": None}
        if entry["pixels"] >= max(int(min_pixels), 1):
            mode = upper_mode(hist[s])
            lo = max(int(math.ceil(mode * math.exp(-STRIP_MODE_SPAN))), 0)
            hi = min(int(math.floor(mode * math.exp(STRIP_MODE_SPAN))), 255)
            entry.update(sunlit_pixels=int(hist[s, lo:hi + 1].sum()), level_luma=round(float(mode), 2),
                         level_rgb=[round(_percentile(joint[s, c, lo:hi + 1].sum(axis=0), 50.0), 2) for c in range(3)])
        out.append(entry)
    return out


def _box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """The mean over a (2r + 1) square around every cell; beyond the rim the
    edge cell is repeated."""
    if r <= 0:
        return np.asarray(a, np.float32)
    k = 2 * r + 1
    c = np.cumsum(np.pad(np.asarray(a, np.float64), ((r + 1, r), (0, 0)), mode="edge"), axis=0)
    a = (c[k:] - c[:-k]) / k
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r)), mode="edge"), axis=1)
    return ((c[:, k:] - c[:, :-k]) / k).astype(np.float32)


def strip_shares(label: np.ndarray, count: int, *, res: float, blend_m: float = STRIP_BLEND_M) -> tuple[np.ndarray, float]:
    """(shares, cell size): how much of the square of side `blend_m` around
    every STRIP_FIELD_CELLS x STRIP_FIELD_CELLS block of the strip map lies
    in each strip, float32 (rows, cols, count), summing to 1. Across a
    straight seam a strip's share runs linearly from 1 to 0 over blend_m.
    Ground of unknown strip (negative cells) counts as the known ground
    nearest to it, so a seam runs down the middle of an unknown band; with
    nothing known at all every share is 0."""
    label = np.asarray(label)
    f = STRIP_FIELD_CELLS
    rows, cols = label.shape
    lab = np.pad(label, ((0, -rows % f), (0, -cols % f)), mode="edge")
    shape = (lab.shape[0] // f, f, lab.shape[1] // f, f)
    r = int(round(float(blend_m) / 2.0 / (res * f)))
    shares = np.empty((shape[0], shape[2], max(int(count), 1)), np.float32)
    for s in range(shares.shape[2]):
        shares[..., s] = (lab == s).reshape(shape).mean(axis=(1, 3), dtype=np.float32)

    def whole(a):
        total = a.sum(axis=2, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 1e-6, a / total, 0.0).astype(np.float32), total[..., 0] > 1e-6

    shares, known = whole(shares)
    # blocks without a known cell take the shares of the known blocks around them, ring by ring
    for _ in range(max(shares.shape[:2])):
        if known.all() or not known.any():
            break
        near = np.stack([_box_mean(shares[..., s] * known, 1) for s in range(shares.shape[2])], axis=2)
        near, reached = whole(near)
        fill = reached & ~known
        shares[fill] = near[fill]
        known |= fill
    blurred = np.stack([_box_mean(shares[..., s], r) for s in range(shares.shape[2])], axis=2)
    return whole(blurred)[0], res * f


def strip_curve(gain_rgb, level_rgb=None, white_level: float | None = None) -> dict:
    """What brings one strip to the common level, as plain data:
    {"gain_rgb": [r, g, b], "knee": level or None, "white": level or None}
    (JSON-ready; curve_table makes the lookup table from it).

    A pixel whose brightest channel is at or under the knee, the strip's
    own pavement level (the largest of `level_rgb`: asphalt's brightest
    channel), has each channel multiplied by that channel's gain. Above
    the knee the gain runs out: what is left of it falls so that a grey
    pixel follows a straight line to the white level, where it meets the
    identity, and above the white level nothing changes. That is how
    Media's two strips differ: sunlit asphalt 1.15 apart, the brightest
    roofs not at all (measured on the quantiles of sunlit roads, drives and
    roofs: a west value of 139 is 154 in the east, 163 is 170, 209 is 210,
    232 is 230). A plain gain would push the darker strip's white roofs
    past the brighter strip's, and past 255.

    How much of the gain is left is read once for a pixel, from its
    brightest channel, and holds for all three: the pixel keeps its hue.
    (A roll-off per channel bent each channel at its own place: a pixel
    whose channels lay on both sides of the knee got three gains, and the
    bright copper-green roof of the courthouse block, 116 / 148 / 157,
    lost a quarter of its saturation, bright bluish roofs of the raised
    strip a fifth against the other strip's: review of Nov. 24,
    R-bands-tone-03.) What the three gains differ by, the strips'
    difference in color, runs out faster than the gain: with the square
    of what is left of it (STRIP_COLOR_FADE).

    Without `white_level` (or without `level_rgb`, or when the knee times
    the largest gain is not under the white level) the curve is the plain
    gain at every brightness, cut at 255: "knee" and "white" are None."""
    curve = {"gain_rgb": [float(g) for g in gain_rgb], "knee": None, "white": None}
    if len(curve["gain_rgb"]) != 3 or not all(g > 0 for g in curve["gain_rgb"]):
        raise ValueError(f"a strip's gain is three positive numbers, not {gain_rgb!r}")
    if white_level is not None and level_rgb is not None:
        knee, white = float(max(level_rgb)), float(white_level)
        if 0.0 < knee < white and knee * max(curve["gain_rgb"]) < white:
            curve.update(knee=knee, white=white)
    return curve


def curve_table(curve: dict) -> np.ndarray:
    """A strip_curve as a lookup table: uint8 (3, 256, 256), the output
    value of a channel for [channel, the pixel's brightest channel value,
    the channel's own value]. Along the diagonal of each channel lies what
    a grey pixel becomes. Whole numbers made from the curve's three
    numbers alone: every window, block and render tile that is handed the
    curve gets the same values, bit for bit. Rising with the channel's
    value, and with the brightness along any one hue, so no two values
    swap."""
    gain = np.asarray(curve["gain_rgb"], np.float64)
    if gain.shape != (3,) or not (gain > 0).all():
        raise ValueError(f"a curve's gain_rgb is three positive numbers, not {curve.get('gain_rgb')!r}")
    common = float(np.dot(gain, LUMA))  # the gain of a grey pixel's brightness; the rest is color
    color = gain / common
    top = np.arange(256.0)
    left = np.ones(256)  # how much of the gain is left for a pixel whose brightest channel is `top`
    knee, white = curve.get("knee"), curve.get("white")
    if knee is not None and white is not None:
        knee, white = float(knee), float(white)
        if not 0.0 < knee < white:
            raise ValueError(f"a curve's knee must lie under its white level, not {knee} and {white}")
        over = (top > knee) & (top < white)
        left[over] = knee / top[over] * (white - top[over]) / (white - knee)
        left[top >= white] = 0.0
    # the gain itself where all of it is left and exactly 1 where none is: no rounding in between
    partly = (1.0 + (common - 1.0) * left[None, :]) * (1.0 + (color[:, None] - 1.0) * left[None, :] ** STRIP_COLOR_FADE)
    factor = np.where(left[None, :] == 1.0, gain[:, None], np.where(left[None, :] == 0.0, 1.0, partly))
    return np.clip(np.rint(factor[:, :, None] * np.arange(256.0)[None, None, :]), 0, 255).astype(np.uint8)


def _curves(curves, count: int) -> list[dict]:
    """balance_strips' `curves` checked: one strip_curve per strip index."""
    ok = isinstance(curves, (list, tuple)) and len(curves) == count and all(
        isinstance(c, dict) and {"gain_rgb", "knee", "white"} <= set(c) for c in curves)
    if not ok:
        raise ValueError(f"curves must be {count} strip curves (strip_curve: gain_rgb, knee, white), one per strip "
                         f"index, as a balance_strips report holds them; got {type(curves).__name__}"
                         + (f" of {len(curves)}" if isinstance(curves, (list, tuple)) else ""))
    return [strip_curve(c["gain_rgb"]) if c["knee"] is None or c["white"] is None
            else {"gain_rgb": [float(g) for g in c["gain_rgb"]], "knee": float(c["knee"]), "white": float(c["white"])}
            for c in curves]


def _strip_target(reference, levels, weights):
    """The level every strip is brought to (three numbers) under
    balance_strips' `reference`, from the strips' levels ({index: rgb}) and
    their weights ({index: pixels})."""
    weigh = np.asarray(LUMA, float)
    known = sorted(levels)
    if isinstance(reference, str):
        if reference not in ("brightest", "darkest", "mean"):
            raise ValueError(f"reference must be 'brightest', 'darkest', 'mean', a strip index or three levels, "
                             f"not {reference!r}")
        if reference == "mean":  # the geometric mean of the levels, weighted by how much of each was measured
            w = np.array([max(float(weights.get(s, 1.0)), 1.0) for s in known])
            return np.exp((np.log([levels[s] for s in known]) * w[:, None]).sum(axis=0) / w.sum())
        pick = max if reference == "brightest" else min
        return np.asarray(levels[pick(known, key=lambda s: float(np.dot(levels[s], weigh)))], float)
    if isinstance(reference, (int, np.integer)) and not isinstance(reference, bool):
        if int(reference) not in levels:
            raise ValueError(f"reference strip {reference} has no measured level")
        return np.asarray(levels[int(reference)], float)
    target = np.asarray(reference, float)
    if target.shape != (3,) or not (target > 0).all():
        raise ValueError(f"reference must be 'brightest', 'darkest', 'mean', a strip index or three levels, not {reference!r}")
    return target


def _levels_check(given: list[dict], quick: list[dict]) -> str:
    """Do levels handed to balance_strips rank the strips as the photo's
    own roads do (`quick`: strip_levels on a thinned photo)? A sentence for
    the report, or ValueError when two strips are the other way round."""
    ranked = False
    for a in range(len(given)):
        for b in range(a + 1, len(given)):
            ga, gb, qa, qb = (v["level_luma"] for v in (given[a], given[b], quick[a], quick[b]))
            if None in (ga, gb, qa, qb):
                continue
            ranked = True
            lo, hi = (a, b) if qa < qb else (b, a)  # as the photo has them: strip `hi` is the brighter one
            if max(qa, qb) > STRIP_RANK_MARGIN * min(qa, qb) and given[hi]["level_luma"] < given[lo]["level_luma"]:
                raise ValueError(
                    f"the given levels rank the strips the other way than the photo does: strip {hi} is given as the "
                    f"darker one ({given[hi]['level_luma']:.1f} against {given[lo]['level_luma']:.1f} for strip {lo}), "
                    f"its roads measure brighter ({quick[hi]['level_luma']:.1f} against {quick[lo]['level_luma']:.1f}). "
                    "Levels are taken in the order of the strip raster's index, not in the order another report "
                    "lists the strips")
    return ("a quick measure of the photo's roads does not rank the strips the other way" if ranked
            else "not checked: too little pavement to measure the strips with")


def balance_strips(rgb: np.ndarray, grid, label: np.ndarray, origin, *, classes: np.ndarray | None = None,
                   valid: np.ndarray | None = None, levels=None, curves=None, reference="brightest",
                   white_level="measure", blend_m: float = STRIP_BLEND_M, res: float | None = None, step: int = 4,
                   min_pixels: int = STRIP_MIN_PIXELS, max_gain: float = STRIP_MAX_GAIN, in_place: bool = False,
                   block_px: int = 2048) -> tuple[np.ndarray, dict]:
    """(photo, report): the photo with its flight strips at one exposure.

    A mosaic of several flight strips keeps each strip's own exposure:
    Media's east strip is a seventh brighter than its west strip on
    pavement, roofs and lawns alike. One gain per strip and channel takes
    that out: each strip's sunlit pavement level is brought to one level
    (strip_curve: the gain holds up to that level and runs out toward the
    photo's white level, which the strips share; a pixel keeps its hue).
    Run it after the shadow
    step (the levels are then the same in sun and relit shade) and before
    the tone curves are measured.

    rgb       (grid.height, grid.width, 3) uint8 on `grid`, a
              photogrid.MosaicGrid: the whole area when the levels are
              measured here, or any window of it with `curves`
    label     the strip of every cell of the LiDAR lattice: whole numbers
              from 0 (trueortho.strip_raster of the lean model, the one
              strip map of the photo steps); a negative cell is of unknown
              strip: not measured, and treated as the known ground nearest
              to it
    origin    (west edge, north edge) of that lattice in local meters;
              res: its cell size (default 0.5)
    classes   landcover_on_grid(cfg, grid), needed to measure the levels
    valid     where the photo holds a picture (tile_mask(grid)); other
              pixels are neither measured nor changed
    levels    each strip's sunlit pavement color, [[r, g, b], ...] by strip
              index (None for a strip that could not be measured), instead
              of measuring it here (strip_levels). By the strip raster's
              index: with `classes` given too, levels that rank two strips
              the other way than a quick measure of the photo's own roads
              are refused (ValueError; STRIP_RANK_MARGIN), since a list in
              another report's order would double the difference
    curves    each strip's curve (strip_curve), by strip index, instead of
              levels: a report's "curves", to give a window or a render
              tile the whole area's result, bit for bit
    reference which level the strips are brought to: "brightest" (default:
              the brightest strip keeps its values and the others are
              raised to it), "darkest", "mean" (the geometric mean, weighted
              by measured pixels), a strip index, or three levels
    white_level  where the gain has run out: "measure" (default: the
              brightest 0.1 % of the photo handed in, by each pixel's
              largest channel; 226 on Media after the shadow step), a
              level, or None for a plain gain at every brightness
    blend_m   the width over which one strip's curve turns into its
              neighbour's at a seam
    step, min_pixels   as for strip_levels
    max_gain  a gain further from 1 than this factor is refused
    in_place  write into `rgb` instead of a copy

    A strip that cannot be measured (too little road in it) or whose gain
    is refused keeps its values; with fewer than two strips to compare,
    nothing changes and `rgb` itself comes back. The report (JSON-ready):
    "changed", "strips" (per strip: "pixels", "sunlit_pixels", "level_rgb",
    "level_luma", "gain_rgb", "note"), "curves" (each strip's strip_curve,
    to hand on: three numbers a strip, made from the report's own rounded
    gains, levels and white level, so the report says what was applied),
    "target_rgb", "reference", "white_level", "levels_from" ("measured",
    "given" or "curves given"), "levels_check" (for given levels: what
    the quick measure said, or why there was none; else None),
    "spread_before" (brightest over darkest level), "blend_m",
    "pixels_clipped" (pixels a curve pushed to 255).

    Per pixel: what a pixel becomes depends on its value and on where it
    is, and on nothing else, so windows and blocks give the whole photo's
    values. 25 to 40 s for Media's 11,264 px mosaic (a block that lies in
    one strip is a table lookup; only the blocks on a seam are worked pixel
    by pixel), 200 MB of working memory."""
    from .photogrid import LIDAR_RES_M, lidar_to_mosaic

    rgb, label = np.asarray(rgb), np.asarray(label)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be (H, W, 3) uint8, got {rgb.dtype} {rgb.shape}")
    if rgb.shape[:2] != grid.shape:
        raise ValueError(f"the photo is {rgb.shape[1]} x {rgb.shape[0]} px but the grid is {grid.width} x {grid.height}")
    if label.ndim != 2:
        raise ValueError(f"label must be a [row, col] raster of strip indices, got shape {label.shape}")
    if valid is not None and np.asarray(valid).shape != grid.shape:
        raise ValueError(f"valid is {np.asarray(valid).shape}, the photo is {grid.shape}")
    res = LIDAR_RES_M if res is None else float(res)
    count = int(label.max()) + 1 if label.size else 0
    named = isinstance(reference, (str, int, np.integer))
    report = {"changed": False, "strips": [], "curves": None, "target_rgb": None,
              "reference": (reference if isinstance(reference, str) else int(reference)) if named
              else [float(v) for v in reference],
              "white_level": None, "levels_from": None, "levels_check": None, "spread_before": None,
              "blend_m": float(blend_m), "pixels_clipped": 0}
    if count == 0:  # nothing of known strip
        return rgb, report
    if curves is not None:
        curves = _curves(curves, count)
        report["levels_from"] = "curves given"
    else:
        if levels is None:
            if classes is None:
                raise ValueError("balance_strips needs the photo's land-cover classes to measure the strips' levels "
                                 "(or levels=, or curves=)")
            measured = strip_levels(rgb, grid, label, origin, classes, valid, res=res, step=step, min_pixels=min_pixels)
            report["levels_from"] = "measured"
        else:
            if len(levels) != count:
                raise ValueError(f"{len(levels)} levels for {count} strips")
            measured = [{"pixels": None, "sunlit_pixels": None,
                         "level_rgb": None if v is None else [float(x) for x in v],
                         "level_luma": None if v is None else round(float(np.dot(v, LUMA)), 2)} for v in levels]
            report["levels_from"] = "given"
            if classes is None:
                report["levels_check"] = "not checked: no land cover to measure the strips with"
            else:
                report["levels_check"] = _levels_check(measured, strip_levels(
                    rgb, grid, label, origin, classes, valid, res=res, step=4 * max(1, int(step)),
                    min_pixels=max(int(min_pixels) // 8, 1)))
        if isinstance(white_level, str):
            if white_level != "measure":
                raise ValueError(f"white_level must be 'measure', a level or None, not {white_level!r}")
            k = max(1, int(step))
            top = rgb[k // 2::k, k // 2::k].max(axis=2)
            if valid is not None:
                top = top[np.asarray(valid)[k // 2::k, k // 2::k]]
            white_level = _percentile(np.bincount(top.ravel(), minlength=256), STRIP_WHITE_PERCENTILE) if top.size else None
        # the report's rounded numbers are the ones applied: a curve is made from what the report says
        white_level = None if white_level is None else round(float(white_level), 2)
        report["white_level"] = white_level
        known = {s: m["level_rgb"] for s, m in enumerate(measured) if m["level_rgb"] is not None and min(m["level_rgb"]) > 0}
        curves = [strip_curve((1.0, 1.0, 1.0)) for _ in range(count)]
        for s, m in enumerate(measured):
            m["gain_rgb"] = [1.0, 1.0, 1.0]
            m["note"] = None if s in known else "too little pavement to measure: left as it is"
        if len(known) >= 2:
            lumas = [float(np.dot(v, LUMA)) for v in known.values()]
            report["spread_before"] = round(max(lumas) / min(lumas), 4)
            target = _strip_target(reference, known, {s: measured[s]["pixels"] or 1 for s in known})
            report["target_rgb"] = [round(float(v), 2) for v in target]
            for s, level in known.items():
                gain = [float(t / v) for t, v in zip(target, level)]
                if max(max(gain), 1.0 / min(gain)) > max_gain:
                    measured[s]["note"] = (f"a gain of {'/'.join(f'{g:.2f}' for g in gain)} was refused (more than "
                                           f"{max_gain:g} from 1): left as it is")
                else:
                    measured[s]["gain_rgb"] = [round(g, 4) for g in gain]
                    curves[s] = strip_curve(measured[s]["gain_rgb"], level, white_level)
        report["strips"] = measured
    report["curves"] = curves
    plain = [all(g == 1.0 for g in c["gain_rgb"]) for c in curves]
    if all(plain):
        return rgb, report
    tables = [None if plain[s] else curve_table(curves[s]) for s in range(count)]
    shares, cell = strip_shares(label, count, res=res, blend_m=blend_m)
    # the photo reaches a little past the strip map: there, the map's edge
    pad = int(math.ceil(256.0 / cell))
    shares = np.pad(shares, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    corner = (origin[0] - pad * cell, origin[1] + pad * cell)
    out = rgb if in_place else rgb.copy()
    clipped = 0
    for core in grid.blocks(int(block_px)):
        sl = core.slices_in(grid)
        src = rgb[sl]
        # the cells of the share field this block's pixels can read (a pixel reads the four cells around it)
        e0, n0, e1, n1 = core.bounds_local()
        c0, c1 = int(math.floor((e0 - corner[0]) / cell)) - 2, int(math.floor((e1 - corner[0]) / cell)) + 3
        r0, r1 = int(math.floor((corner[1] - n1) / cell)) - 2, int(math.floor((corner[1] - n0) / cell)) + 3
        part = shares[r0:r1, c0:c1] if min(r0, c0) >= 0 and r1 <= shares.shape[0] and c1 <= shares.shape[1] else None
        whole = None  # the one strip the block lies in, if it lies in one
        if part is not None and part.size and (part == part[0, 0]).all():
            if not part[0, 0].any():
                continue  # nothing known anywhere near: left as it is
            if (np.sort(part[0, 0])[-2:] == (0.0, 1.0)).all() if count > 1 else part[0, 0, 0] == 1.0:
                whole = int(np.argmax(part[0, 0]))
        if whole is not None:
            if plain[whole]:
                continue
            top = src.max(axis=2)  # the pixel's brightest channel: where its roll-off is read
            block = np.empty_like(src)
            for c in range(3):
                block[..., c] = tables[whole][c][top, src[..., c]]
        else:
            share = lidar_to_mosaic(shares, corner, core, method="bilinear", fill=0.0, res=cell)
            mixed = (1.0 - share.sum(axis=2))[..., None] * src  # what no strip claims stays as it is
            top = src.max(axis=2)
            for s in range(count):
                if share[..., s].any():
                    for c in range(3):
                        mixed[..., c] += share[..., s] * (src[..., c] if plain[s] else tables[s][c][top, src[..., c]])
            block = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
        if valid is not None:
            keep = ~np.asarray(valid)[sl]
            block[keep] = src[keep]
        clipped += int(((block == 255) & (src < 255)).any(axis=2).sum())
        out[sl] = block
    report["changed"] = True
    report["pixels_clipped"] = clipped
    return out, report


# ---------------------------------------------------------------- scene build


def tone_config(cfg: dict) -> dict | None:
    """The tone settings of an area config, or None when the step is off.
    "photo_tone" may be true or "landcover" (all defaults) or a dict of
    TONE_DEFAULTS keys and OVERRIDABLE levels; false, null or absent = off."""
    value = cfg.get("photo_tone")
    if not value:
        return None
    settings = dict(TONE_DEFAULTS)
    if isinstance(value, dict):
        unknown = sorted(set(value) - set(TONE_DEFAULTS) - set(OVERRIDABLE) - {"enabled"})
        if unknown:
            raise ValueError(f"unknown photo_tone keys: {', '.join(unknown)}")
        if value.get("enabled") is False:
            return None
        settings.update({k: v for k, v in value.items() if k != "enabled"})
    return settings


def tone_params(cfg: dict, rgb: np.ndarray, grid, classes: np.ndarray | None = None,
                valid: np.ndarray | None = None) -> dict | None:
    """The tone parameters (a fit() result, tables included) for a photo
    under the config's "photo_tone" settings, measured on the photo handed
    in; None when the step is off. Measure the whole area once and hand
    the result to tone_photo(params=...) or apply() for every piece of it
    (render tiles), so that all pieces get the same curves. Arguments as
    for tone_photo."""
    settings = tone_config(cfg)
    if settings is None:
        return None
    if classes is None:
        classes = landcover_on_grid(cfg, grid)
    if valid is None:
        valid = tile_mask(grid)
    step = int(settings.pop("step"))
    return fit(measure(rgb, classes, valid, step=step), **settings)


def tone_photo(cfg: dict, rgb: np.ndarray, grid, classes: np.ndarray | None = None, *, valid: np.ndarray | None = None,
               params: dict | None = None, in_place: bool = False) -> tuple[np.ndarray, dict]:
    """(toned photo, QA) for the scene build: measures the photo handed in
    through the land cover, fits the curves with the config's "photo_tone"
    settings and applies them. With the step off (tone_config is None) the
    photo comes back untouched and the QA is empty.

    rgb       (grid.height, grid.width, 3) uint8 on `grid`, a
              photogrid.MosaicGrid (the whole area: the parameters are
              measured on what is handed in)
    classes   landcover_on_grid(cfg, grid), if the caller has it already
    valid     where the photo holds a picture; default tile_mask(grid)
    params    tone_params() of the whole area, to tone a window of the
              photo (a render tile's mosaic) exactly as the whole area;
              None measures `rgb` itself. Parameters measured on a window
              differ from the whole area's: two windows toned with their
              own would not match where they meet
    in_place  write into `rgb` instead of a copy

    The QA dict holds the parameters ("photo_tone": the fit() result
    without its tables) and the class medians before and after
    ("photo_tone_class_medians")."""
    settings = tone_config(cfg)
    if settings is None:
        return rgb, {}
    if classes is None:
        classes = landcover_on_grid(cfg, grid)
    if valid is None:
        valid = tile_mask(grid)
    step = int(settings.pop("step"))
    measured = measure(rgb, classes, valid, step=step)
    if params is None:
        params = fit(measured, **settings)
    before = class_medians(measured)
    out = apply(rgb, params, mask=valid, out=rgb if in_place else None)
    after = class_medians(measure(out, classes, valid, step=step))
    qa = {"photo_tone": {k: v for k, v in params.items() if k != "lut"},
          "photo_tone_class_medians": {"before": before, "after": after}}
    return out, qa
