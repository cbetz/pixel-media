"""Invented water on land: blobs of water-colored pixels the drawing model put
on open ground (a blue pool in a shaded courtyard beside City Hall)."""

import numpy as np
import pytest

from pixelmedia import invented_water as iw

POOL = (114, 163, 181)  # measured: the invented pool, atlas_cityhall_fac frame_01_01
GROUND = (150, 140, 128)
BUILDING = (120, 90, 80)


def _scene(blob_size=40):
    h, w = 200, 200
    drawing = np.zeros((h, w, 3), np.uint8)
    drawing[:] = GROUND
    drawing[60:60 + blob_size, 60:60 + blob_size] = POOL
    render = np.zeros_like(drawing)
    render[:] = (100, 98, 96)  # shaded pavement in the aerial
    water_ok = np.zeros((h, w), bool)
    buildings = np.zeros((h, w), bool)
    return drawing, render, water_ok, buildings


def test_water_like_band_covers_the_pool_and_the_repaint_style_not_ground():
    from pixelmedia.waterpaint import WATER_STYLE

    px = np.array([[POOL, WATER_STYLE["base"], WATER_STYLE["ripple"], WATER_STYLE["shore"], GROUND, BUILDING,
                    (70, 110, 60), (200, 200, 200), (80, 92, 104)]], np.uint8)
    # The last: shaded blue-gray pavement (V 0.41, S 0.23), the dry run's false positive
    assert iw.water_like(px).tolist() == [[True, True, True, True, False, False, False, False, False]]


def test_a_pool_on_open_ground_is_flagged():
    drawing, render, water_ok, buildings = _scene()
    blobs = iw.find_blobs(drawing, render, water_ok, buildings)
    assert len(blobs) == 1 and blobs[0]["area_px"] == 1600 and blobs[0]["bbox"] == [60, 60, 100, 100]
    assert blobs[0]["exempt"] is None


def test_small_blobs_water_and_buildings_are_not_flagged():
    drawing, render, water_ok, buildings = _scene(blob_size=15)  # 225 px < 400
    assert iw.find_blobs(drawing, render, water_ok, buildings) == []
    drawing, render, water_ok, buildings = _scene()
    water_ok[40:120, 40:120] = True  # inside NHD/PWD water (grown)
    assert iw.find_blobs(drawing, render, water_ok, buildings) == []
    drawing, render, water_ok, buildings = _scene()
    buildings[50:110, 50:110] = True  # a glass curtain wall is a building
    assert iw.find_blobs(drawing, render, water_ok, buildings) == []


def test_real_pools_and_fountains_are_exempt():
    drawing, render, water_ok, buildings = _scene()
    render[60:100, 60:100] = (90, 120, 135)  # the aerial shows water there (a fountain)
    blobs = iw.find_blobs(drawing, render, water_ok, buildings)
    assert blobs[0]["exempt"] == "render shows water"
    # Shaded gray pavement in the aerial is not water (the City Hall courtyard)
    drawing, render, water_ok, buildings = _scene()
    render[60:100, 60:100] = (72, 74, 70)
    assert iw.find_blobs(drawing, render, water_ok, buildings)[0]["exempt"] is None
    drawing, render, water_ok, buildings = _scene()
    blobs = iw.find_blobs(drawing, render, water_ok, buildings, pools_px=[(85, 75)], pool_radius_px=85)
    assert blobs[0]["exempt"] == "city pool"


def test_repair_fills_the_blob_flat_from_the_surrounding_drawing():
    # Flat fill: the ring's typical color (an actual drawing color). A
    # palette-mapped fill of the aerial's texture left noisy dark blotches
    drawing, render, water_ok, buildings = _scene()
    drawing[50:60, :] = (90, 85, 80)  # a darker band nearby
    render[60:80, 60:100] = (60, 58, 55)
    blobs = iw.find_blobs(drawing, render, water_ok, buildings)
    out = iw.repair(drawing, render, blobs)
    blob = np.zeros(drawing.shape[:2], bool)
    blob[60:100, 60:100] = True
    assert np.array_equal(out[~blob], drawing[~blob]), "only blob pixels change"
    colors = {tuple(c) for c in out[blob].reshape(-1, 3)}
    assert colors == {GROUND}, colors


def test_repair_takes_ripple_dashes_and_the_blue_fringe_too():
    drawing, render, water_ok, buildings = _scene()
    drawing[70:71, 70:74] = (240, 245, 245)  # a ripple dash the model drew (a 4 px hole in the blob)
    drawing[59, 60:100] = (140, 150, 156)  # an antialiased bluish edge row (S 0.10)
    drawing[80:92, 80:92] = BUILDING  # a real object inside (144 px): stays
    out = iw.repair(drawing, render, iw.find_blobs(drawing, render, water_ok, buildings))
    assert tuple(out[70, 71]) == GROUND and tuple(out[59, 70]) == GROUND
    assert tuple(out[85, 85]) == BUILDING
    assert not iw.water_like(out).any()


def test_blobs_on_nwi_wetlands_are_exempt():
    # Lower South Philly basins and mudflats: possibly real water missing
    # from NHD and PWD. A blob 20% or more inside an NWI wetland stays
    drawing, render, water_ok, buildings = _scene()
    wet = np.zeros(drawing.shape[:2], bool)
    wet[60:70, 60:100] = True  # 25% of the blob
    assert iw.find_blobs(drawing, render, water_ok, buildings, wetlands=wet)[0]["exempt"] == "NWI wetland"
    wet[:] = False
    wet[60:65, 60:100] = True  # 12.5%: just touching
    assert iw.find_blobs(drawing, render, water_ok, buildings, wetlands=wet)[0]["exempt"] is None


def test_flat_light_rectangles_are_missing_roofs_not_water():
    # Upper North: a gym's light-blue roof, its building missing from the
    # scene (rectangularity 0.88; aerial V 0.76, flat, gray)
    drawing, render, water_ok, buildings = _scene()
    render[60:100, 60:100] = (190, 194, 196)
    assert iw.find_blobs(drawing, render, water_ok, buildings)[0]["exempt"] == "roof-like (building missing)"
    # A roof section partly hidden behind a building drawn in front (rectangularity ~0.8), with vents
    drawing, render, water_ok, buildings = _scene()
    drawing[60:72, 88:100] = BUILDING  # a corner cut out by a foreground building
    render[60:100, 60:100] = (190, 194, 196)
    render[80:82, 64:96:4] = (120, 124, 126)  # vents
    assert iw.find_blobs(drawing, render, water_ok, buildings)[0]["exempt"] == "roof-like (building missing)"
    drawing, render, water_ok, buildings = _scene()
    render[60:100, 60:100] = (190, 194, 196)
    # The same rectangle over dark green turf (the South Philly field drawn as a pool) is water to fix
    render[60:100, 60:100] = (98, 112, 60)
    assert iw.find_blobs(drawing, render, water_ok, buildings)[0]["exempt"] is None
    # An irregular blob over a light flat aerial (a courtyard) is not a roof
    drawing, render, water_ok, buildings = _scene()
    drawing[60:100, 60:100] = GROUND
    yy, xx = np.mgrid[0:200, 0:200]
    blob = ((xx - 80) ** 2 + (yy - 80) ** 2 < 22 ** 2) & ~((xx > 80) & (yy > 80))  # a three-quarter disc
    drawing[blob] = POOL
    render[blob] = (190, 194, 196)
    assert iw.find_blobs(drawing, render, water_ok, buildings)[0]["exempt"] is None


def test_green_aerial_fills_with_the_drawings_green():
    # The turf field: the ring median was gray; where the aerial is clearly
    # green, the fill is the ring's green
    drawing, render, water_ok, buildings = _scene()
    drawing[100:110, :] = (70, 120, 60)  # drawn grass below the blob
    render[60:100, 60:100] = (98, 112, 60)
    out = iw.repair(drawing, render, iw.find_blobs(drawing, render, water_ok, buildings))
    assert tuple(out[80, 80]) == (70, 120, 60)
    # A non-green aerial keeps the ring's typical color
    render[60:100, 60:100] = (120, 112, 96)
    out = iw.repair(drawing, render, iw.find_blobs(drawing, render, water_ok, buildings))
    assert tuple(out[80, 80]) == GROUND


def test_held_blobs_are_logged_but_not_repaired():
    # Reviewed hold list (Stephen, Oct. 27): blobs we can't verify as invented
    # (lower South Philly mudflats, a real blue court, a light-blue roof) are
    # marked held with the reason, so repair leaves them as drawn
    from pixelmedia.invented_water import apply_holds

    blobs = [{"bbox": [10, 10, 30, 30], "area_px": 400, "exempt": None},
             {"bbox": [200, 200, 240, 240], "area_px": 1600, "exempt": None},
             {"bbox": [500, 500, 520, 520], "area_px": 400, "exempt": "city pool"}]
    holds = [{"bbox": [1100, 1100, 1300, 1300], "reason": "mudflat, unverified"}]
    out = apply_holds(blobs, gx=1000, gy=1000, holds=holds)  # blob 2's global center (1220, 1220) is held
    assert out[0]["exempt"] is None
    assert out[1]["exempt"] == "held: mudflat, unverified"
    assert out[2]["exempt"] == "city pool"  # existing exemptions are kept
    assert apply_holds(blobs, 0, 0, []) == blobs


def _hsv_rgb(h, s, v):
    import colorsys
    return [round(c * 255) for c in colorsys.hsv_to_rgb(h / 360, s, v)]


def test_turf_fill_uses_a_real_lawn_green():
    # The South Philly turf field came out gray-teal: the ring's "greens"
    # included a teal-gray (hue 157, sat 0.15). A real drawn lawn elsewhere in
    # the window is the right fill when the aerial under the blob is green
    from pixelmedia.invented_water import repair

    d = np.zeros((200, 200, 3), np.uint8)
    d[:] = _hsv_rgb(35, 0.30, 0.80)  # tan ground
    d[150:, :60] = _hsv_rgb(100, 0.45, 0.55)  # a drawn lawn elsewhere in the window
    d[60:110, 60:110] = _hsv_rgb(197, 0.37, 0.71)  # invented pool on the turf
    d[55:60, 60:110] = [136, 161, 152]  # teal-gray edge in the ring
    r = np.zeros_like(d)
    r[:] = _hsv_rgb(61, 0.38, 0.44)  # dormant turf in the aerial
    mask = np.zeros((200, 200), bool)
    mask[60:110, 60:110] = True
    out = repair(d, r, [{"bbox": [0, 0, 200, 200], "mask_bbox": mask, "exempt": None}])
    fill = out[85, 85].astype(int)
    assert fill[1] > fill[0] and fill[1] > fill[2], fill  # green dominant
    assert abs(fill.tolist()[0] - 136) > 20, "not the teal-gray"


def test_invented_lawn_in_a_paved_courtyard_is_found():
    # City Hall (v5): the AI drew grass in the paved courtyard. A courtyard is
    # a hole in ONE building's footprint (rowhouse block interiors are
    # separate backyards, real lawns); flagged only where the aerial is paving
    from pixelmedia.invented_water import courtyard_lawn

    d = np.zeros((300, 300, 3), np.uint8)
    d[:] = _hsv_rgb(30, 0.10, 0.60)  # paving
    b = np.zeros((300, 300), bool)
    b[50:250, 50:250] = True
    b[100:200, 100:200] = False
    holes = np.zeros((300, 300), bool)
    holes[100:200, 100:200] = True  # the footprint's courtyard hole
    d[120:180, 120:180] = _hsv_rgb(100, 0.50, 0.50)  # invented grass
    r = np.zeros_like(d)
    r[:] = _hsv_rgb(30, 0.08, 0.35)  # shadowed paving in the aerial
    blobs = courtyard_lawn(d, r, b, holes)
    assert len(blobs) == 1 and blobs[0]["bbox"][0] >= 100
    # A courtyard that is green, or dormant grass, in the aerial is left alone
    r2 = r.copy(); r2[100:200, 100:200] = _hsv_rgb(100, 0.45, 0.45)
    assert courtyard_lawn(d, r2, b, holes) == []
    r3 = r.copy(); r3[100:200, 100:200] = _hsv_rgb(48, 0.32, 0.45)
    assert courtyard_lawn(d, r3, b, holes) == []


def test_rowhouse_block_interior_is_not_a_courtyard():
    # 207 false flags on the first try: block interiors between separate
    # rowhouses, dormant brown in the March aerial, correctly drawn green
    from pixelmedia.invented_water import courtyard_lawn

    d = np.zeros((300, 300, 3), np.uint8)
    d[:] = _hsv_rgb(30, 0.10, 0.60)
    b = np.zeros((300, 300), bool)
    b[50:250, 50:250] = True
    b[100:200, 100:200] = False  # enclosed by houses, but no footprint hole
    d[120:180, 120:180] = _hsv_rgb(100, 0.50, 0.50)
    r = np.zeros_like(d); r[:] = _hsv_rgb(30, 0.08, 0.35)
    assert courtyard_lawn(d, r, b, np.zeros((300, 300), bool)) == []


def test_whole_connected_lawn_in_a_courtyard_is_repaired():
    # City Hall: the footprint hole covered only part of the drawn grass
    # (1,105 px flagged of a larger patch). Once a hole confirms the
    # courtyard, the whole connected green patch on open ground goes
    from pixelmedia.invented_water import courtyard_lawn

    d = np.zeros((300, 300, 3), np.uint8)
    d[:] = _hsv_rgb(30, 0.10, 0.60)
    b = np.zeros((300, 300), bool)
    b[50:250, 50:250] = True
    b[80:220, 80:220] = False
    holes = np.zeros((300, 300), bool)
    holes[150:200, 150:200] = True  # smaller than the visible courtyard
    d[90:210, 90:210] = _hsv_rgb(100, 0.50, 0.50)
    d[90:150, 90:150] = _hsv_rgb(110, 0.30, 0.25)  # darker shaded grass, outside the strict band
    r = np.zeros_like(d); r[:] = _hsv_rgb(30, 0.08, 0.35)
    blobs = courtyard_lawn(d, r, b, holes)
    assert len(blobs) == 1 and blobs[0]["area_px"] > 120 * 120 * 0.9
    assert blobs[0]["mask_bbox"].sum() > 120 * 120 * 0.9  # the dark grass too


def test_courtyard_open_to_the_street_leaves_parks_alone():
    # Open ground is one component when the courtyard opens onto the street;
    # a park across the street must keep its green
    from pixelmedia.invented_water import courtyard_lawn

    d = np.zeros((400, 400, 3), np.uint8)
    d[:] = _hsv_rgb(30, 0.10, 0.60)
    b = np.zeros((400, 400), bool)
    b[50:250, 50:250] = True
    b[100:200, 100:200] = False
    b[140:160, 200:250] = False  # a passage to the street
    holes = np.zeros((400, 400), bool); holes[100:200, 100:200] = True
    d[110:190, 110:190] = _hsv_rgb(100, 0.50, 0.50)  # invented grass
    d[300:390, 300:390] = _hsv_rgb(100, 0.50, 0.50)  # a real park across the street
    r = np.zeros_like(d); r[:] = _hsv_rgb(30, 0.08, 0.35)
    blobs = courtyard_lawn(d, r, b, holes)
    assert len(blobs) == 1 and blobs[0]["bbox"][2] <= 250


def test_repair_covers_the_whole_pond_including_its_drawn_shore():
    # Roxborough's field pond (Nov. 4): the center was refilled but the dark
    # navy shore outline, interior dark-blue patches and big ripple dashes
    # stayed. The repair must take the blob's full extent.
    import colorsys

    import numpy as np

    from pixelmedia import invented_water as iw

    def rgb(h, s, v):
        return [round(c * 255) for c in colorsys.hsv_to_rgb(h / 360, s, v)]

    lawn, fill, navy, darkp, dash = rgb(100, 0.45, 0.6), rgb(205, 0.4, 0.65), rgb(212, 0.55, 0.26), rgb(208, 0.45, 0.40), [235, 240, 245]
    d = np.zeros((160, 160, 3), np.uint8); d[:] = lawn
    yy, xx = np.mgrid[:160, :160]
    r = np.hypot(yy - 80, xx - 80)
    d[r < 50] = navy  # 7 px shore outline
    d[r < 43] = fill
    d[(r < 20) & (xx < 80)] = darkp  # a darker patch inside, outside WATER_BAND
    d[60:63, 70:100] = dash  # a 90 px ripple dash (bigger than HOLE_FILL_PX)
    render = np.zeros_like(d); render[:] = lawn
    mask = iw.water_like(d) & (r < 50)
    ys, xs = np.nonzero(mask)
    blob = {"area_px": int(mask.sum()), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "mask_bbox": mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1], "exempt": None, "kind": "invented water"}
    out = iw.repair(d, render, [blob])
    h, s, v = iw._hsv(out)
    blue = (h >= 180) & (h <= 222) & (s >= 0.08)
    assert not blue[r < 52].any(), int(blue[r < 52].sum())
    assert np.array_equal(out[r > 64], d[r > 64])  # lawn beyond the reach untouched


# --- paving stays paving -----------------------------------------------------
# Media, the first drawing (the plain model, no style file): both blobs the
# repair found were paving the model had drawn blue-gray, neither was water.
# The drive of frame_09_03 was filled lawn green 117/175/72 with a thin slate
# outline left; the car park of frame_04_05 flat 147/151/151 in a jagged
# outline. Colors as measured at the drive
LAWN = (120, 194, 74)  # drawn lawn round the drive
SLATE = (98, 117, 129)  # the drive as drawn: S 0.24, V 0.51, inside WATER_BAND
SLATE_GRAY = (113, 113, 113)  # its own luminance without the color
RIM = (91, 129, 96)  # the model's soft edge between the two
ROAD = (134, 139, 139)  # paving the drawing uses near it
MARK = (200, 200, 200)  # something the model drew on the paving
PAVING_RENDER = (118, 119, 120)
LAWN_RENDER = (98, 112, 60)
LUMA = np.array([0.299, 0.587, 0.114])


def _mix(a, b, share):
    return tuple(int(round(x * share + y * (1 - share))) for x, y in zip(a, b))


def _drive(color=SLATE, rim=RIM, road=True, lawn_half=False):
    """A paved drive through a lawn (render: gray between green), drawn in
    `color` with the model's soft rim and a marking on it. road: a gray road
    joins it at the right end (ROAD, or the color given). lawn_half: its
    right half lies on lawn in the render. Returns (drawing, render, the
    drive's pixels)."""
    h, w = 200, 240
    drawing = np.zeros((h, w, 3), np.uint8)
    drawing[:] = LAWN
    render = np.zeros_like(drawing)
    render[:] = LAWN_RENDER
    drive = np.zeros((h, w), bool)
    drive[60:100, 40:160] = True  # 4,800 px
    drawing[59:101, 39:161] = rim
    drawing[drive] = color
    drawing[78:82, 60:140] = MARK  # 320 px: a hole in the blob, pale like a ripple dash
    render[drive] = PAVING_RENDER
    if lawn_half:
        render[60:100, 100:160] = LAWN_RENDER
    if road:
        drawing[70:90, 160:240] = ROAD if road is True else road
        render[70:90, 160:240] = PAVING_RENDER
    return drawing, render, drive


def _found(drawing, render):
    nothing = np.zeros(drawing.shape[:2], bool)
    return iw.find_blobs(drawing, render, nothing, nothing)


def _outline_px(out, region):
    """Pixels in the 3 px round `region` darker by more than 10 levels than
    both the region and the ground beyond: an outline left standing."""
    lum = out.astype(float) @ LUMA
    band = iw._grow(region, 3) & ~region
    beyond = iw._grow(region, 9) & ~iw._grow(region, 4)
    return int((band & (lum < min(np.median(lum[region]), np.median(lum[beyond])) - 10)).sum())


def test_a_blue_cast_on_paving_loses_its_color_and_stays_paving():
    drawing, render, drive = _drive()
    (blob,) = _found(drawing, render)
    assert blob["exempt"] is None and blob["area_px"] == 4800 - 320
    out = iw.repair(drawing, render, [blob])
    slate = (drawing == SLATE).all(-1)
    assert {tuple(c) for c in out[slate]} == {SLATE_GRAY}, "the model's own tone, gray"
    assert not iw._lawn_green(out[drive]).any(), "it was filled with the ring's color: lawn"
    # nothing else changes: the marking on the paving, the rim, the lawn and the road stay as drawn
    assert np.array_equal(out[~slate], drawing[~slate])
    # no outline: nothing bluish is left, and the rim is no darker than the paving it bounds
    assert not iw._band(out, iw.SHORE_BAND).any()
    assert _outline_px(out, drive) == 0
    # the car park of frame_04_05, drawn 103/118/132 over a render of 84/88/96, 27 levels lighter
    drawing, render, drive = _drive(color=(103, 118, 132))
    render[drive] = (84, 88, 96)
    out = iw.repair(drawing, render, _found(drawing, render))
    assert tuple(out[65, 50]) == (115, 115, 115) and tuple(out[80, 100]) == MARK


def test_the_log_does_not_call_a_cast_on_paving_invented_water():
    # scripts/10_repaint_water.py logs each blob's "kind" and takes "invented water" where there is none
    drawing, render, _ = _drive()
    assert [b.get("kind") for b in _found(drawing, render)] == [iw.PAVING_CAST]
    drawing, render, _ = _drive(color=POOL)  # a pool painted on the same paving is invented water
    assert [b.get("kind") for b in _found(drawing, render)] == [None]
    drawing, render, _ = _drive()
    render[:] = LAWN_RENDER  # the same blue-gray on a lawn too
    assert [b.get("kind") for b in _found(drawing, render)] == [None]


def test_the_repair_as_it_was_is_reachable_and_made_the_drive_lawn():
    # paving=False: the ring's median decides alone, and the ring of a drive through a lawn is lawn
    drawing, render, drive = _drive()
    out = iw.repair(drawing, render, _found(drawing, render), paving=False)
    assert {tuple(c) for c in out[drive]} == {LAWN}  # the marking with it, as a ripple dash
    assert _outline_px(out, drive) > 100, "and the rim stood as a slate line round the lawn"
    rim = (drawing == RIM).all(-1)
    assert np.array_equal(out[rim], drawing[rim])


POOL_RIM = _mix(POOL, LAWN, 0.5)  # the same soft edge round a pool
POOL_GRAY = (150, 150, 150)  # 114/163/181 without its color


def test_a_pool_painted_on_paving_is_filled_with_paving_not_lawn_and_its_rim_goes():
    # Water features on paving (a pool color, ripple dashes) are an invented pool: filled flat as before.
    # But the ring's typical color is lawn here, and paving must stay paving: the fill is the pool's own
    # tone as gray. (Until the review of Nov. 25 it was the road's 134/139/139 beside it, 16 levels off:
    # the same rule took a roof's gray beside a house, R-water-02; the next tests say when a road is taken)
    drawing, render, drive = _drive(color=POOL, rim=POOL_RIM)
    (blob,) = _found(drawing, render)
    assert blob["exempt"] is None
    out = iw.repair(drawing, render, [blob])
    assert {tuple(c) for c in out[drive]} == {POOL_GRAY}  # flat: the pale marking was a ripple dash
    rim = (drawing == POOL_RIM).all(-1)
    assert rim.sum() > 300 and {tuple(c) for c in out[rim]} == {POOL_GRAY}, "the soft rim is taken with it"
    # no outline round the paving: the drive with the road it joins, which stays 12.5 levels darker than it
    road = (drawing == ROAD).all(-1)
    assert _outline_px(out, drive | road) == 0 and not iw.water_like(out).any()
    assert np.array_equal(out[road], drawing[road])
    lawn = (drawing == LAWN).all(-1)
    assert np.array_equal(out[lawn], drawing[lawn])
    # as it was: lawn in the drive's place, the rim left
    was = iw.repair(drawing, render, [blob], paving=False)
    assert {tuple(c) for c in was[drive]} == {LAWN} and np.array_equal(was[rim], drawing[rim])


def test_a_pool_on_paving_with_no_paving_near_takes_its_own_tone_as_gray():
    # A pad in the middle of a lawn: the ring holds no gray to copy
    drawing, render, drive = _drive(color=POOL, rim=POOL_RIM, road=False)
    out = iw.repair(drawing, render, _found(drawing, render))
    assert {tuple(c) for c in out[drive]} == {(150, 150, 150)}  # 114/163/181 without its color
    assert not iw._lawn_green(out[drive]).any()


@pytest.mark.parametrize("color, paving", [(SLATE, SLATE_GRAY), (POOL, (150, 150, 150))])
def test_a_blob_half_on_paving_and_half_on_lawn_is_repaired_by_halves(color, paving):
    # The render shows paving under the left half and lawn under the right: each half gets its own ground.
    # The road joins at the right end, beside the lawn half, so the paving half has no gray near it
    drawing, render, drive = _drive(color=color, rim=_mix(color, LAWN, 0.7), lawn_half=True)
    blobs = _found(drawing, render)
    out = iw.repair(drawing, render, blobs)
    drawn = (drawing == color).all(-1)
    left, right = drawn.copy(), drawn.copy()
    left[:, 98:], right[:, :102] = False, False  # the join follows the render to within 2 px
    assert {tuple(c) for c in out[left]} == {paving}, "paving where the render shows paving"
    assert {tuple(c) for c in out[right]} == {LAWN}, "lawn where the render shows lawn, as before"
    assert not iw.water_like(out).any()
    # as it was, one color for the whole blob, and the paving half came out lawn
    was = iw.repair(drawing, render, blobs, paving=False)
    assert {tuple(c) for c in was[drawn]} == {LAWN}


def test_invented_water_on_a_lawn_is_repaired_as_before():
    # The render under the blob is lawn: the paving rule has nothing to say, with or without it the same
    drawing, render, drive = _drive(color=POOL, rim=POOL_RIM)
    render[:] = LAWN_RENDER
    (blob,) = _found(drawing, render)
    out = iw.repair(drawing, render, [blob])
    assert np.array_equal(out, iw.repair(drawing, render, [blob], paving=False))
    assert {tuple(c) for c in out[drive]} == {LAWN}
    # the same for the parent's ponds: the turf field and the pond with its drawn shore
    d = np.zeros((200, 200, 3), np.uint8)
    d[:] = _hsv_rgb(35, 0.30, 0.80)
    d[150:, :60] = _hsv_rgb(100, 0.45, 0.55)
    d[60:110, 60:110] = _hsv_rgb(197, 0.37, 0.71)
    r = np.zeros_like(d)
    r[:] = _hsv_rgb(61, 0.38, 0.44)
    mask = np.zeros((200, 200), bool)
    mask[60:110, 60:110] = True
    turf = [{"bbox": [0, 0, 200, 200], "mask_bbox": mask, "exempt": None}]
    assert np.array_equal(iw.repair(d, r, turf), iw.repair(d, r, turf, paving=False))


def test_a_courtyard_lawn_and_a_held_blob_are_untouched_by_the_paving_rule():
    from pixelmedia.invented_water import courtyard_lawn

    d = np.zeros((300, 300, 3), np.uint8)
    d[:] = _hsv_rgb(30, 0.10, 0.60)
    b = np.zeros((300, 300), bool)
    b[50:250, 50:250] = True
    b[100:200, 100:200] = False
    holes = np.zeros((300, 300), bool)
    holes[100:200, 100:200] = True
    d[120:180, 120:180] = _hsv_rgb(100, 0.50, 0.50)
    r = np.zeros_like(d)
    r[:] = _hsv_rgb(30, 0.08, 0.35)  # paving in the render, and the blob is the lawn drawn on it
    blobs = courtyard_lawn(d, r, b, holes)
    out = iw.repair(d, r, blobs)
    assert np.array_equal(out, iw.repair(d, r, blobs, paving=False))
    assert tuple(out[150, 150]) == tuple(_hsv_rgb(30, 0.10, 0.60))
    # a held blob stays as drawn, cast or not
    drawing, render, _ = _drive()
    held = iw.apply_holds(_found(drawing, render), 0, 0, [{"bbox": [0, 0, 240, 200], "reason": "reviewed"}])
    assert held[0]["exempt"] == "held: reviewed" and np.array_equal(iw.repair(drawing, render, held), drawing)


def test_the_paved_part_of_a_blob_is_judged_in_pieces_big_enough_to_be_blobs():
    full = np.zeros((120, 200), bool)
    full[20:100, 20:180] = True
    render = np.zeros((120, 200, 3), np.uint8)
    render[:] = LAWN_RENDER  # lawn right beside the blob does not count: only the render under it
    render[full] = PAVING_RENDER
    assert np.array_equal(iw._paved(render, full), full)
    # a parked car in the photo (15 x 15 px of red) is not a piece of its own
    render[50:65, 60:75] = (170, 40, 40)
    assert np.array_equal(iw._paved(render, full), full)
    # a lawn of 80 x 60 px under the right end is
    render[20:100, 120:180] = LAWN_RENDER
    paved = iw._paved(render, full)
    assert paved[:, :118].sum() == 80 * 98 and not paved[:, 122:].any()
    # and paving under a small corner of a blob on a lawn (10 x 10 px) is not
    render[full] = LAWN_RENDER
    render[20:30, 20:30] = PAVING_RENDER
    assert not iw._paved(render, full).any()
    # two halves that are both too small to be blobs (15 x 20 px each): the larger kind takes it all
    small = np.zeros((120, 200), bool)
    small[40:60, 40:70] = True
    render[:] = LAWN_RENDER
    render[40:60, 40:58] = PAVING_RENDER
    assert np.array_equal(iw._paved(render, small), small)
    render[40:60, 50:58] = LAWN_RENDER
    assert not iw._paved(render, small).any()
    # a blob no larger than the least area itself (a finder called with a smaller one, as the training-set
    # filter does at reduced scale): judged whole
    tiny = np.zeros((120, 200), bool)
    tiny[40:55, 40:60] = True  # 300 px in a box of 300
    render[:] = PAVING_RENDER
    assert np.array_equal(iw._paved(render, tiny), tiny)
    d = np.zeros((120, 200, 3), np.uint8)
    d[:] = LAWN
    d[tiny] = SLATE
    nothing = np.zeros((120, 200), bool)
    (blob,) = iw.find_blobs(d, render, nothing, nothing, min_area=100)
    assert blob["area_px"] == 300 and "kind" not in blob  # too small to be judged a cast
    assert {tuple(c) for c in iw.repair(d, render, [blob])[tiny]} == {SLATE_GRAY}  # lawn over paving: own tone


def test_a_cast_is_a_weak_tint_whose_tone_stays_near_the_render():
    def cast(drawn, rendered, px=900):
        d = np.zeros((30, px // 30, 3), np.uint8)
        d[:] = drawn
        r = np.zeros_like(d)
        r[:] = rendered
        return iw._is_cast(d, r, np.ones(d.shape[:2], bool))

    assert cast(SLATE, PAVING_RENDER)  # Media's drive: S 0.24, 6 levels darker than its render
    assert cast((103, 118, 132), (84, 88, 96))  # Media's car park: S 0.21, 27 levels lighter
    assert cast((111, 122, 143), (74, 77, 83))  # paving in a lot of frame_06_04: 43 lighter, the most seen
    assert not cast(POOL, (100, 98, 96))  # the City Hall pool: S 0.37
    assert not cast((107, 158, 161), (95, 103, 105))  # Media's teal pool on a shaded drive: S 0.34
    assert not cast((178, 244, 251), (97, 99, 96))  # a pale pool, S 0.29: 130 levels lighter than the ground
    assert not cast(SLATE, PAVING_RENDER, px=390)  # too small a piece to judge (MIN_AREA_PX)
    # one case on each side of the two limits (the review of Nov. 25: a limit of S 0.26 or of 100 levels
    # passed every test)
    assert cast((94, 116, 130), PAVING_RENDER) and not cast((88, 114, 130), PAVING_RENDER)  # S 0.277 and 0.323
    assert cast(SLATE, (58, 58, 58)) and not cast(SLATE, (48, 48, 48))  # 55 and 65 levels lighter than the render


# --- the repair's by-parts path, after the review of Nov. 25 ----------------------------------------------
# (R-water-01, -02, -04, -05, -06 of the review of round C2, and the small changes of R-water-09 that no
# test noticed)
def _lot(color, lot_render, island_render):
    """A car park of 120 x 100 px in a lawn, drawn in `color` all over; under its middle, 30 px or more from
    every edge, the render shows an island of 40 x 30 px of another ground. Returns (drawing, render, the
    lot's pixels, the island's)."""
    drawing = np.full((160, 200, 3), LAWN, np.uint8)
    render = np.full((160, 200, 3), LAWN_RENDER, np.uint8)
    lot = np.zeros((160, 200), bool)
    lot[30:130, 40:160] = True
    island = np.zeros_like(lot)
    island[65:95, 80:120] = True
    drawing[lot] = color
    render[lot] = lot_render
    render[island] = island_render
    return drawing, render, lot, island


def test_a_lawn_island_inside_a_cast_is_filled_from_the_blobs_ring():
    # A planted island in a car park the model drew blue-gray all over. The rest of the blob surrounds the
    # island, so it has no ring of its own, and it was passed over: 1,188 px of blue-gray stayed in gray paving
    drawing, render, lot, island = _lot(SLATE, PAVING_RENDER, LAWN_RENDER)
    (blob,) = _found(drawing, render)
    assert blob["kind"] == iw.PAVING_CAST
    out = iw.repair(drawing, render, [blob])
    assert not iw._band(out, iw.SHORE_BAND).any(), "blue-gray is left where the render shows the island"
    inside = np.zeros_like(lot)
    inside[67:93, 82:118] = True  # the join follows the render to within 2 px
    assert {tuple(c) for c in out[inside]} == {LAWN}, "the island takes the lawn round the car park"
    assert {tuple(c) for c in out[lot & ~iw._grow(island, 2)]} == {SLATE_GRAY}
    assert np.array_equal(out[~lot], drawing[~lot])
    assert np.array_equal(iw.repair(drawing, render, [blob], paving=False)[lot], np.full((12000, 3), LAWN))


def test_a_paved_island_inside_a_pool_on_a_lawn_becomes_paving():
    # The other way round: a pool drawn on a lawn, a patio under its middle. The patio kept the pool's blue
    drawing, render, lot, island = _lot(POOL, LAWN_RENDER, PAVING_RENDER)
    (blob,) = _found(drawing, render)
    out = iw.repair(drawing, render, [blob])
    assert not iw.water_like(out).any(), "pool blue is left where the render shows the patio"
    inside = np.zeros_like(lot)
    inside[68:92, 83:117] = True
    assert {tuple(c) for c in out[inside]} == {POOL_GRAY}, "no paving in the blob's ring: the patio's own tone"
    assert {tuple(c) for c in out[lot & ~island]} == {LAWN}
    assert np.array_equal(out[~lot], drawing[~lot])


@pytest.mark.parametrize("built, built_render", [((70, 72, 76), (92, 94, 97)),       # a dark gray roof
                                                 ((97, 94, 82), (120, 116, 108))])   # a taupe wall
def test_a_pool_on_a_pad_beside_a_house_does_not_take_the_houses_color(built, built_render):
    # A paved pad in a lawn, a house 4 px north of it: the only gray in the pad's ring is the house, which the
    # repair cannot tell from paving (it has no building mask). The pad came out 70/72/76, the roof's color
    drawing = np.full((160, 200, 3), LAWN, np.uint8)
    render = np.full((160, 200, 3), LAWN_RENDER, np.uint8)
    pad, house = np.zeros((160, 200), bool), np.zeros((160, 200), bool)
    pad[70:110, 60:140] = True
    house[30:66, 50:150] = True
    drawing[pad], render[pad] = POOL, PAVING_RENDER
    drawing[house], render[house] = built, built_render
    (blob,) = iw.find_blobs(drawing, render, np.zeros_like(pad), iw._grow(house, 2))
    out = iw.repair(drawing, render, [blob])
    assert {tuple(c) for c in out[pad]} == {POOL_GRAY}
    assert np.array_equal(out[~pad], drawing[~pad])


@pytest.mark.parametrize("road, fill", [((147, 152, 152), (147, 152, 152)),  # 3 levels from the pool's 150
                                        ((144, 149, 149), (144, 149, 149)),  # 6 levels: PAVING_NEAR, the same paving
                                        ((143, 148, 148), POOL_GRAY),        # 7 levels: another tone
                                        (ROAD, POOL_GRAY)])                  # 16 levels
def test_a_pool_on_paving_takes_the_gray_beside_it_only_where_that_is_its_own_tone(road, fill):
    drawing, render, drive = _drive(color=POOL, rim=POOL_RIM, road=road)
    out = iw.repair(drawing, render, _found(drawing, render))
    assert {tuple(c) for c in out[drive]} == {fill}
    assert not iw._lawn_green(out[drive]).any() and not iw.water_like(out).any()


def test_two_windows_on_one_pool_choose_one_gray():
    # The invented-water pass repairs window by window (a frame with its halo). A pool on a paved strip longer
    # than a window, a gray road at its left end: the window that sees the road filled the strip 134/139/139,
    # the next one 150/150/150, a step of 12.5 levels along the frame border (R-water-05)
    drawing = np.full((120, 700, 3), LAWN, np.uint8)
    render = np.full((120, 700, 3), LAWN_RENDER, np.uint8)
    drawing[30:90, 40:], render[30:90, 40:] = POOL, PAVING_RENDER
    drawing[50:70, :40], render[50:70, :40] = ROAD, PAVING_RENDER
    left, right = (slice(None), slice(0, 400)), (slice(None), slice(300, 700))
    a = iw.repair(drawing[left], render[left], _found(drawing[left], render[left]))
    b = iw.repair(drawing[right], render[right], _found(drawing[right], render[right]))
    assert np.array_equal(a[:, 300:], b[:, :100]), "the two windows differ where they overlap"
    for strip in (a[30:90, 40:], b[30:90]):
        assert {tuple(c) for c in strip.reshape(-1, 3)} == {POOL_GRAY}


def test_a_blob_with_an_empty_mask_is_passed_over():
    # The finder makes none, a caller that builds blobs by hand can: no ValueError, and the others are repaired
    drawing, render, drive = _drive()
    empty = {"area_px": 0, "bbox": [10, 10, 30, 30], "mask_bbox": np.zeros((20, 20), bool), "exempt": None}
    assert np.array_equal(iw.repair(drawing, render, [empty]), drawing)
    assert np.array_equal(iw.repair(drawing, render, [empty], paving=False), drawing)
    blobs = _found(drawing, render)
    assert np.array_equal(iw.repair(drawing, render, [empty, *blobs]), iw.repair(drawing, render, blobs))


def test_on_a_cast_things_of_another_color_keep_it_and_its_pale_fringe_goes_gray():
    # A car park drawn blue-gray with things on it. Each thing under 64 px is in the blob's mask as a filled
    # hole (the finder takes it for a ripple dash) and went gray with the cast: 144 of 192 px lost their color
    drawing = np.full((160, 200, 3), LAWN, np.uint8)
    render = np.full((160, 200, 3), LAWN_RENDER, np.uint8)
    lot = np.zeros((160, 200), bool)
    lot[30:130, 40:160] = True
    drawing[lot] = SLATE
    render[29:130, 40:160] = PAVING_RENDER
    small = np.zeros_like(lot)
    # a yellow line, a red car part, a shrub, a white dash: 48 px each
    for k, color in enumerate([(230, 200, 60), (190, 50, 45), (60, 150, 70), (245, 245, 245)]):
        drawing[45 + 15 * k:48 + 15 * k, 60 + 20 * k:76 + 20 * k] = color
        small[45 + 15 * k:48 + 15 * k, 60 + 20 * k:76 + 20 * k] = True
    marking = np.zeros_like(lot)
    marking[110:114, 60:140] = True  # 320 px, a hole of its own: a pale line ...
    drawing[marking] = MARK
    drawing[110:114, 60:90] = (230, 200, 60)  # ... with a yellow end
    fringe = np.zeros_like(lot)
    fringe[29, 40:160] = True  # the blob's antialiased edge on the paving: pale, bluish, not water-colored
    drawing[fringe] = (140, 150, 156)
    (blob,) = _found(drawing, render)
    assert blob["kind"] == iw.PAVING_CAST and blob["area_px"] == 12000 - 320
    assert blob["mask_bbox"][small[30:130, 40:160]].all() and not blob["mask_bbox"][marking[30:130, 40:160]].any()
    out = iw.repair(drawing, render, [blob])
    assert np.array_equal(out[small], drawing[small]), "a line, a car or a shrub on the paving lost its color"
    assert np.array_equal(out[marking], drawing[marking]), "so did a marking the blob does not hold"
    assert {tuple(c) for c in out[fringe]} == {(148, 148, 148)}, "the fringe kept its blue"
    slate = (drawing == SLATE).all(-1)
    assert {tuple(c) for c in out[slate]} == {SLATE_GRAY} and not iw._band(out, iw.SHORE_BAND).any()
    assert np.array_equal(out[~(slate | fringe)], drawing[~(slate | fringe)])


def test_a_pool_half_on_paving_with_paving_round_it_is_filled_flat_as_before():
    # The paving rule only steps in where the flat fill would be a lawn green. A pool on a plaza, 40% of it
    # over a planted bed in the render: the ring is the plaza's gray, and the whole pool takes it, as it did
    drawing = np.full((200, 200, 3), ROAD, np.uint8)
    render = np.full((200, 200, 3), PAVING_RENDER, np.uint8)
    drawing[150:190, :60] = LAWN  # a lawn elsewhere in the window, far from the ring
    render[150:190, :60] = LAWN_RENDER
    pool = np.zeros((200, 200), bool)
    pool[60:100, 40:140] = True
    drawing[pool] = POOL
    render[60:100, 100:140] = LAWN_RENDER
    (blob,) = _found(drawing, render)
    assert 2000 < iw._paved(render, pool).sum() < 2600, "the scene: both grounds lie under the pool"
    out = iw.repair(drawing, render, [blob])
    assert {tuple(c) for c in out[pool]} == {ROAD}
    assert np.array_equal(out, iw.repair(drawing, render, [blob], paving=False))


def test_scan_and_repair_belong_inside_the_same_scan_settings():
    # The cast rule reads the module's least area when it runs. 300 px of blue-gray paving with a white dash
    # on it, found from 100 px: a cast while the settings last (the dash stays), too small to be judged one
    # afterwards (filled flat by parts, the dash with it), and no cast for a finder handed the least area itself
    d = np.full((120, 200, 3), LAWN, np.uint8)
    r = np.full((120, 200, 3), PAVING_RENDER, np.uint8)
    d[40:55, 40:60] = SLATE
    d[47, 44:50] = (245, 245, 245)
    nothing = np.zeros((120, 200), bool)
    with iw.scan_settings(min_area=100):
        (blob,) = iw.find_blobs(d, r, nothing, nothing)
        assert blob["kind"] == iw.PAVING_CAST
        inside = iw.repair(d, r, [blob])
    after = iw.repair(d, r, [blob])
    assert {tuple(c) for c in inside[40:55, 40:60].reshape(-1, 3)} == {SLATE_GRAY, (245, 245, 245)}
    assert {tuple(c) for c in after[40:55, 40:60].reshape(-1, 3)} == {SLATE_GRAY}
    (by_argument,) = iw.find_blobs(d, r, nothing, nothing, min_area=100)
    assert "kind" not in by_argument


def test_scan_settings_last_for_a_dry_run_only():
    # A teal pool (hue 184, as Media's) of 300 px on a lawn: outside the parent's band and under its least area
    d = np.zeros((120, 120, 3), np.uint8)
    d[:] = LAWN
    d[40:55, 40:60] = (107, 158, 161)
    r = np.zeros_like(d)
    r[:] = LAWN_RENDER
    band, area = dict(iw.WATER_BAND), iw.MIN_AREA_PX
    assert _found(d, r) == []
    with iw.scan_settings(band={"h": (178, 215)}):
        assert _found(d, r) == []  # 300 px: still too small
    with iw.scan_settings(band={"h": (178, 215)}, min_area=250):
        assert iw.WATER_BAND == {**band, "h": (178.0, 215.0)} and iw.MIN_AREA_PX == 250
        (blob,) = _found(d, r)
        assert blob["area_px"] == 300 and blob["exempt"] is None
    assert iw.WATER_BAND == band and iw.MIN_AREA_PX == area == 400 and _found(d, r) == []
    with pytest.raises(RuntimeError):
        with iw.scan_settings(min_area=10):
            raise RuntimeError("a scan that fails")
    assert iw.MIN_AREA_PX == 400, "put back when the scan fails too"


def test_a_cast_found_with_a_wider_band_loses_its_color_too():
    # Hue 178 is outside SHORE_BAND, the repair's own measure of bluish: the blob's own pixels go all the same
    teal = (120, 153, 152)  # hue 178.2, S 0.22, 24 levels lighter than the render
    assert not iw._band(np.array([[teal]], np.uint8), iw.SHORE_BAND).any()
    drawing, render, drive = _drive(color=teal, rim=_mix(teal, LAWN, 0.7))
    assert _found(drawing, render) == []
    with iw.scan_settings(band={"h": (178, 215)}):
        (blob,) = _found(drawing, render)
    assert blob["kind"] == iw.PAVING_CAST
    out = iw.repair(drawing, render, [blob])
    drawn = (drawing == teal).all(-1)
    assert drawn.sum() == 4800 - 320 and (out[drawn].max(-1) == out[drawn].min(-1)).all(), "gray, every pixel"
    assert np.array_equal(out[~drawn], drawing[~drawn])


def test_a_cast_of_two_blues_found_with_a_wider_band_goes_gray_all_over():
    # Media's car park under the dry run's band (hue from 178): blue-gray of hue 209 with teal of hue 178 in
    # it, 31 degrees apart, the teal outside SHORE_BAND. Both are the blob's own, whatever the settings are
    # when the repair runs; the shrub of hue 127 on it is a thing of another color and stays
    slate, teal, shrub = (103, 118, 132), (136, 170, 169), (60, 150, 70)
    drawing, render, drive = _drive(color=slate, rim=_mix(slate, LAWN, 0.7))
    drawing[62:70, 50:90] = teal  # 320 px
    drawing[90:93, 60:76] = shrub  # 48 px: in the blob's mask as a filled hole
    with iw.scan_settings(band={"h": (178, 215)}):
        (blob,) = _found(drawing, render)
    assert blob["kind"] == iw.PAVING_CAST and blob["area_px"] == 4800 - 320
    out = iw.repair(drawing, render, [blob])  # after the block: the parent's band, 30 degrees wide
    blue = (drawing == slate).all(-1) | (drawing == teal).all(-1)
    assert (out[blue].max(-1) == out[blue].min(-1)).all(), "gray, every pixel of the two blues"
    assert np.array_equal(out[~blue], drawing[~blue])


def test_the_dry_scan_takes_another_band_for_its_run_and_says_which(tmp_path, monkeypatch):
    # scripts/10b_scan_invented_water.py --hue, --sat, --value, --min-area: a report with a wider band, while
    # the repaint keeps the parent's numbers
    import importlib.util
    import json
    import sys

    from pixelmedia.projection import REPO_ROOT

    spec = importlib.util.spec_from_file_location("scan10b", REPO_ROOT / "scripts" / "10b_scan_invented_water.py")
    scan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scan)
    parent = {"h": (185.0, 215.0), "s": (0.18, 0.60), "v": (0.44, 0.85)}
    assert iw.WATER_BAND == parent and iw.MIN_AREA_PX == 400, "the defaults are the parent's"
    seen = []

    def scan_area(name, args):  # in place of the pipeline: what would the finder look with?
        seen.append((name, dict(iw.WATER_BAND), iw.MIN_AREA_PX))
        return []

    monkeypatch.setattr(scan, "scan_area", scan_area)

    def run(*options):
        seen.clear()
        monkeypatch.setattr(sys, "argv", ["10b", "--areas", "a,b", "--prompt", "run1", "--out", str(tmp_path),
                                          *options])
        scan.main()
        return json.loads((tmp_path / "settings.json").read_text())

    settings = run("--hue", "178,215", "--value", "0.44,0.92", "--min-area", "150")
    wide = {**parent, "h": (178.0, 215.0), "v": (0.44, 0.92)}
    assert seen == [("a", wide, 150), ("b", wide, 150)], "both areas are scanned with the band asked for"
    assert settings["band"] == {k: list(v) for k, v in wide.items()} and settings["min_area_px"] == 150
    assert iw.WATER_BAND == parent and iw.MIN_AREA_PX == 400, "and nothing of it stays"
    settings = run()
    assert seen == [("a", parent, 400), ("b", parent, 400)] and settings["min_area_px"] == 400
    assert json.loads((tmp_path / "blobs.json").read_text()) == []
    with pytest.raises(SystemExit, match="lo,hi"):
        run("--sat", "0.6,0.18")


def _script(name):
    import importlib.util

    from pixelmedia.projection import REPO_ROOT

    spec = importlib.util.spec_from_file_location("script_" + name.split("_")[0], REPO_ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("text", ["178", "178,", "185,200,215", "low,high", ","])
def test_a_band_that_is_not_two_numbers_ends_in_the_dry_scans_own_message(tmp_path, monkeypatch, text):
    # --hue 178 (one number) ended in a traceback: ValueError, not enough values to unpack
    import sys

    scan = _script("10b_scan_invented_water.py")
    monkeypatch.setattr(scan, "scan_area", lambda name, args: [])
    monkeypatch.setattr(sys, "argv", ["10b", "--areas", "a", "--prompt", "run1", "--out", str(tmp_path), "--hue", text])
    with pytest.raises(SystemExit, match=f"a band is lo,hi with lo below hi, not {text!r}"):
        scan.main()
    assert iw.WATER_BAND["h"] == (185.0, 215.0) and not (tmp_path / "blobs.json").exists()


def test_the_style_comparison_does_not_count_a_cast_on_paving_as_invented_water():
    # scripts/24_style_compare.py reads the repaint's report.json: its column "Invented water" counted every
    # blob that was not exempt, paving that only lost a blue cast among them
    style = _script("24_style_compare.py")
    blobs = [{"frames": ["frame_00_00"], "area_px": 5570, "exempt": None, "kind": "invented water"},
             {"frames": ["frame_00_01"], "area_px": 5765, "exempt": None, "kind": iw.PAVING_CAST},
             {"frames": ["frame_00_01"], "area_px": 2509, "exempt": None, "kind": iw.PAVING_CAST},
             {"frames": ["frame_01_01"], "area_px": 1105, "exempt": None, "kind": "courtyard lawn"},
             {"frames": ["frame_01_00"], "area_px": 900, "exempt": "city pool", "kind": "invented water"},
             {"frames": ["frame_01_00"], "area_px": 700, "exempt": None}]  # a report from before blobs had a kind
    assert style.water_blobs({"invented_water": {"blobs": blobs}}) == 3  # as ever but for the two casts
    assert style.water_blobs({"invented_water": {"blobs": blobs[1:3]}}) == 0
    assert style.water_blobs({"invented_water": {"blobs": []}}) == 0
    assert style.water_blobs({"water_px_repainted": 0}) is None  # a repaint without the pass: no number
