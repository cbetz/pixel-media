"""Round VR4, two pins on how a bus is first put on a shape by its heading (viewer/transit_core.js snap,
runsAgainst; round VR2, lane BUSES).

The review of that lane (review-buses) planted two wrong versions that every test passed:

- a CHARGE of 45 px in place of maxPx. A shape that runs against the reported heading "is not taken while
  another is in reach": it is charged the whole reach (maxPx, 60 px for a bus), more than any shape in reach
  can lie away. tests/test_transit_bus_heading.py holds the charge only above 30 px (two roadways 38 px
  apart, the bus 8 px from the other). Held here: its own roadway 55 px away, and 59;
- a LOOK of 120 px before and after the bus's place in place of HOP_PX (30 px). A shape runs against a
  heading where its direction at the bus's place, or 30 px before or after it, is more than AGAINST_DEG off
  it: at a street corner a bus is put on either street while its heading is still the old street's. The
  tests hold the look only from below (15 px either side of a corner). Held here from above: more than
  30 px past a corner a heading that is still the old street's says nothing of either shape (each runs
  across it), and the nearer is taken as without a heading; and a route that doubles back farther on than
  the look reaches is not taken for one that runs against a bus on its way there.

Nothing here leans on what other lanes of this round change (trackCars, carLayout, the destination's words,
the lines of viewer/transit.js that choose a record's route and kind): a bus is given no `way`, and what is
held is the shape snap() answers with.

The module runs in Chromium as in tests/test_transit_bus_heading.py, whose fixture, routes and set-up
(shape, bus, facing) are used.
"""

from test_transit_bus_heading import _run, js  # noqa: F401  (js: the fixture, the module in Chromium)

# In the page: the shape a bus first seen at (x, y) is put on, and how far it lies; h null: no heading
SAY = "const say = (list, x, y, h) => { const s = T.snap(list, x, y, null, h === null ? {maxPx: T.MAX_SNAP_PX} : bus(h)); return [s.shape.id, Math.round(s.dist)]; };"


def test_a_shape_against_the_heading_is_charged_more_than_any_shape_in_reach_can_lie_away(js):
    # Two roadways 58 px apart, eastbound along y 0 and westbound along y 58. A bus reported 55 px from the
    # roadway that runs its way and 3 px from the other is put on its own (55 against 3 + 60), whichever
    # comes first in the file; with a charge of 45 px it was put on the other, facing backward
    got = _run(js, SAY + "const e = shape('E', [0, 0, 3000, 0]), w = shape('W', [3000, 58, 0, 58]);"
                         "const he = facing(e, 500, 0), hw = facing(w, 500, 58);"
                         "return [T.MAX_SNAP_PX, off(he, hw),"
                         "        say([e, w], 500, 55, he), say([w, e], 500, 55, he), say([e, w], 500, 3, hw), say([w, e], 500, 3, hw),"
                         "        say([e, w], 500, 55, null), say([e, w], 500, 3, null)];")
    assert got[0] == 60 and got[1] == 180
    assert got[2] == got[3] == ["E", 55], got
    assert got[4] == got[5] == ["W", 55], got
    assert got[6:] == [["W", 3], ["E", 3]], got         # without a heading the nearer one, as ever
    # ... and as far as a shape is in reach at all: 60 px apart, 59 px from its own and 1 px from the other
    got = _run(js, SAY + "const e = shape('E', [0, 0, 3000, 0]), w = shape('W', [3000, 60, 0, 60]);"
                         "const he = facing(e, 500, 0), hw = facing(w, 500, 60);"
                         "return [say([e, w], 500, 59, he), say([w, e], 500, 59, he), say([e, w], 500, 1, hw), say([w, e], 500, 1, hw)];")
    assert got == [["E", 59], ["E", 59], ["W", 59], ["W", 59]], got


# A street corner, made up: route A runs right along y 1000 and turns up the screen at x 1000 (on this map
# compass 144, then 54: a right angle on the ground); the way back, B, lies 6 px beside it and turns at
# (1006, 1006). `past`: a place that many px past A's corner, 1 px from A's line or 1 px from B's
CORNER = (SAY + "const a = shape('A', [0, 1000, 1000, 1000, 1000, 0]), b = shape('B', [1006, 0, 1006, 1006, 0, 1006]);"
                "const old = facing(a, 500, 1000), next = facing(a, 1000, 500), back = facing(b, 1006, 500), backNext = facing(b, 500, 1006);")


def test_more_than_30_px_past_a_corner_the_old_streets_heading_decides_nothing(js):
    got = _run(js, CORNER + "const at = (past, h) => [1, 5].map((dx) => say([a, b], 1000 + dx, 1000 - past, h)[0]);"
                            "return [[old, next, back, backNext].map(Math.round),"
                            "        at(15, old), at(40, old), at(40, null), at(40, next), at(40, back), at(100, old)];")
    assert got[0] == [144, 54, 234, 324]
    # 15 px past the corner the old street's heading still tells (the look reaches back round the corner):
    # route A, also 1 px from the way back's line. tests/test_transit_bus_heading.py holds the same at
    # route 118's corner
    assert got[1] == ["A", "A"]
    # 40 px past it both shapes run across that heading (90 degrees off, at the bus's place and 30 px
    # before and after it): it decides nothing, and the nearer shape is taken, as without a heading. With a
    # look of 120 px the way back was "against" it and route A was taken from 5 px away
    assert got[2] == got[3] == ["A", "B"], got
    # the heading of the street it is ON decides there as everywhere, either way
    assert got[4] == ["A", "A"] and got[5] == ["B", "B"]
    assert got[6] == ["A", "B"]                         # and farther on it is the same
    # The way back: 46 px past B's corner (it lies 6 px farther out), with B's old street's heading
    got = _run(js, CORNER + "const at = (h) => [1, 5].map((dy) => say([a, b], 960, 1000 + dy, h)[0]);"
                            "return [at(back), at(null), at(backNext), at(old)];")
    assert got[0] == got[1] == ["A", "B"], got
    assert got[2:] == [["B", "B"], ["A", "A"]]
    # How far the look reaches, to 2 px either side of 30. A bus 1 px from the way back's line (5 px from
    # route A's) with route A's old street's heading: where the way back's corner lies 28 px on, the look
    # reaches round it (the way back runs against the heading there: route A); where it lies 32 px on, it does
    # not (nothing decides: the way back, which is nearer)
    got = _run(js, CORNER + "return [28, 32].map((before) => say([a, b], 1005, 1006 - before, old)[0]);")
    assert got == ["A", "B"], got
    # Route 118's own corner (Providence Road, compass 10, into the cross street, 101), both directions on
    # one line: 40 px past the corner with the old street's heading, and 40 px before it with the new one's,
    # each direction is taken as it is without a heading (of two shapes on one line, the first in the file)
    got = _run(js, SAY + "const c = T.projectOnto(north, 2630, 1684).along; const out = [];"
                         "for (const [d, hs] of [[40, [10, 190]], [-40, [101, 281]]]) { const p = T.pointAt(north, c + d);"
                         "  for (const list of [[north, south], [south, north]])"
                         "    out.push([say(list, p.x, p.y, null)[0], ...hs.map((h) => say(list, p.x, p.y, h)[0])]); }"
                         "return out;")
    assert got == [["N", "N", "N"], ["S", "S", "S"]] * 2, got


def test_a_route_that_doubles_back_farther_on_is_not_against_a_bus_on_its_way_there(js):
    # A turning loop: route O runs right along y 0, turns up at x 1000 and comes back along y -60, 60 px
    # beside itself. The other direction, R, runs left along y 6. A bus 50 px before the loop, 5 px from
    # O's line and 1 px from R's, with the heading of its street: route O. Its direction 30 px on is still
    # the street's. (120 px on it is the way back, 180 degrees off the heading: looked at that far, O ran
    # "against" its own bus, both shapes were charged alike and the nearer one, R, was taken: backward)
    got = _run(js, SAY + "const o = shape('O', [0, 0, 1000, 0, 1000, -60, 0, -60]), r = shape('R', [1000, 6, 0, 6]);"
                         "const ho = facing(o, 500, 0), hr = facing(r, 500, 6);"
                         "return [off(ho, hr), say([o, r], 950, 5, ho), say([r, o], 950, 5, ho), say([o, r], 950, 1, hr), say([r, o], 950, 1, hr),"
                         "        say([o, r], 950, 5, null), say([o, r], 965, 5, ho), say([o, r], 800, 5, ho)];")
    assert got[0] == 180
    assert got[1] == got[2] == ["O", 5], got
    assert got[3] == got[4] == ["R", 5], got            # ... and one that runs the other way is on R, 5 px away
    assert got[5] == ["R", 1]                           # without a heading the nearer one
    assert got[6:] == [["O", 5], ["O", 5]]              # 35 px before the loop, and 200 px before it
