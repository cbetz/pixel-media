"""Round VR4, a pin: the watch for the other direction ENDS (viewer/transit_core.js wayOf).

A train or a trolley is turned round by where it has moved only when it GOES ON that way. The first report
far along a track starts a watch; the other way is believed when a later report of the SAME watch lies
GO_ON_M farther on; and "a report back within that distance ends it" (the comment above wayOf, rule 1). So
one report far from a standing train turns nothing round, and neither do two such reports with the train
back at its place between them: each of them is one report far off.

The review of round VR2 (review-settled) planted a version in which a report back does NOT end the watch,
and every test passed: tests/test_transit_way.py gives its far reports in a row only. By the page's rules
that version turned a standing train to Doylestown onto the outbound track at the second of two far reports
four reports apart. This file holds what the others do not: the far reports NOT in a row.

Not leaned on, because other lanes of this round change them: trackCars and carLayout (what is held here is
the shape a vehicle is put on and where its place on it is, as viewer/transit.js apply() takes its reports),
the entry `*` of a shape's list and a destination that is no text (the destinations here are a name the
shapes hold, and one no shape holds), and a destination whose text changes (it never does here).

The module runs in Chromium as in tests/test_transit_way.py, whose fixture, tracks and run are used.
"""

import pytest

from test_transit_way import M_PER_PX, _run, js  # noqa: F401  (js: the fixture, the module in Chromium)


def _px(meters):
    return meters / M_PER_PX


def _reports(place, far, dest, y):
    """[[x, y, dest]]: a vehicle at map px x `place`, but for the reports `far` ({index: meters east})."""
    return [[place + _px(far.get(i, 0)), y, dest] for i in range(max(far) + 5)]


@pytest.mark.parametrize("between", [1, 2, 4])
def test_two_far_reports_that_are_not_in_a_row_leave_a_train_on_its_track(js, between):
    # A train to Doylestown stands at x 1500 on the inbound track (forward is x rising). Its destination
    # names its direction, so a move the other way counts from OVERRULE_M (150 m) on. One report lies 200 m
    # BEHIND it; after `between` reports with the train back at its place, another lies 260 m behind:
    # GO_ON_M (45 m) farther on than the first. The reports between ended the watch, so the second
    # far report starts a new one and turns nothing: the train stays on its track, at its place, and never
    # jumps (a step backward on its own track is held through)
    reports = _reports(1500, {3: -200, 4 + between: -260}, "Doylestown", 1007)
    seen = _run(js, "return [run([out, inb], arg.reports, rail), T.MOVE_M, T.OVERRULE_M, T.GO_ON_M];", reports=reports)
    assert seen[1:] == [60, 150, 45]
    assert [s[0] for s in seen[0]] == ["IN"] * len(reports), f"turned round by two far reports {between} report(s) apart: {seen[0]}"
    assert {s[2] for s in seen[0]} == {1500} and {s[3] for s in seen[0]} == {1009}, seen[0]
    assert {s[1] for s in seen[0][1:]} == {"along"}, seen[0]


def test_the_same_two_far_reports_in_a_row_do_turn_it(js):
    # What makes the case above a case: without the report back between them the second far report is the
    # watch's next, it lies GO_ON_M farther on, and the train IS turned onto the outbound track (a real run
    # the other way, as tests/test_transit_way.py holds for a train to Wawa)
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=_reports(1500, {3: -200, 4: -260}, "Doylestown", 1007))
    assert [s[0] for s in seen] == ["IN"] * 4 + ["OUT"] * 5, seen
    # ... and one that lies less than GO_ON_M farther on than the first (240 m against 200 m) does not
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=_reports(1500, {3: -200, 4: -240}, "Doylestown", 1007))
    assert {s[0] for s in seen} == {"IN"}, seen


@pytest.mark.parametrize("between", [1, 3])
def test_nor_do_they_turn_a_train_of_which_nothing_is_known(js, between):
    # A destination no shape names: the train is put on the nearer track (the outbound one, 2 px away) and
    # only its movement can turn it, from MOVE_M (60 m) on. It stands at x 1000. One report 70 m east
    # (backward on its track, forward on the other), the train back at its place, then one 120 m east
    # (GO_ON_M farther on than 70): neither is a train that goes on eastward. It stays where it was put
    reports = _reports(1000, {2: 70, 3 + between: 120}, "Somewhere", 1002)
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=reports)
    assert [s[0] for s in seen] == ["OUT"] * len(reports), f"turned round by two far reports {between} report(s) apart: {seen}"
    assert {s[2] for s in seen} == {1000} and {s[1] for s in seen[1:]} == {"along"}, seen
    # In a row they are a train that runs east: an inbound one from the second on
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=_reports(1000, {2: 70, 3: 120}, "Somewhere", 1002))
    assert [s[0] for s in seen] == ["OUT"] * 3 + ["IN"] * 5, seen
