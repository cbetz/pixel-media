"""viewer/places.js in the page itself: the town's public places answer a click, a tap, the search box
and a link, and nothing else on the map does.

The site, the browser and the made-up feed are tests/test_viewer.py's; the places are the test map's own
(tests/viewer_site.py places_doc): a hall with a notch in its box, a theatre out of the opening view, a
church, a square under the spot where the tests' trolley stands, a field and a park at the canvas's rim.
Nothing here types anything that leaves this machine: the browser resolves no host but 127.0.0.1, and the
address service's answers are the recorded ones.
"""

import io
import re
import urllib.parse

import numpy as np
import pytest
from PIL import Image

import viewer_site as vs
from test_viewer import (CUT, DEFAULT_AREA, DEFAULT_VERSION, PLACES_FILES, START, VIEWER, _cut, _live, _on_screen, browser,  # noqa: F401
                         feed, open_page, site, vehicle)

HALL, NOTCH = (3640, 2560), (3720, 2560)          # on the hall; inside its box, in its notch
FIELD, CHURCH, SQUARE = (2700, 3150), (4230, 3030), (3480, 2800)
PHONE = {"viewport": {"width": 390, "height": 844}, "has_touch": True, "is_mobile": True, "device_scale_factor": 2}
HINT, OLD_HINT = "Place or address, e.g. Courthouse", "Address, e.g. 201 W Front St"

CARD = """() => { const c = document.querySelector('.place-card'); if (!c || c.hidden) return null;
  const r = c.getBoundingClientRect(), line = c.querySelector('.place-line');
  return { kind: c.querySelector('.place-kind').textContent, name: c.querySelector('.place-name').textContent,
           line: line.hidden ? '' : line.textContent, box: [r.left, r.top, r.right, r.bottom] }; }"""
CURSOR = "() => document.querySelector('.openseadragon-canvas').style.cursor"
# How lit the line's canvas is at a point of the window (0 to 255), and how many of its px are lit at all
LIT = """([x, y]) => { const c = document.querySelector('.places-line'), k = window.devicePixelRatio || 1;
  return c.hidden ? 0 : c.getContext('2d').getImageData(Math.round(x * k), Math.round(y * k), 1, 1).data[3]; }"""
LIT_PX = """() => { const c = document.querySelector('.places-line'); if (!c || c.hidden || !c.width) return 0;
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0;
  for (let i = 3; i < d.length; i += 4) n += d[i] > 0; return n; }"""
ROWS = """() => { const l = document.getElementById('places-list'); if (!l || l.hidden) return null;
  return [...l.querySelectorAll('.places-row')].map((r) => [r.querySelector('.places-row-name').textContent,
    r.querySelector('.places-row-kind').textContent, r.getAttribute('aria-selected') === 'true']); }"""


def _open(open_page, site, at=START, z=0.5, query="", version=DEFAULT_VERSION, **options):
    return open_page(_cut(site, query, at=at, z=z, version=version), **options)


def _wake(page, at=(900, 700)):
    """The first mouse move over the map, on a spot that is no place: the places' files come."""
    page.mouse.move(*at)
    page.wait_for_selector(".place-card", state="attached")
    page.wait_for_function("document.querySelector('link[href=\"places.css\"]')?.sheet != null")


def _shot(page):
    return np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB")).astype(np.int16)


def _asked(page, since=0):
    return [urllib.parse.urlparse(u).path for u in page.seen.requests[since:]]


def _clean(page):
    assert page.seen.errors == [] and page.seen.failed == [] and page.seen.bad == [], page.seen
    assert [c for c in page.seen.console if c[0] == "error"] == []


# ---- a page nobody touches ------------------------------------------------------------------------------

def test_an_untouched_page_asks_for_nothing_of_the_places_and_differs_only_in_the_search_fields_words(open_page, site):
    report = feed()                                   # the same feed file for both pages: the same status line
    here = _live(open_page, _cut(site, at=START, z=0.5, version=DEFAULT_VERSION), vehicles=report)
    assert not [p for p in _asked(here) if "places" in p]
    assert here.get_attribute("#q", "placeholder") == HINT
    assert here.text_content('label[for="q"]') == "Search a place or an address in Media"
    assert here.evaluate(CURSOR) == "" and here.locator(".place-card").count() == 0
    box = here.locator("#q").bounding_box()
    with_places = _shot(here)
    _clean(here)
    off = _live(open_page, _cut(site, "places=off", at=START, z=0.5, version=DEFAULT_VERSION), vehicles=report)
    assert off.get_attribute("#q", "placeholder") == OLD_HINT
    assert off.text_content('label[for="q"]') == "Search an address in Media"
    ys, xs = np.nonzero(np.abs(with_places - _shot(off)).max(2))
    assert len(xs) > 100                              # the grey words differ ...
    assert xs.min() >= box["x"] and xs.max() < box["x"] + box["width"]            # ... and nothing outside the field
    assert ys.min() >= box["y"] and ys.max() < box["y"] + box["height"]


def test_places_can_be_switched_off_and_a_cut_without_a_places_file_has_none(open_page, site):
    for how in ({"query": "places=off"}, {"version": CUT}):
        page = _open(open_page, site, **how)
        assert page.get_attribute("#q", "placeholder") == OLD_HINT and page.get_attribute("#q", "role") is None
        page.mouse.move(*_on_screen(*HALL, at=START, z=0.5))
        page.mouse.click(*_on_screen(*HALL, at=START, z=0.5))
        page.click("#q")
        page.keyboard.type("test hall", delay=10)
        page.wait_for_timeout(300)
        assert page.evaluate(CURSOR) == "" and page.locator(".place-card").count() == 0
        assert page.locator("#places-list").count() == 0 and "&p=" not in page.evaluate("location.hash")
        assert not [p for p in _asked(page) if "places" in p]
        _clean(page)


# ---- the pointer ------------------------------------------------------------------------------------------------

def test_the_hand_is_there_on_the_very_first_move_over_a_place_and_nothing_is_drawn(open_page, site):
    page = _open(open_page, site)
    before, n = _shot(page), len(page.seen.requests)
    page.mouse.move(*_on_screen(*HALL, at=START, z=0.5))             # one move, and it ends on a place
    page.wait_for_function(f"({CURSOR})() === 'pointer'")            # no second move is needed
    assert sorted(_asked(page, n)) == sorted(PLACES_FILES)           # the first contact asked for three files
    assert not np.abs(_shot(page) - before).any()                    # a resting pointer draws nothing
    assert page.evaluate(CARD) is None and page.evaluate(LIT_PX) == 0
    n = len(page.seen.requests)
    for spot, cursor in ((NOTCH, ""), (CHURCH, "pointer"), ((3000, 2400), ""), (FIELD, "pointer")):
        page.mouse.move(*_on_screen(*spot, at=START, z=0.5))
        assert page.evaluate(CURSOR) == cursor, spot
    assert len(page.seen.requests) == n                              # ... and nothing is asked for any more
    _clean(page)


# ---- a click ---------------------------------------------------------------------------------------------------------

def test_a_click_on_a_place_shows_a_line_and_a_card_and_escape_gives_the_page_back(open_page, site):
    page = _open(open_page, site, at=(3680, 2560), z=1)
    _wake(page)
    before, n = _shot(page), len(page.seen.requests)
    on = lambda x, y: _on_screen(x, y, at=(3680, 2560), z=1)  # noqa: E731
    page.mouse.click(*on(*HALL))
    page.wait_for_function(f"({CARD})() !== null")
    card = page.evaluate(CARD)
    assert (card["kind"], card["name"], card["line"]) == ("Courthouse", "Test Hall", "")
    assert page.evaluate("location.hash") == "#x=3680&y=2560&z=1.000&p=test-hall"
    # the card hangs above the hall's top (map y 2500), inside the window, and lets the pointer through
    assert card["box"][3] <= on(0, 2500)[1] and card["box"][1] >= 0 and card["box"][0] >= 0
    assert page.evaluate("getComputedStyle(document.querySelector('.place-card')).pointerEvents") == "none"
    # said once where a screen reader listens, and not shown there
    assert page.text_content("#status") == "Test Hall. Courthouse"
    assert "visually-hidden" in page.get_attribute("#status", "class")
    # the line lies round the place and never on it: lit just outside its left edge and its top, dark
    # inside it, dark in the notch's middle (which is not the hall's)
    assert page.evaluate(LIT, on(3599, 2530)) > 0 and page.evaluate(LIT, on(3640, 2499)) > 0
    assert page.evaluate(LIT, on(3640, 2530)) == 0 and page.evaluate(LIT, on(3720, 2560)) == 0
    assert page.evaluate(LIT, on(3680, 2560)) > 0                    # the notch's own edge: the line follows the px
    assert len(page.seen.requests) == n                              # choosing a place asks for nothing
    page.keyboard.press("Escape")
    assert page.evaluate(CARD) is None and page.evaluate("location.hash") == "#x=3680&y=2560&z=1.000"
    assert page.text_content("#status") == "" and "visually-hidden" not in (page.get_attribute("#status", "class") or "")
    page.mouse.move(900, 700)
    assert not np.abs(_shot(page) - before).any()                    # px for px the page it was
    _clean(page)


def test_a_click_beside_a_place_does_nothing_and_lets_go_of_a_chosen_one(open_page, site):
    page = _open(open_page, site)
    _wake(page)
    before, n, address = _shot(page), len(page.seen.requests), page.evaluate("location.hash")
    for spot in (NOTCH, (3000, 2400), (4000, 3300)):                 # inside the hall's box but not the hall; bare map
        page.mouse.click(*_on_screen(*spot, at=START, z=0.5))
        page.wait_for_timeout(120)
        assert page.evaluate(CARD) is None and page.evaluate("location.hash") == address
    page.mouse.move(900, 700)
    assert not np.abs(_shot(page) - before).any() and len(page.seen.requests) == n
    page.mouse.click(*_on_screen(*CHURCH, at=START, z=0.5))
    page.wait_for_function(f"({CARD})()?.name === 'First Church'")
    page.mouse.click(*_on_screen(*NOTCH, at=START, z=0.5))
    page.wait_for_function(f"({CARD})() === null")
    assert page.evaluate("location.hash") == address
    _clean(page)


def test_a_ground_answers_with_its_card_alone_above_the_click(open_page, site):
    page = _open(open_page, site)
    _wake(page)
    x, y = _on_screen(*FIELD, at=START, z=0.5)
    page.mouse.click(x, y)
    page.wait_for_function(f"({CARD})() !== null")
    card = page.evaluate(CARD)
    assert (card["kind"], card["name"]) == ("Playing field", "Cherry Street Field")
    assert page.evaluate(LIT_PX) == 0                                # no line round a ground
    assert card["box"][3] == pytest.approx(y - 10, abs=1.5)          # just above the point that was clicked
    assert card["box"][0] < x < card["box"][2]
    _clean(page)


def test_a_small_drag_keeps_the_card_and_the_place_leaving_the_window_takes_it_away(open_page, site):
    page = _open(open_page, site)
    _wake(page)
    page.mouse.click(*_on_screen(*CHURCH, at=START, z=0.5))
    page.wait_for_function(f"({CARD})() !== null")
    first = page.evaluate(CARD)["box"]
    page.mouse.move(640, 600)
    page.mouse.down()
    page.mouse.move(700, 640, steps=6)
    page.mouse.up()
    page.wait_for_function(f"({CARD})()?.box[0] > {first[0] + 30}")   # the card rode along
    assert page.evaluate("location.hash").endswith("&p=first-church")
    page.mouse.move(640, 600)
    page.mouse.down()
    page.mouse.move(40, 100, steps=10)                                # the church leaves the window
    page.mouse.up()
    page.wait_for_function(f"({CARD})() === null")
    assert "&p=" not in page.evaluate("location.hash")
    _clean(page)


def test_a_vehicle_under_the_click_answers_first(open_page, site):
    url = _cut(site, at=START, z=1, version=DEFAULT_VERSION)
    page = _live(open_page, url, vehicles=feed(vehicle("tv", "D1", 101, START, dest="Media")))
    page.wait_for_function("document.getElementById('transit-status').textContent.includes('on the map')")
    _wake(page)
    page.mouse.click(640, 400)                                        # the trolley stands on the square
    page.wait_for_selector(".transit-tip:not([hidden])")
    page.wait_for_timeout(150)
    assert page.evaluate(CARD) is None
    page.mouse.move(640, 400)
    assert page.evaluate(CURSOR) == ""                                # no hand within a vehicle's reach
    page.mouse.click(*_on_screen(*SQUARE, at=START, z=1))             # the square itself, clear of the trolley
    page.wait_for_function(f"({CARD})()?.name === 'Test Square'")
    page.mouse.click(640, 400)                                        # the trolley again: its line, and the card goes
    page.wait_for_function(f"({CARD})() === null")
    assert page.locator(".transit-tip").is_visible()
    _clean(page)


def test_a_slow_press_within_a_vehicles_reach_is_nobodys_and_one_on_a_place_takes_the_vehicles_line_away(open_page, site):
    url = _cut(site, at=START, z=1, version=DEFAULT_VERSION)
    page = _live(open_page, url, vehicles=feed(vehicle("tv", "D1", 101, START, dest="Media")))
    page.wait_for_function("document.getElementById('transit-status').textContent.includes('on the map')")
    _wake(page)

    def slow_press(x, y):
        page.mouse.move(x, y)
        page.mouse.down()
        page.wait_for_timeout(450)                                    # longer than the library calls quick
        page.mouse.up()

    slow_press(640, 400)                                              # on the trolley, which stands on the square
    page.wait_for_timeout(200)
    assert page.evaluate(CARD) is None and page.locator(".transit-tip").is_hidden()
    page.mouse.click(640, 400)                                        # a quick click: the vehicle's line
    page.wait_for_selector(".transit-tip:not([hidden])")
    slow_press(*_on_screen(*SQUARE, at=START, z=1))                   # the square itself, clear of the trolley
    page.wait_for_function(f"({CARD})()?.name === 'Test Square'")
    assert page.locator(".transit-tip").is_hidden()
    _clean(page)


def test_the_two_files_hold_the_same_street_words_and_the_same_reach_of_a_vehicle():
    # viewer.js sends an address on without waiting for places.js, by the two rules places.js has for what is
    # never a place; and places.js leaves a click within a vehicle's reach to transit.js, by transit.js's measure
    words = lambda name, const: set(re.findall(r'"([a-z]+)"', re.search(rf"const {const} = new Set\(\[(.*?)\]\);",  # noqa: E731
                                                                      (VIEWER / name).read_text(), re.S).group(1)))
    assert words("viewer.js", "STREET_WORDS") == words("places.js", "STREET") and len(words("places.js", "STREET")) > 15
    reach = lambda name, const: re.search(rf"^const {const} = (\d+);", (VIEWER / name).read_text(), re.M).group(1)  # noqa: E731
    assert reach("places.js", "VEHICLE_PX") == reach("transit.js", "HIT_PX")


# ---- places that will not come ----------------------------------------------------------------------------------------

def test_places_that_will_not_come_leave_a_working_page_whose_field_speaks_of_addresses_only(open_page, site):
    page = _live(open_page, "about:blank", wait=False, answers=None, clock=lambda clock: clock.install())
    page.route("**/places.json", lambda route: route.fulfill(status=404, content_type="text/plain", body="not here"))
    vs.answer_census(page.context, answer=vs.matches(), seen=page.seen.census)       # the address service finds nothing
    page.goto(_cut(site, at=START, z=0.5, version=DEFAULT_VERSION))
    vs.wait_for_map(page)
    assert page.get_attribute("#q", "placeholder") == HINT and page.get_attribute("#q", "role") == "combobox"
    page.mouse.move(*_on_screen(*HALL, at=START, z=0.5))
    page.wait_for_function(f"document.getElementById('q').placeholder === {OLD_HINT!r}")
    # the field is a plain search field for addresses again, and says nothing of places
    assert page.text_content('label[for="q"]') == "Search an address in Media"
    assert [page.get_attribute("#q", a) for a in ("role", "title", "aria-expanded", "aria-autocomplete")] == [None] * 4
    page.mouse.click(*_on_screen(*HALL, at=START, z=0.5))
    page.click("#q")
    page.keyboard.type("test hall", delay=10)
    page.keyboard.press("Enter")
    page.wait_for_function("!['', 'Searching…'].includes(document.getElementById('status').textContent)")
    assert len(page.seen.census) == 1 and page.seen.census[0]["address"].startswith("test hall")
    assert page.evaluate(CARD) is None and page.evaluate(CURSOR) == "" and page.locator("#places-list").count() == 0
    asked = [u for u in page.seen.requests if u.endswith("places.json")]
    assert len(asked) == 1                                            # asked once: not again with every click and search
    assert page.seen.errors == []                                     # nothing threw, and the map works
    page.click("#zoom-in")
    page.wait_for_function(f"({vs.VIEW})().z > 0.79")
    # Later the file is there: the next click asks again, and the page has its places
    page.unroute("**/places.json")
    page.clock.fast_forward(31000)
    at = page.evaluate(vs.VIEW)
    page.mouse.click(*_on_screen(*HALL, at=(at["x"], at["y"]), z=at["z"]))
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    assert page.get_attribute("#q", "placeholder") == HINT and page.get_attribute("#q", "role") == "combobox"
    assert page.seen.errors == []


@pytest.mark.parametrize("body, kind", [("{\"map_version\": \"v1\", \"places\": [", "application/json"),
                                        ("<!doctype html><title>Not found</title>", "text/html"),
                                        ("{\"map_version\": \"v1\", \"width\": 100, \"height\": 100, \"places\": []}", "application/json")])
def test_a_places_file_that_is_cut_off_a_page_or_another_maps_breaks_nothing(open_page, site, body, kind):
    page = open_page("about:blank", wait=False)
    page.route("**/places.json", lambda route: route.fulfill(status=200, content_type=kind, body=body))
    page.goto(_cut(site, at=START, z=0.5, version=DEFAULT_VERSION))
    vs.wait_for_map(page)
    page.mouse.click(*_on_screen(*HALL, at=START, z=0.5))
    page.wait_for_function(f"document.getElementById('q').placeholder === {OLD_HINT!r}")
    assert page.evaluate(CARD) is None and page.seen.errors == [] and page.locator(".place-card").count() == 0
    page.click("#zoom-in")
    page.wait_for_function(f"({vs.VIEW})().z > 0.79")


def test_an_address_search_does_not_wait_for_the_places_files_and_another_text_says_that_it_waits(open_page, site):
    page = open_page("about:blank", wait=False)
    held = []
    page.route("**/places.json", lambda route: held.append(route))    # asked for, and not answered yet
    page.goto(_cut(site, at=START, z=0.5, version=DEFAULT_VERSION))
    vs.wait_for_map(page)
    page.click("#q")
    page.keyboard.type("201 w front st", delay=10)
    page.wait_for_function("performance.getEntriesByType('resource').some((e) => e.name.endsWith('places.js'))")
    page.keyboard.press("Enter")
    page.wait_for_selector(".pin", state="attached")                  # the address went out and its answer came back
    assert len(page.seen.census) == 1 and len(held) == 1
    # a text that may be a place's name waits for the places, and the line says that something is being looked for
    page.fill("#q", "test hall")
    page.keyboard.press("Enter")
    page.wait_for_function("document.getElementById('status').textContent === 'Searching…'")
    page.wait_for_timeout(300)
    assert len(page.seen.census) == 1 and page.evaluate(CARD) is None
    held[0].continue_()
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    assert len(page.seen.census) == 1 and page.locator(".pin").count() == 0
    _clean(page)


def test_the_first_click_is_answered_for_the_spot_of_the_map_it_fell_on(open_page, site):
    page = open_page("about:blank", wait=False)
    held = []
    page.route("**/places.json", lambda route: held.append(route))
    page.goto(_cut(site, at=START, z=0.5, version=DEFAULT_VERSION))
    vs.wait_for_map(page)
    x, y = _on_screen(*HALL, at=START, z=0.5)
    page.mouse.click(x + 100, y)                                      # bare map, 200 map px east of the hall
    # ... and before the places have come the map is dragged 100 px to the right: the hall now lies under that spot
    page.mouse.move(500, 600)
    page.mouse.down()
    page.mouse.move(600, 600, steps=5)
    page.mouse.up()
    page.wait_for_function(f"Math.abs(({vs.VIEW})().x - {START[0] - 200}) < 3")
    assert len(held) == 1
    held[0].continue_()
    page.wait_for_selector(".place-card", state="attached")
    page.wait_for_timeout(300)
    assert page.evaluate(CARD) is None and "&p=" not in page.evaluate("location.hash")
    page.mouse.click(x + 100, y)                                      # a click there now is the hall's
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    _clean(page)


# ---- a link ------------------------------------------------------------------------------------------------------------

def test_a_link_that_names_a_place_goes_there(open_page, site):
    page = open_page(f"{site.map}#p=test-theatre")
    page.wait_for_function(f"({CARD})() !== null")
    card, view = page.evaluate(CARD), page.evaluate(vs.VIEW)
    assert (card["kind"], card["name"], card["line"]) == ("Theatre", "Test Theatre", "Opened in 1927.")
    assert view["z"] == pytest.approx(1) and abs(view["x"] - 5250) < 200 and abs(view["y"] - 1240) < 200
    assert page.evaluate("location.hash") == f"#x={round(view['x'])}&y={round(view['y'])}&z=1.000&p=test-theatre"
    assert sorted(p for p in _asked(page) if "places" in p) == sorted(PLACES_FILES)
    _clean(page)
    # a view of its own that does not show the place: the map goes to the place all the same
    page = open_page(f"{site.map}#x=2000&y=2000&z=2.000&p=test-hall")
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    view = page.evaluate(vs.VIEW)
    assert abs(view["x"] - 3680) < 200 and abs(view["y"] - 2560) < 200
    # ... and one that shows it well is kept as it is
    page = open_page(f"{site.map}#x=3700&y=2540&z=1.000&p=test-hall")
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    view = page.evaluate(vs.VIEW)
    assert (round(view["x"]), round(view["y"]), view["z"]) == (3700, 2540, pytest.approx(1))
    _clean(page)


@pytest.mark.parametrize("junk, asks", [
    ("nope", True),                                   # well formed, and no place: asked once, then dropped
    ("Test-Hall", False), ("test hall", False), ("%3Cimg%20src%3Dx%20onerror%3Dalert(1)%3E", False),
    ("-x", False), ("a" * 81, False), ("", False),
])
def test_junk_in_a_link_chooses_nothing_and_puts_no_words_on_the_page(open_page, site, junk, asks):
    page = open_page(f"{site.map}#x=3517&y=2823&z=0.500&p={junk}")
    page.wait_for_timeout(400)
    page.wait_for_function("!location.hash.includes('&p=')")          # the name is gone from the address
    assert page.evaluate(CARD) is None and page.evaluate("location.hash") == "#x=3517&y=2823&z=0.500"
    assert bool([p for p in _asked(page) if "places" in p]) == asks
    assert "img" not in page.evaluate("document.body.innerHTML.toLowerCase().split('<img').length > 2 ? 'img' : ''")
    _clean(page)


def test_a_pasted_link_chooses_its_place_and_one_without_a_place_lets_go(open_page, site):
    page = _open(open_page, site)
    page.evaluate("location.hash = '#x=3700&y=2540&z=1.000&p=test-hall'")
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    page.evaluate("location.hash = '#x=3517&y=2823&z=0.500'")
    page.wait_for_function(f"({CARD})() === null")
    page.evaluate("location.hash = '#p=first-church'")
    page.wait_for_function(f"({CARD})()?.name === 'First Church'")
    _clean(page)


def test_a_place_at_the_maps_rim_keeps_the_window_on_the_map(open_page, site):
    page = open_page(f"{site.map}#p=edge-park")
    page.wait_for_function(f"({CARD})()?.name === 'Edge Park'")
    view = page.evaluate(vs.VIEW)
    half_w, half_h = 640 / view["z"], 400 / view["z"]
    assert view["x"] + half_w <= 8192 + 1 and view["y"] + half_h <= 5120 + 1
    _clean(page)


# ---- in-between sizes ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("z", [0.37, 0.71, 1.0, 1.37, 2.5])
def test_the_line_lies_round_the_place_at_any_size(open_page, site, z):
    page = _open(open_page, site, at=(3680, 2560), z=z)
    _wake(page, at=(60, 700))
    on = lambda x, y: _on_screen(x, y, at=(3680, 2560), z=z)  # noqa: E731
    page.mouse.click(*on(*HALL))
    page.wait_for_function(f"({CARD})() !== null")
    off = max(1.0, z)                                                 # the line's own px outside the place, in map px
    assert page.evaluate(LIT, on(3600 - off / z, 2530)) > 0          # outside the left edge
    assert page.evaluate(LIT, on(3640, 2500 - off / z)) > 0          # above the top
    inside = [page.evaluate(LIT, on(x, y)) for x, y in ((3640, 2540), (3620, 2600), (3730, 2520), (3730, 2600))]
    assert inside == [0, 0, 0, 0]                                     # never on the place
    assert page.evaluate(LIT, on(3720, 2560)) == 0                    # the notch's middle is not lit either
    card, f = page.evaluate(CARD), page.viewport_size
    assert 0 <= card["box"][0] and card["box"][2] <= f["width"] and 0 <= card["box"][1] and card["box"][3] <= f["height"]
    _clean(page)


# ---- the search box ---------------------------------------------------------------------------------------------------

FOUND = """async (texts) => { const m = await import('./places.js');
  const doc = await (await fetch('../output/%s/places/%s/places.json')).json();
  const places = doc.places.map((p) => ({ name: p.name, words: m.searchWords(p) }));
  return texts.map((t) => m.findPlaces(t, places).map((p) => p.name)); }""" % (DEFAULT_AREA, DEFAULT_VERSION)
RULES = [
    ("test hall", ["Test Hall"]), ("hall", ["Test Hall"]), ("HALL", ["Test Hall"]), ("the hall", ["Test Hall"]),
    ("court house", ["Test Hall"]), ("courthouse", ["Test Hall"]), ("the courthouse", ["Test Hall"]),
    ("cour", ["Test Hall"]), ("town hall", ["Test Hall"]),
    ("theatre", ["Test Theatre"]), ("theater", ["Test Theatre"]), ("church", ["First Church"]),
    ("test", ["Test Hall", "Test Theatre", "Test Square"]),          # within a rank, the file's order
    ("park", ["Edge Park"]), ("sports", ["Cherry Street Field"]), ("playing field", ["Cherry Street Field"]),
    ("cherry", ["Cherry Street Field"]), ("cherry street field", ["Cherry Street Field"]),
    # a street, an address, a number, small words and nothing are never a place
    ("cherry street", []), ("cherry st", []), ("201 w front st", []), ("12", []), ("12 hall", []),
    ("front st", []), ("state street", []), ("the", []), ("", []), ("   ", []), ("zzz", []), ("hall zzz", []),
]


def test_the_search_rules(open_page, site):
    page = _open(open_page, site)
    assert page.evaluate(FOUND, [t for t, _ in RULES]) == [names for _, names in RULES]


def test_typing_opens_a_list_and_a_place_taken_from_it_sends_nothing(open_page, site):
    page = _open(open_page, site)
    n = len(page.seen.requests)
    page.click("#q")
    page.wait_for_timeout(200)
    assert page.locator("#places-list").count() == 0 and len(page.seen.requests) == n     # the bare field: no list
    assert page.get_attribute("#q", "role") == "combobox" and page.get_attribute("#q", "aria-expanded") == "false"
    page.keyboard.type("te", delay=20)
    page.wait_for_function(f"({ROWS})() !== null")
    rows = page.evaluate(ROWS)
    assert [r[0] for r in rows] == ["Test Hall", "Test Theatre", "Test Square", "Look up “te” as an address"]
    assert rows[0][2] and rows[-1][1] == "sent to the U.S. Census Bureau\u2019s geocoder" and rows[1][1] == "Theatre"
    assert page.get_attribute("#q", "aria-expanded") == "true"
    assert page.evaluate("document.querySelector('#places-list').getBoundingClientRect().top >= "
                         "document.querySelector('.bar').getBoundingClientRect().bottom")
    page.keyboard.press("ArrowDown")
    assert [r[2] for r in page.evaluate(ROWS)] == [False, True, False, False]
    page.keyboard.press("Enter")
    page.wait_for_function(f"({CARD})()?.name === 'Test Theatre'")
    view = page.evaluate(vs.VIEW)
    assert abs(view["x"] - 5250) < 200 and abs(view["y"] - 1240) < 200 and page.evaluate(ROWS) is None
    assert page.input_value("#q") == "Test Theatre" and page.evaluate("document.activeElement.id") == "place-name"
    assert page.seen.census == [] and page.locator(".pin").count() == 0
    page.keyboard.press("Escape")                                     # the keyboard goes back to the field
    assert page.evaluate(CARD) is None and page.evaluate("document.activeElement.id") == "q"
    assert page.input_value("#q") == ""
    # Escape shuts the list and leaves the text; the Down arrow opens it again
    page.keyboard.type("hall", delay=20)
    page.wait_for_function(f"({ROWS})() !== null")
    page.keyboard.press("Escape")
    assert page.evaluate(ROWS) is None and page.input_value("#q") == "hall"
    page.keyboard.press("ArrowDown")
    assert [r[0] for r in page.evaluate(ROWS)][0] == "Test Hall"
    _clean(page)


def test_go_with_a_places_name_answers_on_the_page_and_an_address_goes_to_the_address_service(open_page, site):
    page = _open(open_page, site)
    page.click("#q")
    page.keyboard.type("court house", delay=15)
    page.wait_for_function(f"({ROWS})() !== null")
    page.keyboard.press("Escape")
    page.click("#search button")
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    assert page.seen.census == [] and page.locator(".pin").count() == 0
    # an address is sent, as ever: the place is let go, the pin drops
    page.fill("#q", "201 w front st")
    page.wait_for_function(f"({ROWS})()?.length === 1")              # the address search alone
    page.keyboard.press("Enter")
    page.wait_for_selector(".pin", state="attached")
    assert len(page.seen.census) == 1 and page.evaluate(CARD) is None and "&p=" not in page.evaluate("location.hash")
    _clean(page)


def test_the_lists_last_row_sends_a_text_that_fits_a_place_on_as_an_address(open_page, site):
    page = _open(open_page, site, answers=None)
    vs.answer_census(page.context, answer=vs.matches(), seen=page.seen.census)     # the service finds nothing
    page.click("#q")
    page.keyboard.type("hall", delay=15)
    page.wait_for_function(f"({ROWS})()?.length === 2")
    page.keyboard.press("ArrowUp")                                    # round to the last row
    assert [r[2] for r in page.evaluate(ROWS)] == [False, True]
    page.keyboard.press("Enter")
    page.wait_for_function("!['', 'Searching…'].includes(document.getElementById('status').textContent)")
    assert len(page.seen.census) == 1 and page.seen.census[0]["address"].startswith("hall")
    assert page.evaluate(CARD) is None and "&p=" not in page.evaluate("location.hash")
    # ... and so does a click on that row
    page.fill("#q", "test hall")
    page.wait_for_function(f"({ROWS})()?.length === 2")
    page.click(".places-row-address")
    page.wait_for_timeout(300)
    assert len(page.seen.census) == 2 and page.evaluate(CARD) is None
    _clean(page)


# ---- the About page ----------------------------------------------------------------------------------------------------

def test_the_about_page_lists_the_places_as_plain_links_where_the_map_has_places(open_page, site):
    page = open_page(site.about, wait=False)
    page.wait_for_function("document.querySelectorAll('#place-links li').length > 0")
    links = page.eval_on_selector_all("#place-links li", "els => els.map((li) => [li.querySelector('a').getAttribute('href'), "
                                      "li.querySelector('a').textContent, li.querySelector('.what').textContent])")
    assert links == [[f"index.html#p={q['id']}", q["name"], q["kind"]] for q in vs.places_doc(DEFAULT_VERSION)["places"]]
    assert page.locator("#place-links-intro").is_visible() and len(links) == 6
    _clean(page)
    # a link opens the map at its place
    page.click("#place-links a >> nth=0")
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    # a cut without a places file, and the places switched off: no list, and nothing is asked for
    for query in (f"?v={CUT}", "?places=off"):
        page = open_page(f"{site.about}{query}", wait=False)
        page.wait_for_function("document.querySelectorAll('#data-credits li').length > 0")
        page.wait_for_timeout(300)
        assert page.locator("#place-links").is_hidden() and page.locator("#place-links-intro").is_hidden()
        assert not [p for p in _asked(page) if "places" in p], query
        _clean(page)
    # ... nor in the offline copy, which has no file of places (scripts/27_offline_copy.py marks both pages)
    html = (VIEWER / "about.html").read_text().replace('<html lang="en">', '<html lang="en" data-offline="1">', 1)
    page = open_page("about:blank", wait=False)
    page.route("**/viewer/about.html", lambda route: route.fulfill(status=200, content_type="text/html", body=html))
    page.goto(site.about)
    page.wait_for_function("document.querySelectorAll('#data-credits li').length > 0")
    page.wait_for_timeout(300)
    assert page.locator("#place-links").is_hidden() and not [p for p in _asked(page) if "places" in p]


# ---- a phone ------------------------------------------------------------------------------------------------------------

TAP_CLOCK = """() => { window.__tap = null; window.__card = null;
  addEventListener('pointerup', (e) => { window.__tap = e.timeStamp; }, { capture: true });
  const c = document.querySelector('.place-card');
  new MutationObserver(() => { if (!c.hidden && window.__card === null) window.__card = performance.now(); })
    .observe(c, { attributes: true, attributeFilter: ['hidden'] }); }"""


def test_a_tap_is_answered_at_once_and_a_double_tap_chooses_nothing(open_page, site):
    page = _open(open_page, site, at=(3680, 2560), z=1, **PHONE)
    on = lambda x, y: [195 + (x - 3680), 422 + (y - 2560)]  # noqa: E731
    page.touchscreen.tap(*on(3560, 2700))                             # the first touch, beside the hall: the files come
    page.wait_for_selector(".place-card", state="attached")
    page.wait_for_timeout(500)
    page.evaluate(TAP_CLOCK)
    page.touchscreen.tap(*on(*HALL))
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    waited = page.evaluate("window.__card - window.__tap")
    assert waited < 150, waited                                       # not held back to see whether a second tap follows
    assert page.evaluate("location.hash").endswith("&p=test-hall")
    # a double tap zooms the map, chooses nothing and lets go of nothing: the hall stays chosen
    page.wait_for_timeout(500)
    z0 = page.evaluate(vs.VIEW)["z"]
    for _ in range(2):
        page.touchscreen.tap(*on(3640, 2600))
    page.wait_for_function(f"({vs.VIEW})().z > {z0}")
    page.wait_for_timeout(500)
    assert page.evaluate(f"({CARD})()?.name") == "Test Hall"
    # ... also when it falls BESIDE the chosen place (in the hall's notch): its first tap let the hall go, and
    # the second puts it back
    page.evaluate("location.hash = '#x=3680&y=2560&z=1.000&p=test-hall'")
    page.wait_for_function(f"Math.abs(({vs.VIEW})().z - 1) < 0.001 && ({CARD})()?.name === 'Test Hall'")
    page.wait_for_timeout(400)
    for _ in range(2):
        page.touchscreen.tap(*on(*NOTCH))
    page.wait_for_function(f"({vs.VIEW})().z > 1.5")
    page.wait_for_timeout(500)
    assert page.evaluate(f"({CARD})()?.name") == "Test Hall" and page.evaluate("location.hash").endswith("&p=test-hall")
    page.keyboard.press("Escape")
    # ... nor does it choose the place it lands on
    page.evaluate("location.hash = '#x=3680&y=2560&z=1.000'")
    page.wait_for_timeout(300)
    for _ in range(2):
        page.touchscreen.tap(*on(3640, 2600))
    page.wait_for_timeout(700)
    assert page.evaluate(CARD) is None and "&p=" not in page.evaluate("location.hash")
    _clean(page)


def test_taps_pair_as_the_library_pairs_them(open_page, site):
    # A quick tap opens a pair and the next quick tap closes it: a double tap only if it fell within reach of
    # the first. A tap elsewhere and then two on the hall are a pair that is no double tap, and a tap of its
    # own: the map does not zoom, and the hall is chosen.
    page = _open(open_page, site, at=(3680, 2560), z=1, **PHONE)
    on = lambda x, y: [195 + (x - 3680), 422 + (y - 2560)]  # noqa: E731
    page.touchscreen.tap(*on(3560, 2700))
    page.wait_for_selector(".place-card", state="attached")
    page.wait_for_timeout(500)
    page.touchscreen.tap(*on(3560, 2700))
    page.touchscreen.tap(*on(*HALL))
    page.touchscreen.tap(*on(*HALL))
    page.wait_for_timeout(700)
    assert page.evaluate(f"({CARD})()?.name") == "Test Hall" and page.evaluate(vs.VIEW)["z"] == pytest.approx(1)
    _clean(page)


# When the search's pin left the page (looked for with every frame: the library takes the pin's own box away)
PIN_CLOCK = """() => { window.__pinGone = null;
  const look = () => { if (document.querySelector('.pin')) requestAnimationFrame(look); else window.__pinGone = performance.now(); };
  requestAnimationFrame(look); }"""


def test_a_taps_choice_takes_a_searchs_pin_away_only_once_no_second_tap_has_followed(open_page, site):
    page = _open(open_page, site, at=(3680, 2560), z=1, **PHONE)
    on = lambda x, y: [195 + (x - 3680), 422 + (y - 2560)]  # noqa: E731
    page.fill("#q", "201 w front st")
    page.keyboard.press("Enter")
    page.wait_for_selector(".pin", state="attached")
    page.wait_for_selector(".place-card", state="attached")           # (the typing brought the places' files)
    # back to the hall (the search took the map to the address); an address other than the page's own, so that it counts as pasted
    page.evaluate("location.hash = '#x=3681&y=2560&z=1.000'")
    page.wait_for_function(f"Math.abs(({vs.VIEW})().x - 3681) < 2 && Math.abs(({vs.VIEW})().y - 2560) < 2")
    page.wait_for_timeout(400)
    assert page.locator(".pin").count() == 1
    page.evaluate(TAP_CLOCK)
    page.evaluate(PIN_CLOCK)
    # a double tap on a place: nothing is chosen, and the pin stays
    for _ in range(2):
        page.touchscreen.tap(*on(*HALL))
    page.wait_for_timeout(700)
    assert page.evaluate(CARD) is None and page.locator(".pin").count() == 1 and page.evaluate("window.__pinGone") is None
    # one tap: the card is there at once, the pin goes when the tap can no longer become a double tap
    page.evaluate("location.hash = '#x=3680&y=2560&z=1.000'")
    page.wait_for_function(f"Math.abs(({vs.VIEW})().z - 1) < 0.001")
    page.wait_for_timeout(400)
    page.evaluate("window.__card = null")
    page.touchscreen.tap(*on(*HALL))
    page.wait_for_function("window.__pinGone !== null")
    waited = page.evaluate("window.__pinGone - window.__card")
    assert 200 < waited < 900, waited
    assert page.evaluate(f"({CARD})()?.name") == "Test Hall" and page.locator(".pin").count() == 0
    _clean(page)


def test_a_pens_tap_chooses_a_place_and_does_not_zoom_the_map(open_page, site):
    page = _open(open_page, site, at=(3680, 2560), z=1)
    _wake(page)
    x, y = _on_screen(*HALL, at=(3680, 2560), z=1)
    cdp = page.context.new_cdp_session(page)
    for kind, buttons in (("mousePressed", 1), ("mouseReleased", 0)):
        cdp.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "buttons": buttons,
                                              "clickCount": 1, "pointerType": "pen"})
    page.wait_for_function(f"({CARD})()?.name === 'Test Hall'")
    page.wait_for_timeout(400)
    assert page.evaluate(vs.VIEW)["z"] == pytest.approx(1)
    _clean(page)


def test_the_list_on_a_phone_shows_whole_rows_and_always_the_address_search(open_page, site):
    page = _open(open_page, site, **PHONE)
    page.tap("#q")
    page.keyboard.type("t", delay=20)
    page.wait_for_function(f"({ROWS})() !== null")
    rows = page.evaluate(ROWS)
    assert rows[-1][0] == "Look up “t” as an address" and 2 <= len(rows) <= 7
    fits = page.evaluate("""() => { const l = document.getElementById('places-list'), b = l.getBoundingClientRect();
      const last = l.lastElementChild.getBoundingClientRect();
      return [l.scrollHeight <= l.clientHeight + 1, last.bottom <= b.bottom + 0.5, b.height / innerHeight,
              [...l.children].every((r) => r.getBoundingClientRect().height >= 44)]; }""")
    assert fits[0] and fits[1] and fits[2] <= 0.26 and fits[3], fits   # nothing to scroll, a quarter of the window at most
    _clean(page)
