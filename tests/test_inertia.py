"""Map inertia (viewer/inertia.js): a quick drag keeps gliding after release.

The glide's direction and speed must come from the same recent movement.
OpenSeadragon's built-in "flick" takes direction from only the last 50 ms
sample but smooths speed over several, so a drag that pauses just before
release glides backward (seen Nov. 22, 2026, in 2 of 8 test drags). These
tests pin down glide() on synthetic pointer samples, then drive real mouse
drags in the viewer, served from 127.0.0.1 beside a synthetic map of Media
(tests/viewer_site.py; nothing needs to be running beforehand)."""

import re

import pytest

import viewer_site as vs
from pixelmedia.projection import REPO_ROOT


@pytest.fixture(scope="module")
def browser():
    # One Playwright for the whole module: a second sync_playwright() inside
    # the first one fails
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = vs.launch(p)
        yield b
        b.close()


@pytest.fixture(scope="module")
def viewer_url(tmp_path_factory):
    """The map page beside a synthetic map at the default version, on a free loopback port."""
    root = tmp_path_factory.mktemp("inertia_site")
    vs.link_viewer(root)
    version = re.search(r'export const DEFAULT_VERSION = "([^"]+)"', (REPO_ROOT / "viewer" / "mapfile.js").read_text()).group(1)
    vs.write_map(root, version)
    with vs.serve(root) as base:
        yield f"{base}/viewer/index.html"


@pytest.fixture(scope="module")
def js(browser):
    src = (REPO_ROOT / "viewer" / "inertia.js").read_text()
    page = browser.new_page()
    page.set_content("<html></html>")
    page.add_script_tag(content=src + "\nwindow.I = { glide, MOMENTUM_S, MIN_SPEED, MAX_GLIDE_PX }; window.__ready = true;",
                        type="module")
    page.wait_for_function("window.__ready === true")
    yield lambda expr, arg=None: page.evaluate(f"(arg) => {{ const I = window.I; {expr} }}", arg)
    page.close()


def _drag(x_per_ms, ms=100, step=10, x0=800.0):
    """Synthetic samples of a steady drag: [t, x, y] every `step` ms."""
    return [[t, x0 + x_per_ms * t, 450.0] for t in range(0, ms + 1, step)]


def test_steady_drag_glides_the_same_way(js):
    # 3 px/ms to the left = 3,000 px/s: glide is momentum x velocity
    got = js("return [I.glide(arg, 100), I.MOMENTUM_S];", _drag(-3))
    (dx, dy), momentum = got
    assert dx == pytest.approx(-3000 * momentum) and dy == pytest.approx(0)


def test_pause_before_release_means_no_glide(js):
    # The bug: drag left, hold still 150 ms (still reporting the same spot), release.
    # No glide at all (not a backward one)
    samples = _drag(-3) + [[180, 500.0, 450.0], [250, 501.0, 450.0]]
    assert js("return I.glide(arg, 250);", samples) is None
    assert js("return I.glide(arg, 250);", _drag(-3)) is None  # last movement 150 ms before release


def test_slow_drag_does_not_glide(js):
    assert js("return [I.glide(arg, 100), I.MIN_SPEED];", _drag(-0.05))[0] is None  # 50 px/s


def test_glide_is_capped(js):
    dx, dy = js("return I.glide(arg, 100);", _drag(-40))  # a 40,000 px/s jitter
    assert abs(dx) == pytest.approx(js("return I.MAX_GLIDE_PX;"))


def test_direction_uses_recent_movement_only(js):
    # Moved right long ago, then left quickly in the last 100 ms: glide goes left
    samples = [[0, 0.0, 450.0], [200, 600.0, 450.0]] + [[200 + t, 600.0 - 3 * t, 450.0] for t in range(10, 101, 10)]
    dx, _ = js("return I.glide(arg, 300);", samples)
    assert dx < 0


def test_too_few_samples(js):
    assert js("return [I.glide([], 0), I.glide([[0, 1, 1]], 0)];") == [None, None]


# --- the real viewer -----------------------------------------------------------

CENTER_X = """(() => { const v = OpenSeadragon.getViewer(document.getElementById('map')); const it = v.world.getItemAt(0);
  const z = it.viewportToImageZoom(v.viewport.getZoom(true));
  return it.viewportToImageCoordinates(v.viewport.getCenter(false)).x * z; })()"""
# Back to where the page opened (State Street), at once. Media's map is about
# 4,100 screen px wide at the opening zoom, so a dozen drags the same way
# would run into its edge, where the viewer rightly stops.
RESET = """(() => { const v = OpenSeadragon.getViewer(document.getElementById('map'));
  v.viewport.panTo(window.__start, true); v.viewport.applyConstraints(true); })()"""


# The page's own record of a drag, and what glide() makes of it ([dx, dy] or
# null): the pointer events with the times and positions inertia.js works from
WATCH = """(() => { window.__ptr = [];
  for (const type of ['pointerdown', 'pointermove', 'pointerup'])
    addEventListener(type, (e) => window.__ptr.push([type, e.timeStamp, e.clientX, e.clientY]), true); })()"""
EXPECTED = """() => import('./inertia.js').then(({ glide }) => {
  const ev = window.__ptr, down = ev.map((e) => e[0]).lastIndexOf('pointerdown'), up = ev.map((e) => e[0]).lastIndexOf('pointerup');
  const samples = ev.slice(down, up).map(([, t, x, y]) => [t, x, y]);
  return glide(samples, ev[up][1]); })"""


class _Mouse:
    """A mouse whose events carry the times the test gives them.

    inertia.js reads each pointer event's own time stamp. Driven the usual
    way, those are whenever the events happen to arrive, and on a busy
    machine a "quick" drag arrives slowly (0.1 s between moves was seen here
    while other jobs ran), which is a different drag. Chromium's
    Input.dispatchMouseEvent takes the time stamp to put on the event, so a
    drag is exactly as quick as the test says however long it takes to send."""

    NOW = "(performance.timeOrigin + performance.now()) / 1000"  # the page's clock, seconds since 1970

    def __init__(self, page):
        self.page = page
        self.cdp = page.context.new_cdp_session(page)
        self.t = 0.0  # the last event's time; later events are later, and none is in the future

    def _send(self, kind, x, held, after_ms):
        self.t += after_ms / 1000
        self.cdp.send("Input.dispatchMouseEvent", {
            "type": kind, "x": x, "y": 450, "button": "none" if kind == "mouseMoved" and not held else "left",
            "buttons": 1 if held else 0, "clickCount": 0 if kind == "mouseMoved" else 1, "timestamp": self.t})

    def drag(self, pause_ms=0, steps=6, step_ms=16):
        """Drag the map 300 px to the left from the opening view. Returns (how
        far the view center moved right, in screen px; what glide() makes of
        the drag the page saw)."""
        self.page.evaluate(RESET)
        self.page.wait_for_timeout(50)
        x0 = self.page.evaluate(CENTER_X)
        # The whole drag lies in the page's recent past: it ends 0.2 s ago
        took = (20 + steps * step_ms + (pause_ms or 2)) / 1000 + 0.2
        while self.page.evaluate(self.NOW) - took <= self.t:
            self.page.wait_for_timeout(200)
        self.t = self.page.evaluate(self.NOW) - took
        self._send("mouseMoved", 800, False, 0)
        self._send("mousePressed", 800, True, 20)
        for k in range(1, steps + 1):
            self._send("mouseMoved", 800 - 300 * k / steps, True, step_ms)
        # A flick lets go right after the last move; a held drag waits first
        self._send("mouseReleased", 500, False, pause_ms or 2)
        self.page.wait_for_timeout(1100)  # the glide eases out over 0.8 s
        return self.page.evaluate(CENTER_X) - x0, self.page.evaluate(EXPECTED)


@pytest.mark.parametrize("reduced", [False, True])
def test_viewer_drags(browser, viewer_url, reduced):
    page = browser.new_page(viewport={"width": 1600, "height": 900},
                            reduced_motion="reduce" if reduced else "no-preference")
    page.goto(viewer_url)
    vs.wait_for_map(page)
    page.wait_for_timeout(1000)  # the opening view has settled
    page.evaluate("window.__start = OpenSeadragon.getViewer(document.getElementById('map')).viewport.getCenter(true)")
    page.evaluate(WATCH)
    mouse = _Mouse(page)
    fast, paused, slow = [], [], []
    # Three of each (upstream ran five, because drags driven in real time varied; these do not)
    for _ in range(3):
        fast.append(mouse.drag())
        paused.append(mouse.drag(pause_ms=200))
    slow.append(mouse.drag(steps=60, step_ms=60))
    page.close()
    # What the page saw is what was meant: quick drags that glide() would carry on, and two kinds it would not
    assert all(g is not None and g[0] < 0 and g[1] == 0 for _, g in fast), fast
    assert all(g is None for _, g in paused + slow), (paused, slow)
    # Dragging 300 px left moves the view center 300 px right
    if reduced:
        assert all(abs(d - 300) < 3 for d, _ in fast + paused + slow), (fast, paused, slow)
    else:
        assert all(d > 330 and d == pytest.approx(300 - g[0], abs=3) for d, g in fast), fast  # every quick drag glides on, never back
        assert all(abs(d - 300) < 3 for d, _ in paused), paused  # a pause before release: no glide
        assert all(abs(d - 300) < 3 for d, _ in slow), slow
