"""Drive render/index.html in headless Chromium from Python.

ES modules don't load from file:// URLs, so the repo is served over a local
HTTP server on a free port for the life of the context manager.

Also here: what a colour frame must not show (frame_shares, frame_limits,
frame_faults) and whether a scene's texture is the one it was written with
(texture_fault), for scripts/06_render.py.
"""

from __future__ import annotations

import base64
import functools
import http.server
import io
import threading

import numpy as np
from PIL import Image

from .projection import REPO_ROOT


# How long a scene may take to load (a whole-area scene of tens of thousands
# of prisms and an 11,000 px ground texture needs well under a minute), and
# how often the wait looks for a page error
LOAD_TIMEOUT_S = 300.0
LOAD_POLL_MS = 1000


# ---------------------------------------------------------------- what a colour frame must not show
#
# The page fails when the ground texture does not reach the GPU (render.js).
# What can still go wrong shows only in the picture, and no check read a
# colour frame: the alignment check works on masks, which need no texture.
# Three things a frame should hold next to nothing of:
#   black        ground and roofs without their picture
#   background   the renderer's clear colour: ground the scene does not hold
#   fill         the photo's fill grey: ground no photo tile covers
# Each is counted in patches (_in_patch: pixels within one level of the
# colour around a pixel whose four neighbours are of it too), because single
# pixels of such colours are the photo's own: asphalt is grey. Of Media's 28
# frames (Nov. 24) the worst holds 0.69 % of pixels within two levels of the
# fill grey, but 0.06 % in patches; of the background 0.009 % and none; of
# black none. The limit is 1 % of a frame (10,500 px of a 1,024 px frame, 30
# m by 30 m of ground): the lead's number for the Nov. 24 fix round, 15
# times the worst frame's patches. A photo tile gone from disk is 2.7 % of a
# frame when it lies in one. A config switches the check on with
# "frame_check" (frame_limits); without the key no frame is checked.

BACKGROUND_RGB = (191, 200, 210)  # render/render.js: const background = new THREE.Color(0xbfc8d2)
FILL_RGB = (128, 128, 128)  # photogrid.FILL_CLIPPED: a pixel of a clipped area's photo without a tile
BLACK_MAX = 8  # every channel at or under this is black (the review's measure; deep shade in the photo is 20 and up)
PATCH_TOLERANCE = 1  # levels a patch's pixels may differ from the colour (JPEG, the GPU's rounding)
FRAME_LIMITS = {"black": 0.01, "background": 0.01, "fill": 0.01}
_FAULT_NAMES = {"black": "black", "background": "the renderer's background", "fill": "the photo's fill grey"}


def _in_patch(match: np.ndarray) -> np.ndarray:
    """The matching pixels that belong to a patch: those whose four
    neighbours all match (the patch's core; beyond the frame's edge, the
    edge pixel counts for its missing neighbour) and the matching pixels
    around the core (its rim). A rectangle of the colour counts whole; a
    single pixel, a line one pixel wide or a diagonal do not count."""
    p = np.pad(match, 1, mode="edge")
    core = match & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    c = np.pad(core, 1)
    around = np.zeros_like(core)
    for i in range(3):
        for j in range(3):
            around |= c[i:i + core.shape[0], j:j + core.shape[1]]
    return match & around


def frame_shares(image) -> dict:
    """{"black", "background", "fill"}: the share of a colour frame's pixels
    (0 to 1, rounded to five places) that lie in a patch of black, of the
    renderer's background or of the photo's fill grey. image: a PIL image
    or an (H, W, 3) uint8 array."""
    rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"a colour frame is an (H, W, 3) RGB array, got shape {rgb.shape}")
    rgb = rgb[..., :3].astype(np.int16)

    def near(colour):
        return np.abs(rgb - np.asarray(colour, np.int16)).max(axis=2) <= PATCH_TOLERANCE

    found = {"black": rgb.max(axis=2) <= BLACK_MAX, "background": near(BACKGROUND_RGB), "fill": near(FILL_RGB)}
    return {name: round(float(_in_patch(match).mean()), 5) for name, match in found.items()}


def frame_limits(cfg: dict) -> dict | None:
    """The limits scripts/06_render.py holds every colour frame to, from the
    config key "frame_check":
      absent, null or false  None: frames are not checked (as before)
      true                   FRAME_LIMITS: at most 1 % of a frame each
      {"fill": 0.05, ...}    FRAME_LIMITS with these shares instead (0 to 1);
                             null for a name switches that one off (an area
                             cut along a boundary shows fill grey beyond it)
    An unknown name or a share outside 0 to 1 raises ValueError."""
    setting = cfg.get("frame_check")
    if setting is None or setting is False:
        return None
    limits = dict(FRAME_LIMITS)
    if setting is True:
        return limits
    if not isinstance(setting, dict):
        raise ValueError(f'"frame_check" must be true, false or limits by name ({", ".join(FRAME_LIMITS)}), '
                         f"not {setting!r}")
    for name, share in setting.items():
        if name not in FRAME_LIMITS:
            raise ValueError(f'"frame_check": unknown name {name!r} (known: {", ".join(FRAME_LIMITS)})')
        if share is not None and (isinstance(share, bool) or not isinstance(share, (int, float))
                                  or not 0 <= share <= 1):
            raise ValueError(f'"frame_check": the limit for {name!r} must be a share from 0 to 1 or null, '
                             f"not {share!r}")
        limits[name] = share
    return limits


def frame_faults(image, limits: dict | None) -> list[str]:
    """What a colour frame shows more of than `limits` allow (frame_limits),
    one sentence each; [] when it is in order or when there are no limits."""
    if not limits:
        return []
    shares = frame_shares(image)
    return [f"{100 * shares[name]:.1f} % of the frame is {_FAULT_NAMES[name]} (limit {100 * limit:g} %)"
            for name, limit in limits.items() if limit is not None and shares[name] > limit]


def texture_fault(scene: dict, root=None) -> str | None:
    """Is the ground texture on disk the one a scene was written with? None
    when it is, or when the scene does not say; else a sentence.

    scripts/05_build_scene.py renames a scene and its texture one right
    after the other; a build killed in between leaves the new scene over
    the texture of the build before it, and a render of the two draws the
    roofs of one photo with the colours of another. A scene of the build's
    cached steps therefore names its texture's sha256 (scene["ground"]
    ["sha256"]). A scene without the entry (written before it existed, or
    for an area without those steps) is rendered as it always was. root:
    the folder scene["ground"]["image"] is relative to (default: the
    repository)."""
    import hashlib
    from pathlib import Path

    ground = scene.get("ground") or {}
    named = ground.get("sha256")
    if not named:
        return None
    image = ground["image"]
    path = Path(REPO_ROOT if root is None else root) / image
    if not path.exists():
        return f"the scene's ground texture {image} is not there: build the scene again (scripts/05_build_scene.py)"
    found = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            found.update(block)
    if found.hexdigest() == named:
        return None
    return (f"the scene was written with another ground texture than the {image} on disk (sha256 {named[:12]}... in "
            f"the scene, {found.hexdigest()[:12]}... on disk): a build that did not finish leaves them so. Build the "
            "scene again (scripts/05_build_scene.py)")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class Renderer:
    """with Renderer(scene_rel_path, size) as r: img = r.frame(i) / r.view(frustum)"""

    def __init__(self, scene_rel: str, size: int, page: str = "render/index.html"):
        """page: the renderer page, relative to the repo (tests point it at a
        copy of an earlier render.js to compare outputs)."""
        self.scene_rel = scene_rel
        self.size = size
        self.page_rel = page

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        handler = functools.partial(_QuietHandler, directory=str(REPO_ROOT))
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.launch(args=["--enable-gpu", "--ignore-gpu-blocklist"])
        self.page = self.browser.new_page(viewport={"width": self.size, "height": self.size})
        errors = []
        self.page.on("pageerror", lambda e: errors.append(str(e)))
        self.page.goto(f"http://127.0.0.1:{self.httpd.server_port}/{self.page_rel}?scene={self.scene_rel}")
        # Wait for the scene in short turns: an error thrown while the page
        # builds it (a missing scene file, a texture over the GPU's limit, a
        # prism the renderer cannot extrude) means it will never be ready,
        # and waiting out the whole time limit for it took five minutes.
        import time

        from playwright.sync_api import TimeoutError as PlaywrightTimeout

        deadline = time.monotonic() + LOAD_TIMEOUT_S
        ready = False
        while not ready and not errors and time.monotonic() < deadline:
            try:
                self.page.wait_for_function("window.sceneReady === true", timeout=LOAD_POLL_MS)
                ready = True
            except PlaywrightTimeout:
                pass
            except Exception as exc:  # the page or the browser is gone
                errors.append(str(exc))
        if not ready:
            self.__exit__(None, None, None)
            raise SystemExit(f"scene failed to load: {errors}")
        self.info = self.page.evaluate("window.rendererInfo")
        return self

    def _decode(self, data_url: str) -> Image.Image:
        return Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGB")

    def frame(self, index: int, mode: str = "color") -> Image.Image:
        return self._decode(self.page.evaluate("([i, m]) => window.renderFrame(i, m)", [index, mode]))

    def view(self, frustum: dict, mode: str = "color") -> Image.Image:
        return self._decode(self.page.evaluate("([f, m]) => window.renderView(f, m)", [frustum, mode]))

    def __exit__(self, *exc):
        try:
            self.browser.close()
            self._pw.stop()
        finally:
            self.httpd.shutdown()
