"""Render every frame of the lattice with headless Chromium.

Writes:

  output/renders/<frame>.png         1024 x 1024 render frames
  output/renders/mosaic.png          all frames pasted on the lattice
  output/renders/mosaic_preview.jpg  the mosaic at 1/4 size for a quick look

(--mode mask writes building silhouettes to output/masks/ instead.)

With "frame_check" in the area config (pixelmedia.browser_render.frame_limits)
the run stops at the first colour frame that shows more than its limit (1 %)
of black, of the renderer's background or of the photo's fill grey: ground
or roofs without their picture, ground the scene does not hold, ground no
photo tile covers. The frame is kept as rejected_<frame>.png for a look, and
no mosaic is written. Without the key no frame is checked.

A scene that names its ground texture's sha256 (scenes of the build's cached
steps do) is not rendered when the texture on disk is another one: a scene
build that was killed between renaming the two leaves them so
(pixelmedia.browser_render.texture_fault). A scene without the entry is
rendered as before.

Usage: uv run python scripts/06_render.py [--mode mask] [--only frame_02_01]
"""

import argparse
import json

from PIL import Image

from pixelmedia.browser_render import Renderer, frame_faults, frame_limits, texture_fault
from pixelmedia.projection import REPO_ROOT, area_dir, load_config
from pixelmedia.scenes import scene_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="color", choices=["color", "mask"])
    ap.add_argument("--only", help="render just this frame name")
    args = ap.parse_args()

    cfg = load_config()
    out_dir = area_dir(cfg, "renders" if args.mode == "color" else "masks")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Masks are black by nature: only colour frames are held to the limits
    limits = frame_limits(cfg) if args.mode == "color" else None

    images = {}
    # One scene for small areas; one per render tile for large ones. Each
    # scene's frames are rendered from that scene only.
    for scene_rel in scene_paths(cfg):
        scene = json.loads((REPO_ROOT / scene_rel).read_text())
        # A scene that names its texture (its sha256) is drawn with that texture or not at all
        fault = texture_fault(scene, REPO_ROOT)
        if fault:
            raise SystemExit(f"{scene_rel}: {fault}. No frame of it was rendered")
        size = scene["frame_px"]
        todo = [(i, f) for i, f in enumerate(scene["frames"]) if not args.only or f["name"] == args.only]
        if not todo:
            continue
        with Renderer(scene_rel, size) as r:
            print("renderer:", scene_rel, r.info)
            for i, f in todo:
                img = r.frame(i, args.mode)
                rejected = out_dir / f"rejected_{f['name']}.png"
                faults = frame_faults(img, limits)
                if faults:
                    img.save(rejected)
                    raise SystemExit(f"{f['name']} of {scene_rel} is not in order: {'; '.join(faults)}. The frame "
                                     f"is kept as {rejected} (not as a frame); the frames after it were not "
                                     "rendered. A texture cut short or photo tiles missing from disk do this: "
                                     "build the scene again (scripts/05_build_scene.py)")
                rejected.unlink(missing_ok=True)
                img.save(out_dir / f"{f['name']}.png")
                if args.mode == "color" and not args.only:
                    images[(f["col"], f["row"])] = img
                print(f"  {f['name']}")

    if args.only or args.mode != "color":
        return
    cols = max(c for c, _ in images) + 1
    rows = max(r for _, r in images) + 1
    # Clipped areas leave empty lattice cells; they stay black
    mosaic = Image.new("RGB", (cols * size, rows * size))
    for (c, r), img in images.items():
        mosaic.paste(img, (c * size, r * size))
    mosaic.save(out_dir / "mosaic.png")
    mosaic.resize((mosaic.width // 4, mosaic.height // 4), Image.LANCZOS).save(
        out_dir / "mosaic_preview.jpg", quality=88
    )
    print(f"mosaic {mosaic.size} -> {out_dir / 'mosaic.png'}")


if __name__ == "__main__":
    main()
