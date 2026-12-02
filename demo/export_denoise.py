"""Save 50 DDIM frames for the three panel images.

    python demo/export_denoise.py

Frames go in demo/data/frames/<stem>/00.png .. 49.png. Each frame is the
model's photo guess at that step. The last frame is a new draw, not the
scored test PNG.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sampling import draw, save_png

HERE = Path(__file__).resolve().parent
FRAMES = HERE / "data" / "frames"
PANEL = (
    "runway/runway81.tif",
    "storagetanks/storagetanks70.tif",
    "baseballdiamond/baseballdiamond12.tif",
)


def main():
    for relative in PANEL:
        stem = relative.rsplit("/", 1)[-1].replace(".tif", "")
        print(f"sampling {relative}", flush=True)
        frames, _target, seconds, device = draw(relative)
        folder = FRAMES / stem
        for index, frame in enumerate(frames):
            save_png(frame, folder / f"{index:02d}.png")
        print(f"  {len(frames)} frames, {seconds:.1f}s on {device}", flush=True)
    print(f"wrote {FRAMES}", flush=True)


if __name__ == "__main__":
    main()
