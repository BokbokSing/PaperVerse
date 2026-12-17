#!/usr/bin/env python3
"""Build checkerboard GIF previews from the runtime atlas for human motion QA."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
ATLAS_PATH = ROOT / "public/assets/animations/mascot/xiaobai/spritesheet.png"
MANIFEST_PATH = ROOT / "assets-source/mascot/xiaobai/model/animation-manifest.json"
OUTPUT_DIR = ROOT / "docs/qa/mascot-v3/previews"


def checkerboard(size: tuple[int, int], square: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#f5f6f5")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], square):
        for x in range(0, size[0], square):
            if (x // square + y // square) % 2:
                draw.rectangle((x, y, x + square - 1, y + square - 1), fill="#dde2df")
    return image


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    geometry = manifest["geometry"]
    cell_size = (int(geometry["cellWidth"]), int(geometry["cellHeight"]))
    atlas = Image.open(ATLAS_PATH).convert("RGBA")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    previews: dict[str, tuple[list[Image.Image], list[int]]] = {}
    for motion in manifest["motions"]:
        frames: list[Image.Image] = []
        row = int(motion["row"])
        for column in range(int(motion["frames"])):
            frame = atlas.crop(
                (
                    column * cell_size[0],
                    row * cell_size[1],
                    (column + 1) * cell_size[0],
                    (row + 1) * cell_size[1],
                )
            )
            background = checkerboard(cell_size)
            background.alpha_composite(frame)
            frames.append(background.convert("RGB"))
        previews[motion["id"]] = (frames, list(motion["durationsMs"]))

    fold_frames, fold_durations = previews["fold"]
    previews["unfold"] = (list(reversed(fold_frames)), list(reversed(fold_durations)))

    for motion_id, (frames, durations) in previews.items():
        frames[0].save(
            OUTPUT_DIR / f"{motion_id}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0 if motion_id in {"thinking", "waiting", "sleep"} else 1,
            disposal=2,
            optimize=False,
        )
    print(f"Rendered {len(previews)} Xiaobai QA previews to {OUTPUT_DIR.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
