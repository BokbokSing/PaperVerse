from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any
import argparse

from PIL import Image, ImageDraw


VIEW_NAMES = (
    "front", "front_right", "right", "back_right",
    "back", "back_left", "left", "front_left",
)


def generate_vsa_review(
    source_glb: Path,
    output_glb: Path,
    review_root: Path,
    *,
    blender_script: Path,
) -> dict[str, Any]:
    """Create neutral eight-view evidence without claiming a human decision."""

    review_root.mkdir(parents=True, exist_ok=True)
    blender = os.environ.get("LOWPOLY_BLENDER") or shutil.which("blender")
    if not blender:
        mac_blender = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        blender = str(mac_blender) if mac_blender.is_file() else None
    if not blender:
        raise RuntimeError("VSA human-review rendering requires Blender")
    command = [
        blender, "--background", "--python", str(blender_script), "--",
        "--source", str(source_glb), "--output", str(output_glb),
        "--dest", str(review_root / "views"),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=900)
    if completed.returncode != 0:
        diagnostic = "\n".join((completed.stdout + "\n" + completed.stderr).splitlines()[-40:])
        raise RuntimeError(f"VSA Blender review render failed ({completed.returncode}):\n{diagnostic}")
    sheet = contact_sheet(review_root)
    checklist = write_checklist(review_root)
    gate = {
        "schema_version": "1.0",
        "gate": "vsa_geometry_promotion",
        "status": "pending_human_review",
        "decision": None,
        "reviewer": None,
        "reviewed_at": None,
        "observations": [],
        "required_evidence": {
            "contact_sheet": str(sheet.relative_to(review_root.parent)),
            "checklist": str(checklist.relative_to(review_root.parent)),
            "render_report": str((review_root / "views/render_report.json").relative_to(review_root.parent)),
        },
        "blocks_visual_recognizability_claim": True,
        "machine_geometry_gate_is_not_human_promotion": True,
    }
    gate_path = review_root / "manual_review.json"
    gate_path.write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    return gate


def contact_sheet(review_root: Path) -> Path:
    tile = 512
    label_height = 34
    sheet = Image.new("RGB", (tile * 4, (tile + label_height) * 4), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for index, name in enumerate(VIEW_NAMES):
        pair_column = index % 2
        row = index // 2
        for side_index, label in enumerate(("input", "output")):
            path = review_root / "views" / label / f"{name}.png"
            if not path.is_file():
                raise RuntimeError(f"missing VSA review image: {path}")
            with Image.open(path) as opened:
                rendered = opened.convert("RGB").resize((tile, tile))
            column = pair_column * 2 + side_index
            x = column * tile
            y = row * (tile + label_height)
            sheet.paste(rendered, (x, y))
            draw.rectangle((x, y + tile, x + tile, y + tile + label_height), fill=(250, 250, 250))
            draw.text((x + 10, y + tile + 9), f"{name} - {label}", fill=(20, 20, 20))
    destination = review_root / "input_vs_layer_a_contact_sheet.png"
    sheet.save(destination)
    return destination


def write_checklist(review_root: Path) -> Path:
    destination = review_root / "HUMAN_REVIEW_CHECKLIST.md"
    destination.write_text(
        "# VSA Layer-A Geometry Promotion Review\n\n"
        "The grey model is the immutable input; the orange model is the selected VSA geometry carrier.\n\n"
        "- [ ] Input is the intended source model.\n"
        "- [ ] Coordinate frame, scale, and orientation match.\n"
        "- [ ] Main silhouette is preserved in all eight views.\n"
        "- [ ] Persistent limbs, branches, tail, ears, or analogous protrusions remain complete.\n"
        "- [ ] No long spike, sliver fan, collapsed component, or missing component is visible.\n"
        "- [ ] Any bounded self-intersections are acceptable only as downstream diagnostics.\n"
        "- [ ] No texture-quality decision is inferred from the neutral-material renders.\n\n"
        "Record reviewer, time, decision, and observations in `manual_review.json`. Until then, "
        "visual recognizability remains unverified.\n",
        encoding="utf-8",
    )
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate VSA neutral-material human-review evidence.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--blender-script", type=Path, required=True)
    args = parser.parse_args()
    gate = generate_vsa_review(
        args.source,
        args.output,
        args.review_root,
        blender_script=args.blender_script,
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
