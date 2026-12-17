#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.hunyuan_official_texture import (  # noqa: E402
    run_hunyuan_official_texture_reproduction,
)
from src.lowpoly_paper.hunyuan_paint_hybrid import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PAINT_MODEL_ROOT,
    DEFAULT_PAINT_SUBFOLDER,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the unmodified official Hunyuan3D-Paint texture route for "
            "one prepared object. This script does not use Mac hybrid bake or "
            "adapted MPS patches."
        )
    )
    parser.add_argument("--object-id", required=True, help="Object id in Hunyuan multi-view input manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Prepared Hunyuan input manifest.")
    parser.add_argument("--input-glb", type=Path, help="Input shape GLB. Defaults to artifacts/hunyuan3d_2mv/{object_id}/model/hunyuan3d_2mv_shape.glb.")
    parser.add_argument("--source-image", type=Path, help="Source image for official Paint. Defaults to the manifest front view.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root.")
    parser.add_argument("--paint-model-root", type=Path, default=DEFAULT_PAINT_MODEL_ROOT, help="Local Hunyuan3D-2 Paint model root.")
    parser.add_argument("--paint-subfolder", default=DEFAULT_PAINT_SUBFOLDER, help="Paint subfolder under the model root.")
    parser.add_argument("--force-attempt", action="store_true", help="Attempt official pipeline initialization even when preflight blockers are present.")
    parser.add_argument("--conditioning-view", choices=("front", "left", "back"), default="front")
    args = parser.parse_args(argv)

    report = run_hunyuan_official_texture_reproduction(
        args.object_id,
        manifest_path=args.manifest,
        input_glb=args.input_glb,
        source_image=args.source_image,
        output_root=args.output_root,
        paint_model_root=args.paint_model_root,
        paint_subfolder=args.paint_subfolder,
        force_attempt=args.force_attempt,
        conditioning_view=args.conditioning_view,
    )
    print(json.dumps({
        "status": report.get("status"),
        "object_id": args.object_id,
        "report": report.get("outputs", {}).get("report"),
        "quality_gate": report.get("outputs", {}).get("quality_gate"),
        "can_claim_official_hunyuan_texture": report.get("claim_boundary", {}).get("can_claim_official_hunyuan_texture", False),
        "failure_reason": report.get("failure_reason", ""),
        "blocking_reasons": report.get("blocking_reasons", []),
    }, ensure_ascii=False))
    return 0 if report.get("status") == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
