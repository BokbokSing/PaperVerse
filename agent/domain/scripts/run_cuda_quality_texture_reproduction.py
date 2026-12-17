#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.cuda_quality_texture import run_cuda_quality_texture_reproduction  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run V1.13 CUDA-quality texture reproduction on a frozen high-poly mesh.")
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--input-glb", type=Path)
    parser.add_argument("--preferred-device", choices=("mps", "cuda", "auto"), default="mps")
    parser.add_argument("--paint-subfolder", default="hunyuan3d-paint-v2-0-turbo")
    parser.add_argument("--atlas-size", type=int, default=2048)
    parser.add_argument("--visibility-resolution", type=int, default=768)
    parser.add_argument("--blender-bin", type=Path)
    parser.add_argument("--cuda-reference-glb", type=Path)
    parser.add_argument("--disable-agent", action="store_true")
    parser.add_argument("--reuse-existing-paint-views", action="store_true")
    parser.add_argument("--enable-palette-quantization", action="store_true")
    parser.add_argument("--enable-source-feature-projection", action="store_true")
    parser.add_argument("--enable-paint-view-harmonization", action="store_true")
    args = parser.parse_args()
    kwargs = {
        "object_id": args.object_id,
        "input_glb": args.input_glb,
        "preferred_device": args.preferred_device,
        "paint_subfolder": args.paint_subfolder,
        "atlas_size": args.atlas_size,
        "visibility_resolution": args.visibility_resolution,
        "blender_bin": args.blender_bin,
        "cuda_reference_glb": args.cuda_reference_glb,
        "use_agent": not args.disable_agent,
        "reuse_existing_paint_views": args.reuse_existing_paint_views,
        "enable_palette_quantization": args.enable_palette_quantization,
        "enable_source_feature_projection": args.enable_source_feature_projection,
        "enable_paint_view_harmonization": args.enable_paint_view_harmonization,
    }
    if args.manifest:
        kwargs["manifest_path"] = args.manifest
    result = run_cuda_quality_texture_reproduction(**kwargs)
    print(json.dumps({
        "status": result["status"],
        "outputs": result.get("outputs", {}),
        "hard_failures": result.get("quality_gate", {}).get("hard_failures", []),
    }, ensure_ascii=False))
    return 0 if result["status"] == "passed_texture_gate" else 2


if __name__ == "__main__":
    raise SystemExit(main())
