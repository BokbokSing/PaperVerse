#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.hunyuan_paint_hybrid import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PAINT_MODEL_ROOT,
    DEFAULT_PAINT_SUBFOLDER,
    run_hunyuan_paint_views_attempt,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Attempt actual official Hunyuan Paint texture-view generation and write a diagnostic report."
    )
    parser.add_argument("--object-id", required=True, help="Object id in Hunyuan multi-view input manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Prepared Hunyuan input manifest.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root.")
    parser.add_argument("--paint-model-root", type=Path, default=DEFAULT_PAINT_MODEL_ROOT, help="Local Hunyuan3D-2 Paint model root.")
    parser.add_argument("--paint-subfolder", default=DEFAULT_PAINT_SUBFOLDER, help="Paint subfolder under the model root.")
    parser.add_argument("--preferred-device", choices=["auto", "cuda", "mps", "cpu"], default="auto", help="Preferred Paint model device.")
    parser.add_argument("--force-attempt", action="store_true", help="Attempt model initialization even when preflight reports no CUDA.")
    args = parser.parse_args(argv)
    report = run_hunyuan_paint_views_attempt(
        args.object_id,
        manifest_path=args.manifest,
        output_root=args.output_root,
        paint_model_root=args.paint_model_root,
        paint_subfolder=args.paint_subfolder,
        force_attempt=args.force_attempt,
        preferred_device=args.preferred_device,
    )
    print(json.dumps({
        "status": report.get("status"),
        "object_id": args.object_id,
        "report": report.get("report", ""),
        "paint_device_adapter_report": report.get("paint_device_adapter_report", ""),
        "paint_view_generation_gate": report.get("paint_view_generation_gate", ""),
        "can_claim_actual_hunyuan_paint_texture_views": report.get("claim_boundary", {}).get("can_claim_actual_hunyuan_paint_texture_views", False),
        "failure_reason": report.get("failure_reason", ""),
    }, ensure_ascii=False))
    return 0 if report.get("status") == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
