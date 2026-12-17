#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.multiview_dataset import DEFAULT_OUTPUT_ROOT  # noqa: E402
from src.lowpoly_paper.multiview_papercraft import run_multiview_papercraft_pipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the integrated multi-view papercraft baseline.")
    parser.add_argument("--object-id", required=True, help="Standardized multi-view object id.")
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Standardized multi-view assets root.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts" / "multiview_pipeline", help="Pipeline output root.")
    parser.add_argument("--sf3d-dir", type=Path, default=None, help="Optional real SF3D output directory containing mesh.glb/texture artifacts.")
    parser.add_argument("--paper", default="A4", help="Paper preset for unfold.")
    parser.add_argument("--tab-width-mm", type=float, default=6.0, help="Glue tab width for unfold.")
    args = parser.parse_args(argv)

    try:
        report = run_multiview_papercraft_pipeline(
            args.object_id,
            assets_root=args.assets_root,
            output_root=args.output_root,
            sf3d_dir=args.sf3d_dir,
            paper=args.paper,
            tab_width_mm=args.tab_width_mm,
        )
    except Exception as exc:
        print(f"multiview papercraft pipeline failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps({
        "status": report["status"],
        "object_id": report["object_id"],
        "output_dir": report["output_dir"],
        "abstract_mesh": report["abstract_mesh"]["path"],
        "layout_svg": report["unfold"]["layout_svg"],
        "can_claim_manufacturable_abstract_mesh": report["claims"]["can_claim_manufacturable_abstract_mesh"],
        "can_claim_true_3d_reconstruction": report["claims"]["can_claim_true_3d_reconstruction"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
