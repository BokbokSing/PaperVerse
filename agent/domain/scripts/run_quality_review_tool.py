#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.mesh import read_mesh  # noqa: E402
from src.lowpoly_paper.quality import quality_report  # noqa: E402
from src.lowpoly_paper.unfold import unfold_mesh  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review manufacturing and product evidence without weakening quality gates.")
    parser.add_argument("--abstract-mesh", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paper", default="A4")
    parser.add_argument("--tab-width-mm", type=float, default=6.0)
    for name in ("recipe", "segments", "semantic-parts", "part-segments", "primitive-graph", "connector-plan", "source-profile"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args(argv)
    try:
        mesh = read_mesh(args.abstract_mesh)
        unfold = unfold_mesh(mesh, paper=args.paper, tab_width=args.tab_width_mm)
        report = quality_report(
            mesh,
            unfold,
            recipe=_optional_object(args.recipe),
            segments=_optional_object(args.segments),
            semantic_parts=_optional_object(args.semantic_parts),
            part_segments=_optional_object(args.part_segments),
            primitive_graph=_optional_object(args.primitive_graph),
            connector_plan=_optional_object(args.connector_plan),
            source_profile=_optional_object(args.source_profile),
        )
        reports = args.output_dir / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        (reports / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        optimization = {
            "hard_failures": report.get("hard_failures", []),
            "optimization_plan": report.get("product_readiness", {}).get("optimization_plan", []),
        }
        (reports / "quality_optimization_plan.json").write_text(json.dumps(optimization, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output_dir / "tool_result.json").write_text(
            json.dumps({"schema_version": "1.0", "tool": "quality.review", "status": "succeeded", "artifacts": {"quality_report": "reports/quality_report.json", "optimization_plan": "reports/quality_optimization_plan.json"}, "report": report}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"quality.review failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _optional_object(path: Path | None) -> dict | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must be an object: {path}")
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
