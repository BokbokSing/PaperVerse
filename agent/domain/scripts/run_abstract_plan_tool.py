#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.abstract_plan import write_abstract_plan  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan measured standard primitives from source-mesh face sets.")
    parser.add_argument("--source-mesh", type=Path, required=True)
    parser.add_argument("--part-segments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--complexity-budget", type=int, default=12)
    args = parser.parse_args(argv)
    try:
        report = write_abstract_plan(
            args.source_mesh, args.part_segments, args.output_dir,
            complexity_budget=args.complexity_budget,
        )
        artifacts = {
            "recipe": "reports/recipe.json",
            "semantic_parts": "reports/semantic_parts.json",
            "primitive_graph": "reports/primitive_graph.json",
            "primitive_graph_assembled": "reports/primitive_graph_assembled.json",
            "primitive_assembly_report": "reports/primitive_assembly_report.json",
            "abstract_plan_report": "reports/abstract_plan_report.json",
        }
        (args.output_dir / "tool_result.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "tool": "abstract.plan",
                    "status": report["status"],
                    "artifacts": artifacts,
                    "report": report,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"abstract.plan failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
