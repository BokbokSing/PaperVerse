#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.cut_plan import write_cut_plan  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search and score a standard-template papercraft CutPlan.")
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--primitive-graph", type=Path, required=True)
    parser.add_argument("--connector-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--glue-tab-width-mm", type=float, default=6.0)
    parser.add_argument("--tab-side", choices=("outside", "inside"), default="outside")
    args = parser.parse_args(argv)
    try:
        reports = args.output_dir / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        plan = write_cut_plan(
            _read_object(args.recipe),
            _read_object(args.connector_plan),
            reports,
            _read_object(args.primitive_graph),
            glue_tab_width_mm=args.glue_tab_width_mm,
            tab_side=args.tab_side,
        )
        (args.output_dir / "tool_result.json").write_text(
            json.dumps({"schema_version": "1.0", "tool": "papercraft.cutplan", "status": "succeeded", "artifacts": {"cut_plan": "reports/cut_plan.json", "cut_candidates": "reports/cut_candidates.json", "tab_geometry": "reports/tab_geometry_report.json"}, "report": plan}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"papercraft.cutplan failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _read_object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must be an object: {path}")
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
