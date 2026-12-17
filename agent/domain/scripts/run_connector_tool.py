#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.connectors import write_connector_plan  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Solve primitive-bound papercraft connectors.")
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--primitive-graph", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--joint-type-policy", choices=("auto", "glue_tab", "tab_slot_lock"), default="auto")
    parser.add_argument("--assembly-clearance-mm", type=float, default=0.4)
    args = parser.parse_args(argv)
    try:
        reports = args.output_dir / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        plan = write_connector_plan(
            _read_object(args.recipe), reports, _read_object(args.primitive_graph),
            joint_type_policy=args.joint_type_policy,
            assembly_clearance_mm=args.assembly_clearance_mm,
        )
        _write_result(args.output_dir, plan)
    except Exception as exc:
        print(f"connector.solve failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _read_object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must be an object: {path}")
    return payload


def _write_result(output_dir: Path, report: dict) -> None:
    (output_dir / "tool_result.json").write_text(
        json.dumps({"schema_version": "1.0", "tool": "connector.solve", "status": "succeeded", "artifacts": {"connector_plan": "reports/connector_plan.json"}, "report": report}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
