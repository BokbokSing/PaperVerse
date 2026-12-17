#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.assembly_manual import write_assembly_plan  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile a connector- and cut-aware assembly plan.")
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--connector-plan", type=Path, required=True)
    parser.add_argument("--cut-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--instruction-granularity", choices=("compact", "standard", "detailed"), default="standard"
    )
    args = parser.parse_args(argv)
    try:
        reports = args.output_dir / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        plan = write_assembly_plan(
            _read_object(args.recipe),
            _read_object(args.connector_plan),
            _read_object(args.cut_plan),
            reports,
            instruction_granularity=args.instruction_granularity,
        )
        (args.output_dir / "tool_result.json").write_text(
            json.dumps({"schema_version": "1.0", "tool": "manual.compile", "status": "succeeded", "artifacts": {"assembly_plan": "reports/assembly_plan.json", "assembly_guide_html": "reports/assembly_guide.html", "assembly_guide_svg": "reports/assembly_guide.svg"}, "report": plan}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"manual.compile failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _read_object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must be an object: {path}")
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
