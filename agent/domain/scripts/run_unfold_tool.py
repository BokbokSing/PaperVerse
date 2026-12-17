#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.exporters import export_dxf, export_multi_svg, export_pdf, export_report, export_svg  # noqa: E402
from src.lowpoly_paper.mesh import read_obj  # noqa: E402
from src.lowpoly_paper.unfold import unfold_mesh  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unfold a validated AbstractMesh into printable manufacturing files.")
    parser.add_argument("--abstract-mesh", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paper", default="A4")
    parser.add_argument("--tab-width-mm", type=float, default=6.0)
    args = parser.parse_args(argv)
    try:
        mesh = read_obj(args.abstract_mesh)
        result = unfold_mesh(mesh, paper=args.paper, tab_width=args.tab_width_mm)
        paper_dir = args.output_dir / "paper"
        reports_dir = args.output_dir / "reports"
        paper_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        export_svg(result, paper_dir / "layout.svg")
        export_multi_svg(result, paper_dir / "pages")
        export_pdf(result, paper_dir / "layout.pdf")
        export_dxf(result, paper_dir / "layout.dxf")
        export_report(result, reports_dir / "unfold_report.json")
        (args.output_dir / "tool_result.json").write_text(
            json.dumps({"schema_version": "1.0", "tool": "papercraft.unfold", "status": "succeeded", "artifacts": {"layout_svg": "paper/layout.svg", "layout_pdf": "paper/layout.pdf", "layout_dxf": "paper/layout.dxf", "unfold_report": "reports/unfold_report.json"}, "report": result.stats}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"papercraft.unfold failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
