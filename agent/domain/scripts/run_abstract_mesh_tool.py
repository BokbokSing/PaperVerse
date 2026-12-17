#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.abstract_backends import build_abstract_mesh  # noqa: E402
from src.lowpoly_paper.vsa_review import generate_vsa_review  # noqa: E402


def report_progress(update: dict) -> None:
    value = os.environ.get("LOWPOLY_PROGRESS_PATH", "").strip()
    if not value:
        return
    path = Path(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(update, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an AbstractMesh with interchangeable template and VSA backends.")
    parser.add_argument("--source-mesh", type=Path, required=True)
    parser.add_argument("--primitive-graph", type=Path)
    parser.add_argument("--partfield-mesh", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("auto", "template", "vsa_layer_a", "partfield_mc"), default="auto")
    parser.add_argument("--fallback-backend", choices=("auto", "none", "template", "vsa_layer_a", "partfield_mc"), default="auto")
    parser.add_argument("--vsa-budgets", default="128,192,256")
    parser.add_argument("--vsa-thresholds", default="0.15,0.3,0.6")
    parser.add_argument("--vsa-metric", choices=("l2", "l21"), default="l21")
    parser.add_argument("--vsa-switch-sweeps", type=int, default=20)
    parser.add_argument("--vsa-maximum-self-intersection-pairs", type=int, default=16)
    parser.add_argument("--vsa-extremal-refinement-enabled", type=_parse_bool, default=True)
    parser.add_argument("--disable-vsa-extremal-refinement", action="store_true")
    args = parser.parse_args(argv)

    try:
        report_progress({"progress": 0.06, "stage": "abstract_input", "message": "Validating abstraction inputs"})
        report = build_abstract_mesh(
            args.source_mesh,
            args.output_dir,
            primitive_graph=args.primitive_graph,
            partfield_mesh=args.partfield_mesh,
            backend=args.backend,
            fallback_backend=args.fallback_backend,
            vsa_budgets=_csv_ints(args.vsa_budgets),
            vsa_thresholds=_csv_floats(args.vsa_thresholds),
            vsa_metric=args.vsa_metric,
            vsa_switch_sweeps=args.vsa_switch_sweeps,
            vsa_maximum_self_intersection_pairs=args.vsa_maximum_self_intersection_pairs,
            vsa_extremal_refinement_enabled=(
                args.vsa_extremal_refinement_enabled and not args.disable_vsa_extremal_refinement
            ),
            progress_callback=report_progress,
        )
        artifacts = {
            "abstract_mesh": "model/abstract_mesh.obj",
            "abstract_mesh_glb": "model/abstract_mesh.glb",
        }
        if report.get("backend") == "vsa_layer_a":
            report_progress({"progress": 0.9, "stage": "vsa_review", "message": "Rendering VSA comparison views"})
            review = generate_vsa_review(
                args.source_mesh,
                args.output_dir / "model/abstract_mesh.glb",
                args.output_dir / "human_review",
                blender_script=ROOT / "scripts/render_vsa_compare_blender.py",
            )
            report["geometry_promotion"] = review
            report["visual_recognizability_verified"] = False
            (args.output_dir / "reports/abstract_mesh_quality.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            artifacts.update({
                "vsa_review_contact_sheet": "human_review/input_vs_layer_a_contact_sheet.png",
                "vsa_review_checklist": "human_review/HUMAN_REVIEW_CHECKLIST.md",
                "vsa_review_gate": "human_review/manual_review.json",
                "vsa_review_render_report": "human_review/views/render_report.json",
            })
        report_progress({"progress": 0.97, "stage": "abstract_artifacts", "message": "Writing abstraction artifacts"})
        _write_result(
            args.output_dir,
            "abstract.build",
            report,
            artifacts,
        )
    except Exception as exc:
        print(f"abstract.build failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def _csv_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, received {value!r}")


def _write_result(output_dir: Path, tool: str, report: dict, artifacts: dict[str, str]) -> None:
    (output_dir / "tool_result.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "tool": tool,
                "status": "succeeded_diagnostic" if report.get("status") == "succeeded_diagnostic" else "succeeded",
                "artifacts": artifacts,
                "report": report,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
