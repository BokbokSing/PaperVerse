from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .cuda_defect_attribution import evaluate_cuda_defect_attribution
from .paint_repeatability import evaluate_mps_paint_repeatability
from .rasterizer_conformance import ROOT, run_rasterizer_conformance
from .texture_roundtrip_conformance import run_texture_roundtrip_conformance


def run_cuda_algorithm_conformance_suite(
    object_id: str,
    *,
    output_root: Path | str = ROOT / "artifacts/hunyuan3d_2mv",
    paint_run_dirs: list[Path | str] | None = None,
    resolution: int = 96,
) -> dict[str, Any]:
    object_dir = Path(output_root) / object_id
    reports_dir = object_dir / "reports"
    evidence_dir = object_dir / "preview_cuda_conformance_v1_13"
    reports_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    rasterizer = run_rasterizer_conformance(
        evidence_dir / "rasterizer",
        resolution=max(48, resolution),
    )
    texture = run_texture_roundtrip_conformance(
        evidence_dir / "texture_roundtrip",
        resolution=max(64, resolution),
    )
    if paint_run_dirs is None:
        default_run = object_dir / "paint_model_views_v1_13_turbo"
        paint_run_dirs = [default_run] if default_run.is_dir() else []
    paint_repeatability = evaluate_mps_paint_repeatability(
        list(paint_run_dirs),
        report_path=reports_dir / "mps_paint_repeatability_report_v1_13.json",
    )
    blackbox = _read_blackbox_comparison(reports_dir / "cuda_quality_texture_report_v1_13.json")

    source_conformance = bool(
        rasterizer.get("claims", {}).get("can_claim_official_source_algorithm_conformance", False)
    )
    texture_roundtrip = bool(
        texture.get("claims", {}).get("can_claim_texture_roundtrip_conformance", False)
    )
    mac_functional = source_conformance and texture_roundtrip
    paint_repeatable = bool(
        paint_repeatability.get("claims", {}).get("can_claim_mps_paint_repeatability", False)
    )
    if mac_functional and paint_repeatable:
        status = "passed_local_conformance"
    elif mac_functional:
        status = "mac_functional_parity_passed_paint_repeatability_unverified"
    elif source_conformance:
        status = "source_conformance_passed_functional_failed"
    else:
        status = "source_conformance_failed"
    report = {
        "schema_version": "v1.13",
        "stage": "cuda_algorithm_conformance_suite",
        "object_id": object_id,
        "status": status,
        "stages": {
            "rasterizer_source_conformance": rasterizer,
            "texture_roundtrip": texture,
            "mps_paint_repeatability": paint_repeatability,
            "cuda_blackbox_comparison": blackbox,
        },
        "claims": {
            "can_claim_official_source_algorithm_conformance": source_conformance,
            "can_claim_mac_functional_parity": mac_functional,
            "can_claim_mps_paint_repeatability": paint_repeatable,
            "can_claim_cuda_runtime_numeric_parity": False,
        },
        "hard_failures": (
            (["official_source_algorithm_conformance_failed"] if not source_conformance else [])
            + (["texture_roundtrip_functional_parity_failed"] if not texture_roundtrip else [])
            + (["mps_paint_repeatability_not_proven"] if not paint_repeatable else [])
            + (["cuda_runtime_numeric_parity_unverified"])
        ),
        "outputs": {
            "rasterizer_report": _display_path(evidence_dir / "rasterizer/rasterizer_conformance_report_v1_13.json"),
            "texture_roundtrip_report": _display_path(evidence_dir / "texture_roundtrip/texture_roundtrip_conformance_report_v1_13.json"),
            "paint_repeatability_report": _display_path(reports_dir / "mps_paint_repeatability_report_v1_13.json"),
        },
        "claim_boundary": (
            "Local source conformance and Mac functional parity are separate. CUDA runtime numeric parity "
            "remains unverified until the exact mesh, checkpoint, seed, conditioning, cameras, and golden "
            "intermediates are executed on CUDA."
        ),
    }
    report_path = reports_dir / "cuda_algorithm_conformance_suite_v1_13.json"
    report["outputs"]["suite_report"] = _display_path(report_path)
    attribution = evaluate_cuda_defect_attribution(
        object_id,
        object_dir,
        conformance_report=report,
        report_path=reports_dir / "cuda_defect_attribution_report_v1_13.json",
    )
    report["stages"]["cuda_defect_attribution"] = attribution
    report["claims"].update({
        "can_claim_cuda_source_edge_defect_confirmed": attribution.get("claims", {}).get(
            "can_claim_cuda_source_edge_defect_confirmed", False
        ),
        "can_claim_source_edge_defect_mitigated_on_mac": attribution.get("claims", {}).get(
            "can_claim_source_edge_defect_mitigated_on_mac", False
        ),
        "can_claim_current_failure_caused_by_cuda": attribution.get("claims", {}).get(
            "can_claim_current_failure_caused_by_cuda", False
        ),
        "can_claim_product_texture_approved": attribution.get("claims", {}).get(
            "can_claim_product_texture_approved", False
        ),
    })
    if not attribution.get("claims", {}).get("can_claim_current_failure_root_cause_resolved", False):
        report["hard_failures"].append("current_product_failure_root_cause_unresolved")
    report["outputs"]["defect_attribution_report"] = _display_path(
        reports_dir / "cuda_defect_attribution_report_v1_13.json"
    )
    _write_json(report_path, report)
    return report


def _read_blackbox_comparison(texture_report_path: Path) -> dict[str, Any]:
    if not texture_report_path.is_file():
        return {"status": "not_measured", "similarity": None}
    payload = json.loads(texture_report_path.read_text(encoding="utf-8"))
    comparison = payload.get("stages", {}).get("cuda_reference_comparison", {})
    similarity = comparison.get("metrics", {}).get("six_view_cuda_reference_similarity")
    return {
        "status": comparison.get("status", "not_measured"),
        "similarity": similarity,
        "same_mesh_verified": False,
        "claim_boundary": "The supplied CUDA GLB uses a different mesh and is a final-output black-box reference only.",
    }


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
