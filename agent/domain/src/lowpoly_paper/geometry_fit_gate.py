from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def evaluate_geometry_fit_gate(
    camera_graph: Path | str | dict[str, Any],
    *,
    landmark_evidence: Path | str | dict[str, Any] | None = None,
    geometry_completeness: Path | str | dict[str, Any] | None = None,
    fit_execution: Path | str | dict[str, Any] | None = None,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Decide whether source geometry is adequate for texture transfer.

    This gate never edits vertices. When source-mesh silhouette or landmark
    residuals are too high it emits the exact constrained fitting job that a
    later ARAP/Laplacian solver must execute before product texture transfer.
    """
    graph = _load_json(camera_graph)
    landmarks = _load_json(landmark_evidence) if landmark_evidence is not None else {}
    completeness = _load_json(geometry_completeness) if geometry_completeness is not None else {}
    executed_fit = _load_json(fit_execution) if fit_execution is not None else {}
    all_views = graph.get("views", [])
    source_views = [
        item
        for item in all_views
        if str(item.get("view", "")) in {"front", "left", "back"}
        and not bool(item.get("derived_from_canonical_frame", False))
        and bool(item.get("source", True))
    ]
    # Legacy tests and reports did not name source views. Preserve those only
    # when no explicit CanonicalFrameGraph source views are available.
    views = source_views or [item for item in all_views if not item.get("derived_from_canonical_frame", False)]
    silhouette_ious = [float(item.get("silhouette_iou", 0.0)) for item in views]
    edge_scores = [float(item.get("edge_chamfer_score", 0.0)) for item in views]
    landmark_residuals = [
        float(item.get("normalized_residual", 1.0))
        for item in landmarks.get("landmarks", [])
        if item.get("status") == "measured"
    ]
    average_iou = float(np.mean(silhouette_ious)) if silhouette_ious else 0.0
    minimum_iou = min(silhouette_ious) if silhouette_ious else 0.0
    average_edge = float(np.mean(edge_scores)) if edge_scores else 0.0
    average_landmark_residual = float(np.mean(landmark_residuals)) if landmark_residuals else None
    camera_passed = bool(graph.get("claims", {}).get("can_claim_texture_projection_camera_quality", False))
    silhouette_passed = bool(average_iou >= 0.70 and minimum_iou >= 0.58 and average_edge >= 0.70)
    landmark_passed = average_landmark_residual is None or average_landmark_residual <= 0.055
    fit_required = not (camera_passed and silhouette_passed and landmark_passed)
    geometry_missing = [
        item for item in completeness.get("required_parts", []) if item.get("status") == "geometry_missing"
    ]
    segmentation_missing = [
        item for item in completeness.get("required_parts", []) if item.get("status") == "segmentation_missing"
    ]
    fit_executed = bool(executed_fit.get("claims", {}).get("can_claim_laplacian_fit_executed", False))
    geometry_complete = bool(completeness.get("claims", {}).get("can_claim_required_geometry_complete", False))
    plan = None
    if fit_required:
        plan = {
            "solver": "part_aware_arap_laplacian_silhouette_fit",
            "variables": ["source_mesh_vertex_positions"],
            "hard_constraints": [
                "preserve_part_boundary_face_sets",
                "preserve_connected_component_topology",
                "preserve_feature_anchor_order",
            ],
            "data_terms": [
                "calibrated_multiview_silhouette_distance",
                "calibrated_feature_landmark_reprojection_when_available",
            ],
            "regularizers": [
                "arap_local_rigidity",
                "cotangent_laplacian_smoothness",
                "normal_flip_barrier",
                "edge_length_distortion_barrier",
            ],
            "required_post_fit_checks": [
                "rerun_camera_calibration_graph",
                "rerun_part_face_projection",
                "reject_self_intersections_or_normal_flips",
                "recompute_abstract_mesh_evidence",
            ],
            "execution_status": "required_not_executed",
        }
    hard_failures = []
    if fit_required and not fit_executed:
        hard_failures.append("nonrigid_geometry_fit_required")
    if geometry_missing:
        hard_failures.append("missing_parts_require_independent_reconstruction")
    if segmentation_missing:
        hard_failures.append("required_parts_not_separately_segmented")
    geometry_ready = bool(geometry_complete and not segmentation_missing and (not fit_required or fit_executed))
    output = {
        "schema_version": "v1.8",
        "stage": "geometry_fit_gate",
        "algorithm": "calibrated_silhouette_landmark_fit_decision_v1",
        "status": "passed" if geometry_ready else ("requires_nonrigid_geometry_fit" if fit_required and not fit_executed else "failed_completeness"),
        "metrics": {
            "average_silhouette_iou": round(average_iou, 4),
            "minimum_silhouette_iou": round(minimum_iou, 4),
            "average_edge_chamfer_score": round(average_edge, 4),
            "average_landmark_residual": None if average_landmark_residual is None else round(average_landmark_residual, 5),
            "measured_landmark_count": len(landmark_residuals),
            "geometry_missing_part_count": len(geometry_missing),
            "segmentation_missing_part_count": len(segmentation_missing),
        },
        "required_fit_plan": plan,
        "claims": {
            "can_proceed_without_nonrigid_geometry_fit": not fit_required,
            "can_claim_geometry_fit_performed": fit_executed,
            "can_claim_missing_parts_not_deformed": True,
            "can_claim_geometry_ready": geometry_ready,
        },
        "hard_failures": hard_failures,
        "claim_boundary": (
            "This stage only decides whether a fit is required. It never changes mesh geometry and cannot claim "
            "that ARAP, Laplacian, or landmark fitting was performed."
        ),
    }
    if report_path:
        _write_json(Path(report_path), output)
    return output


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
