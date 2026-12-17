from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from .subject_mask_fusion import histogram_similarity


def optimize_hunyuan_view_subset(
    view_pose_graph: Path | str | dict[str, Any],
    mask_fusion_report: Path | str | dict[str, Any],
    *,
    completeness_graph: Path | str | dict[str, Any] | None = None,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    graph = _load_json(view_pose_graph)
    masks = _load_json(mask_fusion_report)
    graph_claim_passed = bool(graph.get("claims", {}).get("can_claim_object_centric_pose_graph", False))
    mask_fusion_claim_passed = bool(
        masks.get("claims", {}).get("can_claim_automatic_subject_mask_fusion", False)
    )
    clean_mask_claim_passed = bool(masks.get("claims", {}).get("can_claim_clean_subject_masks", True))
    completeness = _load_json(completeness_graph) if completeness_graph is not None else {}
    complete_by_id = {str(item["capture_id"]): item for item in completeness.get("views", [])}
    mask_by_id = {str(item["capture_id"]): item for item in masks.get("views", [])}
    records = []
    for view in graph.get("views", []):
        capture_id = str(view["capture_id"])
        mask = mask_by_id.get(capture_id)
        if not mask:
            continue
        completeness_item = complete_by_id.get(capture_id, {"state": "clean_complete"})
        records.append({
            **view,
            "mask": mask,
            "completeness": completeness_item,
            "view_quality": round(view_quality_score(view, mask, completeness_item), 4),
        })
    eligible_records = [
        item for item in records
        if item["mask"].get("quality_passed")
        and item["mask"].get("topology", {}).get("status", "passed") == "passed"
        and item["mask"].get("semantic_holes", {}).get("status", "passed") == "passed"
        and item["completeness"].get("state") in {
            "clean_complete", "cross_view_recoverable", "cross_view_recovered", "generative_completion_passed",
        }
    ]
    if len(records) < 3:
        raise RuntimeError("fewer than three concrete masked views")
    diagnostic_fallback = len(eligible_records) < 3
    selection_pool = eligible_records if not diagnostic_fallback else records
    canonical_front_id = str(graph.get("canonical_front_capture_id", ""))
    canonical_front_in_pool = bool(
        canonical_front_id and any(item["capture_id"] == canonical_front_id for item in selection_pool)
    )
    effective_canonical_front_id = canonical_front_id if canonical_front_in_pool else ""

    candidates = []
    for front, side, back in itertools.permutations(selection_pool, 3):
        if effective_canonical_front_id and front["capture_id"] != effective_canonical_front_id:
            continue
        for side_target in (90.0,):
            errors = {
                "front": circular_distance(float(front["azimuth_degrees"]), 0.0),
                "left": circular_distance(float(side["azimuth_degrees"]), side_target),
                "back": circular_distance(float(back["azimuth_degrees"]), 180.0),
            }
            target_score = float(np.mean([
                max(0.0, 1.0 - errors["front"] / 70.0),
                max(0.0, 1.0 - errors["left"] / 75.0),
                max(0.0, 1.0 - errors["back"] / 80.0),
            ]))
            elevation_score = float(np.mean([
                max(0.0, 1.0 - abs(float(item["elevation_degrees"])) / 65.0)
                for item in (front, side, back)
            ]))
            quality_score = float(np.mean([float(item["view_quality"]) for item in (front, side, back)]))
            appearance_score = float(np.mean([
                histogram_similarity(front["mask"]["color_histogram"], side["mask"]["color_histogram"]),
                histogram_similarity(front["mask"]["color_histogram"], back["mask"]["color_histogram"]),
                histogram_similarity(side["mask"]["color_histogram"], back["mask"]["color_histogram"]),
            ]))
            pair_distances = [
                circular_distance(float(front["azimuth_degrees"]), float(side["azimuth_degrees"])),
                circular_distance(float(front["azimuth_degrees"]), float(back["azimuth_degrees"])),
                circular_distance(float(side["azimuth_degrees"]), float(back["azimuth_degrees"])),
            ]
            diversity_score = min(1.0, min(pair_distances) / 72.0)
            score = (
                quality_score * 0.45
                + target_score * 0.30
                + appearance_score * 0.10
                + elevation_score * 0.10
                + diversity_score * 0.05
            )
            feasible = bool(
                errors["front"] <= 35.0
                and errors["left"] <= 48.0
                and errors["back"] <= 50.0
                and max(abs(float(item["elevation_degrees"])) for item in (front, side, back)) <= 30.0
                and max(abs(float(item.get("roll_degrees", 0.0))) for item in (front, side, back)) <= 18.0
                and min(float(item["view_quality"]) for item in (front, side, back)) >= 0.55
            )
            candidates.append({
                "selected_capture_ids": {
                    "front": front["capture_id"],
                    "left": side["capture_id"],
                    "back": back["capture_id"],
                },
                "side_target_degrees": side_target,
                "target_angle_errors": {key: round(value, 2) for key, value in errors.items()},
                "quality_score": round(quality_score, 4),
                "target_score": round(target_score, 4),
                "appearance_consistency": round(appearance_score, 4),
                "elevation_score": round(elevation_score, 4),
                "angular_diversity_score": round(diversity_score, 4),
                "score": round(score, 4),
                "canonical_role_constraints_passed": feasible,
                "canonical_front_identity_passed": (
                    not effective_canonical_front_id or front["capture_id"] == effective_canonical_front_id
                ),
                "hunyuan_pose_compatibility_passed": feasible,
            })
    ranked = sorted(
        candidates,
        key=lambda item: (bool(item["canonical_role_constraints_passed"]), float(item["score"])),
        reverse=True,
    )
    if not ranked:
        raise RuntimeError("no canonical front/left/back triplet candidates")
    selected = ranked[0]
    selected_ids = set(selected["selected_capture_ids"].values())
    records_by_id = {str(item["capture_id"]): item for item in records}
    eligible_ids = {str(item["capture_id"]) for item in eligible_records}
    selected_views = {
        role: {
            "capture_id": capture_id,
            "azimuth_degrees": records_by_id[capture_id]["azimuth_degrees"],
            "elevation_degrees": records_by_id[capture_id]["elevation_degrees"],
            "roll_degrees": records_by_id[capture_id].get("roll_degrees", 0.0),
            "rgba_path": records_by_id[capture_id]["mask"]["rgba_path"],
            "mask_path": records_by_id[capture_id]["mask"]["mask_path"],
            "view_quality": records_by_id[capture_id]["view_quality"],
            "subject_completeness_state": records_by_id[capture_id]["completeness"].get("state"),
            "mask_topology_status": records_by_id[capture_id]["mask"].get("topology", {}).get("status"),
            "semantic_hole_status": records_by_id[capture_id]["mask"].get("semantic_holes", {}).get("status", "passed"),
            "mask_quality_passed": bool(records_by_id[capture_id]["mask"].get("quality_passed")),
            "selection_input_gate_eligible": capture_id in eligible_ids,
        }
        for role, capture_id in selected["selected_capture_ids"].items()
    }
    held_out = [
        {
            "capture_id": item["capture_id"],
            "azimuth_degrees": item["azimuth_degrees"],
            "elevation_degrees": item["elevation_degrees"],
            "rgba_path": item["mask"]["rgba_path"],
            "mask_path": item["mask"]["mask_path"],
            "mask_quality_passed": bool(item["mask"].get("quality_passed")),
            "view_quality": item["view_quality"],
            "purpose": "held_out_geometry_and_part_completeness_evidence",
        }
        for item in records
        if item["capture_id"] not in selected_ids
    ]
    errors = selected["target_angle_errors"]
    passed = bool(
        not diagnostic_fallback
        and graph_claim_passed
        and mask_fusion_claim_passed
        and clean_mask_claim_passed
        and float(selected["score"]) >= 0.66
        and bool(selected["canonical_role_constraints_passed"])
        and float(errors["front"]) <= 35.0
        and float(errors["left"]) <= 48.0
        and float(errors["back"]) <= 50.0
        and min(float(item["view_quality"]) for item in selected_views.values()) >= 0.55
    )
    failures = []
    if not graph_claim_passed:
        failures.append("upstream_view_pose_quality_failed")
    if not mask_fusion_claim_passed:
        failures.append("upstream_subject_mask_fusion_quality_failed")
    if not clean_mask_claim_passed:
        failures.append("upstream_clean_subject_mask_quality_failed")
    if diagnostic_fallback:
        failures.append("fewer_than_three_quality_passing_masked_views")
    if canonical_front_id and not any(item["capture_id"] == canonical_front_id for item in eligible_records):
        failures.append("canonical_front_not_quality_eligible")
    if float(selected["score"]) < 0.66:
        failures.append("view_subset_score_low")
    if not bool(selected["canonical_role_constraints_passed"]):
        failures.append("canonical_view_target_error_high")
    if len(held_out) < 1:
        failures.append("held_out_capture_evidence_missing")
    report = {
        "schema_version": "v1.9",
        "stage": "view_subset_optimizer",
        "status": "passed" if passed else "failed",
        "execution_disposition": "continue" if passed else "continue_diagnostic",
        "algorithm": "identity_anchored_hunyuan_front_left_back_triplet_search_v2",
        "selection_mode": "quality_eligible" if not diagnostic_fallback else "diagnostic_real_evidence_fallback",
        "quality_eligible_view_count": len(eligible_records),
        "selected": selected,
        "selected_views": selected_views,
        "held_out_views": held_out,
        "candidate_count": len(candidates),
        "top_candidates": ranked[:12],
        "claims": {
            "can_claim_global_triplet_search": True,
            "can_claim_identity_anchored_canonical_front": bool(
                canonical_front_id and canonical_front_in_pool
            ),
            "can_claim_automatic_hunyuan_view_subset": passed,
            "can_claim_all_selected_views_clean": bool(
                selected_views
                and all(
                    item["selection_input_gate_eligible"]
                    and item["mask_topology_status"] == "passed"
                    and item["semantic_hole_status"] == "passed"
                    for item in selected_views.values()
                )
            ),
            "can_claim_held_out_capture_retained": bool(held_out),
            "can_claim_manual_view_mapping": False,
        },
        "hard_failures": failures,
        "claim_boundary": (
            "The optimizer chooses among measured capture evidence. It does not rename manually selected files or "
            "claim metric camera poses."
        ),
    }
    if report_path:
        _write_json(Path(report_path), report)
    return report


def view_quality_score(
    view: dict[str, Any],
    mask: dict[str, Any],
    completeness: dict[str, Any] | None = None,
) -> float:
    capture = view.get("capture_quality", {})
    completeness = completeness or {"state": "clean_complete"}
    topology_score = 1.0 if mask.get("topology", {}).get("status", "passed") == "passed" else 0.0
    completeness_score = 1.0 if completeness.get("state") == "clean_complete" else 0.72
    return float(np.clip(
        float(view.get("pose_confidence", 0.0)) * 0.15
        + float(view.get("subject_completeness", 0.0)) * 0.15
        + float(view.get("identity_consistency", 0.0)) * 0.10
        + (1.0 - float(view.get("support_occlusion_ratio", 1.0))) * 0.12
        + (1.0 - float(view.get("motion_or_focus_blur_ratio", 1.0))) * 0.06
        + float(mask.get("metrics", {}).get("fusion_score", 0.0)) * 0.13
        + topology_score * 0.13
        + completeness_score * 0.08
        + float(capture.get("sharpness_score", 0.0)) * 0.04
        + float(capture.get("exposure_score", 0.0)) * 0.04,
        0.0,
        1.0,
    ))


def circular_distance(left: float, right: float) -> float:
    return abs((left - right + 180.0) % 360.0 - 180.0)


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
