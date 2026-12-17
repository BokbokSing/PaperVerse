from __future__ import annotations

import json
import math
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from .subject_mask_topology import clean_subject_mask_topology


ROOT = Path(__file__).resolve().parents[2]


def run_subject_mask_fusion(
    view_pose_graph: Path | str | dict[str, Any],
    *,
    output_dir: Path | str,
    preferred_device: str = "auto",
    sam2_home: Path | str | None = None,
    checkpoint: Path | str | None = None,
    model_cfg: str = "configs/sam2.1/sam2.1_hiera_t.yaml",
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    graph = _load_json(view_pose_graph)
    if not graph.get("claims", {}).get("can_claim_object_centric_pose_graph", False):
        raise RuntimeError("trusted ViewPoseGraph is required before SubjectMaskFusion")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = output_dir / "masks"
    rgba_dir = output_dir / "rgba"
    masks_dir.mkdir(exist_ok=True)
    rgba_dir.mkdir(exist_ok=True)
    device, device_report = _resolve_device(preferred_device)
    resolved_home, resolved_checkpoint = _resolve_sam2_assets(sam2_home, checkpoint)
    predictor = _build_predictor(resolved_home, resolved_checkpoint, model_cfg, device)

    candidates_by_capture: dict[str, list[dict[str, Any]]] = {}
    image_arrays: dict[str, np.ndarray] = {}
    views = list(graph.get("views", []))
    total_views = len(views)
    for index, view in enumerate(views, start=1):
        capture_id = str(view["capture_id"])
        image = Image.open(_resolve_path(view["normalized_path"])).convert("RGB")
        image_array = np.asarray(image, dtype=np.uint8).copy()
        image_arrays[capture_id] = image_array
        predictor.set_image(image_array)
        candidates_by_capture[capture_id] = _predict_candidates(predictor, image_array, view)
        if progress_callback is not None:
            progress_callback({
                "stage": "subject_mask_prediction",
                "message": f"SAM2 predicted mask candidates for view {index}/{total_views}",
                "completed": index,
                "total": total_views,
                "fraction": index / max(total_views, 1),
            })

    provisional = {
        capture_id: max(candidates, key=lambda item: float(item["local_score"]))
        for capture_id, candidates in candidates_by_capture.items()
        if candidates
    }
    reference_histogram = _reference_histogram(list(provisional.values()))
    results = []
    hard_failures = []
    view_quality_failures = []
    for index, view in enumerate(views, start=1):
        capture_id = str(view["capture_id"])
        candidates = candidates_by_capture.get(capture_id, [])
        if not candidates:
            hard_failures.append(f"no_sam2_mask:{capture_id}")
            continue
        for candidate in candidates:
            appearance = histogram_similarity(candidate["color_histogram"], reference_histogram)
            candidate["appearance_consistency"] = round(appearance, 4)
            candidate["fusion_score"] = round(float(candidate["local_score"]) * 0.86 + appearance * 0.14, 4)
            candidate["evidence_quality"] = evaluate_mask_candidate_evidence(candidate)
        selected = select_best_mask_candidate(candidates)
        mask = selected.pop("_mask")
        mask_path = masks_dir / f"{capture_id}.png"
        rgba_path = rgba_dir / f"{capture_id}.png"
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(mask_path)
        rgba = np.dstack([image_arrays[capture_id], mask.astype(np.uint8) * 255])
        Image.fromarray(rgba, mode="RGBA").save(rgba_path, optimize=True)
        for candidate in candidates:
            candidate.pop("_mask", None)
        topology = selected.get("topology", {})
        support_contamination = evaluate_residual_support_contamination(selected, view)
        support_contamination_risk = bool(support_contamination["residual_contamination_risk"])
        final_anchor_statuses = evaluate_part_anchor_mask_statuses(mask, view.get("part_anchors", []))
        final_anchor_evidence = summarize_identity_anchor_evidence(final_anchor_statuses)
        source_supported_silhouette = bool(selected.get("source_supported_silhouette"))
        quality_passed = bool(
            selected["evidence_quality"]["passed"]
            and float(view["subject_completeness"]) >= 0.70
            and topology.get("status") == "passed"
            and selected.get("semantic_holes", {}).get("status") == "passed"
            and (
                float(final_anchor_evidence["recall"]) >= 0.80
                or source_supported_silhouette
            )
            and not support_contamination_risk
        )
        if not quality_passed:
            view_quality_failures.append(f"subject_mask_quality_low:{capture_id}")
        results.append({
            "capture_id": capture_id,
            "source_path": view["normalized_path"],
            "selected_candidate_id": selected["candidate_id"],
            "mask_path": _display_path(mask_path),
            "rgba_path": _display_path(rgba_path),
            "quality_passed": quality_passed,
            "support_contamination_risk": support_contamination_risk,
            "support_contamination_evidence": support_contamination,
            "topology": topology,
            "semantic_holes": selected.get("semantic_holes", {}),
            "part_anchor_statuses": final_anchor_statuses,
            "identity_anchor_evidence": final_anchor_evidence,
            "source_supported_silhouette": source_supported_silhouette,
            "metrics": {key: selected[key] for key in (
                "sam_score", "bbox_agreement", "anchor_coverage", "edge_safety", "compactness",
                "appearance_consistency", "fusion_score", "mask_area_ratio",
                "exclusion_rejection_ratio", "support_exclusion_rejection_ratio", "full_dynamic_anchor_recall",
            )},
            "evidence_quality": selected["evidence_quality"],
            "color_histogram": selected["color_histogram"],
            "candidates": candidates,
        })
        if progress_callback is not None:
            progress_callback({
                "stage": "subject_mask_finalize",
                "message": f"Finalized foreground mask {index}/{total_views}",
                "completed": index,
                "total": total_views,
                "fraction": index / max(total_views, 1),
            })

    passing = sum(1 for item in results if item["quality_passed"])
    passed = bool(len(results) == len(graph.get("views", [])) and passing >= 3)
    if passing < 3:
        hard_failures.append("fewer_than_three_quality_passing_subject_masks")
    report = {
        "schema_version": "v2.0",
        "stage": "subject_mask_fusion",
        "status": "passed" if passed else "failed",
        "algorithm": "view_pose_prompted_sam2_full_identity_anchor_fusion_v2",
        "device": device_report,
        "views": results,
        "metrics": {
            "requested_view_count": len(graph.get("views", [])),
            "masked_view_count": len(results),
            "quality_passing_view_count": passing,
            "mean_fusion_score": round(float(np.mean([item["metrics"]["fusion_score"] for item in results])) if results else 0.0, 4),
            "mean_unsupported_island_area_ratio": round(float(np.mean([
                item.get("topology", {}).get("unsupported_island_area_ratio", 1.0) for item in results
            ])) if results else 1.0, 6),
        },
        "claims": {
            "can_claim_sam2_executed": bool(results),
            "can_claim_automatic_subject_mask_fusion": passed,
            "can_claim_clean_subject_masks": passed,
            "can_claim_manual_bbox_free": True,
            "can_claim_support_hand_fully_removed": bool(
                passing >= 3
                and all(not item["support_contamination_risk"] for item in results if item["quality_passed"])
            ),
        },
        "hard_failures": hard_failures,
        "view_quality_failures": view_quality_failures,
        "claim_boundary": (
            "Prompts come only from ViewPoseGraph evidence. Supporting-hand removal remains an audited mask-quality issue; "
            "it is not inferred from a category-specific color rule."
        ),
    }
    _write_json(output_dir / "subject_mask_fusion_report.json", report)
    return report


def evaluate_residual_support_contamination(
    candidate: dict[str, Any],
    view: dict[str, Any],
) -> dict[str, Any]:
    source_ratio = float(view.get("support_occlusion_ratio", 0.0))
    support_points = _support_exclusion_points(view)
    rejected_ratio = float(candidate.get("support_exclusion_rejection_ratio", 0.0))
    bbox_leakage = float(candidate.get("topology", {}).get("outside_expected_bbox_area_ratio", 0.0))
    evidence_available = bool(support_points)
    source_support_present = bool(source_ratio > 0.18 or evidence_available)
    required_rejection_ratio = (
        math.ceil(len(support_points) * 0.75) / len(support_points)
        if support_points else 0.0
    )
    residual_risk = bool(
        source_support_present
        and (
            not evidence_available
            or rejected_ratio + 1e-9 < required_rejection_ratio
            or bbox_leakage > 0.02
        )
    )
    return {
        "source_support_present": source_support_present,
        "source_support_occlusion_ratio": round(source_ratio, 4),
        "support_exclusion_point_count": len(support_points),
        "support_exclusion_rejection_ratio": round(rejected_ratio, 4),
        "required_support_exclusion_rejection_ratio": round(required_rejection_ratio, 4),
        "outside_expected_bbox_area_ratio": round(bbox_leakage, 4),
        "residual_contamination_risk": residual_risk,
        "claim_boundary": (
            "Source support is recorded separately from the cleaned output. A supported capture passes only when "
            "declared hand/support exclusion points are rejected by the selected mask and bbox leakage remains low."
        ),
    }


def select_best_mask_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        raise ValueError("at least one mask candidate is required")
    return max(
        candidates,
        key=lambda item: (
            bool(item["evidence_quality"]["passed"]),
            bool(item.get("source_supported_silhouette")),
            float(item.get("full_dynamic_anchor_recall", 0.0)),
            float(item.get("support_exclusion_rejection_ratio", 0.0)),
            float(item["evidence_quality"]["selection_score"]),
        ),
    )


def evaluate_mask_candidate_evidence(candidate: dict[str, Any]) -> dict[str, Any]:
    topology = candidate.get("topology", {})
    topology_passed = topology.get("status") == "passed"
    retained_ratio = float(topology.get("retained_foreground_ratio", 0.0))
    unsupported_ratio = float(topology.get("unsupported_island_area_ratio", 1.0))
    sam_score = float(candidate.get("sam_score", 0.0))
    bbox_agreement = float(candidate.get("bbox_agreement", 0.0))
    anchor_coverage = float(candidate.get("anchor_coverage", 0.0))
    compactness = float(candidate.get("compactness", 0.0))
    appearance = float(candidate.get("appearance_consistency", 0.0))
    fusion = float(candidate.get("fusion_score", 0.0))
    area_ratio = float(candidate.get("mask_area_ratio", 0.0))
    full_anchor_recall = float(candidate.get("full_dynamic_anchor_recall", anchor_coverage))
    support_point_count = int(candidate.get("support_exclusion_point_count", 0))
    support_rejection_ratio = float(candidate.get("support_exclusion_rejection_ratio", 0.0))
    required_support_rejection = (
        math.ceil(support_point_count * 0.75) / support_point_count
        if support_point_count else 0.0
    )
    support_exclusion_passed = bool(
        support_point_count == 0
        or support_rejection_ratio + 1e-9 >= required_support_rejection
    )
    selection_score = float(np.clip(
        fusion * 0.40
        + bbox_agreement * 0.12
        + anchor_coverage * 0.08
        + full_anchor_recall * 0.16
        + compactness * 0.10
        + retained_ratio * 0.08
        + appearance * 0.06,
        0.0,
        1.0,
    ))
    model_supported = bool(
        sam_score >= 0.58
        and fusion >= 0.70
        and compactness >= 0.55
        and retained_ratio >= 0.90
        and unsupported_ratio <= 0.12
        and area_ratio >= 0.04
    )
    independent_evidence_override = bool(
        bbox_agreement >= 0.52
        and anchor_coverage >= 0.90
        and compactness >= 0.62
        and appearance >= 0.82
        and retained_ratio >= 0.94
        and unsupported_ratio <= 0.06
        and 0.04 <= area_ratio <= 0.72
    )
    source_supported_silhouette = bool(
        candidate.get("source_supported_silhouette")
        and topology_passed
        and bbox_agreement >= 0.55
        and compactness >= 0.55
        and retained_ratio >= 0.94
        and unsupported_ratio <= 0.06
        and 0.04 <= area_ratio <= 0.72
    )
    passed = bool(
        source_supported_silhouette
        or (
            topology_passed
            and anchor_coverage >= 0.80
            and full_anchor_recall >= 0.80
            and support_exclusion_passed
            and selection_score >= 0.68
            and (model_supported or independent_evidence_override)
        )
    )
    return {
        "passed": passed,
        "selection_score": round(selection_score, 4),
        "model_score_supported": model_supported,
        "independent_evidence_override": independent_evidence_override,
        "source_supported_silhouette": source_supported_silhouette,
        "evidence": {
            "topology_passed": topology_passed,
            "retained_foreground_ratio": round(retained_ratio, 4),
            "unsupported_island_area_ratio": round(unsupported_ratio, 4),
            "sam_score": round(sam_score, 4),
            "bbox_agreement": round(bbox_agreement, 4),
            "anchor_coverage": round(anchor_coverage, 4),
            "full_dynamic_anchor_recall": round(full_anchor_recall, 4),
            "support_exclusion_passed": support_exclusion_passed,
            "support_exclusion_point_count": support_point_count,
            "support_exclusion_rejection_ratio": round(support_rejection_ratio, 4),
            "required_support_exclusion_rejection_ratio": round(required_support_rejection, 4),
            "compactness": round(compactness, 4),
            "appearance_consistency": round(appearance, 4),
            "fusion_score": round(fusion, 4),
            "mask_area_ratio": round(area_ratio, 4),
        },
        "claim_boundary": (
            "A low raw SAM score may be overridden only by independent bbox, original full-landmark identity, topology, "
            "compactness, area, and cross-view appearance evidence. Semantic landmarks are never moved toward a candidate "
            "mask. No object category or sample identity is used."
        ),
    }


def score_mask_candidate(
    mask: np.ndarray,
    *,
    sam_score: float,
    expected_bbox: list[float],
    anchor_points: list[list[float]],
    image: np.ndarray,
) -> dict[str, Any]:
    height, width = mask.shape
    ys, xs = np.where(mask)
    if not len(xs):
        return {"local_score": 0.0}
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    expected_px = [
        int(expected_bbox[0] * width), int(expected_bbox[1] * height),
        int(expected_bbox[2] * width), int(expected_bbox[3] * height),
    ]
    bbox_agreement = _bbox_iou(bbox, expected_px)
    anchors_inside = 0
    anchor_radius = max(2, round(min(width, height) * 0.012))
    for point in anchor_points:
        x = min(width - 1, max(0, round(point[0] * (width - 1))))
        y = min(height - 1, max(0, round(point[1] * (height - 1))))
        x1, x2 = max(0, x - anchor_radius), min(width, x + anchor_radius + 1)
        y1, y2 = max(0, y - anchor_radius), min(height, y + anchor_radius + 1)
        anchors_inside += int(np.any(mask[y1:y2, x1:x2]))
    anchor_coverage = anchors_inside / max(len(anchor_points), 1)
    border_pixels = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    edge_safety = 1.0 - min(1.0, float(np.count_nonzero(border_pixels)) / max((width + height) * 0.025, 1.0))
    bbox_area = max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1)
    compactness = min(1.0, float(np.count_nonzero(mask)) / bbox_area / 0.72)
    local = (
        float(sam_score) * 0.36
        + bbox_agreement * 0.22
        + anchor_coverage * 0.24
        + edge_safety * 0.10
        + compactness * 0.08
    )
    histogram = _masked_histogram(image, mask)
    return {
        "sam_score": round(float(sam_score), 4),
        "bbox_agreement": round(bbox_agreement, 4),
        "anchor_coverage": round(anchor_coverage, 4),
        "edge_safety": round(edge_safety, 4),
        "compactness": round(compactness, 4),
        "mask_area_ratio": round(float(np.mean(mask)), 5),
        "local_score": round(local, 4),
        "mask_bbox_pixels": bbox,
        "color_histogram": histogram,
    }


def histogram_similarity(left: list[float], right: list[float]) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if not len(a) or len(a) != len(b):
        return 0.0
    a /= max(float(a.sum()), 1e-8)
    b /= max(float(b.sum()), 1e-8)
    return float(np.clip(np.sum(np.sqrt(a * b)), 0.0, 1.0))


def _predict_candidates(predictor: Any, image: np.ndarray, view: dict[str, Any]) -> list[dict[str, Any]]:
    height, width = image.shape[:2]
    bbox = view["subject_bbox_normalized"]
    box = np.asarray([bbox[0] * width, bbox[1] * height, bbox[2] * width, bbox[3] * height], dtype=np.float32)
    agent_negative_points = [
        row["point_normalized"]
        for row in view.get("exclusion_points", [])
        if float(row.get("confidence", 0.0)) >= 0.60
    ]
    support_negative_points = _support_exclusion_points(view)
    full_scoring_anchors = _eligible_foreground_anchor_points(
        view.get("part_anchors", []),
        bbox,
        exclusion_points=support_negative_points,
    )
    raw_anchors = select_spatially_diverse_anchors(
        view.get("part_anchors", []),
        bbox,
        exclusion_points=support_negative_points,
        maximum=8,
    )
    bbox_center = [(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5]
    identity_scoring_anchors = full_scoring_anchors or [bbox_center]
    predictions = []

    def append_predictions(
        call_name: str,
        kwargs: dict[str, Any],
        scoring_anchors: list[list[float]],
        anchor_validation: dict[str, Any],
        expected_bbox: list[float],
    ) -> None:
        masks, scores, _ = predictor.predict(multimask_output=True, **kwargs)
        for index, (mask, score) in enumerate(zip(masks, scores, strict=False)):
            mask, semantic_holes = repair_semantic_mask_holes(
                np.asarray(mask, dtype=bool),
                image,
                view.get("part_anchors", []),
            )
            topology = clean_subject_mask_topology(
                mask,
                anchor_points=scoring_anchors,
                expected_bbox=expected_bbox,
            )
            mask = topology.mask
            metrics = score_mask_candidate(
                mask,
                sam_score=float(score),
                expected_bbox=expected_bbox,
                anchor_points=scoring_anchors,
                image=image,
            )
            if float(metrics.get("mask_area_ratio", 0.0)) < 0.01:
                continue
            anchor_statuses = evaluate_part_anchor_mask_statuses(mask, view.get("part_anchors", []))
            identity_anchor_evidence = summarize_identity_anchor_evidence(anchor_statuses)
            metrics["full_dynamic_anchor_recall"] = float(identity_anchor_evidence["recall"])
            predictions.append({
                "candidate_id": f"{call_name}_{index}",
                "prompt_source": "view_pose_graph",
                **metrics,
                "topology": topology.report,
                "semantic_holes": semantic_holes,
                "anchor_validation": anchor_validation,
                "identity_anchor_evidence": identity_anchor_evidence,
                "expected_bbox_normalized": [round(float(value), 6) for value in expected_bbox],
                "exclusion_rejection_ratio": round(_point_rejection_ratio(mask, agent_negative_points), 4),
                "support_exclusion_rejection_ratio": round(
                    _point_rejection_ratio(mask, support_negative_points), 4
                ),
                "support_exclusion_point_count": len(support_negative_points),
                "_mask": mask,
            })

    append_predictions(
        "box_only",
        {"box": box},
        identity_scoring_anchors,
        {"status": "box_seed", "input_anchor_count": len(raw_anchors)},
        bbox,
    )
    background_candidate = _background_contrast_candidate(
        image,
        view,
        expected_bbox=bbox,
        scoring_anchors=identity_scoring_anchors,
        support_negative_points=support_negative_points,
        agent_negative_points=agent_negative_points,
    )
    if background_candidate is not None:
        predictions.append(background_candidate)
    if not predictions:
        global_bbox = [0.04, 0.04, 0.96, 0.96]
        for grid_y in (0.25, 0.50, 0.72):
            for grid_x in (0.22, 0.50, 0.78):
                point = [grid_x, grid_y]
                if any(_point_distance(point, negative) < 0.08 for negative in support_negative_points):
                    continue
                positive = np.asarray([[grid_x * width, grid_y * height]], dtype=np.float32)
                negative = np.asarray(
                    [[item[0] * width, item[1] * height] for item in support_negative_points],
                    dtype=np.float32,
                ).reshape((-1, 2))
                append_predictions(
                    f"global_grid_{round(grid_x * 100):02d}_{round(grid_y * 100):02d}",
                    {
                        "point_coords": np.concatenate([positive, negative], axis=0),
                        "point_labels": np.concatenate([
                            np.ones(1, dtype=np.int32),
                            np.zeros(len(negative), dtype=np.int32),
                        ]),
                    },
                    full_scoring_anchors or [point],
                    {
                        "status": "global_grid_fallback_after_empty_box_prompt",
                        "input_anchor_count": len(raw_anchors),
                        "grid_point_normalized": point,
                    },
                    global_bbox,
                )
    if not predictions:
        return predictions
    if not any(item["candidate_id"].startswith("box_only_") for item in predictions):
        return predictions

    initial_best = max(
        (item for item in predictions if item["candidate_id"].startswith("box_only_")),
        key=lambda item: float(item["local_score"]),
    )
    initial_weak = bool(
        float(initial_best["sam_score"]) < 0.55
        or float(initial_best["bbox_agreement"]) < 0.50
        or float(initial_best["anchor_coverage"]) < 0.80
        or float(initial_best["compactness"]) < 0.55
        or float(initial_best.get("topology", {}).get("unsupported_island_area_ratio", 1.0)) > 0.15
    )
    if initial_weak:
        expanded_bbox = expand_uncertain_subject_bbox(bbox, has_support_evidence=bool(support_negative_points))
        expanded_box = np.asarray([
            expanded_bbox[0] * width,
            expanded_bbox[1] * height,
            expanded_bbox[2] * width,
            expanded_bbox[3] * height,
        ], dtype=np.float32)
        expanded_center = [
            (expanded_bbox[0] + expanded_bbox[2]) * 0.5,
            (expanded_bbox[1] + expanded_bbox[3]) * 0.5,
        ]
        append_predictions(
            "box_expanded",
            {"box": expanded_box},
        identity_scoring_anchors,
            {"status": "expanded_box_seed", "input_anchor_count": len(raw_anchors)},
            expanded_bbox,
        )
        if agent_negative_points:
            expanded_negative_coords = np.asarray(
                [[point[0] * width, point[1] * height] for point in agent_negative_points],
                dtype=np.float32,
            )
            append_predictions(
                "box_expanded_with_exclusions",
                {
                    "box": expanded_box,
                    "point_coords": expanded_negative_coords,
                    "point_labels": np.zeros(len(expanded_negative_coords), dtype=np.int32),
                },
                identity_scoring_anchors,
                {"status": "expanded_box_exclusion_seed", "input_anchor_count": len(raw_anchors)},
                expanded_bbox,
            )

    box_seed = max(
        (
            item for item in predictions
            if item["candidate_id"].startswith(("box_only_", "box_expanded_"))
        ),
        key=lambda item: float(item["local_score"]),
    )
    active_bbox = [float(value) for value in box_seed["expected_bbox_normalized"]]
    active_box = np.asarray([
        active_bbox[0] * width,
        active_bbox[1] * height,
        active_bbox[2] * width,
        active_bbox[3] * height,
    ], dtype=np.float32)
    validated_anchors = list(raw_anchors)
    anchor_validation = {
        "status": "agent_coordinates_preserved",
        "input_anchor_count": len(raw_anchors),
        "validated_anchor_count": len(validated_anchors),
        "anchors_moved_toward_candidate_mask": False,
    }
    active_center = [(active_bbox[0] + active_bbox[2]) * 0.5, (active_bbox[1] + active_bbox[3]) * 0.5]
    prompt_anchors = [*validated_anchors, active_center]
    point_coords = np.asarray([[point[0] * width, point[1] * height] for point in prompt_anchors], dtype=np.float32)
    point_labels = np.ones(len(point_coords), dtype=np.int32)
    agent_negative_coords = np.asarray(
        [[point[0] * width, point[1] * height] for point in agent_negative_points],
        dtype=np.float32,
    ).reshape((-1, 2))
    dynamic_coords = np.concatenate([point_coords, agent_negative_coords], axis=0)
    dynamic_labels = np.concatenate([
        point_labels,
        np.zeros(len(agent_negative_coords), dtype=np.int32),
    ])
    anchor_validation["agent_exclusion_point_count"] = len(agent_negative_points)
    append_predictions(
        "box_with_validated_dynamic_part_anchors",
        {"box": active_box, "point_coords": dynamic_coords, "point_labels": dynamic_labels},
        identity_scoring_anchors,
        anchor_validation,
        active_bbox,
    )

    if predictions:
        negative_source = max(
            predictions,
            key=lambda item: float(item.get("topology", {}).get("unsupported_island_area_ratio", 0.0)),
        )
        negative_points = negative_source.get("topology", {}).get("negative_prompt_points_normalized", [])
        if negative_points:
            negative_coords = np.asarray(
                [[point[0] * width, point[1] * height] for point in negative_points],
                dtype=np.float32,
            )
            append_predictions(
                "box_validated_anchors_negative_islands",
                {
                    "box": box,
                    "point_coords": np.concatenate([dynamic_coords, negative_coords], axis=0),
                    "point_labels": np.concatenate([
                        dynamic_labels,
                        np.zeros(len(negative_coords), dtype=np.int32),
                    ]),
                },
                identity_scoring_anchors,
                anchor_validation,
                active_bbox,
            )
    return predictions


def _background_contrast_candidate(
    image: np.ndarray,
    view: dict[str, Any],
    *,
    expected_bbox: list[float],
    scoring_anchors: list[list[float]],
    support_negative_points: list[list[float]],
    agent_negative_points: list[list[float]],
) -> dict[str, Any] | None:
    """Recover clean studio-background subjects when SAM returns a hollow mask.

    Text-generated capture views intentionally use a near-uniform studio
    background. This candidate is generic border evidence, not an object-color
    or category rule. It is admitted only when the image border is uniform and
    the recovered component agrees with the trusted ViewPoseGraph bbox.
    """
    height, width = image.shape[:2]
    strip = max(2, round(min(height, width) * 0.025))
    border = np.concatenate([
        image[:strip].reshape(-1, 3),
        image[-strip:].reshape(-1, 3),
        image[:, :strip].reshape(-1, 3),
        image[:, -strip:].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - background, axis=1)
    border_noise = float(np.quantile(border_distance, 0.995))
    if border_noise > 42.0:
        return None

    distance = np.linalg.norm(image.astype(np.float32) - background, axis=2)
    threshold = max(16.0, border_noise + 8.0)
    mask = distance >= threshold
    pad_x = max(0.035, (float(expected_bbox[2]) - float(expected_bbox[0])) * 0.08)
    pad_y = max(0.035, (float(expected_bbox[3]) - float(expected_bbox[1])) * 0.08)
    x1 = max(0, round((float(expected_bbox[0]) - pad_x) * width))
    y1 = max(0, round((float(expected_bbox[1]) - pad_y) * height))
    x2 = min(width, round((float(expected_bbox[2]) + pad_x) * width))
    y2 = min(height, round((float(expected_bbox[3]) + pad_y) * height))
    trusted_region = np.zeros_like(mask)
    trusted_region[y1:y2, x1:x2] = True
    mask &= trusted_region
    try:
        from scipy import ndimage

        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool), iterations=2)
        mask = ndimage.binary_fill_holes(mask)
    except ImportError:
        pass
    if float(np.mean(mask)) < 0.03:
        return None

    mask, semantic_holes = repair_semantic_mask_holes(mask, image, view.get("part_anchors", []))
    bbox_center = [[
        (float(expected_bbox[0]) + float(expected_bbox[2])) * 0.5,
        (float(expected_bbox[1]) + float(expected_bbox[3])) * 0.5,
    ]]
    topology = clean_subject_mask_topology(
        mask,
        anchor_points=bbox_center,
        expected_bbox=expected_bbox,
    )
    mask = topology.mask
    contrast_confidence = float(np.clip(0.90 - border_noise / 120.0, 0.62, 0.90))
    metrics = score_mask_candidate(
        mask,
        sam_score=contrast_confidence,
        expected_bbox=expected_bbox,
        anchor_points=scoring_anchors,
        image=image,
    )
    anchor_statuses = evaluate_part_anchor_mask_statuses(mask, view.get("part_anchors", []))
    identity_anchor_evidence = summarize_identity_anchor_evidence(anchor_statuses)
    metrics["full_dynamic_anchor_recall"] = float(identity_anchor_evidence["recall"])
    return {
        "candidate_id": "uniform_border_background_0",
        "prompt_source": "uniform_image_border_evidence",
        "source_supported_silhouette": True,
        **metrics,
        "topology": topology.report,
        "semantic_holes": semantic_holes,
        "anchor_validation": {
            "status": "view_pose_bbox_with_uniform_border_evidence",
            "input_anchor_count": len(scoring_anchors),
            "anchors_moved_toward_candidate_mask": False,
        },
        "identity_anchor_evidence": identity_anchor_evidence,
        "expected_bbox_normalized": [round(float(value), 6) for value in expected_bbox],
        "background_evidence": {
            "border_noise_p995": round(border_noise, 4),
            "foreground_threshold": round(threshold, 4),
            "background_rgb": [round(float(value), 2) for value in background],
        },
        "exclusion_rejection_ratio": round(_point_rejection_ratio(mask, agent_negative_points), 4),
        "support_exclusion_rejection_ratio": round(
            _point_rejection_ratio(mask, support_negative_points), 4
        ),
        "support_exclusion_point_count": len(support_negative_points),
        "_mask": mask,
    }


def expand_uncertain_subject_bbox(
    bbox: list[float],
    *,
    has_support_evidence: bool,
) -> list[float]:
    width = max(float(bbox[2]) - float(bbox[0]), 0.01)
    height = max(float(bbox[3]) - float(bbox[1]), 0.01)
    horizontal = width * 0.08
    top = height * 0.08
    bottom = height * (0.24 if has_support_evidence else 0.14)
    return [
        max(0.0, float(bbox[0]) - horizontal),
        max(0.0, float(bbox[1]) - top),
        min(1.0, float(bbox[2]) + horizontal),
        min(1.0, float(bbox[3]) + bottom),
    ]


def _support_exclusion_points(view: dict[str, Any]) -> list[list[float]]:
    support_terms = ("hand", "finger", "support", "holder", "stand", "person")
    return [
        row["point_normalized"]
        for row in view.get("exclusion_points", [])
        if float(row.get("confidence", 0.0)) >= 0.60
        and any(term in str(row.get("reason", "")).lower() for term in support_terms)
    ]


def select_spatially_diverse_anchors(
    anchor_rows: list[dict[str, Any]],
    bbox: list[float],
    *,
    exclusion_points: list[list[float]],
    maximum: int = 5,
    minimum_exclusion_distance: float = 0.065,
) -> list[list[float]]:
    eligible = _eligible_foreground_anchor_rows(
        anchor_rows,
        bbox,
        exclusion_points=exclusion_points,
        minimum_exclusion_distance=minimum_exclusion_distance,
    )
    candidates = [(row["point"], row["confidence"]) for row in eligible]
    if not candidates or maximum <= 0:
        return []

    center = [(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5]
    first_index = min(
        range(len(candidates)),
        key=lambda index: _point_distance(candidates[index][0], center) - candidates[index][1] * 0.04,
    )
    selected = [candidates.pop(first_index)]
    while candidates and len(selected) < maximum:
        next_index = max(
            range(len(candidates)),
            key=lambda index: (
                min(_point_distance(candidates[index][0], item[0]) for item in selected) * 0.78
                + candidates[index][1] * 0.22
            ),
        )
        selected.append(candidates.pop(next_index))
    return [point for point, _confidence in selected]


def _eligible_foreground_anchor_points(
    anchor_rows: list[dict[str, Any]],
    bbox: list[float],
    *,
    exclusion_points: list[list[float]],
    minimum_exclusion_distance: float = 0.065,
) -> list[list[float]]:
    return [
        row["point"]
        for row in _eligible_foreground_anchor_rows(
            anchor_rows,
            bbox,
            exclusion_points=exclusion_points,
            minimum_exclusion_distance=minimum_exclusion_distance,
        )
    ]


def _eligible_foreground_anchor_rows(
    anchor_rows: list[dict[str, Any]],
    bbox: list[float],
    *,
    exclusion_points: list[list[float]],
    minimum_exclusion_distance: float,
) -> list[dict[str, Any]]:
    candidates = []
    for row in anchor_rows:
        confidence = float(row.get("confidence", 0.0))
        point = row.get("point_normalized")
        if confidence < 0.58 or not isinstance(point, list) or len(point) != 2:
            continue
        if _is_evidence_qualified_opening(row):
            continue
        normalized = [float(point[0]), float(point[1])]
        if not (bbox[0] - 0.04 <= normalized[0] <= bbox[2] + 0.04):
            continue
        if not (bbox[1] - 0.04 <= normalized[1] <= bbox[3] + 0.04):
            continue
        if any(_point_distance(normalized, negative) < minimum_exclusion_distance for negative in exclusion_points):
            continue
        candidates.append({"point": normalized, "confidence": confidence})
    return candidates


def _point_distance(left: list[float], right: list[float]) -> float:
    return float(np.hypot(float(left[0]) - float(right[0]), float(left[1]) - float(right[1])))


def _point_rejection_ratio(mask: np.ndarray, points: list[list[float]]) -> float:
    if not points:
        return 0.0
    height, width = mask.shape
    rejected = 0
    for point in points:
        x = min(width - 1, max(0, round(float(point[0]) * (width - 1))))
        y = min(height - 1, max(0, round(float(point[1]) * (height - 1))))
        rejected += int(not bool(mask[y, x]))
    return rejected / len(points)


def evaluate_part_anchor_mask_statuses(
    mask: np.ndarray,
    part_anchors: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    height, width = mask.shape
    radius = max(2, round(min(height, width) * 0.012))
    # Vision-language landmarks are deliberately preserved instead of being
    # snapped onto a candidate mask.  Their coordinates are nevertheless only
    # approximate: a landmark placed at the tip of a thin protrusion can land a
    # few pixels outside an otherwise valid silhouette.  Keep the strict local
    # test as the primary evidence, then permit a bounded proximity check for
    # solid parts only.  Openings remain strict background evidence.
    proximity_radius = max(radius, round(min(height, width) * 0.04))
    statuses = []
    for anchor in part_anchors:
        point = anchor.get("point_normalized")
        if not isinstance(point, list) or len(point) != 2:
            continue
        x = min(width - 1, max(0, round(float(point[0]) * (width - 1))))
        y = min(height - 1, max(0, round(float(point[1]) * (height - 1))))
        region = mask[
            max(0, y - radius):min(height, y + radius + 1),
            max(0, x - radius):min(width, x + radius + 1),
        ]
        claimed_topology_role = str(anchor.get("claimed_topology_role", anchor.get("topology_role", "unknown")))
        topology_role = str(anchor.get("topology_role", "unknown"))
        topology_confidence = float(anchor.get("topology_confidence", 0.0))
        opening_background_visible = anchor.get("background_visible_through_opening")
        if topology_role == "through_opening" and not (
            topology_confidence >= 0.80 and opening_background_visible is True
        ):
            topology_role = "unknown"
        center_foreground = bool(mask[y, x])
        foreground_ratio = float(np.mean(region)) if region.size else 0.0
        proximity_region = mask[
            max(0, y - proximity_radius):min(height, y + proximity_radius + 1),
            max(0, x - proximity_radius):min(width, x + proximity_radius + 1),
        ]
        nearest_foreground_distance_normalized = None
        if proximity_region.size and bool(np.any(proximity_region)):
            local_y, local_x = np.nonzero(proximity_region)
            origin_x = max(0, x - proximity_radius)
            origin_y = max(0, y - proximity_radius)
            distances = np.hypot(local_x + origin_x - x, local_y + origin_y - y)
            nearest_foreground_distance_normalized = float(np.min(distances)) / float(min(height, width))
        proximity_supported = bool(
            topology_role == "solid_feature"
            and not center_foreground
            and foreground_ratio < 0.25
            and nearest_foreground_distance_normalized is not None
            and nearest_foreground_distance_normalized <= 0.04
        )
        if topology_role == "through_opening":
            requirement_satisfied = not center_foreground
        elif topology_role == "surface_feature":
            requirement_satisfied = bool(center_foreground or foreground_ratio >= 0.60)
        elif topology_role == "solid_feature":
            requirement_satisfied = bool(
                center_foreground or foreground_ratio >= 0.25 or proximity_supported
            )
        else:
            requirement_satisfied = bool(center_foreground or foreground_ratio >= 0.25)
        statuses.append({
            "role": str(anchor.get("role", "unknown")),
            "instance_id": str(anchor.get("instance_id", "")),
            "cross_view_part_id": str(anchor.get("cross_view_part_id", "")),
            "topology_role": topology_role,
            "claimed_topology_role": claimed_topology_role,
            "topology_confidence": round(topology_confidence, 4),
            "background_visible_through_opening": opening_background_visible if isinstance(
                opening_background_visible, bool
            ) else None,
            "attachment_expected": anchor.get("attachment_expected") if isinstance(
                anchor.get("attachment_expected"), bool
            ) else None,
            "point_normalized": [float(point[0]), float(point[1])],
            "confidence": round(float(anchor.get("confidence", 0.0)), 4),
            "center_foreground": center_foreground,
            "foreground_ratio": round(foreground_ratio, 4),
            "nearest_foreground_distance_normalized": round(nearest_foreground_distance_normalized, 4)
            if nearest_foreground_distance_normalized is not None else None,
            "proximity_tolerance_normalized": 0.04 if topology_role == "solid_feature" else 0.0,
            "proximity_supported": proximity_supported,
            "requirement_satisfied": requirement_satisfied,
            # Backward-compatible field: for an opening, retention means preserving
            # its background center rather than turning it into foreground.
            "retained": requirement_satisfied,
        })
    return statuses


def summarize_identity_anchor_evidence(anchor_statuses: list[dict[str, Any]]) -> dict[str, Any]:
    required = [row for row in anchor_statuses if float(row.get("confidence", 0.0)) >= 0.58]
    satisfied = [row for row in required if bool(row.get("requirement_satisfied"))]
    missing = [
        str(row.get("cross_view_part_id") or row.get("instance_id") or row.get("role") or "unknown")
        for row in required
        if not bool(row.get("requirement_satisfied"))
    ]
    recall = len(satisfied) / len(required) if required else 1.0
    return {
        "required_anchor_count": len(required),
        "satisfied_anchor_count": len(satisfied),
        "recall": round(recall, 4),
        "missing_anchor_ids": missing,
        "coordinates_preserved_from_view_pose_graph": True,
    }


def _is_evidence_qualified_opening(anchor: dict[str, Any]) -> bool:
    return bool(
        anchor.get("topology_role") == "through_opening"
        and float(anchor.get("topology_confidence", 0.0)) >= 0.80
        and anchor.get("background_visible_through_opening") is True
    )


def fill_enclosed_mask_holes(mask: np.ndarray, max_hole_area_ratio: float = 0.006) -> np.ndarray:
    """Fill small enclosed segmentation holes while preserving real openings such as handles and rings."""
    padded = np.pad(np.asarray(mask, dtype=bool), 1, constant_values=False)
    background = Image.fromarray((~padded).astype(np.uint8) * 255, mode="L").copy()
    ImageDraw.floodfill(background, (0, 0), 128)
    outside_background = np.asarray(background) == 128
    holes = (~padded) & (~outside_background)
    remaining = holes.copy()
    output = padded.copy()
    max_hole_area = max(16, round(float(np.count_nonzero(mask)) * max_hole_area_ratio))
    while np.any(remaining):
        seed_y, seed_x = np.argwhere(remaining)[0]
        queue = deque([(int(seed_y), int(seed_x))])
        component: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            if y < 0 or x < 0 or y >= remaining.shape[0] or x >= remaining.shape[1] or not remaining[y, x]:
                continue
            remaining[y, x] = False
            component.append((y, x))
            queue.extend(((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)))
        if len(component) <= max_hole_area:
            ys, xs = zip(*component, strict=True)
            output[np.asarray(ys), np.asarray(xs)] = True
    return output[1:-1, 1:-1]


def repair_semantic_mask_holes(
    mask: np.ndarray,
    image: np.ndarray,
    part_anchors: list[dict[str, Any]],
    *,
    small_hole_area_ratio: float = 0.006,
    maximum_source_supported_area_ratio: float = 0.025,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Repair foreground omissions while preserving only evidence-qualified physical openings."""
    raw = np.asarray(mask, dtype=bool)
    if raw.ndim != 2 or image.shape[:2] != raw.shape:
        raise ValueError("semantic hole repair requires aligned 2D mask and RGB image")
    padded = np.pad(raw, 1, constant_values=False)
    background = Image.fromarray((~padded).astype(np.uint8) * 255, mode="L").copy()
    ImageDraw.floodfill(background, (0, 0), 128)
    outside_background = np.asarray(background) == 128
    holes = (~padded) & (~outside_background)
    labels, count = _label_binary(holes)
    output = padded.copy()
    subject_area = max(int(np.count_nonzero(raw)), 1)
    small_limit = max(16, round(subject_area * small_hole_area_ratio))
    source_limit = max(small_limit, round(subject_area * maximum_source_supported_area_ratio))
    outside = outside_background[1:-1, 1:-1]
    background_pixels = np.asarray(image, dtype=np.float32)[outside]
    if len(background_pixels) > 4096:
        indexes = np.linspace(0, len(background_pixels) - 1, 4096, dtype=np.int64)
        background_pixels = background_pixels[indexes]

    records = []
    unexplained_area = 0
    filled_area = 0
    for label in range(1, count + 1):
        ys, xs = np.where(labels == label)
        if not len(xs):
            continue
        unpadded_y = np.clip(ys - 1, 0, raw.shape[0] - 1)
        unpadded_x = np.clip(xs - 1, 0, raw.shape[1] - 1)
        area = int(len(xs))
        anchor_rows = [
            anchor for anchor in part_anchors
            if float(anchor.get("confidence", 0.0)) >= 0.60
            and _point_in_labeled_region(anchor.get("point_normalized"), labels, label)
        ]
        opening_anchors = [
            anchor for anchor in anchor_rows
            if anchor.get("topology_role") == "through_opening"
            and float(anchor.get("topology_confidence", 0.0)) >= 0.80
            and anchor.get("background_visible_through_opening") is True
        ]
        solid_anchors = [
            anchor for anchor in anchor_rows
            if anchor.get("topology_role") == "solid_feature"
        ]
        surface_anchors = [
            anchor for anchor in anchor_rows
            if anchor.get("topology_role") == "surface_feature"
        ]
        hole_pixels = np.asarray(image, dtype=np.float32)[unpadded_y, unpadded_x]
        background_distance = _background_color_distance(hole_pixels, background_pixels)
        source_supported = bool(background_distance >= 34.0)
        if opening_anchors:
            action = "preserved_evidence_qualified_opening"
        elif surface_anchors and area <= max(source_limit, round(subject_area * 0.08)):
            action = "filled_surface_feature_anchor"
        elif solid_anchors and area <= max(source_limit, round(subject_area * 0.08)):
            action = "filled_solid_feature_anchor"
        elif area <= small_limit:
            action = "filled_small_segmentation_hole"
        elif source_supported and area <= source_limit:
            action = "filled_source_supported_subject_pixels"
        else:
            action = "preserved_unexplained_hole"
            unexplained_area += area
        if action.startswith("filled_"):
            output[ys, xs] = True
            filled_area += area
        records.append({
            "area_pixels": area,
            "area_ratio": round(area / subject_area, 6),
            "centroid_normalized": [
                round(float(np.mean(unpadded_x) / max(raw.shape[1] - 1, 1)), 6),
                round(float(np.mean(unpadded_y) / max(raw.shape[0] - 1, 1)), 6),
            ],
            "anchor_roles": [str(anchor.get("role", "")) for anchor in anchor_rows],
            "background_color_distance": round(background_distance, 3),
            "source_supported_subject_pixels": source_supported,
            "action": action,
        })
    unexplained_ratio = unexplained_area / subject_area
    passed = bool(unexplained_ratio <= 0.012)
    report = {
        "status": "passed" if passed else "failed",
        "algorithm": "semantic_anchor_and_source_color_hole_repair_v1",
        "hole_count": count,
        "filled_hole_area_pixels": filled_area,
        "unexplained_hole_area_pixels": unexplained_area,
        "unexplained_hole_area_ratio": round(unexplained_ratio, 6),
        "holes": records,
        "hard_failures": [] if passed else ["unexplained_enclosed_hole_area_high"],
        "claim_boundary": (
            "Only small segmentation defects, solid-feature anchor omissions, or source pixels distinct from observed "
            "background are filled. Declared through-openings are preserved; unresolved large openings fail closed."
        ),
    }
    return output[1:-1, 1:-1], report


def _label_binary(mask: np.ndarray) -> tuple[np.ndarray, int]:
    try:
        from scipy import ndimage

        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        return labels.astype(np.int32, copy=False), int(count)
    except ImportError:
        from .subject_mask_topology import _label_components_scanline

        return _label_components_scanline(mask)


def _point_in_labeled_region(point: Any, labels: np.ndarray, label: int) -> bool:
    if not isinstance(point, list) or len(point) != 2:
        return False
    height, width = labels.shape
    x = min(width - 1, max(0, round(float(point[0]) * (width - 1))))
    y = min(height - 1, max(0, round(float(point[1]) * (height - 1))))
    radius = max(2, round(min(height, width) * 0.012))
    region = labels[
        max(0, y - radius):min(height, y + radius + 1),
        max(0, x - radius):min(width, x + radius + 1),
    ]
    return bool(np.any(region == label))


def _background_color_distance(hole_pixels: np.ndarray, background_pixels: np.ndarray) -> float:
    if not len(hole_pixels) or not len(background_pixels):
        return 0.0
    hole_color = np.median(hole_pixels, axis=0)
    distances = np.linalg.norm(background_pixels - hole_color, axis=1)
    return float(np.percentile(distances, 10))


def _build_predictor(sam2_home: Path, checkpoint: Path, model_cfg: str, device: str) -> Any:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if not sam2_home.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError("SAM2 source or checkpoint is missing")
    if str(sam2_home.resolve()) not in sys.path:
        sys.path.insert(0, str(sam2_home.resolve()))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(model_cfg, str(checkpoint), device=device)
    return SAM2ImagePredictor(model)


def _resolve_sam2_assets(
    sam2_home: Path | str | None,
    checkpoint: Path | str | None,
) -> tuple[Path, Path]:
    project_root = Path(
        os.environ.get("LOWPOLY_PROJECT_ROOT", Path(__file__).resolve().parents[4])
    ).expanduser().resolve()
    home = Path(
        sam2_home or os.environ.get("LOWPOLY_SAM2_HOME", project_root / "vendor" / "sam2")
    ).expanduser().resolve()
    checkpoint_path = Path(
        checkpoint
        or os.environ.get(
            "LOWPOLY_SAM2_CHECKPOINT",
            home / "checkpoints" / "sam2.1_hiera_tiny.pt",
        )
    ).expanduser().resolve()
    return home, checkpoint_path


def _resolve_device(requested: str) -> tuple[str, dict[str, Any]]:
    import torch

    requested = (requested or "auto").lower()
    mps = bool(torch.backends.mps.is_available())
    cuda = bool(torch.cuda.is_available())
    if requested == "auto":
        resolved = "cuda" if cuda else ("mps" if mps else "cpu")
    elif requested == "mps" and not mps:
        resolved = "cpu"
    elif requested == "cuda" and not cuda:
        resolved = "cpu"
    else:
        resolved = requested
    return resolved, {"requested": requested, "resolved": resolved, "mps_available": mps, "cuda_available": cuda}


def _reference_histogram(candidates: list[dict[str, Any]]) -> list[float]:
    if not candidates:
        return []
    return np.median(np.asarray([item["color_histogram"] for item in candidates], dtype=np.float64), axis=0).tolist()


def _masked_histogram(image: np.ndarray, mask: np.ndarray) -> list[float]:
    pixels = image[mask]
    if not len(pixels):
        return [0.0] * 24
    values = []
    for channel in range(3):
        hist, _ = np.histogram(pixels[:, channel], bins=8, range=(0, 256))
        values.extend((hist / max(hist.sum(), 1)).astype(np.float64).tolist())
    return [round(float(value), 6) for value in values]


def _bbox_iou(left: list[int], right: list[int]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    return float(intersection / max(left_area + right_area - intersection, 1))


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _resolve_path(value: Path | str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
