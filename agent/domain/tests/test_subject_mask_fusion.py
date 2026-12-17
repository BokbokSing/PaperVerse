from __future__ import annotations

from pathlib import Path

import numpy as np

from src.lowpoly_paper.subject_mask_fusion import (
    _background_contrast_candidate,
    _predict_candidates,
    _point_rejection_ratio,
    _resolve_sam2_assets,
    expand_uncertain_subject_bbox,
    evaluate_mask_candidate_evidence,
    evaluate_residual_support_contamination,
    select_best_mask_candidate,
    select_spatially_diverse_anchors,
)


class _GridFallbackPredictor:
    def predict(self, *, multimask_output, **kwargs):
        assert multimask_output is True
        masks = np.zeros((3, 100, 100), dtype=bool)
        scores = np.asarray([0.9, 0.7, 0.5], dtype=np.float32)
        if "box" not in kwargs:
            masks[:, 25:75, 25:75] = True
        return masks, scores, np.zeros_like(masks, dtype=np.float32)


class _IdentityAnchorPredictor:
    def __init__(self) -> None:
        self.calls = []

    def predict(self, *, multimask_output, **kwargs):
        assert multimask_output is True
        self.calls.append(kwargs)
        masks = np.zeros((3, 100, 100), dtype=bool)
        if "point_coords" in kwargs and np.any(np.asarray(kwargs["point_labels"]) == 1):
            masks[:, 30:80, 20:80] = True
        else:
            masks[:, 8:34, 48:72] = True
        return masks, np.asarray([0.9, 0.8, 0.7], dtype=np.float32), np.zeros_like(masks, dtype=np.float32)


def test_empty_agent_box_prompt_uses_generic_global_grid_fallback() -> None:
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image[25:75, 25:75] = [200, 80, 40]
    candidates = _predict_candidates(
        _GridFallbackPredictor(),
        image,
        {
            "subject_bbox_normalized": [0.1, 0.05, 0.3, 0.2],
            "part_anchors": [],
            "exclusion_points": [],
        },
    )

    assert candidates
    grid = [row for row in candidates if row["candidate_id"].startswith("global_grid_")]
    assert grid
    assert all(row["anchor_validation"]["status"] == "global_grid_fallback_after_empty_box_prompt" for row in grid)


def test_uniform_background_candidate_fills_hollow_subject_interior() -> None:
    image = np.full((160, 160, 3), 255, dtype=np.uint8)
    yy, xx = np.ogrid[:160, :160]
    body = ((xx - 80) / 42) ** 2 + ((yy - 96) / 52) ** 2 <= 1
    image[body] = [230, 190, 30]
    image[28:58, 76:84] = [120, 70, 25]
    candidate = _background_contrast_candidate(
        image,
        {"part_anchors": []},
        expected_bbox=[0.20, 0.14, 0.80, 0.94],
        scoring_anchors=[[0.5, 0.60]],
        support_negative_points=[],
        agent_negative_points=[],
    )

    assert candidate is not None
    assert candidate["prompt_source"] == "uniform_image_border_evidence"
    assert candidate["_mask"][96, 80]
    assert candidate["compactness"] >= 0.55


def test_sam2_assets_resolve_from_declared_project_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("LOWPOLY_PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("LOWPOLY_SAM2_HOME", raising=False)
    monkeypatch.delenv("LOWPOLY_SAM2_CHECKPOINT", raising=False)

    home, checkpoint = _resolve_sam2_assets(None, None)

    assert home == (tmp_path / "vendor/sam2").resolve()
    assert checkpoint == (tmp_path / "vendor/sam2/checkpoints/sam2.1_hiera_tiny.pt").resolve()


def test_sam2_assets_preserve_explicit_overrides(tmp_path: Path) -> None:
    home = tmp_path / "custom-sam2"
    checkpoint = tmp_path / "weights/custom.pt"

    resolved_home, resolved_checkpoint = _resolve_sam2_assets(home, checkpoint)

    assert resolved_home == home.resolve()
    assert resolved_checkpoint == checkpoint.resolve()


def test_mask_candidate_can_pass_on_independent_cross_view_evidence() -> None:
    result = evaluate_mask_candidate_evidence({
        "sam_score": 0.03,
        "bbox_agreement": 0.60,
        "anchor_coverage": 1.0,
        "compactness": 0.87,
        "appearance_consistency": 0.92,
        "fusion_score": 0.61,
        "mask_area_ratio": 0.15,
        "topology": {
            "status": "passed",
            "retained_foreground_ratio": 0.998,
            "unsupported_island_area_ratio": 0.002,
        },
    })

    assert result["passed"] is True
    assert result["model_score_supported"] is False
    assert result["independent_evidence_override"] is True


def test_mask_candidate_without_declared_support_does_not_require_exclusion_points() -> None:
    result = evaluate_mask_candidate_evidence({
        "sam_score": 0.91,
        "bbox_agreement": 0.82,
        "anchor_coverage": 1.0,
        "full_dynamic_anchor_recall": 0.9,
        "compactness": 0.94,
        "appearance_consistency": 0.95,
        "fusion_score": 0.93,
        "mask_area_ratio": 0.15,
        "support_exclusion_point_count": 0,
        "support_exclusion_rejection_ratio": 0.0,
        "topology": {
            "status": "passed",
            "retained_foreground_ratio": 1.0,
            "unsupported_island_area_ratio": 0.0,
        },
    })

    assert result["passed"] is True
    assert result["evidence"]["support_exclusion_passed"] is True
    assert result["evidence"]["required_support_exclusion_rejection_ratio"] == 0.0


def test_mask_candidate_rejects_small_fragment_despite_higher_sam_score() -> None:
    result = evaluate_mask_candidate_evidence({
        "sam_score": 0.40,
        "bbox_agreement": 0.63,
        "anchor_coverage": 1.0,
        "compactness": 0.27,
        "appearance_consistency": 0.94,
        "fusion_score": 0.69,
        "mask_area_ratio": 0.039,
        "topology": {
            "status": "passed",
            "retained_foreground_ratio": 0.895,
            "unsupported_island_area_ratio": 0.105,
        },
    })

    assert result["passed"] is False
    assert result["independent_evidence_override"] is False


def test_mask_candidate_rejects_high_sam_hollow_shell() -> None:
    result = evaluate_mask_candidate_evidence({
        "sam_score": 0.91,
        "bbox_agreement": 0.56,
        "anchor_coverage": 1.0,
        "compactness": 0.35,
        "appearance_consistency": 0.91,
        "fusion_score": 0.84,
        "mask_area_ratio": 0.064,
        "topology": {
            "status": "passed",
            "retained_foreground_ratio": 0.74,
            "unsupported_island_area_ratio": 0.26,
        },
    })

    assert result["passed"] is False
    assert result["model_score_supported"] is False
    assert result["independent_evidence_override"] is False


def test_mask_candidate_rejects_wrong_identity_despite_high_local_scores() -> None:
    result = evaluate_mask_candidate_evidence({
        "sam_score": 0.94,
        "bbox_agreement": 0.82,
        "anchor_coverage": 1.0,
        "full_dynamic_anchor_recall": 0.4,
        "compactness": 0.92,
        "appearance_consistency": 0.97,
        "fusion_score": 0.91,
        "mask_area_ratio": 0.16,
        "topology": {
            "status": "passed",
            "retained_foreground_ratio": 0.99,
            "unsupported_island_area_ratio": 0.01,
        },
    })

    assert result["passed"] is False
    assert result["evidence"]["full_dynamic_anchor_recall"] == 0.4


def test_failed_candidate_diagnostics_prefer_identity_over_background_exclusion_score() -> None:
    selected = select_best_mask_candidate([
        {
            "candidate_id": "background",
            "full_dynamic_anchor_recall": 0.25,
            "support_exclusion_rejection_ratio": 1.0,
            "evidence_quality": {"passed": False, "selection_score": 0.92},
        },
        {
            "candidate_id": "subject",
            "full_dynamic_anchor_recall": 0.88,
            "support_exclusion_rejection_ratio": 0.75,
            "evidence_quality": {"passed": False, "selection_score": 0.76},
        },
    ])

    assert selected["candidate_id"] == "subject"


def test_passing_uniform_background_silhouette_beats_ambiguous_sam_candidate() -> None:
    selected = select_best_mask_candidate([
        {
            "candidate_id": "sam",
            "full_dynamic_anchor_recall": 1.0,
            "support_exclusion_rejection_ratio": 1.0,
            "evidence_quality": {"passed": True, "selection_score": 0.95},
        },
        {
            "candidate_id": "uniform-border",
            "source_supported_silhouette": True,
            "full_dynamic_anchor_recall": 0.5,
            "support_exclusion_rejection_ratio": 1.0,
            "evidence_quality": {"passed": True, "selection_score": 0.82},
        },
    ])

    assert selected["candidate_id"] == "uniform-border"


def test_removed_source_support_does_not_fail_clean_output_mask() -> None:
    result = evaluate_residual_support_contamination(
        {
            "support_exclusion_rejection_ratio": 1.0,
            "topology": {"outside_expected_bbox_area_ratio": 0.0},
        },
        {
            "support_occlusion_ratio": 0.09,
            "exclusion_points": [
                {"reason": "hand", "point_normalized": [0.5, 0.82], "confidence": 0.98},
            ],
        },
    )

    assert result["source_support_present"] is True
    assert result["residual_contamination_risk"] is False


def test_view_without_source_support_has_no_exclusion_requirement() -> None:
    result = evaluate_residual_support_contamination(
        {
            "support_exclusion_rejection_ratio": 0.0,
            "topology": {"outside_expected_bbox_area_ratio": 0.0},
        },
        {"support_occlusion_ratio": 0.0, "exclusion_points": []},
    )

    assert result["source_support_present"] is False
    assert result["required_support_exclusion_rejection_ratio"] == 0.0
    assert result["residual_contamination_risk"] is False


def test_support_rejection_allows_one_noisy_point_out_of_four() -> None:
    result = evaluate_residual_support_contamination(
        {
            "support_exclusion_rejection_ratio": 0.75,
            "topology": {"outside_expected_bbox_area_ratio": 0.0},
        },
        {
            "support_occlusion_ratio": 0.28,
            "exclusion_points": [
                {"reason": reason, "point_normalized": [0.5, 0.8], "confidence": 0.95}
                for reason in ("hand", "finger", "holder", "support")
            ],
        },
    )

    assert result["required_support_exclusion_rejection_ratio"] == 0.75
    assert result["residual_contamination_risk"] is False


def test_support_leak_in_selected_mask_remains_blocking() -> None:
    result = evaluate_residual_support_contamination(
        {
            "support_exclusion_rejection_ratio": 0.0,
            "topology": {"outside_expected_bbox_area_ratio": 0.0},
        },
        {
            "support_occlusion_ratio": 0.32,
            "exclusion_points": [
                {"reason": "finger", "point_normalized": [0.5, 0.82], "confidence": 0.98},
            ],
        },
    )

    assert result["residual_contamination_risk"] is True


def test_point_rejection_ratio_uses_final_mask_pixels() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:6, 2:6] = True

    assert _point_rejection_ratio(mask, [[0.3, 0.3], [0.8, 0.8]]) == 0.5


def test_agent_landmarks_are_bounded_spatially_diverse_and_avoid_support() -> None:
    anchors = [
        {"role": "body", "point_normalized": [0.48, 0.43], "confidence": 0.96},
        {"role": "face-a", "point_normalized": [0.47, 0.29], "confidence": 0.99},
        {"role": "face-b", "point_normalized": [0.51, 0.30], "confidence": 0.99},
        {"role": "top", "point_normalized": [0.49, 0.16], "confidence": 0.96},
        {"role": "left", "point_normalized": [0.20, 0.39], "confidence": 0.90},
        {"role": "right", "point_normalized": [0.69, 0.47], "confidence": 0.94},
        {"role": "occluded-foot", "point_normalized": [0.48, 0.56], "confidence": 0.95},
    ]

    selected = select_spatially_diverse_anchors(
        anchors,
        [0.15, 0.12, 0.76, 0.59],
        exclusion_points=[[0.48, 0.61]],
    )

    assert len(selected) == 5
    assert [0.48, 0.43] in selected
    assert [0.20, 0.39] in selected
    assert [0.69, 0.47] in selected
    assert [0.48, 0.56] not in selected


def test_agent_landmarks_do_not_use_verified_opening_as_positive_prompt() -> None:
    selected = select_spatially_diverse_anchors(
        [
            {"role": "body", "point_normalized": [0.5, 0.5], "confidence": 0.95},
            {
                "role": "aperture",
                "point_normalized": [0.5, 0.35],
                "confidence": 0.98,
                "topology_role": "through_opening",
                "topology_confidence": 0.95,
                "background_visible_through_opening": True,
            },
        ],
        [0.2, 0.2, 0.8, 0.8],
        exclusion_points=[],
    )

    assert selected == [[0.5, 0.5]]


def test_candidate_driven_prompt_preserves_original_agent_coordinates() -> None:
    predictor = _IdentityAnchorPredictor()
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image[30:80, 20:80] = [210, 160, 40]
    candidates = _predict_candidates(
        predictor,
        image,
        {
            "subject_bbox_normalized": [0.2, 0.08, 0.8, 0.8],
            "part_anchors": [
                {"role": "left", "point_normalized": [0.25, 0.5], "confidence": 0.95},
                {"role": "body", "point_normalized": [0.5, 0.5], "confidence": 0.98},
                {"role": "right", "point_normalized": [0.75, 0.5], "confidence": 0.95},
            ],
            "exclusion_points": [],
        },
    )

    dynamic = [row for row in candidates if row["candidate_id"].startswith("box_with_validated_dynamic_part_anchors_")]
    assert dynamic
    assert all(row["anchor_validation"]["status"] == "agent_coordinates_preserved" for row in dynamic)
    assert all(row["anchor_validation"]["anchors_moved_toward_candidate_mask"] is False for row in dynamic)
    assert all(row["full_dynamic_anchor_recall"] == 1.0 for row in dynamic)
    positive_points = [
        np.asarray(call["point_coords"])[np.asarray(call["point_labels"]) == 1].tolist()
        for call in predictor.calls
        if "point_coords" in call and np.any(np.asarray(call["point_labels"]) == 1)
    ]
    assert any([25.0, 50.0] in points and [75.0, 50.0] in points for points in positive_points)


def test_uncertain_bbox_expands_more_toward_support_boundary() -> None:
    expanded = expand_uncertain_subject_bbox(
        [0.15, 0.12, 0.76, 0.59],
        has_support_evidence=True,
    )

    assert expanded[0] < 0.15
    assert expanded[1] < 0.12
    assert expanded[2] > 0.76
    assert expanded[3] >= 0.70
