from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.lowpoly_paper.cross_view_mask_consistency import (
    analyze_anchor_boundary_ownership,
    evaluate_cross_view_mask_consistency,
    remove_unanchored_tiny_components,
    repair_attachment_components,
)
from src.lowpoly_paper.subject_completeness_graph import build_subject_completeness_graph
from src.lowpoly_paper.subject_mask_fusion import (
    evaluate_part_anchor_mask_statuses,
    repair_semantic_mask_holes,
)
from src.lowpoly_paper.view_subset_optimizer import optimize_hunyuan_view_subset
from src.lowpoly_paper.view_pose_graph import _normalize_part_anchors, _validate_anchor_bbox_consistency


def test_part_anchor_topology_normalization_never_infers_opening_from_role_text() -> None:
    anchors = _normalize_part_anchors([
        {
            "role": "rear_hole",
            "instance_id": "opening_1",
            "cross_view_part_id": "opening",
            "point_normalized": [0.5, 0.4],
            "confidence": 0.9,
        },
        {
            "role": "dark_socket",
            "instance_id": "socket_1",
            "point_normalized": [0.7, 0.5],
            "confidence": 0.9,
            "topology_role": "through_opening",
            "topology_confidence": 0.95,
        },
    ])

    assert anchors[0]["topology_role"] == "unknown"
    assert anchors[0]["cross_view_part_id"] == "opening"
    assert anchors[1]["topology_role"] == "unknown"
    assert anchors[1]["claimed_topology_role"] == "through_opening"
    assert anchors[1]["topology_evidence_status"] == "unverified_through_opening_downgraded"
    assert anchors[1]["attachment_expected"] is None


def test_part_anchor_accepts_only_evidence_qualified_through_opening() -> None:
    anchors = _normalize_part_anchors([{
        "role": "visible_aperture",
        "instance_id": "opening_1",
        "cross_view_part_id": "opening",
        "point_normalized": [0.5, 0.4],
        "confidence": 0.95,
        "topology_role": "through_opening",
        "topology_confidence": 0.91,
        "background_visible_through_opening": True,
        "attachment_expected": True,
    }])

    assert anchors[0]["topology_role"] == "through_opening"
    assert anchors[0]["topology_evidence_status"] == "verified_visible_background_through_opening"
    assert anchors[0]["attachment_expected"] is None


def test_required_attachment_anchor_outside_subject_bbox_is_rejected() -> None:
    with pytest.raises(ValueError, match="required attachment landmarks"):
        _validate_anchor_bbox_consistency({
            "views": [{
                "capture_id": "capture_0",
                "subject_bbox_normalized": [0.2, 0.2, 0.8, 0.8],
                "part_anchors": [{
                    "role": "top_feature",
                    "cross_view_part_id": "top_feature",
                    "point_normalized": [0.5, 0.05],
                    "confidence": 0.98,
                    "attachment_expected": True,
                }],
            }],
        })


def test_solid_feature_anchor_repairs_large_segmentation_hole() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[15:85, 15:85] = True
    mask[42:58, 42:58] = False
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image[15:85, 15:85] = [220, 70, 40]
    repaired, report = repair_semantic_mask_holes(mask, image, [{
        "role": "painted_eye",
        "point_normalized": [0.5, 0.5],
        "confidence": 0.98,
        "topology_role": "solid_feature",
    }])

    assert repaired[50, 50]
    assert report["status"] == "passed"
    assert report["holes"][0]["action"] == "filled_solid_feature_anchor"


def test_declared_through_opening_is_preserved() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[15:85, 15:85] = True
    mask[35:65, 35:65] = False
    image = np.full((100, 100, 3), 245, dtype=np.uint8)
    image[15:85, 15:85] = [80, 160, 50]
    image[35:65, 35:65] = [245, 245, 245]
    repaired, report = repair_semantic_mask_holes(mask, image, [{
        "role": "handle_opening",
        "point_normalized": [0.5, 0.5],
        "confidence": 0.98,
        "topology_role": "through_opening",
        "topology_confidence": 0.95,
        "background_visible_through_opening": True,
    }])

    assert not repaired[50, 50]
    assert report["status"] == "passed"
    assert report["holes"][0]["action"] == "preserved_evidence_qualified_opening"


def test_surface_feature_repairs_alpha_hole_instead_of_becoming_transparent() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[15:85, 15:85] = True
    mask[42:58, 42:58] = False
    image = np.full((100, 100, 3), 245, dtype=np.uint8)
    image[15:85, 15:85] = [220, 180, 40]
    image[42:58, 42:58] = [25, 25, 25]

    repaired, report = repair_semantic_mask_holes(mask, image, [{
        "role": "dark_painted_mark",
        "point_normalized": [0.5, 0.5],
        "confidence": 0.98,
        "topology_role": "surface_feature",
    }])

    assert repaired[50, 50]
    assert report["holes"][0]["action"] == "filled_surface_feature_anchor"


def test_final_mask_anchor_status_treats_opening_as_preserved_background() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[15:85, 15:85] = True
    mask[42:58, 42:58] = False

    statuses = evaluate_part_anchor_mask_statuses(mask, [{
        "role": "handle_opening",
        "cross_view_part_id": "opening",
        "point_normalized": [0.5, 0.5],
        "confidence": 0.98,
        "topology_role": "through_opening",
        "topology_confidence": 0.95,
        "background_visible_through_opening": True,
    }])

    assert statuses[0]["center_foreground"] is False
    assert statuses[0]["requirement_satisfied"] is True


def test_solid_feature_anchor_accepts_bounded_silhouette_coordinate_error() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:80, 30:70] = True

    near, far = evaluate_part_anchor_mask_statuses(mask, [
        {
            "role": "thin_protrusion_tip",
            "cross_view_part_id": "part_near",
            "point_normalized": [0.5, 0.17],
            "confidence": 0.9,
            "topology_role": "solid_feature",
        },
        {
            "role": "missing_part",
            "cross_view_part_id": "part_far",
            "point_normalized": [0.5, 0.10],
            "confidence": 0.9,
            "topology_role": "solid_feature",
        },
    ])

    assert near["center_foreground"] is False
    assert near["proximity_supported"] is True
    assert near["requirement_satisfied"] is True
    assert near["nearest_foreground_distance_normalized"] <= 0.04
    assert far["proximity_supported"] is False
    assert far["requirement_satisfied"] is False


def test_through_opening_anchor_does_not_use_solid_feature_proximity_tolerance() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:80, 30:70] = True

    statuses = evaluate_part_anchor_mask_statuses(mask, [{
        "role": "opening",
        "cross_view_part_id": "opening",
        "point_normalized": [0.5, 0.17],
        "confidence": 0.9,
        "topology_role": "through_opening",
        "topology_confidence": 0.95,
        "background_visible_through_opening": True,
    }])

    assert statuses[0]["proximity_supported"] is False
    assert statuses[0]["requirement_satisfied"] is True


def test_through_opening_anchor_outside_subject_is_not_owned() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:80, 20:80] = True
    statuses = evaluate_part_anchor_mask_statuses(mask, [{
        "role": "claimed_opening",
        "cross_view_part_id": "opening",
        "point_normalized": [0.05, 0.05],
        "confidence": 0.98,
        "topology_role": "through_opening",
        "topology_confidence": 0.95,
        "background_visible_through_opening": True,
    }])

    ownership = analyze_anchor_boundary_ownership(mask, statuses)

    assert ownership["status"] == "failed"
    assert "through_opening_not_enclosed_by_subject:opening" in ownership["hard_failures"]


def test_completeness_uses_every_final_mask_anchor_not_bounded_prompt_subset() -> None:
    anchors = [
        {
            "role": role,
            "instance_id": role,
            "cross_view_part_id": role,
            "point_normalized": point,
            "confidence": 0.95,
        }
        for role, point in (
            ("body", [0.5, 0.5]),
            ("left_eye", [0.4, 0.4]),
            ("right_eye", [0.6, 0.4]),
            ("left_limb", [0.25, 0.65]),
            ("right_limb", [0.75, 0.65]),
            ("top_feature", [0.5, 0.2]),
        )
    ]
    final_statuses = [
        {**anchor, "requirement_satisfied": True, "retained": True}
        for anchor in anchors
    ]
    report = build_subject_completeness_graph(
        {
            "views": [{
                "capture_id": "capture_0",
                "normalized_path": "capture.png",
                "subject_completeness": 0.92,
                "part_anchors": anchors,
            }],
        },
        {
            "views": [{
                "capture_id": "capture_0",
                "quality_passed": True,
                "topology": {
                    "status": "passed",
                    "anchor_coverage": 0.5,
                    "anchor_statuses": [
                        {"point_normalized": anchor["point_normalized"], "retained": True}
                        for anchor in anchors[:3]
                    ],
                },
                "semantic_holes": {"status": "passed"},
                "part_anchor_statuses": final_statuses,
            }],
        },
    )

    view = report["views"][0]
    assert view["state"] == "clean_complete"
    assert view["dynamic_anchor_recall"] == 1.0
    assert len(view["satisfied_visible_instances"]) == 6
    assert view["missing_visible_instances"] == []


def test_required_attachment_must_belong_to_main_component() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:80, 15:60] = True
    mask[40:60, 70:85] = True
    statuses = evaluate_part_anchor_mask_statuses(mask, [{
        "role": "attached_part",
        "cross_view_part_id": "attached_part",
        "point_normalized": [0.78, 0.5],
        "confidence": 0.98,
        "topology_role": "solid_feature",
        "attachment_expected": True,
    }])

    ownership = analyze_anchor_boundary_ownership(mask, statuses)

    assert ownership["status"] == "failed"
    assert "required_attachment_not_owned_by_main_component:attached_part" in ownership["hard_failures"]


def test_source_supported_attachment_gap_is_repaired() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[25:75, 20:60] = True
    mask[42:58, 63:79] = True
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image[25:75, 20:60] = [230, 90, 30]
    image[42:58, 60:79] = [230, 90, 30]
    repaired, report = repair_attachment_components(mask, image, [{
        "role": "attached_part",
        "instance_id": "part_1",
        "cross_view_part_id": "part_1",
        "point_normalized": [0.70, 0.5],
        "confidence": 0.98,
        "attachment_expected": True,
    }])

    assert report["status"] == "passed"
    assert report["repair_count"] == 1
    assert np.any(repaired[:, 60:66])


def test_background_gap_cannot_be_invented_as_attachment() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[25:75, 20:60] = True
    mask[42:58, 63:79] = True
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image[25:75, 20:60] = [230, 90, 30]
    image[42:58, 63:79] = [230, 90, 30]
    repaired, report = repair_attachment_components(mask, image, [{
        "role": "attached_part",
        "instance_id": "part_1",
        "cross_view_part_id": "part_1",
        "point_normalized": [0.70, 0.5],
        "confidence": 0.98,
        "attachment_expected": True,
    }])

    assert report["status"] == "failed"
    assert report["repair_count"] == 0
    assert np.array_equal(repaired, mask)


def test_unanchored_tiny_island_is_removed_but_large_component_is_preserved() -> None:
    mask = np.zeros((120, 120), dtype=bool)
    mask[20:100, 20:100] = True
    mask[5:9, 5:9] = True
    mask[102:118, 102:118] = True

    repaired, report = remove_unanchored_tiny_components(mask, [])

    assert report["removed_component_count"] == 1
    assert not repaired[6, 6]
    assert repaired[110, 110]


def test_triplet_gate_rejects_unexplained_detached_component(tmp_path: Path) -> None:
    pose_views = []
    mask_views = []
    selected_views = {}
    for index, role in enumerate(("front", "left", "back")):
        capture_id = f"capture_{index}"
        source = np.full((120, 120, 3), 255, dtype=np.uint8)
        source[20:100, 20:90] = [210, 100, 40]
        mask = np.zeros((120, 120), dtype=np.uint8)
        mask[20:100, 20:90] = 255
        if role == "left":
            source[45:70, 98:116] = [210, 100, 40]
            mask[45:70, 98:116] = 255
        source_path = tmp_path / f"{role}_source.png"
        mask_path = tmp_path / f"{role}_mask.png"
        rgba_path = tmp_path / f"{role}_rgba.png"
        Image.fromarray(source, mode="RGB").save(source_path)
        Image.fromarray(mask, mode="L").save(mask_path)
        Image.fromarray(np.dstack([source, mask]), mode="RGBA").save(rgba_path)
        pose_views.append({"capture_id": capture_id, "part_anchors": []})
        mask_views.append({
            "capture_id": capture_id,
            "source_path": str(source_path),
            "mask_path": str(mask_path),
            "rgba_path": str(rgba_path),
        })
        selected_views[role] = {"capture_id": capture_id}

    report = evaluate_cross_view_mask_consistency(
        {"views": pose_views},
        {"status": "passed", "selected_views": selected_views},
        {"views": mask_views},
        output_dir=tmp_path / "refined",
    )

    assert report["status"] == "failed"
    left = next(row for row in report["views"] if row["role"] == "left")
    assert "unresolved_significant_foreground_component" in left["hard_failures"]


def test_triplet_gate_accepts_owned_solid_parts_and_preserved_opening(tmp_path: Path) -> None:
    pose_views = []
    mask_views = []
    selected_views = {}
    for index, role in enumerate(("front", "left", "back")):
        capture_id = f"capture_{index}"
        source = np.full((120, 120, 3), 255, dtype=np.uint8)
        source[20:100, 20:100] = [210, 100, 40]
        source[50:70, 50:70] = [250, 250, 250]
        mask = np.zeros((120, 120), dtype=np.uint8)
        mask[20:100, 20:100] = 255
        mask[50:70, 50:70] = 0
        source_path = tmp_path / f"{role}_source_owned.png"
        mask_path = tmp_path / f"{role}_mask_owned.png"
        rgba_path = tmp_path / f"{role}_rgba_owned.png"
        Image.fromarray(source, mode="RGB").save(source_path)
        Image.fromarray(mask, mode="L").save(mask_path)
        Image.fromarray(np.dstack([source, mask]), mode="RGBA").save(rgba_path)
        pose_views.append({
            "capture_id": capture_id,
            "part_anchors": [
                {
                    "role": "body",
                    "cross_view_part_id": "body",
                    "point_normalized": [0.3, 0.5],
                    "confidence": 0.95,
                    "topology_role": "solid_feature",
                    "attachment_expected": True,
                },
                {
                    "role": "opening",
                    "cross_view_part_id": "opening",
                    "point_normalized": [0.5, 0.5],
                    "confidence": 0.95,
                    "topology_role": "through_opening",
                    "topology_confidence": 0.95,
                    "background_visible_through_opening": True,
                    "attachment_expected": None,
                },
            ],
        })
        mask_views.append({
            "capture_id": capture_id,
            "source_path": str(source_path),
            "mask_path": str(mask_path),
            "rgba_path": str(rgba_path),
        })
        selected_views[role] = {"capture_id": capture_id}

    report = evaluate_cross_view_mask_consistency(
        {"views": pose_views},
        {"status": "passed", "selected_views": selected_views},
        {"views": mask_views},
        output_dir=tmp_path / "refined-owned",
    )

    assert report["status"] == "passed"
    assert report["metrics"]["boundary_unresolved_anchor_count"] == 0
    assert all(row["status"] == "passed" for row in report["part_families"])


def test_triplet_gate_evaluates_complete_diagnostic_subset_without_upgrading_it(tmp_path: Path) -> None:
    pose_views = []
    mask_views = []
    selected_views = {}
    for index, role in enumerate(("front", "left", "back")):
        capture_id = f"diagnostic_{index}"
        source = np.full((64, 64, 3), 230, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:54, 12:52] = 255
        source_path = tmp_path / f"{role}_diagnostic_source.png"
        mask_path = tmp_path / f"{role}_diagnostic_mask.png"
        rgba_path = tmp_path / f"{role}_diagnostic_rgba.png"
        Image.fromarray(source, mode="RGB").save(source_path)
        Image.fromarray(mask, mode="L").save(mask_path)
        Image.fromarray(np.dstack([source, mask]), mode="RGBA").save(rgba_path)
        pose_views.append({"capture_id": capture_id, "part_anchors": []})
        mask_views.append({
            "capture_id": capture_id,
            "source_path": str(source_path),
            "mask_path": str(mask_path),
            "rgba_path": str(rgba_path),
        })
        selected_views[role] = {"capture_id": capture_id}

    report = evaluate_cross_view_mask_consistency(
        {"views": pose_views},
        {"status": "failed", "selected_views": selected_views},
        {"views": mask_views},
        output_dir=tmp_path / "refined-diagnostic",
    )

    assert report["status"] == "failed"
    assert report["upstream_view_subset_status"] == "failed"
    assert set(report["refined_views"]) == {"front", "left", "back"}
    assert "upstream_view_subset_gate_failed" in report["hard_failures"]
    assert report["claims"]["can_claim_cross_view_mask_consistency"] is False


def test_view_subset_may_rank_cross_view_recoverable_before_triplet_hard_gate() -> None:
    graph_views = []
    mask_views = []
    completeness_views = []
    for index, angle in enumerate((0, 90, 180)):
        capture_id = f"capture_{index}"
        graph_views.append({
            "capture_id": capture_id,
            "azimuth_degrees": angle,
            "elevation_degrees": 0,
            "roll_degrees": 0,
            "pose_confidence": 0.95,
            "subject_completeness": 0.9,
            "identity_consistency": 0.95,
            "support_occlusion_ratio": 0.02,
            "motion_or_focus_blur_ratio": 0.02,
            "capture_quality": {"sharpness_score": 0.9, "exposure_score": 0.9},
        })
        mask_views.append({
            "capture_id": capture_id,
            "quality_passed": True,
            "rgba_path": f"rgba/{capture_id}.png",
            "mask_path": f"mask/{capture_id}.png",
            "topology": {"status": "passed"},
            "semantic_holes": {"status": "passed"},
            "metrics": {"fusion_score": 0.9},
            "color_histogram": [1.0] + [0.0] * 23,
        })
        completeness_views.append({
            "capture_id": capture_id,
            "state": "cross_view_recoverable" if index == 1 else "clean_complete",
        })

    result = optimize_hunyuan_view_subset(
        {
            "claims": {"can_claim_object_centric_pose_graph": True},
            "canonical_front_capture_id": "capture_0",
            "views": graph_views,
        },
        {
            "claims": {
                "can_claim_automatic_subject_mask_fusion": True,
                "can_claim_clean_subject_masks": True,
            },
            "views": mask_views,
        },
        completeness_graph={"views": completeness_views},
    )

    assert result["status"] == "passed"
    assert result["selected_views"]["left"]["subject_completeness_state"] == "cross_view_recoverable"
