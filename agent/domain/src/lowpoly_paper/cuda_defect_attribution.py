from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def evaluate_cuda_defect_attribution(
    object_id: str,
    object_dir: Path | str,
    *,
    conformance_report: dict[str, Any] | None = None,
    texture_report: dict[str, Any] | None = None,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    object_dir = Path(object_dir)
    reports_dir = object_dir / "reports"
    conformance = conformance_report or _read_json(
        reports_dir / "cuda_algorithm_conformance_suite_v1_13.json"
    )
    texture = texture_report or _read_json(
        reports_dir / "cuda_quality_texture_report_v1_13.json"
    )
    semantic = _read_json(reports_dir / "p3sam_refined_semantic_repeatability_v1_12_gate.json")
    component = _read_json(reports_dir / "component_evidence_gate_v1_12.json")
    geometry = _read_json(reports_dir / "geometry_completeness_gate_v1_8.json")

    conformance_claims = conformance.get("claims", {})
    conformance_stages = conformance.get("stages", {})
    rasterizer = conformance_stages.get("rasterizer_source_conformance", {})
    roundtrip = conformance_stages.get("texture_roundtrip", {})
    blackbox = conformance_stages.get("cuda_blackbox_comparison", {})
    texture_gate = texture.get("quality_gate", {})
    texture_stages = texture.get("stages", {})
    texture_checks = texture_gate.get("checks", {})

    source_edge_holes = sum(
        int(item.get("metrics", {}).get("source_covered_backend_missing_pixel_count", 0) or 0)
        for item in rasterizer.get("fixtures", [])
    )
    roundtrip_holes = _roundtrip_hole_count(roundtrip)
    source_edge_defect = bool(
        conformance_claims.get("can_claim_official_source_algorithm_conformance", False)
        and source_edge_holes > 0
    )
    source_edge_mitigated = bool(
        source_edge_defect
        and conformance_claims.get("can_claim_mac_functional_parity", False)
        and roundtrip_holes == 0
        and texture_checks.get("edge_robust_depth_visibility", False)
    )
    exact_cuda_golden = _has_exact_same_input_cuda_golden(blackbox)
    texture_passed = texture_gate.get("status") == "passed"
    paint_views_passed = bool(texture_checks.get("paint_views_passed", False))
    semantic_repeatable = bool(
        semantic.get("claims", {}).get("can_claim_refined_semantic_repeatability", False)
    )
    component_ready = bool(
        component.get("claims", {}).get("can_proceed_to_part_aware_texture", False)
    )
    feature_projection = texture_stages.get("feature_projection", {})
    feature_projection_passed = bool(
        feature_projection.get("claims", {}).get(
            "can_claim_calibrated_mesh_visible_feature_projection", False
        )
    )
    required_geometry_complete = bool(
        geometry.get("claims", {}).get("can_claim_required_geometry_complete", False)
    )
    paint_repeatable = bool(
        conformance_claims.get("can_claim_mps_paint_repeatability", False)
    )

    probable_local_contributors: list[str] = []
    if not semantic_repeatable or not component_ready:
        probable_local_contributors.append("semantic_part_ownership")
    if not feature_projection_passed:
        probable_local_contributors.append("feature_projection")
    if not required_geometry_complete:
        probable_local_contributors.append("upstream_geometry")
    if not paint_views_passed:
        probable_local_contributors.append("paint_view_generation")
    if not conformance_claims.get("can_claim_mac_functional_parity", False):
        probable_local_contributors.append("mac_rasterizer_or_bake")
    if not texture_passed and not probable_local_contributors:
        probable_local_contributors.append("final_visual_aesthetic_pipeline")

    if texture_passed:
        current_failure_cuda_attribution = "not_applicable_product_gate_passed"
    elif exact_cuda_golden:
        current_failure_cuda_attribution = "requires_intermediate_ablation"
    else:
        current_failure_cuda_attribution = "not_proven"

    primary_failure_domain = (
        probable_local_contributors[0] if not texture_passed else "none_product_gate_passed"
    )
    critical_attribution_resolved = bool(texture_passed)
    product_approved = bool(
        texture_passed
        and conformance_claims.get("can_claim_official_source_algorithm_conformance", False)
        and conformance_claims.get("can_claim_mac_functional_parity", False)
        and paint_repeatable
        and critical_attribution_resolved
    )

    hypotheses = [
        {
            "domain": "official_vendored_rasterizer_source",
            "classification": "confirmed" if source_edge_defect else "unverified",
            "finding": "shared_edge_coverage_robustness_defect" if source_edge_defect else "no_source_edge_defect_proven",
            "causal_role": "mitigated_not_primary" if source_edge_mitigated else "unresolved_or_not_observed",
            "evidence": {
                "source_parity_missing_edge_pixels": source_edge_holes,
                "mac_roundtrip_missing_edge_pixels": roundtrip_holes,
            },
        },
        {
            "domain": "mac_rasterizer_port",
            "classification": (
                "excluded_for_tested_contract"
                if conformance_claims.get("can_claim_mac_functional_parity", False)
                else "probable_contributor"
            ),
            "finding": "synthetic_uv_occlusion_and_part_ownership_contract",
            "causal_role": "not_primary_for_current_aesthetic_failure" if source_edge_mitigated else "unresolved",
            "evidence": {
                "functional_parity": bool(
                    conformance_claims.get("can_claim_mac_functional_parity", False)
                ),
                "edge_robust_production_visibility": bool(
                    texture_checks.get("edge_robust_depth_visibility", False)
                ),
            },
        },
        {
            "domain": "official_cuda_runtime_and_full_paint_pipeline",
            "classification": "unverified" if not exact_cuda_golden else "requires_intermediate_ablation",
            "finding": current_failure_cuda_attribution,
            "causal_role": "not_proven_as_current_product_failure_cause",
            "evidence": {
                "same_input_cuda_golden": exact_cuda_golden,
                "blackbox_same_mesh_verified": bool(blackbox.get("same_mesh_verified", False)),
            },
        },
        {
            "domain": "local_semantic_projection_pipeline",
            "classification": (
                "probable_contributor"
                if "semantic_part_ownership" in probable_local_contributors
                or "feature_projection" in probable_local_contributors
                else "excluded_for_tested_contract"
            ),
            "finding": "semantic_ownership_or_feature_projection_incomplete",
            "causal_role": "primary_candidate" if primary_failure_domain in {
                "semantic_part_ownership", "feature_projection"
            } else "secondary_or_resolved",
            "evidence": {
                "semantic_repeatability_passed": semantic_repeatable,
                "component_evidence_ready": component_ready,
                "feature_projection_passed": feature_projection_passed,
                "paint_views_passed": paint_views_passed,
            },
        },
        {
            "domain": "upstream_geometry",
            "classification": "probable_contributor" if not required_geometry_complete else "excluded_for_tested_contract",
            "finding": "required_geometry_completeness",
            "causal_role": "contributor" if not required_geometry_complete else "not_indicated_by_gate",
            "evidence": {"required_geometry_complete": required_geometry_complete},
        },
    ]

    report = {
        "schema_version": "v1.13",
        "stage": "cuda_defect_attribution_gate",
        "object_id": object_id,
        "status": "product_approved" if product_approved else "product_not_approved",
        "verdict": {
            "source_rasterizer_edge_defect": "confirmed_source_level" if source_edge_defect else "unverified",
            "source_edge_defect_mitigation": "confirmed_mac_mitigation" if source_edge_mitigated else "unresolved",
            "current_product_failure_caused_by_cuda": current_failure_cuda_attribution,
            "primary_failure_domain": primary_failure_domain,
            "probable_local_contributors": probable_local_contributors,
            "root_cause_resolved": critical_attribution_resolved,
            "product_approval": "passed" if product_approved else "blocked",
        },
        "hypotheses": hypotheses,
        "claims": {
            "can_claim_cuda_source_edge_defect_confirmed": source_edge_defect,
            "can_claim_source_edge_defect_mitigated_on_mac": source_edge_mitigated,
            "can_claim_current_failure_caused_by_cuda": bool(
                current_failure_cuda_attribution == "caused_by_cuda"
            ),
            "can_claim_current_failure_root_cause_resolved": critical_attribution_resolved,
            "can_claim_product_texture_approved": product_approved,
        },
        "approval_requirements": {
            "real_product_texture_gate": texture_passed,
            "official_source_conformance": bool(
                conformance_claims.get("can_claim_official_source_algorithm_conformance", False)
            ),
            "mac_functional_parity": bool(
                conformance_claims.get("can_claim_mac_functional_parity", False)
            ),
            "independent_mps_paint_repeatability": paint_repeatable,
            "critical_attribution_resolved": critical_attribution_resolved,
        },
        "required_cuda_ab_evidence": {
            "same_mesh_sha256": True,
            "same_paint_checkpoint": True,
            "same_seed": True,
            "same_conditioning_images": True,
            "same_camera_contract": True,
            "required_intermediates": [
                "paint_views", "face_id_buffers", "depth_buffers", "uv_atlas", "final_six_view_renders"
            ],
        },
        "recommended_actions": _recommended_actions(
            probable_local_contributors,
            exact_cuda_golden=exact_cuda_golden,
            paint_repeatable=paint_repeatable,
        ),
        "claim_boundary": (
            "A source-level edge defect, CUDA runtime behavior, Mac-port behavior, and final product quality "
            "are separate claims. Without an exact same-input CUDA golden run, the current product failure "
            "must be reported as not proven to be caused by CUDA."
        ),
    }
    output = Path(report_path) if report_path else reports_dir / "cuda_defect_attribution_report_v1_13.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _roundtrip_hole_count(roundtrip: dict[str, Any]) -> int:
    return sum(
        int(item.get("metrics", {}).get("coverage_hole_pixel_count", 0) or 0)
        for item in roundtrip.get("fixtures", {}).values()
    )


def _has_exact_same_input_cuda_golden(blackbox: dict[str, Any]) -> bool:
    required = (
        "same_mesh_verified",
        "same_checkpoint_verified",
        "same_seed_verified",
        "same_conditioning_verified",
        "same_camera_contract_verified",
        "intermediate_outputs_available",
    )
    return all(bool(blackbox.get(key, False)) for key in required)


def _recommended_actions(
    contributors: list[str],
    *,
    exact_cuda_golden: bool,
    paint_repeatable: bool,
) -> list[dict[str, str]]:
    actions: list[dict[str, str]] = []
    if "semantic_part_ownership" in contributors:
        actions.append({
            "priority": "P0",
            "action": "stabilize_semantic_face_partition",
            "acceptance": "repeatability gate passes and component evidence allows part-aware texture",
        })
    if "feature_projection" in contributors:
        actions.append({
            "priority": "P0",
            "action": "enable_mesh_visible_identity_feature_projection",
            "acceptance": "feature projection passes without duplicated landmarks or cross-part leakage",
        })
    if "upstream_geometry" in contributors:
        actions.append({
            "priority": "P1",
            "action": "repair_or_regenerate_incomplete_geometry_before_texture",
            "acceptance": "required geometry completeness and six-view silhouette gates pass",
        })
    if not exact_cuda_golden:
        actions.append({
            "priority": "P1",
            "action": "capture_exact_same_input_cuda_golden",
            "acceptance": "matching mesh/checkpoint/seed/conditioning/cameras plus all required intermediates",
        })
    if not paint_repeatable:
        actions.append({
            "priority": "P1",
            "action": "run_second_independent_mps_paint_generation",
            "acceptance": "repeatability report passes and rejects duplicate cached evidence",
        })
    return actions


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
