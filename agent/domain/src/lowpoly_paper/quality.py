from __future__ import annotations

from typing import Any

from .mesh import Mesh
from .registries import primitive_registry
from .unfold import UnfoldResult


def quality_report(
    mesh: Mesh,
    unfold: UnfoldResult,
    *,
    recipe: dict[str, Any] | None = None,
    segments: dict[str, Any] | None = None,
    semantic_parts: dict[str, Any] | None = None,
    part_segments: dict[str, Any] | None = None,
    primitive_graph: dict[str, Any] | None = None,
    connector_plan: dict[str, Any] | None = None,
    source_profile: dict[str, Any] | None = None,
) -> dict:
    validation = mesh.validation_report()
    hard_failures = []
    if validation["non_manifold_edges"]:
        hard_failures.append("non_manifold_edges")
    if validation["degenerate_faces"]:
        hard_failures.append("degenerate_faces")
    if validation["max_extent"] <= 0:
        hard_failures.append("zero_extent")
    if unfold.stats["pages"] < 1:
        hard_failures.append("no_pages")

    score = 100
    score -= min(validation["boundary_edges"] * 2, 20)
    score -= min(validation["tiny_edges"] * 2, 20)
    score -= min((unfold.stats["islands"] - 1) * 1.5, 18)
    score -= min(max(0, validation["faces"] - 700) * 0.03, 15)
    if hard_failures:
        score = min(score, 59)
    manufacturing_score = max(0, round(score, 1))
    product = _product_readiness(
        manufacturing_score,
        recipe=recipe,
        segments=segments,
        semantic_parts=semantic_parts,
        part_segments=part_segments,
        primitive_graph=primitive_graph,
        connector_plan=connector_plan,
        source_profile=source_profile,
    )
    final_score = min(manufacturing_score, product["score"]) if product["available"] else manufacturing_score
    final_failures = hard_failures + product["hard_failures"]
    return {
        "score": max(0, round(final_score, 1)),
        "manufacturing_score": manufacturing_score,
        "source_fidelity_score": product["source_fidelity_score"],
        "semantic_part_score": product["semantic_part_score"],
        "recognizability_score": product["recognizability_score"],
        "connector_geometry_score": product["connector_geometry_score"],
        "standard_unfold_score": product["standard_unfold_score"],
        "product_readiness": product,
        "target": 70,
        "passes_70_target": final_score >= 70 and not final_failures,
        "hard_failures": final_failures,
        "mesh": validation,
        "unfold": unfold.stats,
        "meaning": "score estimates product papercraft readiness. manufacturing_score is only geometry/buildability, not recognizability.",
    }


def _product_readiness(
    manufacturing_score: float,
    *,
    recipe: dict[str, Any] | None,
    segments: dict[str, Any] | None,
    semantic_parts: dict[str, Any] | None,
    part_segments: dict[str, Any] | None,
    primitive_graph: dict[str, Any] | None,
    connector_plan: dict[str, Any] | None,
    source_profile: dict[str, Any] | None,
) -> dict[str, Any]:
    if not recipe and not semantic_parts and not primitive_graph:
        return {
            "available": False,
            "score": manufacturing_score,
            "source_fidelity_score": None,
            "semantic_part_score": None,
            "recognizability_score": None,
            "connector_geometry_score": None,
            "standard_unfold_score": None,
            "hard_failures": [],
            "warnings": ["no_semantic_product_context"],
            "optimization_plan": [],
        }

    expected_parts = len((recipe or {}).get("parts", [])) or len((semantic_parts or {}).get("parts", []))
    nodes = (primitive_graph or {}).get("nodes", [])
    parts = (semantic_parts or {}).get("parts", [])
    if not parts and nodes:
        # Granular ToolJobs may attach the assembled primitive graph without a
        # separate semantic_parts.json. The graph carries the same segment
        # provenance, so a real multi-part result must not become zero parts.
        parts = [
            {
                "segment_id": str(
                    node.get("source_segment_id")
                    or (node.get("mesh_evidence") or {}).get("segment_id")
                    or ""
                ),
                "confidence": min(
                    0.82,
                    float((node.get("mesh_evidence") or {}).get("score", 0.0)),
                ),
                "label": str(node.get("label") or "unknown"),
            }
            for node in nodes
        ]
    segment_count = (
        len((segments or {}).get("segments", []))
        or len((part_segments or {}).get("parts", []))
    )
    used_segment_ids = sorted({
        str(part.get("segment_id", ""))
        for part in parts
        if part.get("segment_id")
    })
    unique_used_segments = len(used_segment_ids)
    avg_confidence = _average([float(part.get("confidence", 0.0)) for part in parts])
    primitive_completion = min(len(nodes) / max(expected_parts, 1), 1.0)
    mesh_evidence = (primitive_graph or {}).get("mesh_to_abstract_evidence", {})
    pattern_evidence = (primitive_graph or {}).get("pattern_to_primitive_evidence", {})
    pattern_volume_prior = bool(pattern_evidence.get("can_claim_pattern_manufacturing_baseline"))
    part_segments_quality = (part_segments or {}).get("quality", {})
    missing_part_segments = list(
        part_segments_quality.get("missing_mesh_evidence_parts")
        or part_segments_quality.get("missing_required_3d_parts")
        or []
    )
    segment_part_ratio = min(unique_used_segments / max(expected_parts, 1), 1.0)
    semantic_part_score = round(
        100 * (0.45 * segment_part_ratio + 0.35 * primitive_completion + 0.20 * avg_confidence),
        1,
    )
    if pattern_volume_prior:
        semantic_part_score = max(
            semantic_part_score,
            round(100 * (0.58 * primitive_completion + 0.42 * avg_confidence), 1),
        )

    category = str((recipe or {}).get("category", ""))
    complex_category = category in {"animal", "plant", "fruit_vegetable"} or expected_parts >= 4
    recognizability_score = 82.0
    source_fidelity_score = _source_fidelity_score(source_profile, complex_category)
    connector_geometry_score = _connector_geometry_score(connector_plan)
    standard_unfold_score = _standard_unfold_score(primitive_graph)
    warnings: list[str] = []
    hard_failures: list[str] = []
    optimization_plan: list[dict[str, str]] = []
    if pattern_volume_prior:
        warnings.append("pattern_volume_prior_used")
        optimization_plan.append({
            "stage": "image_to_3d",
            "action": "replace_single_view_sf3d_with_multiview_or_stronger_3d_when_available",
            "reason": "SF3D was flat after candidate search; product geometry came from a trusted papercraft pattern prior.",
        })

    if part_segments and missing_part_segments:
        hard_failures.append("part_segments_missing_required_parts")
        warnings.append("part_segments_incomplete")
        recognizability_score = min(recognizability_score, 46.0)
        source_fidelity_score = min(source_fidelity_score, 58.0)
        semantic_part_score = min(semantic_part_score, 52.0)
        connector_geometry_score = min(connector_geometry_score, 54.0)
        standard_unfold_score = min(standard_unfold_score, 72.0)
        optimization_plan.append({
            "stage": "part_segments",
            "action": "rerun_part_aware_segmentation_with_mask_adapter_or_better_mesh",
            "reason": "fabricated semantic parts lack mesh face evidence: " + ", ".join(missing_part_segments),
        })
        optimization_plan.append({
            "stage": "image_to_3d",
            "action": "retry_single_subject_reference_or_multiview_3d_generation",
            "reason": "missing part evidence often means the generated mesh lost a visible source detail",
        })

    if expected_parts > 1 and unique_used_segments <= 1 and not pattern_volume_prior:
        warnings.append("all_semantic_parts_mapped_to_one_segment")
        if category == "animal":
            hard_failures.append("animal_semantic_degraded_single_segment")
        else:
            hard_failures.append("semantic_degraded_single_segment")
        recognizability_score = min(recognizability_score, 42.0)
        source_fidelity_score = min(source_fidelity_score, 45.0)
        connector_geometry_score = min(connector_geometry_score, 55.0)
        optimization_plan.append({
            "stage": "3d_segment_to_semantic_parts",
            "action": "run_part_aware_segmentation",
            "reason": "all recipe parts use one segment, so fixed primitives are placed without reliable part evidence",
        })
        optimization_plan.append({
            "stage": "primitive_fitting",
            "action": "stop_recipe_layout_fallback_and_retry_real_part_segmentation",
            "reason": "recipe anchors are diagnostic only; product AbstractMesh requires real 3D part evidence or validated source-part evidence",
        })
    elif expected_parts > 2 and unique_used_segments < expected_parts and not pattern_volume_prior:
        warnings.append("semantic_parts_share_segments")
        recognizability_score = min(recognizability_score, 62.0)
        source_fidelity_score = min(source_fidelity_score, 65.0)
        optimization_plan.append({
            "stage": "semantic_parts",
            "action": "split_shared_segments_by_recipe_parts",
            "reason": "multiple semantic parts share one geometric segment",
        })

    has_visual_evidence = _has_visual_recognizability_evidence(parts)
    has_strong_visual_evidence = _has_strong_visual_recognizability_evidence(parts)
    if complex_category and not has_strong_visual_evidence:
        warnings.append("visual_recognizability_unverified")
        if category == "animal":
            hard_failures.append("animal_recognizability_unverified")
        recognizability_score = min(recognizability_score, 55.0)
        source_fidelity_score = min(source_fidelity_score, 62.0)
        optimization_plan.append({
            "stage": "reference_qa",
            "action": "add_visual_or_vlm_recognizability_judge",
            "reason": "complex subjects need source-vs-abstract visual/render review before product pass",
        })
    elif complex_category and has_visual_evidence:
        recognizability_score = min(recognizability_score, 72.0)

    if expected_parts > 1 and mesh_evidence and not mesh_evidence.get("can_claim_true_3d_abstraction") and not pattern_volume_prior:
        hard_failures.append("mesh_to_abstract_evidence_insufficient")
        recognizability_score = min(recognizability_score, 48.0)
        semantic_part_score = min(semantic_part_score, 55.0)
        connector_geometry_score = min(connector_geometry_score, 58.0)
        optimization_plan.append({
            "stage": "mesh_segments",
            "action": "run_real_part_segmentation_before_abstract_mesh",
            "reason": "primitive parameters are not backed by enough unique image-to-3D mesh segments",
        })

    connector_quality = (connector_plan or {}).get("quality", {})
    if connector_quality and not connector_quality.get("can_claim_connector_geometry", False):
        hard_failures.append("connector_geometry_invalid")
        connector_geometry_score = min(connector_geometry_score, 49.0)
        optimization_plan.append({
            "stage": "connector_plan",
            "action": "rerun_assembly_constraint_solver_and_rebind_connectors",
            "reason": "ConnectorPlan does not have satisfied geometry constraints for every required connector",
        })

    if standard_unfold_score < 100.0:
        hard_failures.append("standard_unfold_template_missing")
        optimization_plan.append({
            "stage": "cut_plan",
            "action": "map_every_primitive_to_standard_unfold_template_before_layout",
            "reason": "Product quality requires every primitive to have a known cut/fold template",
        })

    product_score = round(
        manufacturing_score * 0.25
        + source_fidelity_score * 0.25
        + semantic_part_score * 0.20
        + recognizability_score * 0.15
        + connector_geometry_score * 0.10
        + standard_unfold_score * 0.05,
        1,
    )
    if any(item.endswith("semantic_degraded_single_segment") for item in hard_failures) and expected_parts >= 3:
        product_score = min(product_score, 59.0)
    if "animal_recognizability_unverified" in hard_failures:
        product_score = min(product_score, 69.0)
    if "mesh_to_abstract_evidence_insufficient" in hard_failures:
        product_score = min(product_score, 59.0)
    if "part_segments_missing_required_parts" in hard_failures:
        product_score = min(product_score, 58.0)
    if "connector_geometry_invalid" in hard_failures:
        product_score = min(product_score, 58.0)
    if "standard_unfold_template_missing" in hard_failures:
        product_score = min(product_score, 59.0)

    return {
        "available": True,
        "score": product_score,
        "weights": {
            "manufacturing": 0.25,
            "source_fidelity": 0.25,
            "semantic_parts": 0.20,
            "recognizability": 0.15,
            "connector_geometry": 0.10,
            "standard_unfold": 0.05,
        },
        "source_fidelity_score": round(source_fidelity_score, 1),
        "semantic_part_score": semantic_part_score,
        "recognizability_score": round(recognizability_score, 1),
        "connector_geometry_score": round(connector_geometry_score, 1),
        "standard_unfold_score": round(standard_unfold_score, 1),
        "mesh_to_abstract_evidence": mesh_evidence,
        "pattern_to_primitive_evidence": pattern_evidence,
        "pattern_volume_prior": pattern_volume_prior,
        "part_segments_quality": part_segments_quality,
        "missing_part_segments": missing_part_segments,
        "expected_parts": expected_parts,
        "segment_count": segment_count,
        "unique_used_segments": unique_used_segments,
        "used_segment_ids": used_segment_ids,
        "primitive_count": len(nodes),
        "avg_semantic_confidence": round(avg_confidence, 3),
        "hard_failures": hard_failures,
        "warnings": warnings,
        "optimization_plan": optimization_plan,
    }


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _has_visual_recognizability_evidence(parts: list[dict[str, Any]]) -> bool:
    for part in parts:
        evidence = part.get("evidence", {})
        if (
            evidence.get("grounded_sam2_score") is not None
            or evidence.get("clip_siglip_score") is not None
            or evidence.get("source_silhouette_score") is not None
        ):
            return True
    return False


def _has_strong_visual_recognizability_evidence(parts: list[dict[str, Any]]) -> bool:
    for part in parts:
        evidence = part.get("evidence", {})
        if evidence.get("grounded_sam2_score") is not None or evidence.get("clip_siglip_score") is not None:
            return True
        if evidence.get("human_visual_approval") is True or evidence.get("vlm_render_match_score") is not None:
            return True
    return False


def _source_fidelity_score(source_profile: dict[str, Any] | None, complex_category: bool) -> float:
    if not source_profile:
        return 55.0 if complex_category else 70.0
    if source_profile.get("source_shape_locked") and source_profile.get("source_feature_preserving"):
        score = 78.0
    elif source_profile.get("source_shape_locked") or source_profile.get("preserves_source_pixels"):
        score = 72.0
    else:
        score = 50.0
    if source_profile.get("low_poly_style_applied"):
        score += 4.0
    coverage = float(source_profile.get("subject_coverage", 0.0) or 0.0)
    if coverage < 0.12 or coverage > 0.9:
        score -= 10.0
    if complex_category:
        score -= 7.0
    return max(0.0, min(score, 100.0))


def _connector_geometry_score(connector_plan: dict[str, Any] | None) -> float:
    connectors = (connector_plan or {}).get("connectors", [])
    if not connectors:
        return 55.0
    geometric_constraints = [
        item.get("geometry_constraint", {})
        for item in connectors
        if item.get("geometry_constraint") and item.get("geometry_constraint", {}).get("status") != "self_closure"
    ]
    if geometric_constraints:
        satisfied = 0
        for constraint in geometric_constraints:
            if constraint.get("status") == "satisfied" and _float_or_default(constraint.get("gap_after"), 1.0) <= 1e-4:
                satisfied += 1
        score = 35.0 + 60.0 * (satisfied / len(geometric_constraints))
        if any(float(item.get("tangent_shift", 0.0) or 0.0) > 0.35 for item in geometric_constraints):
            score -= 8.0
        return max(0.0, min(score, 100.0))
    bound = sum(1 for item in connectors if item.get("status") == "bound_to_primitives")
    score = 45.0 + 45.0 * (bound / len(connectors))
    if any(not item.get("from_attach_point") or not item.get("to_attach_point") for item in connectors):
        score -= 15.0
    return max(0.0, min(score, 100.0))


def _standard_unfold_score(primitive_graph: dict[str, Any] | None) -> float:
    nodes = (primitive_graph or {}).get("nodes", [])
    if not nodes:
        return 55.0
    registry = primitive_registry()
    valid = 0
    for node in nodes:
        primitive = str(node.get("primitive", ""))
        template = node.get("parameters", {}).get("unfold_template") or registry.get(primitive, {}).get("unfold_strategy")
        if template:
            valid += 1
    return round(100.0 * valid / len(nodes), 1)


def _float_or_default(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
