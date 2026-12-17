from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .mesh import write_obj
from .primitive_generators import build_primitive_mesh, combine_meshes
from .registries import primitive_registry


class AbstractMeshEvidenceError(RuntimeError):
    pass


def write_abstract_mesh(processed_obj: Path, output_obj: Path, reports_dir: Path, primitive_graph: dict[str, Any]) -> dict[str, Any]:
    output_obj.parent.mkdir(parents=True, exist_ok=True)
    nodes = primitive_graph.get("nodes", [])
    mesh_evidence = primitive_graph.get("mesh_to_abstract_evidence", {})
    pattern_evidence = primitive_graph.get("pattern_to_primitive_evidence", {})
    unfold_compatibility = _unfold_compatibility(nodes)
    assembly_compatibility = _assembly_compatibility(primitive_graph, nodes)
    product_backed = _can_publish_product_abstract_mesh(
        mesh_evidence,
        nodes,
        unfold_compatibility,
        assembly_compatibility,
        pattern_evidence=pattern_evidence,
    )
    if not nodes:
        report = _write_weak_evidence_failure(
            processed_obj,
            output_obj,
            reports_dir,
            nodes,
            mesh_evidence,
            unfold_compatibility,
            assembly_compatibility,
            pattern_evidence=pattern_evidence,
            artifact_output_written=False,
        )
        raise AbstractMeshEvidenceError(report["error"])

    meshes = [build_primitive_mesh(node) for node in nodes]
    abstract_mesh = combine_meshes(meshes)
    write_obj(abstract_mesh, output_obj)
    validation = abstract_mesh.validation_report()
    if not product_backed:
        return _write_weak_evidence_failure(
            processed_obj,
            output_obj,
            reports_dir,
            nodes,
            mesh_evidence,
            unfold_compatibility,
            assembly_compatibility,
            pattern_evidence=pattern_evidence,
            artifact_output_written=True,
            validation=validation,
        )

    source_is_mesh = processed_obj.suffix.lower() in {".obj", ".glb", ".gltf", ".stl", ".ply"}
    report = {
        "stage": "abstract_mesh",
        "status": "succeeded_with_pattern_volume_prior" if _is_pattern_backed(pattern_evidence) else "succeeded_with_fixed_primitives",
        "abstract_mesh": "model/abstract_mesh.obj",
        "source_mesh": str(processed_obj) if source_is_mesh else "",
        "source_evidence": "" if source_is_mesh else str(processed_obj),
        "algorithm": (
            "pattern-volume-prior-fixed-primitive-generator-v1"
            if _is_pattern_backed(pattern_evidence)
            else "mesh-evidence-gated-fixed-primitive-generator-v1"
        ),
        "note": (
            "AbstractMesh is generated from primitive_graph nodes and no longer copies processed.obj. "
            "Pattern volume prior outputs are manufacturable pattern templates and do not claim true source mesh abstraction."
        ),
        "primitive_count": len(nodes),
        "mesh_to_abstract_evidence": mesh_evidence,
        "pattern_to_primitive_evidence": pattern_evidence,
        "does_not_claim_true_mesh_abstraction": bool(_is_pattern_backed(pattern_evidence)),
        "standard_unfold_compatibility": unfold_compatibility,
        "assembly_compatibility": assembly_compatibility,
        "mesh": validation,
        "manufacturable": validation["non_manifold_edges"] == 0 and validation["degenerate_faces"] == 0,
        "artifact_output_written": True,
        "product_output_written": True,
        "fabrication_ready": True,
    }
    (reports_dir / "representation_plan.json").write_text(json.dumps({"nodes": nodes, "generator": report}, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "abstract_mesh_quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _can_publish_product_abstract_mesh(
    mesh_evidence: dict[str, Any],
    nodes: list[dict[str, Any]],
    unfold_compatibility: dict[str, Any],
    assembly_compatibility: dict[str, Any],
    *,
    pattern_evidence: dict[str, Any] | None = None,
) -> bool:
    if not nodes:
        return False
    if _is_pattern_backed(pattern_evidence or {}):
        return bool(unfold_compatibility.get("can_claim_standard_unfold")) and bool(assembly_compatibility.get("can_claim_connector_geometry"))
    if not mesh_evidence:
        return False
    return (
        bool(mesh_evidence.get("can_claim_true_3d_abstraction"))
        and bool(unfold_compatibility.get("can_claim_standard_unfold"))
        and bool(assembly_compatibility.get("can_claim_connector_geometry"))
    )


def _is_pattern_backed(pattern_evidence: dict[str, Any]) -> bool:
    return bool(pattern_evidence.get("can_claim_pattern_manufacturing_baseline"))


def _unfold_compatibility(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    registry = primitive_registry()
    node_reports = []
    missing = []
    for node in nodes:
        primitive_id = str(node.get("primitive", ""))
        primitive = registry.get(primitive_id, {})
        unfold_strategy = primitive.get("unfold_strategy", "")
        ok = bool(unfold_strategy)
        if not ok:
            missing.append(str(node.get("id") or node.get("part_id") or primitive_id))
        node_reports.append({
            "node_id": node.get("id", node.get("part_id", "")),
            "part_id": node.get("part_id", ""),
            "primitive": primitive_id,
            "unfold_strategy": unfold_strategy,
            "standard_template_available": ok,
        })
    return {
        "stage": "abstract_mesh",
        "can_claim_standard_unfold": bool(nodes) and not missing,
        "missing_standard_unfold_nodes": missing,
        "nodes": node_reports,
        "meaning": "Generated AbstractMesh must map every primitive to a standard cut/unfold template before product output can be claimed.",
    }


def _assembly_compatibility(primitive_graph: dict[str, Any], nodes: list[dict[str, Any]]) -> dict[str, Any]:
    assembly = primitive_graph.get("assembly", {})
    node_reports = []
    failures = []
    for node in nodes:
        constraints = node.get("parameters", {}).get("assembly_constraints", {})
        invalid = [
            connector_id
            for connector_id, constraint in constraints.items()
            if constraint.get("status") not in {"satisfied", "self_closure"}
            or float(constraint.get("gap_after", 0.0) or 0.0) > 1e-4
        ]
        if invalid:
            failures.extend(invalid)
        node_reports.append({
            "part_id": node.get("part_id", ""),
            "primitive": node.get("primitive", ""),
            "constraint_count": len(constraints),
            "invalid_constraints": invalid,
        })
    missing_assembly = not assembly or assembly.get("status") != "succeeded"
    return {
        "stage": "abstract_mesh",
        "assembly_status": assembly.get("status", ""),
        "can_claim_connector_geometry": bool(nodes) and not missing_assembly and not failures,
        "missing_assembly_solver": missing_assembly,
        "invalid_connector_constraints": failures,
        "nodes": node_reports,
        "meaning": "Generated AbstractMesh must use primitive_graph_assembled.json and satisfied connector constraints, not raw primitive placement.",
    }


def _write_weak_evidence_failure(
    processed_obj: Path,
    output_obj: Path,
    reports_dir: Path,
    nodes: list[dict[str, Any]],
    mesh_evidence: dict[str, Any],
    unfold_compatibility: dict[str, Any],
    assembly_compatibility: dict[str, Any],
    *,
    pattern_evidence: dict[str, Any] | None = None,
    artifact_output_written: bool,
    validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hard_failures = []
    if not _is_pattern_backed(pattern_evidence or {}) and not mesh_evidence.get("can_claim_true_3d_abstraction"):
        hard_failures.append("mesh_to_abstract_evidence_insufficient")
    if not unfold_compatibility.get("can_claim_standard_unfold"):
        hard_failures.append("standard_unfold_template_missing")
    if not assembly_compatibility.get("can_claim_connector_geometry"):
        hard_failures.append("connector_geometry_invalid")
    if not hard_failures:
        hard_failures.append("abstract_mesh_product_gate_failed")
    optimization_plan = [
        {
            "stage": "mesh_segments",
            "action": "run_real_part_segmentation_before_abstract_mesh",
            "reason": "primitive parameters are not backed by enough unique image-to-3D mesh segments",
        },
        {
            "stage": "semantic_parts",
            "action": "replace_recipe_or_source2d_layout_with_measured_part_evidence",
            "reason": "recipe/source anchors may be useful for debugging but cannot publish product AbstractMesh",
        },
    ]
    if "standard_unfold_template_missing" in hard_failures:
        optimization_plan.append({
            "stage": "abstract_mesh",
            "action": "map_every_primitive_to_standard_cut_unfold_template",
            "reason": "generated AbstractMesh must be manufacturable by known papercraft nets/pattern families",
        })
    if "connector_geometry_invalid" in hard_failures:
        optimization_plan.append({
            "stage": "connector_plan",
            "action": "run_assembly_constraint_solver_before_abstract_mesh",
            "reason": "generated AbstractMesh must satisfy contact, slot, layer, or closure constraints before product output",
        })
    source_is_mesh = processed_obj.suffix.lower() in {".obj", ".glb", ".gltf", ".stl", ".ply"}
    report = {
        "stage": "abstract_mesh",
        "status": "succeeded_diagnostic" if artifact_output_written else "failed_invalid_primitive_graph",
        "abstract_mesh": "model/abstract_mesh.obj" if artifact_output_written else "",
        "source_mesh": str(processed_obj) if source_is_mesh else "",
        "source_evidence": "" if source_is_mesh else str(processed_obj),
        "algorithm": "mesh-evidence-gated-fixed-primitive-generator-v1",
        "error": (
            "primitive graph contains no nodes; no AbstractMesh can be generated"
            if not artifact_output_written
            else "quality evidence is insufficient for a fabrication-ready AbstractMesh claim"
        ),
        "note": (
            "A structurally valid primitive graph still emits an inspectable diagnostic OBJ so downstream cut, unfold, "
            "manual, and review stages can run. The failed evidence remains explicit and cannot be promoted to a product claim."
        ),
        "primitive_count": len(nodes),
        "mesh_to_abstract_evidence": mesh_evidence,
        "standard_unfold_compatibility": unfold_compatibility,
        "assembly_compatibility": assembly_compatibility,
        "mesh": validation or {},
        "manufacturable": bool(
            artifact_output_written
            and validation
            and validation.get("non_manifold_edges") == 0
            and validation.get("degenerate_faces") == 0
        ),
        "artifact_output_written": artifact_output_written,
        "product_output_written": False,
        "fabrication_ready": False,
        "blocked_output": "" if artifact_output_written else output_obj.name,
        "hard_failures": hard_failures,
        "optimization_plan": optimization_plan,
    }
    quality_stub = {
        "score": 0.0,
        "manufacturing_score": None,
        "source_fidelity_score": None,
        "semantic_part_score": None,
        "recognizability_score": None,
        "connector_geometry_score": None,
        "target": 70,
        "passes_70_target": False,
        "hard_failures": hard_failures,
        "product_readiness": {
            "available": True,
            "score": 0.0,
            "mesh_to_abstract_evidence": mesh_evidence,
            "standard_unfold_compatibility": unfold_compatibility,
            "assembly_compatibility": assembly_compatibility,
            "optimization_plan": optimization_plan,
        },
        "meaning": (
            "A diagnostic AbstractMesh artifact exists, but no product score is claimed because the required evidence gates failed."
            if artifact_output_written
            else "No AbstractMesh artifact exists because the primitive graph was structurally invalid."
        ),
    }
    (reports_dir / "representation_plan.json").write_text(
        json.dumps({"nodes": nodes, "generator": report}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "abstract_mesh_quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "quality_report.json").write_text(json.dumps(quality_stub, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "quality_optimization_plan.json").write_text(
        json.dumps({"optimization_plan": optimization_plan, "hard_failures": hard_failures}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report
