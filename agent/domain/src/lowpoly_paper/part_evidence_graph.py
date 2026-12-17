from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_part_evidence_graph(
    recipe: dict[str, Any] | None,
    part_segments: dict[str, Any] | None,
    semantic_parts: dict[str, Any] | None,
    primitive_graph: dict[str, Any] | None,
    reports_dir: Path,
) -> dict[str, Any]:
    recipe = recipe or {}
    part_segments = part_segments or {}
    semantic_parts = semantic_parts or {}
    primitive_graph = primitive_graph or {}

    segment_by_part = {item.get("part_id"): item for item in part_segments.get("parts", [])}
    semantic_by_part = {item.get("id"): item for item in semantic_parts.get("parts", [])}
    node_by_part = {item.get("part_id"): item for item in primitive_graph.get("nodes", [])}
    expected_part_ids = [item.get("id") for item in recipe.get("parts", []) if item.get("id")]

    nodes = []
    missing_parts = []
    weak_parts = []
    for part_id in expected_part_ids:
        segment = segment_by_part.get(part_id, {})
        semantic = semantic_by_part.get(part_id, {})
        primitive = node_by_part.get(part_id, {})
        mesh_evidence = primitive.get("mesh_evidence", {})
        assembly_constraints = primitive.get("parameters", {}).get("assembly_constraints", {})
        face_count = int(segment.get("face_count", 0) or 0)
        evidence_kind = str(mesh_evidence.get("kind") or segment.get("evidence", {}).get("kind") or "missing")
        if face_count <= 0:
            missing_parts.append(part_id)
        if not mesh_evidence.get("strong_3d_evidence"):
            weak_parts.append(part_id)
        nodes.append({
            "part_id": part_id,
            "label": semantic.get("label", part_id),
            "segment_id": segment.get("segment_id", semantic.get("segment_id", "")),
            "face_count": face_count,
            "face_ids": segment.get("face_ids", []),
            "semantic_confidence": semantic.get("confidence", 0.0),
            "primitive": primitive.get("primitive", ""),
            "fit_score": primitive.get("fit_score", 0.0),
            "primitive_parameters": {
                key: primitive.get("parameters", {}).get(key)
                for key in ("center", "axis", "width", "depth", "height", "radius", "taper", "attach_point", "unfold_template")
            },
            "evidence": {
                "kind": evidence_kind,
                "score": mesh_evidence.get("score", 0.0),
                "source_is_3d_mesh": mesh_evidence.get("source_is_3d_mesh", False),
                "strong_3d_evidence": mesh_evidence.get("strong_3d_evidence", False),
                "reason": mesh_evidence.get("reason", ""),
                "part_segment_evidence": segment.get("evidence", {}),
            },
            "assembly_constraints": assembly_constraints,
        })

    mesh_evidence = primitive_graph.get("mesh_to_abstract_evidence", {})
    part_quality = part_segments.get("quality", {})
    graph = {
        "stage": "part_evidence_graph",
        "algorithm": "part-face-primitive-assembly-evidence-graph-v1",
        "recipe_id": recipe.get("id", "unknown"),
        "nodes": nodes,
        "summary": {
            "expected_part_count": len(expected_part_ids),
            "observed_part_count": len(nodes),
            "missing_face_evidence_parts": missing_parts,
            "weak_primitive_evidence_parts": weak_parts,
            "part_segments_can_claim": bool(part_quality.get("can_claim_part_aware_mesh_segments")),
            "mesh_to_abstract_can_claim": bool(mesh_evidence.get("can_claim_true_3d_abstraction")),
            "status": "succeeded" if nodes and not missing_parts and not weak_parts else "diagnostic",
        },
        "quality_inputs": {
            "part_segments_quality": part_quality,
            "mesh_to_abstract_evidence": mesh_evidence,
            "assembly_status": primitive_graph.get("assembly", {}).get("status", ""),
        },
        "meaning": (
            "This graph is the traceable evidence chain from semantic part faces to fitted primitive "
            "and connector placement. Weak or missing nodes cannot be treated as product abstraction."
        ),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "part_evidence_graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return graph
