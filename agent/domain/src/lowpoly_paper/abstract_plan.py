from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .assembly_constraints import apply_assembly_constraints
from .mesh import Mesh
from .primitive_fit import write_primitive_graph


class AbstractPlanError(ValueError):
    pass


def write_abstract_plan(
    source_mesh: Path,
    part_segments_path: Path,
    output_dir: Path,
    *,
    complexity_budget: int = 12,
) -> dict[str, Any]:
    """Build a geometry-backed primitive plan without category or sample recipes."""

    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    mesh, coordinate_normalization = _load_mesh(source_mesh)
    part_segments = _read_part_segments(part_segments_path, len(mesh.faces))
    semantic_parts, evidence = _measure_semantic_parts(mesh, part_segments)
    measured_parts = list(semantic_parts.get("parts") or [])
    if len(measured_parts) > complexity_budget:
        selected_ids = {
            item["id"]
            for item in sorted(
                measured_parts,
                key=lambda item: (-int(item.get("source_face_count") or 0), str(item.get("id") or "")),
            )[:complexity_budget]
        }
        semantic_parts["parts"] = [item for item in measured_parts if item.get("id") in selected_ids]
    retained_parts = list(semantic_parts.get("parts") or [])
    evidence["complexity_budget"] = complexity_budget
    evidence["measured_part_count_before_budget"] = len(measured_parts)
    evidence["retained_part_count"] = len(retained_parts)
    evidence["dropped_part_ids"] = [
        str(item.get("id") or "") for item in measured_parts if item not in retained_parts
    ]
    evidence["measured_part_count"] = len(retained_parts)
    retained_known = sum(
        1 for item in retained_parts if str(item.get("label") or "").lower() not in {"", "unknown", "part"}
    )
    evidence["known_semantic_part_count"] = retained_known
    evidence["can_claim_part_aware_abstraction"] = bool(
        evidence.get("can_claim_part_aware_abstraction") and len(retained_parts) >= 2
    )
    evidence["can_claim_semantic_abstraction"] = bool(
        evidence["can_claim_part_aware_abstraction"]
        and retained_known == len(retained_parts)
        and retained_parts
    )
    recipe = _build_recipe(source_mesh, semantic_parts, evidence)

    _write_json(reports_dir / "recipe.json", recipe)
    _write_json(reports_dir / "semantic_parts.json", semantic_parts)

    primitive_graph = write_primitive_graph(_to_mesh(mesh), semantic_parts, reports_dir)
    primitive_graph["part_segmentation_evidence"] = evidence
    primitive_graph["source_mesh"] = str(source_mesh)
    primitive_graph["coordinate_normalization"] = coordinate_normalization
    _write_json(reports_dir / "primitive_graph.json", primitive_graph)
    assembled_graph = apply_assembly_constraints(recipe, primitive_graph, reports_dir)

    diagnostic = not evidence["can_claim_part_aware_abstraction"]
    report = {
        "schema_version": "1.0",
        "stage": "abstract_plan",
        "status": "succeeded_diagnostic" if diagnostic else "succeeded",
        "algorithm": "measured-face-set-primitive-planner-v1",
        "source_mesh": str(source_mesh),
        "coordinate_normalization": coordinate_normalization,
        "part_segments": str(part_segments_path),
        "primitive_count": len(assembled_graph.get("nodes", [])),
        "parameters": {"complexity_budget": complexity_budget},
        "part_segmentation_evidence": evidence,
        "mesh_to_abstract_evidence": assembled_graph.get("mesh_to_abstract_evidence", {}),
        "artifact_output_written": True,
        "product_output_written": False,
        "fabrication_ready": False,
        "claim_level": "diagnostic" if diagnostic else "development",
        "note": (
            "Every primitive parameter is measured from source-mesh face sets. Unknown semantics and "
            "failed part-segmentation quality remain explicit and do not become category recipes."
        ),
    }
    _write_json(reports_dir / "abstract_plan_report.json", report)
    return report


def _load_mesh(path: Path) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise AbstractPlanError(f"source mesh is missing or empty: {path}")
    loaded = trimesh.load(path, force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh):
        raise AbstractPlanError(f"source mesh could not be reduced to one triangle mesh: {path}")
    if len(loaded.vertices) == 0 or len(loaded.faces) == 0:
        raise AbstractPlanError(f"source mesh has no usable geometry: {path}")
    if path.suffix.lower() in {".glb", ".gltf"}:
        # glTF defines +Y as up. The papercraft primitive and assembly kernels
        # use +Z as up. Rotate a derived copy while preserving face ordering so
        # upstream P3-SAM face IDs remain valid.
        loaded = loaded.copy()
        vertices = np.asarray(loaded.vertices, dtype=np.float64).copy()
        loaded.vertices = np.column_stack((vertices[:, 0], -vertices[:, 2], vertices[:, 1]))
        normalization = {
            "status": "normalized",
            "source_coordinate_system": "gltf_y_up",
            "internal_coordinate_system": "z_up",
            "vertex_transform": ["x", "-z", "y"],
            "face_ids_preserved": True,
        }
    else:
        normalization = {
            "status": "unchanged",
            "source_coordinate_system": "z_up_assumed",
            "internal_coordinate_system": "z_up",
            "vertex_transform": ["x", "y", "z"],
            "face_ids_preserved": True,
        }
    return loaded, normalization


def _read_part_segments(path: Path, source_face_count: int) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise AbstractPlanError(f"part segments are missing or empty: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("parts"), list):
        raise AbstractPlanError("part_segments.json must contain a parts array")
    declared_faces = payload.get("face_count")
    if declared_faces is not None and int(declared_faces) != source_face_count:
        raise AbstractPlanError(
            f"part segment/source mesh face-count mismatch: {declared_faces} != {source_face_count}"
        )
    for part in payload["parts"]:
        if not isinstance(part, dict) or not isinstance(part.get("face_ids"), list):
            raise AbstractPlanError("every part segment must contain a face_ids array")
        invalid = [face_id for face_id in part["face_ids"] if not isinstance(face_id, int) or face_id < 0 or face_id >= source_face_count]
        if invalid:
            raise AbstractPlanError(f"part segment contains invalid source face IDs: {invalid[:5]}")
    return payload


def _measure_semantic_parts(
    mesh: trimesh.Trimesh,
    part_segments: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    quality = part_segments.get("quality") if isinstance(part_segments.get("quality"), dict) else {}
    source_parts = [part for part in part_segments["parts"] if part.get("face_ids")]
    used_full_mesh_fallback = not source_parts
    if used_full_mesh_fallback:
        source_parts = [
            {
                "part_id": "whole_mesh_diagnostic",
                "semantic_label": "unknown",
                "face_ids": list(range(len(mesh.faces))),
                "face_count": len(mesh.faces),
                "confidence": None,
                "source_face_provenance": "empty_part_segments_whole_mesh_diagnostic",
            }
        ]

    quality_passed = bool(quality.get("can_claim_part_aware_mesh_segments")) and not used_full_mesh_fallback
    semantic_passed = bool(quality.get("can_claim_semantic_part_segments"))
    measured_parts: list[dict[str, Any]] = []
    for index, part in enumerate(source_parts):
        face_ids = sorted(set(int(face_id) for face_id in part["face_ids"]))
        face_vertices = np.unique(np.asarray(mesh.faces, dtype=np.int64)[face_ids].reshape(-1))
        vertices = np.asarray(mesh.vertices, dtype=np.float64)[face_vertices]
        lo = vertices.min(axis=0)
        hi = vertices.max(axis=0)
        dims = np.maximum(hi - lo, 1e-6)
        center = (lo + hi) / 2.0
        label = str(part.get("semantic_label") or "unknown").strip() or "unknown"
        primitive, representation, classifier = _classify_primitive(dims, label)
        fit_overrides: dict[str, Any] = {}
        if primitive == "oval_polyhedron" and representation == "3d_volume":
            radial_profile = _measure_radial_profile(vertices, lo, hi)
            if radial_profile:
                fit_overrides["radial_profile"] = radial_profile
                fit_overrides["profile_source"] = "source_mesh_face_set_vertical_bands_v1"
        confidence = part.get("confidence")
        if not isinstance(confidence, (int, float)):
            confidence = 0.82 if quality_passed else 0.45
        measured_parts.append(
            {
                "id": f"part_{index:03d}",
                "label": label,
                "primitive": primitive,
                "representation": representation,
                "segment_id": f"partseg_{index:03d}",
                "source_segment_id": str(part.get("part_id") or f"segment_{index:03d}"),
                "segment_bbox": {
                    "min": _round_vector(lo),
                    "max": _round_vector(hi),
                    "center": _round_vector(center),
                    "dimensions": _round_vector(dims),
                },
                "source_face_count": len(face_ids),
                "confidence": round(float(confidence), 3),
                "segment_quality": {
                    "status": str(quality.get("status") or "unknown"),
                    "part_count": int(quality.get("part_count") or len(source_parts)),
                    "can_claim_part_aware_mesh_segments": quality_passed,
                    "can_claim_semantic_part_segments": semantic_passed,
                    "whole_mesh_fallback": used_full_mesh_fallback,
                },
                "geometry_classifier": classifier,
                "fit_overrides": fit_overrides,
            }
        )

    known_semantics = sum(1 for part in measured_parts if part["label"].lower() not in {"", "unknown", "part"})
    can_claim = quality_passed and len(measured_parts) >= 2
    evidence = {
        "status": "passed" if can_claim else "diagnostic",
        "source_algorithm": str(part_segments.get("algorithm") or "unknown"),
        "source_quality_status": str(quality.get("status") or "unknown"),
        "source_face_count": len(mesh.faces),
        "measured_part_count": len(measured_parts),
        "known_semantic_part_count": known_semantics,
        "used_whole_mesh_fallback": used_full_mesh_fallback,
        "can_claim_part_aware_abstraction": can_claim,
        "can_claim_semantic_abstraction": can_claim and semantic_passed and known_semantics == len(measured_parts),
        "hard_failures": [
            reason
            for condition, reason in (
                (not quality_passed, "part_segmentation_quality_not_passed"),
                (len(measured_parts) < 2, "part_segmentation_degenerated_to_single_part"),
                (known_semantics < len(measured_parts), "semantic_part_labels_incomplete"),
                (used_full_mesh_fallback, "part_segments_empty_whole_mesh_used_diagnostically"),
            )
            if condition
        ],
    }
    semantic_parts = {
        "schema_version": "1.0",
        "stage": "semantic_parts",
        "algorithm": "face-set-measurement-with-explicit-unknown-semantics-v1",
        "status": "succeeded" if can_claim else "succeeded_diagnostic",
        "parts": measured_parts,
        "evidence": evidence,
    }
    return semantic_parts, evidence


def _measure_radial_profile(
    vertices: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> list[dict[str, float]]:
    """Measure a category-independent faceted silhouette profile along +Z."""

    if len(vertices) < 12:
        return []
    dims = np.maximum(hi - lo, 1e-9)
    center = (lo + hi) / 2.0
    half = dims / 2.0
    normalized_z = (vertices[:, 2] - center[2]) / half[2]
    levels = np.linspace(-1.0, 1.0, 9)
    profile: list[dict[str, float]] = []
    for index, level in enumerate(levels):
        if index in {0, len(levels) - 1}:
            profile.append({"z": round(float(level), 4), "rx": 0.0, "ry": 0.0, "x_offset": 0.0, "y_offset": 0.0})
            continue
        distance = np.abs(normalized_z - level)
        selected = vertices[distance <= 0.16]
        if len(selected) < 4:
            selected = vertices[np.argsort(distance)[: min(12, len(vertices))]]
        local_x = float(np.median(selected[:, 0]))
        local_y = float(np.median(selected[:, 1]))
        rx = float(np.percentile(np.abs(selected[:, 0] - local_x), 95) / half[0])
        ry = float(np.percentile(np.abs(selected[:, 1] - local_y), 95) / half[1])
        profile.append(
            {
                "z": round(float(level), 4),
                "rx": round(float(np.clip(rx, 0.06, 1.0)), 4),
                "ry": round(float(np.clip(ry, 0.06, 1.0)), 4),
                "x_offset": round(float(np.clip((local_x - center[0]) / half[0], -0.5, 0.5)), 4),
                "y_offset": round(float(np.clip((local_y - center[1]) / half[1], -0.5, 0.5)), 4),
            }
        )
    return profile


def _classify_primitive(dimensions: np.ndarray, label: str) -> tuple[str, str, dict[str, Any]]:
    dims = np.asarray(dimensions, dtype=np.float64)
    ordered = np.sort(dims)
    shortest, middle, longest = (float(value) for value in ordered)
    flatness = shortest / max(longest, 1e-9)
    elongation = longest / max(middle, 1e-9)
    z_elongation = float(dims[2] / max(dims[0], dims[1], 1e-9))
    radial_similarity = float(min(dims[0], dims[1]) / max(dims[0], dims[1], 1e-9))
    normalized_label = label.lower()

    if flatness <= 0.1:
        primitive = "leaf_plate" if any(token in normalized_label for token in ("leaf", "ear", "wing", "fin")) else "flat_applique"
        representation = "2d_insert"
        reason = "one measured axis is thin relative to the dominant extent"
    elif z_elongation >= 1.55 and radial_similarity >= 0.45:
        primitive = "cylinder"
        representation = "3d_volume"
        reason = "z is the dominant axis and the measured x/y radii are similar"
    elif elongation <= 1.35:
        primitive = "oval_polyhedron"
        representation = "3d_volume"
        reason = "the measured face set is compact in all three axes"
    else:
        primitive = "oval_polyhedron"
        representation = "3d_volume"
        reason = "an anisotropic volume is retained as an axis-scaled faceted oval"
    return primitive, representation, {
        "method": "axis-ratio-geometry-only-v1",
        "flatness": round(flatness, 6),
        "elongation": round(elongation, 6),
        "z_elongation": round(z_elongation, 6),
        "radial_similarity": round(radial_similarity, 6),
        "reason": reason,
    }


def _build_recipe(source_mesh: Path, semantic_parts: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    parts = semantic_parts["parts"]
    if not parts:
        raise AbstractPlanError("no measured parts are available for primitive planning")
    root = max(parts, key=lambda part: int(part.get("source_face_count", 0)))
    connectors: list[dict[str, Any]] = []
    for index, part in enumerate(parts, 1):
        connectors.append(
            {
                "id": f"closure_{index:03d}",
                "type": "wrap_seam",
                "from_part": part["id"],
                "to_part": part["id"],
                "order": len(connectors) + 1,
            }
        )
        if part["id"] != root["id"]:
            connectors.append(
                {
                    "id": f"attach_{index:03d}",
                    "type": "glue_tab",
                    "from_part": part["id"],
                    "to_part": root["id"],
                    "order": len(connectors) + 1,
                }
            )
    return {
        "schema_version": "1.0",
        "id": f"measured_face_sets_{source_mesh.stem}",
        "category": "geometry_measured_unknown_object",
        "algorithm": "generic-measured-face-set-recipe-v1",
        "source_mesh": str(source_mesh),
        "parts": [
            {
                "id": part["id"],
                "label": part["label"],
                "primitive": part["primitive"],
                "representation": part["representation"],
            }
            for part in parts
        ],
        "connectors": connectors,
        "manual_order": [root["id"]] + [part["id"] for part in parts if part["id"] != root["id"]],
        "cut_policy": {"protect": [], "prefer": ["least_visible_boundary"]},
        "quality": {
            "status": evidence["status"],
            "claim_level": "development" if evidence["can_claim_part_aware_abstraction"] else "diagnostic",
            "hard_failures": evidence["hard_failures"],
        },
    }


def _to_mesh(mesh: trimesh.Trimesh) -> Mesh:
    vertices = [tuple(float(value) for value in vertex[:3]) for vertex in np.asarray(mesh.vertices)]
    faces = [tuple(int(value) for value in face[:3]) for face in np.asarray(mesh.faces)]
    return Mesh(vertices=vertices, faces=faces)


def _round_vector(values: Any) -> list[float]:
    return [round(float(value), 6) for value in values]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
