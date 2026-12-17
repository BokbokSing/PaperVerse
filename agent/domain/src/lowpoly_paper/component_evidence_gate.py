from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .nonoverlap_texture_bake import rasterize_camera_face_ids


ROOT = Path(__file__).resolve().parents[2]


def evaluate_component_evidence_gate(
    input_mesh: Path | str,
    *,
    camera_graph: Path | str | dict[str, Any],
    geometry_completeness: Path | str | dict[str, Any],
    semantic_part_segments: list[Path | str],
    repeatability_report: Path | str | dict[str, Any],
    report_path: Path | str,
    preview_path: Path | str,
    resolution: int = 512,
) -> dict[str, Any]:
    import trimesh

    input_mesh = Path(input_mesh)
    report_path = Path(report_path)
    preview_path = Path(preview_path)
    mesh = trimesh.load(input_mesh, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("component evidence gate requires one non-empty triangular mesh")
    graph = _load_json(camera_graph)
    completeness = _load_json(geometry_completeness)
    repeatability = _load_json(repeatability_report)
    mesh_sha256 = _sha256(input_mesh)
    semantic_payloads = [_load_json(path) for path in semantic_part_segments]
    semantic_hash_passed = all(
        payload.get("source_mesh_sha256") == mesh_sha256
        or payload.get("provenance", {}).get("source_mesh_sha256") == mesh_sha256
        for payload in semantic_payloads
    )

    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    sizes = np.bincount(np.asarray(labels, dtype=np.int64))
    ordered_labels = sorted(range(len(sizes)), key=lambda label: int(sizes[label]), reverse=True)
    main_faces = np.flatnonzero(labels == ordered_labels[0])
    main_mesh = mesh.submesh([main_faces], append=True, repair=False)
    from scipy.spatial import cKDTree

    main_tree = cKDTree(np.asarray(main_mesh.vertices, dtype=np.float64))
    mesh_diagonal = max(float(np.linalg.norm(np.asarray(mesh.extents, dtype=np.float64))), 1e-12)
    source_buffers = _source_visibility_buffers(mesh, graph, resolution=resolution)
    records = []
    unresolved = []
    internal_rejected = []
    near_surface_rejected = []
    for rank, label in enumerate(ordered_labels):
        face_ids = np.flatnonzero(labels == label)
        part = mesh.submesh([face_ids], append=True, repair=False)
        face_ratio = float(len(face_ids) / len(mesh.faces))
        visible_pixels = {
            view: int(np.count_nonzero(np.isin(buffer, face_ids)))
            for view, buffer in source_buffers.items()
        }
        semantic_votes = _semantic_votes(face_ids, semantic_payloads)
        required_role_matches = _required_role_matches(face_ids, source_buffers, completeness)
        nearest_distance, _ = main_tree.query(np.asarray(part.vertices, dtype=np.float64), k=1)
        nearest_main_surface_distance_ratio = (
            0.0 if rank == 0 else float(np.min(nearest_distance) / mesh_diagonal)
        )
        inside_ratio = 0.0
        if rank > 0 and main_mesh.is_watertight:
            try:
                inside_ratio = float(np.mean(main_mesh.contains(part.vertices)))
            except (ModuleNotFoundError, ValueError):
                inside_ratio = 0.0
        internal_artifact = bool(
            rank > 0
            and face_ratio <= 0.001
            and inside_ratio >= 0.999
            and sum(visible_pixels.values()) == 0
        )
        source_visible = bool(sum(visible_pixels.values()) > 0)
        stable_semantic_role = _stable_semantic_role(semantic_votes)
        attached_role_match = next(
            (
                item
                for item in required_role_matches
                if item["representation"] == "attached_geometry" and item["score"] >= 0.08
            ),
            None,
        )
        enclosing_volume_match = next(
            (
                item
                for item in required_role_matches
                if item["representation"] == "independent_geometry"
                and item["source_bbox_area"] >= 0.08
                and item["component_center_inside_source_bbox"]
            ),
            None,
        )
        near_surface_unrequired_fragment = bool(
            rank > 0
            and not internal_artifact
            and not stable_semantic_role
            and not attached_role_match
            and enclosing_volume_match
            and face_ratio <= 0.01
            and nearest_main_surface_distance_ratio <= 0.03
        )
        if rank == 0:
            classification = "main_composite_surface"
            resolution_state = "retained_for_semantic_partition"
        elif internal_artifact:
            classification = "contained_internal_generation_artifact"
            resolution_state = "rejected_by_geometry_containment_evidence"
            internal_rejected.append(int(label))
        elif near_surface_unrequired_fragment:
            classification = "near_surface_unrequired_generation_fragment"
            resolution_state = "rejected_by_nonrequired_near_surface_evidence"
            near_surface_rejected.append(int(label))
        elif source_visible and stable_semantic_role:
            classification = "source_visible_semantic_component"
            resolution_state = "retained_with_semantic_evidence"
        else:
            classification = "unresolved_external_component"
            resolution_state = "blocked_pending_source_or_semantic_evidence"
            unresolved.append(int(label))
        records.append({
            "rank": rank,
            "component_label": int(label),
            "face_count": int(len(face_ids)),
            "face_ratio": round(face_ratio, 8),
            "centroid": [round(float(value), 6) for value in np.asarray(part.centroid)],
            "extents": [round(float(value), 6) for value in np.asarray(part.extents)],
            "source_visible_pixels": visible_pixels,
            "source_visible": source_visible,
            "inside_main_component_vertex_ratio": round(inside_ratio, 6),
            "nearest_main_surface_distance_ratio": round(nearest_main_surface_distance_ratio, 6),
            "semantic_votes": semantic_votes,
            "required_role_matches": required_role_matches,
            "stable_semantic_role": stable_semantic_role,
            "classification": classification,
            "resolution_state": resolution_state,
        })

    repeatability_passed = bool(
        repeatability.get("claims", {}).get("can_claim_refined_semantic_repeatability", False)
    )
    complete_roles = bool(
        semantic_payloads
        and all(
            payload.get("quality", {}).get("can_claim_complete_required_part_graph", False)
            for payload in semantic_payloads
        )
    )
    all_components_resolved = not unresolved
    can_texture = bool(
        semantic_hash_passed
        and repeatability_passed
        and complete_roles
        and all_components_resolved
    )
    hard_failures = []
    if not semantic_hash_passed:
        hard_failures.append("semantic_part_segments_mesh_hash_mismatch")
    if not complete_roles:
        hard_failures.append("required_semantic_part_graph_incomplete")
    if not repeatability_passed:
        hard_failures.append("semantic_face_partition_repeatability_failed")
    if unresolved:
        hard_failures.append("unresolved_external_mesh_components")
    output = {
        "schema_version": "v1.12",
        "stage": "component_evidence_gate",
        "status": "passed" if can_texture else "failed",
        "source_mesh": _display_path(input_mesh),
        "source_mesh_sha256": mesh_sha256,
        "metrics": {
            "connected_component_count": len(records),
            "internally_rejected_component_count": len(internal_rejected),
            "near_surface_rejected_component_count": len(near_surface_rejected),
            "unresolved_external_component_count": len(unresolved),
            "semantic_seed_count": len(semantic_payloads),
        },
        "components": records,
        "internal_artifact_component_labels": internal_rejected,
        "near_surface_fragment_component_labels": near_surface_rejected,
        "unresolved_component_labels": unresolved,
        "claims": {
            "can_claim_semantic_segments_match_exact_mesh": semantic_hash_passed,
            "can_claim_required_part_graph_complete_per_seed": complete_roles,
            "can_claim_refined_semantic_repeatability": repeatability_passed,
            "can_claim_all_disconnected_components_resolved": all_components_resolved,
            "can_proceed_to_part_aware_texture": can_texture,
            "can_claim_components_were_deleted": False,
        },
        "hard_failures": hard_failures,
        "outputs": {
            "preview": _display_path(preview_path),
            "report": _display_path(report_path),
        },
        "claim_boundary": (
            "Containment can reject tiny internal generation artifacts, but external components require source-backed "
            "visibility or stable semantic evidence. This gate never edits or deletes the source mesh."
        ),
    }
    _write_component_preview(mesh, labels, records, preview_path)
    _write_json(report_path, output)
    return output


def _source_visibility_buffers(mesh: Any, graph: dict[str, Any], *, resolution: int) -> dict[str, np.ndarray]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    cameras = {
        str(item.get("view")): item
        for item in graph.get("views", [])
        if item.get("view") in {"front", "left", "back"}
        and not item.get("derived_from_canonical_frame", False)
    }
    return {
        view: rasterize_camera_face_ids(vertices, faces, camera, center=center, resolution=resolution)
        for view, camera in cameras.items()
    }


def _semantic_votes(face_ids: np.ndarray, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    component = set(np.asarray(face_ids, dtype=np.int64).tolist())
    votes = []
    for seed_index, payload in enumerate(payloads):
        best = None
        for part in payload.get("parts", []):
            role = str(part.get("semantic_role", part.get("semantic_label", "unknown")))
            if role == "body":
                continue
            part_faces = set(int(value) for value in part.get("face_ids", []))
            coverage = len(component & part_faces) / max(len(component), 1)
            if best is None or coverage > best["component_coverage"]:
                best = {
                    "seed_index": seed_index,
                    "role": role,
                    "instance_id": str(part.get("semantic_instance_id", "")),
                    "component_coverage": round(float(coverage), 6),
                }
        if best is not None:
            votes.append(best)
    return votes


def _stable_semantic_role(votes: list[dict[str, Any]]) -> str:
    strong = [item for item in votes if float(item.get("component_coverage", 0.0)) >= 0.5]
    if len(strong) < 2:
        return ""
    roles = {str(item.get("role", "")) for item in strong}
    return next(iter(roles)) if len(roles) == 1 else ""


def _required_role_matches(
    face_ids: np.ndarray,
    buffers: dict[str, np.ndarray],
    completeness: dict[str, Any],
) -> list[dict[str, Any]]:
    matches = []
    for required in completeness.get("required_parts", []):
        representation = str(required.get("manufacturing_representation", ""))
        if representation not in {"attached_geometry", "independent_geometry"}:
            continue
        best = None
        for evidence in required.get("source_bboxes", []):
            view = str(evidence.get("view", ""))
            source_bbox = evidence.get("bbox_normalized", [])
            if view not in buffers or len(source_bbox) != 4:
                continue
            component_bbox = _visible_face_bbox(buffers[view], face_ids)
            if len(component_bbox) != 4:
                continue
            center = (
                (component_bbox[0] + component_bbox[2]) * 0.5,
                (component_bbox[1] + component_bbox[3]) * 0.5,
            )
            center_inside = bool(
                source_bbox[0] <= center[0] <= source_bbox[2]
                and source_bbox[1] <= center[1] <= source_bbox[3]
            )
            iou = _bbox_iou(source_bbox, component_bbox)
            area = _bbox_area(source_bbox)
            score = max(iou, 0.12 if center_inside and area >= 0.08 else 0.0)
            candidate = {
                "role": str(required.get("role", "unknown")),
                "representation": representation,
                "view": view,
                "score": round(float(score), 6),
                "source_bbox_area": round(float(area), 6),
                "component_center_inside_source_bbox": center_inside,
                "component_bbox": component_bbox,
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate
        if best is not None:
            matches.append(best)
    return sorted(matches, key=lambda item: item["score"], reverse=True)


def _visible_face_bbox(buffer: np.ndarray, face_ids: np.ndarray) -> list[float]:
    mask = np.isin(buffer, np.asarray(face_ids, dtype=np.int64))
    ys, xs = np.where(mask)
    if not len(xs):
        return []
    height, width = buffer.shape
    return [
        float(xs.min() / width),
        float(ys.min() / height),
        float((xs.max() + 1) / width),
        float((ys.max() + 1) / height),
    ]


def _bbox_area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]) if len(bbox) == 4 else 0.0


def _bbox_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return intersection / max(_bbox_area(left) + _bbox_area(right) - intersection, 1e-12)


def _write_component_preview(mesh: Any, labels: np.ndarray, records: list[dict[str, Any]], path: Path) -> None:
    import trimesh

    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(112)
    scene = trimesh.Scene()
    for record in records:
        face_ids = np.flatnonzero(labels == int(record["component_label"]))
        geometry = mesh.submesh([face_ids], append=True, repair=False)
        if record["classification"] == "contained_internal_generation_artifact":
            color = np.array([230, 65, 65, 255], dtype=np.uint8)
        elif record["classification"] == "unresolved_external_component":
            color = np.array([245, 170, 45, 255], dtype=np.uint8)
        elif record["classification"] == "near_surface_unrequired_generation_fragment":
            color = np.array([235, 120, 35, 255], dtype=np.uint8)
        else:
            color = np.append(rng.integers(55, 215, 3, dtype=np.uint8), 255)
        geometry.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.SimpleMaterial(diffuse=color)
        )
        name = f"component_{record['rank']:02d}_{record['classification']}"
        scene.add_geometry(geometry, geom_name=name, node_name=name)
    scene.export(path)


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
