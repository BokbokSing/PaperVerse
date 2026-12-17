from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TARGET_FACES = {
    "body": 1800,
    "shell": 1600,
    "face_panel": 500,
    "eye": 160,
    "pupil": 80,
    "mouth": 80,
    "arm": 220,
    "leg": 220,
    "handle": 180,
    "top_detail": 180,
    "surface_detail": 220,
}


def run_part_aware_remesh(
    input_mesh: Path | str,
    part_segments: Path | str | dict[str, Any],
    semantic_parts: Path | str | dict[str, Any],
    completeness_gate: Path | str | dict[str, Any],
    canonical_frame: Path | str | dict[str, Any],
    *,
    output_dir: Path | str,
    report_path: Path | str,
) -> dict[str, Any]:
    import trimesh

    input_mesh = Path(input_mesh)
    output_dir = Path(output_dir)
    report_path = Path(report_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    segments = _load_json(part_segments)
    semantics = _load_json(semantic_parts)
    completeness = _load_json(completeness_gate)
    frame = _load_json(canonical_frame)
    loaded = trimesh.load(input_mesh, force="mesh", process=False)
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    mesh_center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    segment_by_id = {str(item.get("part_id")): item for item in segments.get("parts", [])}
    outputs = []
    meshes = []
    remesh_failures = []
    for semantic in semantics.get("parts", []):
        confidence = float(semantic.get("semantic_confidence", 0.0))
        role = str(semantic.get("semantic_label", "unknown"))
        if role == "unknown" or confidence < 0.65:
            continue
        segment = segment_by_id.get(str(semantic.get("part_id")))
        if not segment:
            remesh_failures.append(f"missing_face_set:{semantic.get('part_id')}")
            continue
        face_ids = np.asarray(segment.get("face_ids", []), dtype=np.int64)
        face_ids = face_ids[(face_ids >= 0) & (face_ids < len(faces))]
        if not len(face_ids):
            remesh_failures.append(f"empty_face_set:{semantic.get('part_id')}")
            continue
        source_part = trimesh.Trimesh(vertices=vertices, faces=faces[face_ids], process=True)
        target = min(len(source_part.faces), TARGET_FACES.get(role, 240))
        try:
            if len(source_part.faces) > target:
                import fast_simplification

                simple_vertices, simple_faces = fast_simplification.simplify(
                    np.asarray(source_part.vertices, dtype=np.float64),
                    np.asarray(source_part.faces, dtype=np.int32),
                    target_count=max(4, target),
                )
                remeshed = trimesh.Trimesh(vertices=simple_vertices, faces=simple_faces, process=True)
            else:
                remeshed = source_part.copy()
        except Exception as exc:
            remesh_failures.append(f"quadric_remesh_failed:{semantic.get('part_id')}:{type(exc).__name__}")
            continue
        part_path = output_dir / f"{role}_{semantic.get('part_id')}.glb"
        remeshed.export(part_path)
        meshes.append(remeshed)
        outputs.append({
            "part_id": semantic.get("part_id"),
            "semantic_role": role,
            "semantic_confidence": confidence,
            "source_face_count": len(face_ids),
            "remeshed_face_count": len(remeshed.faces),
            "source_face_id_range": [int(face_ids.min()), int(face_ids.max())],
            "source_face_provenance": "part_segments_face_ids",
            "mesh": _display_path(part_path),
        })

    reconstructed = []
    reconstruction_failures = []
    cameras = {str(item.get("view")): item for item in frame.get("views", [])}
    for plan in completeness.get("missing_part_reconstruction_plan", []):
        if not plan.get("evidence_ready"):
            reconstruction_failures.append(f"missing_part_evidence_insufficient:{plan.get('role')}")
            continue
        estimate = estimate_part_box_from_views(plan.get("source_bboxes", []), cameras, mesh_center=mesh_center)
        if estimate is None:
            reconstruction_failures.append(f"missing_part_triangulation_failed:{plan.get('role')}")
            continue
        role = str(plan.get("role"))
        primitive = _primitive_for_missing_role(role, estimate)
        part_path = output_dir / f"reconstructed_{role}.glb"
        primitive.export(part_path)
        meshes.append(primitive)
        reconstructed.append({
            "semantic_role": role,
            "strategy": "independent_evidence_backed_part_mesh",
            "source_bboxes": plan.get("source_bboxes", []),
            "estimated_center": estimate["center"],
            "estimated_extents": estimate["extents"],
            "mesh": _display_path(part_path),
            "deformation_used": False,
        })

    combined_path = output_dir / "part_aware_remesh_combined.glb"
    if meshes:
        combined = trimesh.util.concatenate(meshes)
        combined.export(combined_path)
    segmentation_complete = bool(completeness.get("claims", {}).get("can_claim_required_semantic_segmentation_complete", False))
    reconstruction_required = len(completeness.get("missing_part_reconstruction_plan", []))
    reconstruction_complete = reconstruction_required == len(reconstructed) and not reconstruction_failures
    remesh_complete = bool(outputs and not remesh_failures)
    abstract_ready = bool(segmentation_complete and reconstruction_complete and remesh_complete)
    failures = [*remesh_failures, *reconstruction_failures]
    if not segmentation_complete:
        failures.append("required_semantic_segmentation_incomplete")
    if not abstract_ready:
        failures.append("part_aware_remesh_not_abstractmesh_ready")
    report = {
        "schema_version": "v1.8",
        "stage": "part_aware_remesh",
        "algorithm": "semantic_face_set_quadric_remesh_plus_evidence_backed_missing_part_primitives_v1",
        "status": "passed" if abstract_ready else "diagnostic_only",
        "input_mesh": _display_path(input_mesh),
        "canonical_frame_id": frame.get("selected_frame_id", ""),
        "parts": outputs,
        "reconstructed_missing_parts": reconstructed,
        "metrics": {
            "trusted_remeshed_part_count": len(outputs),
            "reconstructed_missing_part_count": len(reconstructed),
            "input_face_count": len(faces),
            "output_face_count": int(sum(len(mesh.faces) for mesh in meshes)),
        },
        "claims": {
            "can_claim_real_quadric_part_remesh": remesh_complete,
            "can_claim_missing_parts_reconstructed_from_multiview_evidence": reconstruction_complete and reconstruction_required > 0,
            "can_claim_required_part_aware_remesh_complete": abstract_ready,
            "can_claim_product_abstract_mesh": False,
        },
        "hard_failures": list(dict.fromkeys(failures)),
        "outputs": {"combined_mesh": _display_path(combined_path) if combined_path.exists() else ""},
        "claim_boundary": (
            "This stage creates a real lower-face semantic remesh and separately reconstructed evidence-backed parts. "
            "It is not a product AbstractMesh until connector, pattern, unfold, and manufacturing gates also pass."
        ),
    }
    _write_json(report_path, report)
    return report


def estimate_part_box_from_views(
    source_bboxes: list[dict[str, Any]],
    cameras: dict[str, dict[str, Any]],
    *,
    mesh_center: np.ndarray,
) -> dict[str, Any] | None:
    equations = []
    targets = []
    size_samples = []
    for item in source_bboxes:
        if float(item.get("confidence", 0.0)) < 0.65:
            continue
        view = str(item.get("view", ""))
        camera = cameras.get(view)
        bbox = item.get("bbox_normalized", [])
        if camera is None or len(bbox) != 4:
            continue
        u = (float(bbox[0]) + float(bbox[2])) * 0.5
        v = (float(bbox[1]) + float(bbox[3])) * 0.5
        projection = camera.get("normalized_projection", {})
        u_scale = float(projection.get("u_scale", 0.0))
        v_scale = float(projection.get("v_scale", 0.0))
        if abs(u_scale) < 1e-10 or abs(v_scale) < 1e-10:
            continue
        right = np.asarray(camera["right_axis"], dtype=np.float64)
        up = np.asarray(camera["up_axis"], dtype=np.float64)
        equations.extend((right, -up))
        targets.extend(((u - float(projection.get("u_offset", 0.5))) / u_scale, (v - float(projection.get("v_offset", 0.5))) / v_scale))
        size_samples.append((
            abs(float(bbox[2]) - float(bbox[0])) / abs(u_scale),
            abs(float(bbox[3]) - float(bbox[1])) / abs(v_scale),
        ))
    if len(size_samples) < 2:
        return None
    relative, *_ = np.linalg.lstsq(np.asarray(equations), np.asarray(targets), rcond=None)
    widths = [item[0] for item in size_samples]
    heights = [item[1] for item in size_samples]
    width = max(float(np.median(widths)), 1e-3)
    height = max(float(np.median(heights)), 1e-3)
    depth = max(float(np.percentile(widths, 35)), width * 0.35, 1e-3)
    return {
        "center": (np.asarray(mesh_center) + relative).tolist(),
        "extents": [width, depth, height],
    }


def _primitive_for_missing_role(role: str, estimate: dict[str, Any]):
    import trimesh

    center = np.asarray(estimate["center"], dtype=np.float64)
    extents = np.asarray(estimate["extents"], dtype=np.float64)
    if role in {"handle", "top_detail"}:
        mesh = trimesh.creation.box(extents=extents)
    elif role in {"eye", "pupil"}:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=max(float(extents.max()) * 0.5, 1e-3))
        mesh.apply_scale(extents / max(float(mesh.extents.max()), 1e-8))
    elif role in {"arm", "leg"}:
        radius = max(float(min(extents[0], extents[1])) * 0.5, 1e-3)
        mesh = trimesh.creation.capsule(radius=radius, height=max(float(extents[2] - 2 * radius), radius), count=[8, 8])
    else:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        mesh.apply_scale(extents / np.maximum(mesh.extents, 1e-8))
    mesh.apply_translation(center - mesh.centroid)
    return mesh


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
