from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .camera_calibration_graph import _rasterize_silhouette, project_points


ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIEW_ORDER = ("front", "left", "back")


def run_part_aware_laplacian_fit(
    input_mesh: Path | str,
    source_views: dict[str, Path | str],
    canonical_frame: Path | str | dict[str, Any],
    part_segments: Path | str | dict[str, Any],
    *,
    output_mesh: Path | str,
    report_path: Path | str,
    resolution: int = 192,
    iterations: int = 3,
) -> dict[str, Any]:
    import trimesh
    from scipy.ndimage import binary_erosion, distance_transform_edt

    input_mesh = Path(input_mesh)
    output_mesh = Path(output_mesh)
    report_path = Path(report_path)
    graph = _load_json(canonical_frame)
    segments = _load_json(part_segments)
    loaded = trimesh.load(input_mesh, force="mesh", process=False)
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    original = vertices.copy()
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    mesh_extent = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    cameras = {str(item.get("view")): item for item in graph.get("views", [])}
    if not all(name in cameras for name in SOURCE_VIEW_ORDER):
        raise ValueError("canonical frame is missing source cameras")
    source_masks = {
        name: _source_mask(Image.open(Path(source_views[name])).convert("RGBA"), resolution)
        for name in SOURCE_VIEW_ORDER
    }
    edge_a, edge_b = _unique_edges(faces)
    original_edge_lengths = np.linalg.norm(original[edge_a] - original[edge_b], axis=1)
    protected_vertices = _part_boundary_vertices(faces, segments)
    iteration_reports = []

    for iteration in range(max(1, int(iterations))):
        force = np.zeros_like(vertices)
        weight = np.zeros(len(vertices), dtype=np.float64)
        view_moved = {}
        for view_name in SOURCE_VIEW_ORDER:
            camera = cameras[view_name]
            source_mask = source_masks[view_name]
            u, v, _ = project_points(vertices, camera, center=center)
            projected = np.column_stack((u * (resolution - 1), v * (resolution - 1)))
            rendered = _rasterize_silhouette(projected, faces, source_mask.shape)
            rendered_edge = rendered ^ binary_erosion(rendered)
            edge_distance = distance_transform_edt(~rendered_edge)
            px = np.clip(np.round(projected[:, 0]).astype(np.int64), 0, resolution - 1)
            py = np.clip(np.round(projected[:, 1]).astype(np.int64), 0, resolution - 1)
            on_silhouette = edge_distance[py, px] <= 1.6
            dist_out = distance_transform_edt(~source_mask)
            dist_in = distance_transform_edt(source_mask)
            signed = dist_out - dist_in
            gy, gx = np.gradient(signed)
            sample_signed = signed[py, px]
            sample_gx = gx[py, px]
            sample_gy = gy[py, px]
            grad_norm = np.maximum(np.sqrt(sample_gx * sample_gx + sample_gy * sample_gy), 1e-8)
            move_x = -sample_signed * sample_gx / grad_norm
            move_y = -sample_signed * sample_gy / grad_norm
            pixel_scale = max(float(camera.get("uniform_scale_pixels", resolution / max(mesh_extent, 1e-8))), 1e-8)
            right = np.asarray(camera["right_axis"], dtype=np.float64)
            up = np.asarray(camera["up_axis"], dtype=np.float64)
            displacement = move_x[:, None] / pixel_scale * right[None, :] + move_y[:, None] / pixel_scale * (-up[None, :])
            active = on_silhouette & (np.abs(sample_signed) <= resolution * 0.12)
            max_step = mesh_extent * 0.006
            lengths = np.linalg.norm(displacement, axis=1)
            scale = np.minimum(1.0, max_step / np.maximum(lengths, 1e-10))
            displacement *= scale[:, None]
            force[active] += displacement[active]
            weight[active] += 1.0
            view_moved[view_name] = int(np.count_nonzero(active))
        data_displacement = np.zeros_like(vertices)
        active_weight = weight > 0
        data_displacement[active_weight] = force[active_weight] / weight[active_weight, None]
        smoothed = _smooth_displacement(data_displacement, edge_a, edge_b, rounds=4)
        displacement = data_displacement * 0.72 + smoothed * 0.28
        displacement[protected_vertices] *= 0.2
        vertices += displacement
        edge_lengths = np.linalg.norm(vertices[edge_a] - vertices[edge_b], axis=1)
        ratios = edge_lengths / np.maximum(original_edge_lengths, 1e-10)
        p99_stretch = float(np.percentile(np.maximum(ratios, 1.0 / np.maximum(ratios, 1e-10)), 99))
        if p99_stretch > 1.18:
            rollback = max(0.15, 1.18 / p99_stretch)
            vertices = vertices - displacement + displacement * rollback
        iteration_reports.append({
            "iteration": iteration + 1,
            "active_vertices_by_view": view_moved,
            "moved_vertex_count": int(np.count_nonzero(np.linalg.norm(displacement, axis=1) > 1e-10)),
            "p99_edge_stretch_before_barrier": round(p99_stretch, 5),
        })

    original_normals = _face_normals(original, faces)
    fitted_normals = _face_normals(vertices, faces)
    normal_flip_count = int(np.count_nonzero(np.einsum("ij,ij->i", original_normals, fitted_normals) < 0.0))
    final_edge_lengths = np.linalg.norm(vertices[edge_a] - vertices[edge_b], axis=1)
    final_ratios = final_edge_lengths / np.maximum(original_edge_lengths, 1e-10)
    distortion = np.maximum(final_ratios, 1.0 / np.maximum(final_ratios, 1e-10))
    moved_distance = np.linalg.norm(vertices - original, axis=1)
    fitted = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    topology_preserved = len(fitted.faces) == len(faces) and len(fitted.vertices) == len(vertices)
    passed = bool(
        topology_preserved
        and normal_flip_count == 0
        and float(np.percentile(distortion, 99)) <= 1.22
        and int(np.count_nonzero(moved_distance > mesh_extent * 1e-6)) > 0
    )
    if passed:
        output_mesh.parent.mkdir(parents=True, exist_ok=True)
        fitted.export(output_mesh)
    report = {
        "schema_version": "v1.8",
        "stage": "part_aware_geometry_fit",
        "algorithm": "multiview_silhouette_laplacian_fit_with_edge_rigidity_barrier_v1",
        "status": "passed" if passed else "failed_quality_gate",
        "input_mesh": _display_path(input_mesh),
        "canonical_frame_id": graph.get("selected_frame_id", ""),
        "iterations": iteration_reports,
        "metrics": {
            "vertex_count": len(vertices),
            "face_count": len(faces),
            "moved_vertex_count": int(np.count_nonzero(moved_distance > mesh_extent * 1e-6)),
            "mean_displacement_ratio": round(float(np.mean(moved_distance) / max(mesh_extent, 1e-8)), 7),
            "max_displacement_ratio": round(float(np.max(moved_distance) / max(mesh_extent, 1e-8)), 7),
            "p99_edge_stretch": round(float(np.percentile(distortion, 99)), 5),
            "normal_flip_count": normal_flip_count,
            "protected_part_boundary_vertex_count": int(np.count_nonzero(protected_vertices)),
        },
        "claims": {
            "can_claim_laplacian_fit_executed": passed,
            "can_claim_part_boundaries_protected": bool(np.count_nonzero(protected_vertices) > 0),
            "can_claim_topology_preserved": topology_preserved,
            "can_claim_full_arap_local_global_solver": False,
            "can_claim_missing_parts_reconstructed": False,
        },
        "hard_failures": [] if passed else ["laplacian_fit_quality_gate_failed"],
        "outputs": {"fitted_mesh": _display_path(output_mesh) if passed else ""},
        "claim_boundary": (
            "This is a real constrained Laplacian silhouette fit with an edge-rigidity barrier. It is not a full ARAP "
            "local/global solver and is forbidden from creating missing semantic parts."
        ),
    }
    _write_json(report_path, report)
    return report


def _smooth_displacement(displacement: np.ndarray, edge_a: np.ndarray, edge_b: np.ndarray, *, rounds: int) -> np.ndarray:
    output = displacement.copy()
    for _ in range(max(0, int(rounds))):
        sums = np.zeros_like(output)
        counts = np.zeros(len(output), dtype=np.float64)
        np.add.at(sums, edge_a, output[edge_b])
        np.add.at(sums, edge_b, output[edge_a])
        np.add.at(counts, edge_a, 1.0)
        np.add.at(counts, edge_b, 1.0)
        neighbor = sums / np.maximum(counts[:, None], 1.0)
        output = output * 0.45 + neighbor * 0.55
    return output


def _unique_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    return edges[:, 0], edges[:, 1]


def _part_boundary_vertices(faces: np.ndarray, segments: dict[str, Any]) -> np.ndarray:
    labels = np.full(len(faces), -1, dtype=np.int32)
    for part_index, part in enumerate(segments.get("parts", [])):
        ids = np.asarray(part.get("face_ids", []), dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < len(faces))]
        labels[ids] = part_index
    edge_faces: dict[tuple[int, int], int] = {}
    protected = np.zeros(int(faces.max()) + 1, dtype=bool)
    for face_id, face in enumerate(faces):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (int(min(a, b)), int(max(a, b)))
            other = edge_faces.get(key)
            if other is None:
                edge_faces[key] = face_id
            elif labels[other] != labels[face_id]:
                protected[key[0]] = True
                protected[key[1]] = True
    return protected


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def _source_mask(image: Image.Image, resolution: int) -> np.ndarray:
    rgba = np.asarray(image.resize((resolution, resolution), Image.Resampling.LANCZOS), dtype=np.uint8)
    return (rgba[:, :, 3] >= 16) & (np.min(rgba[:, :, :3], axis=2) < 252)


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
