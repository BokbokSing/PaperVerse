from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
VIEW_ORDER = ("front", "left", "back")
INITIAL_CAMERA_DIRECTIONS = {
    "front": np.asarray([0.0, -1.0, 0.0], dtype=np.float64),
    "left": np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
    "back": np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
}


def run_camera_calibration_graph(
    input_mesh: Path | str,
    source_views: dict[str, Path | str],
    *,
    output_dir: Path | str,
    resolution: int = 192,
    yaw_candidates: tuple[float, ...] = (-12.0, -6.0, 0.0, 6.0, 12.0),
    pitch_candidates: tuple[float, ...] = (-8.0, 0.0, 8.0),
) -> dict[str, Any]:
    import trimesh

    input_mesh = Path(input_mesh)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded = trimesh.load(input_mesh, force="mesh")
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if not len(vertices) or not len(faces):
        raise ValueError(f"camera calibration mesh is empty: {input_mesh}")
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    centered = vertices - center
    views = []
    for view_name in VIEW_ORDER:
        source_value = source_views.get(view_name)
        source_path = Path(source_value) if source_value else Path("__missing_source_view__")
        if not source_path.is_file():
            raise FileNotFoundError(f"camera calibration source view missing: {source_path}")
        source_mask = _source_mask(Image.open(source_path).convert("RGBA"), resolution)
        initial_direction = INITIAL_CAMERA_DIRECTIONS[view_name]
        candidates = []
        for yaw in yaw_candidates:
            for pitch in pitch_candidates:
                direction = _candidate_direction(initial_direction, yaw_degrees=yaw, pitch_degrees=pitch)
                candidate = calibrate_orthographic_camera(
                    centered,
                    faces,
                    source_mask,
                    camera_direction=direction,
                )
                candidate.update({"yaw_degrees": yaw, "pitch_degrees": pitch})
                candidates.append(candidate)
        best = max(candidates, key=lambda item: float(item["calibration_score"]))
        initial = min(
            candidates,
            key=lambda item: abs(float(item["yaw_degrees"])) + abs(float(item["pitch_degrees"])),
        )
        initial_score = float(initial["calibration_score"])
        optimized_score = float(best["calibration_score"])
        mask_path = output_dir / f"camera_calibration_{view_name}_silhouette.png"
        Image.fromarray(np.asarray(best.pop("silhouette_mask"), dtype=np.uint8) * 255, mode="L").save(mask_path)
        best.update({
            "view": view_name,
            "source": _display_path(source_path),
            "silhouette": _display_path(mask_path),
            "candidate_count": len(candidates),
            "initial_calibration_score": round(initial_score, 5),
            "optimization_gain": round(optimized_score - initial_score, 5),
            "candidate_evidence": [
                {
                    "yaw_degrees": float(item["yaw_degrees"]),
                    "pitch_degrees": float(item["pitch_degrees"]),
                    "calibration_score": float(item["calibration_score"]),
                    "silhouette_iou": float(item["silhouette_iou"]),
                    "edge_chamfer_score": float(item["edge_chamfer_score"]),
                }
                for item in candidates
            ],
            "center_offset": [round(float(value), 7) for value in center],
        })
        views.append(best)
    scores = [float(item["calibration_score"]) for item in views]
    average = float(np.mean(scores)) if scores else 0.0
    minimum = min(scores) if scores else 0.0
    passed = bool(average >= 0.72 and minimum >= 0.62)
    graph = {
        "schema_version": "v1.7",
        "stage": "camera_calibration_graph",
        "algorithm": "orthographic_silhouette_grid_search_iou_edge_chamfer_v1",
        "status": "passed" if passed else "failed_geometry_or_camera_alignment",
        "input_mesh": _display_path(input_mesh),
        "resolution": resolution,
        "views": views,
        "metrics": {
            "average_calibration_score": round(average, 4),
            "minimum_calibration_score": round(minimum, 4),
        },
        "claims": {
            "can_claim_optimized_camera_calibration": all(int(item["candidate_count"]) > 1 for item in views),
            "can_claim_texture_projection_camera_quality": passed,
        },
        "hard_failures": [] if passed else ["camera_or_source_mesh_silhouette_alignment_low"],
        "claim_boundary": (
            "The camera graph optimizes orthographic view axes and image affine alignment against source silhouettes. "
            "It does not deform the source mesh or prove landmark alignment."
        ),
    }
    _write_json(output_dir / "camera_calibration_graph.json", graph)
    return graph


def calibrate_orthographic_camera(
    centered_vertices: np.ndarray,
    faces: np.ndarray,
    source_mask: np.ndarray,
    *,
    camera_direction: np.ndarray,
    right_axis: np.ndarray | None = None,
    up_axis: np.ndarray | None = None,
) -> dict[str, Any]:
    direction = _normalize(np.asarray(camera_direction, dtype=np.float64))
    look = -direction
    if right_axis is not None and up_axis is not None:
        right = _normalize(np.asarray(right_axis, dtype=np.float64))
        up = _normalize(np.asarray(up_axis, dtype=np.float64))
        if abs(float(right @ up)) > 1e-5 or abs(float(right @ direction)) > 1e-5 or abs(float(up @ direction)) > 1e-5:
            raise ValueError("camera direction/right/up axes must be orthogonal")
    else:
        world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(look @ world_up)) > 0.98:
            world_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
        right = _normalize(np.cross(look, world_up))
        up = _normalize(np.cross(right, look))
    projected_u = centered_vertices @ right
    projected_v = -(centered_vertices @ up)
    src_y, src_x = np.where(source_mask)
    if not len(src_x):
        raise ValueError("source camera mask is empty")
    src_bbox = (float(src_x.min()), float(src_y.min()), float(src_x.max() + 1), float(src_y.max() + 1))
    mesh_bbox = (
        float(projected_u.min()),
        float(projected_v.min()),
        float(projected_u.max()),
        float(projected_v.max()),
    )
    source_width = max(src_bbox[2] - src_bbox[0], 1.0)
    source_height = max(src_bbox[3] - src_bbox[1], 1.0)
    mesh_width = max(mesh_bbox[2] - mesh_bbox[0], 1e-8)
    mesh_height = max(mesh_bbox[3] - mesh_bbox[1], 1e-8)
    base_scale = min(source_width / mesh_width, source_height / mesh_height)
    best = None
    for scale_factor in (0.94, 0.98, 1.0, 1.02, 1.06):
        scale = base_scale * scale_factor
        mesh_center_u = (mesh_bbox[0] + mesh_bbox[2]) * 0.5
        mesh_center_v = (mesh_bbox[1] + mesh_bbox[3]) * 0.5
        source_center_x = (src_bbox[0] + src_bbox[2]) * 0.5
        source_center_y = (src_bbox[1] + src_bbox[3]) * 0.5
        offset_x = source_center_x - mesh_center_u * scale
        offset_y = source_center_y - mesh_center_v * scale
        points = np.column_stack((projected_u * scale + offset_x, projected_v * scale + offset_y))
        silhouette = _rasterize_silhouette(points, faces, source_mask.shape)
        iou = _mask_iou(source_mask, silhouette)
        edge_score = _edge_chamfer_score(source_mask, silhouette)
        score = iou * 0.72 + edge_score * 0.28
        record = {
            "calibration_score": round(score, 5),
            "silhouette_iou": round(iou, 5),
            "edge_chamfer_score": round(edge_score, 5),
            "camera_direction": direction.tolist(),
            "look_direction": look.tolist(),
            "right_axis": right.tolist(),
            "up_axis": up.tolist(),
            "uniform_scale_pixels": float(scale),
            "offset_pixels": [float(offset_x), float(offset_y)],
            "normalized_projection": {
                "u_scale": float(scale / max(source_mask.shape[1] - 1, 1)),
                "v_scale": float(scale / max(source_mask.shape[0] - 1, 1)),
                "u_offset": float(offset_x / max(source_mask.shape[1] - 1, 1)),
                "v_offset": float(offset_y / max(source_mask.shape[0] - 1, 1)),
            },
            "silhouette_mask": silhouette,
        }
        if best is None or score > float(best["calibration_score"]):
            best = record
    assert best is not None
    return best


def project_points(points: np.ndarray, camera: dict[str, Any], *, center: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    if center is not None:
        points = points - np.asarray(center, dtype=np.float64)
    right = np.asarray(camera["right_axis"], dtype=np.float64)
    up = np.asarray(camera["up_axis"], dtype=np.float64)
    look = np.asarray(camera["look_direction"], dtype=np.float64)
    projection = camera["normalized_projection"]
    u = (points @ right) * float(projection["u_scale"]) + float(projection["u_offset"])
    v = (points @ -up) * float(projection["v_scale"]) + float(projection["v_offset"])
    depth = points @ look
    return u, v, depth


def _candidate_direction(initial: np.ndarray, *, yaw_degrees: float, pitch_degrees: float) -> np.ndarray:
    direction = _rotate(initial, np.asarray([0.0, 0.0, 1.0]), math.radians(yaw_degrees))
    look = -direction
    right = _normalize(np.cross(look, np.asarray([0.0, 0.0, 1.0])))
    return _normalize(_rotate(direction, right, math.radians(pitch_degrees)))


def _rotate(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = _normalize(axis)
    vector = np.asarray(vector, dtype=np.float64)
    return vector * math.cos(angle) + np.cross(axis, vector) * math.sin(angle) + axis * (axis @ vector) * (1.0 - math.cos(angle))


def _source_mask(image: Image.Image, resolution: int) -> np.ndarray:
    rgba = np.asarray(image.resize((resolution, resolution), Image.Resampling.LANCZOS), dtype=np.uint8)
    return (rgba[:, :, 3] >= 16) & (np.min(rgba[:, :, :3], axis=2) < 252)


def _rasterize_silhouette(points: np.ndarray, faces: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    try:
        import cv2

        image = np.zeros(shape, dtype=np.uint8)
        polygons = np.round(points[faces]).astype(np.int32)
        cv2.fillPoly(image, polygons, 255)
        return image > 0
    except ImportError:
        from PIL import ImageDraw

        image = Image.new("L", (shape[1], shape[0]), 0)
        draw = ImageDraw.Draw(image)
        for face in faces:
            draw.polygon([tuple(points[index]) for index in face], fill=255)
        return np.asarray(image, dtype=np.uint8) > 0


def _mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.count_nonzero(left & right) / max(np.count_nonzero(left | right), 1))


def _edge_chamfer_score(left: np.ndarray, right: np.ndarray) -> float:
    try:
        import cv2

        kernel = np.ones((3, 3), dtype=np.uint8)
        left_edge = left ^ (cv2.erode(left.astype(np.uint8), kernel) > 0)
        right_edge = right ^ (cv2.erode(right.astype(np.uint8), kernel) > 0)
        left_distance = cv2.distanceTransform((~left_edge).astype(np.uint8), cv2.DIST_L2, 3)
        right_distance = cv2.distanceTransform((~right_edge).astype(np.uint8), cv2.DIST_L2, 3)
        distance = (
            float(np.mean(left_distance[right_edge])) if np.any(right_edge) else 20.0
        ) + (
            float(np.mean(right_distance[left_edge])) if np.any(left_edge) else 20.0
        )
        return max(0.0, 1.0 - distance / 20.0)
    except ImportError:
        return _mask_iou(left, right)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-10:
        raise ValueError("camera basis vector has zero length")
    return vector / norm


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
