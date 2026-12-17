from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .camera_calibration_graph import calibrate_orthographic_camera, project_points


ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIEW_ORDER = ("front", "left", "back")
SIX_VIEW_ORDER = ("front", "left", "back", "right", "top", "bottom")
CARDINAL_AXES = (
    np.asarray([1.0, 0.0, 0.0]),
    np.asarray([-1.0, 0.0, 0.0]),
    np.asarray([0.0, 1.0, 0.0]),
    np.asarray([0.0, -1.0, 0.0]),
    np.asarray([0.0, 0.0, 1.0]),
    np.asarray([0.0, 0.0, -1.0]),
)
PAINT_CANONICAL_FROM_OBJECT = np.asarray(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def run_canonical_frame_graph(
    input_mesh: Path | str,
    source_views: dict[str, Path | str],
    *,
    output_dir: Path | str,
    source_feature_graph: Path | str | dict[str, Any] | None = None,
    model_metadata: Path | str | dict[str, Any] | None = None,
    resolution: int = 160,
) -> dict[str, Any]:
    import trimesh

    input_mesh = Path(input_mesh)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded = trimesh.load(input_mesh, force="mesh", process=False)
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if not len(vertices) or not len(faces):
        raise ValueError(f"canonical frame mesh is empty: {input_mesh}")
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    centered = vertices - center
    masks = {}
    images = {}
    for view_name in SOURCE_VIEW_ORDER:
        value = source_views.get(view_name)
        path = Path(value) if value else Path("__missing_source_view__")
        if not path.is_file():
            raise FileNotFoundError(f"canonical frame source view missing: {path}")
        image = Image.open(path).convert("RGBA").resize((resolution, resolution), Image.Resampling.LANCZOS)
        images[view_name] = image
        masks[view_name] = _source_mask(image)
    features = _load_json(source_feature_graph) if source_feature_graph is not None else {}
    metadata = _load_json(model_metadata) if model_metadata is not None else {}
    metadata_profile = _metadata_profile(metadata)

    candidates = []
    for frame in enumerate_proper_axis_frames():
        view_records = []
        semantic_scores = []
        for view_name in SOURCE_VIEW_ORDER:
            basis = frame["views"][view_name]
            calibrated = calibrate_orthographic_camera(
                centered,
                faces,
                masks[view_name],
                camera_direction=np.asarray(basis["camera_direction"]),
                right_axis=np.asarray(basis["right_axis"]),
                up_axis=np.asarray(basis["up_axis"]),
            )
            semantic_score = _geometry_landmark_score(
                centered,
                calibrated,
                images[view_name],
                features,
                view_name=view_name,
                resolution=resolution,
            )
            semantic_scores.append(semantic_score)
            view_records.append({
                "view": view_name,
                "calibration_score": float(calibrated["calibration_score"]),
                "silhouette_iou": float(calibrated["silhouette_iou"]),
                "edge_chamfer_score": float(calibrated["edge_chamfer_score"]),
                "geometry_landmark_score": round(semantic_score, 5),
            })
        silhouette_score = float(np.mean([item["calibration_score"] for item in view_records]))
        semantic_score = float(np.mean(semantic_scores))
        metadata_score = _metadata_prior_score(frame, metadata_profile)
        total = silhouette_score * 0.58 + semantic_score * 0.24 + metadata_score * 0.18
        candidates.append({
            "frame_id": frame["frame_id"],
            "up_axis": frame["up_axis"],
            "front_direction": frame["front_direction"],
            "right_axis": frame["right_axis"],
            "canonical_to_mesh_matrix": frame["canonical_to_mesh_matrix"],
            "views": view_records,
            "silhouette_score": round(silhouette_score, 5),
            "geometry_landmark_score": round(semantic_score, 5),
            "metadata_prior_score": round(metadata_score, 5),
            "total_score": round(total, 5),
        })
    ranked = sorted(candidates, key=lambda item: float(item["total_score"]), reverse=True)
    best = ranked[0]
    runner_up = ranked[1]
    score_gap = float(best["total_score"]) - float(runner_up["total_score"])
    selected_frame = next(item for item in enumerate_proper_axis_frames() if item["frame_id"] == best["frame_id"])
    refined_views = []
    for view_name in SOURCE_VIEW_ORDER:
        basis = selected_frame["views"][view_name]
        refined = _refine_selected_view(
            centered,
            faces,
            masks[view_name],
            direction=np.asarray(basis["camera_direction"]),
            right=np.asarray(basis["right_axis"]),
            up=np.asarray(basis["up_axis"]),
        )
        refined.update({
            "view": view_name,
            "source": _display_path(Path(source_views[view_name])),
            "geometry_landmark_score": next(
                item["geometry_landmark_score"] for item in best["views"] if item["view"] == view_name
            ),
            "center_offset": [round(float(value), 7) for value in center],
        })
        refined.pop("silhouette_mask", None)
        refined_views.append(refined)
    refined_views.extend(_derived_views(selected_frame, refined_views))

    selected_matrix = np.asarray(selected_frame["canonical_to_mesh_matrix"], dtype=np.float64)
    mesh_to_object = selected_matrix.T
    mesh_to_paint = PAINT_CANONICAL_FROM_OBJECT @ mesh_to_object
    metadata_support = float(best["metadata_prior_score"])
    semantic_support = float(best["geometry_landmark_score"])
    unambiguous = bool(score_gap >= 0.018 or (metadata_support >= 0.95 and semantic_support >= 0.34))
    source_scores = [float(item["calibration_score"]) for item in refined_views if item["view"] in SOURCE_VIEW_ORDER]
    projection_quality = bool(unambiguous and np.mean(source_scores) >= 0.70 and min(source_scores) >= 0.60)
    failures = []
    if not unambiguous:
        failures.append("canonical_frame_ambiguous")
    if not projection_quality:
        failures.append("canonical_frame_projection_quality_low")
    graph = {
        "schema_version": "v1.8",
        "stage": "canonical_frame_graph",
        "algorithm": "24_proper_axis_frames_silhouette_depth_landmark_hunyuan_metadata_v1",
        "status": "passed" if not failures else "failed",
        "input_mesh": _display_path(input_mesh),
        "coordinate_contract": {
            "mesh_space": "trimesh_loaded_glb_space",
            "object_canonical_axes": {"x": "image_right", "y": "object_up", "z": "front_camera_direction"},
            "paint_space": "z_up_front_minus_y",
            "blender_import_space": "gltf_y_up_converted_to_blender_z_up",
            "canonical_to_mesh_matrix": selected_frame["canonical_to_mesh_matrix"],
            "mesh_to_object_canonical_matrix": mesh_to_object.tolist(),
            "mesh_to_paint_canonical_matrix": mesh_to_paint.tolist(),
            "mesh_to_blender_matrix": PAINT_CANONICAL_FROM_OBJECT.tolist(),
        },
        "selected_frame_id": selected_frame["frame_id"],
        "views": refined_views,
        "candidate_ranking": ranked,
        "metadata_evidence": metadata_profile,
        "metrics": {
            "candidate_count": len(candidates),
            "best_total_score": float(best["total_score"]),
            "runner_up_total_score": float(runner_up["total_score"]),
            "orientation_score_gap": round(score_gap, 5),
            "average_calibration_score": round(float(np.mean(source_scores)), 4),
            "minimum_calibration_score": round(float(min(source_scores)), 4),
            "geometry_landmark_score": round(semantic_support, 4),
        },
        "claims": {
            "can_claim_all_24_axis_frames_evaluated": len(candidates) == 24,
            "can_claim_canonical_frame_unambiguous": unambiguous,
            "can_claim_texture_projection_camera_quality": projection_quality,
            "can_claim_hunyuan_metadata_was_nonexclusive_prior": bool(metadata_profile.get("available")),
        },
        "hard_failures": failures,
        "claim_boundary": (
            "The selected frame is one coherent six-view orientation. Hunyuan metadata contributes only 18% of the "
            "candidate score; silhouette and geometry-landmark evidence remain required."
        ),
    }
    _write_json(output_dir / "canonical_frame_graph.json", graph)
    return graph


def enumerate_proper_axis_frames() -> list[dict[str, Any]]:
    frames = []
    for up in CARDINAL_AXES:
        for front in CARDINAL_AXES:
            if abs(float(up @ front)) > 1e-8:
                continue
            look = -front
            right = _normalize(np.cross(look, up))
            matrix = np.column_stack((right, up, front))
            if np.linalg.det(matrix) < 0.999:
                continue
            views = _six_view_bases(front=front, right=right, up=up)
            frame_id = "u{}_f{}".format(_axis_name(up), _axis_name(front))
            frames.append({
                "frame_id": frame_id,
                "up_axis": up.tolist(),
                "front_direction": front.tolist(),
                "right_axis": right.tolist(),
                "canonical_to_mesh_matrix": matrix.tolist(),
                "views": views,
            })
    if len(frames) != 24:
        raise AssertionError(f"expected 24 proper axis frames, got {len(frames)}")
    return frames


def _six_view_bases(*, front: np.ndarray, right: np.ndarray, up: np.ndarray) -> dict[str, dict[str, list[float]]]:
    directions = {
        "front": front,
        "left": right,
        "back": -front,
        "right": -right,
        "top": up,
        "bottom": -up,
    }
    bases = {}
    for name, direction in directions.items():
        image_up = up
        if name == "top":
            image_up = -front
        elif name == "bottom":
            image_up = front
        image_right = _normalize(np.cross(-direction, image_up))
        image_up = _normalize(np.cross(image_right, -direction))
        bases[name] = {
            "camera_direction": direction.tolist(),
            "look_direction": (-direction).tolist(),
            "right_axis": image_right.tolist(),
            "up_axis": image_up.tolist(),
        }
    return bases


def _refine_selected_view(
    vertices: np.ndarray,
    faces: np.ndarray,
    source_mask: np.ndarray,
    *,
    direction: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
) -> dict[str, Any]:
    candidates = []
    for yaw in (-6.0, 0.0, 6.0):
        yaw_direction = _rotate(direction, up, math.radians(yaw))
        yaw_right = _rotate(right, up, math.radians(yaw))
        for pitch in (-6.0, 0.0, 6.0):
            candidate_direction = _rotate(yaw_direction, yaw_right, math.radians(pitch))
            candidate_up = _rotate(up, yaw_right, math.radians(pitch))
            candidate_right = _normalize(np.cross(-candidate_direction, candidate_up))
            candidate_up = _normalize(np.cross(candidate_right, -candidate_direction))
            calibrated = calibrate_orthographic_camera(
                vertices,
                faces,
                source_mask,
                camera_direction=candidate_direction,
                right_axis=candidate_right,
                up_axis=candidate_up,
            )
            calibrated.update({"yaw_degrees": yaw, "pitch_degrees": pitch})
            candidates.append(calibrated)
    best = max(candidates, key=lambda item: float(item["calibration_score"]))
    best["candidate_count"] = len(candidates)
    return best


def _derived_views(frame: dict[str, Any], source_views: list[dict[str, Any]]) -> list[dict[str, Any]]:
    average_scale = float(np.mean([float(item["normalized_projection"]["u_scale"]) for item in source_views]))
    result = []
    for view_name in ("right", "top", "bottom"):
        basis = frame["views"][view_name]
        result.append({
            **basis,
            "view": view_name,
            "source": "",
            "calibration_score": 0.0,
            "silhouette_iou": 0.0,
            "edge_chamfer_score": 0.0,
            "geometry_landmark_score": 0.0,
            "candidate_count": 24,
            "normalized_projection": {
                "u_scale": average_scale,
                "v_scale": average_scale,
                "u_offset": 0.5,
                "v_offset": 0.5,
            },
            "derived_from_canonical_frame": True,
        })
    return result


def _geometry_landmark_score(
    vertices: np.ndarray,
    camera: dict[str, Any],
    image: Image.Image,
    feature_graph: dict[str, Any],
    *,
    view_name: str,
    resolution: int,
) -> float:
    u, v, depth = project_points(vertices, camera)
    px = np.clip(np.round(u * (resolution - 1)).astype(np.int64), 0, resolution - 1)
    py = np.clip(np.round(v * (resolution - 1)).astype(np.int64), 0, resolution - 1)
    valid = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    depth_map = np.full((resolution, resolution), -np.inf, dtype=np.float64)
    np.maximum.at(depth_map, (py[valid], px[valid]), depth[valid])
    finite = np.isfinite(depth_map)
    if not np.any(finite):
        return 0.0
    try:
        from scipy.ndimage import distance_transform_edt

        nearest = distance_transform_edt(~finite, return_distances=False, return_indices=True)
        depth_map[~finite] = depth_map[nearest[0][~finite], nearest[1][~finite]]
    except ImportError:
        depth_map[~finite] = float(np.median(depth_map[finite]))
    depth_map -= float(depth_map.min())
    depth_map /= max(float(depth_map.max()), 1e-8)
    gy, gx = np.gradient(depth_map)
    saliency = np.sqrt(gx * gx + gy * gy)
    scale = float(np.percentile(saliency, 95))
    if scale > 1e-8:
        saliency = np.clip(saliency / scale, 0.0, 1.0)
    feature_scores = []
    for feature in feature_graph.get("features", []):
        if str(feature.get("view")) != view_name or float(feature.get("confidence", 0.0)) < 0.65:
            continue
        bbox = feature.get("bbox_normalized", [])
        if len(bbox) != 4:
            continue
        x0, y0, x1, y1 = [int(np.clip(float(value), 0.0, 1.0) * (resolution - 1)) for value in bbox]
        x0, x1 = sorted((x0, max(x0 + 1, x1)))
        y0, y1 = sorted((y0, max(y0 + 1, y1)))
        patch = saliency[y0 : min(resolution, y1 + 1), x0 : min(resolution, x1 + 1)]
        if patch.size:
            feature_scores.append(float(np.percentile(patch, 85)))
    source_edges = _edge_map(np.asarray(image.convert("RGB"), dtype=np.uint8))
    mesh_edges = saliency >= 0.42
    edge_score = _tolerant_edge_f1(source_edges, mesh_edges)
    landmark_score = float(np.mean(feature_scores)) if feature_scores else edge_score
    return float(np.clip(landmark_score * 0.68 + edge_score * 0.32, 0.0, 1.0))


def _metadata_profile(metadata: dict[str, Any]) -> dict[str, Any]:
    contract = metadata.get("camera_contract", {}) if isinstance(metadata, dict) else {}
    model = str(metadata.get("model", "")) if isinstance(metadata, dict) else ""
    is_hunyuan_mv = "Hunyuan3D-2mv" in model or str(contract.get("profile", "")).startswith("hunyuan3d_2mv")
    if not is_hunyuan_mv:
        return {"available": False, "profile": "unknown", "confidence": 0.0}
    return {
        "available": True,
        "profile": "hunyuan3d_2mv_gltf_y_up_front_plus_z_v1",
        "confidence": float(contract.get("confidence", 0.82)),
        "expected_up_axis": [0.0, 1.0, 0.0],
        "expected_front_direction": [0.0, 0.0, 1.0],
        "source": "shape_runner_camera_contract" if contract else "model_identifier_profile",
    }


def _metadata_prior_score(frame: dict[str, Any], profile: dict[str, Any]) -> float:
    if not profile.get("available"):
        return 0.5
    expected_up = np.asarray(profile["expected_up_axis"], dtype=np.float64)
    expected_front = np.asarray(profile["expected_front_direction"], dtype=np.float64)
    up = np.asarray(frame["up_axis"], dtype=np.float64)
    front = np.asarray(frame["front_direction"], dtype=np.float64)
    alignment = ((float(up @ expected_up) + 1.0) * 0.5 + (float(front @ expected_front) + 1.0) * 0.5) * 0.5
    confidence = float(profile.get("confidence", 0.0))
    return float(0.5 + (alignment - 0.5) * confidence)


def _source_mask(image: Image.Image) -> np.ndarray:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    return (rgba[:, :, 3] >= 16) & (np.min(rgba[:, :, :3], axis=2) < 252)


def _edge_map(rgb: np.ndarray) -> np.ndarray:
    gray = (rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722).astype(np.uint8)
    try:
        import cv2

        return cv2.Canny(gray, 45, 120) > 0
    except ImportError:
        gy, gx = np.gradient(gray.astype(np.float32))
        return np.sqrt(gx * gx + gy * gy) >= 20.0


def _tolerant_edge_f1(source: np.ndarray, rendered: np.ndarray) -> float:
    try:
        import cv2

        kernel = np.ones((7, 7), dtype=np.uint8)
        near_source = cv2.dilate(source.astype(np.uint8), kernel) > 0
        near_rendered = cv2.dilate(rendered.astype(np.uint8), kernel) > 0
    except ImportError:
        near_source, near_rendered = source, rendered
    precision = np.count_nonzero(rendered & near_source) / max(np.count_nonzero(rendered), 1)
    recall = np.count_nonzero(source & near_rendered) / max(np.count_nonzero(source), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-8))


def _rotate(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = _normalize(axis)
    vector = np.asarray(vector, dtype=np.float64)
    return vector * math.cos(angle) + np.cross(axis, vector) * math.sin(angle) + axis * (axis @ vector) * (1.0 - math.cos(angle))


def _axis_name(axis: np.ndarray) -> str:
    labels = (("x", 0), ("y", 1), ("z", 2))
    for label, index in labels:
        if abs(float(axis[index])) > 0.5:
            return ("p" if axis[index] > 0 else "n") + label
    raise ValueError(axis)


def _normalize(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length <= 1e-10:
        raise ValueError("zero-length frame vector")
    return vector / length


def _load_json(value: Path | str | dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    path = Path(value)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
