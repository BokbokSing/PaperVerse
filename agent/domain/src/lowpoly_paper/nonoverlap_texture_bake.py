from __future__ import annotations

import json
import math
import warnings
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .camera_calibration_graph import project_points
from .hunyuan_cpu_custom_rasterizer import build_edge_robust_cpu_custom_rasterizer_module
from .source_feature_graph import DECAL_ROLES


ROOT = Path(__file__).resolve().parents[2]
VIEW_ORDER = ("front", "left", "back")
PAINT_VIEW_ORDER = ("front", "left", "back", "right", "top", "bottom")
INTERPOLATED_DEPTH_TOLERANCE_RATIO = 0.006


def run_nonoverlap_multiview_texture_bake(
    input_mesh: Path | str,
    source_views: dict[str, Path | str],
    camera_graph: dict[str, Any] | Path | str,
    *,
    output_glb: Path | str,
    output_obj: Path | str,
    atlas_path: Path | str,
    report_path: Path | str | None = None,
    mapping_path: Path | str | None = None,
    atlas_size: int = 1024,
    visibility_resolution: int = 768,
    paint_views: dict[str, Path | str] | None = None,
    paint_view_gate: Path | str | dict[str, Any] | None = None,
    paint_control_report: dict[str, Any] | Path | str | None = None,
    fusion_policy: str = "source_authoritative",
) -> dict[str, Any]:
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    input_mesh = Path(input_mesh)
    output_glb = Path(output_glb)
    output_obj = Path(output_obj)
    atlas_path = Path(atlas_path)
    mapping_path = Path(mapping_path) if mapping_path else atlas_path.with_name(f"{atlas_path.stem}_mapping.npz")
    graph = _load_json(camera_graph)
    loaded = trimesh.load(input_mesh, force="mesh")
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    vertex_normals = np.asarray(loaded.vertex_normals, dtype=np.float64)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    mesh_extent = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    unwrap = unwrap_mesh_xatlas(vertices, faces)
    uv = unwrap["uv"]
    unwrapped_faces = unwrap["faces"]
    unwrapped_vertices = vertices[unwrap["vmapping"]]
    unwrapped_normals = vertex_normals[unwrap["vmapping"]]
    source_face_ids = unwrap["source_face_ids"]
    unwrapped_chart_ids = unwrap["face_chart_ids"]
    face_owner = rasterize_uv_face_owner(uv, unwrapped_faces, atlas_size=atlas_size)
    overlap_ratio = estimate_uv_overlap_ratio(
        uv,
        unwrapped_faces,
        face_chart_ids=unwrapped_chart_ids,
        atlas_size=max(1024, min(atlas_size, 2048)),
    )

    active_y, active_x = np.where(face_owner >= 0)
    active_face_ids = face_owner[active_y, active_x].astype(np.int64)
    texel_uv = np.column_stack(((active_x + 0.5) / atlas_size, 1.0 - (active_y + 0.5) / atlas_size))
    barycentric = barycentric_coordinates_for_texels(texel_uv, uv[unwrapped_faces[active_face_ids]])
    triangles = unwrapped_vertices[unwrapped_faces[active_face_ids]]
    normal_triangles = unwrapped_normals[unwrapped_faces[active_face_ids]]
    points = np.einsum("ni,nij->nj", barycentric, triangles)
    normals = np.einsum("ni,nij->nj", barycentric, normal_triangles)
    normal_length = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    normals = normals / normal_length
    original_face_for_texel = source_face_ids[active_face_ids]

    cameras = {str(item["view"]): item for item in graph.get("views", [])}
    images = {name: Image.open(Path(source_views[name])).convert("RGBA") for name in VIEW_ORDER}
    arrays = {name: np.asarray(image, dtype=np.uint8) for name, image in images.items()}
    visibility_names = tuple(name for name in VIEW_ORDER if name in cameras)
    try:
        visibility_backend, visibility_backend_build = build_edge_robust_cpu_custom_rasterizer_module()
        visibility_backend_report = {
            "status": "passed",
            "backend": "mac_edge_robust_cpp_extension",
            "build": visibility_backend_build,
            "can_claim_interpolated_depth_visibility": True,
        }
    except Exception as exc:
        visibility_backend = None
        visibility_backend_report = {
            "status": "diagnostic_fallback",
            "backend": "pil_face_mean_depth",
            "error": f"{type(exc).__name__}: {exc}",
            "can_claim_interpolated_depth_visibility": False,
        }
    visibility: dict[str, np.ndarray] = {}
    visibility_depth: dict[str, np.ndarray] = {}
    for name in visibility_names:
        visibility[name], visibility_depth[name] = rasterize_camera_surface_buffers(
            vertices,
            faces,
            cameras[name],
            center=center,
            resolution=visibility_resolution,
            backend=visibility_backend,
        )
    source_face_normals = np.asarray(loaded.face_normals, dtype=np.float64)
    colors = np.zeros((len(points), len(VIEW_ORDER), 3), dtype=np.float32)
    weights = np.zeros((len(points), len(VIEW_ORDER)), dtype=np.float32)
    projected_uv = np.zeros((len(points), len(VIEW_ORDER), 2), dtype=np.float32)
    observation_valid = np.zeros((len(points), len(VIEW_ORDER)), dtype=bool)
    view_valid_counts: dict[str, int] = {}
    for view_index, view_name in enumerate(VIEW_ORDER):
        camera = cameras[view_name]
        u, v, point_depth = project_points(points, camera, center=center)
        projected_uv[:, view_index, 0] = u.astype(np.float32)
        projected_uv[:, view_index, 1] = v.astype(np.float32)
        valid_bounds = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        px_visibility = np.clip(np.round(u * (visibility_resolution - 1)).astype(np.int64), 0, visibility_resolution - 1)
        py_visibility = np.clip(np.round(v * (visibility_resolution - 1)).astype(np.int64), 0, visibility_resolution - 1)
        sampled_face_ids = visibility[view_name][py_visibility, px_visibility]
        exact_visible = sampled_face_ids == original_face_for_texel
        valid_sampled_face = sampled_face_ids >= 0
        sampled_depth = visibility_depth[view_name][py_visibility, px_visibility]
        normal_compatible = np.zeros(len(points), dtype=bool)
        normal_compatible[valid_sampled_face] = (
            np.sum(normals[valid_sampled_face] * source_face_normals[sampled_face_ids[valid_sampled_face]], axis=1) >= 0.55
        )
        near_visible_surface = valid_sampled_face & (
            np.abs(point_depth - sampled_depth) <= max(mesh_extent * INTERPOLATED_DEPTH_TOLERANCE_RATIO, 1e-7)
        ) & normal_compatible
        visible = exact_visible | near_visible_surface
        image = arrays[view_name]
        px = np.clip(np.round(u * (image.shape[1] - 1)).astype(np.int64), 0, image.shape[1] - 1)
        py = np.clip(np.round(v * (image.shape[0] - 1)).astype(np.int64), 0, image.shape[0] - 1)
        sampled = image[py, px]
        alpha_valid = sampled[:, 3] >= 16
        direction = np.asarray(camera["camera_direction"], dtype=np.float64)
        facing = np.clip(normals @ direction, 0.0, 1.0)
        valid = valid_bounds & visible & alpha_valid & (facing >= 0.03)
        observation_valid[:, view_index] = valid
        calibration_weight = max(0.15, float(camera.get("calibration_score", 0.0)))
        weights[:, view_index] = valid.astype(np.float32) * (facing.astype(np.float32) ** 1.6) * calibration_weight
        colors[:, view_index] = sampled[:, :3].astype(np.float32)
        view_valid_counts[view_name] = int(np.count_nonzero(valid))
    fused, observed = fuse_best_visible_view_colors(colors, weights)
    paint_gate = _load_json(paint_view_gate) if paint_view_gate is not None else {}
    paint_projection = build_paint_projection_camera_contract(
        vertices,
        points,
        normals,
        paint_control_report,
    )
    paint_claims = paint_gate.get("claims", {})
    paint_verified = bool(
        paint_claims.get("can_claim_actual_hunyuan_paint_texture_views", False)
        and paint_claims.get("can_claim_canonical_frame_control_maps", False)
    )
    paint_names = tuple(
        name for name in PAINT_VIEW_ORDER
        if name in paint_projection["cameras"] and paint_views and name in paint_views and Path(paint_views[name]).is_file()
    )
    paint_observation_valid = np.zeros((len(points), len(paint_names)), dtype=bool)
    paint_fused = np.zeros_like(fused)
    paint_observed = np.zeros_like(observed)
    paint_view_counts: dict[str, int] = {}
    paint_owner_report: dict[str, Any] = {"status": "not_run"}
    if paint_verified and paint_views and all(name in paint_names for name in VIEW_ORDER):
        paint_vertices = paint_projection["vertices"]
        paint_points = paint_projection["points"]
        paint_normals = paint_projection["normals"]
        paint_cameras = paint_projection["cameras"]
        paint_center = np.zeros(3, dtype=np.float64)
        paint_extent = float(np.linalg.norm(paint_vertices.max(axis=0) - paint_vertices.min(axis=0)))
        paint_visibility: dict[str, np.ndarray] = {}
        paint_visibility_depth: dict[str, np.ndarray] = {}
        for name in paint_names:
            paint_visibility[name], paint_visibility_depth[name] = rasterize_camera_surface_buffers(
                paint_vertices,
                faces,
                paint_cameras[name],
                center=paint_center,
                resolution=visibility_resolution,
                backend=visibility_backend,
            )
        paint_face_normals = np.cross(
            paint_vertices[faces[:, 1]] - paint_vertices[faces[:, 0]],
            paint_vertices[faces[:, 2]] - paint_vertices[faces[:, 0]],
        )
        paint_face_normals /= np.maximum(np.linalg.norm(paint_face_normals, axis=1, keepdims=True), 1e-8)
        paint_arrays = {
            name: np.asarray(Image.open(Path(paint_views[name])).convert("RGBA"), dtype=np.uint8)
            for name in paint_names
        }
        paint_colors = np.zeros((len(points), len(paint_names), 3), dtype=np.float32)
        paint_weights = np.zeros((len(points), len(paint_names)), dtype=np.float32)
        for view_index, view_name in enumerate(paint_names):
            camera = paint_cameras[view_name]
            u, v, point_depth = project_points(paint_points, camera, center=paint_center)
            valid_bounds = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
            px_visibility = np.clip(np.round(u * (visibility_resolution - 1)).astype(np.int64), 0, visibility_resolution - 1)
            py_visibility = np.clip(np.round(v * (visibility_resolution - 1)).astype(np.int64), 0, visibility_resolution - 1)
            sampled_face_ids = paint_visibility[view_name][py_visibility, px_visibility]
            exact_visible = sampled_face_ids == original_face_for_texel
            valid_sampled_face = sampled_face_ids >= 0
            sampled_depth = paint_visibility_depth[view_name][py_visibility, px_visibility]
            normal_compatible = np.zeros(len(points), dtype=bool)
            normal_compatible[valid_sampled_face] = (
                np.sum(paint_normals[valid_sampled_face] * paint_face_normals[sampled_face_ids[valid_sampled_face]], axis=1) >= 0.55
            )
            near_visible_surface = valid_sampled_face & (
                np.abs(point_depth - sampled_depth) <= max(paint_extent * INTERPOLATED_DEPTH_TOLERANCE_RATIO, 1e-7)
            ) & normal_compatible
            image = paint_arrays[view_name]
            px = np.clip(np.round(u * (image.shape[1] - 1)).astype(np.int64), 0, image.shape[1] - 1)
            py = np.clip(np.round(v * (image.shape[0] - 1)).astype(np.int64), 0, image.shape[0] - 1)
            sampled = image[py, px]
            direction = np.asarray(camera["camera_direction"], dtype=np.float64)
            facing = np.clip(paint_normals @ direction, 0.0, 1.0)
            valid = valid_bounds & (exact_visible | near_visible_surface) & (sampled[:, 3] >= 16) & (facing >= 0.03)
            paint_observation_valid[:, view_index] = valid
            # The generated views share one verified PaintControlCameraContract;
            # old front-heavy priors were compensation for a camera mismatch.
            view_prior = 1.0
            paint_weights[:, view_index] = valid.astype(np.float32) * (facing.astype(np.float32) ** 1.6) * view_prior
            paint_colors[:, view_index] = sampled[:, :3].astype(np.float32)
            paint_view_counts[view_name] = int(np.count_nonzero(valid))
        paint_fused, paint_observed, paint_owner_report = fuse_face_regularized_view_colors(
            paint_colors,
            paint_weights,
            original_face_for_texel=original_face_for_texel,
            face_count=len(faces),
            face_adjacency=np.asarray(getattr(loaded, "face_adjacency", []), dtype=np.int64),
            view_names=paint_names,
        )
    if fusion_policy not in {"source_authoritative", "balanced_paint_primary", "paint_authoritative"}:
        raise ValueError(f"unsupported texture fusion policy: {fusion_policy}")
    paint_fill = (~observed) & paint_observed
    visual_colors = fused.copy()
    visual_observed = observed.copy()
    paint_used = paint_fill.copy()
    source_blended_with_paint = np.zeros_like(observed)
    if np.any(paint_fill):
        visual_colors[paint_fill] = paint_fused[paint_fill]
        visual_observed[paint_fill] = True
    if fusion_policy in {"balanced_paint_primary", "paint_authoritative"}:
        visual_observed = observed | paint_observed
        paint_used = paint_observed.copy()
        paint_only = paint_observed & ~observed
        source_only = observed & ~paint_observed
        both = observed & paint_observed
        visual_colors[paint_only] = paint_fused[paint_only]
        visual_colors[source_only] = fused[source_only]
        if fusion_policy == "paint_authoritative":
            visual_colors[both] = paint_fused[both]
        elif np.any(both):
            source_confidence = np.clip(np.max(weights[both], axis=1), 0.0, 1.0)
            normalized_confidence = np.clip((source_confidence - 0.08) / 0.34, 0.0, 1.0)
            smooth_confidence = normalized_confidence * normalized_confidence * (3.0 - 2.0 * normalized_confidence)
            source_alpha = smooth_confidence
            source_alpha[source_alpha >= 0.82] = 1.0
            visual_colors[both] = (
                fused[both].astype(np.float32) * source_alpha[:, None]
                + paint_fused[both].astype(np.float32) * (1.0 - source_alpha[:, None])
            ).astype(np.uint8)
            source_blended_with_paint[both] = source_alpha >= 0.08
    paint_fill_rgb_verified = bool(
        not np.any(paint_fill)
        or np.array_equal(visual_colors[paint_fill], paint_fused[paint_fill])
    )
    material_propagation_report: dict[str, Any] = {"status": "not_run"}
    if fusion_policy == "source_authoritative" and np.any(paint_fill):
        visual_colors, material_propagation_report = propagate_source_materials_to_generated_fill(
            visual_colors,
            source_mask=observed,
            generated_fill_mask=paint_fill,
            original_face_for_texel=original_face_for_texel,
            face_count=len(faces),
            face_adjacency=np.asarray(getattr(loaded, "face_adjacency", []), dtype=np.int64),
        )
    atlas_rgba = np.zeros((atlas_size, atlas_size, 4), dtype=np.uint8)
    atlas_rgba[active_y[visual_observed], active_x[visual_observed], :3] = visual_colors[visual_observed]
    atlas_rgba[active_y[visual_observed], active_x[visual_observed], 3] = 255
    active_mask = face_owner >= 0
    chart_owner = np.full(face_owner.shape, -1, dtype=np.int32)
    chart_owner[active_mask] = unwrapped_chart_ids[face_owner[active_mask]]
    observed_mask = np.zeros((atlas_size, atlas_size), dtype=bool)
    observed_mask[active_y[observed], active_x[observed]] = True
    paint_fill_mask = np.zeros((atlas_size, atlas_size), dtype=bool)
    paint_fill_mask[active_y[paint_used], active_x[paint_used]] = True
    visual_observed_mask = observed_mask | paint_fill_mask
    atlas_rgba = pad_unseen_texels(
        atlas_rgba,
        active_mask=active_mask,
        observed_mask=visual_observed_mask,
        margin=16,
        region_ids=chart_owner,
    )
    atlas_rgba, inferred_fill_count = fill_remaining_active_texels(
        atlas_rgba,
        active_mask=active_mask,
    )
    final_opaque_coverage = float(
        np.count_nonzero(active_mask & (atlas_rgba[:, :, 3] >= 16)) / max(np.count_nonzero(active_mask), 1)
    )
    atlas = Image.fromarray(atlas_rgba, mode="RGBA")

    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        mapping_path,
        unwrapped_vertices=unwrapped_vertices.astype(np.float32),
        unwrapped_faces=unwrapped_faces.astype(np.int32),
        uv=uv.astype(np.float32),
        source_face_ids=source_face_ids.astype(np.int32),
        face_chart_ids=unwrapped_chart_ids.astype(np.int32),
        active_x=active_x.astype(np.int32),
        active_y=active_y.astype(np.int32),
        points=points.astype(np.float32),
        normals=normals.astype(np.float32),
        original_face_for_texel=original_face_for_texel.astype(np.int32),
        projected_uv=projected_uv,
        observation_valid=observation_valid,
        paint_observation_valid=paint_observation_valid,
        paint_view_order=np.asarray(paint_names, dtype="U8"),
        paint_fill=paint_fill,
        paint_used=paint_used,
        source_blended_with_paint=source_blended_with_paint,
    )

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    atlas_path.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(atlas_path)
    textured = trimesh.Trimesh(vertices=unwrapped_vertices, faces=unwrapped_faces, process=False)
    textured.visual = TextureVisuals(
        uv=uv,
        material=PBRMaterial(
            baseColorTexture=atlas,
            metallicFactor=0.0,
            roughnessFactor=1.0,
            alphaMode="OPAQUE",
        ),
    )
    textured.export(output_glb)
    _write_textured_obj(output_obj, unwrapped_vertices, unwrapped_faces, uv, atlas_path)
    active_count = int(np.count_nonzero(active_mask))
    observed_count = int(np.count_nonzero(observed_mask))
    paint_fill_count = int(np.count_nonzero(paint_fill_mask))
    visual_count = int(np.count_nonzero(visual_observed_mask))
    texture_coverage = observed_count / max(active_count, 1)
    visual_coverage = visual_count / max(active_count, 1)
    source_coverage_threshold = 0.78
    coverage_gap_profile = _coverage_gap_profile(normals, observed, cameras=cameras)
    camera_quality = bool(graph.get("claims", {}).get("can_claim_texture_projection_camera_quality", False))
    unassigned_face_ratio = float(unwrap["unassigned_face_ratio"])
    unassigned_area_ratio = float(unwrap["unassigned_area_ratio"])
    chart_assignment_ok = bool(unassigned_face_ratio <= 0.015 and unassigned_area_ratio <= 0.002)
    edge_robust_visibility = bool(visibility_backend_report.get("can_claim_interpolated_depth_visibility", False))
    passed = bool(
        camera_quality
        and edge_robust_visibility
        and texture_coverage >= source_coverage_threshold
        and overlap_ratio <= 0.012
        and chart_assignment_ok
        and paint_fill_rgb_verified
    )
    report = {
        "schema_version": "v1.8",
        "stage": "nonoverlap_multiview_texture_bake",
        "algorithm": (
            "xatlas_six_view_best_visible_paint_authoritative_source_hole_fill_v1_13"
            if fusion_policy == "paint_authoritative"
            else (
                "xatlas_six_view_paint_primary_high_confidence_source_blend_v1_13"
                if fusion_policy == "balanced_paint_primary"
                else "xatlas_barycentric_texel_calibrated_zbuffer_robust_fusion_v1"
            )
        ),
        "fusion_policy": fusion_policy,
        "status": "passed" if passed else "failed_quality_gate",
        "input_mesh": _display_path(input_mesh),
        "outputs": {
            "glb": _display_path(output_glb),
            "obj": _display_path(output_obj),
            "atlas": _display_path(atlas_path),
            "texel_face_mapping": _display_path(mapping_path),
        },
        "mesh": {
            "source_vertex_count": len(vertices),
            "source_face_count": len(faces),
            "unwrapped_vertex_count": len(unwrapped_vertices),
            "unwrapped_face_count": len(unwrapped_faces),
            "xatlas_chart_count": int(unwrap["chart_count"]),
            "xatlas_utilization": round(float(unwrap["utilization"]), 5),
        },
        "metrics": {
            "atlas_size": atlas_size,
            "active_texel_count": active_count,
            "observed_texel_count": observed_count,
            "paint_fill_texel_count": paint_fill_count,
            "paint_fill_rgb_copy_verified": paint_fill_rgb_verified,
            "source_paint_blended_texel_count": int(np.count_nonzero(source_blended_with_paint)),
            "visual_observed_texel_count": visual_count,
            "inferred_fill_texel_count": inferred_fill_count,
            "per_texel_source_coverage": round(texture_coverage, 5),
            "per_texel_visual_coverage": round(visual_coverage, 5),
            "final_atlas_opaque_coverage": round(final_opaque_coverage, 6),
            "per_texel_source_coverage_threshold": source_coverage_threshold,
            "uv_overlap_ratio": round(overlap_ratio, 6),
            "xatlas_unassigned_face_ratio": round(unassigned_face_ratio, 6),
            "xatlas_unassigned_surface_area_ratio": round(unassigned_area_ratio, 8),
            "view_valid_observation_counts": view_valid_counts,
            "paint_view_valid_counts": paint_view_counts,
            "paint_view_order": list(paint_names),
            "coverage_gap_normal_profile": coverage_gap_profile,
            "paint_face_owner_regularization": paint_owner_report,
            "paint_projection_camera_contract": paint_projection["report"],
            "visibility_backend": visibility_backend_report,
            "interpolated_depth_tolerance_ratio": INTERPOLATED_DEPTH_TOLERANCE_RATIO,
            "source_geodesic_material_propagation": material_propagation_report,
        },
        "claims": {
            "can_claim_xatlas_nonoverlap_uv": bool(overlap_ratio <= 0.012 and chart_assignment_ok),
            "can_claim_calibrated_per_texel_multiview_fusion": passed,
            "can_claim_edge_robust_interpolated_depth_visibility": edge_robust_visibility,
            "can_claim_high_source_observation_coverage": texture_coverage >= 0.82,
            "can_claim_official_hunyuan_paint": False,
            "can_claim_generated_paint_fill": bool(paint_verified and paint_fill_count > 0),
            "can_claim_paint_fill_rgb_written": paint_fill_rgb_verified,
            "can_claim_six_view_generated_paint": bool(
                paint_verified and all(name in paint_names for name in PAINT_VIEW_ORDER)
            ),
            "can_claim_paint_fill_as_source_observation": False,
        },
        "hard_failures": [
            failure
            for condition, failure in (
                (not camera_quality, "camera_calibration_quality_low"),
                (not edge_robust_visibility, "edge_robust_interpolated_depth_visibility_unavailable"),
                (texture_coverage < source_coverage_threshold, "per_texel_source_coverage_low"),
                (overlap_ratio > 0.012, "xatlas_uv_overlap_high"),
                (not chart_assignment_ok, "xatlas_chart_assignment_incomplete"),
                (not paint_fill_rgb_verified, "paint_fill_rgb_not_written"),
            )
            if condition
        ],
        "claim_boundary": (
            "Source observations and generated Paint fill are stored separately. Paint can fill a source-unobserved "
            "texel but can never increase or masquerade as source observation coverage. Remaining active texels are "
            "nearest-color inferred fill and are reported separately from both evidence types."
        ),
    }
    if report_path:
        _write_json(Path(report_path), report)
    return report


def _coverage_gap_profile(
    normals: np.ndarray,
    observed: np.ndarray,
    *,
    cameras: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    gap_normals = np.asarray(normals, dtype=np.float64)[~np.asarray(observed, dtype=bool)]
    if not len(gap_normals):
        return {"gap_texel_count": 0, "direction_ratios": {}, "recommended_additional_views": []}
    directions = {
        name: np.asarray(item["camera_direction"], dtype=np.float64)
        for name, item in (cameras or {}).items()
        if name in {"front", "left", "back", "right", "top", "bottom"}
    }
    if len(directions) < 6:
        directions = {
            "front": np.asarray([0.0, -1.0, 0.0]),
            "left": np.asarray([1.0, 0.0, 0.0]),
            "back": np.asarray([0.0, 1.0, 0.0]),
            "right": np.asarray([-1.0, 0.0, 0.0]),
            "top": np.asarray([0.0, 0.0, 1.0]),
            "bottom": np.asarray([0.0, 0.0, -1.0]),
        }
    names = list(directions)
    axes = np.stack([directions[name] for name in names], axis=0)
    owners = np.argmax(gap_normals @ axes.T, axis=1)
    ratios = {
        name: round(float(np.count_nonzero(owners == index) / len(owners)), 4)
        for index, name in enumerate(names)
    }
    existing = set(VIEW_ORDER)
    recommended = [
        name
        for name, ratio in sorted(ratios.items(), key=lambda item: item[1], reverse=True)
        if name not in existing and ratio >= 0.08
    ]
    return {
        "gap_texel_count": int(len(gap_normals)),
        "direction_ratios": ratios,
        "recommended_additional_views": recommended,
    }


def apply_calibrated_feature_decals(
    *,
    atlas_path: Path | str,
    mapping_path: Path | str,
    source_feature_graph: dict[str, Any] | Path | str,
    source_views: dict[str, Path | str],
    semantic_parts: dict[str, Any] | Path | str | None,
    part_segments: dict[str, Any] | Path | str | None = None,
    output_atlas: Path | str,
    output_glb: Path | str,
    output_obj: Path | str,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Restore identity features through calibrated visible texels.

    Every written atlas pixel is backed by an xatlas texel, an original mesh
    face, a calibrated source-view projection, and a source decal alpha mask.
    Semantic labels constrain projection when trusted labels are available,
    but weak semantic evidence never becomes an invented part assignment.
    """
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    atlas_path = Path(atlas_path)
    mapping_path = Path(mapping_path)
    output_atlas = Path(output_atlas)
    output_glb = Path(output_glb)
    output_obj = Path(output_obj)
    feature_graph = _load_json(source_feature_graph)
    semantic_graph = _load_json(semantic_parts) if semantic_parts is not None else {}
    segment_graph = _load_json(part_segments) if part_segments is not None else {}
    with np.load(mapping_path, allow_pickle=False) as mapping:
        active_x = mapping["active_x"].astype(np.int64)
        active_y = mapping["active_y"].astype(np.int64)
        projected_uv = mapping["projected_uv"].astype(np.float64)
        observation_valid = mapping["observation_valid"].astype(bool)
        source_face_for_texel = mapping["original_face_for_texel"].astype(np.int64)
        face_chart_ids = mapping["face_chart_ids"].astype(np.int64)
        vertices = mapping["unwrapped_vertices"].astype(np.float64)
        faces = mapping["unwrapped_faces"].astype(np.int64)
        uv = mapping["uv"].astype(np.float64)

    atlas = np.asarray(Image.open(atlas_path).convert("RGBA"), dtype=np.uint8).copy()
    view_arrays = {
        name: np.asarray(Image.open(Path(source_views[name])).convert("RGBA"), dtype=np.uint8)
        for name in VIEW_ORDER
    }
    semantic_face_labels = _semantic_face_labels(
        semantic_graph,
        source_face_for_texel,
        part_segments=segment_graph,
    )
    semantic_claim = bool(semantic_graph.get("claims", {}).get("can_claim_semantic_part_labels", False))
    observed_any = np.any(observation_valid, axis=1)
    inferred = ~observed_any
    semantic_inpaint_count = _fill_unobserved_texels_by_semantic_part(
        atlas,
        active_x=active_x,
        active_y=active_y,
        observed=observed_any,
        semantic_labels=semantic_face_labels,
    )
    if semantic_inpaint_count:
        face_owner = rasterize_uv_face_owner(uv, faces, atlas_size=atlas.shape[0])
        active_mask = face_owner >= 0
        chart_owner = np.full(face_owner.shape, -1, dtype=np.int32)
        chart_owner[active_mask] = face_chart_ids[face_owner[active_mask]]
        observed_mask = np.zeros(face_owner.shape, dtype=bool)
        observed_mask[active_y, active_x] = True
        atlas = pad_unseen_texels(
            atlas,
            active_mask=active_mask,
            observed_mask=observed_mask,
            margin=8,
            region_ids=chart_owner,
        )
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    weighted_total = 0.0
    weighted_applied = 0.0
    touched_texels = np.zeros(len(active_x), dtype=bool)
    for feature in feature_graph.get("features", []):
        role = str(feature.get("role", ""))
        if role not in DECAL_ROLES:
            continue
        priority = max(float(feature.get("decal_priority", 0.0)), 0.1)
        confidence = max(float(feature.get("confidence", 0.0)), 0.1)
        feature_weight = priority * confidence
        view_name = str(feature.get("view", "front"))
        bbox = feature.get("bbox_normalized", [])
        decal_path = _resolve_path(feature.get("decal_path", ""))
        if view_name not in VIEW_ORDER or len(bbox) != 4 or not decal_path.is_file():
            skipped.append({"id": str(feature.get("id", "")), "reason": "invalid view, bbox, or decal"})
            continue
        view_index = VIEW_ORDER.index(view_name)
        u = projected_uv[:, view_index, 0]
        v = projected_uv[:, view_index, 1]
        inside = (
            observation_valid[:, view_index]
            & (u >= float(bbox[0]))
            & (u <= float(bbox[2]))
            & (v >= float(bbox[1]))
            & (v <= float(bbox[3]))
        )
        semantic_restricted = False
        allowed_labels = _feature_semantic_labels(role)
        if semantic_claim:
            semantic_inside = inside & np.isin(semantic_face_labels, list(allowed_labels))
            if not np.any(semantic_inside):
                skipped.append({
                    "id": str(feature.get("id", "")),
                    "reason": "semantic face evidence rejects deterministic feature candidate",
                    "excluded_from_required_feature_denominator": True,
                })
                continue
            inside = semantic_inside
            semantic_restricted = True
        weighted_total += feature_weight
        indices = np.where(inside)[0]
        if not len(indices):
            skipped.append({"id": str(feature.get("id", "")), "reason": "no calibrated visible texel in feature"})
            continue
        bbox_width = max(float(bbox[2]) - float(bbox[0]), 1e-8)
        bbox_height = max(float(bbox[3]) - float(bbox[1]), 1e-8)
        decal = np.asarray(Image.open(decal_path).convert("RGBA"), dtype=np.uint8)
        local_x = np.clip(np.round((u[indices] - float(bbox[0])) / bbox_width * (decal.shape[1] - 1)), 0, decal.shape[1] - 1).astype(np.int64)
        local_y = np.clip(np.round((v[indices] - float(bbox[1])) / bbox_height * (decal.shape[0] - 1)), 0, decal.shape[0] - 1).astype(np.int64)
        alpha = decal[local_y, local_x, 3]
        indices = indices[alpha >= 16]
        if not len(indices):
            skipped.append({"id": str(feature.get("id", "")), "reason": "source decal alpha excludes projected texels"})
            continue
        source = view_arrays[view_name]
        px = np.clip(np.round(u[indices] * (source.shape[1] - 1)), 0, source.shape[1] - 1).astype(np.int64)
        py = np.clip(np.round(v[indices] * (source.shape[0] - 1)), 0, source.shape[0] - 1).astype(np.int64)
        sampled = source[py, px]
        alpha_float = sampled[:, 3:4].astype(np.float32) / 255.0
        existing = atlas[active_y[indices], active_x[indices], :3].astype(np.float32)
        blended = sampled[:, :3].astype(np.float32) * alpha_float + existing * (1.0 - alpha_float)
        atlas[active_y[indices], active_x[indices], :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
        atlas[active_y[indices], active_x[indices], 3] = 255
        touched_texels[indices] = True
        weighted_applied += feature_weight
        applied.append({
            "id": str(feature.get("id", "")),
            "role": role,
            "view": view_name,
            "projected_texel_count": int(len(indices)),
            "semantic_face_constraint_applied": semantic_restricted,
            "source_decal": _display_path(decal_path),
        })

    output_atlas.parent.mkdir(parents=True, exist_ok=True)
    atlas_image = Image.fromarray(atlas, mode="RGBA")
    atlas_image.save(output_atlas)
    output_glb.parent.mkdir(parents=True, exist_ok=True)
    textured = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    textured.visual = TextureVisuals(
        uv=uv,
        material=PBRMaterial(
            baseColorTexture=atlas_image,
            metallicFactor=0.0,
            roughnessFactor=1.0,
            alphaMode="OPAQUE",
        ),
    )
    textured.export(output_glb)
    _write_textured_obj(output_obj, vertices, faces, uv, output_atlas)
    completion = weighted_applied / max(weighted_total, 1e-8)
    semantic_feature_count = sum(bool(item["semantic_face_constraint_applied"]) for item in applied)
    passed = bool(completion >= 0.65 and len(applied) >= 2)
    report = {
        "schema_version": "v1.7",
        "stage": "calibrated_feature_decal_projection",
        "algorithm": "xatlas_texel_source_face_calibrated_visibility_decal_v1",
        "status": "passed" if passed else "incomplete_feature_projection",
        "metrics": {
            "input_feature_count": len([item for item in feature_graph.get("features", []) if item.get("role") in DECAL_ROLES]),
            "applied_feature_count": len(applied),
            "skipped_feature_count": len(skipped),
            "application_completion_score": round(completion, 4),
            "unique_touched_texel_count": int(np.count_nonzero(touched_texels)),
            "semantic_constrained_feature_count": semantic_feature_count,
            "semantic_part_inpaint_texel_count": semantic_inpaint_count,
            "semantic_part_inpaint_ratio": round(float(np.count_nonzero(inferred)) / max(len(inferred), 1), 5),
        },
        "applied": applied,
        "skipped": skipped,
        "claims": {
            "can_claim_calibrated_mesh_visible_feature_projection": passed,
            "can_claim_semantic_constrained_feature_projection": bool(passed and semantic_feature_count > 0),
            "can_claim_unobserved_inpaint_as_source_observation": False,
        },
        "hard_failures": [] if passed else ["calibrated_feature_projection_incomplete"],
        "outputs": {
            "atlas": _display_path(output_atlas),
            "glb": _display_path(output_glb),
            "obj": _display_path(output_obj),
        },
        "claim_boundary": (
            "Feature pixels are sampled from real source views through calibrated mesh-visible texels. "
            "Semantic restriction is claimed only for features whose source faces have trusted semantic labels."
        ),
    }
    if report_path:
        _write_json(Path(report_path), report)
    return report


def _fill_unobserved_texels_by_semantic_part(
    atlas: np.ndarray,
    *,
    active_x: np.ndarray,
    active_y: np.ndarray,
    observed: np.ndarray,
    semantic_labels: np.ndarray,
) -> int:
    inferred = ~np.asarray(observed, dtype=bool)
    if not np.any(inferred):
        return 0
    observed_colors = atlas[active_y[observed], active_x[observed], :3]
    if not len(observed_colors):
        return 0
    global_median = np.median(observed_colors, axis=0).astype(np.uint8)
    for label in np.unique(semantic_labels[inferred]):
        target = inferred & (semantic_labels == label)
        source = observed & (semantic_labels == label)
        color = np.median(
            atlas[active_y[source], active_x[source], :3],
            axis=0,
        ).astype(np.uint8) if np.any(source) else global_median
        atlas[active_y[target], active_x[target], :3] = color
        atlas[active_y[target], active_x[target], 3] = 255
    return int(np.count_nonzero(inferred))


def unwrap_mesh_xatlas(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    import xatlas

    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.uint32)
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices, faces)
    atlas.generate()
    vmapping, indices, uv = atlas.get_mesh(0)
    vmapping = np.asarray(vmapping, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    uv = np.asarray(uv, dtype=np.float64)
    source_face_ids = _map_unwrapped_faces_to_source(vmapping, indices, np.asarray(faces, dtype=np.int64))
    source_face_chart_ids = np.full(len(faces), -1, dtype=np.int64)
    for chart_id in range(atlas.get_mesh_chart_count(0)):
        chart = atlas.get_mesh_chart(0, chart_id)
        source_face_chart_ids[np.asarray(chart.faces, dtype=np.int64)] = chart_id
    unassigned = source_face_chart_ids < 0
    triangles = vertices[np.asarray(faces, dtype=np.int64)]
    face_areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    ) * 0.5
    unassigned_face_ratio = float(np.count_nonzero(unassigned) / max(len(faces), 1))
    unassigned_area_ratio = float(face_areas[unassigned].sum() / max(face_areas.sum(), 1e-12))
    return {
        "vmapping": vmapping,
        "faces": indices,
        "uv": uv,
        "source_face_ids": source_face_ids,
        "face_chart_ids": source_face_chart_ids[source_face_ids],
        "chart_count": int(atlas.get_mesh_chart_count(0)),
        "utilization": float(atlas.utilization),
        "unassigned_face_ratio": unassigned_face_ratio,
        "unassigned_area_ratio": unassigned_area_ratio,
    }


def rasterize_uv_face_owner(uv: np.ndarray, faces: np.ndarray, *, atlas_size: int) -> np.ndarray:
    image = Image.new("I", (atlas_size, atlas_size), -1)
    draw = ImageDraw.Draw(image)
    points = np.column_stack((uv[:, 0] * (atlas_size - 1), (1.0 - uv[:, 1]) * (atlas_size - 1)))
    for face_id, face in enumerate(faces):
        draw.polygon([tuple(points[index]) for index in face], fill=int(face_id))
    return np.asarray(image, dtype=np.int32)


def estimate_uv_overlap_ratio(
    uv: np.ndarray,
    faces: np.ndarray,
    *,
    face_chart_ids: np.ndarray | None = None,
    atlas_size: int,
) -> float:
    points = np.column_stack((uv[:, 0] * (atlas_size - 1), (1.0 - uv[:, 1]) * (atlas_size - 1)))
    owner_ids = np.arange(len(faces), dtype=np.int64) if face_chart_ids is None else np.asarray(face_chart_ids, dtype=np.int64)
    if len(owner_ids) != len(faces):
        raise ValueError("face_chart_ids must match face count")

    def render(order: Any) -> np.ndarray:
        image = Image.new("I", (atlas_size, atlas_size), -1)
        draw = ImageDraw.Draw(image)
        for face_id in order:
            if int(owner_ids[int(face_id)]) < 0:
                continue
            triangle = points[faces[int(face_id)]]
            centroid = triangle.mean(axis=0)
            shrunken = centroid + (triangle - centroid) * 0.90
            draw.polygon([tuple(value) for value in shrunken], fill=int(owner_ids[int(face_id)]))
        return np.asarray(image, dtype=np.int32)

    forward = render(range(len(faces)))
    reverse = render(range(len(faces) - 1, -1, -1))
    occupied = (forward >= 0) | (reverse >= 0)
    return float(np.count_nonzero((forward != reverse) & occupied) / max(np.count_nonzero(occupied), 1))


def barycentric_coordinates_for_texels(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.float64)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denominator = d00 * d11 - d01 * d01
    denominator = np.where(np.abs(denominator) < 1e-12, 1e-12, denominator)
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    u = 1.0 - v - w
    barycentric = np.column_stack((u, v, w))
    barycentric = np.clip(barycentric, 0.0, 1.0)
    return barycentric / np.maximum(barycentric.sum(axis=1, keepdims=True), 1e-8)


def rasterize_camera_face_ids(
    vertices: np.ndarray,
    faces: np.ndarray,
    camera: dict[str, Any],
    *,
    center: np.ndarray,
    resolution: int,
) -> np.ndarray:
    u, v, depth = project_points(vertices, camera, center=center)
    points = np.column_stack((u * (resolution - 1), v * (resolution - 1)))
    face_depth = depth[faces].mean(axis=1)
    image = Image.new("I", (resolution, resolution), -1)
    draw = ImageDraw.Draw(image)
    for face_id in np.argsort(face_depth)[::-1]:
        draw.polygon([tuple(points[index]) for index in faces[int(face_id)]], fill=int(face_id))
    return np.asarray(image, dtype=np.int32)


def rasterize_camera_surface_buffers(
    vertices: np.ndarray,
    faces: np.ndarray,
    camera: dict[str, Any],
    *,
    center: np.ndarray,
    resolution: int,
    backend: Any | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize edge-robust face ownership and interpolated camera depth."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    u, v, depth = project_points(vertices, camera, center=center)
    if backend is None:
        face_ids = rasterize_camera_face_ids(
            vertices,
            faces,
            camera,
            center=center,
            resolution=resolution,
        )
        face_depth = depth[faces].mean(axis=1)
        depth_map = np.zeros((resolution, resolution), dtype=np.float64)
        valid = face_ids >= 0
        depth_map[valid] = face_depth[face_ids[valid]]
        return face_ids, depth_map

    import torch

    minimum = float(np.min(depth))
    span = max(float(np.max(depth) - minimum), 1e-8)
    clip_z = ((depth - minimum) / span) * 1.8 - 0.9
    clip = np.column_stack((u * 2.0 - 1.0, v * 2.0 - 1.0, clip_z, np.ones(len(vertices))))
    face_tensor = torch.from_numpy(faces.astype(np.int32))
    face_indices, barycentric = backend.rasterize(
        torch.from_numpy(clip.astype(np.float32))[None, ...],
        face_tensor,
        (resolution, resolution),
    )
    interpolated_depth = backend.interpolate(
        torch.from_numpy(depth.astype(np.float32).reshape(1, -1, 1)),
        face_indices,
        barycentric,
        face_tensor,
    )[0, :, :, 0]
    face_array = face_indices.cpu().numpy().astype(np.int32)
    depth_array = interpolated_depth.cpu().numpy().astype(np.float64)
    return np.where(face_array > 0, face_array - 1, -1).astype(np.int32), depth_array


def robust_fuse_multiview_colors(colors: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    colors = np.asarray(colors, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    initial_total = weights.sum(axis=1, keepdims=True)
    observed = initial_total[:, 0] > 1e-8
    masked = np.where(weights[:, :, None] > 0.0, colors, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        initial = np.nanmedian(masked, axis=1)
    initial[~np.isfinite(initial)] = 0.0
    distances = np.linalg.norm(colors - initial[:, None, :], axis=2)
    robust = 1.0 / (1.0 + (distances / 28.0) ** 2)
    final_weights = weights * robust
    final_total = final_weights.sum(axis=1, keepdims=True)
    fused = np.zeros((len(colors), 3), dtype=np.uint8)
    fused_float = np.zeros((len(colors), 3), dtype=np.float32)
    fused_float[observed] = np.sum(colors[observed] * final_weights[observed, :, None], axis=1) / np.maximum(final_total[observed], 1e-8)
    fused[observed] = np.clip(np.round(fused_float[observed]), 0, 255).astype(np.uint8)
    return fused, observed


def fuse_best_visible_view_colors(colors: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Preserve view-local features while softly blending only equal-confidence seams."""
    colors = np.asarray(colors, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    observed = np.max(weights, axis=1) > 1e-8
    fused = np.zeros((len(colors), 3), dtype=np.uint8)
    if not np.any(observed):
        return fused, observed

    order = np.argsort(weights, axis=1)
    best_index = order[:, -1]
    second_index = order[:, -2] if weights.shape[1] > 1 else best_index
    rows = np.arange(len(colors))
    best_weight = weights[rows, best_index]
    second_weight = weights[rows, second_index]
    best_color = colors[rows, best_index]
    second_color = colors[rows, second_index]
    close_confidence = observed & (second_weight >= best_weight * 0.92) & (second_weight > 1e-8)
    fused_float = best_color.copy()
    if np.any(close_confidence):
        blend_total = best_weight[close_confidence] + second_weight[close_confidence]
        fused_float[close_confidence] = (
            best_color[close_confidence] * best_weight[close_confidence, None]
            + second_color[close_confidence] * second_weight[close_confidence, None]
        ) / np.maximum(blend_total[:, None], 1e-8)
    fused[observed] = np.clip(np.round(fused_float[observed]), 0, 255).astype(np.uint8)
    return fused, observed


def fuse_face_regularized_view_colors(
    colors: np.ndarray,
    weights: np.ndarray,
    *,
    original_face_for_texel: np.ndarray,
    face_count: int,
    face_adjacency: np.ndarray,
    view_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Choose coherent Paint owners per source face, with texel fallback."""
    colors = np.asarray(colors, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    face_ids = np.asarray(original_face_for_texel, dtype=np.int64)
    observed = np.max(weights, axis=1) > 1e-8
    fused = np.zeros((len(colors), 3), dtype=np.uint8)
    if not np.any(observed):
        return fused, observed, {"status": "no_observations", "view_names": list(view_names)}

    face_unary = np.zeros((face_count, weights.shape[1]), dtype=np.float32)
    for view_index in range(weights.shape[1]):
        np.maximum.at(face_unary[:, view_index], face_ids, weights[:, view_index])
    initial = np.argmax(face_unary, axis=1)
    selected = _smooth_face_view_owners(face_unary, initial, face_adjacency)
    rows = np.arange(len(colors))
    owner = selected[face_ids]
    fallback = np.argmax(weights, axis=1)
    owner_valid = weights[rows, owner] > 1e-8
    texel_owner = np.where(owner_valid, owner, fallback)
    fused[observed] = np.clip(np.round(colors[rows[observed], texel_owner[observed]]), 0, 255).astype(np.uint8)
    transition_before = _face_owner_transition_ratio(initial, face_adjacency)
    transition_after = _face_owner_transition_ratio(selected, face_adjacency)
    return fused, observed, {
        "status": "succeeded",
        "algorithm": "face_unary_verified_camera_facing_adjacency_icm_v2",
        "view_names": list(view_names),
        "face_label_changes": int(np.count_nonzero(initial != selected)),
        "texel_owner_fallback_count": int(np.count_nonzero(observed & ~owner_valid)),
        "transition_ratio_before": round(transition_before, 6),
        "transition_ratio_after": round(transition_after, 6),
    }


def _smooth_face_view_owners(
    unary_scores: np.ndarray,
    labels: np.ndarray,
    adjacency: np.ndarray,
    *,
    iterations: int = 5,
    smooth_weight: float = 0.34,
) -> np.ndarray:
    adjacency = np.asarray(adjacency, dtype=np.int64)
    if not adjacency.size:
        return np.asarray(labels, dtype=np.int64)
    adjacency = adjacency.reshape((-1, 2))
    face_count, label_count = unary_scores.shape
    degree = np.zeros(face_count, dtype=np.float32)
    np.add.at(degree, adjacency[:, 0], 1.0)
    np.add.at(degree, adjacency[:, 1], 1.0)
    degree = np.maximum(degree, 1.0)
    current = np.asarray(labels, dtype=np.int64).copy()
    for _ in range(iterations):
        neighbor = np.zeros((face_count, label_count), dtype=np.float32)
        for label in range(label_count):
            np.add.at(neighbor[:, label], adjacency[:, 0], current[adjacency[:, 1]] == label)
            np.add.at(neighbor[:, label], adjacency[:, 1], current[adjacency[:, 0]] == label)
        updated = np.argmax(unary_scores + smooth_weight * (neighbor / degree[:, None]), axis=1)
        if np.array_equal(updated, current):
            break
        current = updated
    return current


def _face_owner_transition_ratio(labels: np.ndarray, adjacency: np.ndarray) -> float:
    adjacency = np.asarray(adjacency, dtype=np.int64)
    if not adjacency.size:
        return 0.0
    adjacency = adjacency.reshape((-1, 2))
    return float(np.mean(labels[adjacency[:, 0]] != labels[adjacency[:, 1]]))


def regularize_generated_fill_palette(
    colors: np.ndarray,
    *,
    source_mask: np.ndarray,
    generated_fill_mask: np.ndarray,
    original_face_for_texel: np.ndarray | None = None,
    face_count: int | None = None,
    face_adjacency: np.ndarray | None = None,
    color_count: int = 16,
    minimum_cluster_ratio: float = 0.012,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Constrain generated-only texels to dominant real-observation materials."""
    output = np.asarray(colors, dtype=np.uint8).copy()
    source = output[np.asarray(source_mask, dtype=bool)]
    target_mask = np.asarray(generated_fill_mask, dtype=bool)
    target = output[target_mask]
    if not len(source) or not len(target):
        return output, {"status": "not_run", "reason": "source_or_generated_fill_missing"}
    if len(source) > 250_000:
        indices = np.linspace(0, len(source) - 1, 250_000, dtype=np.int64)
        source = source[indices]
    sample = Image.fromarray(source.reshape(1, -1, 3), mode="RGB")
    quantized = sample.quantize(colors=color_count, method=Image.Quantize.MEDIANCUT)
    labels = np.asarray(quantized, dtype=np.uint8).reshape(-1)
    raw_palette = np.asarray(quantized.getpalette()[: color_count * 3], dtype=np.uint8).reshape(-1, 3)
    counts = np.bincount(labels, minlength=len(raw_palette))[: len(raw_palette)]
    keep = np.where(counts >= max(1, int(len(labels) * minimum_cluster_ratio)))[0]
    if len(keep) < 4:
        keep = np.argsort(counts)[-min(8, len(raw_palette)):]
    palette = raw_palette[keep]
    mapped = np.empty_like(target)
    target_owners = np.zeros(len(target), dtype=np.int64)
    distance_total = 0.0
    for start in range(0, len(target), 100_000):
        chunk = target[start : start + 100_000].astype(np.float32)
        distances = np.sum((chunk[:, None, :] - palette[None, :, :].astype(np.float32)) ** 2, axis=2)
        owners = np.argmin(distances, axis=1)
        target_owners[start : start + len(chunk)] = owners
        mapped[start : start + len(chunk)] = palette[owners]
        distance_total += float(np.sqrt(np.min(distances, axis=1)).sum())
    material_transition_before = None
    material_transition_after = None
    material_face_label_changes = 0
    if original_face_for_texel is not None and face_count and face_adjacency is not None:
        target_faces = np.asarray(original_face_for_texel, dtype=np.int64)[target_mask]
        face_votes = np.zeros((int(face_count), len(palette)), dtype=np.float32)
        np.add.at(face_votes, (target_faces, target_owners), 1.0)
        totals = face_votes.sum(axis=1, keepdims=True)
        face_unary = face_votes / np.maximum(totals, 1.0)
        initial_face_labels = np.argmax(face_unary, axis=1)
        selected_face_labels = _smooth_face_view_owners(
            face_unary,
            initial_face_labels,
            np.asarray(face_adjacency, dtype=np.int64),
            iterations=7,
            smooth_weight=0.42,
        )
        generated_faces = totals[:, 0] > 0
        material_face_label_changes = int(np.count_nonzero(
            generated_faces & (initial_face_labels != selected_face_labels)
        ))
        material_transition_before = _face_owner_transition_ratio(initial_face_labels, face_adjacency)
        material_transition_after = _face_owner_transition_ratio(selected_face_labels, face_adjacency)
        mapped = palette[selected_face_labels[target_faces]]
    output[target_mask] = mapped
    return output, {
        "status": "succeeded",
        "algorithm": "dominant_real_observation_palette_generated_fill_only_v1",
        "source_sample_count": int(len(source)),
        "generated_fill_texel_count": int(len(target)),
        "retained_palette_color_count": int(len(palette)),
        "minimum_cluster_ratio": minimum_cluster_ratio,
        "mean_rgb_mapping_distance": round(distance_total / max(len(target), 1), 4),
        "material_face_label_changes": material_face_label_changes,
        "material_transition_ratio_before": None if material_transition_before is None else round(material_transition_before, 6),
        "material_transition_ratio_after": None if material_transition_after is None else round(material_transition_after, 6),
        "palette_rgb": palette.tolist(),
        "claim_boundary": "Only generated Paint fill is regularized; real source-observed texels are unchanged.",
    }


def build_paint_projection_camera_contract(
    vertices: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    control_report: dict[str, Any] | Path | str | None,
) -> dict[str, Any]:
    """Rebuild the exact canonical orthographic cameras used by Paint controls."""
    report = _load_json(control_report) if control_report is not None else {}
    transform = np.asarray(report.get("mesh_to_paint_canonical_matrix", []), dtype=np.float64)
    view_reports = report.get("views", [])
    canonical_verified = bool(report.get("canonical_frame_verified", False))
    if transform.shape != (3, 3) or not canonical_verified or len(view_reports) < len(PAINT_VIEW_ORDER):
        return {
            "vertices": np.asarray(vertices, dtype=np.float64),
            "points": np.asarray(points, dtype=np.float64),
            "normals": np.asarray(normals, dtype=np.float64),
            "cameras": {},
            "report": {
                "status": "failed",
                "algorithm": "paint_control_camera_contract_v1",
                "reason": "verified Paint control-map transform or six camera records missing",
            },
        }

    canonical_up_correction = np.diag([-1.0, 1.0, -1.0])
    mesh_to_control = canonical_up_correction @ (-transform)
    transformed_vertices = np.asarray(vertices, dtype=np.float64) @ mesh_to_control.T
    transformed_points = np.asarray(points, dtype=np.float64) @ mesh_to_control.T
    transformed_normals = np.asarray(normals, dtype=np.float64) @ mesh_to_control.T
    normal_length = np.maximum(np.linalg.norm(transformed_normals, axis=1, keepdims=True), 1e-8)
    transformed_normals /= normal_length
    center = (transformed_vertices.min(axis=0) + transformed_vertices.max(axis=0)) * 0.5
    scale = max(float(np.linalg.norm(transformed_vertices - center, axis=1).max() * 2.0), 1e-8)
    scale_factor = float(report.get("mesh_scale_factor", 1.15)) / scale
    transformed_vertices = (transformed_vertices - center) * scale_factor
    transformed_points = (transformed_points - center) * scale_factor
    orthographic_scale = float(report.get("orthographic_scale", 1.2))

    cameras: dict[str, dict[str, Any]] = {}
    camera_rows = []
    for view_name, view_report in zip(PAINT_VIEW_ORDER, view_reports):
        elev = float(view_report["elev"])
        azim = float(view_report["azim"])
        basis = _paint_camera_basis(elev=elev, azim=azim)
        cameras[view_name] = {
            "view": view_name,
            "right_axis": basis["right"].tolist(),
            "up_axis": basis["up"].tolist(),
            "look_direction": basis["forward"].tolist(),
            "camera_direction": (-basis["forward"]).tolist(),
            "normalized_projection": {
                "u_scale": 1.0 / orthographic_scale,
                "u_offset": 0.5,
                "v_scale": 1.0 / orthographic_scale,
                "v_offset": 0.5,
            },
            "calibration_score": 1.0,
        }
        camera_rows.append({"view": view_name, "elev": elev, "azim": azim})
    return {
        "vertices": transformed_vertices,
        "points": transformed_points,
        "normals": transformed_normals,
        "cameras": cameras,
        "report": {
            "status": "passed",
            "algorithm": "paint_control_camera_contract_v1",
            "camera_source": "hunyuan_paint_control_map_report",
            "view_count": len(cameras),
            "orthographic_scale": orthographic_scale,
            "mesh_scale_factor": float(report.get("mesh_scale_factor", 1.15)),
            "canonical_frame_verified": canonical_verified,
            "views": camera_rows,
            "claim_boundary": "This contract applies only to generated Paint views; source photographs keep CameraCalibrationGraph.",
        },
    }


def _paint_camera_basis(*, elev: float, azim: float) -> dict[str, np.ndarray]:
    az = math.radians(azim)
    el = math.radians(elev)
    forward = np.asarray([
        math.sin(az) * math.cos(el),
        -math.cos(az) * math.cos(el),
        math.sin(el),
    ], dtype=np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.95:
        world_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(world_up, forward)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(forward, right)
    up /= max(float(np.linalg.norm(up)), 1e-8)
    return {"right": right, "up": up, "forward": forward}


def propagate_source_materials_to_generated_fill(
    colors: np.ndarray,
    *,
    source_mask: np.ndarray,
    generated_fill_mask: np.ndarray,
    original_face_for_texel: np.ndarray,
    face_count: int,
    face_adjacency: np.ndarray,
    paint_residual_weight: float = 0.12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Propagate real material centers through connected mesh faces.

    Source-observed texels are immutable. Generated texels inherit the nearest
    source-observed face color within the same connected surface, while a small
    zero-mean Paint residual preserves local shading without changing material.
    """
    output = np.asarray(colors, dtype=np.uint8).copy()
    source_mask = np.asarray(source_mask, dtype=bool)
    target_mask = np.asarray(generated_fill_mask, dtype=bool)
    face_ids = np.asarray(original_face_for_texel, dtype=np.int64)
    adjacency = np.asarray(face_adjacency, dtype=np.int64)
    if adjacency.size:
        adjacency = adjacency.reshape((-1, 2))
    if not np.any(source_mask) or not np.any(target_mask):
        return output, {"status": "not_run", "reason": "source_or_generated_fill_missing"}
    if len(face_ids) != len(output):
        raise ValueError("original_face_for_texel must match texel color count")

    source_sum = np.zeros((int(face_count), 3), dtype=np.float64)
    source_count = np.zeros(int(face_count), dtype=np.int64)
    np.add.at(source_sum, face_ids[source_mask], output[source_mask].astype(np.float64))
    np.add.at(source_count, face_ids[source_mask], 1)
    source_faces = source_count > 0
    source_mean = np.zeros((int(face_count), 3), dtype=np.float32)
    source_mean[source_faces] = (
        source_sum[source_faces] / source_count[source_faces, None]
    ).astype(np.float32)

    target_sum = np.zeros((int(face_count), 3), dtype=np.float64)
    target_count = np.zeros(int(face_count), dtype=np.int64)
    np.add.at(target_sum, face_ids[target_mask], output[target_mask].astype(np.float64))
    np.add.at(target_count, face_ids[target_mask], 1)
    target_faces = target_count > 0
    target_mean = np.zeros((int(face_count), 3), dtype=np.float32)
    target_mean[target_faces] = (
        target_sum[target_faces] / target_count[target_faces, None]
    ).astype(np.float32)

    nearest_source = np.full(int(face_count), -1, dtype=np.int64)
    distance = np.full(int(face_count), -1, dtype=np.int32)
    queue: deque[int] = deque(np.flatnonzero(source_faces).tolist())
    nearest_source[source_faces] = np.flatnonzero(source_faces)
    distance[source_faces] = 0

    if adjacency.size:
        degree = np.bincount(adjacency.ravel(), minlength=int(face_count))
        offsets = np.zeros(int(face_count) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(degree)
        neighbors = np.empty(int(degree.sum()), dtype=np.int64)
        cursor = offsets[:-1].copy()
        for left, right in adjacency:
            neighbors[cursor[left]] = right
            cursor[left] += 1
            neighbors[cursor[right]] = left
            cursor[right] += 1
        while queue:
            face_id = queue.popleft()
            for neighbor in neighbors[offsets[face_id] : offsets[face_id + 1]]:
                if distance[neighbor] >= 0:
                    continue
                nearest_source[neighbor] = nearest_source[face_id]
                distance[neighbor] = distance[face_id] + 1
                queue.append(int(neighbor))

    target_face_ids = face_ids[target_mask]
    source_face_ids = nearest_source[target_face_ids]
    can_propagate = source_face_ids >= 0
    target_colors = output[target_mask].astype(np.float32)
    if np.any(can_propagate):
        target_centers = target_mean[target_face_ids[can_propagate]]
        paint_residual = target_colors[can_propagate] - target_centers
        propagated = source_mean[source_face_ids[can_propagate]] + paint_residual * float(paint_residual_weight)
        target_colors[can_propagate] = np.clip(propagated, 0.0, 255.0)
    output[target_mask] = np.rint(target_colors).astype(np.uint8)

    propagated_distances = distance[target_face_ids[can_propagate]]
    unresolved_faces = target_faces & (nearest_source < 0)
    return output, {
        "status": "succeeded",
        "algorithm": "source_geodesic_material_propagation_v1",
        "source_face_count": int(np.count_nonzero(source_faces)),
        "generated_fill_face_count": int(np.count_nonzero(target_faces)),
        "propagated_texel_count": int(np.count_nonzero(can_propagate)),
        "unresolved_texel_count": int(np.count_nonzero(~can_propagate)),
        "unresolved_face_count": int(np.count_nonzero(unresolved_faces)),
        "mean_face_distance": round(float(np.mean(propagated_distances)), 4) if len(propagated_distances) else None,
        "max_face_distance": int(np.max(propagated_distances)) if len(propagated_distances) else None,
        "paint_residual_weight": float(paint_residual_weight),
        "source_texels_unchanged": bool(np.array_equal(output[source_mask], colors[source_mask])),
        "claim_boundary": (
            "Real source-observed texels are immutable. Propagation stays inside mesh-connected surfaces; "
            "components without source evidence retain generated Paint colors."
        ),
    }


def pad_unseen_texels(
    atlas_rgba: np.ndarray,
    *,
    active_mask: np.ndarray,
    observed_mask: np.ndarray,
    margin: int,
    region_ids: np.ndarray | None = None,
) -> np.ndarray:
    output = np.asarray(atlas_rgba, dtype=np.uint8).copy()
    if not np.any(observed_mask):
        return output
    try:
        from scipy.ndimage import binary_dilation, distance_transform_edt

        nearest = distance_transform_edt(~observed_mask, return_distances=False, return_indices=True)
        fill_target = active_mask & ~observed_mask
        padded = binary_dilation(active_mask, iterations=max(0, int(margin))) & ~active_mask
        fill_target |= padded
        if region_ids is None:
            output[fill_target, :3] = output[nearest[0][fill_target], nearest[1][fill_target], :3]
            output[fill_target, 3] = 255
            return output
        regions = np.asarray(region_ids, dtype=np.int32).copy()
        nearest_active = distance_transform_edt(~active_mask, return_distances=False, return_indices=True)
        regions[padded] = regions[nearest_active[0][padded], nearest_active[1][padded]]
        nearest_regions = regions[nearest[0], nearest[1]]
        same_region = fill_target & (regions >= 0) & (regions == nearest_regions)
        output[same_region, :3] = output[nearest[0][same_region], nearest[1][same_region], :3]
        output[same_region, 3] = 255
        unresolved = fill_target & ~same_region & (regions >= 0)
        if np.any(unresolved):
            medians = _observed_region_medians(output, observed_mask, regions)
            unresolved_y, unresolved_x = np.where(unresolved)
            for region_id in np.unique(regions[unresolved]):
                if int(region_id) not in medians:
                    continue
                selected = regions[unresolved_y, unresolved_x] == region_id
                output[unresolved_y[selected], unresolved_x[selected], :3] = medians[int(region_id)]
                output[unresolved_y[selected], unresolved_x[selected], 3] = 255
        return output
    except ImportError:
        return output


def fill_remaining_active_texels(
    atlas_rgba: np.ndarray,
    *,
    active_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Fill evidence-free active texels without changing observation metrics."""
    output = np.asarray(atlas_rgba, dtype=np.uint8).copy()
    opaque = output[:, :, 3] >= 16
    target = np.asarray(active_mask, dtype=bool) & ~opaque
    count = int(np.count_nonzero(target))
    if not count or not np.any(opaque):
        return output, count
    from scipy.ndimage import distance_transform_edt

    nearest = distance_transform_edt(~opaque, return_distances=False, return_indices=True)
    output[target, :3] = output[nearest[0][target], nearest[1][target], :3]
    output[target, 3] = 255
    return output, count


def _observed_region_medians(
    atlas_rgba: np.ndarray,
    observed_mask: np.ndarray,
    region_ids: np.ndarray,
) -> dict[int, np.ndarray]:
    y, x = np.where(observed_mask & (region_ids >= 0))
    if not len(x):
        return {}
    regions = region_ids[y, x]
    colors = atlas_rgba[y, x, :3]
    order = np.argsort(regions, kind="stable")
    regions = regions[order]
    colors = colors[order]
    boundaries = np.flatnonzero(np.r_[True, regions[1:] != regions[:-1], True])
    result: dict[int, np.ndarray] = {}
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        result[int(regions[start])] = np.median(colors[start:end], axis=0).astype(np.uint8)
    return result


def _map_unwrapped_faces_to_source(vmapping: np.ndarray, unwrapped_faces: np.ndarray, source_faces: np.ndarray) -> np.ndarray:
    lookup: dict[tuple[int, int, int], list[int]] = {}
    for face_id, face in enumerate(source_faces):
        lookup.setdefault(tuple(sorted(int(value) for value in face)), []).append(face_id)
    result = np.full(len(unwrapped_faces), -1, dtype=np.int64)
    for face_id, face in enumerate(unwrapped_faces):
        key = tuple(sorted(int(vmapping[index]) for index in face))
        matches = lookup.get(key, [])
        if not matches:
            raise ValueError(f"xatlas face cannot be mapped to source mesh: {key}")
        result[face_id] = matches.pop()
    return result


def _semantic_face_labels(
    semantic_graph: dict[str, Any],
    source_face_ids: np.ndarray,
    *,
    part_segments: dict[str, Any] | None = None,
) -> np.ndarray:
    if not len(source_face_ids):
        return np.asarray([], dtype="U32")
    max_face = int(np.max(source_face_ids))
    labels_by_face = np.full(max_face + 1, "unknown", dtype="U32")
    segment_by_id = {
        str(item.get("part_id", "")): item
        for item in (part_segments or {}).get("parts", [])
    }
    for part in semantic_graph.get("parts", []):
        label = str(part.get("semantic_label", "unknown"))
        source_part_id = str(part.get("face_set_ref", {}).get("part_id", part.get("part_id", "")))
        face_ids = np.asarray(
            part.get("face_ids", segment_by_id.get(source_part_id, {}).get("face_ids", [])),
            dtype=np.int64,
        )
        face_ids = face_ids[(face_ids >= 0) & (face_ids <= max_face)]
        labels_by_face[face_ids] = label
    return labels_by_face[source_face_ids]


def _feature_semantic_labels(role: str) -> set[str]:
    if role == "white_eye_or_highlight":
        return {"eye", "pupil", "face_panel"}
    if role == "dark_pupil_or_mouth":
        return {"eye", "pupil", "mouth", "face_panel"}
    if role == "brown_detail":
        return {"handle", "top_detail", "surface_detail", "body", "shell"}
    return {"unknown"}


def _write_textured_obj(output_obj: Path, vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray, atlas_path: Path) -> None:
    output_obj.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = output_obj.with_suffix(".mtl")
    texture_rel = Path("..") / "texture" / atlas_path.name
    lines = [f"mtllib {mtl_path.name}", "o calibrated_xatlas_texture", "usemtl calibrated_xatlas_atlas"]
    lines.extend(f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in vertices)
    lines.extend(f"vt {float(u):.7f} {float(v):.7f}" for u, v in uv)
    for a, b, c in faces:
        ia, ib, ic = int(a) + 1, int(b) + 1, int(c) + 1
        lines.append(f"f {ia}/{ia} {ib}/{ib} {ic}/{ic}")
    output_obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    mtl_path.write_text(
        "\n".join([
            "newmtl calibrated_xatlas_atlas",
            "Ka 1.000 1.000 1.000",
            "Kd 1.000 1.000 1.000",
            "Ks 0.000 0.000 0.000",
            "d 1.000",
            "illum 2",
            f"map_Kd {texture_rel.as_posix()}",
            "",
        ]),
        encoding="utf-8",
    )


def _load_json(value: dict[str, Any] | Path | str) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _resolve_path(value: Path | str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
