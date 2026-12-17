from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .mesh import Mesh


class MeshFlatnessError(RuntimeError):
    pass


def write_mesh_flatness_report(
    mesh: Mesh,
    recipe: dict[str, Any] | None,
    reports_dir: Path,
    *,
    input_type: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report = evaluate_mesh_flatness(mesh, recipe, input_type=input_type, params=params or {})
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "mesh_flatness_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if should_block_for_flatness(report):
        _write_flatness_quality_stub(reports_dir, report)
        raise MeshFlatnessError(
            "image-to-3D mesh is flat for a volumetric subject; retry controlled reference or image-to-3D before volume-prior fallback"
        )
    return report


def evaluate_mesh_flatness(
    mesh: Mesh,
    recipe: dict[str, Any] | None,
    *,
    input_type: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params = params or {}
    extents = _mesh_extents(mesh)
    sorted_extents = sorted(extents)
    max_extent = sorted_extents[-1] if sorted_extents else 0.0
    mid_extent = sorted_extents[1] if len(sorted_extents) >= 2 else 0.0
    min_extent = sorted_extents[0] if sorted_extents else 0.0
    thinness_ratio = min_extent / max(max_extent, 1e-9)
    thickness_to_mid_ratio = min_extent / max(mid_extent, 1e-9)
    dominant_normal_ratio = _dominant_normal_ratio(mesh)
    expected_volume = _expects_volumetric_subject(recipe)
    threshold = _flatness_threshold(recipe) if expected_volume else 0.08
    is_image_to_3d_route = input_type in {"image", "benchmark_image", "text"}
    retry_attempts = _int_param(params, "image_to_3d_retry_attempts", 0)
    max_retries = _int_param(params, "image_to_3d_max_retries", 2)
    retry_exhausted = bool(params.get("image_to_3d_retry_exhausted")) or retry_attempts >= max_retries
    flat_by_extent = thinness_ratio < threshold or thickness_to_mid_ratio < threshold
    flat_by_normals = dominant_normal_ratio >= 0.82 and thinness_ratio < max(threshold * 1.35, 0.12)
    is_flat = expected_volume and is_image_to_3d_route and (flat_by_extent or flat_by_normals)
    volume_prior_allowed = bool(is_flat and retry_exhausted and params.get("allow_volume_prior_reconstruction"))
    status = "pass"
    hard_failures: list[str] = []
    if is_flat and not volume_prior_allowed:
        status = "blocked_retry_required"
        hard_failures.append("image_to_3d_flat_mesh_failed")
    elif is_flat and volume_prior_allowed:
        status = "evidence_only_volume_prior_required"
        hard_failures.append("image_to_3d_flat_mesh_volume_prior_required")

    return {
        "stage": "mesh_flatness_gate",
        "status": status,
        "input_type": input_type,
        "recipe_id": (recipe or {}).get("id"),
        "category": (recipe or {}).get("category"),
        "expected_volume": expected_volume,
        "extents": {"x": round(extents[0], 6), "y": round(extents[1], 6), "z": round(extents[2], 6)},
        "sorted_extents": [round(value, 6) for value in sorted_extents],
        "thinness_ratio": round(thinness_ratio, 4),
        "thickness_to_mid_ratio": round(thickness_to_mid_ratio, 4),
        "dominant_normal_ratio": round(dominant_normal_ratio, 4),
        "threshold": threshold,
        "flat_by_extent": flat_by_extent,
        "flat_by_normals": flat_by_normals,
        "is_flat": bool(is_flat),
        "sf3d_can_define_volume": not is_flat,
        "sf3d_evidence_role": "geometry_volume" if not is_flat else "texture_pose_color_only",
        "retry_policy": {
            "retry_attempts": retry_attempts,
            "max_retries": max_retries,
            "retry_exhausted": retry_exhausted,
            "required_before_volume_prior": [
                "regenerate_controlled_reference_with_stronger_depth_cues",
                "retry_image_to_3d",
                "try_multiview_or_stronger_image_to_3d_when_available",
            ],
        },
        "volume_prior_policy": {
            "volume_prior_allowed": volume_prior_allowed,
            "allowed_only_after_retry_exhausted": True,
            "reason": (
                "retry_exhausted_and_explicitly_allowed"
                if volume_prior_allowed
                else "flat SF3D mesh cannot define volume until reference/image-to-3D retries are exhausted"
            ),
        },
        "hard_failures": hard_failures,
        "optimization_plan": _optimization_plan(is_flat, retry_exhausted),
    }


def should_block_for_flatness(report: dict[str, Any]) -> bool:
    return report.get("status") == "blocked_retry_required"


def _write_flatness_quality_stub(reports_dir: Path, flatness_report: dict[str, Any]) -> None:
    hard_failures = list(flatness_report.get("hard_failures", []))
    quality = {
        "score": 0,
        "manufacturing_score": None,
        "passes_70_target": False,
        "hard_failures": hard_failures,
        "product_readiness": {
            "available": True,
            "score": 0,
            "hard_failures": hard_failures,
            "warnings": ["image_to_3d_mesh_flatness_blocks_downstream"],
            "optimization_plan": flatness_report.get("optimization_plan", []),
        },
        "image_to_3d_flatness": flatness_report,
        "meaning": "Flat image-to-3D meshes are stopped before segmentation, primitive fitting, AbstractMesh, or unfold.",
    }
    (reports_dir / "quality_report.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "quality_optimization_plan.json").write_text(
        json.dumps(
            {
                "optimization_plan": flatness_report.get("optimization_plan", []),
                "hard_failures": hard_failures,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _mesh_extents(mesh: Mesh) -> tuple[float, float, float]:
    lo, hi = mesh.bounds()
    return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])


def _expects_volumetric_subject(recipe: dict[str, Any] | None) -> bool:
    if not recipe:
        return True
    parts = recipe.get("parts", [])
    volume_parts = [part for part in parts if part.get("representation") == "3d_volume"]
    if volume_parts:
        return True
    return recipe.get("strategy") in {"simple_volume", "low_poly_stylized"}


def _flatness_threshold(recipe: dict[str, Any] | None) -> float:
    category = str((recipe or {}).get("category", ""))
    recipe_id = str((recipe or {}).get("id", ""))
    if category in {"fruit_vegetable", "animal"} or recipe_id in {"apple", "strawberry", "pumpkin"}:
        return 0.38
    if category in {"geometry", "daily_object"}:
        return 0.25
    if category == "plant":
        return 0.2
    return 0.28


def _dominant_normal_ratio(mesh: Mesh) -> float:
    if not mesh.faces:
        return 0.0
    bins: dict[tuple[int, int, int], float] = {}
    total_area = 0.0
    for face_id in range(len(mesh.faces)):
        normal = mesh.face_normal(face_id)
        area = mesh.face_area(face_id)
        if area <= 0:
            continue
        key = tuple(1 if value > 0.55 else -1 if value < -0.55 else 0 for value in normal)
        bins[key] = bins.get(key, 0.0) + area
        total_area += area
    if total_area <= 0:
        return 0.0
    return max(bins.values(), default=0.0) / total_area


def _optimization_plan(is_flat: bool, retry_exhausted: bool) -> list[dict[str, str]]:
    if not is_flat:
        return []
    if not retry_exhausted:
        return [
            {
                "stage": "controlled_reference",
                "action": "regenerate_reference_with_stronger_depth_cues",
                "reason": "flat SF3D mesh indicates the 2D reference did not carry enough body-volume evidence",
            },
            {
                "stage": "image_to_3d",
                "action": "retry_sf3d_or_try_multiview_image_to_3d_before_volume_prior",
                "reason": "fixed primitive volume prior is a last resort, not the first fallback",
            },
        ]
    return [
        {
            "stage": "primitive_fitting",
            "action": "use_sf3d_as_texture_pose_color_evidence_only_and_reconstruct_volume_from_pattern_prior",
            "reason": "image-to-3D retries are exhausted and the mesh cannot define volume",
        }
    ]


def _int_param(params: dict[str, Any], key: str, default: int) -> int:
    try:
        return int(params.get(key, default))
    except (TypeError, ValueError):
        return default
