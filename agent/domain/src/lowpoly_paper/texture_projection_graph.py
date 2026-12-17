from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
VIEW_ORDER = ("front", "left", "back")
DECAL_ROLES = {"white_eye_or_highlight", "dark_pupil_or_mouth", "brown_detail"}


def apply_mesh_visible_feature_projection_to_atlas(
    atlas: Image.Image,
    *,
    source_feature_graph: dict[str, Any] | None,
    face_views: list[str],
    uv: np.ndarray,
    part_manifest: dict[str, Any] | None,
    panel_size: int,
    face_owner_map: np.ndarray | None = None,
    feature_projection_report_path: Path | str | None = None,
    layered_uv_bake_report_path: Path | str | None = None,
    layer_output_dir: Path | str | None = None,
) -> tuple[Image.Image, dict[str, Any], dict[str, Any]]:
    """Project selected source features through visible mesh face UV masks.

    V1.4 restored features by panel coordinates. V1.5 constrains every
    restored feature by the UV triangles of faces that are visible from that
    source view, so a feature can only land on mesh/UV regions that exist.
    """
    atlas = atlas.convert("RGBA").copy()
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("uv must be a Nx2 array")
    face_count = len(face_views)
    if len(uv) < face_count * 3:
        raise ValueError("uv must contain three UV vertices per face")

    base_atlas = atlas.copy()
    material_feature_layers: dict[str, Image.Image] = {}
    material_layer_evidence: dict[str, dict[str, Any]] = {}
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    weighted_total = 0.0
    weighted_applied = 0.0
    coverage_values: list[float] = []
    applied_roles: dict[str, int] = {}
    touched_face_ids: set[int] = set()
    touched_part_ids: set[str] = set()
    touched_material_ids: set[str] = set()
    part_ids_by_face = _face_list(part_manifest, "face_part_ids", face_count, default="whole_object")
    material_ids_by_face = _face_list(part_manifest, "face_material_ids", face_count, default="mat_whole_object")
    for face_id, material_id in enumerate(material_ids_by_face):
        evidence = material_layer_evidence.setdefault(material_id, {
            "material_id": material_id,
            "part_ids": set(),
            "face_ids": set(),
            "feature_ids": set(),
        })
        evidence["face_ids"].add(face_id)
        evidence["part_ids"].add(part_ids_by_face[face_id])

    features = (source_feature_graph or {}).get("features", [])
    for feature in features:
        role = str(feature.get("role", ""))
        if role not in DECAL_ROLES:
            continue
        priority = float(feature.get("decal_priority", 0.0))
        confidence = float(feature.get("confidence", 0.0))
        weight = max(priority, 0.1) * max(confidence, 0.1)
        weighted_total += weight
        view_name = str(feature.get("view", "front"))
        bbox = _feature_panel_bbox(feature, view_name=view_name, panel_size=panel_size)
        decal_path = _resolve_path(feature.get("decal_path", ""))
        if bbox is None:
            skipped.append({"id": feature.get("id", ""), "reason": "invalid feature bbox"})
            continue
        if view_name not in VIEW_ORDER:
            skipped.append({"id": feature.get("id", ""), "reason": "unsupported source view"})
            continue
        if not decal_path.exists():
            skipped.append({"id": feature.get("id", ""), "reason": "missing decal file"})
            continue
        face_ids = _faces_intersecting_bbox(face_views, uv, view_name=view_name, bbox=bbox, atlas_size=atlas.size)
        if not face_ids:
            skipped.append({"id": feature.get("id", ""), "reason": "no visible UV face intersects feature bbox"})
            continue
        mask = _face_mask(face_ids, uv, atlas_size=atlas.size, face_owner_map=face_owner_map)
        mask_bbox = mask.crop(bbox)
        mask_pixels = np.asarray(mask_bbox, dtype=np.uint8)
        mask_coverage = float(np.count_nonzero(mask_pixels > 0) / max(mask_pixels.size, 1))
        if mask_coverage < 0.015:
            skipped.append({
                "id": feature.get("id", ""),
                "reason": "visible UV face coverage below threshold",
                "mask_coverage": round(mask_coverage, 4),
            })
            continue
        source_decal = Image.open(decal_path).convert("RGBA").resize(
            (bbox[2] - bbox[0], bbox[3] - bbox[1]),
            Image.Resampling.LANCZOS,
        )
        decal_alpha = np.asarray(source_decal.getchannel("A"), dtype=np.uint8)
        applied_material_ids: list[str] = []
        face_groups: dict[str, list[int]] = {}
        for face_id in face_ids:
            face_groups.setdefault(material_ids_by_face[face_id], []).append(face_id)
        for material_id, material_face_ids in sorted(face_groups.items()):
            material_mask = _face_mask(
                material_face_ids,
                uv,
                atlas_size=atlas.size,
                face_owner_map=face_owner_map,
            )
            material_mask_pixels = np.asarray(material_mask.crop(bbox), dtype=np.uint8)
            clipped_alpha = np.minimum(decal_alpha, material_mask_pixels).astype(np.uint8)
            if not np.any(clipped_alpha):
                continue
            decal = source_decal.copy()
            decal.putalpha(Image.fromarray(clipped_alpha, mode="L"))
            layer = material_feature_layers.setdefault(material_id, Image.new("RGBA", atlas.size, (255, 255, 255, 0)))
            layer.alpha_composite(decal, (bbox[0], bbox[1]))
            evidence = material_layer_evidence.setdefault(material_id, {
                "material_id": material_id,
                "part_ids": set(),
                "face_ids": set(),
                "feature_ids": set(),
            })
            evidence["face_ids"].update(material_face_ids)
            evidence["feature_ids"].add(str(feature.get("id", "")))
            evidence["part_ids"].update(part_ids_by_face[face_id] for face_id in material_face_ids)
            applied_material_ids.append(material_id)
        if not applied_material_ids:
            skipped.append({"id": feature.get("id", ""), "reason": "material face masks produced no decal pixels"})
            continue

        weighted_applied += weight
        coverage_values.append(mask_coverage)
        applied_roles[role] = applied_roles.get(role, 0) + 1
        touched_face_ids.update(face_ids)
        touched_part_ids.update(part_ids_by_face[face_id] for face_id in face_ids)
        touched_material_ids.update(material_ids_by_face[face_id] for face_id in face_ids)
        applied.append({
            "id": feature.get("id", ""),
            "role": role,
            "view": view_name,
            "atlas_bbox": list(bbox),
            "visible_face_count": len(face_ids),
            "visible_face_ids_sample": face_ids[:16],
            "part_ids": sorted({part_ids_by_face[face_id] for face_id in face_ids}),
            "material_ids": sorted({material_ids_by_face[face_id] for face_id in face_ids}),
            "applied_material_layers": applied_material_ids,
            "mask_coverage": round(mask_coverage, 4),
            "decal": _display_path(decal_path),
            "confidence": round(confidence, 3),
        })

    for material_id in sorted(material_feature_layers):
        atlas.alpha_composite(material_feature_layers[material_id])
    material_layer_records = _write_material_layers(
        material_layer_evidence,
        base_atlas=base_atlas,
        feature_layers=material_feature_layers,
        uv=uv,
        face_owner_map=face_owner_map,
        output_dir=Path(layer_output_dir) if layer_output_dir else None,
    )
    application_completion = 0.0 if weighted_total <= 0 else weighted_applied / weighted_total
    role_coverage = (
        min(1.0, applied_roles.get("white_eye_or_highlight", 0) / 2.0) * 0.35
        + min(1.0, applied_roles.get("dark_pupil_or_mouth", 0) / 2.0) * 0.40
        + min(1.0, applied_roles.get("brown_detail", 0) / 1.0) * 0.15
        + min(1.0, len(touched_face_ids) / max(face_count * 0.12, 1.0)) * 0.10
    )
    mesh_visibility = min(1.0, float(np.mean(coverage_values)) * 1.6) if coverage_values else 0.0
    projection_score = max(0.0, min(1.0, application_completion * role_coverage * mesh_visibility))
    projection_report = {
        "schema_version": "v1",
        "stage": "feature_projection_graph",
        "algorithm": "mesh_face_visible_feature_projection_v1",
        "source_feature_graph": (source_feature_graph or {}).get("object_id", ""),
        "input_feature_count": len(features),
        "applied_count": len(applied),
        "skipped_count": len(skipped),
        "applied_roles": applied_roles,
        "touched_face_count": len(touched_face_ids),
        "touched_part_ids": sorted(touched_part_ids),
        "touched_material_ids": sorted(touched_material_ids),
        "application_completion_score": round(max(0.0, min(1.0, application_completion)), 3),
        "role_coverage_score": round(max(0.0, min(1.0, role_coverage)), 3),
        "mesh_visibility_clip_score": round(mesh_visibility, 3),
        "mesh_visible_feature_projection_score": round(projection_score, 3),
        "source_feature_retention_score": round(projection_score, 3),
        "applied": applied,
        "skipped": skipped,
        "claim_boundary": (
            "Features were clipped by visible mesh UV face masks. This is a local CPU/Mac projection "
            "route, not the official Hunyuan CUDA MeshRender bake."
        ),
    }
    layer_score = _layered_uv_bake_score(
        feature_projection_score=projection_score,
        part_manifest=part_manifest,
        feature_count=len(applied),
    )
    layered_report = {
        "schema_version": "v1",
        "stage": "layered_uv_bake_report",
        "algorithm": "layered_uv_bake_with_part_material_and_mesh_visible_features_v1",
        "layers": [
            {
                "layer_id": "paint_view_base",
                "role": "generated_texture_base",
                "source": "texture_views",
            },
            {
                "layer_id": "part_material_assignment",
                "role": "part_material_metadata",
                "part_count": int((part_manifest or {}).get("part_count", 0)),
                "assigned_part_face_count": int((part_manifest or {}).get("assigned_part_face_count", 0)),
            },
            {
                "layer_id": "mesh_visible_source_feature_projection",
                "role": "identity_feature_restore",
                "feature_projection_score": round(projection_score, 3),
                "applied_feature_count": len(applied),
                "material_layer_count": len(material_layer_records),
            },
        ],
        "part_count": int((part_manifest or {}).get("part_count", 0)),
        "assigned_part_face_count": int((part_manifest or {}).get("assigned_part_face_count", 0)),
        "part_face_coverage": float((part_manifest or {}).get("part_face_coverage", 0.0)),
        "part_evidence_source": str((part_manifest or {}).get("source", "missing_part_segments")),
        "feature_projection_score": round(projection_score, 3),
        "layered_uv_bake_score": round(layer_score, 3),
        "material_layers": material_layer_records,
        "claim_boundary": (
            "The current part/material layer is metadata-guided and the identity layer is mesh-visible. "
            "Full material-specific texture synthesis remains a later renderer upgrade."
        ),
    }
    layered_report["quality_gate"] = _layered_uv_bake_gate(
        feature_projection_score=projection_score,
        part_manifest=part_manifest,
        material_layer_count=len(material_layer_records),
    )
    layered_report["status"] = layered_report["quality_gate"]["status"]
    if feature_projection_report_path:
        _write_json(Path(feature_projection_report_path), projection_report)
    if layered_uv_bake_report_path:
        _write_json(Path(layered_uv_bake_report_path), layered_report)
    return atlas, projection_report, layered_report


def _feature_panel_bbox(feature: dict[str, Any], *, view_name: str, panel_size: int) -> tuple[int, int, int, int] | None:
    bbox_norm = feature.get("bbox_normalized", [0, 0, 0, 0])
    if view_name not in VIEW_ORDER or len(bbox_norm) != 4:
        return None
    panel = VIEW_ORDER.index(view_name)
    x0 = int(round(panel * panel_size + float(bbox_norm[0]) * panel_size))
    y0 = int(round(float(bbox_norm[1]) * panel_size))
    x1 = int(round(panel * panel_size + float(bbox_norm[2]) * panel_size))
    y1 = int(round(float(bbox_norm[3]) * panel_size))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _faces_intersecting_bbox(
    face_views: list[str],
    uv: np.ndarray,
    *,
    view_name: str,
    bbox: tuple[int, int, int, int],
    atlas_size: tuple[int, int],
) -> list[int]:
    width, height = atlas_size
    result: list[int] = []
    for face_index, face_view in enumerate(face_views):
        if face_view != view_name:
            continue
        tri = uv[face_index * 3 : face_index * 3 + 3]
        pts = np.column_stack((tri[:, 0] * width, tri[:, 1] * height))
        tx0, ty0 = pts.min(axis=0)
        tx1, ty1 = pts.max(axis=0)
        if tx1 < bbox[0] or tx0 > bbox[2] or ty1 < bbox[1] or ty0 > bbox[3]:
            continue
        result.append(face_index)
    return result


def _face_mask(
    face_ids: list[int],
    uv: np.ndarray,
    *,
    atlas_size: tuple[int, int],
    face_owner_map: np.ndarray | None = None,
) -> Image.Image:
    if face_owner_map is not None:
        owners = np.asarray(face_owner_map, dtype=np.int64)
        if owners.shape != (atlas_size[1], atlas_size[0]):
            raise ValueError("face_owner_map must match atlas size")
        return Image.fromarray((np.isin(owners, np.asarray(face_ids, dtype=np.int64)) * 255).astype(np.uint8), mode="L")
    width, height = atlas_size
    mask = Image.new("L", atlas_size, 0)
    draw = ImageDraw.Draw(mask)
    for face_index in face_ids:
        tri = uv[face_index * 3 : face_index * 3 + 3]
        pts = [(float(u) * width, float(v) * height) for u, v in tri]
        draw.polygon(pts, fill=255)
    return mask


def _face_list(part_manifest: dict[str, Any] | None, key: str, face_count: int, *, default: str) -> list[str]:
    values = list((part_manifest or {}).get(key, []))
    if len(values) < face_count:
        values.extend([default] * (face_count - len(values)))
    return [str(value or default) for value in values[:face_count]]


def _layered_uv_bake_score(*, feature_projection_score: float, part_manifest: dict[str, Any] | None, feature_count: int) -> float:
    manifest = part_manifest or {}
    trusted = bool(manifest.get("quality", {}).get("can_claim_part_aware_mesh_segments", False))
    part_coverage = float(manifest.get("part_face_coverage", 0.0)) if trusted else 0.0
    part_count_score = min(1.0, float(manifest.get("part_count", 0)) / 2.0) if trusted else 0.0
    feature_presence = 1.0 if feature_count > 0 else 0.0
    return max(0.0, min(1.0, feature_projection_score * 0.55 + part_coverage * 0.2 + part_count_score * 0.15 + feature_presence * 0.1))


def _layered_uv_bake_gate(
    *,
    feature_projection_score: float,
    part_manifest: dict[str, Any] | None,
    material_layer_count: int,
) -> dict[str, Any]:
    manifest = part_manifest or {}
    source = str(manifest.get("source", "missing_part_segments"))
    part_count = int(manifest.get("part_count", 0))
    assigned_faces = int(manifest.get("assigned_part_face_count", 0))
    part_coverage = float(manifest.get("part_face_coverage", 0.0))
    trusted_part_segments = bool(manifest.get("quality", {}).get("can_claim_part_aware_mesh_segments", False))
    can_claim_projection = feature_projection_score >= 0.45
    can_claim_part_layer = bool(
        source != "missing_part_segments"
        and trusted_part_segments
        and part_count >= 2
        and assigned_faces > 0
        and part_coverage > 0.0
        and material_layer_count >= 2
    )
    hard_failures: list[str] = []
    if not can_claim_projection:
        hard_failures.append("mesh_visible_feature_projection_insufficient")
    if not can_claim_part_layer:
        hard_failures.append("part_material_face_evidence_missing")
    if can_claim_projection and can_claim_part_layer:
        status = "passed"
    elif can_claim_projection:
        status = "passed_projection_only_missing_part_material_evidence"
    else:
        status = "failed_projection_quality"
    return {
        "schema_version": "v1",
        "stage": "v1_5_texture_projection_gate",
        "status": status,
        "metrics": {
            "mesh_visible_feature_projection_score": round(feature_projection_score, 3),
            "part_count": part_count,
            "assigned_part_face_count": assigned_faces,
            "part_face_coverage": round(part_coverage, 4),
            "part_evidence_source": source,
            "trusted_part_segments": trusted_part_segments,
            "material_layer_count": material_layer_count,
        },
        "claims": {
            "can_claim_mesh_visible_feature_projection": can_claim_projection,
            "can_claim_part_material_layered_bake": can_claim_part_layer,
            "can_claim_complete_v1_5_texture_projection": can_claim_projection and can_claim_part_layer,
        },
        "hard_failures": hard_failures,
        "claim_boundary": (
            "Mesh-visible projection and part/material layering are separate claims. A whole-object "
            "fallback material or an untrusted JSON file cannot prove semantic part-layered texture baking."
        ),
    }


def _write_material_layers(
    evidence_by_material: dict[str, dict[str, Any]],
    *,
    base_atlas: Image.Image,
    feature_layers: dict[str, Image.Image],
    uv: np.ndarray,
    face_owner_map: np.ndarray | None,
    output_dir: Path | None,
) -> list[dict[str, Any]]:
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for material_id, evidence in sorted(evidence_by_material.items()):
        face_ids = sorted(evidence.get("face_ids", set()))
        face_mask = _face_mask(face_ids, uv, atlas_size=base_atlas.size, face_owner_map=face_owner_map)
        layer = base_atlas.copy()
        base_alpha = np.asarray(layer.getchannel("A"), dtype=np.uint8)
        mask_alpha = np.asarray(face_mask, dtype=np.uint8)
        layer.putalpha(Image.fromarray(np.minimum(base_alpha, mask_alpha).astype(np.uint8), mode="L"))
        if material_id in feature_layers:
            layer.alpha_composite(feature_layers[material_id])
        alpha = np.asarray(layer.getchannel("A"), dtype=np.uint8)
        path = output_dir / f"{_safe_id(material_id)}.png" if output_dir else None
        if path:
            layer.save(path)
        records.append({
            "material_id": material_id,
            "part_ids": sorted(evidence.get("part_ids", set())),
            "face_count": len(evidence.get("face_ids", set())),
            "feature_ids": sorted(evidence.get("feature_ids", set())),
            "layer_content": "paint_base_texture_plus_mesh_visible_features",
            "nontransparent_pixel_ratio": round(float(np.count_nonzero(alpha > 0)) / max(alpha.size, 1), 6),
            "layer_png": _display_path(path) if path else "",
        })
    return records


def _safe_id(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in value.lower()).strip("_")
    return cleaned or "material"


def _resolve_path(value: str | Path) -> Path:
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
