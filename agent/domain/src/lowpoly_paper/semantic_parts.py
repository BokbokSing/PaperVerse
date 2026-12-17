from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_semantic_parts(
    recipe: dict[str, Any] | None,
    segments: dict[str, Any],
    reports_dir: Path,
    part_segments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    recipe = recipe or {}
    part_segment_map = {
        item.get("part_id"): item
        for item in (part_segments or {}).get("parts", [])
        if item.get("part_id")
    }
    source_part_bboxes = _source_silhouette_part_bboxes(recipe, segments, reports_dir)
    parts = []
    source_segments = segments.get("segments", [])
    for index, part in enumerate(recipe.get("parts", []) or [{"id": "unknown_body", "label": "未知主体", "primitive": "oval_polyhedron"}]):
        segment = source_segments[min(index, len(source_segments) - 1)] if source_segments else None
        part_segment = part_segment_map.get(part["id"], {})
        source_part = source_part_bboxes.get(part["id"], {})
        segment_id = part_segment.get("segment_id") or source_part.get("segment_id") or (segment["id"] if segment else "")
        segment_bbox = part_segment.get("bbox") or source_part.get("bbox") or (segment.get("bbox") if segment else None)
        evidence = {
            "recipe_score": 0.9 if recipe else 0.2,
            "geometry_score": 0.78 if part_segment.get("face_count", 0) else (0.6 if segment else 0.1),
            "grounded_sam2_score": None,
            "clip_siglip_score": None,
        }
        evidence.update(source_part.get("evidence", {}))
        if part_segment:
            evidence.update({
                "part_segment_score": part_segment.get("confidence", 0.0),
                "part_segment_method": part_segment.get("method", ""),
                "part_segment_face_count": part_segment.get("face_count", 0),
                "part_segment_evidence_kind": part_segment.get("evidence", {}).get("kind", ""),
            })
        parts.append({
            "id": part["id"],
            "label": part.get("label", part["id"]),
            "primitive": part.get("primitive", "oval_polyhedron"),
            "representation": part.get("representation", "3d_volume"),
            "segment_id": segment_id,
            "segment_bbox": segment_bbox,
            "confidence": part_segment.get("confidence", source_part.get("confidence", 0.72 if segment else 0.35)),
            "fit_overrides": source_part.get("fit_overrides", {}),
            "evidence": evidence,
        })
    alignment = {
        "stage": "semantic_parts",
        "recipe_id": recipe.get("id", "unknown"),
        "parts": parts,
    }
    quality = {
        "stage": "semantic_parts",
        "part_recall": 1.0 if recipe else 0.0,
        "part_precision": "part_segment_guided" if part_segment_map else ("source_silhouette_guided" if source_part_bboxes else "recipe_baseline"),
        "host_relation_accuracy": "mesh_face_part_segments_v1" if part_segment_map else ("source_silhouette_anchor_v1" if source_part_bboxes else "needs_review"),
        "status": "succeeded" if recipe else "needs_review",
        "source_silhouette_parts": bool(source_part_bboxes),
        "part_segments": bool(part_segment_map),
        "missing_required_3d_parts": (part_segments or {}).get("quality", {}).get("missing_required_3d_parts", []),
        "missing_mesh_evidence_parts": (part_segments or {}).get("quality", {}).get("missing_mesh_evidence_parts", []),
    }
    (reports_dir / "semantic_parts.json").write_text(json.dumps(alignment, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "semantic_to_segment_alignment.json").write_text(json.dumps({"alignments": parts}, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "semantic_alignment_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    return alignment


def _source_silhouette_part_bboxes(recipe: dict[str, Any], segments: dict[str, Any], reports_dir: Path) -> dict[str, dict[str, Any]]:
    parts = recipe.get("parts", [])
    source_segments = segments.get("segments", [])
    if not parts or len(source_segments) != 1:
        return {}
    if recipe.get("category") not in {"animal", "plant", "fruit_vegetable"}:
        return {}
    source_profile = _read_json(reports_dir / "controlled_reference_source_profile.json")
    subject_bbox = _read_json(reports_dir / "subject_bbox.json")
    if not source_profile and not subject_bbox:
        return {}
    base_bbox = source_segments[0].get("bbox", {})
    base_center = _vec(base_bbox.get("center", [0.0, 0.0, 0.0]))
    base_dims = _vec(base_bbox.get("dimensions", [1.0, 1.0, 1.0]))
    result: dict[str, dict[str, Any]] = {}
    for part in parts:
        part_id = part["id"]
        anchor = _anchor_for_part(recipe.get("id", ""), part_id, part.get("primitive", ""), part.get("representation", ""), base_center, base_dims)
        if not anchor:
            continue
        result[part_id] = {
            "segment_id": f"source2d_{part_id}",
            "bbox": _bbox(anchor["center"], anchor["dimensions"]),
            "confidence": anchor.get("confidence", 0.66),
            "fit_overrides": anchor.get("fit_overrides", {}),
            "evidence": {
                "source_silhouette_score": anchor.get("source_silhouette_score", 0.66),
                "source_silhouette_method": "recipe_part_anchor_from_subject_bbox_v1",
                "geometry_score": anchor.get("geometry_score", 0.55),
            },
        }
    return result


def _anchor_for_part(
    recipe_id: str,
    part_id: str,
    primitive: str,
    representation: str,
    center: tuple[float, float, float],
    dims: tuple[float, float, float],
) -> dict[str, Any]:
    cx, cy, cz = center
    sx, sy, sz = dims
    scale = max(sx, sy, sz, 1e-3)
    if recipe_id == "rabbit":
        anchors = {
            "body": ([cx - sx * 0.16, cy, cz - sz * 0.08], [sx * 0.62, sy * 0.52, sz * 0.58], {}),
            "head": ([cx + sx * 0.28, cy - sy * 0.04, cz + sz * 0.20], [sx * 0.38, sy * 0.36, sz * 0.38], {}),
            "ears": ([cx + sx * 0.10, cy - sy * 0.04, cz + sz * 0.62], [sx * 0.22, sy * 0.24, sz * 0.52], {"plane": "xz", "count": 2, "spacing": scale * 0.13}),
            "eyes": ([cx + sx * 0.39, cy - sy * 0.22, cz + sz * 0.24], [sx * 0.08, sy * 0.04, sz * 0.08], {"plane": "xz", "count": 2, "spacing": scale * 0.06}),
            "tail": ([cx - sx * 0.48, cy + sy * 0.03, cz + sz * 0.03], [sx * 0.20, sy * 0.20, sz * 0.18], {}),
        }
        if part_id in anchors:
            anchor_center, anchor_dims, overrides = anchors[part_id]
            return {
                "center": anchor_center,
                "dimensions": anchor_dims,
                "fit_overrides": overrides,
                "confidence": 0.7,
                "source_silhouette_score": 0.68,
                "geometry_score": 0.58,
            }
    if representation in {"2d_insert", "2d_applique", "surface_texture"} or primitive in {"leaf_plate", "flat_applique", "strip"}:
        return {
            "center": [cx + sx * 0.18, cy - sy * 0.42, cz + sz * 0.18],
            "dimensions": [sx * 0.20, sy * 0.08, sz * 0.18],
            "fit_overrides": {"plane": "xz"} if primitive in {"leaf_plate", "flat_applique"} else {},
            "confidence": 0.58,
            "source_silhouette_score": 0.55,
            "geometry_score": 0.45,
        }
    return {}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _vec(values: Any) -> tuple[float, float, float]:
    data = list(values)
    return float(data[0]), float(data[1]), float(data[2])


def _bbox(center: list[float], dims: list[float]) -> dict[str, list[float]]:
    lo = [center[i] - dims[i] / 2 for i in range(3)]
    hi = [center[i] + dims[i] / 2 for i in range(3)]
    return {
        "min": [round(v, 6) for v in lo],
        "max": [round(v, 6) for v in hi],
        "center": [round(v, 6) for v in center],
        "dimensions": [round(max(v, 1e-6), 6) for v in dims],
        "max_extent": round(max(dims), 6),
    }
