from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat


ROOT = Path(__file__).resolve().parents[2]


def build_part_material_texture_manifest(
    *,
    face_count: int,
    texture_views: dict[str, dict[str, Any]],
    part_segments_path: Path | str | None = None,
    part_segments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source = "missing_part_segments"
    part_segments_path = Path(part_segments_path) if part_segments_path else None
    if part_segments is None and part_segments_path and part_segments_path.exists():
        part_segments = json.loads(part_segments_path.read_text(encoding="utf-8"))
        source = _display_path(part_segments_path)
    elif part_segments is not None:
        source = "inline_part_segments"

    provenance = dict((part_segments or {}).get("provenance", {}))
    segmentation_quality = dict((part_segments or {}).get("quality", {}))
    trusted_part_segments = bool(segmentation_quality.get("can_claim_part_aware_mesh_segments", False))

    face_to_part = ["whole_object"] * max(0, int(face_count))
    parts: list[dict[str, Any]] = []
    if part_segments:
        for part in part_segments.get("parts", []):
            part_id = str(part.get("part_id") or part.get("id") or "")
            if not part_id:
                continue
            face_ids = sorted({int(face_id) for face_id in part.get("face_ids", []) if 0 <= int(face_id) < face_count})
            for face_id in face_ids:
                face_to_part[face_id] = part_id
            parts.append({
                "part_id": part_id,
                "label": part.get("label", part_id),
                "face_count": len(face_ids),
                "material_id": f"mat_{_safe_id(part_id)}",
                "material": _material_for_part(part_id, texture_views),
                "semantic_role": part.get("semantic_role", "unknown"),
                "evidence_kind": part.get("evidence_kind", "unspecified"),
            })
    if not parts:
        parts = [{
            "part_id": "whole_object",
            "label": "whole_object",
            "face_count": face_count,
            "material_id": "mat_whole_object",
            "material": _material_for_part("whole_object", texture_views),
        }]

    assigned_faces = sum(1 for part_id in face_to_part if part_id != "whole_object")
    material_ids_by_face = [f"mat_{_safe_id(part_id)}" for part_id in face_to_part]
    return {
        "schema_version": "v1.6",
        "stage": "part_material_texture_manifest",
        "source": source,
        "provenance": provenance,
        "quality": {
            **segmentation_quality,
            "can_claim_part_aware_mesh_segments": trusted_part_segments,
        },
        "face_count": face_count,
        "assigned_part_face_count": assigned_faces,
        "part_face_coverage": round(assigned_faces / max(face_count, 1), 4),
        "part_count": len(parts),
        "parts": parts,
        "face_part_ids": face_to_part,
        "face_material_ids": material_ids_by_face,
        "claim_boundary": (
            "Part/material ids guide local texture baking. File presence alone is not evidence: complete part-aware "
            "claims require quality.can_claim_part_aware_mesh_segments=true, and semantic roles remain a separate claim."
        ),
    }


def write_part_material_texture_manifest(path: Path | str, manifest: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _material_for_part(part_id: str, texture_views: dict[str, dict[str, Any]]) -> dict[str, Any]:
    role = _role(part_id)
    preferred_view = "front"
    if role in {"back", "tail"}:
        preferred_view = "back"
    elif role in {"side", "limb"}:
        preferred_view = "left"
    image = texture_views.get(preferred_view, next(iter(texture_views.values())))["image"].convert("RGBA")
    bbox = texture_views.get(preferred_view, next(iter(texture_views.values()))).get("bbox") or (0, 0, image.width, image.height)
    crop = _flatten_rgba(image.crop(bbox)).convert("RGB")
    stat = ImageStat.Stat(crop)
    mean = tuple(max(0, min(255, int(value))) for value in stat.mean[:3])
    return {
        "role": role or "surface",
        "base_color": _hex(mean),
        "source_view": preferred_view,
        "texture_policy": "part_camera_projection_bake",
    }


def _role(part_id: str) -> str:
    text = part_id.lower()
    if "eye" in text:
        return "eye"
    if "leaf" in text:
        return "leaf"
    if "stem" in text:
        return "stem"
    if "tail" in text:
        return "tail"
    if any(token in text for token in ("arm", "leg", "hand", "foot", "wing", "limb")):
        return "limb"
    if "back" in text:
        return "back"
    if "side" in text:
        return "side"
    return ""


def _safe_id(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in value.lower()).strip("_")
    return cleaned or "part"


def _flatten_rgba(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    white.alpha_composite(rgba)
    return white


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()
