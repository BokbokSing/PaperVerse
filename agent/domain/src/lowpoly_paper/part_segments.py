from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .mesh import Mesh
from .multiview import face_bbox, face_centroid, mesh_dimensions


def write_part_segments(
    mesh: Mesh,
    recipe: dict[str, Any] | None,
    segments: dict[str, Any],
    multiview: dict[str, Any],
    mask_report: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    recipe = recipe or {}
    parts = recipe.get("parts", []) or [{"id": "unknown_body", "label": "未知主体", "primitive": "oval_polyhedron", "representation": "3d_volume"}]
    face_info = _face_info(mesh, multiview)
    component_prior = _component_prior(segments)
    adapter_votes = _adapter_face_votes(mask_report)
    assigned: set[int] = set()
    segment_payloads = []

    for part in _non_body_parts(parts):
        adapter = _faces_from_adapter(part, adapter_votes, face_info, assigned)
        if adapter:
            face_ids, method, score = adapter
        elif mask_report.get("usable_for_product_evidence"):
            face_ids, method, score = [], f"missing_{_role(part) or 'part'}_sam2_face_vote", 0.0
        else:
            face_ids, method, score = [], f"part_mask_adapter_{mask_report.get('status', 'unknown')}_no_product_evidence", 0.0
        assigned.update(face_ids)
        segment_payloads.append(_part_payload(mesh, part, face_ids, method, score, multiview, mask_report, adapter_votes))

    for part in _body_parts(parts):
        adapter = _faces_from_adapter(part, adapter_votes, face_info, assigned)
        if adapter:
            face_ids, method, score = adapter
        else:
            face_ids, method, score = _faces_for_body(part, face_info, component_prior, assigned)
        assigned.update(face_ids)
        segment_payloads.append(_part_payload(mesh, part, face_ids, method, score, multiview, mask_report, adapter_votes))

    ordered = _order_like_recipe(parts, segment_payloads)
    quality = _quality(parts, ordered, mask_report)
    result = {
        "stage": "part_segments",
        "algorithm": "multiview-face-vote-part-segmentation-v1",
        "recipe_id": recipe.get("id", "unknown"),
        "source": {
            "mesh_faces": len(mesh.faces),
            "multiview_face_id": "reports/multiview_face_id.json",
            "part_mask_adapter": "reports/part_mask_adapter_report.json",
        },
        "parts": ordered,
        "quality": quality,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "part_segments.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "part_segments_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _face_info(mesh: Mesh, multiview: dict[str, Any]) -> list[dict[str, Any]]:
    dims = mesh_dimensions(mesh)
    lo = dims["min"]
    center = dims["center"]
    size = dims["dimensions"]
    max_xy = max(size[0], size[1], 1e-6) / 2
    visibility = {int(item["face_id"]): item for item in multiview.get("face_visibility", [])}
    infos = []
    for face_id in range(len(mesh.faces)):
        centroid = face_centroid(mesh, face_id)
        radial = math.hypot(centroid[0] - center[0], centroid[1] - center[1]) / max_xy
        z_norm = (centroid[2] - lo[2]) / max(size[2], 1e-6)
        visible = visibility.get(face_id, {})
        infos.append({
            "face_id": face_id,
            "centroid": centroid,
            "normal": mesh.face_normal(face_id),
            "area": mesh.face_area(face_id),
            "radial_norm": radial,
            "z_norm": z_norm,
            "visible_views": int(visible.get("visible_views", 0)),
            "visible_weight": float(visible.get("visible_weight", 0.0)),
        })
    return infos


def _component_prior(segments: dict[str, Any]) -> list[dict[str, Any]]:
    priors = []
    for item in segments.get("segments", []):
        bbox = item.get("bbox", {})
        dims = bbox.get("dimensions", [1.0, 1.0, 1.0])
        priors.append({
            "id": item.get("id", ""),
            "face_ids": [int(face_id) for face_id in item.get("face_ids", [])],
            "face_count": int(item.get("face_count", 0)),
            "area": float(item.get("area", 0.0)),
            "bbox": bbox,
            "center": bbox.get("center", [0.0, 0.0, 0.0]),
            "dimensions": dims,
            "flatness": min(dims) / max(max(dims), 1e-6),
        })
    return priors


def _adapter_face_votes(mask_report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    votes: dict[str, dict[str, Any]] = {}
    if mask_report.get("status") != "succeeded":
        return votes
    for item in mask_report.get("mask_sets", []):
        part_id = str(item.get("part_id", ""))
        face_ids = [int(face_id) for face_id in item.get("face_ids", []) if str(face_id).lstrip("-").isdigit()]
        if not part_id or not face_ids:
            continue
        confidence = float(item.get("confidence", 0.0) or 0.0)
        if confidence < 0.35:
            continue
        part_votes = votes.setdefault(part_id, {"face_scores": {}, "mask_sets": [], "view_ids": set(), "max_confidence": 0.0})
        part_votes["mask_sets"].append(item)
        part_votes["view_ids"].add(str(item.get("view_id", "")))
        part_votes["max_confidence"] = max(float(part_votes["max_confidence"]), confidence)
        for face_id in face_ids:
            part_votes["face_scores"][face_id] = float(part_votes["face_scores"].get(face_id, 0.0)) + confidence
    return votes


def _faces_from_adapter(
    part: dict[str, Any],
    adapter_votes: dict[str, dict[str, Any]],
    face_info: list[dict[str, Any]],
    assigned: set[int],
) -> tuple[list[int], str, float] | None:
    part_id = str(part.get("id", ""))
    vote = adapter_votes.get(part_id)
    if not vote:
        return None
    role = _role(part)
    face_info_by_id = {int(info["face_id"]): info for info in face_info}
    scores = {
        int(face_id): float(score)
        for face_id, score in vote.get("face_scores", {}).items()
        if int(face_id) not in assigned
    }
    if role and role != "body":
        filtered = {
            face_id: score
            for face_id, score in scores.items()
            if face_id in face_info_by_id and _face_matches_role(role, face_info_by_id[face_id], part)
        }
        if filtered:
            scores = filtered
    if not scores:
        return None
    best = max(scores.values()) or 1.0
    selected = sorted(face_id for face_id, score in scores.items() if score >= max(0.35, best * 0.34))
    if not selected:
        return None
    avg_score = sum(scores[face_id] for face_id in selected) / max(1, len(selected))
    confidence = min(0.97, max(float(vote.get("max_confidence", 0.0)), avg_score / max(best, 1e-6) * 0.78))
    return selected, "sam2_multiview_face_vote", confidence


def _non_body_parts(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [part for part in parts if not _is_body_part(part)]


def _body_parts(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bodies = [part for part in parts if _is_body_part(part)]
    return bodies or parts[:1]


def _is_body_part(part: dict[str, Any]) -> bool:
    part_id = str(part.get("id", ""))
    if part_id in {"body", "box", "root", "cup_body", "pot", "main_stem", "side_band", "side_sector"}:
        return True
    return part.get("representation") == "3d_volume" and part.get("primitive") in {"box", "oval_polyhedron", "cone", "truncated_cone"} and not _role(part)


def _role(part: dict[str, Any]) -> str:
    part_id = str(part.get("id", "")).lower()
    label = str(part.get("label", "")).lower()
    text = f"{part_id} {label}"
    if any(token in text for token in ("stem", "柄", "pole", "杆")):
        return "stem"
    if any(token in text for token in ("leaf", "leaves", "叶")):
        return "leaf"
    if any(token in text for token in ("eye", "眼")):
        return "eye"
    if any(token in text for token in ("tail", "尾")):
        return "tail"
    if any(token in text for token in ("ear", "耳")):
        return "ear"
    if any(token in text for token in ("wing", "fin", "petal", "ribbon", "handle", "把手", "花瓣", "翅", "鳍")):
        return "surface_or_limb"
    return ""


def _faces_for_special_part(
    part: dict[str, Any],
    face_info: list[dict[str, Any]],
    components: list[dict[str, Any]],
    assigned: set[int],
) -> tuple[list[int], str, float]:
    role = _role(part)
    component = _component_for_role(role, components, assigned)
    if component:
        return component["face_ids"], f"connected_component_{role}_prior", 0.88

    candidates = []
    for info in face_info:
        face_id = info["face_id"]
        if face_id in assigned:
            continue
        if _face_matches_role(role, info, part):
            candidates.append(face_id)
    if candidates:
        total_area = sum(float(info["area"]) for info in face_info if info["face_id"] not in assigned) or 1.0
        candidate_area = sum(float(info["area"]) for info in face_info if info["face_id"] in set(candidates))
        if role in {"leaf", "eye", "ear", "surface_or_limb"} and candidate_area / total_area > 0.28:
            return [], f"ambiguous_{role}_face_vote_too_large", 0.0
        return sorted(candidates), f"geometry_{role}_face_vote", 0.76 if role else 0.58
    return [], f"missing_{role or 'part'}_face_evidence", 0.0


def _component_for_role(role: str, components: list[dict[str, Any]], assigned: set[int]) -> dict[str, Any] | None:
    available = [item for item in components if item["face_ids"] and not set(item["face_ids"]).issubset(assigned)]
    if not available:
        return None
    largest_area = max(item["area"] for item in available) or 1.0
    small = [item for item in available if item["area"] < largest_area * 0.45]
    if role == "stem":
        ranked = sorted(
            small,
            key=lambda item: (
                -float(item["center"][2]),
                abs(float(item["center"][0])) + abs(float(item["center"][1])),
                item["area"],
            ),
        )
        return ranked[0] if ranked and _component_is_top(ranked[0], available) else None
    if role == "leaf":
        ranked = sorted(
            small,
            key=lambda item: (
                item["flatness"],
                -abs(float(item["center"][0])) - abs(float(item["center"][1])),
                -float(item["center"][2]),
            ),
        )
        return ranked[0] if ranked and ranked[0]["flatness"] < 0.28 else None
    return None


def _component_is_top(component: dict[str, Any], components: list[dict[str, Any]]) -> bool:
    z_values = [float(item["center"][2]) for item in components]
    return float(component["center"][2]) >= sorted(z_values)[max(0, int(len(z_values) * 0.6) - 1)]


def _face_matches_role(role: str, info: dict[str, Any], part: dict[str, Any]) -> bool:
    z = float(info["z_norm"])
    radial = float(info["radial_norm"])
    normal = info["normal"]
    if role == "stem":
        return z > 0.68 and radial < 0.42 and info["area"] > 0
    if role == "leaf":
        return z > 0.50 and 0.28 <= radial <= 1.05 and abs(float(normal[2])) < 0.55
    if role in {"eye", "tail", "ear", "surface_or_limb"} or part.get("representation") in {"2d_insert", "2d_applique", "surface_texture"}:
        return z > 0.35 and radial > 0.50 and abs(float(normal[2])) < 0.85
    return False


def _faces_for_body(
    part: dict[str, Any],
    face_info: list[dict[str, Any]],
    components: list[dict[str, Any]],
    assigned: set[int],
) -> tuple[list[int], str, float]:
    if components:
        largest = max(components, key=lambda item: item["area"])
        remaining = [face_id for face_id in largest["face_ids"] if face_id not in assigned]
        if remaining:
            return sorted(remaining), "largest_connected_component_body_prior", 0.9
    remaining = [info["face_id"] for info in face_info if info["face_id"] not in assigned]
    if remaining:
        return sorted(remaining), "remaining_mesh_faces_body_vote", 0.82
    return [], "missing_body_face_evidence", 0.0


def _part_payload(
    mesh: Mesh,
    part: dict[str, Any],
    face_ids: list[int],
    method: str,
    score: float,
    multiview: dict[str, Any],
    mask_report: dict[str, Any],
    adapter_votes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    bbox = face_bbox(mesh, face_ids)
    area = round(sum(mesh.face_area(face_id) for face_id in face_ids), 6)
    visible_views = _visible_views_for_faces(face_ids, multiview)
    evidence_kind = "mesh_face_vote" if face_ids else "missing"
    adapter_vote = adapter_votes.get(str(part.get("id", "")), {})
    if face_ids and str(method).startswith("sam2_"):
        evidence_kind = "part_mask_adapter_face_vote"
    return {
        "part_id": part.get("id", ""),
        "label": part.get("label", part.get("id", "")),
        "primitive": part.get("primitive", "oval_polyhedron"),
        "representation": part.get("representation", "3d_volume"),
        "segment_id": f"partseg_{part.get('id', 'part')}" if face_ids else "",
        "face_ids": face_ids,
        "face_count": len(face_ids),
        "face_area": area,
        "bbox": bbox,
        "confidence": round(score, 3) if face_ids else 0.0,
        "method": method,
        "evidence": {
            "kind": evidence_kind,
            "score": round(score, 3) if face_ids else 0.0,
            "source": "mesh_multiview_face_vote",
            "visible_view_count": len(visible_views),
            "visible_views": visible_views,
            "mask_adapter_status": mask_report.get("status", "unknown"),
            "mask_adapter_usable": mask_report.get("usable_for_product_evidence", False),
            "mask_adapter_view_count": len(adapter_vote.get("view_ids", set())) if adapter_vote else 0,
            "mask_adapter_mask_count": len(adapter_vote.get("mask_sets", [])) if adapter_vote else 0,
        },
    }


def _visible_views_for_faces(face_ids: list[int], multiview: dict[str, Any]) -> list[str]:
    face_set = set(face_ids)
    views = []
    for view in multiview.get("views", []):
        for obs in view.get("face_observations", []):
            if int(obs["face_id"]) in face_set and obs.get("visible"):
                views.append(str(view.get("view_id")))
                break
    return views


def _order_like_recipe(parts: list[dict[str, Any]], payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {item["part_id"]: item for item in payloads}
    ordered = []
    for part in parts:
        part_id = part.get("id", "")
        if part_id in by_id:
            ordered.append(by_id[part_id])
    return ordered


def _quality(parts: list[dict[str, Any]], payloads: list[dict[str, Any]], mask_report: dict[str, Any]) -> dict[str, Any]:
    required_3d = [part for part in parts if part.get("representation", "3d_volume") == "3d_volume"]
    required_mesh_evidence = [
        part
        for part in parts
        if part.get("representation", "3d_volume") != "surface_texture"
    ]
    payload_by_id = {item["part_id"]: item for item in payloads}
    missing_required = [
        part.get("id", "")
        for part in required_3d
        if payload_by_id.get(part.get("id", ""), {}).get("face_count", 0) <= 0
    ]
    missing_mesh_evidence = [
        part.get("id", "")
        for part in required_mesh_evidence
        if payload_by_id.get(part.get("id", ""), {}).get("face_count", 0) <= 0
    ]
    mesh_evidence_parts = [item for item in payloads if item.get("face_count", 0) > 0]
    return {
        "stage": "part_segments",
        "required_3d_part_count": len(required_3d),
        "required_mesh_evidence_part_count": len(required_mesh_evidence),
        "mesh_evidence_part_count": len(mesh_evidence_parts),
        "missing_required_3d_parts": missing_required,
        "missing_mesh_evidence_parts": missing_mesh_evidence,
        "mask_adapter_status": mask_report.get("status", "unknown"),
        "can_claim_part_aware_mesh_segments": not missing_mesh_evidence and bool(mesh_evidence_parts),
        "meaning": "Product-quality AbstractMesh requires all fabricated semantic parts to have real mesh face evidence or later validated mask evidence.",
    }
