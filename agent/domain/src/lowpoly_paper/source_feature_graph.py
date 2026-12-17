from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageStat


ROOT = Path(__file__).resolve().parents[2]
VIEW_ORDER = ("front", "left", "back")
DECAL_ROLES = {"white_eye_or_highlight", "dark_pupil_or_mouth", "brown_detail"}
MAX_SELECTED_DECAL_FEATURES = 14


def build_source_feature_graph(
    entry: dict[str, Any],
    *,
    output_dir: Path | str,
    report_path: Path | str | None = None,
    decals_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Extract source-image identity features for texture QA and decal restore.

    This is deliberately deterministic. It does not decide object semantics by
    itself; it records visual evidence that generated Paint views must preserve.
    """
    output_dir = Path(output_dir)
    reports_dir = output_dir / "reports"
    texture_dir = output_dir / "texture"
    report_path = Path(report_path) if report_path else reports_dir / "source_feature_graph.json"
    decals_dir = Path(decals_dir) if decals_dir else texture_dir / "source_feature_decals"
    reports_dir.mkdir(parents=True, exist_ok=True)
    decals_dir.mkdir(parents=True, exist_ok=True)

    source_views = _resolve_source_view_paths(entry)
    candidate_features: list[dict[str, Any]] = []
    color_profile: dict[str, Any] = {}
    for view_name, view_path in source_views.items():
        image = Image.open(view_path).convert("RGBA")
        image_np = np.asarray(image, dtype=np.uint8)
        alpha = image_np[:, :, 3]
        subject_mask = alpha > 16
        subject_bbox = _mask_bbox(subject_mask) or (0, 0, image.width, image.height)
        color_profile[view_name] = _view_color_profile(image, subject_mask)
        view_features = _extract_view_features(
            image,
            subject_mask=subject_mask,
            subject_bbox=subject_bbox,
            view_name=view_name,
            view_path=view_path,
            decals_dir=decals_dir,
        )
        candidate_features.extend(view_features)

    features = _select_decal_features(candidate_features)
    graph = {
        "schema_version": "v1",
        "stage": "source_feature_graph",
        "object_id": entry.get("object_id", ""),
        "source_views": {name: _display_path(path) for name, path in source_views.items()},
        "candidate_feature_count": len(candidate_features),
        "feature_count": len(features),
        "decal_feature_count": sum(1 for feature in features if feature["role"] in DECAL_ROLES),
        "selection_policy": {
            "algorithm": "balanced_identity_feature_selection_v1",
            "max_selected_decal_features": MAX_SELECTED_DECAL_FEATURES,
            "decal_view_scope": "front_primary_with_conservative_left_back_mesh_projection",
            "claim_boundary": (
                "Only compact, high-confidence identity features are selected per source view. "
                "Their color-mask roles are visual evidence, not semantic part proof; general "
                "surface texture remains the responsibility of Paint views and UV bake."
            ),
        },
        "features": features,
        "features_by_role": _features_by_role(features),
        "color_profile": color_profile,
        "claim_boundary": (
            "SourceFeatureGraph is source identity evidence. It can guide decal restore and QA, "
            "but does not by itself prove product texture quality."
        ),
    }
    _write_json(report_path, graph)
    return graph


def apply_source_feature_decals_to_atlas(
    atlas: Image.Image,
    *,
    source_feature_graph: dict[str, Any],
    panel_size: int,
) -> tuple[Image.Image, dict[str, Any]]:
    atlas = atlas.convert("RGBA").copy()
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    weighted_total = 0.0
    weighted_applied = 0.0
    applied_roles: dict[str, int] = {}
    applied_views: set[str] = set()
    for feature in source_feature_graph.get("features", []):
        role = feature.get("role", "")
        if role not in DECAL_ROLES:
            continue
        priority = float(feature.get("decal_priority", 0.0))
        confidence = float(feature.get("confidence", 0.0))
        weighted_total += max(priority, 0.1) * max(confidence, 0.1)
        decal_path = _resolve_path(feature.get("decal_path", ""))
        view_name = str(feature.get("view", "front"))
        if view_name not in VIEW_ORDER or not decal_path.exists():
            skipped.append({"id": feature.get("id", ""), "reason": "missing decal or unsupported view"})
            continue
        bbox_norm = feature.get("bbox_normalized", [0, 0, 0, 0])
        if len(bbox_norm) != 4:
            skipped.append({"id": feature.get("id", ""), "reason": "invalid normalized bbox"})
            continue
        panel_index = VIEW_ORDER.index(view_name)
        x0 = int(round(panel_index * panel_size + float(bbox_norm[0]) * panel_size))
        y0 = int(round(float(bbox_norm[1]) * panel_size))
        x1 = int(round(panel_index * panel_size + float(bbox_norm[2]) * panel_size))
        y1 = int(round(float(bbox_norm[3]) * panel_size))
        if x1 <= x0 or y1 <= y0:
            skipped.append({"id": feature.get("id", ""), "reason": "empty atlas bbox"})
            continue
        decal = Image.open(decal_path).convert("RGBA").resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
        atlas.alpha_composite(decal, (x0, y0))
        weighted_applied += max(priority, 0.1) * max(confidence, 0.1)
        applied_roles[role] = applied_roles.get(role, 0) + 1
        applied_views.add(view_name)
        applied.append({
            "id": feature.get("id", ""),
            "role": role,
            "view": view_name,
            "atlas_bbox": [x0, y0, x1, y1],
            "decal": _display_path(decal_path),
            "confidence": round(confidence, 3),
        })
    application_completion = 0.0 if weighted_total <= 0 else weighted_applied / weighted_total
    role_coverage = (
        min(1.0, applied_roles.get("white_eye_or_highlight", 0) / 2.0) * 0.35
        + min(1.0, applied_roles.get("dark_pupil_or_mouth", 0) / 2.0) * 0.40
        + min(1.0, applied_roles.get("brown_detail", 0) / 1.0) * 0.15
        + min(1.0, len(applied_views) / 2.0) * 0.10
    )
    retention = application_completion * role_coverage
    report = {
        "schema_version": "v1",
        "stage": "feature_decal_report",
        "algorithm": "source_feature_panel_decal_v1",
        "source_feature_graph": source_feature_graph.get("object_id", ""),
        "applied_count": len(applied),
        "skipped_count": len(skipped),
        "applied_roles": applied_roles,
        "application_completion_score": round(max(0.0, min(1.0, application_completion)), 3),
        "role_coverage_score": round(max(0.0, min(1.0, role_coverage)), 3),
        "source_feature_retention_score": round(max(0.0, min(1.0, retention)), 3),
        "applied": applied,
        "skipped": skipped,
        "claim_boundary": (
            "Panel decals restore source identity features on the local atlas. This is not a substitute "
            "for a full CUDA MeshRender bake or 3D-aware feature projection."
        ),
    }
    return atlas, report


def _extract_view_features(
    image: Image.Image,
    *,
    subject_mask: np.ndarray,
    subject_bbox: tuple[int, int, int, int],
    view_name: str,
    view_path: Path,
    decals_dir: Path,
) -> list[dict[str, Any]]:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[:, :, :3]
    alpha_mask = subject_mask
    brightness = rgb.mean(axis=2)
    maxc = rgb.max(axis=2).astype(np.float32)
    minc = rgb.min(axis=2).astype(np.float32)
    saturation = np.where(maxc > 0, (maxc - minc) / np.maximum(maxc, 1), 0)
    masks = {
        "white_eye_or_highlight": alpha_mask & (brightness > 150) & (minc > 120) & (saturation < 0.35),
        "dark_pupil_or_mouth": alpha_mask & (brightness < 70),
        "brown_detail": (
            alpha_mask
            & (rgb[:, :, 0] > 70)
            & (rgb[:, :, 1] > 30)
            & (rgb[:, :, 1] < 140)
            & (rgb[:, :, 2] < 95)
            & ((rgb[:, :, 0].astype(np.int16) - rgb[:, :, 1].astype(np.int16)) > 18)
            & (rgb[:, :, 0].astype(np.float32) > rgb[:, :, 1].astype(np.float32) * 1.25)
            & (rgb[:, :, 1].astype(np.float32) > rgb[:, :, 2].astype(np.float32) * 1.15)
        ),
    }
    min_area_ratio = {
        "white_eye_or_highlight": 0.0007,
        "dark_pupil_or_mouth": 0.00012,
        "brown_detail": 0.00012,
    }
    max_area_ratio = {
        "white_eye_or_highlight": 0.08,
        "dark_pupil_or_mouth": 0.025,
        "brown_detail": 0.035,
    }
    subject_area = max(int(np.count_nonzero(subject_mask)), 1)
    features: list[dict[str, Any]] = []
    for role, mask in masks.items():
        role_candidates: list[dict[str, Any]] = []
        components = _connected_components(mask, max_components=16)
        for component_index, component in enumerate(components):
            area_ratio = component["area"] / subject_area
            if area_ratio < min_area_ratio[role] or area_ratio > max_area_ratio[role]:
                continue
            if not _component_shape_ok(component, role=role, subject_bbox=subject_bbox):
                continue
            if not _component_position_ok(component, role=role, view_name=view_name, subject_bbox=subject_bbox):
                continue
            feature = _component_to_feature(
                image,
                component=component,
                role=role,
                view_name=view_name,
                view_path=view_path,
                subject_bbox=subject_bbox,
                area_ratio=area_ratio,
                index=component_index,
                decals_dir=decals_dir,
            )
            if feature["confidence"] < _role_min_confidence(role):
                continue
            role_candidates.append(feature)
        role_candidates.sort(key=lambda item: (item["confidence"], item["area_ratio"]), reverse=True)
        features.extend(role_candidates[:_role_view_limit(role, view_name)])
    return features


def _component_to_feature(
    image: Image.Image,
    *,
    component: dict[str, Any],
    role: str,
    view_name: str,
    view_path: Path,
    subject_bbox: tuple[int, int, int, int],
    area_ratio: float,
    index: int,
    decals_dir: Path,
) -> dict[str, Any]:
    x0, y0, x1, y1 = component["bbox"]
    pad = max(2, int(max(x1 - x0, y1 - y0) * 0.12))
    x0p, y0p = max(0, x0 - pad), max(0, y0 - pad)
    x1p, y1p = min(image.width, x1 + pad), min(image.height, y1 + pad)
    crop = image.crop((x0p, y0p, x1p, y1p)).convert("RGBA")
    local_mask = component["mask"][y0p:y1p, x0p:x1p]
    alpha = np.asarray(crop.getchannel("A"), dtype=np.uint8)
    alpha = np.where(local_mask, alpha, 0).astype(np.uint8)
    crop.putalpha(Image.fromarray(alpha, mode="L"))
    feature_id = f"{view_name}_{role}_{index:02d}"
    decal_path = decals_dir / f"{feature_id}.png"
    crop.save(decal_path)
    bbox_norm = _normalize_bbox((x0p, y0p, x1p, y1p), subject_bbox)
    confidence = _feature_confidence(role, area_ratio, component["bbox"])
    return {
        "id": feature_id,
        "role": role,
        "view": view_name,
        "source": _display_path(view_path),
        "bbox_source": [int(x0p), int(y0p), int(x1p), int(y1p)],
        "bbox_normalized": [round(float(value), 4) for value in bbox_norm],
        "area_pixels": int(component["area"]),
        "area_ratio": round(float(area_ratio), 5),
        "dominant_color_rgb": _dominant_crop_color(crop),
        "confidence": confidence,
        "decal_priority": _decal_priority(role),
        "decal_path": _display_path(decal_path),
    }


def _connected_components(mask: np.ndarray, *, max_components: int) -> list[dict[str, Any]]:
    try:
        import cv2

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        components: list[dict[str, Any]] = []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if area <= 0:
                continue
            component_mask = labels == label
            components.append({"bbox": (int(x), int(y), int(x + w), int(y + h)), "area": int(area), "mask": component_mask})
        components.sort(key=lambda item: item["area"], reverse=True)
        return components[:max_components]
    except Exception:
        return _connected_components_fallback(mask, max_components=max_components)


def _connected_components_fallback(mask: np.ndarray, *, max_components: int) -> list[dict[str, Any]]:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    components: list[dict[str, Any]] = []
    for y in range(h):
        xs = np.where(mask[y] & ~seen[y])[0]
        for x0 in xs:
            if seen[y, x0]:
                continue
            q: deque[tuple[int, int]] = deque([(int(x0), int(y))])
            seen[y, x0] = True
            points: list[tuple[int, int]] = []
            while q:
                x, yy = q.popleft()
                points.append((x, yy))
                for nx in (x - 1, x, x + 1):
                    for ny in (yy - 1, yy, yy + 1):
                        if nx < 0 or ny < 0 or nx >= w or ny >= h or seen[ny, nx] or not mask[ny, nx]:
                            continue
                        seen[ny, nx] = True
                        q.append((nx, ny))
            if not points:
                continue
            arr = np.asarray(points, dtype=np.int64)
            x_min, y_min = arr.min(axis=0)
            x_max, y_max = arr.max(axis=0) + 1
            component_mask = np.zeros_like(mask, dtype=bool)
            component_mask[arr[:, 1], arr[:, 0]] = True
            components.append({"bbox": (int(x_min), int(y_min), int(x_max), int(y_max)), "area": len(points), "mask": component_mask})
    components.sort(key=lambda item: item["area"], reverse=True)
    return components[:max_components]


def _component_shape_ok(component: dict[str, Any], *, role: str, subject_bbox: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = component["bbox"]
    width = max(x1 - x0, 1)
    height = max(y1 - y0, 1)
    bbox_area = width * height
    fill_ratio = component["area"] / max(bbox_area, 1)
    sx0, sy0, sx1, sy1 = subject_bbox
    sw = max(sx1 - sx0, 1)
    sh = max(sy1 - sy0, 1)
    norm_width = width / sw
    norm_height = height / sh
    if role == "dark_pupil_or_mouth":
        return fill_ratio >= 0.18 and norm_width <= 0.16 and norm_height <= 0.16
    if role == "white_eye_or_highlight":
        return fill_ratio >= 0.20 and norm_width <= 0.24 and norm_height <= 0.20
    if role == "brown_detail":
        return fill_ratio >= 0.16 and norm_width <= 0.18 and norm_height <= 0.16
    return True


def _component_position_ok(
    component: dict[str, Any],
    *,
    role: str,
    view_name: str,
    subject_bbox: tuple[int, int, int, int],
) -> bool:
    sx0, sy0, sx1, sy1 = subject_bbox
    sw = max(sx1 - sx0, 1)
    sh = max(sy1 - sy0, 1)
    x0, y0, x1, y1 = component["bbox"]
    cx = (((x0 + x1) / 2.0) - sx0) / sw
    cy = (((y0 + y1) / 2.0) - sy0) / sh
    if view_name != "front":
        if role == "white_eye_or_highlight":
            return False
        return 0.08 <= cx <= 0.92 and 0.05 <= cy <= 0.95
    if role == "white_eye_or_highlight":
        return 0.18 <= cx <= 0.82 and 0.28 <= cy <= 0.72
    if role == "dark_pupil_or_mouth":
        return 0.16 <= cx <= 0.84 and 0.18 <= cy <= 0.78
    if role == "brown_detail":
        return 0.24 <= cx <= 0.82 and 0.02 <= cy <= 0.78
    return True


def _role_view_limit(role: str, view_name: str) -> int:
    if view_name == "front":
        return {
            "white_eye_or_highlight": 3,
            "dark_pupil_or_mouth": 4,
            "brown_detail": 3,
        }.get(role, 3)
    return {
        "white_eye_or_highlight": 0,
        "dark_pupil_or_mouth": 1,
        "brown_detail": 1,
    }.get(role, 1)


def _role_min_confidence(role: str) -> float:
    return {
        "white_eye_or_highlight": 0.38,
        "dark_pupil_or_mouth": 0.45,
        "brown_detail": 0.42,
    }.get(role, 0.35)


def _select_decal_features(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    view_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    role_limits = {
        "white_eye_or_highlight": 4,
        "dark_pupil_or_mouth": 7,
        "brown_detail": 5,
    }
    view_limits = {
        "front": 10,
        "left": 2,
        "back": 2,
    }
    for feature in sorted(features, key=_feature_selection_score, reverse=True):
        role = str(feature.get("role", ""))
        view = str(feature.get("view", ""))
        if len(selected) >= MAX_SELECTED_DECAL_FEATURES:
            break
        if role_counts.get(role, 0) >= role_limits.get(role, 0):
            continue
        if view_counts.get(view, 0) >= view_limits.get(view, 0):
            continue
        feature = dict(feature)
        feature["selection_score"] = round(_feature_selection_score(feature), 3)
        selected.append(feature)
        role_counts[role] = role_counts.get(role, 0) + 1
        view_counts[view] = view_counts.get(view, 0) + 1
    selected.sort(key=lambda item: (item["decal_priority"], item["selection_score"], item["area_ratio"]), reverse=True)
    return selected


def _feature_selection_score(feature: dict[str, Any]) -> float:
    role = str(feature.get("role", ""))
    view = str(feature.get("view", ""))
    confidence = float(feature.get("confidence", 0.0))
    area_ratio = float(feature.get("area_ratio", 0.0))
    view_score = {"front": 1.0, "left": 0.42, "back": 0.38}.get(view, 0.2)
    role_score = {
        "dark_pupil_or_mouth": 1.0,
        "white_eye_or_highlight": 0.95,
        "brown_detail": 0.78,
    }.get(role, 0.0)
    size_score = min(1.0, area_ratio / {"white_eye_or_highlight": 0.004, "dark_pupil_or_mouth": 0.003}.get(role, 0.003))
    return role_score * 0.35 + confidence * 0.34 + view_score * 0.23 + size_score * 0.08


def _view_color_profile(image: Image.Image, subject_mask: np.ndarray) -> dict[str, Any]:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[:, :, :3]
    valid = subject_mask
    if not np.any(valid):
        return {"dominant_rgb": [0, 0, 0], "palette": []}
    pixels = rgb[valid]
    quantized = (pixels // 32) * 32
    packed = quantized[:, 0].astype(np.int64) * 65536 + quantized[:, 1].astype(np.int64) * 256 + quantized[:, 2].astype(np.int64)
    values, counts = np.unique(packed, return_counts=True)
    order = np.argsort(counts)[::-1][:6]
    palette = []
    for index in order:
        value = int(values[index])
        color = [(value >> 16) & 255, (value >> 8) & 255, value & 255]
        palette.append({"rgb": color, "ratio": round(float(counts[index]) / len(pixels), 4)})
    stat = ImageStat.Stat(Image.fromarray(pixels.reshape((1, len(pixels), 3)), mode="RGB"))
    return {
        "dominant_rgb": palette[0]["rgb"] if palette else [0, 0, 0],
        "mean_rgb": [round(float(value), 1) for value in stat.mean],
        "palette": palette,
    }


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    y, x = np.where(mask)
    if len(x) == 0:
        return None
    return int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)


def _normalize_bbox(bbox: tuple[int, int, int, int], subject_bbox: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    sx0, sy0, sx1, sy1 = subject_bbox
    sw = max(sx1 - sx0, 1)
    sh = max(sy1 - sy0, 1)
    return (
        max(0.0, min(1.0, (x0 - sx0) / sw)),
        max(0.0, min(1.0, (y0 - sy0) / sh)),
        max(0.0, min(1.0, (x1 - sx0) / sw)),
        max(0.0, min(1.0, (y1 - sy0) / sh)),
    )


def _dominant_crop_color(crop: Image.Image) -> list[int]:
    rgba = np.asarray(crop.convert("RGBA"), dtype=np.uint8)
    valid = rgba[:, :, 3] > 16
    if not np.any(valid):
        return [0, 0, 0]
    rgb = rgba[:, :, :3][valid]
    return [int(round(float(value))) for value in rgb.mean(axis=0)]


def _feature_confidence(role: str, area_ratio: float, bbox: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = bbox
    width = max(x1 - x0, 1)
    height = max(y1 - y0, 1)
    aspect = min(width, height) / max(width, height)
    size_score = min(1.0, area_ratio / {"white_eye_or_highlight": 0.008, "dark_pupil_or_mouth": 0.0025}.get(role, 0.004))
    return round(max(0.25, min(1.0, size_score * 0.7 + aspect * 0.3)), 3)


def _decal_priority(role: str) -> float:
    return {
        "dark_pupil_or_mouth": 1.0,
        "white_eye_or_highlight": 0.95,
        "brown_detail": 0.75,
    }.get(role, 0.0)


def _features_by_role(features: list[dict[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for feature in features:
        role = str(feature.get("role", "unknown"))
        result[role] = result.get(role, 0) + 1
    return result


def _resolve_source_view_paths(entry: dict[str, Any]) -> dict[str, Path]:
    raw = entry.get("views") or {}
    mapping = {
        "front": raw.get("front"),
        "left": raw.get("left") or raw.get("side"),
        "back": raw.get("back"),
    }
    missing = [name for name, value in mapping.items() if not value or not _resolve_path(value).exists()]
    if missing:
        raise FileNotFoundError(f"missing source views for SourceFeatureGraph: {missing}")
    return {name: _resolve_path(value) for name, value in mapping.items()}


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
