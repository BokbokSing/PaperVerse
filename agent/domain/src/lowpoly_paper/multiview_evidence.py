from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from .multiview_dataset import DEFAULT_MANIFEST, DEFAULT_OUTPUT_ROOT, STANDARD_VIEWS, load_multiview_manifest
from .registries import ROOT


class MultiviewEvidenceError(RuntimeError):
    pass


def evaluate_multiview_manifest(
    manifest_path: Path | str = DEFAULT_MANIFEST,
    *,
    assets_root: Path | str = DEFAULT_OUTPUT_ROOT,
    object_ids: set[str] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    manifest = load_multiview_manifest(manifest_path)
    entries = manifest.get("objects", [])
    entry_by_id = {str(entry.get("object_id", "")): entry for entry in entries}
    results = []
    failures = []
    for object_id, entry in entry_by_id.items():
        if object_ids and object_id not in object_ids:
            continue
        try:
            object_dir = Path(assets_root) / object_id
            results.append(evaluate_multiview_object(object_dir, manifest_entry=entry, write=write))
        except Exception as exc:
            failures.append({"object_id": object_id, "error": str(exc)})
    return {
        "stage": "multiview_evidence",
        "status": "failed" if failures else "succeeded",
        "manifest": Path(manifest_path).as_posix(),
        "assets_root": Path(assets_root).as_posix(),
        "processed": len(results),
        "failed": len(failures),
        "objects": results,
        "failures": failures,
    }


def evaluate_multiview_object(
    object_dir: Path | str,
    *,
    manifest_entry: dict[str, Any] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    object_dir = Path(object_dir)
    metadata_path = object_dir / "metadata.json"
    if not metadata_path.exists():
        raise MultiviewEvidenceError(f"metadata.json missing for multi-view object: {object_dir}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    object_id = str(metadata.get("object_id") or object_dir.name)
    views = _items_by_label(metadata.get("views", []))
    masks = _items_by_label(metadata.get("masks", []))

    view_reports = []
    hard_failures = []
    for label in STANDARD_VIEWS:
        view_report = _evaluate_view(label, views.get(label), masks.get(label))
        view_reports.append(view_report)
        if view_report["hard_failure"]:
            hard_failures.append(view_report["hard_failure"])

    valid_views = [view for view in view_reports if view["view_valid"] and view["mask_valid"]]
    mask_score = round(len(valid_views) / len(STANDARD_VIEWS), 3)
    view_diversity = _view_diversity_score(manifest_entry or {})
    dimension_report = _dimension_report(view_reports, metadata, manifest_entry or {})
    dimension_consistency = dimension_report["dimension_consistency_score"]
    volume_score = round(mask_score * 0.45 + view_diversity["score"] * 0.35 + dimension_consistency * 0.20, 3)

    if view_diversity["score"] < 0.55:
        hard_failures.append("view_diversity_insufficient_for_volume_prior")
    if not dimension_report["coarse_volume_plausible"]:
        hard_failures.append("coarse_volume_dimensions_implausible")

    product_usable = bool(metadata.get("product_usable", False))
    quality = {
        "schema_version": "v1",
        "stage": "multiview_seed_quality",
        "object_id": object_id,
        "category": metadata.get("category", ""),
        "source_type": metadata.get("source_type", ""),
        "product_usable": product_usable,
        "can_claim_product_asset": product_usable,
        "can_claim_3d_reconstruction": False,
        "can_use_for_multiview_volume_prior": not hard_failures and len(valid_views) == len(STANDARD_VIEWS),
        "scores": {
            "mask_view_completeness_score": mask_score,
            "view_diversity_score": view_diversity["score"],
            "dimension_consistency_score": dimension_consistency,
            "coarse_volume_evidence_score": volume_score,
        },
        "hard_failures": sorted(set(hard_failures)),
        "warnings": sorted(set(metadata.get("warnings", []) + [
            "research_evidence_only_not_product_reconstruction",
        ])),
        "view_diversity": view_diversity,
        "views": view_reports,
    }
    shape_evidence = {
        "schema_version": "v1",
        "stage": "multiview_shape_evidence",
        "object_id": object_id,
        "category": metadata.get("category", ""),
        "evidence_kind": "same_instance_multiview_silhouette_prior",
        "evidence_strength": "development_volume_prior" if quality["can_use_for_multiview_volume_prior"] else "diagnostic_only",
        "can_drive_abstract_mesh_volume": quality["can_use_for_multiview_volume_prior"],
        "can_claim_true_3d_reconstruction": False,
        "reason": (
            "Multi-view masks provide coarse silhouette dimensions only; this is not a dense 3D reconstruction "
            "and must not bypass mesh/part evidence gates."
        ),
        "primitive_prior": dimension_report["primitive_prior"],
        "dimension_evidence": dimension_report,
        "source_reports": {
            "quality": "multiview_seed_quality.json",
            "metadata": "metadata.json",
        },
    }

    if write:
        (object_dir / "multiview_seed_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
        (object_dir / "multiview_shape_evidence.json").write_text(json.dumps(shape_evidence, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "object_id": object_id,
        "status": "evaluated",
        "output_dir": _display_path(object_dir),
        "quality_report": _display_path(object_dir / "multiview_seed_quality.json"),
        "shape_evidence": _display_path(object_dir / "multiview_shape_evidence.json"),
        "can_use_for_multiview_volume_prior": quality["can_use_for_multiview_volume_prior"],
        "can_claim_3d_reconstruction": False,
        "scores": quality["scores"],
        "hard_failures": quality["hard_failures"],
    }


def _evaluate_view(label: str, view_item: dict[str, Any] | None, mask_item: dict[str, Any] | None) -> dict[str, Any]:
    if not view_item:
        return _missing_view(label, "view_missing")
    view_path = _resolve_path(str(view_item.get("path") or ""))
    if not view_path.exists():
        return _missing_view(label, f"view_file_missing:{view_path}")
    try:
        image = Image.open(view_path).convert("RGB")
    except Exception as exc:
        return _missing_view(label, f"view_open_failed:{exc}")
    image_size = {"width": image.width, "height": image.height}
    brightness = round(sum(ImageStat.Stat(image).mean) / 3.0, 3)

    mask_report = _mask_report(label, mask_item, image.size)
    hard_failure = ""
    if brightness < 8:
        hard_failure = "view_too_dark"
    elif not mask_report["mask_valid"]:
        hard_failure = mask_report["failure"]

    return {
        "label": label,
        "view_path": _display_path(view_path),
        "mask_path": mask_report["mask_path"],
        "image_size": image_size,
        "mean_brightness": brightness,
        "view_valid": brightness >= 8,
        "mask_valid": mask_report["mask_valid"],
        "hard_failure": hard_failure,
        **{k: v for k, v in mask_report.items() if k not in {"mask_valid", "failure", "mask_path"}},
    }


def _missing_view(label: str, failure: str) -> dict[str, Any]:
    return {
        "label": label,
        "view_path": "",
        "mask_path": "",
        "image_size": {"width": 0, "height": 0},
        "mean_brightness": 0.0,
        "view_valid": False,
        "mask_valid": False,
        "hard_failure": failure,
        "bbox": None,
        "bbox_fraction": None,
        "mask_area_fraction": 0.0,
        "centroid_fraction": None,
    }


def _mask_report(label: str, mask_item: dict[str, Any] | None, image_size: tuple[int, int]) -> dict[str, Any]:
    if not mask_item:
        return _invalid_mask("", "mask_missing")
    mask_path = _resolve_path(str(mask_item.get("path") or ""))
    if not mask_path.exists():
        return _invalid_mask(_display_path(mask_path), "mask_file_missing")
    try:
        mask = Image.open(mask_path).convert("L")
    except Exception as exc:
        return _invalid_mask(_display_path(mask_path), f"mask_open_failed:{exc}")
    if mask.size != image_size:
        mask = mask.resize(image_size)

    pixels = mask.load()
    width, height = mask.size
    min_x, min_y = width, height
    max_x, max_y = -1, -1
    count = 0
    sum_x = 0
    sum_y = 0
    for y in range(height):
        for x in range(width):
            if pixels[x, y] > 16:
                count += 1
                sum_x += x
                sum_y += y
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                max_x = max(max_x, x)
                max_y = max(max_y, y)

    if count == 0:
        return _invalid_mask(_display_path(mask_path), "mask_empty")
    bbox_w = max_x - min_x + 1
    bbox_h = max_y - min_y + 1
    area_fraction = count / float(width * height)
    bbox_fraction = {
        "x": round(min_x / width, 4),
        "y": round(min_y / height, 4),
        "width": round(bbox_w / width, 4),
        "height": round(bbox_h / height, 4),
    }
    failure = ""
    if area_fraction < 0.001:
        failure = "mask_too_small"
    elif area_fraction > 0.85:
        failure = "mask_too_large"
    elif bbox_w < 4 or bbox_h < 4:
        failure = "mask_bbox_too_small"
    return {
        "mask_path": _display_path(mask_path),
        "mask_valid": not failure,
        "failure": failure,
        "bbox": {"x0": min_x, "y0": min_y, "x1": max_x, "y1": max_y},
        "bbox_fraction": bbox_fraction,
        "mask_area_fraction": round(area_fraction, 5),
        "centroid_fraction": {
            "x": round((sum_x / count) / width, 4),
            "y": round((sum_y / count) / height, 4),
        },
    }


def _invalid_mask(mask_path: str, failure: str) -> dict[str, Any]:
    return {
        "mask_path": mask_path,
        "mask_valid": False,
        "failure": failure,
        "bbox": None,
        "bbox_fraction": None,
        "mask_area_fraction": 0.0,
        "centroid_fraction": None,
    }


def _dimension_report(
    view_reports: list[dict[str, Any]],
    metadata: dict[str, Any],
    manifest_entry: dict[str, Any],
) -> dict[str, Any]:
    by_label = {view["label"]: view for view in view_reports}
    valid = {label: view for label, view in by_label.items() if view.get("bbox_fraction")}
    scale = max(
        [view["image_size"]["width"] for view in valid.values()] +
        [view["image_size"]["height"] for view in valid.values()] +
        [1]
    )
    pixel_dims = {label: _bbox_pixel_dimensions(view) for label, view in valid.items()}
    heights = [dims["height"] for dims in pixel_dims.values()]
    widths = [dims["width"] for dims in pixel_dims.values()]
    front_widths = [
        pixel_dims[label]["width"]
        for label in ("front", "back", "view_3q")
        if label in pixel_dims
    ]
    width_px = _median(front_widths or widths)
    depth_px = pixel_dims.get("side", {}).get("width", 0.0)
    height_px = _median(heights)
    width = round(width_px / scale, 4)
    depth = round(depth_px / scale, 4)
    height = round(height_px / scale, 4)
    ratios = {
        "depth_to_width": round(depth_px / width_px, 4) if width_px else 0.0,
        "height_to_width": round(height_px / width_px, 4) if width_px else 0.0,
    }
    width_variation = _relative_spread(front_widths) if len(front_widths) >= 2 else 1.0
    height_variation = _relative_spread(heights) if len(heights) >= 2 else 1.0
    consistency = round(max(0.0, min(1.0, (width_variation * 0.45 + height_variation * 0.55))), 3)
    plausible = bool(width > 0 and depth > 0 and height > 0 and ratios["depth_to_width"] >= 0.35)
    category = str(metadata.get("category") or manifest_entry.get("category") or "")
    primitive_family = _category_primitive_family(category)
    return {
        "category": category,
        "normalized_dimensions": {
            "width": width,
            "depth": depth,
            "height": height,
        },
        "pixel_dimensions": {
            "width": round(width_px, 3),
            "depth": round(depth_px, 3),
            "height": round(height_px, 3),
        },
        "dimension_ratios": ratios,
        "width_consistency_score": round(width_variation, 3),
        "height_consistency_score": round(height_variation, 3),
        "dimension_consistency_score": consistency,
        "coarse_volume_plausible": plausible,
        "primitive_prior": {
            "primitive_family": primitive_family,
            "source": "multiview_mask_bbox",
            "dimensions_normalized": {
                "width": width,
                "depth": depth,
                "height": height,
            },
            "unfold_policy": "pattern_specific_required",
            "papercraft_hint": "Use as coarse volume prior only; final AbstractMesh still requires pattern and connector gates.",
        },
    }


def _view_diversity_score(entry: dict[str, Any]) -> dict[str, Any]:
    yaws = []
    for item in (entry.get("selection") or {}).get("frames", {}).values():
        if isinstance(item, dict) and item.get("yaw_degrees") is not None:
            yaws.append(float(item["yaw_degrees"]))
    if not yaws:
        return {
            "score": 0.4 if entry.get("camera_known") else 0.0,
            "yaw_span_degrees": None,
            "method": "camera_known_without_selection_yaw" if entry.get("camera_known") else "missing_camera_evidence",
        }
    span = _circular_span_degrees(yaws)
    return {
        "score": round(max(0.0, min(1.0, span / 180.0)), 3),
        "yaw_span_degrees": round(span, 3),
        "method": "manifest_selection_yaw_span",
    }


def _circular_span_degrees(values: list[float]) -> float:
    normalized = sorted(v % 360.0 for v in values)
    if len(normalized) <= 1:
        return 0.0
    gaps = [
        normalized[i + 1] - normalized[i]
        for i in range(len(normalized) - 1)
    ]
    gaps.append((normalized[0] + 360.0) - normalized[-1])
    return 360.0 - max(gaps)


def _category_primitive_family(category: str) -> str:
    normalized = category.lower().strip()
    if normalized in {"apple", "orange", "pear", "ball", "tomato"}:
        return "oval_polyhedron"
    if normalized in {"box", "gift_box", "book"}:
        return "box"
    if normalized in {"strawberry", "teardrop", "flower_bud"}:
        return "teardrop_panel_shell"
    return "unknown_requires_pattern_selection"


def _bbox_pixel_dimensions(view: dict[str, Any]) -> dict[str, float]:
    bbox = view.get("bbox") or {}
    if not bbox:
        return {"width": 0.0, "height": 0.0}
    return {
        "width": max(0.0, float(bbox["x1"] - bbox["x0"] + 1)),
        "height": max(0.0, float(bbox["y1"] - bbox["y0"] + 1)),
    }


def _items_by_label(items: Any) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not isinstance(items, list):
        return result
    for item in items:
        if isinstance(item, dict) and item.get("label"):
            result[str(item["label"])] = item
    return result


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _relative_spread(values: list[float]) -> float:
    values = [v for v in values if v > 0]
    if not values:
        return 0.0
    mean = statistics.mean(values)
    if mean <= 0:
        return 0.0
    spread = max(values) - min(values)
    return max(0.0, min(1.0, 1.0 - spread / mean))
