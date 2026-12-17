from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def evaluate_hunyuan_input_quality(
    selected_paths: dict[str, str],
    view_subset_report: Path | str | dict[str, Any],
    mask_fusion_report: Path | str | dict[str, Any],
    completeness_graph: Path | str | dict[str, Any],
    cross_view_mask_consistency: Path | str | dict[str, Any],
    *,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    subset = _load_json(view_subset_report)
    masks = _load_json(mask_fusion_report)
    completeness = _load_json(completeness_graph)
    cross_view = _load_json(cross_view_mask_consistency)
    cross_view_passed = bool(
        cross_view.get("status") == "passed"
        and cross_view.get("claims", {}).get("can_claim_cross_view_mask_consistency", False)
    )
    mask_by_id = {str(item["capture_id"]): item for item in masks.get("views", [])}
    complete_by_id = {str(item["capture_id"]): item for item in completeness.get("views", [])}
    views = []
    scales = []
    for role in ("front", "left", "back"):
        selected = subset.get("selected_views", {}).get(role, {})
        capture_id = str(selected.get("capture_id", ""))
        mask = mask_by_id.get(capture_id, {})
        complete = complete_by_id.get(capture_id, {})
        path = _resolve_path(selected_paths.get(role, ""))
        image_metrics = _image_metrics(path)
        scales.append(float(image_metrics["subject_long_axis_ratio"]))
        allowed_state = complete.get("state") in {
            "clean_complete",
            "cross_view_recoverable",
            "cross_view_recovered",
            "generative_completion_passed",
        }
        failures = []
        if not path.is_file():
            failures.append("canonical_input_missing")
        if not mask.get("quality_passed"):
            failures.append("selected_subject_mask_quality_failed")
        if mask.get("topology", {}).get("status") != "passed":
            failures.append("selected_subject_mask_topology_failed")
        if mask.get("support_contamination_risk"):
            failures.append("support_contamination_risk")
        if not allowed_state:
            failures.append(f"subject_completeness_not_allowed:{complete.get('state', 'missing')}")
        if not cross_view_passed:
            failures.append("cross_view_mask_consistency_failed")
        if image_metrics["significant_component_count"] > 8:
            failures.append("canonical_foreground_fragmented")
        if image_metrics["tiny_component_area_ratio"] > 0.006:
            failures.append("canonical_tiny_island_area_high")
        if image_metrics["edge_alpha_ratio"] > 0.001:
            failures.append("canonical_subject_touches_canvas_edge")
        if not image_metrics["transparent_rgb_is_white"]:
            failures.append("transparent_rgb_not_white")
        views.append({
            "role": role,
            "capture_id": capture_id,
            "path": _display_path(path),
            "status": "passed" if not failures else "failed",
            "completeness_state": complete.get("state", "missing"),
            "topology": mask.get("topology", {}),
            "image_metrics": image_metrics,
            "hard_failures": failures,
        })

    scale_spread = max(scales, default=0.0) - min(scales, default=0.0)
    if scale_spread > 0.08:
        for item in views:
            item["hard_failures"].append("canonical_subject_scale_inconsistent")
            item["status"] = "failed"
    passed = bool(len(views) == 3 and all(item["status"] == "passed" for item in views))
    failures = [f"{item['role']}:{failure}" for item in views for failure in item["hard_failures"]]
    output = {
        "schema_version": "v1.11",
        "stage": "hunyuan_input_quality_gate",
        "status": "passed" if passed else "failed",
        "algorithm": "per_view_clean_subject_contract_v1",
        "views": views,
        "metrics": {
            "passing_view_count": sum(item["status"] == "passed" for item in views),
            "subject_scale_spread": round(scale_spread, 6),
        },
        "claims": {
            "can_claim_three_clean_hunyuan_inputs": passed,
            "can_claim_cross_view_mask_consistency": cross_view_passed,
            "can_claim_generated_pixels_are_source_evidence": False,
        },
        "hard_failures": failures,
        "claim_boundary": (
            "Every selected Hunyuan view must independently pass mask topology, completeness, alpha, scale, and "
            "contamination checks, and the selected triplet must pass semantic cross-view topology consistency. "
            "Average triplet scores cannot hide one contaminated or disconnected view."
        ),
    }
    if report_path:
        _write_json(Path(report_path), output)
    return output


def _image_metrics(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "width": 0,
            "height": 0,
            "foreground_area_pixels": 0,
            "component_count": 0,
            "significant_component_count": 0,
            "tiny_component_area_ratio": 1.0,
            "subject_long_axis_ratio": 0.0,
            "edge_alpha_ratio": 1.0,
            "transparent_rgb_is_white": False,
        }
    image = Image.open(path).convert("RGBA")
    rgba = np.asarray(image, dtype=np.uint8)
    alpha = rgba[:, :, 3] > 0
    area = int(np.count_nonzero(alpha))
    labels, count = _label(alpha)
    component_areas = np.bincount(labels.ravel())[1:] if count else np.asarray([], dtype=np.int64)
    significant_threshold = max(16, round(area * 0.0005))
    significant = int(np.count_nonzero(component_areas >= significant_threshold))
    tiny_area = int(component_areas[component_areas < significant_threshold].sum()) if len(component_areas) else 0
    ys, xs = np.where(alpha)
    long_axis = max((int(xs.max() - xs.min() + 1) if len(xs) else 0), (int(ys.max() - ys.min() + 1) if len(ys) else 0))
    edge = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    transparent = rgba[:, :, :3][~alpha]
    transparent_white = bool(not len(transparent) or np.all(transparent >= 250))
    return {
        "width": image.width,
        "height": image.height,
        "foreground_area_pixels": area,
        "component_count": int(count),
        "significant_component_count": significant,
        "tiny_component_area_ratio": round(tiny_area / max(area, 1), 6),
        "subject_long_axis_ratio": round(long_axis / max(image.width, image.height, 1), 6),
        "edge_alpha_ratio": round(float(np.count_nonzero(edge) / max(area, 1)), 6),
        "transparent_rgb_is_white": transparent_white,
    }


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    try:
        from scipy import ndimage

        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        return labels.astype(np.int32, copy=False), int(count)
    except ImportError:
        from .subject_mask_topology import _label_components_scanline

        return _label_components_scanline(mask)


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _resolve_path(value: str) -> Path:
    path = Path(value)
    root = Path(__file__).resolve().parents[2]
    return path if path.is_absolute() else root / path


def _display_path(path: Path) -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
