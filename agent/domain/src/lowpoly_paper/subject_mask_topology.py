from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MaskTopologyResult:
    mask: np.ndarray
    report: dict[str, Any]
    negative_points_normalized: list[list[float]]


def clean_subject_mask_topology(
    mask: np.ndarray,
    *,
    anchor_points: list[list[float]],
    expected_bbox: list[float],
) -> MaskTopologyResult:
    """Keep anchor-backed subject regions and reject unsupported foreground islands."""
    raw = np.asarray(mask, dtype=bool)
    if raw.ndim != 2:
        raise ValueError("subject mask must be a 2D array")
    if not np.any(raw):
        return MaskTopologyResult(
            mask=raw.copy(),
            report=_empty_report("empty_subject_mask"),
            negative_points_normalized=[],
        )

    analysis_mask = _morphological_core(raw)
    labels, component_count = _label_components(analysis_mask)
    components = _component_records(labels, component_count)
    anchor_labels, anchor_statuses = _anchor_labels(labels, anchor_points)
    main_label = _select_main_label(components, anchor_labels, expected_bbox, raw.shape)
    retained = {main_label} if main_label else set()
    retained.update(label for label in anchor_labels if label > 0)

    attachment_distance = max(2, round(min(raw.shape) * 0.004))
    retained_boxes = [item["bbox_pixels"] for item in components if item["label"] in retained]
    raw_area = int(np.count_nonzero(raw))
    for item in components:
        label = int(item["label"])
        if label in retained or not retained_boxes:
            continue
        area = int(item["area_pixels"])
        strong_near_body_attachment = bool(
            area <= max(24, round(raw_area * 0.02))
            and min(_bbox_gap(item["bbox_pixels"], box) for box in retained_boxes) <= attachment_distance
        )
        if strong_near_body_attachment:
            retained.add(label)

    cleaned_core = _build_anchor_supported_core(
        labels,
        main_label=main_label,
        retained_labels=retained,
        anchor_points=anchor_points,
        anchor_labels=anchor_labels,
    )
    cleaned = _recover_subject_edges(cleaned_core, raw)
    unsupported = raw & ~cleaned
    cleaned_area = int(np.count_nonzero(cleaned))
    unsupported_area = int(np.count_nonzero(unsupported))
    supported_anchor_count = sum(1 for item in anchor_statuses if item["retained"])
    anchor_coverage = supported_anchor_count / max(len(anchor_statuses), 1)
    edge_pixels = np.concatenate([cleaned[0], cleaned[-1], cleaned[:, 0], cleaned[:, -1]])
    edge_leakage_ratio = float(np.count_nonzero(edge_pixels) / max(cleaned_area, 1))
    expected_outside_ratio = _outside_expected_bbox_ratio(cleaned, expected_bbox)
    unsupported_ratio = unsupported_area / max(raw_area, 1)
    retained_ratio = cleaned_area / max(raw_area, 1)
    negative_points = _negative_points_from_mask(unsupported, raw_area)[:16]
    topology_passed = bool(
        cleaned_area > 0
        and anchor_coverage >= 0.80
        and retained_ratio >= 0.62
        and edge_leakage_ratio <= 0.004
        and expected_outside_ratio <= 0.08
    )
    failures = []
    if cleaned_area == 0:
        failures.append("cleaned_subject_mask_empty")
    if anchor_coverage < 0.80:
        failures.append("dynamic_anchor_coverage_low")
    if retained_ratio < 0.62:
        failures.append("topology_cleanup_removed_too_much_foreground")
    if edge_leakage_ratio > 0.004:
        failures.append("foreground_touches_image_edge")
    if expected_outside_ratio > 0.08:
        failures.append("foreground_outside_expected_bbox_high")
    report = {
        "status": "passed" if topology_passed else "failed",
        "algorithm": "anchor_supported_component_topology_v1",
        "raw_component_count": component_count,
        "retained_component_count": len(retained),
        "unsupported_component_count": component_count - len(retained),
        "raw_foreground_area_pixels": raw_area,
        "cleaned_foreground_area_pixels": cleaned_area,
        "unsupported_island_area_pixels": unsupported_area,
        "unsupported_island_area_ratio": round(unsupported_ratio, 6),
        "retained_foreground_ratio": round(retained_ratio, 6),
        "outside_expected_bbox_area_ratio": round(expected_outside_ratio, 6),
        "edge_leakage_ratio": round(edge_leakage_ratio, 6),
        "anchor_coverage": round(anchor_coverage, 6),
        "anchor_statuses": anchor_statuses,
        "retained_component_labels": sorted(retained),
        "negative_prompt_points_normalized": negative_points,
        "repair_applied": unsupported_area > 0,
        "hard_failures": failures,
    }
    return MaskTopologyResult(cleaned, report, negative_points)


def _empty_report(reason: str) -> dict[str, Any]:
    return {
        "status": "failed",
        "algorithm": "anchor_supported_component_topology_v1",
        "raw_component_count": 0,
        "retained_component_count": 0,
        "unsupported_component_count": 0,
        "raw_foreground_area_pixels": 0,
        "cleaned_foreground_area_pixels": 0,
        "unsupported_island_area_pixels": 0,
        "unsupported_island_area_ratio": 0.0,
        "retained_foreground_ratio": 0.0,
        "outside_expected_bbox_area_ratio": 0.0,
        "edge_leakage_ratio": 0.0,
        "anchor_coverage": 0.0,
        "anchor_statuses": [],
        "retained_component_labels": [],
        "negative_prompt_points_normalized": [],
        "repair_applied": False,
        "hard_failures": [reason],
    }


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    try:
        from scipy import ndimage

        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        return labels.astype(np.int32, copy=False), int(count)
    except ImportError:
        return _label_components_scanline(mask)


def _morphological_core(mask: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage

        opened = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool), iterations=2)
        return opened if np.any(opened) else mask
    except ImportError:
        return mask


def _recover_subject_edges(core: np.ndarray, raw: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage

        support = ndimage.binary_dilation(core, structure=np.ones((3, 3), dtype=bool), iterations=3)
        return raw & support
    except ImportError:
        return core


def _build_anchor_supported_core(
    labels: np.ndarray,
    *,
    main_label: int,
    retained_labels: set[int],
    anchor_points: list[list[float]],
    anchor_labels: list[int],
) -> np.ndarray:
    if main_label <= 0:
        return np.zeros_like(labels, dtype=bool)
    height, width = labels.shape
    main = labels == main_label
    output = main.copy()
    try:
        from PIL import Image, ImageDraw
        from scipy import ndimage

        support = ndimage.binary_dilation(
            main,
            structure=np.ones((3, 3), dtype=bool),
            iterations=max(4, round(min(height, width) * 0.028)),
        )
        main_y, main_x = np.where(main)
        main_center = (
            int(round(float(main_x.mean()))) if len(main_x) else width // 2,
            int(round(float(main_y.mean()))) if len(main_y) else height // 2,
        )
        drawing = Image.fromarray(support.astype(np.uint8) * 255, mode="L")
        draw = ImageDraw.Draw(drawing)
        radius = max(12, round(min(height, width) * 0.052))
        corridor_width = max(10, round(min(height, width) * 0.035))
        for point, label in zip(anchor_points, anchor_labels, strict=False):
            if label <= 0 or label == main_label:
                continue
            x = min(width - 1, max(0, round(float(point[0]) * (width - 1))))
            y = min(height - 1, max(0, round(float(point[1]) * (height - 1))))
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
            draw.line((x, y, main_center[0], main_center[1]), fill=255, width=corridor_width)
        support = np.asarray(drawing) > 0
        for label in retained_labels:
            if label == main_label:
                continue
            output |= (labels == label) & support
        return output
    except ImportError:
        return np.isin(labels, list(retained_labels))


def _negative_points_from_mask(mask: np.ndarray, raw_area: int) -> list[list[float]]:
    labels, count = _label_components(mask)
    return [
        item["centroid_normalized"]
        for item in _component_records(labels, count)
        if item["area_pixels"] >= max(16, round(raw_area * 0.0003))
    ]


def _label_components_scanline(mask: np.ndarray) -> tuple[np.ndarray, int]:
    from collections import deque

    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    label = 0
    for seed_y, seed_x in np.argwhere(mask & (labels == 0)):
        if labels[seed_y, seed_x] != 0:
            continue
        label += 1
        queue = deque([(int(seed_y), int(seed_x))])
        while queue:
            y, x = queue.popleft()
            if y < 0 or x < 0 or y >= height or x >= width or not mask[y, x] or labels[y, x] != 0:
                continue
            labels[y, x] = label
            queue.extend(
                (y + dy, x + dx)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if dx or dy
            )
    return labels, label


def _component_records(labels: np.ndarray, component_count: int) -> list[dict[str, Any]]:
    height, width = labels.shape
    records = []
    for label in range(1, component_count + 1):
        ys, xs = np.where(labels == label)
        if not len(xs):
            continue
        records.append({
            "label": label,
            "area_pixels": int(len(xs)),
            "bbox_pixels": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "centroid_normalized": [round(float(xs.mean() / max(width - 1, 1)), 6), round(float(ys.mean() / max(height - 1, 1)), 6)],
        })
    return records


def _anchor_labels(labels: np.ndarray, anchor_points: list[list[float]]) -> tuple[list[int], list[dict[str, Any]]]:
    height, width = labels.shape
    radius = max(2, round(min(height, width) * 0.012))
    result = []
    statuses = []
    for point in anchor_points:
        x = min(width - 1, max(0, round(float(point[0]) * (width - 1))))
        y = min(height - 1, max(0, round(float(point[1]) * (height - 1))))
        region = labels[max(0, y - radius):min(height, y + radius + 1), max(0, x - radius):min(width, x + radius + 1)]
        values = region[region > 0]
        label = int(np.bincount(values).argmax()) if len(values) else 0
        result.append(label)
        statuses.append({"point_normalized": [float(point[0]), float(point[1])], "component_label": label, "retained": label > 0})
    return result, statuses


def _select_main_label(
    components: list[dict[str, Any]],
    anchor_labels: list[int],
    expected_bbox: list[float],
    shape: tuple[int, int],
) -> int:
    if not components:
        return 0
    counts = {label: anchor_labels.count(label) for label in set(anchor_labels) if label > 0}
    if counts:
        largest_area = max(int(item["area_pixels"]) for item in components)
        return max(
            components,
            key=lambda item: (
                int(item["area_pixels"]) + min(counts.get(item["label"], 0), 4) * largest_area * 0.05,
                counts.get(item["label"], 0),
            ),
        )["label"]
    height, width = shape
    center = ((expected_bbox[0] + expected_bbox[2]) * 0.5 * width, (expected_bbox[1] + expected_bbox[3]) * 0.5 * height)
    return min(
        components,
        key=lambda item: (
            _point_bbox_distance(center, item["bbox_pixels"]),
            -item["area_pixels"],
        ),
    )["label"]


def _bbox_gap(left: list[int], right: list[int]) -> float:
    dx = max(0, left[0] - right[2], right[0] - left[2])
    dy = max(0, left[1] - right[3], right[1] - left[3])
    return float((dx * dx + dy * dy) ** 0.5)


def _point_bbox_distance(point: tuple[float, float], bbox: list[int]) -> float:
    x, y = point
    dx = max(float(bbox[0]) - x, 0.0, x - float(bbox[2]))
    dy = max(float(bbox[1]) - y, 0.0, y - float(bbox[3]))
    return float((dx * dx + dy * dy) ** 0.5)


def _outside_expected_bbox_ratio(mask: np.ndarray, bbox: list[float], padding: float = 0.06) -> float:
    height, width = mask.shape
    x1 = max(0, round((float(bbox[0]) - padding) * width))
    y1 = max(0, round((float(bbox[1]) - padding) * height))
    x2 = min(width, round((float(bbox[2]) + padding) * width))
    y2 = min(height, round((float(bbox[3]) + padding) * height))
    allowed = np.zeros_like(mask)
    allowed[y1:y2, x1:x2] = True
    return float(np.count_nonzero(mask & ~allowed) / max(np.count_nonzero(mask), 1))
