from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .subject_mask_fusion import evaluate_part_anchor_mask_statuses, repair_semantic_mask_holes


ROOT = Path(__file__).resolve().parents[2]


def evaluate_cross_view_mask_consistency(
    view_pose_graph: Path | str | dict[str, Any],
    view_subset_report: Path | str | dict[str, Any],
    mask_fusion_report: Path | str | dict[str, Any],
    *,
    output_dir: Path | str,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    graph = _load_json(view_pose_graph)
    subset = _load_json(view_subset_report)
    masks = _load_json(mask_fusion_report)
    selected_subset = subset.get("selected_views") or {}
    if any(not str((selected_subset.get(role) or {}).get("capture_id") or "").strip() for role in ("front", "left", "back")):
        raise RuntimeError("complete ViewSubsetOptimizer front/left/back evidence is required")
    output_dir = Path(output_dir)
    masks_dir = output_dir / "masks"
    rgba_dir = output_dir / "rgba"
    masks_dir.mkdir(parents=True, exist_ok=True)
    rgba_dir.mkdir(parents=True, exist_ok=True)
    pose_by_id = {str(row["capture_id"]): row for row in graph.get("views", [])}
    mask_by_id = {str(row["capture_id"]): row for row in masks.get("views", [])}

    refined_views: dict[str, dict[str, Any]] = {}
    view_reports = []
    family_evidence: dict[str, list[dict[str, Any]]] = {}
    for role in ("front", "left", "back"):
        selected = subset.get("selected_views", {}).get(role, {})
        capture_id = str(selected.get("capture_id", ""))
        pose = pose_by_id.get(capture_id, {})
        mask_row = mask_by_id.get(capture_id, {})
        source_path = _resolve_path(mask_row.get("source_path", ""))
        mask_path = _resolve_path(mask_row.get("mask_path", ""))
        failures = []
        if not source_path.is_file() or not mask_path.is_file():
            failures.append("selected_mask_or_source_missing")
            view_reports.append({"role": role, "capture_id": capture_id, "status": "failed", "hard_failures": failures})
            continue
        source = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) >= 128
        anchors = list(pose.get("part_anchors", []))
        source_supported_silhouette = bool(mask_row.get("source_supported_silhouette"))
        effective_anchors = [] if source_supported_silhouette else anchors
        mask, hole_report = repair_semantic_mask_holes(mask, source, effective_anchors)
        mask, attachment_report = repair_attachment_components(mask, source, effective_anchors)
        mask, isolated_cleanup = remove_unanchored_tiny_components(mask, effective_anchors)
        structure = analyze_mask_structure(mask, effective_anchors)
        anchor_statuses = evaluate_part_anchor_mask_statuses(mask, effective_anchors)
        anchor_ownership = analyze_anchor_boundary_ownership(mask, anchor_statuses)
        if hole_report.get("status") != "passed":
            failures.extend(hole_report.get("hard_failures", []))
        if attachment_report.get("status") != "passed":
            failures.extend(attachment_report.get("hard_failures", []))
        if structure["unresolved_significant_component_count"]:
            failures.append("unresolved_significant_foreground_component")
        failures.extend(anchor_ownership.get("hard_failures", []))
        output_mask = masks_dir / f"{role}_{capture_id}.png"
        output_rgba = rgba_dir / f"{role}_{capture_id}.png"
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(output_mask)
        rgba = np.dstack([source, mask.astype(np.uint8) * 255])
        Image.fromarray(rgba, mode="RGBA").save(output_rgba, optimize=True)
        refined_views[role] = {
            "capture_id": capture_id,
            "mask_path": _display_path(output_mask),
            "rgba_path": _display_path(output_rgba),
        }
        for status in anchor_ownership.get("anchors", []):
            family = str(status.get("cross_view_part_id") or status.get("instance_id") or "").strip()
            if not family or float(status.get("confidence", 0.0)) < 0.60:
                continue
            family_evidence.setdefault(family, []).append({
                "role": role,
                "capture_id": capture_id,
                "topology_role": status.get("topology_role", "unknown"),
                "claimed_topology_role": status.get("claimed_topology_role", "unknown"),
                "topology_confidence": status.get("topology_confidence", 0.0),
                "background_visible_through_opening": status.get("background_visible_through_opening"),
                "attachment_expected": status.get("attachment_expected"),
                "requirement_satisfied": bool(status.get("requirement_satisfied")),
                "boundary_owner": status.get("boundary_owner", "unresolved"),
            })
        view_reports.append({
            "role": role,
            "capture_id": capture_id,
            "status": "passed" if not failures else "failed",
            "semantic_hole_repair": hole_report,
            "attachment_repair": attachment_report,
            "isolated_component_cleanup": isolated_cleanup,
            "structure": structure,
            "anchor_boundary_ownership": anchor_ownership,
            "source_supported_silhouette": source_supported_silhouette,
            "hard_failures": sorted(set(failures)),
        })

    family_reports = []
    family_conflicts = []
    for family, evidence in sorted(family_evidence.items()):
        topology_values = {
            str(row["topology_role"])
            for row in evidence
            if str(row.get("topology_role", "unknown")) != "unknown"
        }
        attachment_values = {
            row["attachment_expected"]
            for row in evidence
            if isinstance(row.get("attachment_expected"), bool)
        }
        conflicts = []
        if len(topology_values) > 1:
            conflicts.append("cross_view_topology_role_conflict")
        if len(attachment_values) > 1:
            conflicts.append("cross_view_attachment_expectation_conflict")
        unsatisfied = [
            row["role"] for row in evidence
            if not bool(row.get("requirement_satisfied"))
        ]
        if unsatisfied:
            conflicts.append("cross_view_visible_part_boundary_unresolved")
        family_reports.append({
            "cross_view_part_id": family,
            "view_count": len({row["role"] for row in evidence}),
            "evidence": evidence,
            "status": "passed" if not conflicts else "failed",
            "unsatisfied_roles": unsatisfied,
            "hard_failures": conflicts,
        })
        family_conflicts.extend(f"{family}:{failure}" for failure in conflicts)

    selected_count = len(refined_views)
    passing_count = sum(row.get("status") == "passed" for row in view_reports)
    repeated_family_count = sum(row["view_count"] >= 2 for row in family_reports)
    hard_failures = [
        f"{row.get('role')}:{failure}"
        for row in view_reports
        for failure in row.get("hard_failures", [])
    ]
    hard_failures.extend(family_conflicts)
    if subset.get("status") != "passed":
        hard_failures.append("upstream_view_subset_gate_failed")
    if selected_count != 3:
        hard_failures.append("selected_triplet_incomplete")
    passed = bool(
        subset.get("status") == "passed"
        and selected_count == 3
        and passing_count == 3
        and not family_conflicts
    )
    report = {
        "schema_version": "v2.2",
        "stage": "cross_view_mask_consistency",
        "status": "passed" if passed else "failed",
        "algorithm": "semantic_topology_source_supported_triplet_consistency_v2",
        "upstream_view_subset_status": subset.get("status", "failed"),
        "views": view_reports,
        "refined_views": refined_views,
        "part_families": family_reports,
        "metrics": {
            "selected_view_count": selected_count,
            "passing_view_count": passing_count,
            "cross_view_part_family_count": len(family_reports),
            "repeated_cross_view_part_family_count": repeated_family_count,
            "attachment_repair_count": sum(
                int(row.get("attachment_repair", {}).get("repair_count", 0)) for row in view_reports
            ),
            "isolated_component_removal_count": sum(
                int(row.get("isolated_component_cleanup", {}).get("removed_component_count", 0))
                for row in view_reports
            ),
            "boundary_owned_anchor_count": sum(
                int(row.get("anchor_boundary_ownership", {}).get("satisfied_anchor_count", 0))
                for row in view_reports
            ),
            "boundary_unresolved_anchor_count": sum(
                int(row.get("anchor_boundary_ownership", {}).get("unsatisfied_anchor_count", 0))
                for row in view_reports
            ),
        },
        "claims": {
            "can_claim_cross_view_mask_consistency": passed,
            "can_claim_every_repair_has_source_or_semantic_evidence": passed,
            "can_claim_metric_cross_view_correspondence": False,
        },
        "hard_failures": sorted(set(hard_failures)),
        "claim_boundary": (
            "This gate validates semantic topology and source-supported mask continuity for the selected triplet. "
            "It does not claim metric correspondence, 3D reconstruction success, or that unknown detached parts are attached."
        ),
    }
    if report_path:
        _write_json(Path(report_path), report)
    return report


def analyze_anchor_boundary_ownership(
    mask: np.ndarray,
    anchor_statuses: list[dict[str, Any]],
) -> dict[str, Any]:
    labels, _, areas = _label_components(mask)
    main_label = int(np.argmax(areas) + 1) if len(areas) else 0
    rows = []
    failures = []
    for status in anchor_statuses:
        if float(status.get("confidence", 0.0)) < 0.60:
            continue
        row = dict(status)
        component_label = _anchor_component_label(labels, status.get("point_normalized"))
        topology_role = str(status.get("topology_role", "unknown"))
        attachment_expected = status.get("attachment_expected")
        requirement_satisfied = bool(status.get("requirement_satisfied"))
        opening_enclosed = None
        if topology_role == "through_opening":
            opening_enclosed = _background_point_is_enclosed(mask, status.get("point_normalized"))
            requirement_satisfied = bool(requirement_satisfied and opening_enclosed)
            row["requirement_satisfied"] = requirement_satisfied
        if topology_role == "through_opening" and requirement_satisfied:
            boundary_owner = "preserved_enclosed_opening"
        elif component_label == main_label and component_label > 0:
            boundary_owner = "main_subject_component"
        elif component_label > 0 and topology_role == "detached_accessory" and attachment_expected is not True:
            boundary_owner = "declared_detached_accessory"
        elif component_label > 0:
            boundary_owner = "unresolved_detached_component"
        else:
            boundary_owner = "background_or_missing"
        identifier = str(status.get("cross_view_part_id") or status.get("instance_id") or status.get("role") or "unknown")
        if topology_role == "detached_accessory" and attachment_expected is True:
            failures.append(f"contradictory_detached_attachment_semantics:{identifier}")
        if topology_role == "through_opening" and opening_enclosed is not True:
            failures.append(f"through_opening_not_enclosed_by_subject:{identifier}")
        if not requirement_satisfied:
            failures.append(f"required_visible_anchor_not_owned:{identifier}")
        if attachment_expected is True and boundary_owner != "main_subject_component":
            failures.append(f"required_attachment_not_owned_by_main_component:{identifier}")
        row.update({
            "component_label": component_label,
            "main_component_label": main_label,
            "boundary_owner": boundary_owner,
            "opening_enclosed_by_subject": opening_enclosed,
        })
        rows.append(row)
    satisfied = sum(bool(row.get("requirement_satisfied")) for row in rows)
    return {
        "status": "passed" if not failures else "failed",
        "algorithm": "semantic_anchor_final_mask_boundary_ownership_v2",
        "anchors": rows,
        "satisfied_anchor_count": satisfied,
        "unsatisfied_anchor_count": len(rows) - satisfied,
        "hard_failures": sorted(set(failures)),
        "claim_boundary": (
            "Each visible semantic anchor must be owned by foreground, a preserved opening, or an explicitly detached "
            "accessory in the final selected mask. Required attachments must resolve to the main subject component."
        ),
    }


def repair_attachment_components(
    mask: np.ndarray,
    image: np.ndarray,
    part_anchors: list[dict[str, Any]],
    *,
    maximum_gap_ratio: float = 0.045,
    minimum_source_support: float = 0.55,
) -> tuple[np.ndarray, dict[str, Any]]:
    output = np.asarray(mask, dtype=bool).copy()
    repairs = []
    violations = []
    for anchor in part_anchors:
        if anchor.get("attachment_expected") is not True or float(anchor.get("confidence", 0.0)) < 0.60:
            continue
        if anchor.get("topology_role") in {"surface_feature", "through_opening"}:
            continue
        labels, count, areas = _label_components(output)
        if count <= 1:
            continue
        main_label = int(np.argmax(areas) + 1)
        anchor_label = _anchor_component_label(labels, anchor.get("point_normalized"))
        if anchor_label in {0, main_label}:
            if anchor_label == 0:
                violations.append(f"anchor_not_in_subject:{anchor.get('cross_view_part_id') or anchor.get('instance_id')}")
            continue
        bridge = _source_supported_bridge(
            output,
            image,
            main_label=main_label,
            part_label=anchor_label,
            labels=labels,
            maximum_gap_ratio=maximum_gap_ratio,
            minimum_source_support=minimum_source_support,
        )
        bridge["cross_view_part_id"] = str(anchor.get("cross_view_part_id") or anchor.get("instance_id") or "")
        repairs.append(bridge)
        if bridge["status"] == "repaired":
            output |= bridge.pop("_bridge_mask")
        else:
            bridge.pop("_bridge_mask", None)
            violations.append(f"attachment_gap_not_source_supported:{bridge['cross_view_part_id']}")
    report = {
        "status": "passed" if not violations else "failed",
        "algorithm": "source_supported_anchor_attachment_bridge_v1",
        "repair_count": sum(row["status"] == "repaired" for row in repairs),
        "repairs": repairs,
        "hard_failures": violations,
    }
    return output, report


def analyze_mask_structure(mask: np.ndarray, anchors: list[dict[str, Any]]) -> dict[str, Any]:
    labels, count, areas = _label_components(mask)
    area = max(int(np.count_nonzero(mask)), 1)
    threshold = max(16, round(area * 0.0005))
    significant_labels = {index + 1 for index, value in enumerate(areas) if int(value) >= threshold}
    main_label = int(np.argmax(areas) + 1) if len(areas) else 0
    unresolved = []
    for label in sorted(significant_labels - {main_label}):
        matching = [
            anchor for anchor in anchors
            if _anchor_component_label(labels, anchor.get("point_normalized")) == label
            and float(anchor.get("confidence", 0.0)) >= 0.60
        ]
        explained_detached = any(anchor.get("topology_role") == "detached_accessory" for anchor in matching)
        if not explained_detached:
            unresolved.append({
                "component_label": label,
                "area_pixels": int(areas[label - 1]),
                "anchor_ids": [str(anchor.get("cross_view_part_id") or anchor.get("instance_id") or "") for anchor in matching],
            })
    return {
        "component_count": count,
        "significant_component_count": len(significant_labels),
        "main_component_area_ratio": round(float(areas[main_label - 1]) / area, 6) if main_label else 0.0,
        "unresolved_significant_component_count": len(unresolved),
        "unresolved_significant_components": unresolved,
    }


def remove_unanchored_tiny_components(
    mask: np.ndarray,
    anchors: list[dict[str, Any]],
    *,
    maximum_area_ratio: float = 0.004,
) -> tuple[np.ndarray, dict[str, Any]]:
    output = np.asarray(mask, dtype=bool).copy()
    labels, count, areas = _label_components(output)
    total_area = max(int(np.count_nonzero(output)), 1)
    main_label = int(np.argmax(areas) + 1) if len(areas) else 0
    removed = []
    preserved = []
    for label in range(1, count + 1):
        if label == main_label:
            continue
        area = int(areas[label - 1])
        area_ratio = area / total_area
        matching = [
            anchor for anchor in anchors
            if _anchor_component_label(labels, anchor.get("point_normalized")) == label
            and float(anchor.get("confidence", 0.0)) >= 0.60
        ]
        if not matching and area_ratio <= maximum_area_ratio:
            output[labels == label] = False
            removed.append({"component_label": label, "area_pixels": area, "area_ratio": round(area_ratio, 6)})
        else:
            preserved.append({
                "component_label": label,
                "area_pixels": area,
                "area_ratio": round(area_ratio, 6),
                "anchor_ids": [
                    str(anchor.get("cross_view_part_id") or anchor.get("instance_id") or "") for anchor in matching
                ],
            })
    return output, {
        "status": "repaired" if removed else "not_required",
        "algorithm": "unanchored_tiny_island_rejection_v1",
        "maximum_area_ratio": maximum_area_ratio,
        "removed_component_count": len(removed),
        "removed_components": removed,
        "preserved_components": preserved,
        "claim_boundary": (
            "Only components below the declared area threshold and unsupported by any high-confidence dynamic part "
            "anchor are removed. Larger or semantically anchored components remain for explicit review."
        ),
    }


def _source_supported_bridge(
    mask: np.ndarray,
    image: np.ndarray,
    *,
    main_label: int,
    part_label: int,
    labels: np.ndarray,
    maximum_gap_ratio: float,
    minimum_source_support: float,
) -> dict[str, Any]:
    try:
        from scipy import ndimage
    except ImportError:
        return {"status": "rejected", "reason": "scipy_required_for_attachment_bridge", "_bridge_mask": np.zeros_like(mask)}
    main = labels == main_label
    part = labels == part_label
    distances, indices = ndimage.distance_transform_edt(~main, return_indices=True)
    part_y, part_x = np.where(part)
    best = int(np.argmin(distances[part_y, part_x]))
    y2, x2 = int(part_y[best]), int(part_x[best])
    gap_pixels = float(distances[y2, x2])
    y1, x1 = int(indices[0, y2, x2]), int(indices[1, y2, x2])
    maximum_gap = max(3.0, min(mask.shape) * maximum_gap_ratio)
    bridge = Image.new("L", (mask.shape[1], mask.shape[0]), 0)
    width = max(3, round(min(mask.shape) * 0.006))
    ImageDraw.Draw(bridge).line((x1, y1, x2, y2), fill=255, width=width)
    bridge_mask = np.asarray(bridge) > 0
    gap_mask = bridge_mask & ~mask
    support_ratio = _corridor_source_support(image, mask, gap_mask, (y1, x1), (y2, x2))
    gap_allowed = bool(gap_pixels <= maximum_gap)
    source_supported = bool(support_ratio >= minimum_source_support)
    accepted = bool(gap_allowed and source_supported)
    if accepted:
        reason = "source_supported_short_attachment_gap"
    elif not gap_allowed:
        reason = "attachment_gap_too_large"
    else:
        reason = "attachment_gap_lacks_source_support"
    return {
        "status": "repaired" if accepted else "rejected",
        "gap_pixels": round(gap_pixels, 3),
        "maximum_gap_pixels": round(maximum_gap, 3),
        "source_support_ratio": round(support_ratio, 4),
        "minimum_source_support_ratio": minimum_source_support,
        "reason": reason,
        "_bridge_mask": bridge_mask if accepted else np.zeros_like(mask),
    }


def _corridor_source_support(
    image: np.ndarray,
    mask: np.ndarray,
    gap_mask: np.ndarray,
    first: tuple[int, int],
    second: tuple[int, int],
) -> float:
    pixels = np.asarray(image, dtype=np.float32)
    gap_pixels = pixels[gap_mask]
    if not len(gap_pixels):
        return 1.0
    radius = max(3, round(min(mask.shape) * 0.012))
    endpoint_colors = []
    for y, x in (first, second):
        yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
        disk = (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
        samples = pixels[disk & mask]
        if len(samples):
            endpoint_colors.append(np.median(samples, axis=0))
    if not endpoint_colors:
        return 0.0
    colors = np.asarray(endpoint_colors)
    distances = np.min(np.linalg.norm(gap_pixels[:, None, :] - colors[None, :, :], axis=2), axis=1)
    return float(np.mean(distances <= 72.0))


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    try:
        from scipy import ndimage

        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    except ImportError:
        from .subject_mask_topology import _label_components_scanline

        labels, count = _label_components_scanline(mask)
    areas = np.bincount(labels.ravel())[1:] if count else np.asarray([], dtype=np.int64)
    return labels.astype(np.int32, copy=False), int(count), areas


def _anchor_component_label(labels: np.ndarray, point: Any) -> int:
    if not isinstance(point, list) or len(point) != 2:
        return 0
    height, width = labels.shape
    x = min(width - 1, max(0, round(float(point[0]) * (width - 1))))
    y = min(height - 1, max(0, round(float(point[1]) * (height - 1))))
    radius = max(2, round(min(height, width) * 0.012))
    region = labels[max(0, y - radius):min(height, y + radius + 1), max(0, x - radius):min(width, x + radius + 1)]
    values = region[region > 0]
    return int(np.bincount(values).argmax()) if len(values) else 0


def _background_point_is_enclosed(mask: np.ndarray, point: Any) -> bool:
    if not isinstance(point, list) or len(point) != 2:
        return False
    height, width = mask.shape
    x = min(width - 1, max(0, round(float(point[0]) * (width - 1))))
    y = min(height - 1, max(0, round(float(point[1]) * (height - 1))))
    if bool(mask[y, x]):
        return False
    labels, _, _ = _label_components(~np.asarray(mask, dtype=bool))
    label = int(labels[y, x])
    if label <= 0:
        return False
    return not bool(
        np.any(labels[0, :] == label)
        or np.any(labels[-1, :] == label)
        or np.any(labels[:, 0] == label)
        or np.any(labels[:, -1] == label)
    )


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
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
