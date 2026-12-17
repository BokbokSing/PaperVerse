from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .subject_mask_fusion import evaluate_part_anchor_mask_statuses


ROOT = Path(__file__).resolve().parents[2]


def build_subject_completeness_graph(
    view_pose_graph: Path | str | dict[str, Any],
    mask_fusion_report: Path | str | dict[str, Any],
    *,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    pose = _load_json(view_pose_graph)
    masks = _load_json(mask_fusion_report)
    pose_by_id = {str(item["capture_id"]): item for item in pose.get("views", [])}
    mask_by_id = {str(item["capture_id"]): item for item in masks.get("views", [])}
    observed_instances: dict[str, set[str]] = {}
    for capture_id, view in pose_by_id.items():
        observed_instances[capture_id] = {
            _instance_key(anchor)
            for anchor in view.get("part_anchors", [])
            if float(anchor.get("confidence", 0.0)) >= 0.65
        }

    final_statuses = {
        capture_id: {
            _instance_key(status): status
            for status in _final_anchor_statuses(
                mask_by_id.get(capture_id, {}),
                pose_by_id.get(capture_id, {}),
            )
            if float(status.get("confidence", 0.0)) >= 0.65
        }
        for capture_id in pose_by_id
    }
    clean_instances = set()
    for capture_id, instances in observed_instances.items():
        mask = mask_by_id.get(capture_id, {})
        if mask.get("quality_passed") and mask.get("topology", {}).get("status") == "passed":
            statuses = final_statuses.get(capture_id, {})
            clean_instances.update(
                instance for instance in instances
                if _status_requirement_satisfied(statuses.get(instance))
            )

    views = []
    for capture_id, view in pose_by_id.items():
        mask = mask_by_id.get(capture_id, {})
        topology = mask.get("topology", {})
        required = sorted(observed_instances.get(capture_id, set()))
        statuses = final_statuses.get(capture_id, {})
        satisfied = sorted(
            instance for instance in required
            if _status_requirement_satisfied(statuses.get(instance))
            or (not statuses and _anchor_instance_retained(view, topology, instance))
        )
        anchor_recall = len(satisfied) / len(required) if required else 1.0
        source_completeness = float(view.get("subject_completeness", 0.0))
        clean = bool(
            mask.get("quality_passed")
            and topology.get("status") == "passed"
            and mask.get("semantic_holes", {}).get("status", "passed") == "passed"
        )
        source_supported_silhouette = bool(mask.get("source_supported_silhouette"))
        missing = sorted(set(required) - set(satisfied))
        recoverable = sorted(instance for instance in missing if instance in clean_instances)
        if clean and source_completeness >= 0.82 and (
            anchor_recall >= 0.85 or source_supported_silhouette
        ):
            state = "clean_complete"
        elif missing and len(recoverable) == len(missing):
            state = "cross_view_recoverable"
        elif source_completeness >= 0.72 and (not clean or anchor_recall < 0.85):
            state = "mask_incomplete_repairable"
        elif float(view.get("identity_consistency", 0.0)) >= 0.80 and source_completeness >= 0.45:
            state = "generative_completion_required"
        else:
            state = "insufficient_evidence"
        views.append({
            "capture_id": capture_id,
            "state": state,
            "source_completeness": round(source_completeness, 4),
            "mask_quality_passed": bool(mask.get("quality_passed")),
            "topology_passed": topology.get("status") == "passed",
            "dynamic_anchor_recall": round(anchor_recall, 4),
            "source_supported_silhouette": source_supported_silhouette,
            "required_visible_instances": required,
            "satisfied_visible_instances": satisfied,
            "missing_visible_instances": missing,
            "cross_view_recoverable_instances": recoverable,
            "source_path": view.get("normalized_path", ""),
            "clean_rgba_path": mask.get("rgba_path", ""),
        })

    state_counts: dict[str, int] = {}
    for item in views:
        state_counts[item["state"]] = state_counts.get(item["state"], 0) + 1
    usable = sum(item["state"] == "clean_complete" for item in views)
    output = {
        "schema_version": "v1.11",
        "stage": "subject_completeness_graph",
        "status": "passed" if usable >= 3 else "needs_repair",
        "algorithm": "dynamic_anchor_cross_view_completeness_v1",
        "views": views,
        "metrics": {
            "view_count": len(views),
            "clean_complete_view_count": usable,
            "state_counts": state_counts,
        },
        "claims": {
            "can_claim_three_clean_complete_views": usable >= 3,
            "can_claim_generated_pixels_are_source_evidence": False,
        },
        "hard_failures": [] if usable >= 3 else ["fewer_than_three_clean_complete_subject_views"],
    }
    if report_path:
        _write_json(Path(report_path), output)
    return output


def _anchor_instance_retained(view: dict[str, Any], topology: dict[str, Any], instance: str) -> bool:
    anchors = [
        anchor for anchor in view.get("part_anchors", [])
        if float(anchor.get("confidence", 0.0)) >= 0.65
    ]
    statuses = topology.get("anchor_statuses", [])
    for anchor in anchors:
        if _instance_key(anchor) != instance:
            continue
        point = anchor.get("point_normalized", [0.0, 0.0])
        for status in statuses:
            candidate = status.get("point_normalized", [1.0, 1.0])
            if abs(float(point[0]) - float(candidate[0])) <= 0.005 and abs(float(point[1]) - float(candidate[1])) <= 0.005:
                return bool(status.get("retained"))
    return False


def _status_requirement_satisfied(status: dict[str, Any] | None) -> bool:
    if not status:
        return False
    return bool(status.get("requirement_satisfied", status.get("retained", False)))


def _final_anchor_statuses(mask: dict[str, Any], view: dict[str, Any]) -> list[dict[str, Any]]:
    recorded = mask.get("part_anchor_statuses", [])
    if recorded:
        return list(recorded)
    path = Path(str(mask.get("mask_path", "")))
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        return []
    final_mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8) >= 128
    return evaluate_part_anchor_mask_statuses(final_mask, list(view.get("part_anchors", [])))


def _instance_key(anchor: dict[str, Any]) -> str:
    cross_view_part_id = str(anchor.get("cross_view_part_id", "")).strip()
    if cross_view_part_id:
        return f"part:{cross_view_part_id}"
    role = str(anchor.get("role", "unknown"))
    instance = str(anchor.get("instance_id", ""))
    return f"{role}:{instance}" if instance else role


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
