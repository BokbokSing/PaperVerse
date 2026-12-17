from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def build_cross_view_completion_controls(
    view_pose_graph: Path | str | dict[str, Any],
    completeness_graph: Path | str | dict[str, Any],
    *,
    output_dir: Path | str,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    pose = _load_json(view_pose_graph)
    completeness = _load_json(completeness_graph)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pose_by_id = {str(item["capture_id"]): item for item in pose.get("views", [])}
    complete_by_id = {str(item["capture_id"]): item for item in completeness.get("views", [])}
    controls = []
    for capture_id, item in complete_by_id.items():
        if item.get("state") != "cross_view_recoverable":
            continue
        target_view = pose_by_id.get(capture_id, {})
        target_path = _resolve_path(str(target_view.get("normalized_path", "")))
        if not target_path.is_file():
            continue
        image = Image.open(target_path).convert("RGB")
        control = Image.new("RGBA", image.size, (0, 0, 0, 0))
        evidence_mask = Image.new("L", image.size, 0)
        control_draw = ImageDraw.Draw(control)
        mask_draw = ImageDraw.Draw(evidence_mask)
        transfers = []
        for instance in item.get("cross_view_recoverable_instances", []):
            target_anchor = _anchor_for_instance(target_view, instance)
            source = _source_for_instance(pose_by_id, complete_by_id, instance, exclude=capture_id)
            if not target_anchor or not source:
                continue
            source_view, source_anchor = source
            source_image = Image.open(_resolve_path(str(source_view["normalized_path"]))).convert("RGB")
            color = _sample_color(source_image, source_anchor["point_normalized"])
            x = round(float(target_anchor["point_normalized"][0]) * (image.width - 1))
            y = round(float(target_anchor["point_normalized"][1]) * (image.height - 1))
            radius = max(12, round(min(image.size) * 0.035))
            bounds = (x - radius, y - radius, x + radius, y + radius)
            control_draw.ellipse(bounds, fill=(*color, 210))
            mask_draw.ellipse(bounds, fill=255)
            transfers.append({
                "instance": instance,
                "source_capture_id": source_view["capture_id"],
                "target_capture_id": capture_id,
                "source_anchor": source_anchor["point_normalized"],
                "target_anchor": target_anchor["point_normalized"],
                "sampled_source_color": list(color),
                "evidence_type": "cross_view_part_anchor_and_color_control",
            })
        if not transfers:
            continue
        control_path = output_dir / f"{capture_id}_cross_view_control.png"
        mask_path = output_dir / f"{capture_id}_cross_view_evidence_mask.png"
        control.save(control_path, optimize=True)
        evidence_mask.save(mask_path, optimize=True)
        controls.append({
            "capture_id": capture_id,
            "status": "control_ready",
            "control_map": _display_path(control_path),
            "cross_view_evidence_mask": _display_path(mask_path),
            "transfers": transfers,
            "claims": {
                "can_claim_cross_view_source_control": True,
                "can_claim_photometric_source_reprojection": False,
                "can_claim_completed_hunyuan_input": False,
            },
        })
    output = {
        "schema_version": "v1.11",
        "stage": "cross_view_subject_completion",
        "status": "not_required" if not controls else "controls_ready",
        "algorithm": "source_view_part_anchor_color_control_v1",
        "controls": controls,
        "claims": {
            "can_claim_real_source_view_evidence": bool(controls),
            "can_claim_generated_or_reprojected_pixels_are_source_observed": False,
        },
        "claim_boundary": (
            "This stage transfers real-view part anchors and sampled colors into target-view control maps. Without "
            "metric dense correspondence it does not claim pixel-accurate reprojection or a completed image."
        ),
    }
    if report_path:
        _write_json(Path(report_path), output)
    return output


def _source_for_instance(
    pose_by_id: dict[str, dict[str, Any]],
    complete_by_id: dict[str, dict[str, Any]],
    instance: str,
    *,
    exclude: str,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    candidates = []
    for capture_id, view in pose_by_id.items():
        if capture_id == exclude or complete_by_id.get(capture_id, {}).get("state") != "clean_complete":
            continue
        anchor = _anchor_for_instance(view, instance)
        if anchor:
            candidates.append((float(anchor.get("confidence", 0.0)), view, anchor))
    if not candidates:
        return None
    _, view, anchor = max(candidates, key=lambda item: item[0])
    return view, anchor


def _anchor_for_instance(view: dict[str, Any], instance: str) -> dict[str, Any] | None:
    for anchor in view.get("part_anchors", []):
        cross_view_part_id = str(anchor.get("cross_view_part_id", "")).strip()
        role = str(anchor.get("role", "unknown"))
        instance_id = str(anchor.get("instance_id", ""))
        key = f"part:{cross_view_part_id}" if cross_view_part_id else (
            f"{role}:{instance_id}" if instance_id else role
        )
        if key == instance:
            return anchor
    return None


def _sample_color(image: Image.Image, point: list[float]) -> tuple[int, int, int]:
    array = np.asarray(image, dtype=np.uint8)
    x = min(image.width - 1, max(0, round(float(point[0]) * (image.width - 1))))
    y = min(image.height - 1, max(0, round(float(point[1]) * (image.height - 1))))
    radius = max(2, round(min(image.size) * 0.008))
    region = array[max(0, y - radius):min(image.height, y + radius + 1), max(0, x - radius):min(image.width, x + radius + 1)]
    color = np.median(region.reshape(-1, 3), axis=0) if region.size else np.asarray([128, 128, 128])
    return tuple(int(value) for value in color)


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
