from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from .config import Settings


class SubjectMaskAdapterError(RuntimeError):
    pass


def write_subject_mask_adapter_report(
    settings: Settings,
    image_path: Path,
    reports_dir: Path,
    component_report: dict[str, Any],
    *,
    intended_subject: str = "",
    selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    request_path = reports_dir / "subject_mask_adapter_request.json"
    output_path = reports_dir / "subject_mask_adapter_output.json"
    report_path = reports_dir / "subject_mask_adapter_report.json"
    request = _build_request(image_path, component_report, intended_subject, selection or {})
    request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd_text = os.environ.get("SUBJECT_MASK_ADAPTER_CMD", "").strip() or _default_subject_mask_adapter_cmd()
    if not cmd_text:
        report = _diagnostic_report(
            settings,
            status="not_configured",
            reason="SUBJECT_MASK_ADAPTER_CMD is not configured; SAM2/Grounded-SAM2 subject masks were not generated.",
            request_path=request_path,
            candidates=[],
        )
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    cmd = shlex.split(cmd_text) + ["--request", str(request_path), "--output", str(output_path)]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=900)
    if proc.returncode != 0:
        report = _diagnostic_report(
            settings,
            status="failed",
            reason="Configured subject mask adapter returned a non-zero exit code.",
            request_path=request_path,
            candidates=[],
            command=cmd,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SubjectMaskAdapterError(report["reason"])
    if not output_path.exists():
        report = _diagnostic_report(
            settings,
            status="failed",
            reason="Configured subject mask adapter did not write its output JSON.",
            request_path=request_path,
            candidates=[],
            command=cmd,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SubjectMaskAdapterError(report["reason"])

    output = json.loads(output_path.read_text(encoding="utf-8"))
    candidates = output.get("candidates", [])
    selected = _select_candidate(output, candidates)
    report = _diagnostic_report(
        settings,
        status="succeeded",
        reason="Configured subject mask adapter generated SAM/Grounded-SAM subject mask candidates.",
        request_path=request_path,
        candidates=candidates,
        command=cmd,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )
    report["adapter_output"] = "reports/subject_mask_adapter_output.json"
    report["selected_candidate"] = selected or {}
    report["usable_for_product_evidence"] = bool(selected)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def selected_subject_mask_candidate(report: dict[str, Any]) -> dict[str, Any] | None:
    candidate = report.get("selected_candidate")
    if not isinstance(candidate, dict) or not candidate:
        return None
    mask_path = candidate.get("mask_path")
    if not mask_path:
        return None
    try:
        confidence = float(candidate.get("confidence", 0.0) or 0.0)
        single_subject = float(candidate.get("single_subject_score", confidence) or 0.0)
        completeness = float(candidate.get("completeness_score", confidence) or 0.0)
    except (TypeError, ValueError):
        return None
    if min(confidence, single_subject, completeness) < 0.55:
        return None
    if not Path(str(mask_path)).exists():
        return None
    return candidate


def _build_request(
    image_path: Path,
    component_report: dict[str, Any],
    intended_subject: str,
    selection: dict[str, Any],
) -> dict[str, Any]:
    label = selection.get("selected_subject_label") or intended_subject or "single foreground object"
    call_plan = []
    for prompt in _unique([
        str(intended_subject or "").strip(),
        str(label).strip(),
        f"single complete {label}",
        f"central complete {label}",
        "one complete foreground object",
    ]):
        if prompt:
            call_plan.append({"type": "grounded_sam2_text", "prompt": prompt})

    for source, bbox in _candidate_bboxes(component_report, selection):
        call_plan.append({"type": "sam2_box", "source": source, "bbox_pixels": bbox})
        call_plan.append({
            "type": "sam2_point",
            "source": source,
            "point_pixels": {"x": bbox["x"] + bbox["width"] / 2, "y": bbox["y"] + bbox["height"] / 2},
            "positive": True,
        })

    return {
        "stage": "subject_mask_adapter",
        "adapter_contract": "multi_call_grounded_sam2_sam2_subject_masks_v1",
        "source_image": str(image_path.resolve()),
        "intended_subject": intended_subject,
        "agent_selection": selection,
        "component_report": component_report,
        "sam_call_plan": call_plan,
        "scoring_policy": {
            "prefer": ["single complete object", "central object if several are equivalent", "high mask confidence", "low edge cutoff"],
            "reject": ["whole multi-object cluster", "severely cropped object", "mask dominated by background", "mask with large neighboring-object fragments"],
        },
        "expected_output": {
            "candidates": [
                {
                    "candidate_id": "sam2_box_001",
                    "mask_path": "absolute PNG path",
                    "source": "sam2_box|sam2_point|grounded_sam2_text|sam2_auto",
                    "bbox_pixels": {"x": 0, "y": 0, "width": 0, "height": 0},
                    "confidence": 0.0,
                    "single_subject_score": 0.0,
                    "completeness_score": 0.0,
                    "reason": "why this mask is or is not the selected single subject",
                }
            ],
            "selected_candidate_id": "sam2_box_001",
        },
    }


def _candidate_bboxes(component_report: dict[str, Any], selection: dict[str, Any]) -> list[tuple[str, dict[str, int]]]:
    bboxes: list[tuple[str, dict[str, int]]] = []
    selected_bbox = _bbox(selection.get("selected_subject_bbox_pixels"))
    if selected_bbox:
        bboxes.append(("agent_selected_subject_bbox", selected_bbox))
        bboxes.append(("agent_selected_subject_bbox_expanded", _expanded_bbox(selected_bbox)))
    for item in component_report.get("components", []):
        bbox = _bbox(item.get("bbox_pixels"))
        if bbox:
            bboxes.append((f"component_{item.get('component_index', 'unknown')}", bbox))
            bboxes.extend(_split_bbox_candidates(bbox))
    return [(source, bbox) for source, bbox in _unique_bbox_sources(bboxes)]


def _split_bbox_candidates(bbox: dict[str, int]) -> list[tuple[str, dict[str, int]]]:
    x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
    if w < h * 1.6:
        return []
    slice_w = max(8, round(w / 3))
    center_w = max(8, round(w / 3.2))
    return [
        ("left_third_bbox", {"x": x, "y": y, "width": slice_w, "height": h}),
        ("center_third_bbox", {"x": x + round((w - center_w) / 2), "y": y, "width": center_w, "height": h}),
        ("right_third_bbox", {"x": x + w - slice_w, "y": y, "width": slice_w, "height": h}),
    ]


def _expanded_bbox(bbox: dict[str, int]) -> dict[str, int]:
    pad_x = max(4, round(bbox["width"] * 0.12))
    top_pad = max(6, round(bbox["height"] * 0.22))
    bottom_pad = max(4, round(bbox["height"] * 0.08))
    return {
        "x": bbox["x"] - pad_x,
        "y": bbox["y"] - top_pad,
        "width": bbox["width"] + pad_x * 2,
        "height": bbox["height"] + top_pad + bottom_pad,
    }


def _select_candidate(output: dict[str, Any], candidates: list[Any]) -> dict[str, Any] | None:
    selected_id = output.get("selected_candidate_id")
    if selected_id:
        for item in candidates:
            if isinstance(item, dict) and item.get("candidate_id") == selected_id:
                return item
    valid = [item for item in candidates if isinstance(item, dict)]
    if not valid:
        return None
    ranked = sorted(
        valid,
        key=lambda item: (
            float(item.get("single_subject_score", 0.0) or 0.0),
            float(item.get("completeness_score", 0.0) or 0.0),
            float(item.get("confidence", 0.0) or 0.0),
        ),
        reverse=True,
    )
    return ranked[0]


def _diagnostic_report(
    settings: Settings,
    *,
    status: str,
    reason: str,
    request_path: Path,
    candidates: list[Any],
    command: list[str] | None = None,
    stdout: str = "",
    stderr: str = "",
) -> dict[str, Any]:
    return {
        "stage": "subject_mask_adapter",
        "status": status,
        "reason": reason,
        "sam2_home": settings.sam2_home,
        "sam2_available": bool(settings.sam2_home and Path(settings.sam2_home).exists()),
        "grounded_sam2_home": os.environ.get("GROUNDED_SAM2_HOME", ""),
        "grounded_sam2_available": bool(os.environ.get("GROUNDED_SAM2_HOME", "") and Path(os.environ.get("GROUNDED_SAM2_HOME", "")).exists()),
        "request": "reports/subject_mask_adapter_request.json",
        "request_file_exists": request_path.exists(),
        "candidates": candidates,
        "selected_candidate": {},
        "usable_for_product_evidence": False,
        "command": command or [],
        "stdout_tail": stdout[-2000:],
        "stderr_tail": stderr[-2000:],
    }


def _default_subject_mask_adapter_cmd() -> str:
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "run_subject_mask_sam2.py"
    python_bin = root / ".venv-sf3d" / "bin" / "python"
    checkpoint = root / "vendor" / "sam2" / "checkpoints" / "sam2.1_hiera_tiny.pt"
    if script.exists() and python_bin.exists() and checkpoint.exists():
        return f"{python_bin} {script}"
    return ""


def _bbox(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    try:
        bbox = {key: int(round(float(value[key]))) for key in ("x", "y", "width", "height")}
    except (KeyError, TypeError, ValueError):
        return None
    if bbox["width"] <= 0 or bbox["height"] <= 0:
        return None
    return bbox


def _unique(values: list[str]) -> list[str]:
    seen = set()
    unique = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            unique.append(value)
    return unique


def _unique_bbox_sources(values: list[tuple[str, dict[str, int]]]) -> list[tuple[str, dict[str, int]]]:
    seen = set()
    unique = []
    for source, bbox in values:
        key = (bbox["x"], bbox["y"], bbox["width"], bbox["height"])
        if key in seen:
            continue
        seen.add(key)
        unique.append((source, bbox))
    return unique
