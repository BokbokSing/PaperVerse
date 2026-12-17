from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local SAM2 subject-mask candidates from a request JSON.")
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    request = json.loads(args.request.read_text(encoding="utf-8"))
    output_dir = args.output.parent / "subject_mask_adapter_masks"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = Path(request["source_image"])
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    height, width = image_np.shape[:2]

    device, device_report = _resolve_device(os.environ.get("SAM2_DEVICE", "auto"))
    model_cfg = os.environ.get("SAM2_MODEL_CFG", "configs/sam2.1/sam2.1_hiera_t.yaml")
    checkpoint = Path(os.environ.get("SAM2_CHECKPOINT", "vendor/sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    sam2_home = Path(os.environ.get("SAM2_HOME", "vendor/sam2"))
    if not checkpoint.exists():
        _write_output(
            args.output,
            request,
            status="failed",
            reason=f"SAM2 checkpoint does not exist: {checkpoint}",
            candidates=[],
            skipped_calls=[],
            selected_candidate_id="",
            device_report=device_report,
            model_cfg=model_cfg,
            checkpoint=checkpoint,
        )
        return 2
    if sam2_home.exists():
        sys.path.insert(0, str(sam2_home.resolve()))

    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except Exception as exc:
        _write_output(
            args.output,
            request,
            status="failed",
            reason=f"SAM2 import failed: {type(exc).__name__}: {exc}",
            candidates=[],
            skipped_calls=[],
            selected_candidate_id="",
            device_report=device_report,
            model_cfg=model_cfg,
            checkpoint=checkpoint,
        )
        return 2

    try:
        model = build_sam2(model_cfg, str(checkpoint), device=device)
        predictor = SAM2ImagePredictor(model)
        predictor.set_image(image_np)
    except Exception as exc:
        _write_output(
            args.output,
            request,
            status="failed",
            reason=f"SAM2 model initialization failed: {type(exc).__name__}: {exc}",
            candidates=[],
            skipped_calls=[],
            selected_candidate_id="",
            device_report=device_report,
            model_cfg=model_cfg,
            checkpoint=checkpoint,
        )
        return 2

    candidates: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    call_plan = request.get("sam_call_plan", [])
    for index, call in enumerate(call_plan):
        call_type = call.get("type")
        if call_type == "grounded_sam2_text":
            skipped.append({
                "index": index,
                "type": call_type,
                "reason": "Grounded-SAM2/GroundingDINO text grounding is not installed; SAM2 box/point prompts still run.",
                "prompt": call.get("prompt", ""),
            })
            continue
        try:
            masks, scores = _predict_call(predictor, call, width, height)
        except Exception as exc:
            skipped.append({
                "index": index,
                "type": call_type,
                "source": call.get("source", ""),
                "reason": f"{type(exc).__name__}: {exc}",
            })
            continue
        for mask_index, mask in enumerate(masks):
            score = float(scores[mask_index]) if mask_index < len(scores) else 0.0
            candidate = _candidate_from_mask(
                request,
                call,
                index,
                mask_index,
                mask,
                score,
                width,
                height,
                output_dir,
            )
            if candidate:
                candidates.append(candidate)

    _apply_cross_candidate_detail_warnings(request, candidates)
    selected = _select_candidate(candidates)
    _write_output(
        args.output,
        request,
        status="succeeded",
        reason="SAM2 generated subject mask candidates from box/point prompts.",
        candidates=candidates,
        skipped_calls=skipped,
        selected_candidate_id=selected.get("candidate_id", "") if selected else "",
        device_report=device_report,
        model_cfg=model_cfg,
        checkpoint=checkpoint,
    )
    return 0


def _resolve_device(requested: str) -> tuple[str, dict[str, Any]]:
    import torch

    requested = (requested or "auto").lower()
    mps_built = bool(torch.backends.mps.is_built())
    try:
        mps_available = bool(torch.backends.mps.is_available())
    except Exception:
        mps_available = False
    cuda_available = bool(torch.cuda.is_available())
    if requested == "auto":
        if cuda_available:
            device = "cuda"
        elif mps_available:
            device = "mps"
        else:
            device = "cpu"
    elif requested == "mps" and not mps_available:
        device = "cpu"
    elif requested == "cuda" and not cuda_available:
        device = "cpu"
    else:
        device = requested
    report = {
        "requested": requested,
        "resolved": device,
        "torch_version": getattr(torch, "__version__", ""),
        "mps_built": mps_built,
        "mps_available": mps_available,
        "cuda_available": cuda_available,
        "warning": "",
    }
    if requested in {"mps", "auto"} and not mps_available:
        try:
            torch.ones(1, device="mps")
        except Exception as exc:
            report["warning"] = f"MPS unavailable; using CPU. PyTorch error: {type(exc).__name__}: {exc}"
    return device, report


def _predict_call(predictor: Any, call: dict[str, Any], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    call_type = call.get("type")
    if call_type == "sam2_box":
        bbox = _clip_bbox(call.get("bbox_pixels", {}), width, height)
        box = np.array([bbox["x"], bbox["y"], bbox["x"] + bbox["width"], bbox["y"] + bbox["height"]], dtype=np.float32)
        masks, scores, _ = predictor.predict(box=box, multimask_output=True)
        return masks, scores
    if call_type == "sam2_point":
        point = call.get("point_pixels", {})
        x = min(max(float(point.get("x", width / 2)), 0.0), float(width - 1))
        y = min(max(float(point.get("y", height / 2)), 0.0), float(height - 1))
        points = np.array([[x, y]], dtype=np.float32)
        labels = np.array([1 if call.get("positive", True) else 0], dtype=np.int32)
        masks, scores, _ = predictor.predict(point_coords=points, point_labels=labels, multimask_output=True)
        return masks, scores
    raise ValueError(f"unsupported SAM2 call type: {call_type}")


def _candidate_from_mask(
    request: dict[str, Any],
    call: dict[str, Any],
    call_index: int,
    mask_index: int,
    raw_mask: np.ndarray,
    confidence: float,
    width: int,
    height: int,
    output_dir: Path,
) -> dict[str, Any] | None:
    mask = np.asarray(raw_mask) > 0
    if not mask.any():
        return None
    bbox = _mask_bbox(mask)
    area_ratio = float(mask.sum()) / float(width * height)
    if area_ratio < 0.005 or area_ratio > 0.85:
        return None
    component_stats = _component_stats(mask)
    edge_contact = _edge_contact(mask)
    prompt_bbox = _call_bbox(call, width, height)
    bbox_agreement = _bbox_iou(bbox, prompt_bbox) if prompt_bbox else 0.5
    detail_risk = _detail_preservation_risk(request, call, bbox, prompt_bbox)
    single_subject_score = _clamp(
        0.55 * confidence
        + 0.25 * min(1.0, component_stats["largest_component_area_ratio"] / max(area_ratio, 1e-6))
        + 0.20 * bbox_agreement
        - 0.20 * edge_contact
        - 0.10 * max(0, component_stats["component_count"] - 1)
        - 0.15 * detail_risk
    )
    completeness_score = _clamp(
        0.45 * confidence
        + 0.25 * bbox_agreement
        + 0.20 * _reasonable_area_score(area_ratio)
        + 0.10 * (1.0 - edge_contact)
        - 0.30 * detail_risk
    )
    candidate_id = f"{call.get('type', 'sam2')}_{call_index:03d}_{mask_index:02d}"
    mask_path = output_dir / f"{candidate_id}.png"
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(mask_path)
    return {
        "candidate_id": candidate_id,
        "mask_path": str(mask_path.resolve()),
        "source": call.get("type"),
        "prompt_source": call.get("source", ""),
        "prompt": call.get("prompt", ""),
        "bbox_pixels": bbox,
        "area_ratio": area_ratio,
        "confidence": round(confidence, 4),
        "single_subject_score": round(single_subject_score, 4),
        "completeness_score": round(completeness_score, 4),
        "component_count": component_stats["component_count"],
        "edge_contact_ratio": round(edge_contact, 4),
        "bbox_agreement": round(bbox_agreement, 4),
        "detail_preservation_risk": round(detail_risk, 4),
        "reason": _candidate_reason(request, call, single_subject_score, completeness_score, component_stats, edge_contact, detail_risk),
    }


def _select_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    agent_candidates = [
        item for item in candidates
        if str(item.get("prompt_source", "")).startswith("agent_selected_subject_bbox")
        and min(float(item.get("single_subject_score", 0.0)), float(item.get("completeness_score", 0.0))) >= 0.55
    ]
    pool = agent_candidates or candidates
    ranked = sorted(
        pool,
        key=lambda item: (
            float(item.get("single_subject_score", 0.0)),
            float(item.get("completeness_score", 0.0)),
            float(item.get("confidence", 0.0)),
            -float(item.get("edge_contact_ratio", 1.0)),
        ),
        reverse=True,
    )
    return ranked[0]


def _apply_cross_candidate_detail_warnings(request: dict[str, Any], candidates: list[dict[str, Any]]) -> None:
    if not _has_top_detail_subject(request):
        return
    expanded = [
        item for item in candidates
        if "expanded" in str(item.get("prompt_source", "")) and float(item.get("single_subject_score", 0.0)) >= 0.65
    ]
    if not expanded:
        return
    best_top = min(int(item["bbox_pixels"]["y"]) for item in expanded if isinstance(item.get("bbox_pixels"), dict))
    for item in candidates:
        source = str(item.get("prompt_source", ""))
        if source != "agent_selected_subject_bbox":
            continue
        bbox = item.get("bbox_pixels", {})
        if not isinstance(bbox, dict):
            continue
        gap = int(bbox.get("y", 0)) - best_top
        if gap <= max(8, int(bbox.get("height", 1)) * 0.06):
            continue
        risk = _clamp((gap / float(max(1, int(bbox.get("height", 1)))) - 0.05) * 2.2)
        if risk <= float(item.get("detail_preservation_risk", 0.0)):
            continue
        item["detail_preservation_risk"] = round(risk, 4)
        item["single_subject_score"] = round(_clamp(float(item.get("single_subject_score", 0.0)) - 0.18 * risk), 4)
        item["completeness_score"] = round(_clamp(float(item.get("completeness_score", 0.0)) - 0.35 * risk), 4)
        item["reason"] = str(item.get("reason", "")) + "; risks: possible missing top detail compared with expanded SAM2 candidate"


def _write_output(
    path: Path,
    request: dict[str, Any],
    *,
    status: str,
    reason: str,
    candidates: list[dict[str, Any]],
    skipped_calls: list[dict[str, Any]],
    selected_candidate_id: str,
    device_report: dict[str, Any],
    model_cfg: str,
    checkpoint: Path,
) -> None:
    payload = {
        "stage": "subject_mask_adapter",
        "adapter": "local_sam2_1_tiny",
        "status": status,
        "reason": reason,
        "model_cfg": model_cfg,
        "checkpoint": str(checkpoint),
        "device": device_report,
        "source_image": request.get("source_image", ""),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "selected_candidate_id": selected_candidate_id,
        "skipped_calls": skipped_calls,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _clip_bbox(value: dict[str, Any], width: int, height: int) -> dict[str, int]:
    x = int(round(float(value.get("x", 0))))
    y = int(round(float(value.get("y", 0))))
    w = int(round(float(value.get("width", width))))
    h = int(round(float(value.get("height", height))))
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return {"x": x, "y": y, "width": w, "height": h}


def _call_bbox(call: dict[str, Any], width: int, height: int) -> dict[str, int] | None:
    if call.get("type") == "sam2_box":
        return _clip_bbox(call.get("bbox_pixels", {}), width, height)
    return None


def _mask_bbox(mask: np.ndarray) -> dict[str, int]:
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return {"x": x0, "y": y0, "width": x1 - x0 + 1, "height": y1 - y0 + 1}


def _component_stats(mask: np.ndarray) -> dict[str, Any]:
    try:
        import cv2

        count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if count <= 1:
            return {"component_count": 0, "largest_component_area_ratio": 0.0}
        areas = stats[1:, cv2.CC_STAT_AREA]
        return {"component_count": int(count - 1), "largest_component_area_ratio": float(areas.max()) / float(mask.size)}
    except Exception:
        return {"component_count": 1, "largest_component_area_ratio": float(mask.sum()) / float(mask.size)}


def _edge_contact(mask: np.ndarray) -> float:
    edge_pixels = int(mask[0, :].sum() + mask[-1, :].sum() + mask[:, 0].sum() + mask[:, -1].sum())
    edge_total = max(1, 2 * mask.shape[0] + 2 * mask.shape[1])
    return min(1.0, edge_pixels / edge_total)


def _bbox_iou(a: dict[str, int], b: dict[str, int]) -> float:
    ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["width"], a["y"] + a["height"]
    bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(a["width"] * a["height"])
    area_b = float(b["width"] * b["height"])
    return inter / max(1.0, area_a + area_b - inter)


def _reasonable_area_score(area_ratio: float) -> float:
    if 0.05 <= area_ratio <= 0.45:
        return 1.0
    if area_ratio < 0.05:
        return max(0.0, area_ratio / 0.05)
    return max(0.0, 1.0 - (area_ratio - 0.45) / 0.40)


def _detail_preservation_risk(
    request: dict[str, Any],
    call: dict[str, Any],
    mask_bbox: dict[str, int],
    prompt_bbox: dict[str, int] | None,
) -> float:
    if not prompt_bbox:
        return 0.0
    source = str(call.get("source", ""))
    if "expanded" not in source:
        return 0.0
    text = _subject_text(request)
    top_detail_keywords = ("apple", "strawberry", "pear", "fruit", "flower", "plant", "rabbit", "animal", "leaf", "stem", "ear")
    if not any(keyword in text for keyword in top_detail_keywords):
        return 0.0
    top_gap_ratio = max(0.0, float(mask_bbox["y"] - prompt_bbox["y"]) / float(max(1, prompt_bbox["height"])))
    if top_gap_ratio <= 0.08:
        return 0.0
    return _clamp((top_gap_ratio - 0.08) * 1.8)


def _has_top_detail_subject(request: dict[str, Any]) -> bool:
    text = _subject_text(request)
    top_detail_keywords = ("apple", "strawberry", "pear", "fruit", "flower", "plant", "rabbit", "animal", "leaf", "stem", "ear")
    return any(keyword in text for keyword in top_detail_keywords)


def _subject_text(request: dict[str, Any]) -> str:
    return " ".join([
        str(request.get("intended_subject", "")),
        str(request.get("agent_selection", {}).get("selected_subject_label", "")),
    ]).lower()


def _candidate_reason(
    request: dict[str, Any],
    call: dict[str, Any],
    single_subject_score: float,
    completeness_score: float,
    component_stats: dict[str, Any],
    edge_contact: float,
    detail_risk: float,
) -> str:
    label = request.get("intended_subject") or request.get("agent_selection", {}).get("selected_subject_label") or "subject"
    flags = []
    if component_stats["component_count"] > 1:
        flags.append("multiple mask components")
    if edge_contact > 0.05:
        flags.append("touches image edge")
    if detail_risk > 0.2:
        flags.append("possible missing top detail")
    if single_subject_score >= 0.7 and completeness_score >= 0.7:
        prefix = f"strong SAM2 candidate for {label}"
    elif min(single_subject_score, completeness_score) >= 0.55:
        prefix = f"usable SAM2 candidate for {label}"
    else:
        prefix = f"weak SAM2 candidate for {label}"
    source = call.get("source") or call.get("type")
    suffix = f" from {source}"
    if flags:
        suffix += "; risks: " + ", ".join(flags)
    return prefix + suffix


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


if __name__ == "__main__":
    raise SystemExit(main())
