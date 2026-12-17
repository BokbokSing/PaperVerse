from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local SAM2 part-mask candidates on multiview face-id buffers.")
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    request = json.loads(args.request.read_text(encoding="utf-8"))
    out_dir = args.output.parent
    views_dir = out_dir / "part_mask_adapter_views"
    masks_dir = out_dir / "part_mask_adapter_masks"
    views_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    device, device_report = _resolve_device(os.environ.get("SAM2_DEVICE", "auto"))
    model_cfg = os.environ.get("SAM2_MODEL_CFG", "configs/sam2.1/sam2.1_hiera_t.yaml")
    checkpoint = Path(os.environ.get("SAM2_CHECKPOINT", "vendor/sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    sam2_home = Path(os.environ.get("SAM2_HOME", "vendor/sam2"))
    if not checkpoint.exists():
        _write_output(args.output, request, "failed", f"SAM2 checkpoint does not exist: {checkpoint}", [], [], device_report, model_cfg, checkpoint)
        return 2
    if sam2_home.exists():
        sys.path.insert(0, str(sam2_home.resolve()))

    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except Exception as exc:
        _write_output(args.output, request, "failed", f"SAM2 import failed: {type(exc).__name__}: {exc}", [], [], device_report, model_cfg, checkpoint)
        return 2

    try:
        model = build_sam2(model_cfg, str(checkpoint), device=device)
        predictor = SAM2ImagePredictor(model)
    except Exception as exc:
        _write_output(args.output, request, "failed", f"SAM2 model initialization failed: {type(exc).__name__}: {exc}", [], [], device_report, model_cfg, checkpoint)
        return 2

    mask_sets: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    max_views = int(os.environ.get("PART_MASK_ADAPTER_MAX_VIEWS", "10"))
    views = [view for view in request.get("views", []) if view.get("face_observations")]
    for view in views[:max_views]:
        view_id = str(view.get("view_id", "view"))
        image = _render_view(view)
        image_path = views_dir / f"{view_id}.png"
        image.save(image_path)
        predictor.set_image(np.array(image.convert("RGB")))
        for part in request.get("parts", []):
            role = _role(part)
            prompts = _prompt_boxes_for_part(part, view)
            if not prompts:
                skipped.append({"view_id": view_id, "part_id": part.get("part_id", ""), "reason": "no prompt box for visible part"})
                continue
            for prompt_index, prompt in enumerate(prompts):
                box = _box_xyxy(prompt["bbox_pixels"], int(view.get("resolution", image.width)), int(view.get("resolution", image.height)))
                try:
                    masks, scores, _ = predictor.predict(box=np.array(box, dtype=np.float32), multimask_output=True)
                except Exception as exc:
                    skipped.append({
                        "view_id": view_id,
                        "part_id": part.get("part_id", ""),
                        "prompt_source": prompt["source"],
                        "reason": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                for mask_index, mask in enumerate(masks):
                    confidence = float(scores[mask_index]) if mask_index < len(scores) else 0.0
                    face_ids = _face_ids_from_mask(view, np.asarray(mask) > 0, prompt["bbox_pixels"], role)
                    if not _accept_face_vote(role, face_ids, view):
                        continue
                    mask_id = f"{view_id}_{part.get('part_id', 'part')}_{prompt_index:02d}_{mask_index:02d}"
                    mask_path = masks_dir / f"{mask_id}.png"
                    Image.fromarray((np.asarray(mask).astype(np.uint8) * 255), mode="L").save(mask_path)
                    mask_sets.append({
                        "part_id": part.get("part_id", ""),
                        "part_label": part.get("label", part.get("part_id", "")),
                        "view_id": view_id,
                        "mask_path": str(mask_path.resolve()),
                        "confidence": round(confidence, 4),
                        "source": "sam2_box",
                        "prompt": part.get("prompt", ""),
                        "prompt_source": prompt["source"],
                        "prompt_bbox_pixels": prompt["bbox_pixels"],
                        "face_ids": face_ids,
                        "face_vote_count": len(face_ids),
                        "face_vote_ratio": round(len(face_ids) / max(1, _visible_face_count(view)), 4),
                        "adapter_method": "local_sam2_on_face_id_render",
                    })

    for part in request.get("parts", []):
        skipped.append({
            "part_id": part.get("part_id", ""),
            "source": "grounded_sam2_text",
            "prompt": part.get("prompt", ""),
            "reason": "Grounded-SAM2/GroundingDINO text grounding is not installed; local SAM2 box prompts were used instead.",
        })
    _write_output(args.output, request, "succeeded", "SAM2 generated part mask candidates and face votes from multiview face-id renders.", mask_sets, skipped, device_report, model_cfg, checkpoint)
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
        device = "cuda" if cuda_available else ("mps" if mps_available else "cpu")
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


def _render_view(view: dict[str, Any]) -> Image.Image:
    resolution = int(view.get("resolution", 160))
    image = Image.new("RGB", (resolution, resolution), (248, 250, 251))
    draw = ImageDraw.Draw(image)
    polygons = view.get("face_polygons") or _polygons_from_observations(view)
    for poly in sorted(polygons, key=lambda item: float(item.get("depth", 0.0))):
        if not poly.get("visible", True):
            continue
        points = [(float(x), float(y)) for x, y in poly.get("points", [])]
        if len(points) < 3:
            continue
        face_id = int(poly.get("face_id", 0))
        draw.polygon(points, fill=_face_color(face_id), outline=(39, 51, 58))
    return image


def _polygons_from_observations(view: dict[str, Any]) -> list[dict[str, Any]]:
    polys = []
    for obs in view.get("face_observations", []):
        bbox = obs.get("projected_bbox", {})
        x, y = float(bbox.get("x", 0.0)), float(bbox.get("y", 0.0))
        w, h = float(bbox.get("width", 1.0)), float(bbox.get("height", 1.0))
        polys.append({
            "face_id": int(obs.get("face_id", 0)),
            "visible": bool(obs.get("visible", False)),
            "depth": float(obs.get("depth", 0.0)),
            "points": [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        })
    return polys


def _prompt_boxes_for_part(part: dict[str, Any], view: dict[str, Any]) -> list[dict[str, Any]]:
    obj = _visible_object_bbox(view)
    if not obj:
        return []
    x, y, w, h = obj["x"], obj["y"], obj["width"], obj["height"]
    role = _role(part)
    if role == "body":
        return [{"source": "body_visible_object_bbox", "bbox_pixels": _pad_bbox(obj, 4, view)}]
    if role == "stem":
        return [
            {"source": "stem_top_center_narrow", "bbox_pixels": _bbox(x + w * 0.40, y, w * 0.20, h * 0.42, view)},
            {"source": "stem_top_center_wide", "bbox_pixels": _bbox(x + w * 0.33, y, w * 0.34, h * 0.46, view)},
        ]
    if role == "leaf":
        return [
            {"source": "leaf_top_right", "bbox_pixels": _bbox(x + w * 0.48, y, w * 0.50, h * 0.58, view)},
            {"source": "leaf_top_left", "bbox_pixels": _bbox(x + w * 0.02, y, w * 0.50, h * 0.58, view)},
            {"source": "leaf_top_band", "bbox_pixels": _bbox(x + w * 0.20, y, w * 0.60, h * 0.40, view)},
        ]
    if role in {"surface_or_limb", "ear", "tail", "eye"}:
        return [
            {"source": f"{role}_right_side", "bbox_pixels": _bbox(x + w * 0.54, y + h * 0.18, w * 0.42, h * 0.62, view)},
            {"source": f"{role}_left_side", "bbox_pixels": _bbox(x + w * 0.04, y + h * 0.18, w * 0.42, h * 0.62, view)},
        ]
    return [{"source": "part_visible_object_bbox", "bbox_pixels": _pad_bbox(obj, 2, view)}]


def _visible_object_bbox(view: dict[str, Any]) -> dict[str, int] | None:
    boxes = [obs.get("projected_bbox", {}) for obs in view.get("face_observations", []) if obs.get("visible")]
    boxes = [box for box in boxes if float(box.get("width", 0)) > 0 and float(box.get("height", 0)) > 0]
    if not boxes:
        return None
    x0 = min(float(box["x"]) for box in boxes)
    y0 = min(float(box["y"]) for box in boxes)
    x1 = max(float(box["x"]) + float(box["width"]) for box in boxes)
    y1 = max(float(box["y"]) + float(box["height"]) for box in boxes)
    return {"x": round(x0), "y": round(y0), "width": max(1, round(x1 - x0)), "height": max(1, round(y1 - y0))}


def _bbox(x: float, y: float, w: float, h: float, view: dict[str, Any]) -> dict[str, int]:
    resolution = int(view.get("resolution", 160))
    xi = max(0, min(resolution - 1, round(x)))
    yi = max(0, min(resolution - 1, round(y)))
    wi = max(1, min(resolution - xi, round(w)))
    hi = max(1, min(resolution - yi, round(h)))
    return {"x": xi, "y": yi, "width": wi, "height": hi}


def _pad_bbox(bbox: dict[str, int], pad: int, view: dict[str, Any]) -> dict[str, int]:
    return _bbox(bbox["x"] - pad, bbox["y"] - pad, bbox["width"] + pad * 2, bbox["height"] + pad * 2, view)


def _box_xyxy(bbox: dict[str, int], width: int, height: int) -> list[float]:
    x = max(0, min(width - 1, int(bbox["x"])))
    y = max(0, min(height - 1, int(bbox["y"])))
    w = max(1, min(width - x, int(bbox["width"])))
    h = max(1, min(height - y, int(bbox["height"])))
    return [float(x), float(y), float(x + w), float(y + h)]


def _face_ids_from_mask(view: dict[str, Any], mask: np.ndarray, prompt_bbox: dict[str, int], role: str) -> list[int]:
    face_ids = []
    for obs in view.get("face_observations", []):
        if not obs.get("visible"):
            continue
        bbox = obs.get("projected_bbox", {})
        cx = float(bbox.get("x", 0.0)) + float(bbox.get("width", 0.0)) / 2
        cy = float(bbox.get("y", 0.0)) + float(bbox.get("height", 0.0)) / 2
        if role != "body" and not _point_in_bbox(cx, cy, prompt_bbox, margin=6):
            continue
        if _mask_hits(mask, cx, cy):
            face_ids.append(int(obs.get("face_id", 0)))
    return sorted(set(face_ids))


def _mask_hits(mask: np.ndarray, x: float, y: float) -> bool:
    h, w = mask.shape[:2]
    xi = max(0, min(w - 1, int(round(x))))
    yi = max(0, min(h - 1, int(round(y))))
    if mask[yi, xi]:
        return True
    r = 2
    return bool(mask[max(0, yi - r): min(h, yi + r + 1), max(0, xi - r): min(w, xi + r + 1)].any())


def _point_in_bbox(x: float, y: float, bbox: dict[str, int], margin: int = 0) -> bool:
    return (
        bbox["x"] - margin <= x <= bbox["x"] + bbox["width"] + margin
        and bbox["y"] - margin <= y <= bbox["y"] + bbox["height"] + margin
    )


def _accept_face_vote(role: str, face_ids: list[int], view: dict[str, Any]) -> bool:
    if not face_ids:
        return False
    visible = _visible_face_count(view)
    ratio = len(face_ids) / max(1, visible)
    if role == "body":
        return ratio >= 0.05
    if role == "stem":
        return 0.005 <= ratio <= 0.32
    if role == "leaf":
        return 0.003 <= ratio <= 0.36
    return ratio <= 0.45


def _visible_face_count(view: dict[str, Any]) -> int:
    return sum(1 for obs in view.get("face_observations", []) if obs.get("visible"))


def _role(part: dict[str, Any]) -> str:
    text = f"{part.get('part_id', '')} {part.get('label', '')} {part.get('primitive', '')} {part.get('representation', '')}".lower()
    if any(token in text for token in ("body", "果身", "cup_body", "box", "root", "main")):
        return "body"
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
    return "part"


def _write_output(
    path: Path,
    request: dict[str, Any],
    status: str,
    reason: str,
    mask_sets: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    device_report: dict[str, Any],
    model_cfg: str,
    checkpoint: Path,
) -> None:
    payload = {
        "stage": "part_mask_adapter",
        "adapter": "local_sam2_1_face_id_part_masks",
        "status": status,
        "reason": reason,
        "recipe_id": request.get("recipe_id", "unknown"),
        "model_cfg": model_cfg,
        "checkpoint": str(checkpoint),
        "device": device_report,
        "mask_sets": mask_sets,
        "mask_set_count": len(mask_sets),
        "skipped_calls": skipped,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _face_color(face_id: int) -> tuple[int, int, int]:
    value = (face_id * 2654435761) & 0xFFFFFF
    return (80 + ((value >> 16) & 0x7F), 80 + ((value >> 8) & 0x7F), 80 + (value & 0x7F))


if __name__ == "__main__":
    raise SystemExit(main())
