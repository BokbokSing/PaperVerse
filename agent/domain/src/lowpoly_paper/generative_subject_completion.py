from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .api_client import ApiError, ExternalProviderClient
from .config import Settings


def generate_subject_completion_candidates(
    settings: Settings,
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
    attempts = []
    client = ExternalProviderClient(settings)
    for item in completeness.get("views", []):
        if item.get("state") != "generative_completion_required":
            continue
        capture_id = str(item["capture_id"])
        pose_view = pose_by_id.get(capture_id, {})
        source_path = _resolve_path(str(item.get("clean_rgba_path") or pose_view.get("normalized_path", "")))
        if not source_path.is_file():
            attempts.append({"capture_id": capture_id, "status": "failed", "error": "source_view_missing"})
            continue
        source, source_mask, edit_mask, generated_region = _prepare_edit_inputs(
            source_path,
            pose_view.get("subject_bbox_normalized", [0.15, 0.15, 0.85, 0.85]),
        )
        prompt = _completion_prompt(pose_view, item)
        try:
            result_bytes = client.edit_image(
                prompt,
                _png_bytes(source),
                _png_bytes(edit_mask),
                size="1024x1024",
                image_format="png",
            )
            generated = Image.open(io.BytesIO(result_bytes)).convert("RGBA").resize(source.size, Image.Resampling.LANCZOS)
            source_rgba = np.asarray(source, dtype=np.uint8)
            generated_rgba = np.asarray(generated, dtype=np.uint8).copy()
            observed = np.asarray(source_mask, dtype=np.uint8) > 0
            generated_rgba[observed] = source_rgba[observed]
            completed = Image.fromarray(generated_rgba, mode="RGBA")
            completed_path = output_dir / f"{capture_id}_generated_completion_candidate.png"
            source_mask_path = output_dir / f"{capture_id}_source_observed.png"
            generated_mask_path = output_dir / f"{capture_id}_generatively_completed.png"
            completed.save(completed_path, optimize=True)
            source_mask.save(source_mask_path, optimize=True)
            generated_region.save(generated_mask_path, optimize=True)
            attempts.append({
                "capture_id": capture_id,
                "status": "candidate_ready",
                "prompt": prompt,
                "candidate": _display_path(completed_path),
                "provenance_masks": {
                    "source_observed": _display_path(source_mask_path),
                    "generatively_completed": _display_path(generated_mask_path),
                    "cross_view_reprojected": "",
                },
                "claims": {
                    "can_claim_real_image_edit_api_executed": True,
                    "can_claim_source_pixels_locked": True,
                    "can_claim_candidate_passed_identity_or_geometry_qa": False,
                    "can_claim_generated_pixels_are_source_evidence": False,
                },
            })
        except (ApiError, OSError, ValueError) as exc:
            attempts.append({
                "capture_id": capture_id,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "claims": {
                    "can_claim_real_image_edit_api_executed": False,
                    "can_claim_generated_pixels_are_source_evidence": False,
                },
            })
    required = sum(item.get("state") == "generative_completion_required" for item in completeness.get("views", []))
    ready = sum(item.get("status") == "candidate_ready" for item in attempts)
    output = {
        "schema_version": "v1.11",
        "stage": "generative_subject_completion",
        "status": "not_required" if required == 0 else ("candidates_ready" if ready == required else "failed"),
        "algorithm": "source_locked_openai_compatible_image_edit_v1",
        "required_candidate_count": required,
        "ready_candidate_count": ready,
        "attempts": attempts,
        "claims": {
            "can_claim_real_image_edit_api_executed": bool(required and ready == required),
            "can_claim_completion_candidates_are_product_inputs": False,
            "can_claim_generated_pixels_are_source_evidence": False,
        },
        "claim_boundary": (
            "Generated candidates are invoked only after non-generative repair is exhausted. Source-observed pixels "
            "are composited back unchanged; generated regions require separate identity, part, and geometry QA."
        ),
    }
    if report_path:
        _write_json(Path(report_path), output)
    return output


def _prepare_edit_inputs(source_path: Path, bbox: list[float]) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    image = Image.open(source_path).convert("RGBA")
    canvas = Image.new("RGBA", (1024, 1024), (255, 255, 255, 0))
    copy = image.copy()
    copy.thumbnail((940, 940), Image.Resampling.LANCZOS)
    offset = ((1024 - copy.width) // 2, (1024 - copy.height) // 2)
    canvas.alpha_composite(copy, offset)
    alpha = canvas.getchannel("A")
    observed = np.asarray(alpha, dtype=np.uint8) > 0
    target = np.zeros((1024, 1024), dtype=bool)
    padding_x = copy.width * 0.08
    padding_y = copy.height * 0.08
    x1 = max(0, round(offset[0] + float(bbox[0]) * copy.width - padding_x))
    y1 = max(0, round(offset[1] + float(bbox[1]) * copy.height - padding_y))
    x2 = min(1024, round(offset[0] + float(bbox[2]) * copy.width + padding_x))
    y2 = min(1024, round(offset[1] + float(bbox[3]) * copy.height + padding_y))
    target[y1:y2, x1:x2] = True
    generated = target & ~observed
    edit_alpha = np.full((1024, 1024), 255, dtype=np.uint8)
    edit_alpha[generated] = 0
    edit_mask = Image.fromarray(np.dstack([
        np.full_like(edit_alpha, 255),
        np.full_like(edit_alpha, 255),
        np.full_like(edit_alpha, 255),
        edit_alpha,
    ]), mode="RGBA")
    return canvas, Image.fromarray(observed.astype(np.uint8) * 255, mode="L"), edit_mask, Image.fromarray(generated.astype(np.uint8) * 255, mode="L")


def _completion_prompt(view: dict[str, Any], completeness: dict[str, Any]) -> str:
    visible = ", ".join(str(value) for value in view.get("visible_parts", []))
    missing = ", ".join(str(value) for value in completeness.get("missing_visible_instances", []))
    return (
        "Complete only the transparent or explicitly masked missing regions of the same single physical subject. "
        "Preserve every observed source pixel, identity feature, body proportion, pose, color, face, marking, handle, "
        "limb and surface detail. Do not redesign, restyle, add an unsupported part, change species or product type, "
        "or introduce scene objects. Produce a complete isolated subject on a clean white background suitable for "
        "consistent multi-view 3D reconstruction. "
        f"Visible evidence: {visible or 'source image'}. Missing evidence targets: {missing or 'occluded silhouette only'}."
    )


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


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
