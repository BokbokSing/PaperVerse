from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .api_client import ExternalProviderClient
from .config import Settings
from .nonoverlap_texture_bake import rasterize_camera_face_ids


ROOT = Path(__file__).resolve().parents[2]
VIEW_ORDER = ("front", "left", "back")
ALLOWED_LABELS = {
    "body",
    "shell",
    "face_panel",
    "eye",
    "pupil",
    "mouth",
    "arm",
    "leg",
    "handle",
    "top_detail",
    "surface_detail",
    "unknown",
}


def build_semantic_texture_parts(
    input_mesh: Path | str,
    part_segments: Path | str | dict[str, Any],
    source_views: dict[str, Path | str],
    camera_graph: Path | str | dict[str, Any],
    *,
    output_dir: Path | str,
    settings: Settings | None = None,
    use_agent: bool = True,
    resolution: int = 320,
) -> dict[str, Any]:
    import trimesh

    input_mesh = Path(input_mesh)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    segments = _load_json(part_segments)
    graph = _load_json(camera_graph)
    loaded = trimesh.load(input_mesh, force="mesh")
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    cameras = {str(item["view"]): item for item in graph.get("views", [])}
    buffers = {
        name: rasterize_camera_face_ids(vertices, faces, cameras[name], center=center, resolution=resolution)
        for name in VIEW_ORDER
    }
    images = {
        name: Image.open(Path(source_views[name])).convert("RGBA").resize((resolution, resolution), Image.Resampling.LANCZOS)
        for name in VIEW_ORDER
    }
    source_parts = list(segments.get("parts", []))
    primary_body_id = ""
    if source_parts:
        primary_body_id = str(max(source_parts, key=lambda item: int(item.get("face_count", 0))).get("part_id", ""))
    part_records = []
    preview_rows = []
    for part in source_parts:
        part_id = str(part.get("part_id", ""))
        face_ids = np.asarray(part.get("face_ids", []), dtype=np.int64)
        evidence = []
        row_images = []
        for view_name in VIEW_ORDER:
            mask = np.isin(buffers[view_name], face_ids)
            bbox = _mask_bbox(mask)
            evidence.append({
                "view": view_name,
                "visible_pixel_count": int(np.count_nonzero(mask)),
                "bbox_normalized": _normalized_bbox(bbox, resolution),
                "dominant_color": _dominant_color(images[view_name], mask),
            })
            row_images.append(_highlight_mask(images[view_name], mask))
        preview_rows.append((part_id, row_images))
        part_records.append({
            "part_id": part_id,
            "source_label": str(part.get("label", part_id)),
            "face_count": int(part.get("face_count", len(face_ids))),
            "face_ratio": float(part.get("face_ratio", len(face_ids) / max(len(faces), 1))),
            "evidence": evidence,
            "face_set_ref": {
                "stage": "part_segments",
                "part_id": part_id,
            },
            "semantic_label": "body" if part_id == primary_body_id else "unknown",
            "semantic_confidence": 0.82 if part_id == primary_body_id else 0.0,
            "decision_source": "largest_remainder_partition_contract" if part_id == primary_body_id else "unlabeled",
        })
    preview_path = output_dir / "semantic_part_agent_contact_sheet.png"
    _write_contact_sheet(preview_rows, preview_path, resolution)
    agent_report: dict[str, Any]
    if use_agent and settings and settings.external_api_token:
        try:
            response = _call_agent(ExternalProviderClient(settings), preview_path, part_records)
            decisions = normalize_semantic_part_agent_response(response, {item["part_id"] for item in part_records})
            decision_by_id = {item["part_id"]: item for item in decisions}
            for record in part_records:
                decision = decision_by_id.get(record["part_id"])
                if not decision or record["part_id"] == primary_body_id:
                    continue
                record.update({
                    "semantic_label": decision["semantic_label"],
                    "semantic_confidence": decision["confidence"],
                    "decision_source": "gpt_5_5_visual_part_agent",
                    "reason": decision["reason"],
                })
            agent_report = {"status": "succeeded", "model": settings.external_chat_model, "decisions": decisions}
        except Exception as exc:
            agent_report = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    else:
        agent_report = {
            "status": "skipped",
            "reason": "External provider GPT-5.5 token unavailable or semantic agent disabled",
        }
    partition_trusted = bool(segments.get("quality", {}).get("can_claim_part_aware_mesh_segments", False))
    confident = [
        item
        for item in part_records
        if item["part_id"] != primary_body_id and item["semantic_label"] != "unknown" and float(item["semantic_confidence"]) >= 0.65
    ]
    agent_succeeded = agent_report.get("status") == "succeeded"
    can_claim = bool(partition_trusted and agent_succeeded and len(confident) >= 1)
    output = {
        "schema_version": "v1.7",
        "stage": "semantic_texture_parts",
        "algorithm": "calibrated_multiview_face_mask_crop_gpt55_semantic_label_v1",
        "status": "passed" if can_claim else "incomplete_semantic_labels",
        "source_part_partition_trusted": partition_trusted,
        "parts": part_records,
        "agent": agent_report,
        "metrics": {
            "part_count": len(part_records),
            "confident_nonbody_semantic_part_count": len(confident),
        },
        "claims": {
            "can_claim_semantic_part_labels": can_claim,
            "can_claim_complete_semantic_part_graph": _complete_semantic_part_graph(
                part_records,
                primary_body_id=primary_body_id,
                base_claim=can_claim,
            ),
        },
        "hard_failures": [] if can_claim else ["semantic_part_labels_insufficient"],
        "outputs": {"contact_sheet": _display_path(preview_path)},
        "claim_boundary": (
            "SAM2 face partition validity and semantic naming are separate claims. Unknown parts remain unknown when "
            "the visual agent or calibrated evidence is insufficient."
        ),
    }
    _write_json(output_dir / "semantic_texture_parts.json", output)
    return output


def _complete_semantic_part_graph(
    records: list[dict[str, Any]],
    *,
    primary_body_id: str,
    base_claim: bool,
) -> bool:
    if not base_claim or not records:
        return False
    return all(
        item["part_id"] == primary_body_id
        or (
            item["semantic_label"] != "unknown"
            and float(item["semantic_confidence"]) >= 0.65
        )
        for item in records
    )


def normalize_semantic_part_agent_response(content: str | dict[str, Any], expected_ids: set[str]) -> list[dict[str, Any]]:
    if isinstance(content, str):
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if not match:
                raise ValueError("semantic part agent did not return JSON")
            payload = json.loads(match.group(0))
    else:
        payload = content
    decisions = payload.get("parts", []) if isinstance(payload, dict) else []
    normalized = []
    seen = set()
    for item in decisions:
        part_id = str(item.get("part_id", ""))
        if part_id not in expected_ids or part_id in seen:
            continue
        label = str(item.get("semantic_label", "unknown")).lower()
        if label not in ALLOWED_LABELS:
            label = "unknown"
        normalized.append({
            "part_id": part_id,
            "semantic_label": label,
            "confidence": round(max(0.0, min(1.0, float(item.get("confidence", 0.0)))), 3),
            "reason": str(item.get("reason", ""))[:300],
        })
        seen.add(part_id)
    return normalized


def _call_agent(client: ExternalProviderClient, preview_path: Path, records: list[dict[str, Any]]) -> str:
    mime = mimetypes.guess_type(preview_path.name)[0] or "image/png"
    encoded = base64.b64encode(preview_path.read_bytes()).decode("ascii")
    compact = [
        {
            "part_id": item["part_id"],
            "face_ratio": item["face_ratio"],
            "evidence": item["evidence"],
        }
        for item in records
    ]
    prompt = (
        "The image is a grid: each row is one mesh part and columns are front/left/back source views. "
        "Colored pixels are the visible face set; gray pixels are context. Label every part conservatively. "
        f"Allowed labels: {sorted(ALLOWED_LABELS)}. Do not infer a named part from position alone. "
        f"Evidence: {json.dumps(compact, ensure_ascii=False)}. Return JSON only as "
        '{"parts":[{"part_id":"...","semantic_label":"...","confidence":0.0,"reason":"..."}]}.'
    )
    return client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a strict multiview 3D part semantic labeling agent. A wrong confident label can corrupt "
                    "papercraft texture transfer, so use unknown whenever the highlighted visual evidence is weak."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                ],
            },
        ],
        temperature=0.0,
    )


def _highlight_mask(image: Image.Image, mask: np.ndarray) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[:, :, :3].astype(np.float32)
    output = np.clip(rgb * 0.25 + 145.0 * 0.75, 0, 255).astype(np.uint8)
    output[mask] = rgb[mask].astype(np.uint8)
    result = Image.fromarray(output, mode="RGB")
    draw = ImageDraw.Draw(result)
    bbox = _mask_bbox(mask)
    if bbox:
        draw.rectangle(bbox, outline=(230, 50, 45), width=3)
    return result


def _write_contact_sheet(rows: list[tuple[str, list[Image.Image]]], path: Path, resolution: int) -> None:
    label_height = 28
    sheet = Image.new("RGB", (resolution * 3, max(1, len(rows)) * (resolution + label_height)), (245, 247, 248))
    draw = ImageDraw.Draw(sheet)
    for row_index, (part_id, images) in enumerate(rows):
        y = row_index * (resolution + label_height)
        for column, image in enumerate(images):
            sheet.paste(image.convert("RGB"), (column * resolution, y))
        draw.text((8, y + resolution + 6), f"{part_id}: front / left / back", fill=(20, 28, 32))
    sheet.save(path)


def _dominant_color(image: Image.Image, mask: np.ndarray) -> str:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    pixels = rgb[mask]
    if not len(pixels):
        return "#000000"
    color = np.median(pixels, axis=0).astype(np.uint8)
    return "#{:02x}{:02x}{:02x}".format(*color)


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _normalized_bbox(bbox: tuple[int, int, int, int] | None, resolution: int) -> list[float]:
    if bbox is None:
        return [0.0, 0.0, 0.0, 0.0]
    return [round(float(value) / resolution, 4) for value in bbox]


def _load_json(value: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
