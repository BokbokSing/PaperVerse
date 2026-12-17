from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .api_client import ExternalProviderClient
from .config import Settings


ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIEW_ORDER = ("front", "left", "back")
ALLOWED_ROLES = {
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
}
ALLOWED_REPRESENTATIONS = {
    "independent_geometry",
    "attached_geometry",
    "integrated_surface",
    "texture_decal",
}
DEFAULT_REPRESENTATION = {
    "body": "independent_geometry",
    "shell": "independent_geometry",
    "eye": "attached_geometry",
    "arm": "attached_geometry",
    "leg": "attached_geometry",
    "handle": "attached_geometry",
    "top_detail": "attached_geometry",
    "face_panel": "integrated_surface",
    "surface_detail": "integrated_surface",
    "pupil": "texture_decal",
    "mouth": "texture_decal",
}
CONTACT_SHEET_TILE = 320
CONTACT_SHEET_LABEL_HEIGHT = 26


def evaluate_geometry_completeness_gate(
    source_views: dict[str, Path | str],
    semantic_parts: Path | str | dict[str, Any],
    canonical_frame: Path | str | dict[str, Any],
    *,
    mesh_preview_dir: Path | str,
    output_dir: Path | str,
    settings: Settings | None = None,
    use_agent: bool = True,
    agent_response: str | dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = output_dir / "geometry_completeness_source_vs_mesh.png"
    _write_comparison_sheet(source_views, Path(mesh_preview_dir), preview_path)
    semantics = _load_json(semantic_parts)
    frame = _load_json(canonical_frame)
    settings = settings or Settings.from_env()
    agent_report: dict[str, Any]
    try:
        if agent_response is not None:
            raw = agent_response
            agent_report = {"status": "succeeded", "source": "provided_test_response"}
        elif use_agent and settings.external_api_token:
            raw = _call_agent(ExternalProviderClient(settings), preview_path)
            agent_report = {"status": "succeeded", "source": "gpt_5_5_visual_geometry_agent", "model": settings.external_chat_model}
        else:
            raise RuntimeError("configured GPT-5.5 visual agent is required for product geometry completeness")
        required_parts = normalize_geometry_agent_response(raw)
    except Exception as exc:
        agent_report = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        required_parts = []

    confident_semantics = [
        item
        for item in semantics.get("parts", [])
        if str(item.get("semantic_label", "unknown")) != "unknown" and float(item.get("semantic_confidence", 0.0)) >= 0.65
    ]
    semantic_counts: dict[str, int] = {}
    for item in confident_semantics:
        label = str(item.get("semantic_label"))
        semantic_counts[label] = semantic_counts.get(label, 0) + 1

    evaluations = []
    geometry_missing = []
    segmentation_missing = []
    weak_evidence = []
    for part in required_parts:
        role = part["role"]
        representation = part["manufacturing_representation"]
        expected = int(part["expected_count"])
        source_confidence = float(part["source_confidence"])
        mesh_present = int(part["mesh_present_count"])
        mesh_confidence = float(part["mesh_confidence"])
        segmented = int(semantic_counts.get(role, 0))
        if representation == "texture_decal":
            status = "texture_feature_required"
        elif source_confidence < 0.65 or mesh_confidence < 0.55:
            status = "weak_evidence"
            weak_evidence.append(role)
        elif mesh_present < expected:
            status = "geometry_missing"
            geometry_missing.append(role)
        elif representation in {"independent_geometry", "attached_geometry"} and segmented < expected:
            status = "segmentation_missing"
            segmentation_missing.append(role)
        else:
            status = "complete"
        evaluations.append({
            **part,
            "trusted_segment_count": segmented,
            "status": status,
        })

    frame_verified = bool(frame.get("claims", {}).get("can_claim_canonical_frame_unambiguous", False))
    agent_succeeded = agent_report.get("status") == "succeeded" and bool(required_parts)
    geometry_complete = bool(agent_succeeded and frame_verified and not geometry_missing and not weak_evidence)
    segmentation_complete = bool(geometry_complete and not segmentation_missing)
    hard_failures = []
    if not frame_verified:
        hard_failures.append("canonical_frame_not_verified")
    if not agent_succeeded:
        hard_failures.append("required_part_agent_failed")
    hard_failures.extend(f"geometry_missing:{role}" for role in geometry_missing)
    hard_failures.extend(f"segmentation_missing:{role}" for role in segmentation_missing)
    hard_failures.extend(f"weak_part_evidence:{role}" for role in weak_evidence)
    reconstruction_plan = [
        {
            "role": item["role"],
            "strategy": "independent_evidence_backed_part_mesh",
            "deformation_allowed": False,
            "source_bboxes": item.get("source_bboxes", []),
            "minimum_calibrated_view_count": 2,
            "evidence_ready": sum(1 for box in item.get("source_bboxes", []) if float(box.get("confidence", 0.0)) >= 0.65) >= 2,
        }
        for item in evaluations
        if item["status"] == "geometry_missing"
    ]
    output = {
        "schema_version": "v1.8",
        "stage": "geometry_completeness_gate",
        "algorithm": "gpt55_source_vs_canonical_mesh_required_part_audit_v1",
        "status": "passed" if geometry_complete and segmentation_complete else "failed",
        "canonical_frame_id": frame.get("selected_frame_id", ""),
        "required_parts": evaluations,
        "agent": {**agent_report, "required_parts": required_parts},
        "metrics": {
            "required_role_count": len(required_parts),
            "geometry_missing_role_count": len(geometry_missing),
            "segmentation_missing_role_count": len(segmentation_missing),
            "weak_evidence_role_count": len(weak_evidence),
            "confident_semantic_segment_count": len(confident_semantics),
        },
        "missing_part_reconstruction_plan": reconstruction_plan,
        "claims": {
            "can_claim_required_part_agent_succeeded": agent_succeeded,
            "can_claim_required_geometry_complete": geometry_complete,
            "can_claim_required_semantic_segmentation_complete": segmentation_complete,
            "can_deform_existing_mesh_to_reconstruct_missing_parts": False,
        },
        "hard_failures": hard_failures,
        "outputs": {"comparison_sheet": _display_path(preview_path)},
        "claim_boundary": (
            "The visual agent defines and audits required source parts. Missing geometry and missing segmentation are "
            "different failures. ARAP/Laplacian deformation is forbidden from inventing a missing semantic part."
        ),
    }
    _write_json(output_dir / "geometry_completeness_gate.json", output)
    return output


def normalize_geometry_agent_response(content: str | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(content, str):
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if not match:
                raise ValueError("geometry completeness agent did not return JSON")
            payload = json.loads(match.group(0))
    else:
        payload = content
    rows = payload.get("required_parts", []) if isinstance(payload, dict) else []
    normalized = []
    seen = set()
    for row in rows:
        role = str(row.get("role", "")).lower()
        primitive_hint = str(row.get("primitive_hint", "unknown"))[:80]
        reason = str(row.get("reason", ""))[:400]
        role_evidence = f"{primitive_hint} {reason}".lower()
        if role == "top_detail" and any(
            token in role_evidence
            for token in ("handle", "carry", "grip", "loop", "arch", "strap", "把手", "提手")
        ):
            role = "handle"
        if role not in ALLOWED_ROLES or role in seen:
            continue
        expected = max(1, min(8, int(row.get("expected_count", 1))))
        bboxes = []
        for item in row.get("source_bboxes", []):
            view = str(item.get("view", ""))
            bbox = item.get("bbox_normalized", [])
            if view not in SOURCE_VIEW_ORDER or len(bbox) != 4:
                continue
            values = [round(max(0.0, min(1.0, float(value))), 4) for value in bbox]
            if values[2] <= values[0] or values[3] <= values[1]:
                continue
            bboxes.append({
                "view": view,
                "bbox_normalized": values,
                "confidence": round(max(0.0, min(1.0, float(item.get("confidence", 0.0)))), 3),
            })
        normalized.append({
            "role": role,
            "expected_count": expected,
            "source_confidence": round(max(0.0, min(1.0, float(row.get("source_confidence", 0.0)))), 3),
            "mesh_present_count": max(0, min(8, int(row.get("mesh_present_count", 0)))),
            "mesh_confidence": round(max(0.0, min(1.0, float(row.get("mesh_confidence", 0.0)))), 3),
            "primitive_hint": primitive_hint,
            "manufacturing_representation": _normalize_representation(
                row.get("manufacturing_representation"),
                role=role,
            ),
            "source_bboxes": bboxes,
            "reason": reason,
        })
        seen.add(role)
    if not normalized:
        raise ValueError("geometry completeness agent returned no valid required parts")
    return _normalize_contact_sheet_bbox_coordinates(normalized)


def _normalize_contact_sheet_bbox_coordinates(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    column_by_view = {view: index for index, view in enumerate(SOURCE_VIEW_ORDER)}
    observations = [
        (column_by_view[item["view"]], item)
        for part in parts
        for item in part.get("source_bboxes", [])
        if item.get("view") in column_by_view
    ]
    matched = [
        item
        for column, item in observations
        if column / 3.0 <= (item["bbox_normalized"][0] + item["bbox_normalized"][2]) * 0.5 <= (column + 1) / 3.0
        and item["bbox_normalized"][3] <= 0.52
    ]
    observed_views = {item["view"] for _, item in observations}
    uses_contact_sheet_coordinates = bool(
        len(observations) >= 3
        and len(observed_views) >= 2
        and len(matched) / len(observations) >= 0.8
    )
    for part in parts:
        for item in part.get("source_bboxes", []):
            bbox = item["bbox_normalized"]
            if uses_contact_sheet_coordinates:
                column = column_by_view[item["view"]]
                sheet_height = (CONTACT_SHEET_TILE + CONTACT_SHEET_LABEL_HEIGHT) * 2
                y_scale = sheet_height / CONTACT_SHEET_TILE
                transformed = [
                    bbox[0] * 3.0 - column,
                    bbox[1] * y_scale,
                    bbox[2] * 3.0 - column,
                    bbox[3] * y_scale,
                ]
                item["bbox_normalized"] = [round(min(1.0, max(0.0, value)), 4) for value in transformed]
                item["coordinate_space"] = "source_view_local_from_contact_sheet_v1"
            else:
                item["coordinate_space"] = "source_view_local_agent_declared"
    return parts


def _call_agent(client: ExternalProviderClient, preview_path: Path) -> str:
    mime = mimetypes.guess_type(preview_path.name)[0] or "image/png"
    encoded = base64.b64encode(preview_path.read_bytes()).decode("ascii")
    prompt = (
        "The contact sheet has three source photographs on the first row and matching canonical-frame mesh normal "
        "renders on the second row: front, left, back. Define every structural part required to preserve this object's "
        "identity and papercraft assembly. Compare source and mesh explicitly. A carry/grip/loop/rectangular top handle "
        "must use role=handle, never top_detail. For each role set manufacturing_representation to exactly one of "
        f"{sorted(ALLOWED_REPRESENTATIONS)}. Pupil/mouth printed appearance is usually texture_decal; a handle, limb, "
        "or protruding eye is attached_geometry; body/shell is independent_geometry; a non-separable surface region "
        "is integrated_surface. A visible source part that is absent from "
        "the mesh must have mesh_present_count=0; a mesh part that exists but is not separately segmented still counts "
        "as mesh-present. Include normalized source bboxes for every view where each part is clearly visible. Every bbox "
        "must use coordinates local to that view's own 320x320 source tile, with [0,0] at that tile's top-left and [1,1] "
        "at that tile's bottom-right; never use full contact-sheet coordinates. Allowed roles: "
        f"{sorted(ALLOWED_ROLES)}. Return JSON only as "
        '{"required_parts":[{"role":"handle","manufacturing_representation":"attached_geometry",'
        '"expected_count":1,"source_confidence":0.0,'
        '"mesh_present_count":0,"mesh_confidence":0.0,"primitive_hint":"box","source_bboxes":'
        '[{"view":"front","bbox_normalized":[0,0,1,1],"confidence":0.0}],"reason":"..."}]}'
    )
    return client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a strict multiview geometry completeness auditor. Missing geometry must never be hidden by "
                    "texture or treated as a segmentation-only issue. Be conservative and use visual evidence."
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


def _normalize_representation(value: Any, *, role: str) -> str:
    representation = str(value or "").lower()
    if representation in ALLOWED_REPRESENTATIONS:
        return representation
    return DEFAULT_REPRESENTATION.get(role, "attached_geometry")


def _write_comparison_sheet(source_views: dict[str, Path | str], mesh_preview_dir: Path, path: Path) -> None:
    tile = CONTACT_SHEET_TILE
    label_height = CONTACT_SHEET_LABEL_HEIGHT
    sheet = Image.new("RGB", (tile * 3, (tile + label_height) * 2), (245, 247, 248))
    draw = ImageDraw.Draw(sheet)
    for column, view_name in enumerate(SOURCE_VIEW_ORDER):
        source = Image.open(Path(source_views[view_name])).convert("RGBA")
        mesh_path = mesh_preview_dir / f"{view_name}_normal.png"
        if not mesh_path.is_file():
            mesh_path = mesh_preview_dir / f"{view_name}.png"
        mesh = Image.open(mesh_path).convert("RGBA") if mesh_path.is_file() else Image.new("RGBA", (tile, tile), (255, 255, 255, 255))
        for row, image in enumerate((source, mesh)):
            fitted = image.resize((tile, tile), Image.Resampling.LANCZOS)
            background = Image.new("RGBA", fitted.size, (127, 127, 127, 255))
            background.alpha_composite(fitted)
            y = row * (tile + label_height)
            sheet.paste(background.convert("RGB"), (column * tile, y))
            draw.text((column * tile + 8, y + tile + 5), f"{view_name}: {'source' if row == 0 else 'canonical mesh'}", fill=(20, 28, 32))
    sheet.save(path)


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
