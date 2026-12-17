from __future__ import annotations

import base64
import io
import json
import math
import mimetypes
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

try:
    from json_repair import repair_json
except ImportError:  # The capture extra and Compose runtime install this dependency.
    repair_json = None

from .config import Settings
from .visual_chat_client import OpenAICompatibleVisualClient, view_pose_visual_client


ROOT = Path(__file__).resolve().parents[2]


def build_view_pose_graph(
    ingest_report: Path | str | dict[str, Any],
    *,
    output_dir: Path | str,
    settings: Settings | None = None,
    agent_response: str | dict[str, Any] | None = None,
) -> dict[str, Any]:
    ingest = _load_json(ingest_report)
    captures = list(ingest.get("images", []))
    if len(captures) < 3:
        raise ValueError("ViewPoseGraph requires at least three ingested captures")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contact_sheet = output_dir / "view_pose_contact_sheet.jpg"
    _write_contact_sheet(captures, contact_sheet)
    settings = settings or Settings.from_env()

    try:
        if agent_response is None:
            client = view_pose_visual_client(settings, timeout=300)
            attempts = []
            normalized = None
            for max_edge in (768, 640, 448):
                try:
                    candidate = _call_agent(client, contact_sheet, captures, max_edge=max_edge)
                    if not isinstance(candidate, str) or not candidate.strip():
                        raise ValueError("view pose agent returned empty message content")
                    try:
                        _parse_json(candidate)
                    except (json.JSONDecodeError, ValueError):
                        if all(str(item["capture_id"]) in candidate for item in captures):
                            candidate = _repair_agent_json(client, candidate, captures)
                        else:
                            raise
                    candidate_normalized = normalize_view_pose_agent_response(candidate, captures)
                    _validate_anchor_bbox_consistency(candidate_normalized)
                    normalized = candidate_normalized
                    attempts.append({"max_edge": max_edge, "timeout_seconds": 300, "status": "succeeded"})
                    break
                except Exception as exc:
                    attempts.append({
                        "max_edge": max_edge,
                        "timeout_seconds": 300,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
            if normalized is None:
                raise RuntimeError(f"view pose agent attempts failed: {attempts}")
            agent = {
                "status": "succeeded",
                "model": client.model,
                "source": client.backend,
                "attempts": attempts,
            }
        else:
            normalized = normalize_view_pose_agent_response(agent_response, captures)
            _validate_anchor_bbox_consistency(normalized)
            agent = {"status": "succeeded", "source": "provided_test_response"}
    except Exception as exc:
        normalized = {"canonical_front_capture_id": "", "views": []}
        agent = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    views = normalized["views"]
    edges = _build_pose_edges(views)
    confident = [view for view in views if float(view["pose_confidence"]) >= 0.65]
    coverage = _angular_coverage(views)
    complete = len(views) == len(captures)
    passed = bool(agent.get("status") == "succeeded" and complete and len(confident) >= 3 and coverage >= 145.0)
    failures = []
    if agent.get("status") != "succeeded":
        failures.append("view_pose_agent_failed")
    if not complete:
        failures.append("capture_pose_evidence_incomplete")
    if len(confident) < 3:
        failures.append("insufficient_confident_object_views")
    if coverage < 145.0:
        failures.append("object_angular_coverage_insufficient")
    report = {
        "schema_version": "v1.9",
        "stage": "view_pose_graph",
        "status": "passed" if passed else "failed",
        "algorithm": "vlm_object_centric_pose_graph_with_landmark_bbox_validation_v3",
        "canonical_front_capture_id": normalized["canonical_front_capture_id"],
        "views": views,
        "edges": edges,
        "agent": agent,
        "metrics": {
            "capture_count": len(captures),
            "pose_evidence_count": len(views),
            "confident_pose_count": len(confident),
            "angular_coverage_degrees": round(coverage, 2),
            "dynamic_part_anchor_count": sum(len(view.get("part_anchors", [])) for view in views),
            "anchor_bbox_consistency_passed": bool(agent.get("status") == "succeeded"),
        },
        "claims": {
            "can_claim_object_centric_pose_graph": passed,
            "can_claim_filename_independent_view_selection": passed,
            "can_claim_metric_camera_calibration": False,
        },
        "hard_failures": failures,
        "outputs": {"contact_sheet": _display_path(contact_sheet)},
        "claim_boundary": (
            "Azimuth/elevation are object-centric visual estimates used for subset search. They are not SfM camera poses "
            "and must be refined against generated mesh evidence later. High-confidence required-attachment landmarks "
            "are admitted only when their coordinates are consistent with the same view's full-subject bbox."
        ),
    }
    _write_json(output_dir / "view_pose_graph.json", report)
    return report


def normalize_view_pose_agent_response(
    content: str | dict[str, Any],
    captures: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = _parse_json(content)
    expected = {str(item["capture_id"]): item for item in captures}
    front_id = str(payload.get("canonical_front_capture_id", ""))
    if front_id not in expected:
        raise ValueError("agent did not select a valid canonical_front_capture_id")
    raw_views = payload.get("views", [])
    raw_by_id = {str(item.get("capture_id", "")): item for item in raw_views}
    if set(raw_by_id) != set(expected):
        missing = sorted(set(expected) - set(raw_by_id))
        extra = sorted(set(raw_by_id) - set(expected))
        raise ValueError(f"agent view ids mismatch; missing={missing}, extra={extra}")
    front_azimuth = float(raw_by_id[front_id].get("azimuth_degrees", 0.0))
    views = []
    for capture_id, capture in expected.items():
        row = raw_by_id[capture_id]
        azimuth = _wrap_angle(float(row.get("azimuth_degrees", 0.0)) - front_azimuth)
        elevation = _clip(float(row.get("elevation_degrees", 0.0)), -75.0, 75.0)
        roll = _wrap_angle(float(row.get("roll_degrees", 0.0)))
        bbox = _normalized_bbox(row.get("subject_bbox_normalized"))
        part_anchors = _normalize_part_anchors(row.get("part_anchors", []))
        exclusion_points = _normalize_exclusion_points(row.get("exclusion_points", []))
        views.append({
            "capture_id": capture_id,
            "normalized_path": capture["normalized_path"],
            "azimuth_degrees": round(azimuth, 2),
            "elevation_degrees": round(elevation, 2),
            "roll_degrees": round(roll, 2),
            "coarse_view": _coarse_view(azimuth, elevation),
            "subject_bbox_normalized": bbox,
            "pose_confidence": round(_unit(row.get("pose_confidence", 0.0)), 3),
            "subject_completeness": round(_unit(row.get("subject_completeness", 0.0)), 3),
            "support_occlusion_ratio": round(_unit(row.get("support_occlusion_ratio", 0.0)), 3),
            "motion_or_focus_blur_ratio": round(_unit(row.get("motion_or_focus_blur_ratio", 0.0)), 3),
            "identity_consistency": round(_unit(row.get("identity_consistency", 0.0)), 3),
            "part_anchors": part_anchors,
            "exclusion_points": exclusion_points,
            "visible_parts": sorted({str(value)[:80] for value in row.get("visible_parts", []) if str(value).strip()}),
            "reason": str(row.get("reason", ""))[:400],
            "capture_quality": capture.get("quality", {}),
        })
    return {"canonical_front_capture_id": front_id, "views": views}


def _validate_anchor_bbox_consistency(graph: dict[str, Any], *, margin: float = 0.015) -> None:
    failures = []
    for view in graph.get("views", []):
        bbox = view.get("subject_bbox_normalized", [0.0, 0.0, 1.0, 1.0])
        for anchor in view.get("part_anchors", []):
            if float(anchor.get("confidence", 0.0)) < 0.80 or anchor.get("attachment_expected") is not True:
                continue
            point = anchor.get("point_normalized", [])
            if not isinstance(point, list) or len(point) != 2:
                continue
            inside = bool(
                float(bbox[0]) - margin <= float(point[0]) <= float(bbox[2]) + margin
                and float(bbox[1]) - margin <= float(point[1]) <= float(bbox[3]) + margin
            )
            if not inside:
                identifier = str(anchor.get("cross_view_part_id") or anchor.get("instance_id") or anchor.get("role"))
                failures.append(f"{view.get('capture_id')}:{identifier}")
    if failures:
        raise ValueError(
            "required attachment landmarks fall outside their declared full-subject bbox: "
            + ", ".join(failures[:12])
        )


def _call_agent(
    client: OpenAICompatibleVisualClient,
    contact_sheet: Path,
    captures: list[dict[str, Any]],
    *,
    max_edge: int,
) -> str:
    mime = mimetypes.guess_type(contact_sheet.name)[0] or "image/jpeg"
    encoded = base64.b64encode(contact_sheet.read_bytes()).decode("ascii")
    ids = [item["capture_id"] for item in captures]
    prompt = (
        "The contact sheet contains indexed photographs of one rigid foreground object captured from different angles. "
        "After the contact sheet, every capture is also supplied as an individually labelled higher-resolution image. "
        "Hands, stands, floors, and room background are support/background, not part of the object. Build an object-centric "
        "view graph. Select the most identity-revealing natural front as canonical front. Visible identity-defining surface "
        "features (for example a face, logo, controls, opening, or uniquely arranged decoration) are strong front evidence "
        "even when that capture is slightly oblique. A capture showing the opposite undecorated surface is back evidence, "
        "not another front merely because the silhouette is similar. Use persistent asymmetric structural details such as "
        "a stem, leaf, handle, or protrusion to distinguish left, right, and back across otherwise symmetric views. Before "
        "returning, compare every capture pair and sanity-check that visibly distinct sides have distinct azimuths; do not "
        "collapse front, side, and back into one azimuth. Estimate azimuth around the object "
        "in degrees, elevation and camera roll for every image. Use +90 degrees for the object's left-side view as required "
        "by a front/left/back Hunyuan input contract, and -90 for its right-side view. Return a tight "
        "subject bbox that includes every attached structural detail but excludes the supporting hand as much as possible. "
        "Dynamically list visible structural part anchors; do not assume a category-specific part count. Each anchor needs role, "
        "instance_id, a stable cross_view_part_id reused for the same physical part across captures, normalized point and "
        "confidence. For each anchor classify topology_role as solid_feature, surface_feature, through_opening, "
        "detached_accessory, or unknown. Use surface_feature for appearance-only marks printed, painted, or recessed on an "
        "otherwise continuous subject surface; these features must remain inside subject alpha but do not define a separate "
        "component or attachment. Use through_opening only when background is visibly seen through the subject in this exact "
        "capture. Report topology_confidence and background_visible_through_opening=true only for that directly observed case; "
        "dark paint, a shallow recess, a socket, or uncertainty is not a through-opening. "
        "and set attachment_expected to true only when the visible part must physically connect to the main body in that view, "
        "false only when it is intentionally detached, or null when the evidence is insufficient. Do not infer these properties "
        "from an object category; use visible pixels and cross-view evidence. Before returning JSON, verify coordinates against "
        "each individually labelled image with origin at its top-left: estimate the pixel center, divide x by image width and y "
        "by image height, and confirm every high-confidence attached-part anchor lies inside that view's full-subject bbox. Do "
        "not reuse one view's landmark coordinates in another view. Also provide 2-8 high-confidence exclusion points on any hand, "
        "stand, background object, shadow, reflection, or other non-subject region that touches or could be merged into "
        "the subject mask. Never place an exclusion point on the object. Every bbox and point must be normalized in the coordinate system "
        "of that capture's individual image, never the contact sheet tile. Required capture ids are exactly: "
        f"{ids}. Return JSON only with schema "
        '{"canonical_front_capture_id":"capture_...","views":[{"capture_id":"capture_...",'
        '"azimuth_degrees":0,"elevation_degrees":0,"roll_degrees":0,'
        '"subject_bbox_normalized":[0,0,1,1],"pose_confidence":0.0,"subject_completeness":0.0,'
        '"support_occlusion_ratio":0.0,"motion_or_focus_blur_ratio":0.0,"identity_consistency":0.0,'
        '"visible_parts":["..."],"part_anchors":[{"role":"...","instance_id":"...",'
        '"cross_view_part_id":"...","topology_role":"solid_feature|surface_feature|through_opening|detached_accessory|unknown",'
        '"topology_confidence":0.0,"background_visible_through_opening":null,"attachment_expected":true,'
        '"point_normalized":[0.5,0.5],"confidence":0.0}],'
        '"exclusion_points":[{"reason":"background|hand|stand|shadow","point_normalized":[0.1,0.1],'
        '"confidence":0.0}],"reason":"..."}]}. '
        "Do not infer pose from filenames or image order."
    )
    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "GLOBAL CONTACT SHEET"},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
    ]
    for capture in captures:
        content.extend([
            {"type": "text", "text": f"INDIVIDUAL CAPTURE {capture['capture_id']}"},
            {"type": "image_url", "image_url": {"url": _compressed_image_data_url(
                _resolve_path(capture["normalized_path"]), max_edge=max_edge
            )}},
        ])
    return client.chat([
        {
            "role": "system",
            "content": (
                "You are a strict multi-view capture and object-pose auditor. Separate the rigid object from hands and "
                "background. Preserve uncertainty and never invent a manual camera calibration."
            ),
        },
        {
            "role": "user",
            "content": content,
        },
    ], temperature=0.0)


def _repair_agent_json(
    client: OpenAICompatibleVisualClient,
    malformed: str,
    captures: list[dict[str, Any]],
) -> str:
    """Repair syntax only after the visual response names every required capture."""
    capture_ids = [str(item["capture_id"]) for item in captures]
    return client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You repair JSON syntax only. Preserve every value and capture record from the supplied text. "
                    "Do not add observations, coordinates, anchors, or explanations. Return one JSON object only."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Required capture ids already present in the text: {capture_ids}. "
                    "Repair missing commas, quotes, brackets, or braces without changing semantic values:\n" + malformed
                ),
            },
        ],
        temperature=0.0,
    )


def _compressed_image_data_url(path: Path, max_edge: int = 768) -> str:
    image = Image.open(path).convert("RGB")
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=86, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _write_contact_sheet(captures: list[dict[str, Any]], path: Path) -> None:
    columns = 3
    tile_w, tile_h, label_h = 360, 360, 34
    rows = math.ceil(len(captures) / columns)
    sheet = Image.new("RGB", (columns * tile_w, rows * (tile_h + label_h)), (238, 241, 242))
    draw = ImageDraw.Draw(sheet)
    for index, capture in enumerate(captures):
        image = Image.open(_resolve_path(capture["normalized_path"])).convert("RGB")
        contained = ImageOps.contain(image, (tile_w, tile_h), Image.Resampling.LANCZOS)
        x = (index % columns) * tile_w
        y = (index // columns) * (tile_h + label_h)
        offset = (x + (tile_w - contained.width) // 2, y + (tile_h - contained.height) // 2)
        sheet.paste(contained, offset)
        draw.text((x + 8, y + tile_h + 8), str(capture["capture_id"]), fill=(18, 24, 28))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=92)


def _normalize_part_anchors(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    seen = set()
    for index, row in enumerate(rows[:32]):
        point = row.get("point_normalized", [])
        if not isinstance(point, list) or len(point) != 2:
            continue
        role = str(row.get("role", "structural_detail"))[:80]
        instance_id = str(row.get("instance_id", f"{role}_{index + 1}"))[:80]
        cross_view_part_id = str(row.get("cross_view_part_id", instance_id))[:80]
        claimed_topology_role = str(row.get("topology_role", "unknown")).strip().lower() or "unknown"
        topology_confidence = _unit(row.get("topology_confidence", 0.0))
        opening_background_visible = row.get("background_visible_through_opening")
        if not isinstance(opening_background_visible, bool):
            opening_background_visible = None
        topology_role, topology_evidence_status = _normalize_topology_role(
            claimed_topology_role,
            topology_confidence=topology_confidence,
            opening_background_visible=opening_background_visible,
        )
        attachment_expected = row.get("attachment_expected")
        if not isinstance(attachment_expected, bool):
            attachment_expected = None
        if topology_role in {"surface_feature", "through_opening"}:
            attachment_expected = None
        key = (role, instance_id)
        if key in seen:
            continue
        result.append({
            "role": role,
            "instance_id": instance_id,
            "cross_view_part_id": cross_view_part_id,
            "topology_role": topology_role,
            "claimed_topology_role": claimed_topology_role,
            "topology_confidence": round(topology_confidence, 3),
            "background_visible_through_opening": opening_background_visible,
            "topology_evidence_status": topology_evidence_status,
            "attachment_expected": attachment_expected,
            "point_normalized": [round(_clip(float(point[0]), 0.0, 1.0), 4), round(_clip(float(point[1]), 0.0, 1.0), 4)],
            "confidence": round(_unit(row.get("confidence", 0.0)), 3),
        })
        seen.add(key)
    return result


def _normalize_topology_role(
    value: Any,
    *,
    topology_confidence: float,
    opening_background_visible: bool | None,
) -> tuple[str, str]:
    allowed = {"solid_feature", "surface_feature", "through_opening", "detached_accessory", "unknown"}
    normalized = str(value or "").strip().lower()
    if normalized not in allowed:
        return "unknown", "unsupported_topology_value"
    if normalized == "through_opening":
        if topology_confidence < 0.80 or opening_background_visible is not True:
            return "unknown", "unverified_through_opening_downgraded"
        return normalized, "verified_visible_background_through_opening"
    if normalized == "unknown":
        return normalized, "unknown_preserved"
    return normalized, "agent_pixel_evidence"


def _normalize_exclusion_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows[:12]:
        point = row.get("point_normalized", [])
        confidence = _unit(row.get("confidence", 0.0))
        if not isinstance(point, list) or len(point) != 2 or confidence < 0.60:
            continue
        result.append({
            "reason": str(row.get("reason", "background"))[:80],
            "point_normalized": [
                round(_clip(float(point[0]), 0.0, 1.0), 4),
                round(_clip(float(point[1]), 0.0, 1.0), 4),
            ],
            "confidence": round(confidence, 3),
        })
    return result


def _build_pose_edges(views: list[dict[str, Any]]) -> list[dict[str, Any]]:
    edges = []
    for index, left in enumerate(views):
        for right in views[index + 1:]:
            delta = _wrap_angle(float(right["azimuth_degrees"]) - float(left["azimuth_degrees"]))
            confidence = min(float(left["pose_confidence"]), float(right["pose_confidence"]))
            edges.append({
                "from": left["capture_id"],
                "to": right["capture_id"],
                "azimuth_delta_degrees": round(delta, 2),
                "elevation_delta_degrees": round(float(right["elevation_degrees"]) - float(left["elevation_degrees"]), 2),
                "confidence": round(confidence, 3),
            })
    return edges


def _angular_coverage(views: list[dict[str, Any]]) -> float:
    if len(views) < 2:
        return 0.0
    values = [float(item["azimuth_degrees"]) for item in views]
    return max(_circular_distance(a, b) for a in values for b in values)


def _coarse_view(azimuth: float, elevation: float) -> str:
    if elevation >= 35:
        return "top"
    if elevation <= -35:
        return "bottom"
    distance = {"front": _circular_distance(azimuth, 0), "left": _circular_distance(azimuth, 90), "back": _circular_distance(azimuth, 180), "right": _circular_distance(azimuth, -90)}
    return min(distance, key=distance.get)


def _normalized_bbox(value: Any) -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("subject_bbox_normalized must contain four values")
    bbox = [_clip(float(item), 0.0, 1.0) for item in value]
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError("subject_bbox_normalized is empty")
    return [round(item, 4) for item in bbox]


def _parse_json(content: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError as original_error:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError("view pose agent did not return JSON")
        candidate = match.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            if repair_json is None:
                raise original_error
            repaired = repair_json(candidate, return_objects=True, skip_json_loads=True)
            if not isinstance(repaired, dict):
                raise ValueError("view pose agent JSON repair did not produce an object")
            return repaired


def _unit(value: Any) -> float:
    return _clip(float(value), 0.0, 1.0)


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _wrap_angle(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


def _circular_distance(left: float, right: float) -> float:
    return abs(_wrap_angle(left - right))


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
