from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from .api_client import ExternalProviderClient
from .config import Settings


class SubjectSelectionAgentError(RuntimeError):
    pass


def decide_subject_selection(
    settings: Settings,
    image_path: Path,
    component_report: dict[str, Any],
    *,
    intended_subject: str = "",
) -> dict[str, Any]:
    if not settings.external_api_token:
        return _deterministic_fallback(component_report, intended_subject)
    prompt = _build_prompt(component_report, intended_subject)
    client = ExternalProviderClient(settings)
    content = _call_agent(client, _agent_user_message(prompt, image_path))
    try:
        decision = normalize_subject_selection_decision(_extract_json(content), component_report, intended_subject)
    except SubjectSelectionAgentError:
        repair_prompt = (
            "Repair this subject-selection response into the required strict JSON schema. "
            f"Original response:\n{content}\n\nRequired schema:\n{_schema_text()}"
        )
        repaired = _call_agent(client, {"role": "user", "content": repair_prompt})
        decision = normalize_subject_selection_decision(_extract_json(repaired), component_report, intended_subject)
    if _usable_manual_bbox(decision):
        decision = _promote_bbox_crop(decision, "single_subject_bbox_from_agent_manual_decision")
    if _needs_bbox_retry(decision, component_report):
        retry = _call_agent(client, _agent_user_message(_build_bbox_retry_prompt(component_report, intended_subject, decision), image_path))
        try:
            retry_decision = normalize_subject_selection_decision(_extract_json(retry), component_report, intended_subject)
        except SubjectSelectionAgentError:
            retry_decision = decision
        if _usable_bbox_retry(retry_decision):
            decision = _promote_bbox_crop(retry_decision, "single_subject_bbox_retry_agent")
    decision["agent_model"] = settings.external_chat_model
    return decision


def normalize_subject_selection_decision(
    payload: dict[str, Any],
    component_report: dict[str, Any],
    intended_subject: str = "",
) -> dict[str, Any]:
    subject_count_type = str(payload.get("subject_count_type", "ambiguous")).strip()
    if subject_count_type not in {"single_subject", "multiple_separate_subjects", "multiple_touching_subjects", "ambiguous"}:
        subject_count_type = "ambiguous"
    recommended_action = str(payload.get("recommended_action", "manual_select")).strip()
    if recommended_action not in {"use_component", "use_bbox_crop", "manual_select", "reject"}:
        recommended_action = "manual_select"
    decision_type = str(payload.get("decision_type", recommended_action)).strip() or recommended_action
    component_index = _int_or_none(payload.get("selected_component_index"))
    normalized_bbox = _bbox_or_none(payload.get("selected_subject_bbox_normalized"))
    pixel_bbox = _bbox_or_none(payload.get("selected_subject_bbox_pixels"))
    if component_index is not None:
        component_bbox = _component_bbox(component_report, component_index)
        if component_bbox:
            pixel_bbox = component_bbox
    single_subject_score = _score(payload.get("single_subject_score"), 0.0)
    completeness_score = _score(payload.get("completeness_score"), 0.0)
    needs_user_selection = bool(payload.get("needs_user_selection", False))
    if subject_count_type in {"multiple_touching_subjects", "ambiguous"} and not (pixel_bbox or normalized_bbox):
        needs_user_selection = True
        recommended_action = "manual_select"
    if completeness_score < 0.55:
        needs_user_selection = True
    risk_flags = payload.get("risk_flags", [])
    if not isinstance(risk_flags, list):
        risk_flags = [str(risk_flags)]
    return {
        "stage": "subject_segmentation",
        "decision_source": "ai_agent",
        "agent_task": "select_single_subject_from_source_image",
        "decision_type": decision_type,
        "intended_subject": intended_subject,
        "subject_count_type": subject_count_type,
        "selected_subject_label": str(payload.get("selected_subject_label", intended_subject or "subject")).strip(),
        "selected_component_index": component_index,
        "selected_subject_bbox_normalized": normalized_bbox,
        "selected_subject_bbox_pixels": pixel_bbox,
        "single_subject_score": single_subject_score,
        "completeness_score": completeness_score,
        "needs_user_selection": needs_user_selection,
        "recommended_action": recommended_action,
        "risk_flags": [str(item) for item in risk_flags],
        "reason": str(payload.get("reason", "")).strip(),
        "component_count": component_report.get("component_count", 0),
        "candidate_count": component_report.get("candidate_count", 0),
    }


def _build_prompt(component_report: dict[str, Any], intended_subject: str) -> str:
    compact_components = [
        {
            "component_index": item.get("component_index"),
            "area_ratio": item.get("area_ratio"),
            "bbox_pixels": item.get("bbox_pixels"),
            "selection_score": item.get("selection_score"),
            "completeness_score": item.get("completeness_score"),
            "edge_cutoff": item.get("edge_cutoff"),
            "selected_by_algorithm": item.get("selected"),
        }
        for item in component_report.get("components", [])
    ]
    return (
        "Select exactly one complete foreground subject for an image-to-3D papercraft pipeline. "
        "If the image contains multiple objects, prefer one complete, unoccluded, central object only when a reliable component or bbox can isolate it. "
        "If multiple touching/overlapping objects cannot be isolated by a bbox, set needs_user_selection=true and recommended_action=manual_select. "
        "Judge subject type and completeness honestly; do not allow a group of objects to pass as one subject unless the intended subject is explicitly a group. "
        f"Intended subject: {intended_subject or 'unknown single object'}.\n"
        f"Connected-component candidates from rembg mask:\n{json.dumps(compact_components, ensure_ascii=False)}\n"
        f"Return strict JSON only with this schema:\n{_schema_text()}"
    )


def _build_bbox_retry_prompt(component_report: dict[str, Any], intended_subject: str, first_decision: dict[str, Any]) -> str:
    compact_components = [
        {
            "component_index": item.get("component_index"),
            "area_ratio": item.get("area_ratio"),
            "bbox_pixels": item.get("bbox_pixels"),
            "selection_score": item.get("selection_score"),
            "completeness_score": item.get("completeness_score"),
            "edge_cutoff": item.get("edge_cutoff"),
            "selected_by_algorithm": item.get("selected"),
        }
        for item in component_report.get("components", [])
    ]
    return (
        "Second-pass single-subject crop task for papercraft image-to-3D. "
        "The first pass was too conservative. If the image contains several touching or overlapping objects but one complete object can be isolated by a tight rectangular bbox, choose that one object. "
        "Prefer the most central complete object; if several are equivalent, choose one complete object deterministically, not the whole group. "
        "The bbox may include a small margin but must not intentionally include neighboring objects as the subject. "
        "Use recommended_action=use_bbox_crop with selected_subject_bbox_pixels or selected_subject_bbox_normalized when a complete single object is crop-isolatable. "
        "Only keep manual_select when no rectangle can isolate one complete object without severe occlusion/cropping. "
        f"Intended subject: {intended_subject or 'one complete object'}.\n"
        f"First-pass decision:\n{json.dumps(first_decision, ensure_ascii=False)}\n"
        f"Connected-component candidates:\n{json.dumps(compact_components, ensure_ascii=False)}\n"
        f"Return strict JSON only with this schema:\n{_schema_text()}"
    )


def _schema_text() -> str:
    return json.dumps(
        {
            "decision_type": "use_component|use_bbox_crop|manual_select|reject",
            "subject_count_type": "single_subject|multiple_separate_subjects|multiple_touching_subjects|ambiguous",
            "selected_subject_label": "short label",
            "selected_component_index": "integer or null",
            "selected_subject_bbox_normalized": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0},
            "selected_subject_bbox_pixels": {"x": 0, "y": 0, "width": 0, "height": 0},
            "single_subject_score": 0.0,
            "completeness_score": 0.0,
            "needs_user_selection": False,
            "recommended_action": "use_component|use_bbox_crop|manual_select|reject",
            "risk_flags": ["multi_subject", "cropped", "occluded"],
            "reason": "brief explanation",
        },
        ensure_ascii=False,
    )


def _call_agent(client: ExternalProviderClient, user_message: dict[str, Any]) -> str:
    return client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a strict single-subject selection QA agent for image-to-3D papercraft. "
                    "Your job is to prevent multi-object clusters, cropped subjects, or occluded objects from entering 3D generation. "
                    "Use the visual image and component candidates. Return strict JSON only."
                ),
            },
            user_message,
        ],
        temperature=0.0,
    )


def _agent_user_message(prompt: str, image_path: Path) -> dict[str, Any]:
    mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ],
    }


def _extract_json(content: str) -> dict[str, Any]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise SubjectSelectionAgentError("subject selection agent did not return JSON")
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise SubjectSelectionAgentError("subject selection agent returned malformed JSON") from exc
    if not isinstance(payload, dict):
        raise SubjectSelectionAgentError("subject selection agent JSON must be an object")
    return payload


def _deterministic_fallback(component_report: dict[str, Any], intended_subject: str) -> dict[str, Any]:
    selected = component_report.get("selected_component", {})
    selected_index = next((item.get("component_index") for item in component_report.get("components", []) if item.get("selected")), None)
    multi_risk = component_report.get("multi_subject_risk", {})
    high_risk = multi_risk.get("level") == "high"
    payload = {
        "decision_type": "use_component" if not high_risk else "manual_select",
        "subject_count_type": "single_subject" if component_report.get("component_count", 0) <= 1 else "multiple_separate_subjects",
        "selected_subject_label": intended_subject or "foreground object",
        "selected_component_index": selected_index,
        "selected_subject_bbox_pixels": selected.get("bbox_pixels"),
        "single_subject_score": 0.72 if not high_risk else 0.48,
        "completeness_score": selected.get("completeness_score", 0.65),
        "needs_user_selection": high_risk,
        "recommended_action": "use_component" if not high_risk else "manual_select",
        "risk_flags": [multi_risk.get("level", "unknown")],
        "reason": "deterministic fallback because External provider token is not configured",
    }
    decision = normalize_subject_selection_decision(payload, component_report, intended_subject)
    decision["decision_source"] = "deterministic_fallback_no_token"
    return decision


def _needs_bbox_retry(decision: dict[str, Any], component_report: dict[str, Any]) -> bool:
    if decision.get("recommended_action") not in {"manual_select", "reject"}:
        return False
    if decision.get("subject_count_type") not in {"multiple_touching_subjects", "ambiguous"}:
        return False
    if decision.get("selected_subject_bbox_pixels") or decision.get("selected_subject_bbox_normalized"):
        return False
    return int(component_report.get("component_count", 0) or 0) <= 2


def _usable_bbox_retry(decision: dict[str, Any]) -> bool:
    if decision.get("recommended_action") == "use_bbox_crop" and not decision.get("needs_user_selection"):
        pass
    elif not _usable_manual_bbox(decision):
        return False
    if float(decision.get("completeness_score", 0.0) or 0.0) < 0.55:
        return False
    return bool(decision.get("selected_subject_bbox_pixels") or decision.get("selected_subject_bbox_normalized"))


def _usable_manual_bbox(decision: dict[str, Any]) -> bool:
    if not (decision.get("selected_subject_bbox_pixels") or decision.get("selected_subject_bbox_normalized")):
        return False
    if decision.get("subject_count_type") not in {"multiple_touching_subjects", "ambiguous", "multiple_separate_subjects"}:
        return False
    return float(decision.get("completeness_score", 0.0) or 0.0) >= 0.8


def _promote_bbox_crop(decision: dict[str, Any], source: str) -> dict[str, Any]:
    promoted = dict(decision)
    promoted["decision_type"] = "use_bbox_crop_after_touching_subject_retry"
    promoted["recommended_action"] = "use_bbox_crop"
    promoted["needs_user_selection"] = False
    promoted["retry_source"] = source
    risk_flags = list(promoted.get("risk_flags", []))
    if "agent_bbox_risk_override" not in risk_flags:
        risk_flags.append("agent_bbox_risk_override")
    promoted["risk_flags"] = risk_flags
    return promoted


def _component_bbox(component_report: dict[str, Any], index: int) -> dict[str, int] | None:
    for item in component_report.get("components", []):
        if item.get("component_index") == index:
            bbox = item.get("bbox_pixels")
            if isinstance(bbox, dict):
                return {key: int(bbox.get(key, 0)) for key in ("x", "y", "width", "height")}
    return None


def _bbox_or_none(value: Any) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    keys = ("x", "y", "width", "height")
    try:
        bbox = {key: float(value[key]) for key in keys}
    except (KeyError, TypeError, ValueError):
        return None
    if bbox["width"] <= 0 or bbox["height"] <= 0:
        return None
    return bbox


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _score(value: Any, default: float) -> float:
    try:
        return round(max(0.0, min(1.0, float(value))), 3)
    except (TypeError, ValueError):
        return default
