from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from .api_client import ApiError, ExternalProviderClient
from .config import Settings


class ReferenceQAError(RuntimeError):
    pass


def write_reference_qa(
    image_path: Path,
    output_path: Path,
    settings: Settings | None = None,
    prompt: str = "",
    agent_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    file_checks = _file_checks(image_path)
    if settings is None:
        qa = {
            "stage": "reference_qa",
            "decision_source": "deterministic_file_check",
            "image": image_path.name,
            "checks": {
                **file_checks,
                "source_shape_preserved": "needs_visual_or_vlm_check",
                "source_colors_preserved": "needs_visual_or_vlm_check",
                "distinctive_features_preserved": "needs_visual_or_vlm_check",
                "single_subject": "needs_visual_or_vlm_check",
                "white_background": "needs_visual_or_vlm_check",
                "silhouette_clear": "needs_visual_or_vlm_check",
                "low_poly_style": "needs_visual_or_vlm_check",
            },
            "status": "needs_review",
            "note": "V1 writes deterministic file QA when no settings are supplied. Runtime jobs use GPT-5.5 reference QA.",
        }
        output_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
        return qa

    qa = _run_reference_qa_agent(settings, image_path, prompt, agent_context or {}, file_checks)
    output_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    return qa


def _run_reference_qa_agent(
    settings: Settings,
    image_path: Path,
    prompt: str,
    agent_context: dict[str, Any],
    file_checks: dict[str, Any],
) -> dict[str, Any]:
    if not file_checks["file_exists"] or not file_checks["non_empty"]:
        raise ReferenceQAError(f"reference image is missing or empty: {image_path}")
    client = ExternalProviderClient(settings)
    request = _qa_user_message(image_path, prompt, agent_context)
    content = ""
    try:
        content = _call_qa_agent(client, request)
        qa = normalize_reference_qa(_parse_json_object(content), image_path, file_checks, settings, content)
    except (ApiError, ReferenceQAError) as first_error:
        try:
            repair_message = {
                "role": "user",
                "content": (
                    "Repair the previous reference QA response into strict valid JSON only.\n"
                    f"Validation error: {first_error}\n"
                    f"Previous response:\n{content}"
                ),
            }
            content = _call_qa_agent(client, repair_message)
            qa = normalize_reference_qa(_parse_json_object(content), image_path, file_checks, settings, content)
            qa["repair_attempt_used"] = True
        except ApiError as exc:
            raise ReferenceQAError(f"reference QA agent repair failed: {exc}") from exc
        except ReferenceQAError:
            raise first_error
    return qa


def normalize_reference_qa(
    payload: dict[str, Any],
    image_path: Path,
    file_checks: dict[str, Any],
    settings: Settings,
    raw_response: str = "",
) -> dict[str, Any]:
    status = str(payload.get("status", "")).strip()
    if status not in {"pass", "needs_review", "fail"}:
        raise ReferenceQAError(f"reference QA agent returned invalid status {status!r}")
    scores = _score_dict(payload.get("scores"))
    _add_reconstruction_scores(scores)
    hard_failures = _unique_strings(_string_list(payload.get("hard_failures")) + _derived_reference_failures(scores))
    if _is_blocking_reference_failure(scores):
        status = "fail"
    elif status == "pass" and (hard_failures or _positive_score_floor(scores) < 0.72 or scores["flatness_risk"] > 0.35):
        status = "needs_review"
    return {
        "stage": "reference_qa",
        "decision_source": "ai_agent",
        "agent_model": settings.external_chat_model,
        "image": image_path.name,
        "checks": {
            **file_checks,
            "source_shape_preserved": scores["source_fidelity"] >= 0.72,
            "source_colors_preserved": scores["source_fidelity"] >= 0.72,
            "distinctive_features_preserved": scores["distinctive_features"] >= 0.72,
            "single_subject": scores["single_subject"] >= 0.72,
            "white_background": scores["white_background"] >= 0.72,
            "silhouette_clear": scores["silhouette_clear"] >= 0.72,
            "low_poly_style": scores["low_poly_style"] >= 0.72,
            "body_volume_cues": scores["body_volume_cues"] >= 0.72,
            "sf3d_readiness": scores["sf3d_readiness"] >= 0.72,
            "flatness_risk_low": scores["flatness_risk"] <= 0.35,
        },
        "scores": scores,
        "status": status,
        "reason": str(payload.get("reason", "")).strip(),
        "hard_failures": hard_failures,
        "recommended_action": str(payload.get("recommended_action", "")).strip(),
        "acceptance_checks": _string_list(payload.get("acceptance_checks")),
        "raw_response_preview": raw_response[:800],
    }


def _qa_user_message(image_path: Path, prompt: str, agent_context: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "task": "qa_controlled_reference_for_image_to_3d_papercraft",
        "subject_prompt": prompt,
        "agent_context": agent_context,
        "requirements": [
            "single complete subject",
            "clean white or transparent background",
            "clear silhouette and source-visible distinctive features",
            "source-locked low-poly papercraft-friendly large planar regions",
            "actual physical body shape remains suitable for image-to-3D reconstruction",
            "Stable Fast 3D readiness: visible body volume, depth cues, side/rim shading, top/bottom form cues, and non-flat silhouette",
            "not a flat logo, icon, decal, standee, front-only sticker, or thin relief",
            "no text, no extra objects, no occlusion, no cropped subject",
            "for source-image routes, preserve source identity, silhouette, body proportions, pose, colors, markings, source-visible appendages, stems, leaves, labels, dents, holes, highlights, shadows, and other distinctive source details",
        ],
        "required_json_schema": {
            "status": "pass | needs_review | fail",
            "scores": {
                "single_subject": "0.0-1.0",
                "white_background": "0.0-1.0",
                "silhouette_clear": "0.0-1.0",
                "low_poly_style": "0.0-1.0",
                "source_fidelity": "0.0-1.0",
                "distinctive_features": "0.0-1.0",
                "body_volume_cues": "0.0-1.0; enough visual depth/volume cues for single-image 3D",
                "sf3d_readiness": "0.0-1.0; likely to reconstruct a non-flat 3D body in Stable Fast 3D",
                "flatness_risk": "0.0-1.0; high means likely to reconstruct as a flat plate or relief",
            },
            "reason": "short diagnosis",
            "hard_failures": ["blocking problems"],
            "recommended_action": "continue | regenerate_reference | user_crop_or_retake | manual_review",
            "acceptance_checks": ["evidence for the decision"],
        },
    }
    mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ],
    }


def _call_qa_agent(client: ExternalProviderClient, message: dict[str, Any]) -> str:
    return client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a strict visual QA agent for papercraft image-to-3D inputs. "
                    "Return strict JSON only. Fail an image that risks identity drift, loses distinctive details, "
                    "is not visibly low-poly/papercraft-friendly, or would produce a wrong 3D body shape. "
                    "Judge the image as an input to Stable Fast 3D: strong body volume cues and low flatness risk are required. "
                    "Only require a feature such as a leaf or label when that feature is visible or expected from the source/prompt."
                ),
            },
            message,
        ],
        temperature=0.0,
    )


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ReferenceQAError("reference QA agent did not return a JSON object")
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ReferenceQAError("reference QA agent returned malformed JSON") from exc
    if not isinstance(payload, dict):
        raise ReferenceQAError("reference QA agent JSON must be an object")
    return payload


def _file_checks(image_path: Path) -> dict[str, Any]:
    return {
        "file_exists": image_path.exists(),
        "non_empty": image_path.exists() and image_path.stat().st_size > 0,
    }


def _score_dict(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ReferenceQAError("reference QA agent must return scores object")
    required = [
        "single_subject",
        "white_background",
        "silhouette_clear",
        "low_poly_style",
        "source_fidelity",
        "distinctive_features",
    ]
    scores: dict[str, float] = {}
    for key in required:
        try:
            score = float(value.get(key))
        except (TypeError, ValueError) as exc:
            raise ReferenceQAError(f"reference QA score {key} is invalid") from exc
        if not 0.0 <= score <= 1.0:
            raise ReferenceQAError(f"reference QA score {key} must be between 0 and 1")
        scores[key] = round(score, 3)
    for key in ["body_volume_cues", "sf3d_readiness", "flatness_risk"]:
        if key not in value:
            continue
        try:
            score = float(value.get(key))
        except (TypeError, ValueError) as exc:
            raise ReferenceQAError(f"reference QA score {key} is invalid") from exc
        if not 0.0 <= score <= 1.0:
            raise ReferenceQAError(f"reference QA score {key} must be between 0 and 1")
        scores[key] = round(score, 3)
    return scores


def _add_reconstruction_scores(scores: dict[str, float]) -> None:
    if "body_volume_cues" not in scores:
        scores["body_volume_cues"] = round(min(scores["silhouette_clear"], scores["source_fidelity"], scores["distinctive_features"]), 3)
    if "flatness_risk" not in scores:
        scores["flatness_risk"] = round(max(0.0, 1.0 - scores["body_volume_cues"]), 3)
    if "sf3d_readiness" not in scores:
        positive = min(
            scores["single_subject"],
            scores["white_background"],
            scores["silhouette_clear"],
            scores["low_poly_style"],
            scores["source_fidelity"],
            scores["distinctive_features"],
            scores["body_volume_cues"],
        )
        scores["sf3d_readiness"] = round(min(positive, 1.0 - scores["flatness_risk"] * 0.5), 3)


def _positive_score_floor(scores: dict[str, float]) -> float:
    positive_keys = [
        "single_subject",
        "white_background",
        "silhouette_clear",
        "low_poly_style",
        "source_fidelity",
        "distinctive_features",
        "body_volume_cues",
        "sf3d_readiness",
    ]
    return min(scores[key] for key in positive_keys)


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _derived_reference_failures(scores: dict[str, float]) -> list[str]:
    failures: list[str] = []
    if scores["single_subject"] < 0.72:
        failures.append("reference_not_single_subject")
    if scores["white_background"] < 0.72:
        failures.append("reference_background_not_clean")
    if scores["low_poly_style"] < 0.72:
        failures.append("reference_low_poly_style_insufficient")
    if scores["source_fidelity"] < 0.78:
        failures.append("reference_source_fidelity_insufficient")
    if scores["distinctive_features"] < 0.72:
        failures.append("reference_distinctive_features_insufficient")
    if scores["body_volume_cues"] < 0.72:
        failures.append("reference_body_volume_cues_insufficient")
    if scores["sf3d_readiness"] < 0.72:
        failures.append("reference_sf3d_readiness_insufficient")
    if scores["flatness_risk"] > 0.35:
        failures.append("reference_flatness_risk_high")
    return failures


def _is_blocking_reference_failure(scores: dict[str, float]) -> bool:
    return (
        scores["single_subject"] < 0.72
        or scores["white_background"] < 0.72
        or scores["low_poly_style"] < 0.55
        or scores["source_fidelity"] < 0.65
        or scores["distinctive_features"] < 0.55
        or scores["body_volume_cues"] < 0.55
        or scores["sf3d_readiness"] < 0.62
        or scores["flatness_risk"] > 0.62
    )


def _unique_strings(values: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique
