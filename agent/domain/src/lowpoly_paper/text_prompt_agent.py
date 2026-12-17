from __future__ import annotations

import json
import re
from typing import Any

from .api_client import ApiError, ExternalProviderClient
from .config import Settings


class TextPromptAgentError(RuntimeError):
    pass


def plan_text_reference(settings: Settings, user_prompt: str) -> dict[str, Any]:
    prompt = _build_prompt(user_prompt)
    client = ExternalProviderClient(settings)
    content = ""
    try:
        content = _call_agent(client, prompt)
        plan = normalize_text_reference_plan(_parse_json_object(content), user_prompt, content)
    except (ApiError, TextPromptAgentError) as first_error:
        try:
            repair_prompt = (
                "Repair the previous text-to-reference papercraft plan into strict valid JSON only.\n"
                f"Validation error: {first_error}\n"
                f"Original task:\n{prompt}\n"
                f"Previous response:\n{content}"
            )
            content = _call_agent(client, repair_prompt)
            plan = normalize_text_reference_plan(_parse_json_object(content), user_prompt, content)
            plan["repair_attempt_used"] = True
        except ApiError as exc:
            raise TextPromptAgentError(f"text prompt agent repair failed: {exc}") from exc
        except TextPromptAgentError:
            raise first_error
    plan["agent_model"] = settings.external_chat_model
    return plan


def normalize_text_reference_plan(payload: dict[str, Any], user_prompt: str, raw_response: str = "") -> dict[str, Any]:
    image_prompt = str(payload.get("image_prompt", "")).strip()
    lower_prompt = image_prompt.lower()
    required = {
        "single subject": ["single", "one complete object", "one object"],
        "centered framing": ["center", "centred"],
        "clean background": ["white background", "transparent background"],
        "low-poly style": ["low-poly", "low poly"],
        "papercraft suitability": ["papercraft", "paper craft"],
    }
    missing = [name for name, options in required.items() if not any(option in lower_prompt for option in options)]
    if missing:
        raise TextPromptAgentError(f"text prompt agent image_prompt is missing required concepts: {', '.join(missing)}")
    if len(image_prompt) < 120:
        raise TextPromptAgentError("text prompt agent image_prompt is too short for controlled image generation")
    if not _string_list(payload.get("acceptance_checks")):
        raise TextPromptAgentError("text prompt agent must return acceptance_checks")

    return {
        "schema_version": "v1",
        "stage": "text_prompt_agent",
        "decision_source": "ai_agent",
        "status": "decided",
        "user_prompt": user_prompt,
        "object_label": str(payload.get("object_label", user_prompt)).strip() or user_prompt,
        "intended_subject": str(payload.get("intended_subject", user_prompt)).strip() or user_prompt,
        "image_prompt": image_prompt,
        "negative_constraints": _string_list(payload.get("negative_constraints")),
        "render_constraints": _string_list(payload.get("render_constraints")),
        "papercraft_constraints": _string_list(payload.get("papercraft_constraints")),
        "semantic_features_to_preserve": _string_list(payload.get("semantic_features_to_preserve")),
        "acceptance_checks": _string_list(payload.get("acceptance_checks")),
        "uncertainties": _string_list(payload.get("uncertainties")),
        "raw_response_preview": raw_response[:800],
    }


def _build_prompt(user_prompt: str) -> str:
    return json.dumps(
        {
            "task": "create_controlled_text_to_image_reference_prompt_for_image_to_3d_papercraft",
            "model_to_call_next": "configured image model",
            "user_prompt": user_prompt,
            "hard_requirements": [
                "The image prompt must preserve the user's intended object identity.",
                "The output must describe one complete object only.",
                "The object must be centered, fully visible, and isolated on a clean white or transparent background.",
                "The style must be low-poly and papercraft-friendly with large planar regions.",
                "No text, no labels, no humans, no hands, no scene, no occlusion, no cropped subject.",
                "Prefer orthographic or clean 3/4 view suitable for image-to-3D.",
            ],
            "required_json_schema": {
                "object_label": "short subject name",
                "intended_subject": "one sentence describing exact subject identity",
                "image_prompt": "final prompt for configured image model",
                "negative_constraints": ["things the image model must not add"],
                "render_constraints": ["view/background/framing/lighting constraints"],
                "papercraft_constraints": ["shape simplification constraints for downstream 3D and paper pattern"],
                "semantic_features_to_preserve": ["distinctive features that must remain visible"],
                "acceptance_checks": ["checks that must pass before image-to-3D"],
                "uncertainties": ["ambiguities that may need user review"],
            },
        },
        ensure_ascii=False,
        indent=2,
    )


def _call_agent(client: ExternalProviderClient, prompt: str) -> str:
    return client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a senior papercraft text-to-image planning agent. "
                    "Return strict JSON only. Optimize the prompt for downstream image-to-3D and papercraft reconstruction, "
                    "not for a pretty illustration."
                ),
            },
            {"role": "user", "content": prompt},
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
            raise TextPromptAgentError("text prompt agent did not return a JSON object")
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise TextPromptAgentError("text prompt agent returned malformed JSON") from exc
    if not isinstance(payload, dict):
        raise TextPromptAgentError("text prompt agent JSON must be an object")
    return payload


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]
