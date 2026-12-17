from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from .api_client import ApiError, ExternalProviderClient
from .config import Settings
from .registries import papercraft_pattern_registry


class AbstractionAgentError(RuntimeError):
    pass


def decide_abstraction_rule(
    settings: Settings,
    recipe: dict[str, Any],
    sample: dict[str, Any],
    primitive_graph: dict[str, Any] | None = None,
    image_path: Path | None = None,
) -> dict[str, Any]:
    prompt = build_abstraction_agent_prompt(recipe, sample, primitive_graph)
    client = ExternalProviderClient(settings)
    user_message = _agent_user_message(prompt, image_path)
    try:
        content = _call_agent(client, user_message)
        rule = normalize_abstraction_rule(_parse_json_object(content), recipe, sample, content)
    except AbstractionAgentError as first_error:
        try:
            repair_message = {
                "role": "user",
                "content": (
                    "Repair the previous papercraft abstraction response into strict valid JSON only.\n"
                    f"Validation error: {first_error}\n"
                    f"Original task:\n{prompt}\n"
                    f"Previous response:\n{locals().get('content', '')}"
                ),
            }
            content = _call_agent(client, repair_message)
            rule = normalize_abstraction_rule(_parse_json_object(content), recipe, sample, content)
            rule["repair_attempt_used"] = True
        except AbstractionAgentError:
            raise first_error
        except ApiError as exc:
            raise AbstractionAgentError(f"AI abstraction agent repair failed: {exc}") from exc
    except ApiError as exc:
        raise AbstractionAgentError(f"AI abstraction agent failed: {exc}") from exc
    rule["agent_model"] = settings.external_chat_model
    rule["visual_evidence_included"] = bool(image_path and image_path.exists())
    return rule


def build_abstraction_agent_prompt(
    recipe: dict[str, Any],
    sample: dict[str, Any],
    primitive_graph: dict[str, Any] | None = None,
) -> str:
    patterns = papercraft_pattern_registry()
    compact_patterns = [
        {
            "id": pattern_id,
            "family": pattern.get("family", ""),
            "developability_class": pattern.get("developability_class", ""),
            "source_categories": pattern.get("source_categories", []),
            "primary_primitives": pattern.get("primary_primitives", []),
            "quality_gates": pattern.get("quality_gates", []),
        }
        for pattern_id, pattern in patterns.items()
    ]
    payload = {
        "task": "select_papercraft_abstraction_rule",
        "product_rule": (
            "Do not force a passing product decision. If no pattern is sufficiently credible, "
            "choose the closest pattern but mark decision_type as diagnostic_ai_rule and keep confidence below 0.72."
        ),
        "allowed_pattern_ids": sorted(patterns),
        "required_json_schema": {
            "recipe_id": "string",
            "mode": "short abstraction mode name",
            "preferred_pattern_id": "one allowed_pattern_ids value",
            "pattern_match_confidence": "number from 0.0 to 1.0",
            "decision_type": "exact_ai_rule | family_ai_rule | diagnostic_ai_rule | missing_pattern_ai_rule",
            "reason": "short technical reason",
            "candidate_patterns": [
                {
                    "pattern_id": "one allowed_pattern_ids value",
                    "confidence": "number from 0.0 to 1.0",
                    "fit_reason": "why it fits or fails",
                    "manufacturing_risk": "main risk for paper construction",
                }
            ],
            "semantic_part_plan": ["parts that should survive abstraction"],
            "primitive_plan": ["primitive families to fit"],
            "connector_plan_notes": ["connector/cut-plan implications"],
            "texture_policy_notes": ["texture/detail handling notes"],
            "uncertainties": ["main evidence gaps"],
        },
        "recipe": recipe,
        "sample": {
            "id": sample.get("id", ""),
            "title": sample.get("title", ""),
            "category": sample.get("category", ""),
            "strategy": sample.get("strategy", ""),
            "description": sample.get("description", ""),
            "source_type": sample.get("source_type", ""),
            "source_page": sample.get("source_page", ""),
            "object_name": sample.get("object_name", ""),
        },
        "primitive_graph": primitive_graph or {},
        "pattern_registry": compact_patterns,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def normalize_abstraction_rule(
    payload: dict[str, Any],
    recipe: dict[str, Any],
    sample: dict[str, Any],
    raw_response: str = "",
) -> dict[str, Any]:
    patterns = papercraft_pattern_registry()
    pattern_id = str(payload.get("preferred_pattern_id", "")).strip()
    if pattern_id not in patterns:
        known = ", ".join(sorted(patterns))
        raise AbstractionAgentError(f"AI abstraction agent returned unknown pattern {pattern_id!r}; expected one of: {known}")

    try:
        confidence = float(payload.get("pattern_match_confidence"))
    except (TypeError, ValueError) as exc:
        raise AbstractionAgentError("AI abstraction agent returned invalid pattern_match_confidence") from exc
    if not 0.0 <= confidence <= 1.0:
        raise AbstractionAgentError("AI abstraction agent confidence must be between 0 and 1")

    decision_type = str(payload.get("decision_type", "")).strip()
    allowed_decisions = {"exact_ai_rule", "family_ai_rule", "diagnostic_ai_rule", "missing_pattern_ai_rule"}
    if decision_type not in allowed_decisions:
        raise AbstractionAgentError(f"AI abstraction agent returned invalid decision_type {decision_type!r}")

    if decision_type in {"diagnostic_ai_rule", "missing_pattern_ai_rule"} and confidence >= 0.72:
        confidence = 0.71
    candidates = _candidate_patterns(payload.get("candidate_patterns"), pattern_id)

    return {
        "schema_version": "v1",
        "recipe_id": recipe.get("id") or sample.get("recipe_id") or sample.get("id", ""),
        "sample_id": sample.get("id", ""),
        "decision_source": "ai_agent",
        "status": "decided",
        "mode": str(payload.get("mode", "")).strip() or "ai_selected_pattern",
        "preferred_pattern_id": pattern_id,
        "pattern_match_confidence": round(confidence, 3),
        "decision_type": decision_type,
        "reason": str(payload.get("reason", "")).strip() or "AI abstraction agent selected the pattern",
        "candidate_patterns": candidates,
        "semantic_part_plan": _string_list(payload.get("semantic_part_plan")),
        "primitive_plan": _string_list(payload.get("primitive_plan")),
        "connector_plan_notes": _string_list(payload.get("connector_plan_notes")),
        "texture_policy_notes": _string_list(payload.get("texture_policy_notes")),
        "uncertainties": _string_list(payload.get("uncertainties")),
        "raw_response_preview": raw_response[:800],
    }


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
            raise AbstractionAgentError("AI abstraction agent did not return a JSON object")
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise AbstractionAgentError("AI abstraction agent returned malformed JSON") from exc
    if not isinstance(payload, dict):
        raise AbstractionAgentError("AI abstraction agent JSON must be an object")
    return payload


def _call_agent(client: ExternalProviderClient, user_message: dict[str, Any]) -> str:
    return client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a senior papercraft abstraction planning agent. "
                    "Use the visual evidence when present, the recipe, primitive hints, and registry constraints. "
                    "Choose a manufacturable pattern only from allowed_pattern_ids. "
                    "Prefer honest diagnostic decisions over overconfident product claims. "
                    "Return strict JSON only; do not include markdown or commentary."
                ),
            },
            user_message,
        ],
        temperature=0.0,
    )


def _agent_user_message(prompt: str, image_path: Path | None) -> dict[str, Any]:
    if not image_path or not image_path.exists():
        return {"role": "user", "content": prompt}
    mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ],
    }


def _candidate_patterns(value: Any, selected_pattern_id: str) -> list[dict[str, Any]]:
    patterns = papercraft_pattern_registry()
    if not isinstance(value, list) or not value:
        raise AbstractionAgentError("AI abstraction agent must return non-empty candidate_patterns")
    candidates: list[dict[str, Any]] = []
    seen = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        pattern_id = str(item.get("pattern_id", "")).strip()
        if pattern_id not in patterns or pattern_id in seen:
            continue
        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        candidates.append({
            "pattern_id": pattern_id,
            "confidence": round(min(1.0, max(0.0, confidence)), 3),
            "fit_reason": str(item.get("fit_reason", "")).strip(),
            "manufacturing_risk": str(item.get("manufacturing_risk", "")).strip(),
        })
        seen.add(pattern_id)
    if selected_pattern_id not in {item["pattern_id"] for item in candidates}:
        raise AbstractionAgentError("AI abstraction agent selected pattern must appear in candidate_patterns")
    return candidates


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]
