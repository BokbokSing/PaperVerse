from __future__ import annotations

import json
import re
from typing import Any

from .api_client import ApiError, ExternalProviderClient
from .config import Settings
from .reconstruction_provider_registry import provider_supports_input_count
from .runtime_credentials import resolve_external_provider_settings


STAGE_ROLES = {
    "geometry_initialization": {"geometry_initialization", "part_geometry_generation"},
    "geometry_optimization": {"multi_image_geometry_optimization"},
    "generated_view_rectification": {"generated_multi_view_rectification"},
    "part_completion": {"part_completion", "part_decomposition", "part_reconstruction"},
    "texture_generation": {
        "reference_aligned_texture_generation", "pbr_texture_generation",
        "multi_view_texture_fusion", "texture_hole_inpainting",
        "generative_multi_view_texture", "texture_consistency_optimization",
    },
}


class ReconstructionMethodAgentError(RuntimeError):
    pass


def decide_reconstruction_methods(
    settings: Settings,
    *,
    registry: dict[str, Any],
    capabilities: dict[str, dict[str, Any]],
    context: dict[str, Any],
    allow_login_shell_credentials: bool = False,
) -> dict[str, Any]:
    settings, credential_report = resolve_external_provider_settings(
        settings,
        allow_login_shell=allow_login_shell_credentials,
    )
    prompt = build_reconstruction_method_prompt(registry, capabilities, context)
    try:
        raw = ExternalProviderClient(settings, timeout=300).chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are the senior reconstruction routing Agent for a papercraft manufacturing system. "
                        "Choose methods from the validated registry, never claim unavailable code or an unpassed Mac port is executable, "
                        "never promote a fixture, load-only, one-step, or failed visual gate into a product route, "
                        "prefer measured multi-view evidence over generated views, keep geometry and texture decisions separate, "
                        "and return strict JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
    except ApiError as exc:
        raise ReconstructionMethodAgentError(f"reconstruction method Agent failed: {exc}") from exc
    payload = _parse_json_object(raw)
    decision = normalize_reconstruction_method_decision(
        payload,
        registry=registry,
        capabilities=capabilities,
        context=context,
    )
    decision["agent"] = {
        "provider": "External provider OpenAI-compatible chat completions",
        "model": settings.external_chat_model,
        "temperature": 0.0,
        "raw_response_preview": raw[:1200],
        "credential": credential_report,
    }
    return decision


def build_reconstruction_method_prompt(
    registry: dict[str, Any],
    capabilities: dict[str, dict[str, Any]],
    context: dict[str, Any],
) -> str:
    providers = []
    for provider in registry["providers"]:
        capability = capabilities[provider["id"]]
        providers.append({
            "id": provider["id"],
            "roles": provider["roles"],
            "input_cardinality": provider["input_cardinality"],
            "reproducibility_level": provider["reproducibility_level"],
            "experimental_executable": capability["experimental_executable"],
            "product_executable": capability["product_executable"],
            "rejection_reasons": capability["rejection_reasons"],
            "quality_gates": provider["quality_gates"],
            "quality_report": provider["quality_report"],
            "weight_audit_status": provider.get("weights", {}).get("audit_status", ""),
            "claim_boundary": provider.get("weights", {}).get("claim_boundary", ""),
        })
    schema = {
        "execution_tier": "experimental | product",
        "input_mode": "single_image | multi_image",
        "selected_stages": [
            {
                "stage": "one of geometry_initialization, geometry_optimization, generated_view_rectification, part_completion, texture_generation",
                "provider_id": "registry provider id, or empty string when no validated provider is executable",
                "provider_input_count": "integer; may be 1 when selecting one anchor from a multi-image input",
                "selected_view_ids": ["view ids actually passed to this provider"],
                "reason": "evidence-based selection reason",
                "expected_artifacts": ["artifacts expected from the provider"],
            }
        ],
        "research_candidates": [
            {"provider_id": "non-executable provider", "intended_stage": "stage", "reason": "why it should be ported/tested"}
        ],
        "quality_strategy": ["ordered gates"],
        "stop_conditions": ["conditions that block later stages"],
        "uncertainties": ["unresolved evidence"],
        "summary": "short technical summary"
    }
    return json.dumps({
        "task": "route_single_or_multi_image_reconstruction_methods",
        "rules": [
            "Execution selections must satisfy the requested tier and input cardinality.",
            "Pending/paper-only methods belong only in research_candidates.",
            "For multiple real images, retain all views as later geometry/texture evidence even if a single-view provider uses one anchor.",
            "Do not use texture methods to repair missing geometry.",
            "A successful command, fixture, load-only, or minimum forward is execution evidence, not product quality evidence.",
            "An empty provider is required when no validated provider exists for a stage.",
        ],
        "required_json_schema": schema,
        "context": context,
        "providers": providers,
    }, ensure_ascii=False, indent=2)


def normalize_reconstruction_method_decision(
    payload: dict[str, Any],
    *,
    registry: dict[str, Any],
    capabilities: dict[str, dict[str, Any]],
    context: dict[str, Any],
) -> dict[str, Any]:
    tier = str(payload.get("execution_tier", "")).strip()
    if tier not in {"experimental", "product"}:
        raise ReconstructionMethodAgentError("execution_tier must be experimental or product")
    requested_tier = str(context.get("execution_tier", "")).strip()
    if requested_tier and tier != requested_tier:
        raise ReconstructionMethodAgentError(
            f"execution_tier must match requested tier {requested_tier}"
        )
    total_input_count = int(context.get("input_count", 0))
    expected_mode = "single_image" if total_input_count == 1 else "multi_image"
    if payload.get("input_mode") != expected_mode:
        raise ReconstructionMethodAgentError(f"input_mode must be {expected_mode} for input_count={total_input_count}")
    providers = {item["id"]: item for item in registry["providers"]}
    selected = payload.get("selected_stages")
    if not isinstance(selected, list) or not selected:
        raise ReconstructionMethodAgentError("selected_stages must be a non-empty list")
    normalized_stages: list[dict[str, Any]] = []
    seen_stages: set[str] = set()
    for item in selected:
        if not isinstance(item, dict):
            raise ReconstructionMethodAgentError("selected_stages entries must be objects")
        stage = str(item.get("stage", ""))
        if stage not in STAGE_ROLES or stage in seen_stages:
            raise ReconstructionMethodAgentError(f"invalid or duplicate stage: {stage}")
        seen_stages.add(stage)
        provider_id = str(item.get("provider_id", "")).strip()
        provider_input_count = int(item.get("provider_input_count", 0))
        view_ids = _string_list(item.get("selected_view_ids"))
        if provider_id:
            if provider_id not in providers:
                raise ReconstructionMethodAgentError(f"unknown provider: {provider_id}")
            provider = providers[provider_id]
            if not set(provider["roles"]) & STAGE_ROLES[stage]:
                raise ReconstructionMethodAgentError(f"provider {provider_id} cannot perform stage {stage}")
            if provider_input_count < 1 or provider_input_count > total_input_count:
                raise ReconstructionMethodAgentError(f"invalid provider_input_count for {provider_id}")
            if not provider_supports_input_count(provider, provider_input_count):
                raise ReconstructionMethodAgentError(
                    f"provider {provider_id} does not support input_count={provider_input_count}"
                )
            if len(view_ids) != provider_input_count:
                raise ReconstructionMethodAgentError(f"provider {provider_id} selected_view_ids count mismatch")
            capability_key = "product_executable" if tier == "product" else "experimental_executable"
            if not capabilities[provider_id][capability_key]:
                raise ReconstructionMethodAgentError(
                    f"provider {provider_id} rejected for {tier}: {capabilities[provider_id]['rejection_reasons']}"
                )
        elif provider_input_count != 0 or view_ids:
            raise ReconstructionMethodAgentError(f"empty provider for {stage} must have zero inputs")
        normalized_stages.append({
            "stage": stage,
            "provider_id": provider_id,
            "provider_input_count": provider_input_count,
            "selected_view_ids": view_ids,
            "reason": str(item.get("reason", "")).strip(),
            "expected_artifacts": _string_list(item.get("expected_artifacts")),
            "validated_executable": bool(provider_id),
        })
    research = []
    for item in payload.get("research_candidates", []):
        if not isinstance(item, dict) or item.get("provider_id") not in providers:
            continue
        provider_id = item["provider_id"]
        research.append({
            "provider_id": provider_id,
            "intended_stage": str(item.get("intended_stage", "")),
            "reason": str(item.get("reason", "")).strip(),
            "currently_executable": capabilities[provider_id]["experimental_executable"],
            "rejection_reasons": capabilities[provider_id]["rejection_reasons"],
        })
    return {
        "schema_version": "v1.17",
        "stage": "agent_reconstruction_method_decision",
        "status": "validated",
        "decision_source": "ai_agent_with_deterministic_capability_validation",
        "execution_tier": tier,
        "input_mode": expected_mode,
        "input_count": total_input_count,
        "selected_stages": normalized_stages,
        "research_candidates": research,
        "quality_strategy": _string_list(payload.get("quality_strategy")),
        "stop_conditions": _string_list(payload.get("stop_conditions")),
        "uncertainties": _string_list(payload.get("uncertainties")),
        "summary": str(payload.get("summary", "")).strip(),
        "claims": {
            "can_claim_ai_agent_decision": True,
            "can_claim_all_selected_providers_capability_validated": True,
            "can_claim_all_named_methods_reproduced": False,
            "can_claim_product_route": tier == "product" and all(
                not item["provider_id"] or capabilities[item["provider_id"]]["product_executable"]
                for item in normalized_stages
            ),
        },
    }


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReconstructionMethodAgentError("Agent returned malformed JSON") from exc
    if not isinstance(payload, dict):
        raise ReconstructionMethodAgentError("Agent response must be a JSON object")
    return payload


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]
