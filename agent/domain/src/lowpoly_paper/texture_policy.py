from __future__ import annotations

from typing import Any

from .registries import texture_policy_registry


def resolve_texture_policies(policy_ids: list[str]) -> list[dict[str, Any]]:
    registry = texture_policy_registry()
    policies = []
    for policy_id in policy_ids:
        if policy_id not in registry:
            known = ", ".join(sorted(registry))
            raise ValueError(f"unknown texture policy {policy_id!r}; expected one of: {known}")
        policies.append(registry[policy_id])
    return policies


def texture_decision(policy_ids: list[str]) -> dict[str, Any]:
    policies = resolve_texture_policies(policy_ids)
    return {
        "policies": policies,
        "geometry_detail_required": any(item.get("geometry_required") for item in policies),
        "print_layers": sorted({item["default_layer"] for item in policies if item.get("expression") == "print"}),
        "score_layers": sorted({item["default_layer"] for item in policies if item.get("expression") == "score"}),
        "qa_rules": sorted({rule for item in policies for rule in item.get("qa_rules", [])}),
    }
