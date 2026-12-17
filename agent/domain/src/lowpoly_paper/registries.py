from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


class RegistryError(RuntimeError):
    pass


def load_registry(name: str) -> dict[str, Any]:
    path = DATA_DIR / name
    if not path.exists():
        raise RegistryError(f"missing registry: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def primitive_registry() -> dict[str, dict[str, Any]]:
    data = load_registry("primitive_registry.json")
    return {item["id"]: item for item in data.get("primitives", [])}


def connector_registry() -> dict[str, dict[str, Any]]:
    data = load_registry("connector_registry.json")
    return {item["id"]: item for item in data.get("connectors", [])}


def category_recipes() -> dict[str, dict[str, Any]]:
    data = load_registry("category_recipes.json")
    return {item["id"]: item for item in data.get("recipes", [])}


def benchmark_inputs() -> dict[str, dict[str, Any]]:
    path = DATA_DIR / "benchmark_inputs.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {item["recipe_id"]: item for item in data.get("items", [])}


def papercraft_pattern_registry() -> dict[str, dict[str, Any]]:
    data = load_registry("papercraft_pattern_registry.json")
    return {item["id"]: item for item in data.get("patterns", [])}


def papercraft_form_intent_registry() -> dict[str, dict[str, Any]]:
    data = load_registry("papercraft_form_intent_registry.json")
    return {item["id"]: item for item in data.get("intents", [])}


def dieline_layer_registry() -> dict[str, dict[str, Any]]:
    data = load_registry("dieline_layer_registry.json")
    return {item["id"]: item for item in data.get("layers", [])}


def fabrication_profile_registry() -> dict[str, dict[str, Any]]:
    data = load_registry("fabrication_profile_registry.json")
    return {item["id"]: item for item in data.get("profiles", [])}


def folding_symbol_registry() -> dict[str, dict[str, Any]]:
    data = load_registry("folding_symbol_registry.json")
    return {item["id"]: item for item in data.get("symbols", [])}


def texture_policy_registry() -> dict[str, dict[str, Any]]:
    data = load_registry("texture_policy_registry.json")
    return {item["id"]: item for item in data.get("policies", [])}


def validate_registries() -> dict[str, Any]:
    primitives = primitive_registry()
    connectors = connector_registry()
    recipes = category_recipes()
    patterns = papercraft_pattern_registry()
    form_intents = papercraft_form_intent_registry()
    dieline_layers = dieline_layer_registry()
    fabrication_profiles = fabrication_profile_registry()
    folding_symbols = folding_symbol_registry()
    texture_policies = texture_policy_registry()
    issues: list[str] = []
    for primitive_id, primitive in primitives.items():
        for key in ["generator", "unfold_strategy", "default_connectors"]:
            if key not in primitive:
                issues.append(f"primitive {primitive_id} missing {key}")
        for connector_id in primitive.get("default_connectors", []):
            if connector_id not in connectors:
                issues.append(f"primitive {primitive_id} references unknown connector {connector_id}")
    for recipe_id, recipe in recipes.items():
        for part in recipe.get("parts", []):
            if part.get("primitive") not in primitives:
                issues.append(f"recipe {recipe_id} part {part.get('id')} references unknown primitive {part.get('primitive')}")
        for connector in recipe.get("connectors", []):
            if connector.get("type") not in connectors:
                issues.append(f"recipe {recipe_id} connector {connector.get('id')} references unknown connector {connector.get('type')}")
    for pattern_id, pattern in patterns.items():
        for primitive_id in pattern.get("primary_primitives", []):
            if primitive_id not in primitives:
                issues.append(f"pattern {pattern_id} references unknown primitive {primitive_id}")
        default_profile = pattern.get("default_fabrication_profile")
        if default_profile not in fabrication_profiles:
            issues.append(f"pattern {pattern_id} references unknown fabrication profile {default_profile}")
        for part in pattern.get("parts", []):
            layer = part.get("layer_policy")
            if layer not in dieline_layers:
                issues.append(f"pattern {pattern_id} part {part.get('id')} references unknown layer {layer}")
        for policy_id in pattern.get("texture_policy", []):
            if policy_id not in texture_policies:
                issues.append(f"pattern {pattern_id} references unknown texture policy {policy_id}")
    pattern_families = {pattern.get("family") for pattern in patterns.values()}
    for intent_id, intent in form_intents.items():
        if not intent.get("compatible_pattern_families"):
            issues.append(f"form intent {intent_id} has no compatible pattern families")
        for family in intent.get("compatible_pattern_families", []):
            if family not in pattern_families and family not in {"flat_layered", "standee_base"}:
                issues.append(f"form intent {intent_id} references unknown pattern family {family}")
        for primitive_id in intent.get("allowed_primitives", []):
            if primitive_id not in primitives:
                issues.append(f"form intent {intent_id} references unknown primitive {primitive_id}")
        for key in ["required_unfold_templates", "connector_requirements", "manual_requirements", "product_gates"]:
            if not intent.get(key):
                issues.append(f"form intent {intent_id} missing {key}")
    for profile_id, profile in fabrication_profiles.items():
        for layer in profile.get("required_layers", []) + profile.get("optional_layers", []):
            if layer not in dieline_layers:
                issues.append(f"fabrication profile {profile_id} references unknown layer {layer}")
    for symbol_id, symbol in folding_symbols.items():
        if symbol.get("layer") not in dieline_layers:
            issues.append(f"folding symbol {symbol_id} references unknown layer {symbol.get('layer')}")
    for policy_id, policy in texture_policies.items():
        if policy.get("default_layer") not in dieline_layers:
            issues.append(f"texture policy {policy_id} references unknown layer {policy.get('default_layer')}")
    return {
        "ok": not issues,
        "issues": issues,
        "counts": {
            "primitives": len(primitives),
            "connectors": len(connectors),
            "recipes": len(recipes),
            "benchmark_inputs": len(benchmark_inputs()),
            "patterns": len(patterns),
            "form_intents": len(form_intents),
            "dieline_layers": len(dieline_layers),
            "fabrication_profiles": len(fabrication_profiles),
            "folding_symbols": len(folding_symbols),
            "texture_policies": len(texture_policies),
        },
    }
