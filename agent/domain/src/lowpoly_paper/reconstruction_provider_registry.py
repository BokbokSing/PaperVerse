from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


REQUIRED_PROVIDER_KEYS = {
    "id", "name", "roles", "input_cardinality", "paper_url", "repository_url",
    "source_path", "source_revision", "weights", "license", "device",
    "reproducibility_level", "quality_report", "expected_artifacts", "quality_gates",
}
REPRODUCIBILITY_LEVELS = {
    "official_mac_reproduction",
    "official_source_mac_port_pending",
    "paper_reimplementation_required",
    "unavailable_missing_public_artifacts",
}


def load_reconstruction_provider_registry(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_reconstruction_provider_registry(payload)
    return payload


def validate_reconstruction_provider_registry(payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != "v1.15":
        raise ValueError("reconstruction provider registry schema_version must be v1.15")
    providers = payload.get("providers")
    if not isinstance(providers, list) or not providers:
        raise ValueError("reconstruction provider registry requires providers")
    ids: set[str] = set()
    for provider in providers:
        missing = REQUIRED_PROVIDER_KEYS - set(provider)
        if missing:
            raise ValueError(f"provider {provider.get('id', '<unknown>')} missing keys: {sorted(missing)}")
        provider_id = str(provider["id"])
        if not provider_id or provider_id in ids:
            raise ValueError(f"duplicate or empty provider id: {provider_id}")
        ids.add(provider_id)
        bounds = provider["input_cardinality"]
        if int(bounds["minimum"]) < 1 or int(bounds["maximum"]) < int(bounds["minimum"]):
            raise ValueError(f"provider {provider_id} has invalid input cardinality")
        if provider["reproducibility_level"] not in REPRODUCIBILITY_LEVELS:
            raise ValueError(f"provider {provider_id} has invalid reproducibility level")


def evaluate_provider_capabilities(
    registry: dict[str, Any],
    *,
    project_root: Path | str,
    audits: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    project_root = Path(project_root).resolve()
    audits = audits or {}
    output: dict[str, dict[str, Any]] = {}
    for provider in registry["providers"]:
        provider_id = provider["id"]
        source_path = project_root / provider["source_path"] if provider["source_path"] else None
        source_available = bool(source_path and source_path.is_dir())
        source_revision_match = bool(
            source_available
            and provider["source_revision"]
            and _git_revision(source_path) == provider["source_revision"]
        )
        weight_manifest = provider["weights"].get("manifest", "")
        weights_available = provider["weights"].get("availability") == "per_object_optimization" or bool(
            weight_manifest and (project_root / weight_manifest).is_file()
        )
        audit = audits.get(provider_id, {})
        operator_probe_passed = bool(audit.get("operator_probe", {}).get("passed", False))
        quality_path = provider.get("quality_report", "")
        quality = _load_json(project_root / quality_path) if quality_path else {}
        quality_passed = str(quality.get("status", "")).startswith("passed")
        experimental_executable = bool(
            source_revision_match
            and weights_available
            and provider["reproducibility_level"] == "official_mac_reproduction"
        )
        if provider_id != "partpacker_mps":
            experimental_executable = experimental_executable and operator_probe_passed
        reasons: list[str] = []
        if not source_available:
            reasons.append("official_source_missing")
        elif not source_revision_match:
            reasons.append("official_source_revision_mismatch")
        if not weights_available:
            reasons.append("weights_or_weight_manifest_missing")
        if provider["reproducibility_level"] != "official_mac_reproduction":
            reasons.append(f"reproducibility={provider['reproducibility_level']}")
        if provider["license"]["status"] not in {"verified"}:
            reasons.append(f"license={provider['license']['status']}")
        if not quality_passed:
            reasons.append("provider_quality_gate_not_passed")
        output[provider_id] = {
            "provider_id": provider_id,
            "roles": provider["roles"],
            "input_cardinality": provider["input_cardinality"],
            "reproducibility_level": provider["reproducibility_level"],
            "source_available": source_available,
            "source_revision_match": source_revision_match,
            "weights_available": weights_available,
            "operator_probe_passed": operator_probe_passed,
            "quality_gate_passed": quality_passed,
            "experimental_executable": experimental_executable,
            "product_executable": experimental_executable and quality_passed,
            "rejection_reasons": reasons,
        }
    return output


def provider_supports_input_count(provider: dict[str, Any], input_count: int) -> bool:
    bounds = provider["input_cardinality"]
    return int(bounds["minimum"]) <= input_count <= int(bounds["maximum"])


def _git_revision(path: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
