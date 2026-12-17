#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from copy import deepcopy
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG = PROJECT_ROOT / "agent/platform/contracts/tool_catalog.v1.json"
DEFAULT_PROFILES = {
    "mac_local": {
        "bindings": PROJECT_ROOT / "agent/runtime/mac/tool_bindings.mps.v1.json",
        "registry": PROJECT_ROOT / "agent/runtime/mac/provider_registry.mps.v1.json",
        "provider_bindings": PROJECT_ROOT / "agent/runtime/mac/provider_bindings",
    },
    "dgx_cuda": {
        "bindings": PROJECT_ROOT / "agent/runtime/dgx/tool_bindings.cuda.v1.json",
        "registry": PROJECT_ROOT / "agent/runtime/dgx/provider_registry.cuda.v1.json",
        "provider_bindings": PROJECT_ROOT / "agent/runtime/dgx/provider_bindings",
    },
}
REQUIRED_DOMAIN_DATA = (
    "category_recipes.json",
    "connector_registry.json",
    "dieline_layer_registry.json",
    "fabrication_profile_registry.json",
    "folding_symbol_registry.json",
    "papercraft_form_intent_registry.json",
    "papercraft_pattern_registry.json",
    "primitive_registry.json",
    "texture_policy_registry.json",
)


def verify_static(
    project_root: Path = PROJECT_ROOT,
    *,
    catalog_path: Path = DEFAULT_CATALOG,
    profiles: dict[str, dict[str, Path]] | None = None,
) -> dict[str, Any]:
    if profiles is None:
        profiles = {
            name: paths
            for name, paths in DEFAULT_PROFILES.items()
            if paths["bindings"].is_file() and paths["registry"].is_file()
        }
    issues: list[dict[str, str]] = []
    catalog_payload = _read_json(catalog_path, issues, "public_catalog")
    catalog = _index_tools(_expand_public_tools(catalog_payload, issues), issues, "public_catalog")
    rows = {
        name: {
            "name": name,
            "version": tool.get("version"),
            "owner": tool.get("owner", ""),
            "profiles": {},
        }
        for name, tool in catalog.items()
    }
    if "mac_local" in profiles:
        _check_public_scripts(project_root, catalog, issues)
    for filename in REQUIRED_DOMAIN_DATA:
        if not (project_root / "agent/domain/data" / filename).is_file():
            _issue(issues, "domain_registry_missing", "agent.domain.data", filename)

    for profile, paths in profiles.items():
        binding_payload = _read_json(paths["bindings"], issues, f"{profile}.orchestrator")
        if binding_payload.get("profile") != profile:
            _issue(issues, "profile_mismatch", f"{profile}.orchestrator", str(binding_payload.get("profile")))
        bindings = _index_tools(binding_payload.get("tools", []), issues, f"{profile}.orchestrator")
        registry_payload = _read_json(paths["registry"], issues, f"{profile}.registry")
        registry_owners = _registry_owners(registry_payload, issues, f"{profile}.registry")
        provider_bindings = _load_provider_bindings(paths["provider_bindings"], profile, issues)

        missing = sorted(set(catalog) - set(bindings))
        extra = sorted(set(bindings) - set(catalog))
        for name in missing:
            _issue(issues, "orchestrator_binding_missing", profile, name)
        for name in extra:
            _issue(issues, "orchestrator_binding_not_public", profile, name)

        for name, public in catalog.items():
            binding = bindings.get(name)
            profile_row: dict[str, Any] = {"binding_kind": None, "provider_id": None, "script": None}
            rows[name]["profiles"][profile] = profile_row
            if binding is None:
                continue
            profile_row.update({
                "binding_kind": binding.get("kind"),
                "provider_id": binding.get("provider_id"),
                "script": binding.get("script"),
            })
            if binding.get("version") != public.get("version"):
                _issue(issues, "orchestrator_version_mismatch", profile, f"{name}: {binding.get('version')} != {public.get('version')}")
            if binding.get("kind") == "subprocess":
                _check_script(project_root, binding.get("script"), issues, f"{profile}.orchestrator.{name}")
            if binding.get("kind") != "provider_http":
                if name in registry_owners:
                    _issue(issues, "non_provider_tool_has_registry_owner", profile, name)
                continue

            owners = registry_owners.get(name, [])
            if len(owners) != 1:
                _issue(issues, "provider_owner_count_invalid", profile, f"{name}: {len(owners)}")
                continue
            owner = owners[0]
            profile_row["registry_provider_id"] = owner["provider_id"]
            profile_row["provider_script"] = None
            if owner["provider_id"] != binding.get("provider_id"):
                _issue(issues, "provider_owner_mismatch", profile, f"{name}: {binding.get('provider_id')} != {owner['provider_id']}")
            if owner["version"] != public.get("version"):
                _issue(issues, "provider_registry_version_mismatch", profile, f"{name}: {owner['version']} != {public.get('version')}")
            provider_catalog = provider_bindings.get(owner["provider_id"])
            if provider_catalog is None:
                _issue(issues, "provider_binding_catalog_missing", profile, owner["provider_id"])
                continue
            provider_tool = provider_catalog.get(name)
            if provider_tool is None:
                _issue(issues, "provider_tool_binding_missing", profile, f"{owner['provider_id']}:{name}")
                continue
            profile_row["provider_script"] = provider_tool.get("script")
            if provider_tool.get("version") != public.get("version"):
                _issue(issues, "provider_binding_version_mismatch", profile, f"{name}: {provider_tool.get('version')} != {public.get('version')}")
            if provider_tool.get("kind") == "provider_http":
                _issue(issues, "recursive_provider_binding", profile, f"{owner['provider_id']}:{name}")
            _check_script(project_root, provider_tool.get("script"), issues, f"{profile}.provider.{owner['provider_id']}.{name}")

        for name in sorted(set(registry_owners) - set(catalog)):
            _issue(issues, "provider_registry_tool_not_public", profile, name)

    return {
        "schema_version": "1.0",
        "stage": "capability_matrix",
        "status": "passed" if not issues else "failed",
        "tool_count": len(catalog),
        "profile_count": len(profiles),
        "provider_tool_count": sum(1 for row in rows.values() if any(item.get("binding_kind") == "provider_http" for item in row["profiles"].values())),
        "tools": [rows[name] for name in sorted(rows)],
        "issues": issues,
    }


def verify_live_service(
    label: str,
    base_url: str,
    token: str,
    expected: dict[str, str],
    *,
    require_available: bool,
    expected_role: str | None = None,
    expected_provider_id: str | None = None,
) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    try:
        capabilities = _http_json(f"{base_url.rstrip('/')}/v1/capabilities", token)
    except Exception as exc:
        _issue(issues, "live_capability_probe_failed", label, str(exc))
        return {"label": label, "status": "failed", "issues": issues}
    if expected_role and capabilities.get("role") != expected_role:
        _issue(issues, "live_role_mismatch", label, f"{capabilities.get('role')!r} != {expected_role!r}")
    if expected_provider_id and capabilities.get("provider_id") != expected_provider_id:
        _issue(issues, "live_provider_id_mismatch", label, f"{capabilities.get('provider_id')!r} != {expected_provider_id!r}")
    tools = _index_tools(capabilities.get("tools", []), issues, label)
    for name, version in expected.items():
        item = tools.get(name)
        if item is None:
            _issue(issues, "live_tool_missing", label, name)
            continue
        if item.get("version") != version:
            _issue(issues, "live_version_mismatch", label, f"{name}: {item.get('version')} != {version}")
        if require_available and item.get("available") is not True:
            diagnostics = "; ".join(str(value) for value in item.get("diagnostics", []))
            _issue(issues, "live_tool_unavailable", label, f"{name}: {diagnostics or 'no diagnostic'}")
    return {
        "label": label,
        "status": "passed" if not issues else "failed",
        "profile": capabilities.get("profile"),
        "role": capabilities.get("role"),
        "provider_id": capabilities.get("provider_id"),
        "issues": issues,
    }


def verify_live_providers(profile: str, *, require_available: bool) -> list[dict[str, Any]]:
    config = DEFAULT_PROFILES[profile]
    registry = _read_json(config["registry"], [], f"{profile}.registry")
    reports = []
    for provider in registry.get("providers", []):
        provider_id = str(provider.get("provider_id") or "")
        base_url = os.environ.get(str(provider.get("base_url_env") or ""), str(provider.get("base_url_default") or ""))
        token = os.environ.get(str(provider.get("token_env") or ""), "")
        expected = {str(item["name"]): str(item["version"]) for item in provider.get("tools", [])}
        reports.append(verify_live_service(
            f"provider:{provider_id}", base_url, token, expected,
            require_available=require_available,
            expected_role="provider",
            expected_provider_id=provider_id,
        ))
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify public Tool Gateway, Orchestrator, and Provider capability closure.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--gateway-url", default="")
    parser.add_argument("--gateway-token-env", default="LOWPOLY_GATEWAY_TOKEN")
    parser.add_argument("--orchestrator-url", default="")
    parser.add_argument("--orchestrator-token-env", default="LOWPOLY_WORKER_TOKEN")
    parser.add_argument("--provider-profile", choices=sorted(DEFAULT_PROFILES), default="dgx_cuda")
    parser.add_argument("--check-providers", action="store_true")
    parser.add_argument("--require-live-available", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    report = verify_static(args.project_root, catalog_path=args.project_root / "agent/platform/contracts/tool_catalog.v1.json")
    expected = {item["name"]: item["version"] for item in report["tools"]}
    live = []
    if args.gateway_url:
        live.append(verify_live_service("gateway", args.gateway_url, os.environ.get(args.gateway_token_env, ""), expected, require_available=args.require_live_available))
    if args.orchestrator_url:
        live.append(verify_live_service("orchestrator", args.orchestrator_url, os.environ.get(args.orchestrator_token_env, ""), expected, require_available=args.require_live_available, expected_role="orchestrator"))
    if args.check_providers:
        live.extend(verify_live_providers(args.provider_profile, require_available=args.require_live_available))
    report["live"] = live
    if any(item["status"] != "passed" for item in live):
        report["status"] = "failed"
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded)
    return 0 if report["status"] == "passed" else 1


def _check_public_scripts(project_root: Path, catalog: dict[str, dict[str, Any]], issues: list[dict[str, str]]) -> None:
    for name, tool in catalog.items():
        binding = tool.get("mac", {})
        if binding.get("kind") == "subprocess":
            _check_script(project_root, binding.get("script"), issues, f"public_catalog.mac.{name}")


def _expand_public_tools(payload: dict[str, Any], issues: list[dict[str, str]]) -> list[dict[str, Any]]:
    templates = payload.get("profile_templates", {})
    if not isinstance(templates, dict) or any(
        not isinstance(name, str) or not isinstance(value, dict)
        for name, value in templates.items()
    ):
        _issue(issues, "profile_templates_invalid", "public_catalog", "templates must map names to objects")
        templates = {}
    for name in templates:
        try:
            _resolve_profile_binding({"extends": name}, templates)
        except ValueError as exc:
            _issue(issues, "profile_template_invalid", f"public_catalog.profile_templates.{name}", str(exc))
    expanded = []
    for raw in payload.get("tools", []):
        if not isinstance(raw, dict):
            _issue(issues, "public_tool_invalid", "public_catalog", "tool must be an object")
            continue
        tool = deepcopy(raw)
        for profile_key in ("mac", "dgx"):
            if profile_key not in raw:
                _issue(issues, "profile_binding_missing", f"public_catalog.{raw.get('name')}", profile_key)
                tool[profile_key] = {}
                continue
            try:
                tool[profile_key] = _resolve_profile_binding(raw[profile_key], templates)
            except ValueError as exc:
                _issue(
                    issues,
                    "profile_template_invalid",
                    f"public_catalog.{raw.get('name')}.{profile_key}",
                    str(exc),
                )
                tool[profile_key] = {}
        expanded.append(tool)
    return expanded


def _resolve_profile_binding(
    binding: dict[str, Any],
    templates: dict[str, dict[str, Any]],
    trail: tuple[str, ...] = (),
) -> dict[str, Any]:
    if not isinstance(binding, dict):
        raise ValueError("profile binding must be an object")
    name = binding.get("extends")
    if name is None:
        return deepcopy(binding)
    if not isinstance(name, str) or not name:
        raise ValueError("profile binding extends must be a non-empty template name")
    if name in trail:
        raise ValueError("profile template cycle: " + " -> ".join((*trail, name)))
    template = templates.get(name)
    if template is None:
        raise ValueError(f"unknown profile template: {name}")
    base = _resolve_profile_binding(template, templates, (*trail, name))
    overlay = {key: deepcopy(value) for key, value in binding.items() if key != "extends"}
    return _merge_binding(base, overlay)


def _merge_binding(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_binding(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _check_script(project_root: Path, script: Any, issues: list[dict[str, str]], location: str) -> None:
    if not script:
        _issue(issues, "subprocess_script_missing", location, "binding has no script")
    elif not (project_root / str(script)).is_file():
        _issue(issues, "subprocess_script_not_found", location, str(script))


def _load_provider_bindings(folder: Path, profile: str, issues: list[dict[str, str]]) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    if not folder.is_dir():
        _issue(issues, "provider_binding_directory_missing", profile, str(folder))
        return result
    for path in sorted(folder.glob("*.json")):
        payload = _read_json(path, issues, f"{profile}.provider_bindings.{path.name}")
        provider_id = str(payload.get("provider_id") or "")
        if not provider_id or provider_id in result:
            _issue(issues, "provider_binding_id_invalid", profile, provider_id or path.name)
            continue
        if payload.get("profile") != profile:
            _issue(issues, "profile_mismatch", str(path), str(payload.get("profile")))
        result[provider_id] = _index_tools(payload.get("tools", []), issues, f"{profile}.provider.{provider_id}")
    return result


def _registry_owners(payload: dict[str, Any], issues: list[dict[str, str]], location: str) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    provider_ids: set[str] = set()
    for provider in payload.get("providers", []):
        provider_id = str(provider.get("provider_id") or "")
        if not provider_id or provider_id in provider_ids:
            _issue(issues, "provider_id_invalid", location, provider_id)
            continue
        provider_ids.add(provider_id)
        for tool in provider.get("tools", []):
            result.setdefault(str(tool.get("name") or ""), []).append({"provider_id": provider_id, "version": str(tool.get("version") or "")})
    return result


def _index_tools(items: Any, issues: list[dict[str, str]], location: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not isinstance(items, list):
        _issue(issues, "tool_list_invalid", location, type(items).__name__)
        return result
    for item in items:
        if not isinstance(item, dict):
            _issue(issues, "tool_entry_invalid", location, type(item).__name__)
            continue
        name = str(item.get("name") or "")
        if not name or name in result:
            _issue(issues, "tool_name_invalid_or_duplicate", location, name)
            continue
        result[name] = item
    return result


def _read_json(path: Path, issues: list[dict[str, str]], location: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("root must be an object")
        if payload.get("schema_version") != "1.0":
            _issue(issues, "schema_version_invalid", location, str(payload.get("schema_version")))
        return payload
    except Exception as exc:
        _issue(issues, "json_read_failed", location, f"{path}: {exc}")
        return {}


def _http_json(url: str, token: str) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("response must be a JSON object")
            return payload
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def _issue(issues: list[dict[str, str]], code: str, location: str, detail: str) -> None:
    issues.append({"code": code, "location": location, "detail": detail})


if __name__ == "__main__":
    raise SystemExit(main())
