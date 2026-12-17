from __future__ import annotations

import json
import os
import shutil
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PlatformSettings


@dataclass(frozen=True)
class ToolSpec:
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return self.raw["name"]

    @property
    def version(self) -> str:
        return self.raw["version"]

    @property
    def timeout_seconds(self) -> int:
        return int(self.raw.get("timeout_seconds", 3600))

    def binding(self, profile: str) -> dict[str, Any]:
        return dict(self.raw["mac" if profile == "mac_local" else "dgx"])


class ToolCatalog:
    def __init__(self, settings: PlatformSettings):
        self.settings = settings
        payload = json.loads(settings.catalog_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "1.0":
            raise ValueError("unsupported tool catalog schema")
        templates = payload.get("profile_templates", {})
        if not isinstance(templates, dict) or any(
            not isinstance(name, str) or not isinstance(value, dict)
            for name, value in templates.items()
        ):
            raise ValueError("profile_templates must map names to binding objects")
        for name in templates:
            _resolve_profile_binding({"extends": name}, templates)
        raw_tools = payload.get("tools", [])
        incomplete = [
            str(item.get("name") or "<unnamed>") for item in raw_tools
            if not isinstance(item, dict) or "mac" not in item or "dgx" not in item
        ]
        if incomplete:
            raise ValueError(
                "every tool must declare independent mac and dgx bindings: "
                + ", ".join(incomplete)
            )
        expanded_tools = []
        for item in raw_tools:
            expanded = deepcopy(item)
            expanded["mac"] = _resolve_profile_binding(item["mac"], templates)
            expanded["dgx"] = _resolve_profile_binding(item["dgx"], templates)
            expanded_tools.append(expanded)
        tools = [ToolSpec(item) for item in expanded_tools]
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError("duplicate tool names in catalog")
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ValueError(f"unknown tool: {name}") from exc

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def capability(self, tool: ToolSpec) -> dict[str, Any]:
        profile = self.settings.profile
        binding = tool.binding(profile)
        reasons: list[str] = []
        if profile == "mac_local" and self.settings.orchestrator_base_url:
            if not self.settings.orchestrator_token:
                reasons.append("LOWPOLY_ORCHESTRATOR_API_TOKEN is not configured")
        elif profile == "mac_local":
            if binding.get("kind") == "unavailable":
                reasons.append(str(binding.get("reason") or "tool is unavailable on mac_local"))
            elif binding.get("kind") == "subprocess":
                executable = str(binding.get("executable", ""))
                candidate = self.settings.project_root / executable
                if not (candidate.exists() or shutil.which(executable)):
                    reasons.append(f"executable not found: {executable}")
                script = binding.get("script")
                if script and not (self.settings.project_root / script).is_file():
                    reasons.append(f"script not found: {script}")
                for required in binding.get("required_paths", []):
                    if not (self.settings.project_root / required).exists():
                        reasons.append(f"required model/runtime path not found: {required}")
                for command in binding.get("required_commands", []):
                    candidate = self.settings.project_root / command
                    if not (candidate.exists() or shutil.which(command)):
                        reasons.append(f"required command not found: {command}")
                required_any_env = [str(name) for name in binding.get("required_any_env", []) if str(name)]
                if required_any_env and not any(os.environ.get(name, "") for name in required_any_env):
                    reasons.append(
                        "one required credential environment must be configured: " + ", ".join(required_any_env)
                    )
        else:
            if not self.settings.dgx_base_url:
                reasons.append("LOWPOLY_DGX_API_BASE is not configured")
            if not self.settings.dgx_token:
                reasons.append("LOWPOLY_DGX_API_TOKEN is not configured")
            if not binding.get("route"):
                reasons.append("DGX route is not configured")
        return {
            "name": tool.name,
            "version": tool.version,
            "owner": tool.raw.get("owner", ""),
            "description": tool.raw.get("description", ""),
            "tags": tool.raw.get("tags", []),
            "required_device": tool.raw.get("required_device", ""),
            "input_schema": tool.raw.get("input_schema", {"type": "object"}),
            "parameter_schema": tool.raw.get("parameter_schema", {"type": "object"}),
            "profile": profile,
            "available": not reasons,
            "diagnostics": reasons,
        }

    def capabilities(self) -> list[dict[str, Any]]:
        return [self.capability(tool) for tool in self.all()]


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
