from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol


class PlanCompileError(ValueError):
    pass


@dataclass(frozen=True)
class PlanCompileContext:
    expected_run_id: str
    permitted_tool_specs: tuple[tuple[str, str], ...]
    domain_context: dict[str, Any]

    @property
    def permitted_tools(self) -> dict[str, str]:
        return dict(self.permitted_tool_specs)


class PlanSchemaPlugin(Protocol):
    name: str
    max_nodes: int

    def validate_node(
        self,
        node: dict[str, Any],
        *,
        earlier_nodes: dict[str, dict[str, Any]],
        ancestors: set[str],
        context: PlanCompileContext,
    ) -> None: ...

    def validate_plan(
        self,
        plan: dict[str, Any],
        *,
        nodes_by_id: dict[str, dict[str, Any]],
        context: PlanCompileContext,
    ) -> None: ...


class PlanCompiler:
    """Domain-neutral structural compiler for immutable execution plans."""

    NODE_KEYS = {"id", "tool", "tool_version", "depends_on", "inputs", "parameters"}

    def compile(
        self,
        proposal: Any,
        *,
        context: PlanCompileContext,
        plugin: PlanSchemaPlugin,
    ) -> dict[str, Any]:
        if not isinstance(proposal, dict):
            raise PlanCompileError("plan proposal must be an object")
        normalized = deepcopy(proposal)
        if normalized.get("schema_version") != "1.0":
            raise PlanCompileError("plan schema_version must be 1.0")
        if str(normalized.get("run_id") or "") != context.expected_run_id:
            raise PlanCompileError("plan run_id does not match the expected run")
        plan_id = str(normalized.get("plan_id") or "")
        if not plan_id.startswith(f"{context.expected_run_id}:") or not re.fullmatch(
            r"[A-Za-z0-9_.:-]{1,180}", plan_id
        ):
            raise PlanCompileError("plan_id must be run-scoped")
        nodes = normalized.get("nodes")
        if not isinstance(nodes, list) or not nodes or len(nodes) > int(plugin.max_nodes):
            raise PlanCompileError(f"plan nodes must contain 1..{plugin.max_nodes} entries")

        permitted = context.permitted_tools
        node_ids: set[str] = set()
        tools: set[str] = set()
        nodes_by_id: dict[str, dict[str, Any]] = {}
        ancestor_map: dict[str, set[str]] = {}
        for node in nodes:
            if not isinstance(node, dict):
                raise PlanCompileError("plan node must be an object")
            unsupported = set(node) - self.NODE_KEYS
            if unsupported:
                raise PlanCompileError(f"plan node contains unsupported keys: {sorted(unsupported)}")
            missing = self.NODE_KEYS - set(node)
            if missing:
                raise PlanCompileError(f"plan node is missing required keys: {sorted(missing)}")
            node_id = str(node.get("id") or "")
            tool = str(node.get("tool") or "")
            version = str(node.get("tool_version") or "")
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", node_id) or node_id in node_ids:
                raise PlanCompileError(f"plan node id is invalid or duplicated: {node_id!r}")
            if tool in tools:
                raise PlanCompileError(f"plan tool may appear only once: {tool}")
            if tool not in permitted:
                raise PlanCompileError(f"plan tool is not permitted: {tool}")
            if version != permitted[tool]:
                raise PlanCompileError(f"plan tool version mismatch for {tool}")
            dependencies = node.get("depends_on")
            if not isinstance(dependencies, list) or any(not isinstance(value, str) for value in dependencies):
                raise PlanCompileError(f"plan depends_on is invalid for {node_id}")
            if len(dependencies) != len(set(dependencies)) or any(value not in node_ids for value in dependencies):
                raise PlanCompileError(f"plan dependencies must reference earlier unique nodes: {node_id}")
            ancestors = set(dependencies)
            for dependency in dependencies:
                ancestors.update(ancestor_map[dependency])
            plugin.validate_node(
                node,
                earlier_nodes=nodes_by_id,
                ancestors=ancestors,
                context=context,
            )
            node_ids.add(node_id)
            tools.add(tool)
            nodes_by_id[node_id] = node
            ancestor_map[node_id] = ancestors
        plugin.validate_plan(normalized, nodes_by_id=nodes_by_id, context=context)
        normalized["compiler"] = {
            "kernel": "generic-plan-compiler",
            "kernel_version": "1.0.0",
            "plugin": plugin.name,
        }
        return normalized
