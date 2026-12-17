"""LowPoly product semantics plugged into the domain-neutral plan compiler."""

from typing import Any

from .execution_plan import (
    CORE_TOOLS,
    HOUSE_TOOLS,
    OPTIONAL_TOOLS,
    PLANNING_ROLES,
    TOOL_INPUT_KEYS,
    ExecutionPlanError,
    _validate_bindings,
    _validate_deliverables,
    _validate_parameters,
    _validate_planning_report,
    _validate_quality_gates,
)
from .plan_compiler import PlanCompileContext


class LowPolyPlanPlugin:
    name = "lowpoly.plan-schema.v1"
    max_nodes = 32

    def validate_node(
        self, node: dict[str, Any], *, earlier_nodes: dict[str, dict[str, Any]],
        ancestors: set[str], context: PlanCompileContext,
    ) -> None:
        tool = str(node["tool"])
        mode = str(context.domain_context.get("mode") or "")
        capture_tool = "media.prepare_text_views" if mode == "text" else "media.prepare_views"
        if tool not in ({capture_tool, *CORE_TOOLS, *HOUSE_TOOLS} | set(OPTIONAL_TOOLS)):
            raise ExecutionPlanError(f"execution_plan tool is not permitted for this Product run: {tool}")
        inputs = node.get("inputs")
        valid_input_keys = [TOOL_INPUT_KEYS[tool]]
        if tool == "abstract.build":
            valid_input_keys.append({"source_mesh", "primitive_graph", "partfield_mesh"})
        if tool == "abstract.partfield_mc":
            valid_input_keys.append({"source_mesh", "normalized_mesh", "labels"})
        if not isinstance(inputs, dict) or set(inputs) not in valid_input_keys:
            raise ExecutionPlanError(f"execution_plan input keys do not match {tool}")
        _validate_bindings(str(node["id"]), tool, inputs, earlier_nodes, ancestors)
        node["parameters"] = _validate_parameters(tool, node.get("parameters"))

    def validate_plan(
        self, plan: dict[str, Any], *, nodes_by_id: dict[str, dict[str, Any]],
        context: PlanCompileContext,
    ) -> None:
        nodes = plan["nodes"]
        tools = {str(node["tool"]) for node in nodes}
        mode = str(context.domain_context.get("mode") or "")
        capture_tool = "media.prepare_text_views" if mode == "text" else "media.prepare_views"
        house_lane = "papercraft.house_compile" in tools
        route = str(context.domain_context.get("manufacturing_route") or "")
        if route:
            if route == "house_v22" and not house_lane:
                raise ExecutionPlanError("execution_plan must use the selected house_v22 route")
            if route != "house_v22" and house_lane:
                raise ExecutionPlanError(f"execution_plan must use the selected {route} route")
        if house_lane:
            required_tools = set(HOUSE_TOOLS) | ({capture_tool} if mode == "text" else set())
            if tools != required_tools:
                raise ExecutionPlanError(
                    f"execution_plan house_v22 tool closure mismatch; missing={sorted(required_tools - tools)}, "
                    f"extra={sorted(tools - required_tools)}"
                )
            expected_image = (
                {"artifact": {"node_id": "capture", "output": "front_image"}}
                if mode == "text"
                else {"context": "primary_source_path"}
            )
            for tool in ("architecture.house_analyze", "papercraft.house_compile", "quality.house_review"):
                node = next(item for item in nodes if item.get("tool") == tool)
                if (node.get("inputs") or {}).get("image") != expected_image:
                    raise ExecutionPlanError(f"execution_plan house_v22 image binding is invalid for {tool}")
        else:
            required_tools = {capture_tool, *CORE_TOOLS}
            if not required_tools <= tools:
                missing = sorted(required_tools - tools)
                raise ExecutionPlanError(f"execution_plan mandatory tool closure mismatch; missing={missing}, extra=[]")
        if house_lane:
            reports = plan.get("planning_reports")
            if not isinstance(reports, dict) or set(reports) != set(PLANNING_ROLES):
                raise ExecutionPlanError("execution_plan must contain all three planning_reports")
            for role, report in reports.items():
                _validate_planning_report(role, report)
            self._validate_parameter_provenance(plan, nodes_by_id)
            _validate_quality_gates(plan.get("quality_gates"), nodes_by_id)
            _validate_deliverables(plan.get("deliverables"), nodes_by_id)
            self._validate_failure_policy(plan)
            return

        if "segment.partfield" in tools and "abstract.partfield_mc" not in tools:
            raise ExecutionPlanError("execution_plan optional tool group is incomplete: ['abstract.partfield_mc']")
        partfield_enabled = "abstract.partfield_mc" in tools
        if partfield_enabled:
            partfield_node = next(node for node in nodes if node.get("tool") == "abstract.partfield_mc")
            single_aabb = int((partfield_node.get("parameters") or {}).get("clusters", 0)) == 1
            if single_aabb != ("segment.partfield" not in tools):
                raise ExecutionPlanError(
                    "execution_plan PartField clusters=1 must omit segment.partfield; clusters>=2 requires it"
                )
        abstract_node = next(node for node in nodes if node.get("tool") == "abstract.build")
        has_partfield_input = "partfield_mesh" in (abstract_node.get("inputs") or {})
        if partfield_enabled != has_partfield_input:
            raise ExecutionPlanError("execution_plan PartField lane must feed abstract.build.partfield_mesh")
        if partfield_enabled and (abstract_node.get("parameters") or {}).get("backend") != "partfield_mc":
            raise ExecutionPlanError("execution_plan PartField lane requires abstract.build backend=partfield_mc")
        if route in {"template", "vsa_layer_a"}:
            if partfield_enabled or (abstract_node.get("parameters") or {}).get("backend") != route:
                raise ExecutionPlanError(f"execution_plan does not match selected {route} route")
        if route == "partfield_mc" and (
            not partfield_enabled or (abstract_node.get("parameters") or {}).get("backend") != "partfield_mc"
        ):
            raise ExecutionPlanError("execution_plan does not match selected partfield_mc route")

        reports = plan.get("planning_reports")
        if not isinstance(reports, dict) or set(reports) != set(PLANNING_ROLES):
            raise ExecutionPlanError("execution_plan must contain all three planning_reports")
        for role, report in reports.items():
            _validate_planning_report(role, report)
        self._validate_parameter_provenance(plan, nodes_by_id)
        _validate_quality_gates(plan.get("quality_gates"), nodes_by_id)
        _validate_deliverables(plan.get("deliverables"), nodes_by_id)
        self._validate_failure_policy(plan)

    @staticmethod
    def _validate_parameter_provenance(
        plan: dict[str, Any], nodes_by_id: dict[str, dict[str, Any]],
    ) -> None:
        provenance = plan.get("parameter_provenance", {})
        if not isinstance(provenance, dict) or len(provenance) > 64:
            raise ExecutionPlanError("execution_plan parameter provenance is invalid")
        for key, record in provenance.items():
            if not isinstance(key, str) or "." not in key or not isinstance(record, dict):
                raise ExecutionPlanError("execution_plan parameter provenance entry is invalid")
            node_id, parameter = key.split(".", 1)
            node = nodes_by_id.get(node_id)
            if node is None or parameter not in (node.get("parameters") or {}):
                raise ExecutionPlanError(f"execution_plan parameter provenance target is invalid: {key}")
            if (
                set(record) != {"source", "proposed_by", "reason", "evidence"}
                or record.get("source") not in {"planning_agent", "agentic_repair"}
                or (
                    record.get("proposed_by") not in PLANNING_ROLES
                    and record.get("proposed_by") != "repair_team"
                )
                or not isinstance(record.get("reason"), str)
                or not record["reason"].strip()
                or not isinstance(record.get("evidence"), list)
            ):
                raise ExecutionPlanError(f"execution_plan parameter provenance record is invalid: {key}")

    @staticmethod
    def _validate_failure_policy(plan: dict[str, Any]) -> None:
        expected_policy = {
            "automatic_repair": True,
            "max_repair_rounds": 2,
            "max_attempts_per_node": 1,
            "reuse_succeeded_nodes": True,
            "failed_quality_action": "human_review",
        }
        if plan.get("failure_policy") != expected_policy:
            raise ExecutionPlanError("execution_plan failure_policy violates the server execution policy")

__all__ = ["LowPolyPlanPlugin"]
