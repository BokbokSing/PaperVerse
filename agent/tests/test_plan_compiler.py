from __future__ import annotations

from lowpoly_agent.plan_compiler import PlanCompileContext, PlanCompiler


class InventoryPlugin:
    name = "inventory.v1"
    max_nodes = 4

    def validate_node(self, node, *, earlier_nodes, ancestors, context):
        assert context.domain_context["tenant"] == "fixture"
        if set(node["inputs"]) != {"sku"}:
            raise ValueError("inventory node requires sku")

    def validate_plan(self, plan, *, nodes_by_id, context):
        if not nodes_by_id:
            raise ValueError("empty inventory plan")


def test_generic_compiler_has_no_lowpoly_dependency() -> None:
    compiled = PlanCompiler().compile(
        {
            "schema_version": "1.0",
            "plan_id": "run_inventory:plan:1",
            "run_id": "run_inventory",
            "nodes": [{
                "id": "lookup", "tool": "inventory.lookup", "tool_version": "2.0.0",
                "depends_on": [], "inputs": {"sku": "A-1"}, "parameters": {},
            }],
        },
        context=PlanCompileContext(
            expected_run_id="run_inventory",
            permitted_tool_specs=(("inventory.lookup", "2.0.0"),),
            domain_context={"tenant": "fixture"},
        ),
        plugin=InventoryPlugin(),
    )

    assert compiled["compiler"] == {
        "kernel": "generic-plan-compiler",
        "kernel_version": "1.0.0",
        "plugin": "inventory.v1",
    }
