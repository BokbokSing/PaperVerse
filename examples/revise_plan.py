"""Revise an example plan locally. This example does not start any model jobs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent" / "src"))

from lowpoly_agent.execution_plan import (
    CORE_TOOLS,
    PLANNING_ROLES,
    execution_plan_sha256,
    execution_plan_template,
    validate_execution_plan,
)
from lowpoly_agent.plan_patch import compile_plan_patch


def main() -> None:
    run_id = "run_example"
    tools = [
        {"name": name, "version": "1.0.0"}
        for name in ("media.prepare_text_views", *CORE_TOOLS)
    ]
    template = execution_plan_template(run_id=run_id, mode="text", permitted_tool_specs=tools)
    # Synthetic reports keep the example independent of the live planning services.
    template["planning_reports"] = {
        role: {
            "summary": f"Example report for {role}",
            "decisions": [],
            "risks": [],
            "parameter_changes": {},
        }
        for role in PLANNING_ROLES
    }
    context = dict(expected_run_id=run_id, mode="text", permitted_tool_specs=tools)
    base = validate_execution_plan(template, **context)
    old_hash = execution_plan_sha256(base)
    patch = {
        "schema_version": "1.0",
        "patch_id": f"{run_id}:plan-patch:1",
        "run_id": run_id,
        "base_plan_sha256": old_hash,
        "reason": "Revise reconstruction parameters for the apple example",
        "observations": ["Example review flagged a coarse silhouette"],
        "operations": [
            {
                "op": "replace_parameters",
                "node_id": "shape",
                "parameters": {"steps": 8, "octree_resolution": 384, "seed": 42},
            }
        ],
        "retry_nodes": [],
    }
    revision = compile_plan_patch(patch, base_plan=base, revision=2, **context)
    retained = [n["id"] for n in base["nodes"] if n["id"] not in revision.rerun_nodes]
    print("Plan version:", base["plan_id"], "->", revision.plan["plan_id"])
    print("Retain:", ", ".join(retained))
    print("Recompute:", ", ".join(revision.rerun_nodes))
    print("Recorded reason:", revision.plan["parameter_provenance"]["shape.steps"]["reason"])
    assert "capture" in retained and "shape" in revision.rerun_nodes
    assert "package" in revision.rerun_nodes and old_hash != revision.plan_sha256


if __name__ == "__main__":
    main()
