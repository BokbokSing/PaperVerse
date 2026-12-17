from __future__ import annotations

from copy import deepcopy

import pytest

from lowpoly_agent.execution_plan import CORE_TOOLS, PLANNING_ROLES, execution_plan_sha256, execution_plan_template, validate_execution_plan
from lowpoly_agent.plan_patch import PlanPatchError, compile_plan_patch


def _base_plan():
    specs = [{"name": tool, "version": "1.0.0"} for tool in ("media.prepare_text_views", *CORE_TOOLS)]
    plan = execution_plan_template(run_id="run_agentic", mode="text", permitted_tool_specs=specs)
    plan["planning_reports"] = {
        role: {"summary": f"{role} complete", "decisions": [], "risks": [], "parameter_changes": {}}
        for role in PLANNING_ROLES
    }
    return validate_execution_plan(plan, expected_run_id="run_agentic", mode="text", permitted_tool_specs=specs), specs


def test_plan_patch_revalidates_parameters_and_derives_descendant_closure() -> None:
    base, specs = _base_plan()
    patch = {
        "schema_version": "1.0", "patch_id": "run_agentic:plan-patch:1", "run_id": "run_agentic",
        "base_plan_sha256": execution_plan_sha256(base), "reason": "quality report shows coarse shape",
        "observations": ["quality score was below threshold"],
        "operations": [{
            "op": "replace_parameters", "node_id": "shape",
            "parameters": {"steps": 8, "octree_resolution": 384, "seed": 42},
        }],
        "retry_nodes": [],
    }
    compiled = compile_plan_patch(
        patch, base_plan=base, expected_run_id="run_agentic", mode="text",
        permitted_tool_specs=specs, revision=2,
    )
    assert compiled.plan["plan_id"].endswith(":2")
    assert compiled.rerun_nodes[0] == "shape"
    assert "package" in compiled.rerun_nodes
    assert "capture" not in compiled.rerun_nodes
    assert compiled.plan_sha256 != execution_plan_sha256(base)
    assert compiled.plan["parameter_provenance"]["shape.steps"] == {
        "source": "agentic_repair",
        "proposed_by": "repair_team",
        "reason": "quality report shows coarse shape",
        "evidence": ["quality score was below threshold"],
    }


def test_plan_patch_rejects_stale_hash_but_allows_bounded_capture_retry() -> None:
    base, specs = _base_plan()
    patch = {
        "schema_version": "1.0", "patch_id": "run_agentic:plan-patch:1", "run_id": "run_agentic",
        "base_plan_sha256": "0" * 64, "reason": "retry", "observations": ["failure"],
        "operations": [], "retry_nodes": ["capture"],
    }
    with pytest.raises(PlanPatchError, match="stale"):
        compile_plan_patch(patch, base_plan=base, expected_run_id="run_agentic", mode="text", permitted_tool_specs=specs, revision=2)
    patch["base_plan_sha256"] = execution_plan_sha256(base)
    compiled = compile_plan_patch(
        patch, base_plan=base, expected_run_id="run_agentic", mode="text",
        permitted_tool_specs=specs, revision=2,
    )
    assert compiled.rerun_nodes[0] == "capture"
    assert compiled.rerun_nodes[-1] == "package"


def test_plan_patch_still_rejects_capture_parameter_mutation() -> None:
    base, specs = _base_plan()
    patch = {
        "schema_version": "1.0", "patch_id": "run_agentic:plan-patch:1", "run_id": "run_agentic",
        "base_plan_sha256": execution_plan_sha256(base), "reason": "do not mutate capture",
        "observations": ["provider timeout"],
        "operations": [{"op": "replace_parameters", "node_id": "capture", "parameters": {}}],
        "retry_nodes": [],
    }
    with pytest.raises(PlanPatchError, match="not repairable"):
        compile_plan_patch(
            patch, base_plan=base, expected_run_id="run_agentic", mode="text",
            permitted_tool_specs=specs, revision=2,
        )
