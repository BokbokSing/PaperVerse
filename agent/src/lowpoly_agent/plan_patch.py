from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .execution_plan import execution_plan_sha256, validate_execution_plan


class PlanPatchError(ValueError):
    pass


@dataclass(frozen=True)
class CompiledPlanPatch:
    plan: dict[str, Any]
    plan_sha256: str
    rerun_nodes: tuple[str, ...]
    patch: dict[str, Any]


def compile_plan_patch(
    patch: Any,
    *,
    base_plan: dict[str, Any],
    expected_run_id: str,
    mode: str,
    permitted_tool_specs: list[dict[str, Any]],
    revision: int,
    manufacturing_route: str | None = None,
) -> CompiledPlanPatch:
    """Compile an Agent proposal into a bounded, fully revalidated plan revision."""
    if not isinstance(patch, dict) or set(patch) != {
        "schema_version", "patch_id", "run_id", "base_plan_sha256", "reason",
        "observations", "operations", "retry_nodes",
    }:
        raise PlanPatchError("PlanPatch fields are invalid")
    if patch.get("schema_version") != "1.0" or str(patch.get("run_id") or "") != expected_run_id:
        raise PlanPatchError("PlanPatch identity is invalid")
    patch_id = str(patch.get("patch_id") or "")
    if not patch_id.startswith(f"{expected_run_id}:") or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,180}", patch_id):
        raise PlanPatchError("PlanPatch patch_id must be run-scoped")
    base_sha = execution_plan_sha256(base_plan)
    if str(patch.get("base_plan_sha256") or "") != base_sha:
        raise PlanPatchError("PlanPatch base_plan_sha256 is stale")
    reason = str(patch.get("reason") or "").strip()
    observations = patch.get("observations")
    if not reason or len(reason) > 1200:
        raise PlanPatchError("PlanPatch reason is invalid")
    if (
        not isinstance(observations, list) or not observations or len(observations) > 12
        or any(not isinstance(value, str) or not value.strip() or len(value) > 500 for value in observations)
    ):
        raise PlanPatchError("PlanPatch observations are invalid")
    operations = patch.get("operations")
    retry_nodes = patch.get("retry_nodes")
    if not isinstance(operations, list) or len(operations) > 8:
        raise PlanPatchError("PlanPatch operations are invalid")
    if (
        not isinstance(retry_nodes, list) or len(retry_nodes) > 4
        or any(not isinstance(value, str) or not value for value in retry_nodes)
        or len(retry_nodes) != len(set(retry_nodes))
    ):
        raise PlanPatchError("PlanPatch retry_nodes are invalid")
    if not operations and not retry_nodes:
        raise PlanPatchError("PlanPatch must change parameters or retry a node")

    candidate = deepcopy(base_plan)
    candidate.pop("compiler", None)
    provenance = candidate.get("parameter_provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    candidate["parameter_provenance"] = provenance
    nodes = {str(node.get("id") or ""): node for node in candidate.get("nodes") or []}
    changed: set[str] = set()
    for operation in operations:
        if not isinstance(operation, dict) or set(operation) != {"op", "node_id", "parameters"}:
            raise PlanPatchError("PlanPatch operation fields are invalid")
        if operation.get("op") != "replace_parameters":
            raise PlanPatchError("PlanPatch operation is not permitted")
        node_id = str(operation.get("node_id") or "")
        parameters = operation.get("parameters")
        if node_id not in nodes or node_id == "capture" or not isinstance(parameters, dict):
            raise PlanPatchError(f"PlanPatch target is not repairable: {node_id}")
        for key in [key for key in provenance if key.startswith(f"{node_id}.")]:
            provenance.pop(key, None)
        nodes[node_id]["parameters"] = deepcopy(parameters)
        for name in parameters:
            provenance[f"{node_id}.{name}"] = {
                "source": "agentic_repair",
                "proposed_by": "repair_team",
                "reason": reason,
                "evidence": list(observations[:4]),
            }
        changed.add(node_id)
    for node_id in retry_nodes:
        # Capture parameters remain immutable, but a retry-only patch may
        # replay capture after a transient image-provider failure. The trusted
        # compiler still derives and invalidates its complete descendant set.
        if node_id not in nodes:
            raise PlanPatchError(f"PlanPatch retry target is not repairable: {node_id}")
        changed.add(node_id)

    # A changed node invalidates every descendant ArtifactRef. The compiler,
    # not the Agent, derives this closure.
    rerun = set(changed)
    progress = True
    while progress:
        progress = False
        for node in candidate["nodes"]:
            node_id = str(node["id"])
            if node_id not in rerun and any(str(dep) in rerun for dep in node.get("depends_on") or []):
                rerun.add(node_id)
                progress = True
    candidate["plan_id"] = f"{expected_run_id}:execution-plan:{max(2, int(revision))}"
    compiled = validate_execution_plan(
        candidate,
        expected_run_id=expected_run_id,
        mode=mode,
        manufacturing_route=manufacturing_route,
        permitted_tool_specs=permitted_tool_specs,
    )
    ordered = tuple(str(node["id"]) for node in compiled["nodes"] if str(node["id"]) in rerun)
    return CompiledPlanPatch(
        plan=compiled,
        plan_sha256=execution_plan_sha256(compiled),
        rerun_nodes=ordered,
        patch=deepcopy(patch),
    )
