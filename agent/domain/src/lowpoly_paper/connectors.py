from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_connector_plan(
    recipe: dict[str, Any] | None,
    reports_dir: Path,
    primitive_graph: dict[str, Any] | None = None,
    *,
    joint_type_policy: str = "auto",
    assembly_clearance_mm: float = 0.4,
) -> dict[str, Any]:
    recipe = recipe or {}
    primitive_graph = primitive_graph or {}
    nodes = {node.get("part_id"): node for node in primitive_graph.get("nodes", [])}
    connectors = []
    for index, connector in enumerate(recipe.get("connectors", []), 1):
        connector_type = connector.get("type", "glue_tab")
        if joint_type_policy != "auto" and connector_type != "wrap_seam":
            connector_type = joint_type_policy
        from_part = connector.get("from_part", "")
        to_part = connector.get("to_part", "")
        from_node = nodes.get(from_part, {})
        to_node = nodes.get(to_part, {})
        geometry_constraint = from_node.get("parameters", {}).get("assembly_constraints", {}).get(connector.get("id", f"connector_{index:03d}"), {})
        prefix = _label_prefix(connector_type)
        connectors.append({
            "id": connector.get("id", f"connector_{index:03d}"),
            "type": connector_type,
            "from_part": from_part,
            "to_part": to_part,
            "from_primitive": from_node.get("primitive", ""),
            "to_primitive": to_node.get("primitive", ""),
            "from_attach_point": geometry_constraint.get("child_attach_point") or from_node.get("parameters", {}).get("attach_point"),
            "to_attach_point": geometry_constraint.get("host_attach_point") or to_node.get("parameters", {}).get("attach_point"),
            "binding": _binding_for(connector_type, from_node, to_node, assembly_clearance_mm),
            "geometry_constraint": geometry_constraint,
            "assembly_order": connector.get("order", index),
            "labels": {
                "primary": f"{prefix}{index:03d}",
                "mate": _mate_label(connector_type, prefix, index),
            },
            "status": "bound_to_primitives" if from_node or to_node else "planned_without_primitive",
        })
    quality = _connector_quality(connectors)
    plan = {
        "stage": "connector_plan",
        "recipe_id": recipe.get("id", "unknown"),
        "connectors": connectors,
        "parameters": {
            "joint_type_policy": joint_type_policy,
            "assembly_clearance_mm": assembly_clearance_mm,
        },
        "quality": quality,
    }
    (reports_dir / "connector_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan


def _connector_quality(connectors: list[dict[str, Any]]) -> dict[str, Any]:
    unique_labels = len({item["labels"]["primary"] for item in connectors}) == len(connectors)
    paired = all(item["labels"]["primary"] and item["labels"]["mate"] for item in connectors)
    bound = sum(1 for item in connectors if item["status"] == "bound_to_primitives")
    geometry = [item.get("geometry_constraint", {}) for item in connectors if item.get("geometry_constraint")]
    required_geometry = [
        item
        for item in connectors
        if item.get("type") not in {"wrap_seam"} and item.get("from_part") != item.get("to_part")
    ]
    satisfied = [
        item
        for item in geometry
        if item.get("status") in {"satisfied", "self_closure"} and float(item.get("gap_after", 0.0) or 0.0) <= 1e-4
    ]
    hard_failures = []
    if connectors and not unique_labels:
        hard_failures.append("connector_label_duplicate")
    if connectors and not paired:
        hard_failures.append("connector_pair_label_missing")
    if bound != len(connectors):
        hard_failures.append("connector_primitive_binding_missing")
    if len(geometry) < len(required_geometry):
        hard_failures.append("connector_geometry_missing")
    if len(satisfied) < len(required_geometry):
        hard_failures.append("connector_geometry_invalid")
    return {
        "unique_labels": unique_labels,
        "paired_connectors": paired,
        "primitive_bindings": bound,
        "geometry_constraints": len(geometry),
        "required_geometry_constraints": len(required_geometry),
        "satisfied_geometry_constraints": len(satisfied),
        "can_claim_connector_geometry": bool(connectors) and not hard_failures,
        "hard_failures": hard_failures,
        "status": "succeeded" if connectors and not hard_failures else "needs_review",
    }


def _label_prefix(connector_type: str) -> str:
    return {
        "glue_tab": "G",
        "slot_insert": "S",
        "tab_slot_lock": "K",
        "wrap_seam": "W",
        "base_stand": "B",
        "layer_stack": "L",
    }.get(connector_type, "C")


def _mate_label(connector_type: str, prefix: str, index: int) -> str:
    if connector_type == "slot_insert":
        return f"T{index:03d}"
    if connector_type in {"layer_stack", "hanging_loop"}:
        return f"{prefix}{index:03d}"
    return f"{prefix}{index:03d}"


def _binding_for(
    connector_type: str,
    from_node: dict[str, Any],
    to_node: dict[str, Any],
    assembly_clearance_mm: float,
) -> dict[str, Any]:
    primitive = from_node.get("primitive") or to_node.get("primitive") or "unknown"
    template = from_node.get("parameters", {}).get("unfold_template") or to_node.get("parameters", {}).get("unfold_template")
    if connector_type == "wrap_seam":
        anchor = "side_band_vertical_edge"
    elif connector_type == "slot_insert":
        anchor = "slot_at_attach_point"
    elif connector_type == "layer_stack":
        anchor = "front_surface_layer"
    elif connector_type == "base_stand":
        anchor = "bottom_center_slot"
    else:
        anchor = "primitive_boundary_edge"
    return {
        "primitive": primitive,
        "unfold_template": template,
        "anchor": anchor,
        "clearance_mm": assembly_clearance_mm if connector_type in {"slot_insert", "tab_slot_lock"} else 0.0,
    }
