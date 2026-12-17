from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .registries import papercraft_pattern_registry


GENERIC_FAMILY_BY_PATTERN = {
    "gore_ellipsoid": "gore_panel_shell",
    "gore_ball_with_caps": "gore_panel_shell",
    "teardrop_panel_shell": "gore_panel_shell",
    "lidded_box": "box_closure_shell",
    "radial_gem_fan": "radial_panel_shell",
}


def build_parameter_graph(
    pattern_id: str,
    parameters: dict[str, Any],
    *,
    source: dict[str, Any] | None = None,
    agent_rule: dict[str, Any] | None = None,
    visual_evidence: dict[str, Any] | None = None,
    texture_policy: str | None = None,
    manual_policy: str | None = None,
) -> dict[str, Any]:
    registry = papercraft_pattern_registry()
    if pattern_id not in registry:
        known = ", ".join(sorted(registry))
        raise ValueError(f"unknown pattern_id {pattern_id!r}; expected one of: {known}")
    pattern = registry[pattern_id]
    source = source or {}
    graph = {
        "schema_version": "v1",
        "stage": "parameter_graph",
        "status": "compiled",
        "source": {
            "kind": source.get("kind", "algorithmic_parameter_solver"),
            "object_id": source.get("object_id", ""),
            "category": source.get("category", ""),
            "agent_model": (agent_rule or {}).get("agent_model", ""),
            "agent_decision_source": (agent_rule or {}).get("decision_source", ""),
            "visual_evidence": source.get("visual_evidence", ""),
        },
        "pattern": {
            "id": pattern_id,
            "display_name": pattern.get("display_name", pattern_id),
            "registry_family": pattern.get("family", ""),
            "generic_family": GENERIC_FAMILY_BY_PATTERN.get(pattern_id, pattern.get("family", "unknown")),
            "developability_class": pattern.get("developability_class", ""),
        },
        "parameters": _round_parameters(parameters),
        "body_profile": _body_profile(pattern_id, pattern, parameters, visual_evidence or {}),
        "surface_deformations": _surface_deformations(pattern_id, parameters),
        "feature_anchors": _feature_anchors(pattern_id, pattern, parameters),
        "connector_targets": _connector_targets(pattern, pattern_id, parameters),
        "texture_policy": texture_policy or _texture_policy(pattern),
        "manual_policy": manual_policy or _manual_policy(pattern_id),
        "quality_targets": {
            "parameter_completeness_min": 0.86,
            "connector_closure_min": 1.0,
            "dieline_label_completeness_min": 0.9,
            "manual_step_completeness_min": 0.9,
        },
    }
    graph["qa"] = validate_parameter_graph(graph)
    return graph


def write_parameter_graph(graph: dict[str, Any], path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return graph


def validate_parameter_graph(graph: dict[str, Any]) -> dict[str, Any]:
    issues: list[str] = []
    parameters = graph.get("parameters", {})
    pattern_id = graph.get("pattern", {}).get("id", "")
    if not pattern_id:
        issues.append("pattern_id_missing")
    if not parameters:
        issues.append("pattern_parameters_missing")
    for key in _required_parameter_keys(pattern_id):
        if key not in parameters:
            issues.append(f"required_parameter_missing:{key}")
    if not graph.get("connector_targets"):
        issues.append("connector_targets_missing")
    anchors = graph.get("feature_anchors", [])
    required_anchors = [item for item in anchors if item.get("required")]
    if pattern_id in {"gore_ellipsoid"} and not required_anchors:
        issues.append("required_feature_anchors_missing")
    completeness = _parameter_completeness(pattern_id, parameters)
    return {
        "ok": not issues and completeness >= 0.86,
        "issues": issues,
        "parameter_completeness_score": completeness,
        "feature_anchor_count": len(anchors),
        "required_feature_anchor_count": len(required_anchors),
        "connector_target_count": len(graph.get("connector_targets", [])),
        "can_drive_pattern_solver": not issues,
    }


def _body_profile(
    pattern_id: str,
    pattern: dict[str, Any],
    parameters: dict[str, Any],
    visual_evidence: dict[str, Any],
) -> dict[str, Any]:
    if pattern_id in {"gore_ellipsoid", "gore_ball_with_caps", "teardrop_panel_shell"}:
        return {
            "profile_family": GENERIC_FAMILY_BY_PATTERN.get(pattern_id, "gore_panel_shell"),
            "section_count": int(parameters.get("gore_count") or parameters.get("panel_count") or 8),
            "width_mm": _number(parameters.get("width_mm") or parameters.get("diameter_mm") or parameters.get("equator_radius_mm"), 90.0),
            "depth_mm": _number(parameters.get("depth_mm") or parameters.get("diameter_mm") or parameters.get("equator_radius_mm"), 90.0),
            "height_mm": _number(parameters.get("height_mm") or parameters.get("diameter_mm"), 90.0),
            "volume_source": visual_evidence.get("source", "pattern_parameters"),
        }
    return {
        "profile_family": GENERIC_FAMILY_BY_PATTERN.get(pattern_id, pattern.get("family", "unknown")),
        "width_mm": _number(parameters.get("width_mm"), 80.0),
        "depth_mm": _number(parameters.get("depth_mm"), 60.0),
        "height_mm": _number(parameters.get("height_mm"), 40.0),
        "volume_source": visual_evidence.get("source", "pattern_parameters"),
    }


def _surface_deformations(pattern_id: str, parameters: dict[str, Any]) -> list[dict[str, Any]]:
    if pattern_id == "gore_ellipsoid":
        return [
            _deformation("dimple", "top_center", parameters.get("top_dimple_depth_ratio", 0.07), parameters.get("top_dimple_width_ratio", 0.20)),
            _deformation("dimple", "bottom_center", parameters.get("bottom_dimple_depth_ratio", 0.04), parameters.get("bottom_dimple_width_ratio", 0.16)),
            {"type": "shoulder_flatten", "anchor": "upper_body_ring", "amount": round(_number(parameters.get("shoulder_flattening"), 0.075), 4)},
            {"type": "asymmetry_offset", "anchor": "body_profile", "amount": round(_number(parameters.get("asymmetry_ratio"), 0.025), 4)},
        ]
    if pattern_id == "teardrop_panel_shell":
        return [
            {"type": "taper", "anchor": "tip_to_shoulder", "amount": 1.0},
            {"type": "shoulder_round", "anchor": "upper_body_ring", "amount": 0.8},
        ]
    return []


def _deformation(kind: str, anchor: str, depth: Any, width: Any) -> dict[str, Any]:
    return {
        "type": kind,
        "anchor": anchor,
        "depth_ratio": round(_number(depth, 0.05), 4),
        "width_ratio": round(_number(width, 0.18), 4),
    }


def _feature_anchors(pattern_id: str, pattern: dict[str, Any], parameters: dict[str, Any]) -> list[dict[str, Any]]:
    connectors = pattern.get("connectors", [])
    anchors: list[dict[str, Any]] = []
    if pattern_id == "gore_ellipsoid":
        anchors.extend([
            {
                "id": "stem_slot",
                "target": "top_center_patch",
                "from_part": "stem",
                "to_part": "body_gores",
                "connector_type": "slot_insert",
                "required": True,
                "source": "parameter_graph",
            },
            {
                "id": "leaf_layer",
                "target": "stem_side_or_top_layer",
                "from_part": "leaf",
                "to_part": "stem",
                "connector_type": "layer_stack",
                "required": False,
                "source": "parameter_graph",
            },
        ])
    for connector in connectors:
        family = connector.get("family", "")
        if family in {"cap_tab_ring"}:
            anchors.append({
                "id": connector.get("id", ""),
                "target": "cap_ring",
                "from_part": connector.get("from_part", ""),
                "to_part": connector.get("to_part", ""),
                "connector_type": family,
                "required": True,
                "source": "pattern_registry",
            })
    return anchors


def _connector_targets(pattern: dict[str, Any], pattern_id: str, parameters: dict[str, Any]) -> list[dict[str, Any]]:
    targets = []
    count = int(parameters.get("gore_count") or parameters.get("panel_count") or 0)
    for index, connector in enumerate(pattern.get("connectors", []), 1):
        family = str(connector.get("family", connector.get("type", "glue_tab")))
        targets.append({
            "id": connector.get("id", f"connector_{index:03d}"),
            "family": family,
            "from_part": connector.get("from_part", ""),
            "to_part": connector.get("to_part", ""),
            "edge_count": count if family in {"wrap_seam", "cap_tab_ring"} and count else 1,
            "label_prefix": _label_prefix(family),
            "assembly_order": index,
        })
    if pattern_id == "gore_ellipsoid":
        targets.extend([
            {
                "id": "top_cap_virtual_ring",
                "family": "cap_tab_ring",
                "from_part": "top_cap",
                "to_part": "body_gores",
                "edge_count": max(1, count),
                "label_prefix": "T",
                "assembly_order": 98,
                "virtual": True,
            },
            {
                "id": "bottom_cap_virtual_ring",
                "family": "cap_tab_ring",
                "from_part": "bottom_cap",
                "to_part": "body_gores",
                "edge_count": max(1, count),
                "label_prefix": "B",
                "assembly_order": 3,
                "virtual": True,
            },
        ])
    return targets


def _label_prefix(family: str) -> str:
    return {
        "wrap_seam": "W",
        "slot_insert": "S",
        "layer_stack": "L",
        "cap_tab_ring": "C",
        "glue_tab": "G",
    }.get(family, "C")


def _texture_policy(pattern: dict[str, Any]) -> str:
    policies = pattern.get("texture_policy") or []
    if "printed_texture" in policies:
        return "panel_projected_texture"
    if "flat_applique" in policies:
        return "applique_or_palette_fill"
    return "palette_fill"


def _manual_policy(pattern_id: str) -> str:
    if pattern_id in {"gore_ellipsoid", "gore_ball_with_caps", "teardrop_panel_shell"}:
        return "numbered_gore_close_with_caps_and_final_closure"
    if pattern_id == "lidded_box":
        return "numbered_box_fold_glue_close"
    return "numbered_pattern_steps"


def _required_parameter_keys(pattern_id: str) -> list[str]:
    if pattern_id == "gore_ellipsoid":
        return ["gore_count", "width_mm", "depth_mm", "height_mm", "tab_width_mm"]
    if pattern_id == "gore_ball_with_caps":
        return ["gore_count", "diameter_mm", "tab_width_mm"]
    if pattern_id == "teardrop_panel_shell":
        return ["panel_count", "height_mm", "shoulder_radius_mm", "tab_width_mm"]
    if pattern_id == "lidded_box":
        return ["width_mm", "depth_mm", "height_mm", "tab_width_mm"]
    return []


def _parameter_completeness(pattern_id: str, parameters: dict[str, Any]) -> float:
    required = _required_parameter_keys(pattern_id)
    if not required:
        return 1.0 if parameters else 0.5
    present = sum(1 for key in required if key in parameters and parameters.get(key) not in {None, ""})
    return round(present / len(required), 3)


def _round_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    rounded: dict[str, Any] = {}
    for key, value in parameters.items():
        if isinstance(value, float):
            rounded[key] = round(value, 4)
        else:
            rounded[key] = value
    return rounded


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)
