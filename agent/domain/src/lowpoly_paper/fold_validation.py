from __future__ import annotations

import math
from typing import Any


def build_gore_fold_map(gore_body: dict[str, Any]) -> dict[str, Any]:
    profiles = list(gore_body.get("gore_panel_spec", {}).get("profiles", []))
    panel_count = len(profiles)
    panels = []
    for index, profile in enumerate(profiles, 1):
        rows = list(profile.get("rows", []))
        panels.append({
            "panel_id": profile.get("panel_id", f"G{index:02d}"),
            "source_profile": f"gore_panel_spec.profiles[{index - 1}]",
            "fold_line": {
                "id": f"G{index:02d}.center_score",
                "kind": "pre_curve_score",
                "length_mm": _number(profile.get("centerline_length_mm")),
            },
            "edges_2d": {
                "left": _edge(f"G{index:02d}.left", "side_seam", profile.get("left_edge_length_mm")),
                "right": _edge(f"G{index:02d}.right", "side_seam", profile.get("right_edge_length_mm")),
                "top_tip": _tip_edge(f"G{index:02d}.top_tip", rows[-1] if rows else {}),
                "bottom_tip": _tip_edge(f"G{index:02d}.bottom_tip", rows[0] if rows else {}),
            },
            "target_3d": {
                "left_edge": f"surface(u{index - 1}, v=0..1)",
                "right_edge": f"surface(u{index}, v=0..1)",
                "top_tip": "top_dimple_anchor",
                "bottom_tip": "bottom_dimple_anchor",
            },
        })
    return {
        "schema_version": "v1",
        "stage": "fold_map",
        "algorithm": "gore-panel-fold-map-v1",
        "pattern_family": "gore_panel_shell",
        "source_body_model": "gore_body_model.json",
        "panel_count": panel_count,
        "units": "mm",
        "panels": panels,
        "feature_slots": _feature_slots(gore_body),
        "assembly_primitives": [
            "panel_side_seams",
            "top_tip_closure",
            "bottom_tip_closure",
            "stem_slot_insert",
            "leaf_layer_stack",
        ],
        "qa": {
            "ok": panel_count >= 6 and all(item["edges_2d"]["left"]["length_mm"] > 0 for item in panels),
            "panel_count": panel_count,
            "edge_count": panel_count * 4,
        },
    }


def build_gore_edge_mate_map(gore_body: dict[str, Any], fold_map: dict[str, Any] | None = None) -> dict[str, Any]:
    fold_map = fold_map or build_gore_fold_map(gore_body)
    panels = fold_map.get("panels", [])
    panel_count = len(panels)
    side_seams = []
    top_closure = []
    bottom_closure = []
    for index, panel in enumerate(panels, 1):
        next_index = 1 if index == panel_count else index + 1
        current = panel["edges_2d"]["right"]
        mate = panels[next_index - 1]["edges_2d"]["left"]
        label = f"W{index:02d}"
        side_seams.append({
            "label": label,
            "from_edge": current["id"],
            "to_edge": mate["id"],
            "connector": "glue_tab",
            "length_mm": current["length_mm"],
            "mate_length_mm": mate["length_mm"],
            "length_delta_mm": round(abs(current["length_mm"] - mate["length_mm"]), 3),
            "assembly_order": index,
            "final_closure": index == panel_count,
        })
        top_closure.append({
            "label": f"T{index:02d}",
            "from_edge": panel["edges_2d"]["top_tip"]["id"],
            "to_node": "top_dimple_anchor",
            "connector": "tip_converge_or_cap_cover",
            "assembly_order": panel_count + index,
        })
        bottom_closure.append({
            "label": f"B{index:02d}",
            "from_edge": panel["edges_2d"]["bottom_tip"]["id"],
            "to_node": "bottom_dimple_anchor",
            "connector": "tip_converge_or_cap_cover",
            "assembly_order": panel_count * 2 + index,
        })
    feature_connectors = [
        {
            "label": "S01",
            "from_edge": "stem.insert_tab",
            "to_slot": "stem_slot",
            "connector": "slot_insert",
            "assembly_order": panel_count * 3 + 1,
        },
        {
            "label": "L01",
            "from_edge": "leaf.applique_edge",
            "to_surface": "stem_or_top_patch",
            "connector": "layer_stack",
            "assembly_order": panel_count * 3 + 2,
            "optional": True,
        },
    ]
    all_mates = side_seams + top_closure + bottom_closure + feature_connectors
    issues = []
    if len(side_seams) != panel_count:
        issues.append("side_seam_count_mismatch")
    if not any(edge.get("final_closure") for edge in side_seams):
        issues.append("final_closure_seam_missing")
    if not top_closure:
        issues.append("top_closure_missing")
    if not bottom_closure:
        issues.append("bottom_closure_missing")
    return {
        "schema_version": "v1",
        "stage": "edge_mate_map",
        "algorithm": "gore-panel-edge-mate-map-v1",
        "source_fold_map": "fold_map.json",
        "side_seams": side_seams,
        "top_closure": top_closure,
        "bottom_closure": bottom_closure,
        "feature_connectors": feature_connectors,
        "mate_count": len(all_mates),
        "qa": {
            "ok": not issues,
            "issues": issues,
            "side_seam_count": len(side_seams),
            "top_closure_count": len(top_closure),
            "bottom_closure_count": len(bottom_closure),
            "feature_connector_count": len(feature_connectors),
        },
    }


def validate_gore_reverse_assembly(
    gore_body: dict[str, Any],
    fold_map: dict[str, Any] | None = None,
    edge_mate_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fold_map = fold_map or build_gore_fold_map(gore_body)
    edge_mate_map = edge_mate_map or build_gore_edge_mate_map(gore_body, fold_map)
    manufacturability = gore_body.get("manufacturability", {})
    side_seams = edge_mate_map.get("side_seams", [])
    tolerance = float(manufacturability.get("limits", {}).get("panel_edge_length_match_error_mm", 1.5) or 1.5)
    max_delta = max((float(item.get("length_delta_mm", 0.0)) for item in side_seams), default=999.0)
    top_spread = _closure_spread_mm(gore_body, "top")
    bottom_spread = _closure_spread_mm(gore_body, "bottom")
    required_steps = _reverse_manual_steps(edge_mate_map)
    issues: list[str] = []
    warnings: list[str] = []
    if not fold_map.get("qa", {}).get("ok"):
        issues.append("fold_map_not_ok")
    if not edge_mate_map.get("qa", {}).get("ok"):
        issues.append("edge_mate_map_not_ok")
    if not bool(manufacturability.get("can_unfold_as_gore_panels")):
        issues.append("manufacturability_gate_failed")
    if max_delta > tolerance:
        issues.append("side_seam_length_mismatch")
    if top_spread > 0.8:
        issues.append("top_tip_closure_spread_too_large")
    if bottom_spread > 0.8:
        issues.append("bottom_tip_closure_spread_too_large")
    if not any(item.get("final_closure") for item in side_seams):
        issues.append("final_closure_not_defined")
    if not _has_feature(edge_mate_map, "slot_insert"):
        issues.append("stem_slot_insert_missing")
    if not _has_feature(edge_mate_map, "layer_stack"):
        warnings.append("leaf_layer_stack_missing_or_optional")
    anchors = gore_body.get("feature_anchors", {})
    leaf = anchors.get("leaf_anchor", {})
    if leaf and not bool(leaf.get("source_fidelity")):
        warnings.append("leaf_anchor_is_pattern_prior_not_source_confirmed")

    dead_end_risks = _dead_end_risks(edge_mate_map)
    issues.extend(dead_end_risks)
    can_reverse_assemble = not issues
    return {
        "schema_version": "v1",
        "stage": "reverse_assembly_qa",
        "algorithm": "gore-2d-to-3d-reverse-assembly-validator-v1",
        "source_fold_map": "fold_map.json",
        "source_edge_mate_map": "edge_mate_map.json",
        "checks": {
            "panel_edge_to_3d_edge_mapping": bool(fold_map.get("qa", {}).get("ok")),
            "side_seam_mates": bool(edge_mate_map.get("qa", {}).get("side_seam_count") == fold_map.get("panel_count")),
            "top_closure": top_spread <= 0.8,
            "bottom_closure": bottom_spread <= 0.8,
            "stem_slot_insert": _has_feature(edge_mate_map, "slot_insert"),
            "leaf_layer_stack": _has_feature(edge_mate_map, "layer_stack"),
            "final_closure_accessible": any(item.get("final_closure") for item in side_seams),
            "dead_end_free": not dead_end_risks,
        },
        "metrics": {
            "panel_count": fold_map.get("panel_count", 0),
            "side_seam_count": len(side_seams),
            "max_side_seam_length_delta_mm": round(max_delta, 3),
            "side_seam_length_tolerance_mm": round(tolerance, 3),
            "top_tip_spread_mm": round(top_spread, 3),
            "bottom_tip_spread_mm": round(bottom_spread, 3),
            "mate_count": edge_mate_map.get("mate_count", 0),
            "manual_step_count": len(required_steps),
        },
        "manual_steps": required_steps,
        "folded_state": {
            "reconstruction": "edge_mate_map_reconstructs_closed_gore_shell_topology",
            "body_shell_closed": can_reverse_assemble,
            "feature_parts_attached": _has_feature(edge_mate_map, "slot_insert"),
            "not_a_physics_simulation": True,
        },
        "qa": {
            "ok": can_reverse_assemble,
            "can_claim_hand_buildable": can_reverse_assemble,
            "issues": issues,
            "warnings": warnings,
        },
    }


def _edge(edge_id: str, kind: str, length: Any) -> dict[str, Any]:
    return {
        "id": edge_id,
        "kind": kind,
        "length_mm": round(_number(length), 3),
        "target_3d_edge": edge_id.replace(".", "_3d."),
    }


def _tip_edge(edge_id: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": edge_id,
        "kind": "tip_closure",
        "length_mm": round(_number(row.get("half_width_left_mm")) + _number(row.get("half_width_right_mm")), 3),
        "surface_point": row.get("surface_point", []),
    }


def _feature_slots(gore_body: dict[str, Any]) -> list[dict[str, Any]]:
    anchors = gore_body.get("feature_anchors", {})
    stem = anchors.get("stem_anchor", {})
    leaf = anchors.get("leaf_anchor", {})
    return [
        {
            "slot_id": "stem_slot",
            "connector": "slot_insert",
            "anchor": "feature_anchors.stem_anchor",
            "position": stem.get("position", []),
            "normal": stem.get("normal", []),
            "insert_depth": stem.get("insert_depth", 0.0),
            "confidence": stem.get("confidence", 0.0),
        },
        {
            "slot_id": "leaf_layer",
            "connector": "layer_stack",
            "anchor": "feature_anchors.leaf_anchor",
            "position": leaf.get("position", []),
            "normal": leaf.get("normal", []),
            "confidence": leaf.get("confidence", 0.0),
            "optional": True,
        },
    ]


def _reverse_manual_steps(edge_mate_map: dict[str, Any]) -> list[dict[str, Any]]:
    side_labels = [item["label"] for item in edge_mate_map.get("side_seams", [])]
    top_labels = [item["label"] for item in edge_mate_map.get("top_closure", [])]
    bottom_labels = [item["label"] for item in edge_mate_map.get("bottom_closure", [])]
    feature_labels = [item["label"] for item in edge_mate_map.get("feature_connectors", [])]
    return [
        {"step": 1, "action": "cut_panels", "labels": side_labels + top_labels + bottom_labels, "view": "2d_layout"},
        {"step": 2, "action": "pre_curve_gore_panels", "labels": [label.replace("W", "G") for label in side_labels], "view": "panel_side"},
        {"step": 3, "action": "glue_side_seams_leave_final_accessible", "labels": side_labels[:-1], "view": "inside_shell"},
        {"step": 4, "action": "close_top_and_bottom_tips_or_caps", "labels": top_labels + bottom_labels, "view": "top_bottom"},
        {"step": 5, "action": "close_final_side_seam", "labels": side_labels[-1:], "view": "final_closure"},
        {"step": 6, "action": "insert_stem_and_attach_leaf", "labels": feature_labels, "view": "anchor_debug"},
    ]


def _dead_end_risks(edge_mate_map: dict[str, Any]) -> list[str]:
    side_seams = edge_mate_map.get("side_seams", [])
    if not side_seams:
        return ["no_side_seams_for_access_order"]
    final = [item for item in side_seams if item.get("final_closure")]
    if len(final) != 1:
        return ["ambiguous_final_closure_seam"]
    if int(final[0].get("assembly_order", -1)) < len(side_seams):
        return ["final_closure_order_blocks_access"]
    return []


def _closure_spread_mm(gore_body: dict[str, Any], which: str) -> float:
    profiles = gore_body.get("gore_panel_spec", {}).get("profiles", [])
    points = []
    for profile in profiles:
        rows = profile.get("rows", [])
        if not rows:
            continue
        row = rows[-1] if which == "top" else rows[0]
        point = row.get("surface_point")
        if isinstance(point, list) and len(point) == 3:
            points.append(point)
    if len(points) < 2:
        return 999.0
    unit = float(gore_body.get("units_per_mm", 0.01) or 0.01)
    max_dist = 0.0
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            dist = math.sqrt(sum((float(a[j]) - float(b[j])) ** 2 for j in range(3))) / unit
            max_dist = max(max_dist, dist)
    return max_dist


def _has_feature(edge_mate_map: dict[str, Any], connector: str) -> bool:
    return any(item.get("connector") == connector for item in edge_mate_map.get("feature_connectors", []))


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
