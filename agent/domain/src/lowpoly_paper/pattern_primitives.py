from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .gore_apple import build_gore_apple_body_model
from .registries import primitive_registry


_CONNECTOR_TYPE_BY_FAMILY = {
    "side_glue_strip": "glue_tab",
    "hinge_fold": "glue_tab",
    "tuck_lid": "slot_insert",
    "wrap_seam": "wrap_seam",
    "cap_tab_ring": "glue_tab",
    "slot_insert": "slot_insert",
    "layer_stack": "layer_stack",
    "base_stand": "base_stand",
    "tab_slot_lock": "tab_slot_lock",
}

_SKIPPED_PATTERN_ROLES = {"glue_tabs", "texture", "score_detail"}

_PRIMITIVE_BY_ROLE = {
    "body": "oval_polyhedron",
    "body_gores": "oval_polyhedron",
    "radial_facets": "cone",
    "tray": "box",
    "hinged_lid": "box",
    "cap": "flat_applique",
    "insert": "prism",
    "flat_detail": "leaf_plate",
    "crown": "leaf_plate",
}

_PRIMITIVE_BY_PATTERN_ROLE = {
    "lidded_box": {
        "body": "box",
        "hinged_lid": "box",
    },
    "radial_gem_fan": {
        "radial_facets": "cone",
        "cap": "flat_applique",
    },
    "gore_ball_with_caps": {
        "body_gores": "oval_polyhedron",
        "cap": "flat_applique",
    },
    "gore_ellipsoid": {
        "body": "oval_polyhedron",
        "insert": "prism",
        "flat_detail": "leaf_plate",
    },
    "teardrop_panel_shell": {
        "body": "truncated_cone",
        "crown": "leaf_plate",
    },
}


def recipe_from_pattern_graph(pattern_graph: dict[str, Any]) -> dict[str, Any]:
    """Expose a pattern graph through the same connector contract as recipes.

    This keeps pattern-product tests and the main connector solver on the same
    data path without claiming that pattern templates are image-to-mesh evidence.
    """

    parts = []
    for part in pattern_graph.get("parts", []):
        if _should_skip_part(part):
            continue
        part_id = str(part.get("id", ""))
        role = str(part.get("role", ""))
        primitive = _primitive_for_pattern_part(pattern_graph, part)
        parts.append({
            "id": part_id,
            "label": part_id.replace("_", " ").title(),
            "primitive": primitive,
            "representation": _representation_for_role(role, primitive),
        })

    connectors = []
    live_part_ids = {part["id"] for part in parts}
    for index, connector in enumerate(pattern_graph.get("connectors", []), 1):
        from_part = str(connector.get("from_part", ""))
        to_part = str(connector.get("to_part", ""))
        if from_part not in live_part_ids or to_part not in live_part_ids:
            continue
        family = str(connector.get("family") or connector.get("type") or "glue_tab")
        connectors.append({
            "id": str(connector.get("id", f"pattern_connector_{index:03d}")),
            "type": _CONNECTOR_TYPE_BY_FAMILY.get(family, family),
            "family": family,
            "from_part": from_part,
            "to_part": to_part,
            "order": index,
        })

    return {
        "id": str(pattern_graph.get("pattern_id", "pattern")),
        "display_name": str(pattern_graph.get("display_name", pattern_graph.get("pattern_id", "pattern"))),
        "category": "pattern_baseline",
        "strategy": "pattern_template_closed_loop",
        "parts": parts,
        "connectors": connectors,
        "cut_policy": {"prefer": ["hidden_seam"], "protect": ["front_visible_texture"]},
        "manual_order": [part["id"] for part in parts],
    }


def primitive_graph_from_pattern_graph(pattern_graph: dict[str, Any], reports_dir: Path | None = None) -> dict[str, Any]:
    recipe = recipe_from_pattern_graph(pattern_graph)
    nodes = []
    for index, part in enumerate(recipe["parts"]):
        primitive = part["primitive"]
        params = _params_for_pattern_part(pattern_graph, part, index, len(recipe["parts"]))
        evidence = {
            "kind": "pattern_template_primitive",
            "score": 0.86,
            "segment_id": "",
            "segment_usage": 0,
            "source_is_3d_mesh": False,
            "strong_3d_evidence": False,
            "reason": (
                "primitive is generated from a papercraft pattern template. "
                "This validates manufacturability but is not source image-to-3D evidence."
            ),
        }
        nodes.append({
            "part_id": part["id"],
            "label": part["label"],
            "primitive": primitive,
            "representation": part["representation"],
            "source_segment_id": "",
            "fit_score": 0.86,
            "mesh_evidence": evidence,
            "parameters": params,
        })

    graph = {
        "stage": "primitive_fitting",
        "algorithm": "papercraft-pattern-template-primitive-graph-v1",
        "pattern_id": pattern_graph.get("pattern_id", ""),
        "pattern_family": pattern_graph.get("family", ""),
        "pattern_to_primitive_evidence": {
            "status": "pattern_template_backed",
            "can_claim_pattern_manufacturing_baseline": bool(nodes),
            "can_claim_true_3d_abstraction": False,
            "reason": "Pattern templates prove cut/fold/connector closure, not source mesh abstraction.",
        },
        "mesh_to_abstract_evidence": {
            "status": "pattern_template_not_source_mesh",
            "score": 0.0,
            "primitive_count": len(nodes),
            "strong_3d_part_count": 0,
            "shared_3d_segment_part_count": 0,
            "fallback_or_source2d_part_count": len(nodes),
            "counts_by_kind": {"pattern_template_primitive": len(nodes)},
            "can_claim_true_3d_abstraction": False,
        },
        "nodes": nodes,
    }
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "pattern_primitive_graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return graph


def _should_skip_part(part: dict[str, Any]) -> bool:
    return str(part.get("role", "")) in _SKIPPED_PATTERN_ROLES


def _primitive_for_pattern_part(pattern_graph: dict[str, Any], part: dict[str, Any]) -> str:
    role = str(part.get("role", ""))
    pattern_id = str(pattern_graph.get("pattern_id", ""))
    pattern_match = _PRIMITIVE_BY_PATTERN_ROLE.get(pattern_id, {}).get(role)
    if pattern_match:
        return pattern_match
    if role in _PRIMITIVE_BY_ROLE:
        return _PRIMITIVE_BY_ROLE[role]
    primary = list(pattern_graph.get("parts", []))
    if primary:
        for primitive in pattern_graph.get("primary_primitives", []):
            if primitive in primitive_registry():
                return primitive
    return "box"


def _representation_for_role(role: str, primitive: str) -> str:
    if role in {"cap", "flat_detail", "crown"} or primitive in {"leaf_plate", "flat_applique"}:
        return "2d_insert"
    return "3d_volume"


def _params_for_pattern_part(pattern_graph: dict[str, Any], part: dict[str, Any], index: int, total: int) -> dict[str, Any]:
    primitive = part["primitive"]
    specific = _pattern_specific_params(pattern_graph, part, primitive, index, total)
    if specific:
        return specific

    pattern_params = pattern_graph.get("parameters", {})
    width_mm = float(pattern_params.get("width_mm") or pattern_params.get("diameter_mm") or pattern_params.get("equator_radius_mm", 80) * 2)
    depth_mm = float(pattern_params.get("depth_mm") or width_mm * 0.72)
    height_mm = float(pattern_params.get("height_mm") or pattern_params.get("diameter_mm") or 70)
    scale = 0.01
    width = max(width_mm * scale, 0.08)
    depth = max(depth_mm * scale, 0.05)
    height = max(height_mm * scale, 0.06)
    angle = (index / max(total, 1)) * 6.283185307179586
    center = [round((index - (total - 1) / 2) * width * 0.42, 6), round(0.08 * index, 6), round(height / 2, 6)]
    if index:
        center[0] = round(center[0] + 0.05 * index, 6)
        center[1] = round(center[1] + 0.03 * index, 6)
    params: dict[str, Any] = {
        "center": center,
        "axis": [0.0, 0.0, 1.0],
        "orientation": {"basis": "pattern_template_axis_aligned", "up": [0.0, 0.0, 1.0], "front": [0.0, -1.0, 0.0]},
        "width": round(width, 6),
        "depth": round(depth, 6),
        "height": round(height, 6),
        "radius": round(max(width, depth) / 2, 6),
        "taper": 0.0,
        "attach_point": center,
        "bbox": _bbox(center, width, depth, height),
        "estimated_from": "pattern_template_primitive",
    }
    if primitive == "box":
        params.update({"unfold_template": "box_cross"})
    elif primitive in {"prism", "cylinder"}:
        params.update({"sides": 8, "unfold_template": "side_band_and_caps"})
    elif primitive == "cone":
        params.update({"sides": int(pattern_params.get("facet_count", 8)), "bottom_radius": round(max(width, depth) / 2, 6), "top_radius": 0.0, "unfold_template": "sector_and_base"})
    elif primitive == "truncated_cone":
        params.update({"sides": 8, "bottom_radius": round(max(width, depth) / 2, 6), "top_radius": round(max(width, depth) * 0.18, 6), "taper": 0.64, "unfold_template": "ring_sector_and_caps"})
    elif primitive == "oval_polyhedron":
        params.update({"segments": int(pattern_params.get("gore_count", 8)), "rings": 4, "unfold_template": "faceted_patches"})
    elif primitive == "leaf_plate":
        params.update({"plane": "xz", "thickness": round(max(height * 0.04, 0.01), 6), "unfold_template": "flat_plate_with_center_fold"})
        params["height"] = round(max(height * 0.08, 0.012), 6)
    elif primitive == "flat_applique":
        params.update({"plane": "xy", "sides": 12, "thickness": round(max(height * 0.035, 0.01), 6), "unfold_template": "flat_decal"})
        params["height"] = round(max(height * 0.035, 0.01), 6)
    else:
        params.update({"unfold_template": primitive_registry().get(primitive, {}).get("unfold_strategy", "")})
    params["bbox"] = _bbox(params["center"], params["width"], params["depth"], params["height"])
    return params


def _pattern_specific_params(
    pattern_graph: dict[str, Any],
    part: dict[str, Any],
    primitive: str,
    index: int,
    total: int,
) -> dict[str, Any] | None:
    pattern_id = str(pattern_graph.get("pattern_id", ""))
    part_id = str(part.get("id", ""))
    role = str(part.get("role", "")) or _pattern_part_role(pattern_graph, part_id)
    pattern_params = pattern_graph.get("parameters", {})
    if pattern_id == "gore_ellipsoid":
        return _gore_ellipsoid_params(part_id, role, primitive, pattern_params)
    if pattern_id == "gore_ball_with_caps":
        return _gore_ball_params(part_id, role, primitive, pattern_params)
    if pattern_id == "teardrop_panel_shell":
        return _teardrop_params(part_id, role, primitive, pattern_params)
    if pattern_id == "lidded_box":
        return _box_params(part_id, role, primitive, pattern_params)
    if pattern_id == "radial_gem_fan":
        return _radial_gem_params(part_id, role, primitive, pattern_params)
    return None


def _pattern_part_role(pattern_graph: dict[str, Any], part_id: str) -> str:
    for item in pattern_graph.get("parts", []):
        if item.get("id") == part_id:
            return str(item.get("role", ""))
    return ""


def _gore_ellipsoid_params(part_id: str, role: str, primitive: str, params: dict[str, Any]) -> dict[str, Any]:
    body_model = build_gore_apple_body_model(params)
    width = _mm(params.get("width_mm") or float(params.get("equator_radius_mm", 42)) * 2.0)
    depth = _mm(params.get("depth_mm") or width / 0.01 * 0.82)
    height = _mm(params.get("height_mm") or 90)
    if role == "body":
        body_params = _param(
            primitive,
            [0.0, 0.0, height / 2],
            width,
            depth,
            height,
            segments=int(params.get("gore_count", 8)),
            rings=int(body_model.get("mesh_rings", 6)),
            unfold_template="faceted_patches",
        )
        body_params.update({
            "estimated_from": "deformable_gore_apple_body_model",
            "deformation_model": body_model,
            "feature_anchors": body_model["feature_anchors"],
            "gore_panel_spec": body_model["gore_panel_spec"],
            "manufacturability": body_model["manufacturability"],
        })
        return body_params
    if role == "insert" or part_id == "stem":
        stem_anchor = body_model["feature_anchors"]["stem_anchor"]
        stem_pos = [float(v) for v in stem_anchor["position"]]
        normal = [float(v) for v in stem_anchor["normal"]]
        diameter = max(float(stem_anchor.get("stem_radius", width * 0.04)) * 2.0, 0.045)
        stem_h = max(float(stem_anchor.get("stem_height", height * 0.24)), 0.16)
        insert_depth = float(stem_anchor.get("insert_depth", stem_h * 0.12))
        center = [
            stem_pos[0] + normal[0] * (stem_h / 2.0 - insert_depth),
            stem_pos[1] + normal[1] * (stem_h / 2.0 - insert_depth),
            stem_pos[2] + normal[2] * (stem_h / 2.0 - insert_depth),
        ]
        stem_params = _param(
            primitive,
            center,
            diameter,
            diameter,
            stem_h,
            sides=6,
            unfold_template="side_band_and_caps",
        )
        stem_params.update({
            "axis": [round(v, 6) for v in normal],
            "orientation": {"basis": "feature_anchor", "up": [round(v, 6) for v in normal], "front": [0.0, -1.0, 0.0]},
            "target_anchor": {
                "connector_id": "stem_slot",
                "host_part": "body_gores",
                "kind": "top_dimple_slot_insert",
                "position": stem_anchor["position"],
                "normal": stem_anchor["normal"],
                "confidence": stem_anchor["confidence"],
                "insert_depth": round(insert_depth, 6),
            },
            "estimated_from": "deformable_gore_apple_feature_anchor",
        })
        stem_params["bbox"] = _bbox(stem_params["center"], stem_params["width"], stem_params["depth"], stem_params["height"])
        return stem_params
    if role == "flat_detail" or part_id == "leaf":
        leaf_anchor = body_model["feature_anchors"]["leaf_anchor"]
        leaf_pos = [float(v) for v in leaf_anchor["position"]]
        normal = [float(v) for v in leaf_anchor["normal"]]
        leaf_w = max(width * 0.34, 0.18)
        leaf_l = max(height * 0.22, 0.16)
        thickness = 0.018
        center = [
            leaf_pos[0] + normal[0] * thickness / 2.0,
            leaf_pos[1] + normal[1] * thickness / 2.0,
            leaf_pos[2] + normal[2] * thickness / 2.0,
        ]
        leaf_params = _param(
            primitive,
            center,
            leaf_w,
            leaf_l,
            thickness,
            plane="xz",
            thickness=thickness,
            unfold_template="flat_plate_with_center_fold",
        )
        leaf_params.update({
            "target_anchor": {
                "connector_id": "leaf_layer",
                "host_part": "stem",
                "kind": "stem_side_or_top_layer",
                "position": leaf_anchor["position"],
                "normal": leaf_anchor["normal"],
                "confidence": leaf_anchor["confidence"],
                "source_fidelity": leaf_anchor.get("source_fidelity", False),
            },
            "feature_status": leaf_anchor["status"],
            "estimated_from": "deformable_gore_apple_feature_anchor",
        })
        leaf_params["bbox"] = _bbox(leaf_params["center"], leaf_params["width"], leaf_params["depth"], leaf_params["height"])
        return leaf_params
    return None


def _gore_ball_params(part_id: str, role: str, primitive: str, params: dict[str, Any]) -> dict[str, Any]:
    diameter = _mm(params.get("diameter_mm") or 100)
    if role == "body_gores":
        return _param(
            primitive,
            [0.0, 0.0, diameter / 2],
            diameter,
            diameter,
            diameter,
            segments=int(params.get("gore_count", 6)) * 2,
            rings=4,
            unfold_template="faceted_patches",
        )
    if role == "cap":
        radius = _mm(params.get("cap_radius_mm") or 22)
        z = diameter + 0.012 if "top" in part_id else -0.012
        plane = "xy"
        return _param(
            primitive,
            [0.0, 0.0, z],
            radius * 2.0,
            radius * 2.0,
            0.016,
            plane=plane,
            sides=16,
            thickness=0.016,
            unfold_template="flat_decal",
            representation="cap",
        )
    return None


def _teardrop_params(part_id: str, role: str, primitive: str, params: dict[str, Any]) -> dict[str, Any]:
    shoulder = _mm(params.get("shoulder_radius_mm") or 36)
    height = _mm(params.get("height_mm") or 86)
    top_radius = _mm(params.get("top_radius_mm") or 18)
    if role == "body":
        return _param(
            primitive,
            [0.0, 0.0, height / 2],
            shoulder * 2.0,
            shoulder * 1.72,
            height,
            sides=int(params.get("panel_count", 8)),
            bottom_radius=shoulder,
            top_radius=max(top_radius * 0.18, 0.018),
            taper=0.82,
            unfold_template="ring_sector_and_caps",
        )
    if role == "crown":
        crown_w = top_radius * 2.1
        return _param(
            primitive,
            [0.0, 0.0, height + 0.02],
            crown_w,
            crown_w,
            0.018,
            plane="xy",
            count=1,
            thickness=0.018,
            unfold_template="flat_plate_with_center_fold",
        )
    return None


def _box_params(part_id: str, role: str, primitive: str, params: dict[str, Any]) -> dict[str, Any]:
    width = _mm(params.get("width_mm") or 80)
    depth = _mm(params.get("depth_mm") or 60)
    height = _mm(params.get("height_mm") or 40)
    lid_h = _mm(params.get("lid_height_mm") or 18)
    if role == "body":
        return _param(primitive, [0.0, 0.0, height / 2], width, depth, height, unfold_template="box_cross")
    if role == "hinged_lid":
        return _param(primitive, [0.0, -depth / 2 - lid_h / 2, height + 0.012], width, lid_h, 0.024, unfold_template="box_cross")
    return None


def _radial_gem_params(part_id: str, role: str, primitive: str, params: dict[str, Any]) -> dict[str, Any]:
    radius = _mm(params.get("radius_mm") or 46)
    height = _mm(params.get("height_mm") or 55)
    sides = int(params.get("facet_count") or params.get("cap_sides") or 8)
    if role == "radial_facets":
        return _param(
            primitive,
            [0.0, 0.0, height / 2],
            radius * 2.0,
            radius * 2.0,
            height,
            sides=sides,
            bottom_radius=radius,
            top_radius=max(radius * 0.08, 0.018),
            unfold_template="sector_and_base",
        )
    if role == "cap":
        cap_radius = radius * 0.55
        return _param(
            primitive,
            [0.0, 0.0, height + 0.012],
            cap_radius * 2.0,
            cap_radius * 2.0,
            0.018,
            plane="xy",
            sides=sides,
            thickness=0.018,
            unfold_template="flat_decal",
            representation="cap",
        )
    return None


def _param(
    primitive: str,
    center: list[float],
    width: float,
    depth: float,
    height: float,
    **extra: Any,
) -> dict[str, Any]:
    width = round(max(float(width), 0.012), 6)
    depth = round(max(float(depth), 0.012), 6)
    height = round(max(float(height), 0.008), 6)
    center = [round(float(v), 6) for v in center]
    params: dict[str, Any] = {
        "center": center,
        "axis": [0.0, 0.0, 1.0],
        "orientation": {"basis": "pattern_template_axis_aligned", "up": [0.0, 0.0, 1.0], "front": [0.0, -1.0, 0.0]},
        "width": width,
        "depth": depth,
        "height": height,
        "radius": round(max(width, depth) / 2, 6),
        "taper": float(extra.pop("taper", 0.0)),
        "attach_point": center,
        "estimated_from": "pattern_template_primitive",
    }
    params.update(extra)
    if primitive in {"prism", "cylinder"}:
        params.setdefault("sides", 8)
        params.setdefault("unfold_template", "side_band_and_caps")
    elif primitive == "cone":
        params.setdefault("sides", 8)
        params.setdefault("bottom_radius", round(max(width, depth) / 2, 6))
        params.setdefault("top_radius", 0.0)
        params.setdefault("unfold_template", "sector_and_base")
    elif primitive == "truncated_cone":
        params.setdefault("sides", 8)
        params.setdefault("bottom_radius", round(max(width, depth) / 2, 6))
        params.setdefault("top_radius", round(max(width, depth) * 0.2, 6))
        params.setdefault("unfold_template", "ring_sector_and_caps")
    elif primitive == "oval_polyhedron":
        params.setdefault("segments", 8)
        params.setdefault("rings", 4)
        params.setdefault("unfold_template", "faceted_patches")
    elif primitive == "leaf_plate":
        params.setdefault("plane", "xy")
        params.setdefault("thickness", height)
        params.setdefault("unfold_template", "flat_plate_with_center_fold")
    elif primitive == "flat_applique":
        params.setdefault("plane", "xy")
        params.setdefault("sides", 12)
        params.setdefault("thickness", height)
        params.setdefault("unfold_template", "flat_decal")
    elif primitive == "box":
        params.setdefault("unfold_template", "box_cross")
    params["bbox"] = _bbox(center, width, depth, height)
    return params


def _mm(value: Any) -> float:
    return max(float(value) * 0.01, 0.01)


def _bbox(center: list[float], width: float, depth: float, height: float) -> dict[str, list[float]]:
    dims = [float(width), float(depth), float(height)]
    return {
        "min": [round(float(center[i]) - dims[i] / 2, 6) for i in range(3)],
        "max": [round(float(center[i]) + dims[i] / 2, 6) for i in range(3)],
        "center": [round(float(v), 6) for v in center],
        "dimensions": [round(v, 6) for v in dims],
    }
