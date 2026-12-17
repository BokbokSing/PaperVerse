from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


Vec3 = tuple[float, float, float]

_AXIS_NAMES = ("x", "y", "z")
_SURFACE_NAMES = {
    (0, -1): "left",
    (0, 1): "right",
    (1, -1): "front",
    (1, 1): "back",
    (2, -1): "bottom",
    (2, 1): "top",
}
_CLOSURE_CONNECTORS = {"wrap_seam"}
_PLATE_PRIMITIVES = {"leaf_plate", "flat_applique"}
_SURFACE_REPRESENTATIONS = {"2d_insert", "2d_applique", "surface_texture", "cap"}


def apply_assembly_constraints(
    recipe: dict[str, Any] | None,
    primitive_graph: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    """Convert connector intent into generic primitive placement constraints.

    `primitive_graph.json` remains the raw fitting result. This function writes
    `primitive_graph_assembled.json` and returns the assembled graph used by
    AbstractMesh, ConnectorPlan, and CutPlan.
    """

    reports_dir.mkdir(parents=True, exist_ok=True)
    graph = copy.deepcopy(primitive_graph)
    nodes = {node.get("part_id"): node for node in graph.get("nodes", []) if node.get("part_id")}
    constraints: list[dict[str, Any]] = []
    issues: list[str] = []

    connectors = sorted((recipe or {}).get("connectors", []), key=lambda item: int(item.get("order", 0) or 0))
    relation_context = _host_relation_context(connectors, nodes)
    for connector in connectors:
        result = _apply_connector(connector, nodes, relation_context)
        constraints.append(result)
        if result["status"] not in {"satisfied", "self_closure", "closure_only"}:
            issues.append(f"{result['id']}:{result['status']}")

    satisfied = sum(1 for item in constraints if item["status"] == "satisfied")
    geometric = [item for item in constraints if item["status"] not in {"self_closure", "closure_only"}]
    report = {
        "stage": "primitive_assembly",
        "algorithm": "semantic-connector-port-solver-v1",
        "recipe_id": (recipe or {}).get("id", "unknown"),
        "source_graph": "reports/primitive_graph.json",
        "assembled_graph": "reports/primitive_graph_assembled.json",
        "constraints": constraints,
        "summary": {
            "connector_count": len(connectors),
            "geometric_constraints": len(geometric),
            "satisfied_constraints": satisfied,
            "max_gap_after": round(max((float(item.get("gap_after", 0.0)) for item in geometric), default=0.0), 6),
            "status": "succeeded" if not issues else "needs_review",
        },
        "issues": issues,
        "note": (
            "This is a generic assembly constraint pass. It uses connector type, primitive dimensions, "
            "representation, current fitted offsets, and semantic role hints; it does not key on a single benchmark object."
        ),
    }
    graph["assembly"] = {
        "algorithm": report["algorithm"],
        "source_graph": report["source_graph"],
        "constraint_report": "reports/primitive_assembly_report.json",
        "status": report["summary"]["status"],
    }
    (reports_dir / "primitive_graph_assembled.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "primitive_assembly_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return graph


def _apply_connector(
    connector: dict[str, Any],
    nodes: dict[str, dict[str, Any]],
    relation_context: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    connector_id = connector.get("id", "connector")
    connector_type = connector.get("type", "glue_tab")
    from_part = connector.get("from_part", "")
    to_part = connector.get("to_part", "")
    result = {
        "id": connector_id,
        "type": connector_type,
        "from_part": from_part,
        "to_part": to_part,
        "status": "planned",
    }
    if from_part == to_part:
        result.update({"status": "self_closure", "placement": "no_child_host_motion"})
        _record_self_constraint(nodes.get(from_part), connector_id, connector_type)
        return result
    if connector_type in _CLOSURE_CONNECTORS:
        result.update({"status": "closure_only", "placement": "seam_closure_no_part_motion"})
        return result

    child = nodes.get(from_part)
    host = nodes.get(to_part)
    if not child or not host:
        result.update({"status": "missing_primitive", "missing": [part for part, node in ((from_part, child), (to_part, host)) if not node]})
        return result

    child_params = child.setdefault("parameters", {})
    host_params = host.setdefault("parameters", {})
    surface = _select_host_surface(connector_type, child, host, relation_context.get(to_part, {}))
    axis, sign = surface["axis"], surface["sign"]
    _orient_child_for_surface(connector_type, child, axis, sign)

    host_center = _center(host_params)
    child_center_before = _center(child_params)
    host_extents = _extents(host)
    child_extents = _extents(child)
    feature_anchor = _target_anchor(child_params, connector_id)
    if feature_anchor:
        target_center = _target_child_center_from_anchor(feature_anchor, child_extents)
    else:
        target_center = _target_child_center(connector_type, child, host, axis, sign)
    gap_before = _axis_gap(child_center_before, host_center, child_extents, host_extents, axis, sign)
    gap_after = 0.0 if feature_anchor else _axis_gap(target_center, host_center, child_extents, host_extents, axis, sign)
    tangent_shift = _tangent_shift(child_center_before, target_center, axis)

    _update_child_geometry(child, target_center)
    host_attach = _anchor_position(feature_anchor) if feature_anchor else _surface_point(host_params, host_extents, axis, sign)
    child_attach = _anchor_child_attach(feature_anchor, target_center, child_extents) if feature_anchor else _surface_point(child_params, child_extents, axis, -sign)
    child_params["attach_point"] = _round_vec(child_attach)
    child_params.setdefault("assembly_constraints", {})[connector_id] = {
        "connector_type": connector_type,
        "host_part": to_part,
        "surface": surface["name"],
        "normal": _anchor_normal(feature_anchor) if feature_anchor else _normal(axis, sign),
        "host_attach_point": _round_vec(host_attach),
        "child_attach_point": _round_vec(child_attach),
        "gap_before": round(gap_before, 6),
        "gap_after": round(gap_after, 6),
        "tangent_shift": round(tangent_shift, 6),
        "status": "satisfied" if gap_after <= 1e-5 else "needs_review",
        "target_anchor": _anchor_report(feature_anchor),
    }
    host_params.setdefault("connector_ports", {})[connector_id] = {
        "surface": surface["name"],
        "normal": _anchor_normal(feature_anchor) if feature_anchor else _normal(axis, sign),
        "attach_point": _round_vec(host_attach),
        "target_anchor": _anchor_report(feature_anchor),
    }

    result.update({
        "status": child_params["assembly_constraints"][connector_id]["status"],
        "placement": _placement_kind(connector_type),
        "surface": surface["name"],
        "normal": _anchor_normal(feature_anchor) if feature_anchor else _normal(axis, sign),
        "gap_before": round(gap_before, 6),
        "gap_after": round(gap_after, 6),
        "tangent_shift": round(tangent_shift, 6),
        "host_attach_point": _round_vec(host_attach),
        "child_attach_point": _round_vec(child_attach),
        "child_center_before": _round_vec(child_center_before),
        "child_center_after": _round_vec(target_center),
        "target_anchor": _anchor_report(feature_anchor),
    })
    return result


def _record_self_constraint(node: dict[str, Any] | None, connector_id: str, connector_type: str) -> None:
    if not node:
        return
    params = node.setdefault("parameters", {})
    params.setdefault("assembly_constraints", {})[connector_id] = {
        "connector_type": connector_type,
        "placement": "self_closure",
        "status": "self_closure",
    }


def _host_relation_context(connectors: list[dict[str, Any]], nodes: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    context: dict[str, dict[str, Any]] = {}
    for connector in connectors:
        from_part = connector.get("from_part", "")
        to_part = connector.get("to_part", "")
        if not from_part or from_part == to_part or connector.get("type") in _CLOSURE_CONNECTORS:
            continue
        child = nodes.get(from_part)
        host = nodes.get(to_part)
        if not child or not host:
            continue
        role = _part_role(child)
        host_context = context.setdefault(to_part, {})
        if role == "anterior" and "anterior_surface" not in host_context:
            surface = _vector_surface(child, host, prefer_horizontal=True) or _surface(1, -1)
            host_context["anterior_surface"] = surface
            context.setdefault(from_part, {}).setdefault("anterior_surface", surface)
    for host_context in context.values():
        if "anterior_surface" in host_context:
            host_context["posterior_surface"] = _opposite_surface(host_context["anterior_surface"])
    return context


def _select_host_surface(
    connector_type: str,
    child: dict[str, Any],
    host: dict[str, Any],
    host_context: dict[str, Any],
) -> dict[str, Any]:
    if connector_type == "base_stand":
        return _surface(2, -1)
    role = _part_role(child)
    if role == "anterior" and connector_type in {"glue_tab", "slot_insert", "layer_stack"}:
        return host_context.get("anterior_surface") or _vector_surface(child, host, prefer_horizontal=True) or _surface(1, -1)
    if role == "posterior" and connector_type in {"glue_tab", "slot_insert"}:
        return host_context.get("posterior_surface") or _vector_surface(child, host, prefer_horizontal=True) or _surface(1, 1)
    role_surface = _semantic_role_surface(connector_type, child)
    vector_surface = _vector_surface(child, host)
    if connector_type in {"layer_stack", "tab_slot_lock"}:
        return role_surface or _surface(1, -1)
    if connector_type == "slot_insert":
        return role_surface or vector_surface or _surface(2, 1)
    if connector_type == "glue_tab":
        return _cap_surface(child) or vector_surface or role_surface or _surface(1, -1)
    return vector_surface or role_surface or _surface(1, -1)


def _part_role(child: dict[str, Any]) -> str:
    part_id = str(child.get("part_id", "")).lower()
    if any(token in part_id for token in ("head", "face", "beak", "mouth", "eye")):
        return "anterior"
    if "tail" in part_id:
        return "posterior"
    return ""


def _semantic_role_surface(connector_type: str, child: dict[str, Any]) -> dict[str, Any] | None:
    part_id = str(child.get("part_id", "")).lower()
    primitive = str(child.get("primitive", "")).lower()
    representation = str(child.get("representation", "")).lower()
    if any(token in part_id for token in ("left", "left_arm")):
        return _surface(0, -1)
    if any(token in part_id for token in ("right", "right_arm")):
        return _surface(0, 1)
    if any(token in part_id for token in ("bottom", "base", "feet")):
        return _surface(2, -1)
    if any(token in part_id for token in ("top", "soil")):
        return _surface(2, 1)
    if connector_type == "layer_stack" or representation in {"2d_applique", "surface_texture"}:
        return _surface(1, -1)
    if any(token in part_id for token in ("eye", "beak", "face", "mouth", "handle", "bow", "ribbon", "ridge")):
        return _surface(1, -1)
    if connector_type == "slot_insert" and any(token in part_id for token in ("stem", "leaf", "leaves", "ear", "petal", "center", "shade", "pole")):
        return _surface(2, 1)
    if primitive in _PLATE_PRIMITIVES and representation in _SURFACE_REPRESENTATIONS:
        return _surface(1, -1)
    return None


def _cap_surface(child: dict[str, Any]) -> dict[str, Any] | None:
    part_id = str(child.get("part_id", "")).lower()
    representation = str(child.get("representation", "")).lower()
    if representation != "cap":
        return None
    if any(token in part_id for token in ("bottom", "base")):
        return _surface(2, -1)
    return _surface(2, 1)


def _vector_surface(child: dict[str, Any], host: dict[str, Any], *, prefer_horizontal: bool = False) -> dict[str, Any] | None:
    child_center = _center(child.get("parameters", {}))
    host_center = _center(host.get("parameters", {}))
    host_extents = _extents(host)
    scores = []
    axes = range(2) if prefer_horizontal else range(3)
    for axis in axes:
        score = abs(child_center[axis] - host_center[axis]) / max(host_extents[axis], 1e-6)
        scores.append((score, axis))
    score, axis = max(scores)
    if score < 0.08:
        return None
    sign = 1 if child_center[axis] >= host_center[axis] else -1
    return _surface(axis, sign)


def _opposite_surface(surface: dict[str, Any]) -> dict[str, Any]:
    return _surface(int(surface["axis"]), -int(surface["sign"]))


def _target_child_center(connector_type: str, child: dict[str, Any], host: dict[str, Any], axis: int, sign: int) -> Vec3:
    child_params = child.get("parameters", {})
    host_params = host.get("parameters", {})
    host_center = _center(host_params)
    child_center = _center(child_params)
    host_extents = _extents(host)
    child_extents = _extents(child)
    target = list(child_center)
    target[axis] = host_center[axis] + sign * (host_extents[axis] / 2 + child_extents[axis] / 2)
    for tangent_axis in range(3):
        if tangent_axis == axis:
            continue
        limit = max(host_extents[tangent_axis] * _tangent_limit(connector_type), child_extents[tangent_axis] * 0.35)
        target[tangent_axis] = host_center[tangent_axis] + _clamp(child_center[tangent_axis] - host_center[tangent_axis], -limit, limit)
    return float(target[0]), float(target[1]), float(target[2])


def _target_anchor(child_params: dict[str, Any], connector_id: str) -> dict[str, Any] | None:
    anchor = child_params.get("target_anchor")
    if isinstance(anchor, dict) and anchor.get("position"):
        if not anchor.get("connector_id") or anchor.get("connector_id") == connector_id:
            return anchor
    anchors = child_params.get("target_anchors")
    if isinstance(anchors, dict):
        item = anchors.get(connector_id)
        if isinstance(item, dict) and item.get("position"):
            return item
    return None


def _target_child_center_from_anchor(anchor: dict[str, Any], child_extents: Vec3) -> Vec3:
    position = _anchor_position(anchor)
    normal = _anchor_normal_vec(anchor)
    dominant_axis = max(range(3), key=lambda index: abs(normal[index]))
    offset = child_extents[dominant_axis] / 2.0
    insert_depth = float(anchor.get("insert_depth", 0.0) or 0.0)
    offset = max(0.0, offset - insert_depth)
    return (
        position[0] + normal[0] * offset,
        position[1] + normal[1] * offset,
        position[2] + normal[2] * offset,
    )


def _anchor_position(anchor: dict[str, Any] | None) -> Vec3:
    if not anchor:
        return (0.0, 0.0, 0.0)
    values = anchor.get("position", [0.0, 0.0, 0.0])
    return float(values[0]), float(values[1]), float(values[2])


def _anchor_child_attach(anchor: dict[str, Any] | None, target_center: Vec3, child_extents: Vec3) -> Vec3:
    if not anchor:
        return target_center
    normal = _anchor_normal_vec(anchor)
    dominant_axis = max(range(3), key=lambda index: abs(normal[index]))
    offset = child_extents[dominant_axis] / 2.0
    return (
        target_center[0] - normal[0] * offset,
        target_center[1] - normal[1] * offset,
        target_center[2] - normal[2] * offset,
    )


def _anchor_normal(anchor: dict[str, Any] | None) -> list[float]:
    return _round_vec(_anchor_normal_vec(anchor))


def _anchor_normal_vec(anchor: dict[str, Any] | None) -> Vec3:
    if not anchor:
        return (0.0, 0.0, 1.0)
    raw = anchor.get("normal", [0.0, 0.0, 1.0])
    vec = (float(raw[0]), float(raw[1]), float(raw[2]))
    length = sum(item * item for item in vec) ** 0.5
    if length <= 1e-9:
        return (0.0, 0.0, 1.0)
    return vec[0] / length, vec[1] / length, vec[2] / length


def _anchor_report(anchor: dict[str, Any] | None) -> dict[str, Any]:
    if not anchor:
        return {}
    return {
        "connector_id": anchor.get("connector_id", ""),
        "kind": anchor.get("kind", "feature_anchor"),
        "position": _round_vec(_anchor_position(anchor)),
        "normal": _anchor_normal(anchor),
        "confidence": anchor.get("confidence"),
        "source_fidelity": anchor.get("source_fidelity"),
    }


def _tangent_limit(connector_type: str) -> float:
    if connector_type == "layer_stack":
        return 0.42
    if connector_type == "slot_insert":
        return 0.48
    return 0.55


def _orient_child_for_surface(connector_type: str, child: dict[str, Any], axis: int, sign: int) -> None:
    params = child.setdefault("parameters", {})
    primitive = str(child.get("primitive", ""))
    representation = str(child.get("representation", ""))
    if primitive not in _PLATE_PRIMITIVES and representation not in _SURFACE_REPRESENTATIONS:
        return
    if connector_type == "slot_insert":
        if axis == 0:
            params["plane"] = "yz"
        else:
            params["plane"] = "xz"
    else:
        params["plane"] = {0: "yz", 1: "xz", 2: "xy"}[axis]
    params["mounted_normal"] = _normal(axis, sign)


def _update_child_geometry(child: dict[str, Any], center: Vec3) -> None:
    params = child.setdefault("parameters", {})
    params["center"] = _round_vec(center)
    params["bbox"] = _bbox_from_center_extents(center, _extents(child))


def _axis_gap(child_center: Vec3, host_center: Vec3, child_extents: Vec3, host_extents: Vec3, axis: int, sign: int) -> float:
    signed_offset = sign * (child_center[axis] - host_center[axis])
    required = host_extents[axis] / 2 + child_extents[axis] / 2
    return abs(signed_offset - required)


def _tangent_shift(before: Vec3, after: Vec3, axis: int) -> float:
    return sum((after[i] - before[i]) ** 2 for i in range(3) if i != axis) ** 0.5


def _surface_point(params: dict[str, Any], extents: Vec3, axis: int, sign: int) -> Vec3:
    center = list(_center(params))
    center[axis] = center[axis] + sign * extents[axis] / 2
    return float(center[0]), float(center[1]), float(center[2])


def _extents(node: dict[str, Any]) -> Vec3:
    params = node.get("parameters", {})
    width = _positive(params.get("width", 1.0))
    depth = _positive(params.get("depth", width))
    height = _positive(params.get("height", width))
    primitive = str(node.get("primitive", ""))
    plane = str(params.get("plane", "xy"))
    if primitive in _PLATE_PRIMITIVES or str(node.get("representation", "")) in _SURFACE_REPRESENTATIONS:
        if plane == "xz":
            return width, height, depth
        if plane == "yz":
            return height, width, depth
        return width, depth, height
    return width, depth, height


def _center(params: dict[str, Any]) -> Vec3:
    values = params.get("center", [0.0, 0.0, 0.0])
    data = list(values)
    return float(data[0]), float(data[1]), float(data[2])


def _bbox_from_center_extents(center: Vec3, extents: Vec3) -> dict[str, list[float]]:
    lo = [center[i] - extents[i] / 2 for i in range(3)]
    hi = [center[i] + extents[i] / 2 for i in range(3)]
    return {
        "min": _round_vec(lo),
        "max": _round_vec(hi),
        "center": _round_vec(center),
        "dimensions": _round_vec(extents),
    }


def _surface(axis: int, sign: int) -> dict[str, Any]:
    sign = 1 if sign >= 0 else -1
    return {"axis": axis, "axis_name": _AXIS_NAMES[axis], "sign": sign, "name": _SURFACE_NAMES[(axis, sign)]}


def _normal(axis: int, sign: int) -> list[float]:
    normal = [0.0, 0.0, 0.0]
    normal[axis] = float(1 if sign >= 0 else -1)
    return normal


def _placement_kind(connector_type: str) -> str:
    return {
        "slot_insert": "slot_insert_surface_contact",
        "layer_stack": "surface_layer_contact",
        "base_stand": "support_stand_contact",
        "tab_slot_lock": "tab_slot_contact",
    }.get(connector_type, "surface_contact")


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(max(value, lo), hi)


def _positive(value: Any) -> float:
    return max(float(value), 1e-6)


def _round_vec(values: Any) -> list[float]:
    return [round(float(value), 6) for value in values]
