from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def build_connector_graph(parameter_graph: dict[str, Any]) -> dict[str, Any]:
    edges: list[dict[str, Any]] = []
    for target in parameter_graph.get("connector_targets", []):
        family = str(target.get("family", "glue_tab"))
        edge_count = max(1, int(target.get("edge_count", 1) or 1))
        prefix = str(target.get("label_prefix") or _default_prefix(family))
        if family == "wrap_seam" and edge_count > 1:
            edges.extend(_sequential_panel_edges(target, prefix, edge_count))
        elif family == "cap_tab_ring" and edge_count > 1:
            edges.extend(_ring_edges(target, prefix, edge_count))
        else:
            label = f"{prefix}01"
            edges.append({
                "id": f"{target.get('id', 'connector')}_edge_01",
                "connector_id": target.get("id", ""),
                "family": family,
                "from": _part_port(target.get("from_part", ""), "connector_edge"),
                "to": _part_port(target.get("to_part", ""), "mate_edge"),
                "label": label,
                "mate_label": label,
                "assembly_order": target.get("assembly_order", 1),
                "virtual": bool(target.get("virtual", False)),
            })
    graph = {
        "stage": "connector_graph",
        "schema_version": "v1",
        "pattern_id": parameter_graph.get("pattern", {}).get("id", ""),
        "generic_family": parameter_graph.get("pattern", {}).get("generic_family", ""),
        "edges": edges,
        "qa": _connector_graph_qa(edges),
    }
    return graph


def build_dieline_connection_graph(
    parameter_graph: dict[str, Any],
    connector_graph: dict[str, Any],
    dieline_graph: dict[str, Any],
) -> dict[str, Any]:
    callouts = _dieline_callouts(parameter_graph, connector_graph, dieline_graph)
    graph = {
        "stage": "dieline_connection_graph",
        "schema_version": "v1",
        "pattern_id": parameter_graph.get("pattern", {}).get("id", ""),
        "callouts": callouts,
        "qa": {
            "ok": bool(callouts),
            "callout_count": len(callouts),
            "unique_labels": len({item["label"] for item in callouts}) <= len(callouts),
            "issues": [] if callouts else ["dieline_connection_callouts_missing"],
        },
    }
    return graph


def apply_connection_labels_to_dieline(
    dieline_graph: dict[str, Any],
    dieline_connection_graph: dict[str, Any],
) -> dict[str, Any]:
    graph = deepcopy(dieline_graph)
    existing = {item.get("id") for item in graph.get("labels", [])}
    for index, callout in enumerate(dieline_connection_graph.get("callouts", []), 1):
        label_id = callout.get("id") or f"connection_label_{index:03d}"
        if label_id in existing:
            continue
        graph.setdefault("labels", []).append({
            "id": label_id,
            "text": callout.get("label", ""),
            "x": float(callout.get("x", 0.0)),
            "y": float(callout.get("y", 0.0)),
            "layer": "label",
            "part_id": callout.get("part_id", ""),
            "connector_id": callout.get("connector_id", ""),
        })
    graph.setdefault("qa", {})["connection_label_count"] = len(dieline_connection_graph.get("callouts", []))
    graph["connection_graph"] = {
        "stage": dieline_connection_graph.get("stage"),
        "callout_count": len(dieline_connection_graph.get("callouts", [])),
        "qa": dieline_connection_graph.get("qa", {}),
    }
    return graph


def compile_manual_from_connector_graph(
    parameter_graph: dict[str, Any],
    connector_graph: dict[str, Any],
    manual_plan: dict[str, Any],
) -> dict[str, Any]:
    base_steps = deepcopy(manual_plan.get("steps", []))
    connector_steps = []
    grouped = _group_edges(connector_graph.get("edges", []))
    for connector_id, edges in grouped.items():
        family = edges[0].get("family", "")
        labels = [edge.get("label", "") for edge in edges if edge.get("label")]
        connector_steps.append({
            "connector_id": connector_id,
            "family": family,
            "labels": labels,
            "edge_count": len(edges),
            "assembly_order": min(int(edge.get("assembly_order", 999) or 999) for edge in edges),
            "instruction": _connector_instruction(family, labels),
            "view_instruction": _connector_view_instruction(family),
            "symbols": _connector_symbols(family),
        })
    connector_steps.sort(key=lambda item: (item["assembly_order"], item["connector_id"]))
    referenced = {step["connector_id"] for step in connector_steps}
    expected = {edge.get("connector_id", "") for edge in connector_graph.get("edges", []) if edge.get("connector_id")}
    issues = []
    if expected - referenced:
        issues.append("manual_missing_connector_steps")
    report = {
        "stage": "manual_compiler",
        "schema_version": "v1",
        "pattern_id": parameter_graph.get("pattern", {}).get("id", ""),
        "manual_policy": parameter_graph.get("manual_policy", ""),
        "base_step_count": len(base_steps),
        "connector_step_count": len(connector_steps),
        "connector_steps": connector_steps,
        "qa": {
            "ok": bool(base_steps) and bool(connector_steps) and not issues,
            "issues": issues,
            "manual_step_completeness_score": 1.0 if not issues and connector_steps else 0.5,
            "all_connector_labels_referenced": not issues,
        },
    }
    return report


def build_viewer_qa(
    parameter_graph: dict[str, Any],
    connector_graph: dict[str, Any],
    dieline_connection_graph: dict[str, Any],
    manual_compiler: dict[str, Any],
) -> dict[str, Any]:
    required_views = ["front", "side", "top", "three_quarter", "anchor_debug"]
    issues = []
    if not connector_graph.get("qa", {}).get("ok"):
        issues.append("connector_graph_not_ok")
    if not dieline_connection_graph.get("qa", {}).get("ok"):
        issues.append("dieline_connection_graph_not_ok")
    if not manual_compiler.get("qa", {}).get("ok"):
        issues.append("manual_compiler_not_ok")
    if parameter_graph.get("feature_anchors") and "anchor_debug" not in required_views:
        issues.append("anchor_debug_view_missing")
    return {
        "stage": "viewer_qa",
        "schema_version": "v1",
        "pattern_id": parameter_graph.get("pattern", {}).get("id", ""),
        "required_3d_views": required_views,
        "default_3d_view": "three_quarter",
        "required_overlays": ["connector_labels", "feature_anchors", "part_materials"],
        "checks": {
            "parameter_graph_ok": bool(parameter_graph.get("qa", {}).get("ok")),
            "connector_graph_ok": bool(connector_graph.get("qa", {}).get("ok")),
            "dieline_connection_graph_ok": bool(dieline_connection_graph.get("qa", {}).get("ok")),
            "manual_compiler_ok": bool(manual_compiler.get("qa", {}).get("ok")),
            "anchor_debug_required": bool(parameter_graph.get("feature_anchors")),
        },
        "qa": {
            "ok": not issues,
            "issues": issues,
        },
    }


def write_parameter_chain_reports(
    parameter_graph: dict[str, Any],
    pattern_graph: dict[str, Any],
    dieline_graph: dict[str, Any],
    manual_plan: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    connector_graph = build_connector_graph(parameter_graph)
    dieline_connection_graph = build_dieline_connection_graph(parameter_graph, connector_graph, dieline_graph)
    enriched_dieline = apply_connection_labels_to_dieline(dieline_graph, dieline_connection_graph)
    manual_compiler = compile_manual_from_connector_graph(parameter_graph, connector_graph, manual_plan)
    viewer_qa = build_viewer_qa(parameter_graph, connector_graph, dieline_connection_graph, manual_compiler)
    _write_json(reports_dir / "parameter_graph.json", parameter_graph)
    _write_json(reports_dir / "connector_graph.json", connector_graph)
    _write_json(reports_dir / "dieline_connection_graph.json", dieline_connection_graph)
    _write_json(reports_dir / "manual_compiler_report.json", manual_compiler)
    _write_json(reports_dir / "viewer_qa.json", viewer_qa)
    return {
        "parameter_graph": parameter_graph,
        "pattern_graph": pattern_graph,
        "connector_graph": connector_graph,
        "dieline_connection_graph": dieline_connection_graph,
        "dieline_graph": enriched_dieline,
        "manual_compiler": manual_compiler,
        "viewer_qa": viewer_qa,
    }


def _sequential_panel_edges(target: dict[str, Any], prefix: str, edge_count: int) -> list[dict[str, Any]]:
    from_part = target.get("from_part", "body")
    edges = []
    for index in range(1, edge_count + 1):
        nxt = 1 if index == edge_count else index + 1
        label = f"{prefix}{index:02d}"
        edges.append({
            "id": f"{target.get('id', 'wrap')}_edge_{index:02d}",
            "connector_id": target.get("id", ""),
            "family": "wrap_seam",
            "from": f"{from_part}.panel_{index:02d}.right",
            "to": f"{from_part}.panel_{nxt:02d}.left",
            "label": label,
            "mate_label": label,
            "assembly_order": target.get("assembly_order", 1),
            "virtual": bool(target.get("virtual", False)),
        })
    return edges


def _ring_edges(target: dict[str, Any], prefix: str, edge_count: int) -> list[dict[str, Any]]:
    edges = []
    from_part = str(target.get("from_part", "cap"))
    to_part = str(target.get("to_part", "body"))
    for index in range(1, edge_count + 1):
        label = f"{prefix}{index:02d}"
        edges.append({
            "id": f"{target.get('id', 'cap')}_edge_{index:02d}",
            "connector_id": target.get("id", ""),
            "family": "cap_tab_ring",
            "from": f"{from_part}.edge_{index:02d}",
            "to": f"{to_part}.panel_{index:02d}.cap_edge",
            "label": label,
            "mate_label": label,
            "assembly_order": target.get("assembly_order", 1),
            "virtual": bool(target.get("virtual", False)),
        })
    return edges


def _dieline_callouts(
    parameter_graph: dict[str, Any],
    connector_graph: dict[str, Any],
    dieline_graph: dict[str, Any],
) -> list[dict[str, Any]]:
    pattern_id = parameter_graph.get("pattern", {}).get("id", "")
    if pattern_id == "gore_ellipsoid":
        return _gore_shell_callouts(connector_graph, dieline_graph)
    return _generic_callouts(connector_graph, dieline_graph)


def _gore_shell_callouts(connector_graph: dict[str, Any], dieline_graph: dict[str, Any]) -> list[dict[str, Any]]:
    paths = {item["id"]: item for item in dieline_graph.get("paths", [])}
    callouts: list[dict[str, Any]] = []
    gore_paths = sorted([item for item in paths.values() if "gore" in item["id"] and item["layer"] == "outer_cut"], key=lambda item: item["id"])
    if gore_paths:
        for edge in connector_graph.get("edges", []):
            label = edge.get("label", "")
            family = edge.get("family", "")
            if family == "wrap_seam" and label:
                index = _edge_index(edge)
                path = gore_paths[(index - 1) % len(gore_paths)]
                x, y = _side_label_position(path, "right")
                callouts.append(_callout(edge, label, x, y, path.get("owner_part_id", "")))
                mate_path = gore_paths[index % len(gore_paths)]
                mx, my = _side_label_position(mate_path, "left")
                callouts.append(_callout(edge, label, mx, my, mate_path.get("owner_part_id", "")))
            elif family == "cap_tab_ring" and label:
                index = _edge_index(edge)
                is_top = str(edge.get("connector_id", "")).startswith("top")
                path = paths.get("top_cap_outer" if is_top else "bottom_cap_outer")
                if path:
                    cx, cy = _centroid(path.get("points", []))
                    x = cx + ((index % 4) - 1.5) * 5.0
                    y = cy + (-9.0 if is_top else 9.0)
                    callouts.append(_callout(edge, label, x, y, path.get("owner_part_id", "")))
            elif family in {"slot_insert", "layer_stack"} and label:
                path = paths.get("stem_slot") if family == "slot_insert" else paths.get("leaf_outer")
                if path:
                    x, y = _centroid(path.get("points", []))
                    callouts.append(_callout(edge, label, x, y - 4.0, path.get("owner_part_id", "")))
    return callouts


def _generic_callouts(connector_graph: dict[str, Any], dieline_graph: dict[str, Any]) -> list[dict[str, Any]]:
    callouts = []
    paths = [item for item in dieline_graph.get("paths", []) if item.get("connector_role") not in {"", "none", None}]
    for index, edge in enumerate(connector_graph.get("edges", []), 0):
        if not paths:
            break
        path = paths[index % len(paths)]
        x, y = _centroid(path.get("points", []))
        callouts.append(_callout(edge, edge.get("label", ""), x, y, path.get("owner_part_id", "")))
    return callouts


def _callout(edge: dict[str, Any], label: str, x: float, y: float, part_id: str) -> dict[str, Any]:
    return {
        "id": f"label_{edge.get('id', 'edge')}_{label}",
        "connector_id": edge.get("connector_id", ""),
        "family": edge.get("family", ""),
        "label": label,
        "x": round(float(x), 3),
        "y": round(float(y), 3),
        "part_id": part_id,
    }


def _connector_graph_qa(edges: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [edge.get("label", "") for edge in edges]
    issues = []
    if not edges:
        issues.append("connector_edges_missing")
    if any(not label for label in labels):
        issues.append("connector_label_missing")
    return {
        "ok": not issues,
        "issues": issues,
        "edge_count": len(edges),
        "connector_count": len({edge.get("connector_id", "") for edge in edges}),
        "label_count": len(labels),
    }


def _part_port(part_id: str, suffix: str) -> str:
    return f"{part_id or 'unknown'}.{suffix}"


def _default_prefix(family: str) -> str:
    return {
        "wrap_seam": "W",
        "cap_tab_ring": "C",
        "slot_insert": "S",
        "layer_stack": "L",
    }.get(family, "C")


def _edge_index(edge: dict[str, Any]) -> int:
    raw = str(edge.get("id", "")).rsplit("_", 1)[-1]
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def _side_label_position(path: dict[str, Any], side: str) -> tuple[float, float]:
    points = path.get("points", [])
    if not points:
        return (0.0, 0.0)
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    x = max(xs) + 2.0 if side == "right" else min(xs) - 4.0
    y = (min(ys) + max(ys)) / 2.0
    return x, y


def _centroid(points: list[list[float]] | list[tuple[float, float]]) -> tuple[float, float]:
    if not points:
        return (0.0, 0.0)
    return (
        sum(float(point[0]) for point in points) / len(points),
        sum(float(point[1]) for point in points) / len(points),
    )


def _group_edges(edges: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        grouped.setdefault(str(edge.get("connector_id", "connector")), []).append(edge)
    return grouped


def _connector_instruction(family: str, labels: list[str]) -> str:
    label_text = _label_range(labels)
    if family == "wrap_seam":
        return f"Join adjacent panel seams in label order {label_text}; keep the final seam accessible."
    if family == "cap_tab_ring":
        return f"Match cap ring labels {label_text} to the panel tips before gluing."
    if family == "slot_insert":
        return f"Cut the slot, dry fit label {label_text}, then insert the tabbed part."
    if family == "layer_stack":
        return f"Layer and glue the applique/detail at label {label_text} after the host part is closed."
    return f"Match and glue labels {label_text}."


def _connector_view_instruction(family: str) -> str:
    if family == "cap_tab_ring":
        return "use top/side view and rotate the shell before final cap closure"
    if family == "slot_insert":
        return "use anchor debug view to verify slot normal and insertion direction"
    if family == "wrap_seam":
        return "use 3/4 view to keep the final seam visible"
    return "keep labels visible until glue sets"


def _connector_symbols(family: str) -> list[str]:
    if family == "slot_insert":
        return ["slot_insert", "rotate_view"]
    if family == "cap_tab_ring":
        return ["glue", "turn_over", "final_closure"]
    if family == "wrap_seam":
        return ["glue", "rotate_view"]
    if family == "layer_stack":
        return ["glue"]
    return ["glue"]


def _label_range(labels: list[str]) -> str:
    if not labels:
        return "unlabeled"
    if len(labels) == 1:
        return labels[0]
    return f"{labels[0]}..{labels[-1]}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
