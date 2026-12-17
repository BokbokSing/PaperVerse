from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

from .gore_apple import build_gore_apple_body_model, panel_outline_points
from .registries import papercraft_pattern_registry
from .texture_policy import texture_decision

Point = tuple[float, float]


def available_pattern_ids() -> list[str]:
    return sorted(papercraft_pattern_registry())


def build_pattern_graph(
    pattern: str | dict[str, Any],
    parameters: dict[str, Any] | None = None,
    profile_id: str | None = None,
) -> dict[str, Any]:
    pattern_spec = _resolve_pattern(pattern)
    params = deepcopy(pattern_spec.get("parameters", {}))
    params.update(parameters or {})
    profile = profile_id or pattern_spec.get("default_fabrication_profile", "manual_print")

    graph = {
        "stage": "papercraft_pattern_graph",
        "pattern_id": pattern_spec["id"],
        "display_name": pattern_spec.get("display_name", pattern_spec["id"]),
        "family": pattern_spec.get("family", "unknown"),
        "developability_class": pattern_spec.get("developability_class", "unknown"),
        "fabrication_profile": profile,
        "paper_size": {"width_mm": 210, "height_mm": 297},
        "parameters": params,
        "parts": pattern_spec.get("parts", []),
        "connectors": pattern_spec.get("connectors", []),
        "texture": texture_decision(pattern_spec.get("texture_policy", [])),
        "manual_template": pattern_spec.get("manual_template", []),
        "quality_gates": pattern_spec.get("quality_gates", []),
        "dielines": [],
        "labels": [],
    }

    generator = _GENERATORS.get(pattern_spec["id"])
    if not generator:
        known = ", ".join(sorted(_GENERATORS))
        raise ValueError(f"no pattern generator for {pattern_spec['id']!r}; expected one of: {known}")
    generator(graph, params)
    _add_required_profile_marks(graph)
    return graph


def _resolve_pattern(pattern: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(pattern, dict):
        return pattern
    registry = papercraft_pattern_registry()
    if pattern not in registry:
        known = ", ".join(sorted(registry))
        raise ValueError(f"unknown papercraft pattern {pattern!r}; expected one of: {known}")
    return registry[pattern]


def _lidded_box(graph: dict[str, Any], params: dict[str, Any]) -> None:
    width = float(params.get("width_mm", 80))
    depth = float(params.get("depth_mm", 60))
    height = float(params.get("height_mm", 40))
    lid_height = float(params.get("lid_height_mm", 18))
    tab = float(params.get("tab_width_mm", 6))
    x = 55.0
    y = 98.0

    tray_outline = [
        (x, y - height),
        (x + width, y - height),
        (x + width, y),
        (x + width + height, y),
        (x + width + height, y + depth),
        (x + width, y + depth),
        (x + width, y + depth + height),
        (x, y + depth + height),
        (x, y + depth),
        (x - height, y + depth),
        (x - height, y),
        (x, y),
    ]
    _add_path(graph, "tray_outer", "tray", "outer_cut", tray_outline, True)
    _add_path(graph, "base_top_fold", "tray", "valley_fold", [(x, y), (x + width, y)])
    _add_path(graph, "base_bottom_fold", "tray", "valley_fold", [(x, y + depth), (x + width, y + depth)])
    _add_path(graph, "base_left_fold", "tray", "valley_fold", [(x, y), (x, y + depth)])
    _add_path(graph, "base_right_fold", "tray", "valley_fold", [(x + width, y), (x + width, y + depth)])

    _add_path(graph, "left_side_tab_a", "side_tabs", "glue_tab_outline", _rect(x - height - tab, y + 8, tab, 18), True, "glue_tab")
    _add_path(graph, "left_side_tab_b", "side_tabs", "glue_tab_outline", _rect(x - height - tab, y + depth - 26, tab, 18), True, "glue_tab")
    _add_path(graph, "right_side_tab_a", "side_tabs", "glue_tab_outline", _rect(x + width + height, y + 8, tab, 18), True, "glue_tab")
    _add_path(graph, "right_side_tab_b", "side_tabs", "glue_tab_outline", _rect(x + width + height, y + depth - 26, tab, 18), True, "glue_tab")

    lid_y = y - height - lid_height
    _add_path(graph, "lid_outer", "lid", "outer_cut", _rect(x, lid_y, width, lid_height), True)
    _add_path(graph, "lid_hinge", "lid", "hinge_fold", [(x, y - height), (x + width, y - height)], False, "hinge")
    _add_path(graph, "lid_tuck_fold", "lid", "mountain_fold", [(x + tab, lid_y + lid_height - tab), (x + width - tab, lid_y + lid_height - tab)])
    _add_path(graph, "lid_tuck_tab", "lid", "glue_tab_outline", _rect(x + tab, lid_y - tab, width - 2 * tab, tab), True, "tuck")
    _add_path(graph, "front_slot", "tray", "slot_cut", [(x + width * 0.42, y + depth + height - 6), (x + width * 0.58, y + depth + height - 6)])

    _add_label(graph, "BASE 1", x + width / 2, y + depth / 2, "tray")
    _add_label(graph, "LID / HINGE", x + width / 2, lid_y + lid_height / 2, "lid")
    _add_label(graph, "GLUE", x - height - tab / 2, y + 18, "side_tabs")
    _add_label(graph, "TUCK", x + width / 2, lid_y - tab / 2, "lid")


def _radial_gem_fan(graph: dict[str, Any], params: dict[str, Any]) -> None:
    facet_count = int(params.get("facet_count", 8))
    radius = float(params.get("radius_mm", 46))
    cap_radius = radius * 0.55
    tab = float(params.get("tab_width_mm", 5))
    cx = 105.0
    cy = 164.0
    start = -math.pi * 0.93
    sweep = math.pi * 1.86
    outer = [
        (cx + math.cos(start + sweep * i / facet_count) * radius, cy + math.sin(start + sweep * i / facet_count) * radius)
        for i in range(facet_count + 1)
    ]
    fan_outline = [(cx, cy), *outer, (cx, cy)]
    _add_path(graph, "facet_fan_outer", "facet_fan", "outer_cut", fan_outline, True)
    for index, point in enumerate(outer):
        layer = "mountain_fold" if index % 2 else "valley_fold"
        _add_path(graph, f"facet_radial_{index + 1}", "facet_fan", layer, [(cx, cy), point])
    for index in range(len(outer) - 1):
        if index % 2 == 0:
            a = outer[index]
            b = outer[index + 1]
            _add_path(graph, f"facet_tab_{index + 1}", "facet_tabs", "glue_tab_outline", _edge_tab(a, b, tab), True, "glue_tab")
    seam_a = outer[0]
    seam_b = outer[-1]
    _add_path(graph, "fan_wrap_seam", "facet_fan", "wrap_seam", [seam_a, (cx, cy), seam_b], False, "wrap_seam")

    cap_center = (106.0, 62.0)
    cap = _regular_polygon(cap_center[0], cap_center[1], cap_radius, facet_count, math.pi / facet_count)
    _add_path(graph, "top_cap_outer", "top_cap", "outer_cut", cap, True)
    _add_path(graph, "top_cap_ring_score", "top_cap", "cap_tab_ring", cap, True, "cap_ring")
    for index in range(facet_count):
        a = cap[index]
        b = cap[(index + 1) % facet_count]
        _add_path(graph, f"cap_tab_{index + 1}", "facet_tabs", "glue_tab_outline", _edge_tab(a, b, tab), True, "glue_tab")
    _add_path(graph, "facet_highlight", "facet_fan", "texture_print", [(cx, cy), outer[2], outer[3], (cx, cy)], True)

    _add_label(graph, "GEM FAN", cx, cy + 8, "facet_fan")
    _add_label(graph, "CAP 1", cap_center[0], cap_center[1], "top_cap")
    _add_label(graph, "GLUE TABS", cx + radius + 10, cy, "facet_tabs")


def _gore_ball_with_caps(graph: dict[str, Any], params: dict[str, Any]) -> None:
    gore_count = int(params.get("gore_count", 6))
    diameter = float(params.get("diameter_mm", 100))
    panel_height = diameter * 1.15
    panel_width = diameter / gore_count * 1.28
    cap_radius = float(params.get("cap_radius_mm", 22))
    tab = float(params.get("tab_width_mm", 5))
    x0 = 15.0
    y0 = 62.0
    gap = 3.0

    for index in range(gore_count):
        x = x0 + index * (panel_width + gap)
        gore = _gore_points(x, y0, panel_width, panel_height, shoulder=0.92, neck=0.32, samples=7)
        _add_path(graph, f"gore_{index + 1}_outer", "gore_panels", "outer_cut", gore, True)
        _add_path(graph, f"gore_{index + 1}_center_score", "gore_panels", "score", [(x + panel_width / 2, y0 + 10), (x + panel_width / 2, y0 + panel_height - 10)])
        if index < gore_count - 1:
            _add_path(graph, f"gore_{index + 1}_seam_fold", "gore_panels", "valley_fold", [(x + panel_width, y0 + 18), (x + panel_width, y0 + panel_height - 18)])
        _add_path(graph, f"gore_{index + 1}_tab", "gore_panels", "glue_tab_outline", _rect(x + panel_width - 1, y0 + 22, tab, panel_height - 44), True, "wrap_seam")
        _add_path(graph, f"gore_{index + 1}_color_band_a", "gore_panels", "texture_print", [(x + 2, y0 + panel_height * 0.30), (x + panel_width - 2, y0 + panel_height * 0.42)])
        _add_path(graph, f"gore_{index + 1}_color_band_b", "gore_panels", "texture_print", [(x + 2, y0 + panel_height * 0.72), (x + panel_width - 2, y0 + panel_height * 0.60)])
        _add_label(graph, f"GORE {index + 1}", x + panel_width / 2, y0 + panel_height / 2, "gore_panels")

    top = _regular_polygon(62.0, 235.0, cap_radius, 14, -math.pi / 2)
    bottom = _regular_polygon(147.0, 235.0, cap_radius, 14, -math.pi / 2)
    _add_path(graph, "top_cap_outer", "top_cap", "outer_cut", top, True)
    _add_path(graph, "bottom_cap_outer", "bottom_cap", "outer_cut", bottom, True)
    _add_path(graph, "top_cap_tab_ring", "top_cap", "cap_tab_ring", top, True, "cap_ring")
    _add_path(graph, "bottom_cap_tab_ring", "bottom_cap", "cap_tab_ring", bottom, True, "cap_ring")
    _add_path(graph, "top_cap_color", "top_cap", "texture_print", _regular_polygon(62.0, 235.0, cap_radius * 0.74, 14), True)
    _add_path(graph, "bottom_cap_color", "bottom_cap", "texture_print", _regular_polygon(147.0, 235.0, cap_radius * 0.74, 14), True)
    _add_label(graph, "TOP CAP", 62.0, 235.0, "top_cap")
    _add_label(graph, "BOTTOM CAP", 147.0, 235.0, "bottom_cap")


def _gore_ellipsoid(graph: dict[str, Any], params: dict[str, Any]) -> None:
    body = build_gore_apple_body_model(params)
    profiles = body["gore_panel_spec"]["profiles"]
    gore_count = len(profiles)
    height = float(body["dimensions_mm"]["height"])
    max_panel_widths = [
        max((row["half_width_left_mm"] + row["half_width_right_mm"] for row in profile["rows"]), default=10.0)
        for profile in profiles
    ]
    tab = float(params.get("tab_width_mm", 5))
    gap = 2.0
    total_width = sum(max_panel_widths) + gap * max(gore_count - 1, 0)
    scale = min(1.0, 188.0 / max(total_width, 1.0), 198.0 / max(height * 1.32, 1.0))
    x_cursor = 10.0
    y0 = 48.0

    for index, profile in enumerate(profiles):
        panel_width = max_panel_widths[index]
        x = x_cursor + panel_width * scale / 2.0
        gore = panel_outline_points(profile, x, y0, scale=scale)
        rows = profile["rows"]
        y_end = y0 + float(rows[-1]["centerline_mm"]) * scale
        _add_path(graph, f"apple_gore_{index + 1}_outer", "body_gores", "outer_cut", gore, True)
        _add_path(graph, f"apple_gore_{index + 1}_valley", "body_gores", "valley_fold", [(x, y0 + 6 * scale), (x, y_end - 6 * scale)])
        if index % 2 == 1:
            mid_y = y0 + float(rows[len(rows) // 2]["centerline_mm"]) * scale
            _add_path(graph, f"apple_gore_{index + 1}_mountain", "body_gores", "mountain_fold", [(x - panel_width * scale * 0.36, mid_y), (x + panel_width * scale * 0.36, mid_y)])
        tab_y = y0 + max(12.0 * scale, (y_end - y0) * 0.18)
        tab_h = max(24.0 * scale, (y_end - y0) * 0.64)
        _add_path(graph, f"apple_gore_{index + 1}_tab", "body_gores", "glue_tab_outline", _rect(x + panel_width * scale * 0.48, tab_y, tab * scale, tab_h), True, "glue_tab")
        _add_path(graph, f"apple_gore_{index + 1}_blush", "body_gores", "texture_print", [(x - panel_width * scale * 0.22, y0 + (y_end - y0) * 0.40), (x + panel_width * scale * 0.22, y0 + (y_end - y0) * 0.34)])
        _add_label(graph, f"GORE {index + 1}", x, y0 + (y_end - y0) * 0.56, "body_gores")
        x_cursor += panel_width * scale + gap

    anchor = body["feature_anchors"]["stem_anchor"]
    dimple_radius = max(float(body["dimensions_mm"]["width"]) * float(body["deformations"]["top_dimple_width_ratio"]) * 0.5 * scale, 5.0)
    stem = _rect(82.0, 204.0, 12.0, 32.0)
    _add_path(graph, "stem_outer", "stem", "outer_cut", stem, True)
    _add_path(graph, "stem_fold", "stem", "valley_fold", [(88.0, 204.0), (88.0, 236.0)])
    leaf = [(112.0, 219.0), (132.0, 204.0), (151.0, 218.0), (132.0, 228.0)]
    _add_path(graph, "leaf_outer", "leaf", "outer_cut", leaf, True)
    _add_path(graph, "leaf_vein", "leaf", "score", [(114.0, 219.0), (149.0, 218.0)])
    _add_path(graph, "stem_slot", "body_gores", "slot_cut", [(94.0 - dimple_radius * 0.45, 190.0), (94.0 + dimple_radius * 0.45, 190.0)])
    _add_path(graph, "top_dimple_score", "top_dimple", "score", _regular_polygon(105.0, 42.0, dimple_radius, 10), True)
    top_cap_radius = max(float(params.get("top_cap_radius_mm", 7.0)) * scale, dimple_radius * 0.72)
    bottom_cap_radius = max(float(params.get("bottom_cap_radius_mm", 6.0)) * scale, dimple_radius * 0.62)
    top_cap = _regular_polygon(68.0, 240.0, top_cap_radius, gore_count, -math.pi / 2)
    bottom_cap = _regular_polygon(96.0, 240.0, bottom_cap_radius, gore_count, -math.pi / 2)
    _add_path(graph, "top_cap_outer", "top_cap", "outer_cut", top_cap, True)
    _add_path(graph, "bottom_cap_outer", "bottom_cap", "outer_cut", bottom_cap, True)
    _add_path(graph, "top_cap_tab_ring", "top_cap", "cap_tab_ring", top_cap, True, "cap_ring")
    _add_path(graph, "bottom_cap_tab_ring", "bottom_cap", "cap_tab_ring", bottom_cap, True, "cap_ring")
    _add_label(graph, f"ANCHOR {anchor['confidence']}", 105.0, 34.0, "top_dimple")
    _add_label(graph, "TOP CAP", 68.0, 240.0, "top_cap")
    _add_label(graph, "BOTTOM CAP", 96.0, 240.0, "bottom_cap")
    _add_label(graph, "STEM", 88.0, 220.0, "stem")
    _add_label(graph, "LEAF", 132.0, 218.0, "leaf")
    _add_label(graph, "SLOT A", 100.0, 186.0, "body_gores")


def _teardrop_panel_shell(graph: dict[str, Any], params: dict[str, Any]) -> None:
    panel_count = int(params.get("panel_count", 8))
    height = float(params.get("height_mm", 86))
    shoulder = float(params.get("shoulder_radius_mm", 36))
    top_radius = float(params.get("top_radius_mm", 18))
    panel_width = shoulder * 2.0 / panel_count * 1.55
    tab = float(params.get("tab_width_mm", 5))
    x0 = 17.0
    y0 = 72.0
    gap = 2.0

    for index in range(panel_count):
        x = x0 + index * (panel_width + gap)
        panel = _teardrop_points(x, y0, panel_width, height, samples=8)
        _add_path(graph, f"strawberry_panel_{index + 1}_outer", "body_panels", "outer_cut", panel, True)
        _add_path(graph, f"strawberry_panel_{index + 1}_valley", "body_panels", "valley_fold", [(x + panel_width / 2, y0 + 10), (x + panel_width / 2, y0 + height - 8)])
        _add_path(graph, f"strawberry_panel_{index + 1}_tab", "body_panels", "glue_tab_outline", _rect(x + panel_width - 1, y0 + 18, tab, height - 32), True, "wrap_seam")
        for seed_index in range(3):
            sy = y0 + 24 + seed_index * 18 + (index % 2) * 5
            sx = x + panel_width * (0.36 + 0.18 * (seed_index % 2))
            _add_path(graph, f"seed_{index + 1}_{seed_index + 1}", "seed_marks", "texture_print", [(sx - 1.5, sy), (sx + 1.5, sy + 2.4)])
        _add_label(graph, f"PANEL {index + 1}", x + panel_width / 2, y0 + height * 0.55, "body_panels")

    crown_center = (105.0, 205.0)
    crown = []
    leaves = 8
    for index in range(leaves * 2):
        r = top_radius * (1.0 if index % 2 == 0 else 0.45)
        a = -math.pi / 2 + index * math.pi / leaves
        crown.append((crown_center[0] + math.cos(a) * r, crown_center[1] + math.sin(a) * r))
    _add_path(graph, "leaf_crown_outer", "leaf_crown", "outer_cut", crown, True)
    _add_path(graph, "leaf_crown_ring", "leaf_crown", "cap_tab_ring", _regular_polygon(crown_center[0], crown_center[1], top_radius * 0.5, 8), True, "cap_ring")
    _add_path(graph, "top_closure_score", "leaf_crown", "score", _regular_polygon(crown_center[0], crown_center[1], top_radius * 0.36, 8), True)
    _add_label(graph, "LEAF CROWN", crown_center[0], crown_center[1], "leaf_crown")


def _add_required_profile_marks(graph: dict[str, Any]) -> None:
    profile = graph.get("fabrication_profile")
    if profile == "print_then_cut":
        _add_path(graph, "registration_top_left", "registration", "registration", [(8.0, 8.0), (18.0, 8.0), (18.0, 18.0)])
        _add_path(graph, "registration_bottom_right", "registration", "registration", [(202.0, 289.0), (192.0, 289.0), (192.0, 279.0)])
    if not any(item["layer"] == "mountain_fold" for item in graph["dielines"]) and profile == "manual_print":
        _add_path(graph, "manufacturing_mountain_key", "construction", "mountain_fold", [(8.0, 274.0), (38.0, 274.0)])
    if not any(item["layer"] == "valley_fold" for item in graph["dielines"]) and profile == "manual_print":
        _add_path(graph, "manufacturing_valley_key", "construction", "valley_fold", [(8.0, 282.0), (38.0, 282.0)])
    if not any(item["layer"] == "glue_tab_outline" for item in graph["dielines"]) and profile == "manual_print":
        _add_path(graph, "manufacturing_glue_key", "construction", "glue_tab_outline", _rect(42.0, 268.0, 16.0, 10.0), True, "glue_tab")
    if not graph["labels"]:
        _add_label(graph, graph["display_name"], 14.0, 18.0, "pattern")


def _add_path(
    graph: dict[str, Any],
    path_id: str,
    part_id: str,
    layer: str,
    points: list[Point],
    closed: bool = False,
    connector_role: str = "none",
) -> None:
    graph["dielines"].append({
        "id": path_id,
        "part_id": part_id,
        "layer": layer,
        "points": [[round(x, 3), round(y, 3)] for x, y in points],
        "closed": closed,
        "connector_role": connector_role,
    })


def _add_label(graph: dict[str, Any], text: str, x: float, y: float, part_id: str) -> None:
    graph["labels"].append({
        "id": f"label_{len(graph['labels']) + 1:03d}",
        "text": text,
        "x": round(float(x), 3),
        "y": round(float(y), 3),
        "part_id": part_id,
    })


def _rect(x: float, y: float, width: float, height: float) -> list[Point]:
    return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]


def _regular_polygon(cx: float, cy: float, radius: float, sides: int, start_angle: float = 0.0) -> list[Point]:
    return [
        (cx + math.cos(start_angle + math.tau * index / sides) * radius, cy + math.sin(start_angle + math.tau * index / sides) * radius)
        for index in range(sides)
    ]


def _edge_tab(a: Point, b: Point, width: float) -> list[Point]:
    ax, ay = a
    bx, by = b
    dx = bx - ax
    dy = by - ay
    length = math.hypot(dx, dy) or 1.0
    nx = -dy / length * width
    ny = dx / length * width
    return [a, b, (bx + nx, by + ny), (ax + nx, ay + ny)]


def _gore_points(x: float, y: float, width: float, height: float, shoulder: float, neck: float, samples: int) -> list[Point]:
    center = x + width / 2.0
    left: list[Point] = []
    right: list[Point] = []
    for index in range(samples + 1):
        t = index / samples
        bulge = math.sin(math.pi * t) ** 0.72
        end_narrow = neck + (shoulder - neck) * bulge
        half = width * 0.5 * end_narrow
        yy = y + height * t
        left.append((center - half, yy))
        right.append((center + half, yy))
    return left + list(reversed(right))


def _teardrop_points(x: float, y: float, width: float, height: float, samples: int) -> list[Point]:
    center = x + width / 2.0
    left: list[Point] = []
    right: list[Point] = []
    for index in range(samples + 1):
        t = index / samples
        shoulder = math.sin(math.pi * min(t * 1.15, 1.0)) ** 0.62
        taper = 1.0 - 0.72 * max(t - 0.55, 0) / 0.45
        top = 0.22 + 0.78 * min(t * 3.0, 1.0)
        half = width * 0.5 * shoulder * taper * top
        yy = y + height * t
        left.append((center - half, yy))
        right.append((center + half, yy))
    return left + list(reversed(right))


_GENERATORS = {
    "lidded_box": _lidded_box,
    "radial_gem_fan": _radial_gem_fan,
    "gore_ball_with_caps": _gore_ball_with_caps,
    "gore_ellipsoid": _gore_ellipsoid,
    "teardrop_panel_shell": _teardrop_panel_shell,
}
