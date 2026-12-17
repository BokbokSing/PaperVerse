from __future__ import annotations

import math
from typing import Any

from .mesh import Face, Mesh, Vec3


def build_gore_apple_body_model(parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    params = dict(parameters or {})
    width_mm = _positive(params.get("width_mm", float(params.get("equator_radius_mm", 42.0)) * 2.0), 84.0)
    depth_mm = _positive(params.get("depth_mm", width_mm * 0.82), width_mm * 0.82)
    height_mm = _positive(params.get("height_mm", 90.0), 90.0)
    gore_count = max(6, int(params.get("gore_count", 8)))
    mesh_rings = max(6, int(params.get("mesh_rings", 10)))
    top_dimple = min(max(float(params.get("top_dimple_depth_ratio", 0.08)), 0.0), 0.22)
    bottom_dimple = min(max(float(params.get("bottom_dimple_depth_ratio", 0.035)), 0.0), 0.16)
    shoulder = min(max(float(params.get("shoulder_fullness", 1.08)), 0.75), 1.3)
    unit = 0.01

    profiles: list[dict[str, Any]] = []
    rows_by_panel: list[list[dict[str, Any]]] = [[] for _ in range(gore_count)]
    for row_index in range(mesh_rings + 2):
        t = row_index / (mesh_rings + 1)
        radius_scale = _apple_radius(t, shoulder, top_dimple, bottom_dimple)
        z_mm = height_mm * t
        rx_mm = width_mm * 0.5 * radius_scale
        ry_mm = depth_mm * 0.5 * radius_scale
        for panel_index in range(gore_count):
            angle = math.tau * panel_index / gore_count
            if row_index in {0, mesh_rings + 1}:
                surface = [0.0, 0.0, round(z_mm * unit, 6)]
                half_width = 0.0
            else:
                surface = [
                    round(math.cos(angle) * rx_mm * unit, 6),
                    round(math.sin(angle) * ry_mm * unit, 6),
                    round(z_mm * unit, 6),
                ]
                circumference = math.pi * (
                    3.0 * (rx_mm + ry_mm)
                    - math.sqrt(max((3.0 * rx_mm + ry_mm) * (rx_mm + 3.0 * ry_mm), 0.0))
                )
                half_width = circumference / gore_count / 2.0
            rows_by_panel[panel_index].append({
                "row_index": row_index,
                "t": round(t, 6),
                "centerline_mm": round(z_mm, 3),
                "half_width_left_mm": round(half_width, 3),
                "half_width_right_mm": round(half_width, 3),
                "surface_point": surface,
            })

    for panel_index, rows in enumerate(rows_by_panel, 1):
        edge_length = _polyline_edge_length(rows)
        profiles.append({
            "panel_id": f"G{panel_index:02d}",
            "rows": rows,
            "centerline_length_mm": round(height_mm, 3),
            "left_edge_length_mm": round(edge_length, 3),
            "right_edge_length_mm": round(edge_length, 3),
        })

    top_z = height_mm * unit
    stem_radius = max(width_mm * 0.04 * unit, 0.025)
    stem_height = max(height_mm * 0.24 * unit, 0.16)
    return {
        "schema_version": "v1",
        "model_id": "deformable_gore_apple_body",
        "units": "model_units",
        "units_per_mm": unit,
        "dimensions_mm": {"width": width_mm, "depth": depth_mm, "height": height_mm},
        "center": [0.0, 0.0, round(top_z / 2.0, 6)],
        "mesh_segments": gore_count,
        "mesh_rings": mesh_rings,
        "deformations": {
            "shoulder_fullness": shoulder,
            "top_dimple_depth_ratio": top_dimple,
            "bottom_dimple_depth_ratio": bottom_dimple,
            "top_dimple_width_ratio": float(params.get("top_dimple_width_ratio", 0.18)),
        },
        "gore_panel_spec": {"panel_count": gore_count, "profiles": profiles},
        "feature_anchors": {
            "stem_anchor": {
                "position": [0.0, 0.0, round(top_z * (1.0 - top_dimple * 0.45), 6)],
                "normal": [0.0, 0.0, 1.0],
                "confidence": 0.9,
                "stem_radius": round(stem_radius, 6),
                "stem_height": round(stem_height, 6),
                "insert_depth": round(stem_height * 0.12, 6),
            },
            "leaf_anchor": {
                "position": [round(stem_radius * 0.8, 6), 0.0, round(top_z + stem_height * 0.55, 6)],
                "normal": [0.707107, 0.0, 0.707107],
                "confidence": 0.55,
                "status": "pattern_prior",
                "source_fidelity": False,
            },
        },
        "manufacturability": {
            "can_unfold_as_gore_panels": True,
            "limits": {"panel_edge_length_match_error_mm": 1.5},
            "construction": "symmetric_equal-edge_gore_shell",
        },
    }


def panel_outline_points(profile: dict[str, Any], center_x: float, y0: float, *, scale: float = 1.0) -> list[tuple[float, float]]:
    rows = list(profile.get("rows", []))
    if len(rows) < 2:
        raise ValueError("gore profile requires at least two rows")
    right = [
        (center_x + float(row.get("half_width_right_mm", 0.0)) * scale, y0 + float(row.get("centerline_mm", 0.0)) * scale)
        for row in rows
    ]
    left = [
        (center_x - float(row.get("half_width_left_mm", 0.0)) * scale, y0 + float(row.get("centerline_mm", 0.0)) * scale)
        for row in reversed(rows)
    ]
    return right + left


def make_deformed_gore_apple_mesh(model: dict[str, Any]) -> Mesh:
    dimensions = model.get("dimensions_mm", {})
    unit = float(model.get("units_per_mm", 0.01) or 0.01)
    width = _positive(dimensions.get("width"), 84.0) * unit
    depth = _positive(dimensions.get("depth"), 68.88) * unit
    height = _positive(dimensions.get("height"), 90.0) * unit
    segments = max(6, int(model.get("mesh_segments", 8)))
    rings = max(3, int(model.get("mesh_rings", 10)))
    deformation = model.get("deformations", {})
    shoulder = float(deformation.get("shoulder_fullness", 1.08))
    top_dimple = float(deformation.get("top_dimple_depth_ratio", 0.08))
    bottom_dimple = float(deformation.get("bottom_dimple_depth_ratio", 0.035))
    vertices: list[Vec3] = [(0.0, 0.0, height * bottom_dimple * 0.45)]
    for ring in range(1, rings + 1):
        t = ring / (rings + 1)
        radial = _apple_radius(t, shoulder, top_dimple, bottom_dimple)
        z = height * t
        for index in range(segments):
            angle = math.tau * index / segments
            vertices.append((math.cos(angle) * width * 0.5 * radial, math.sin(angle) * depth * 0.5 * radial, z))
    top = len(vertices)
    vertices.append((0.0, 0.0, height * (1.0 - top_dimple * 0.45)))
    faces: list[Face] = []
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((0, 1 + nxt, 1 + index))
    for ring in range(rings - 1):
        start = 1 + ring * segments
        next_start = start + segments
        for index in range(segments):
            nxt = (index + 1) % segments
            faces.extend(((start + index, start + nxt, next_start + nxt), (start + index, next_start + nxt, next_start + index)))
    last = 1 + (rings - 1) * segments
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((top, last + index, last + nxt))
    return Mesh(vertices, faces)


def _apple_radius(t: float, shoulder: float, top_dimple: float, bottom_dimple: float) -> float:
    base = math.sin(math.pi * min(max(t, 0.0), 1.0)) ** 0.78
    shoulder_bias = 1.0 + (shoulder - 1.0) * math.sin(math.pi * t) * (0.35 + 0.65 * t)
    dimple = 1.0 - top_dimple * math.exp(-((1.0 - t) / 0.16) ** 2) - bottom_dimple * math.exp(-(t / 0.14) ** 2)
    return max(base * shoulder_bias * dimple, 0.0)


def _polyline_edge_length(rows: list[dict[str, Any]]) -> float:
    total = 0.0
    for left, right in zip(rows, rows[1:]):
        dy = float(right["centerline_mm"]) - float(left["centerline_mm"])
        dx = float(right["half_width_right_mm"]) - float(left["half_width_right_mm"])
        total += math.hypot(dx, dy)
    return total


def _positive(value: Any, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if number > 0 else fallback
