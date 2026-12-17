from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .mesh import Mesh, Vec3, v_cross, v_dot, v_norm, v_sub


def write_multiview_face_id(
    mesh: Mesh,
    output_dir: Path,
    report_path: Path,
    *,
    view_count: int = 8,
    resolution: int = 160,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    views = []
    for view_index, direction in enumerate(_view_directions(view_count)):
        view = _project_view(mesh, view_index, direction, resolution)
        svg_name = f"face_id_view_{view_index:02d}.svg"
        _write_face_id_svg(view, output_dir / svg_name)
        view["face_id_svg"] = f"reports/multiview/{svg_name}"
        views.append(view)
    report = {
        "stage": "multiview_face_id",
        "algorithm": "orthographic-face-id-projection-v1",
        "view_count": len(views),
        "resolution": resolution,
        "source": "processed_mesh_faces",
        "outputs": {
            "view_dir": "reports/multiview",
            "face_id_report": "reports/multiview_face_id.json",
        },
        "views": views,
        "face_visibility": _face_visibility_summary(mesh, views),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def face_bbox(mesh: Mesh, face_ids: list[int]) -> dict[str, Any] | None:
    if not face_ids:
        return None
    vertex_ids = sorted({vertex_id for face_id in face_ids for vertex_id in mesh.faces[face_id]})
    vertices = [mesh.vertices[vertex_id] for vertex_id in vertex_ids]
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    lo = (min(xs), min(ys), min(zs))
    hi = (max(xs), max(ys), max(zs))
    dims = (max(hi[0] - lo[0], 1e-6), max(hi[1] - lo[1], 1e-6), max(hi[2] - lo[2], 1e-6))
    center = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    return {
        "min": _round_vec(lo),
        "max": _round_vec(hi),
        "center": _round_vec(center),
        "dimensions": _round_vec(dims),
        "max_extent": round(max(dims), 6),
    }


def face_centroid(mesh: Mesh, face_id: int) -> Vec3:
    face = mesh.faces[face_id]
    vertices = [mesh.vertices[i] for i in face]
    return (
        sum(v[0] for v in vertices) / 3,
        sum(v[1] for v in vertices) / 3,
        sum(v[2] for v in vertices) / 3,
    )


def mesh_dimensions(mesh: Mesh) -> dict[str, Any]:
    lo, hi = mesh.bounds()
    dims = (max(hi[0] - lo[0], 1e-6), max(hi[1] - lo[1], 1e-6), max(hi[2] - lo[2], 1e-6))
    center = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    return {"min": lo, "max": hi, "dimensions": dims, "center": center, "max_extent": max(dims)}


def _view_directions(view_count: int) -> list[Vec3]:
    count = max(4, view_count)
    directions = []
    for index in range(count):
        angle = math.tau * index / count
        directions.append(v_norm((math.cos(angle), math.sin(angle), 0.35)))
    directions.append((0.0, 0.0, 1.0))
    directions.append((0.0, 0.0, -1.0))
    return directions


def _project_view(mesh: Mesh, view_index: int, direction: Vec3, resolution: int) -> dict[str, Any]:
    dims = mesh_dimensions(mesh)
    center = dims["center"]
    right, up = _camera_basis(direction)
    scale = dims["max_extent"] * 0.62
    observations = []
    polygons = []
    for face_id, face in enumerate(mesh.faces):
        vertices = [mesh.vertices[i] for i in face]
        projected = [_project_vertex(v_sub(vertex, center), right, up, direction, scale, resolution) for vertex in vertices]
        normal_align = v_dot(mesh.face_normal(face_id), direction)
        visible_weight = max(0.0, normal_align) * mesh.face_area(face_id)
        xs = [point[0] for point in projected]
        ys = [point[1] for point in projected]
        depth = sum(point[2] for point in projected) / len(projected)
        observations.append({
            "face_id": face_id,
            "visible": normal_align > 0.05,
            "normal_alignment": round(normal_align, 6),
            "visible_weight": round(visible_weight, 6),
            "depth": round(depth, 6),
            "projected_bbox": {
                "x": round(min(xs), 3),
                "y": round(min(ys), 3),
                "width": round(max(xs) - min(xs), 3),
                "height": round(max(ys) - min(ys), 3),
            },
        })
        polygons.append({
            "face_id": face_id,
            "points": [(point[0], point[1]) for point in projected],
            "depth": depth,
            "visible": normal_align > 0.05,
        })
    return {
        "view_id": f"view_{view_index:02d}",
        "camera_direction": _round_vec(direction),
        "camera_up": _round_vec(up),
        "resolution": resolution,
        "face_observations": observations,
        "face_polygons": [
            {
                "face_id": int(poly["face_id"]),
                "points": [[round(float(x), 3), round(float(y), 3)] for x, y in poly["points"]],
                "depth": round(float(poly["depth"]), 6),
                "visible": bool(poly["visible"]),
            }
            for poly in polygons
        ],
        "svg_polygons": polygons,
    }


def _camera_basis(direction: Vec3) -> tuple[Vec3, Vec3]:
    world_up = (0.0, 0.0, 1.0)
    if abs(v_dot(direction, world_up)) > 0.95:
        world_up = (0.0, 1.0, 0.0)
    right = v_norm(v_cross(world_up, direction))
    up = v_norm(v_cross(direction, right))
    return right, up


def _project_vertex(relative: Vec3, right: Vec3, up: Vec3, direction: Vec3, scale: float, resolution: int) -> tuple[float, float, float]:
    x = resolution / 2 + v_dot(relative, right) / scale * resolution
    y = resolution / 2 - v_dot(relative, up) / scale * resolution
    depth = v_dot(relative, direction)
    return x, y, depth


def _write_face_id_svg(view: dict[str, Any], path: Path) -> None:
    resolution = int(view["resolution"])
    polygons = sorted(view["svg_polygons"], key=lambda item: item["depth"])
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{resolution}" height="{resolution}" viewBox="0 0 {resolution} {resolution}">',
        '<rect width="100%" height="100%" fill="#f8fafb"/>',
    ]
    for poly in polygons:
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in poly["points"])
        fill = _face_color(int(poly["face_id"]))
        opacity = "0.92" if poly["visible"] else "0.18"
        lines.append(f'<polygon points="{points}" fill="{fill}" stroke="#27333a" stroke-width="0.35" opacity="{opacity}"/>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    view.pop("svg_polygons", None)


def _face_visibility_summary(mesh: Mesh, views: list[dict[str, Any]]) -> list[dict[str, Any]]:
    visibility = [{"face_id": face_id, "visible_views": 0, "visible_weight": 0.0} for face_id in range(len(mesh.faces))]
    for view in views:
        for obs in view["face_observations"]:
            if obs["visible"]:
                entry = visibility[int(obs["face_id"])]
                entry["visible_views"] += 1
                entry["visible_weight"] += float(obs["visible_weight"])
    for entry in visibility:
        entry["visible_weight"] = round(entry["visible_weight"], 6)
    return visibility


def _face_color(face_id: int) -> str:
    value = (face_id * 2654435761) & 0xFFFFFF
    r = 80 + ((value >> 16) & 0x7F)
    g = 80 + ((value >> 8) & 0x7F)
    b = 80 + (value & 0x7F)
    return f"rgb({r},{g},{b})"


def _round_vec(values: Any) -> list[float]:
    return [round(float(value), 6) for value in values]
