from __future__ import annotations

import math
from typing import Any

from .gore_apple import make_deformed_gore_apple_mesh
from .mesh import Face, Mesh, Vec3


def build_primitive_mesh(node: dict[str, Any]) -> Mesh:
    primitive = node.get("primitive", "oval_polyhedron")
    params = node.get("parameters", {})
    center = _vec(params.get("center", [0, 0, 0]))
    width = _positive(params.get("width", 1.0))
    depth = _positive(params.get("depth", width))
    height = _positive(params.get("height", width))
    if primitive == "box":
        return make_box(center, width, depth, height)
    if primitive == "prism":
        return make_prism(center, params.get("sides", 6), max(width, depth) / 2, height)
    if primitive == "cylinder":
        return make_prism(center, params.get("sides", 10), max(width, depth) / 2, height)
    if primitive == "cone":
        return make_frustum(center, params.get("sides", 10), params.get("bottom_radius", max(width, depth) / 2), 0.0, height)
    if primitive == "truncated_cone":
        return make_frustum(
            center,
            params.get("sides", 10),
            params.get("bottom_radius", max(width, depth) / 2),
            params.get("top_radius", max(width, depth) * 0.28),
            height,
        )
    if primitive == "oval_polyhedron":
        deformation = params.get("deformation_model", {})
        if deformation.get("model_id") == "deformable_gore_apple_body":
            return make_deformed_gore_apple_mesh(deformation)
        if params.get("radial_profile"):
            return make_profiled_oval_polyhedron(
                center,
                width,
                depth,
                height,
                params["radial_profile"],
                params.get("segments", 10),
            )
        return make_oval_polyhedron(center, width, depth, height, params.get("segments", 10), params.get("rings", 4))
    if primitive == "dome":
        return make_dome(center, max(width, depth) / 2, height, params.get("segments", 10), params.get("rings", 3))
    if primitive == "strip":
        return make_box(center, width, depth, height)
    if primitive == "leaf_plate":
        return make_leaf_plate_set(center, width, depth, height, params.get("plane", "xy"), params.get("count", 1), params.get("spacing", width * 0.65))
    if primitive == "flat_applique":
        return make_disc_plate_set(center, max(width, depth) / 2, height, params.get("sides", 12), params.get("plane", "xy"), params.get("count", 1), params.get("spacing", width * 1.35))
    if primitive == "layer_stack":
        return make_layer_stack(center, width, depth, height)
    if primitive == "base_stand":
        return make_base_stand(center, width, depth, height)
    return make_oval_polyhedron(center, width, depth, height, 8, 3)


def combine_meshes(meshes: list[Mesh]) -> Mesh:
    vertices: list[Vec3] = []
    faces: list[Face] = []
    for mesh in meshes:
        offset = len(vertices)
        vertices.extend(mesh.vertices)
        faces.extend((a + offset, b + offset, c + offset) for a, b, c in mesh.faces)
    if not vertices or not faces:
        raise ValueError("no primitive meshes were generated")
    return Mesh(vertices, faces)


def make_box(center: Vec3, width: float, depth: float, height: float) -> Mesh:
    cx, cy, cz = center
    x = width / 2
    y = depth / 2
    z = height / 2
    vertices = [
        (cx - x, cy - y, cz - z),
        (cx + x, cy - y, cz - z),
        (cx + x, cy + y, cz - z),
        (cx - x, cy + y, cz - z),
        (cx - x, cy - y, cz + z),
        (cx + x, cy - y, cz + z),
        (cx + x, cy + y, cz + z),
        (cx - x, cy + y, cz + z),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 0, 4), (3, 4, 7),
    ]
    return Mesh(vertices, faces)


def make_prism(center: Vec3, sides: int, radius: float, height: float) -> Mesh:
    return make_frustum(center, sides, radius, radius, height)


def make_frustum(center: Vec3, sides: int, bottom_radius: float, top_radius: float, height: float) -> Mesh:
    sides = max(3, int(sides))
    bottom_radius = _positive(bottom_radius)
    top_radius = max(float(top_radius), 0.0)
    if top_radius <= 1e-6:
        top_radius = bottom_radius * 0.035
    cx, cy, cz = center
    vertices: list[Vec3] = []
    for z, radius in ((cz - height / 2, bottom_radius), (cz + height / 2, top_radius)):
        for index in range(sides):
            angle = math.tau * index / sides
            vertices.append((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius, z))
    bottom_center = len(vertices)
    vertices.append((cx, cy, cz - height / 2))
    top_center = len(vertices)
    vertices.append((cx, cy, cz + height / 2))
    faces: list[Face] = []
    for index in range(sides):
        nxt = (index + 1) % sides
        b0, b1 = index, nxt
        t0, t1 = sides + index, sides + nxt
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))
        faces.append((bottom_center, b1, b0))
        faces.append((top_center, t0, t1))
    return Mesh(vertices, faces)


def make_oval_polyhedron(center: Vec3, width: float, depth: float, height: float, segments: int, rings: int) -> Mesh:
    segments = max(6, int(segments))
    rings = max(3, int(rings))
    cx, cy, cz = center
    rx, ry, rz = width / 2, depth / 2, height / 2
    vertices: list[Vec3] = [(cx, cy, cz + rz)]
    for ring in range(1, rings + 1):
        phi = math.pi * ring / (rings + 1)
        z = cz + math.cos(phi) * rz
        ring_scale = math.sin(phi)
        for index in range(segments):
            angle = math.tau * index / segments
            vertices.append((cx + math.cos(angle) * rx * ring_scale, cy + math.sin(angle) * ry * ring_scale, z))
    bottom = len(vertices)
    vertices.append((cx, cy, cz - rz))
    faces: list[Face] = []
    first_ring = 1
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((0, first_ring + index, first_ring + nxt))
    for ring in range(rings - 1):
        start = 1 + ring * segments
        next_start = start + segments
        for index in range(segments):
            nxt = (index + 1) % segments
            faces.append((start + index, next_start + index, next_start + nxt))
            faces.append((start + index, next_start + nxt, start + nxt))
    last_ring = 1 + (rings - 1) * segments
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((bottom, last_ring + nxt, last_ring + index))
    return Mesh(vertices, faces)


def make_profiled_oval_polyhedron(
    center: Vec3,
    width: float,
    depth: float,
    height: float,
    radial_profile: list[dict[str, Any]],
    segments: int,
) -> Mesh:
    """Build a watertight faceted volume from measured, normalized Z bands."""

    segments = max(6, int(segments))
    rows = sorted(
        (
            {
                "z": float(row.get("z", 0.0)),
                "rx": max(0.0, float(row.get("rx", 0.0))),
                "ry": max(0.0, float(row.get("ry", 0.0))),
                "x_offset": float(row.get("x_offset", 0.0)),
                "y_offset": float(row.get("y_offset", 0.0)),
            }
            for row in radial_profile
            if isinstance(row, dict)
        ),
        key=lambda row: row["z"],
    )
    if len(rows) < 4:
        return make_oval_polyhedron(center, width, depth, height, segments, 4)

    cx, cy, cz = center
    half_width, half_depth, half_height = width / 2, depth / 2, height / 2
    bottom = rows[0]
    top = rows[-1]
    vertices: list[Vec3] = [
        (
            cx + bottom["x_offset"] * half_width,
            cy + bottom["y_offset"] * half_depth,
            cz + bottom["z"] * half_height,
        )
    ]
    interior = rows[1:-1]
    for row in interior:
        for index in range(segments):
            angle = math.tau * index / segments
            vertices.append(
                (
                    cx + (row["x_offset"] + math.cos(angle) * row["rx"]) * half_width,
                    cy + (row["y_offset"] + math.sin(angle) * row["ry"]) * half_depth,
                    cz + row["z"] * half_height,
                )
            )
    top_index = len(vertices)
    vertices.append(
        (
            cx + top["x_offset"] * half_width,
            cy + top["y_offset"] * half_depth,
            cz + top["z"] * half_height,
        )
    )

    faces: list[Face] = []
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((0, 1 + nxt, 1 + index))
    for ring in range(len(interior) - 1):
        start = 1 + ring * segments
        next_start = start + segments
        for index in range(segments):
            nxt = (index + 1) % segments
            faces.append((start + index, start + nxt, next_start + nxt))
            faces.append((start + index, next_start + nxt, next_start + index))
    last_ring = 1 + (len(interior) - 1) * segments
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((top_index, last_ring + index, last_ring + nxt))
    return Mesh(vertices, faces)


def make_dome(center: Vec3, radius: float, height: float, segments: int, rings: int) -> Mesh:
    segments = max(6, int(segments))
    rings = max(2, int(rings))
    cx, cy, cz = center
    base_z = cz - height / 2
    top_z = cz + height / 2
    vertices: list[Vec3] = [(cx, cy, top_z)]
    for ring in range(1, rings + 1):
        t = ring / rings
        z = top_z - height * t
        r = radius * math.sin(t * math.pi / 2)
        for index in range(segments):
            angle = math.tau * index / segments
            vertices.append((cx + math.cos(angle) * r, cy + math.sin(angle) * r, z))
    base_center = len(vertices)
    vertices.append((cx, cy, base_z))
    faces: list[Face] = []
    for index in range(segments):
        faces.append((0, 1 + index, 1 + (index + 1) % segments))
    for ring in range(rings - 1):
        start = 1 + ring * segments
        next_start = start + segments
        for index in range(segments):
            nxt = (index + 1) % segments
            faces.append((start + index, next_start + index, next_start + nxt))
            faces.append((start + index, next_start + nxt, start + nxt))
    base_ring = 1 + (rings - 1) * segments
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((base_center, base_ring + nxt, base_ring + index))
    return Mesh(vertices, faces)


def make_leaf_plate_set(center: Vec3, width: float, depth: float, thickness: float, plane: str, count: int, spacing: float) -> Mesh:
    count = max(1, int(count))
    if count == 1:
        return make_leaf_plate(center, width, depth, thickness, plane)
    cx, cy, cz = center
    meshes = []
    for index in range(count):
        offset = (index - (count - 1) / 2) * spacing
        if plane == "yz":
            child_center = (cx, cy + offset, cz)
        else:
            child_center = (cx + offset, cy, cz)
        meshes.append(make_leaf_plate(child_center, width, depth, thickness, plane))
    return combine_meshes(meshes)


def make_leaf_plate(center: Vec3, width: float, depth: float, thickness: float, plane: str = "xy") -> Mesh:
    cx, cy, cz = center
    x = width / 2
    y = max(depth / 2, width * 0.12)
    z = thickness / 2
    if plane == "xz":
        vertices = [
            (cx, cy - z, cz - y),
            (cx + x, cy - z, cz),
            (cx, cy - z, cz + y),
            (cx - x, cy - z, cz),
            (cx, cy + z, cz - y),
            (cx + x, cy + z, cz),
            (cx, cy + z, cz + y),
            (cx - x, cy + z, cz),
        ]
    elif plane == "yz":
        vertices = [
            (cx - z, cy, cz - y),
            (cx - z, cy + x, cz),
            (cx - z, cy, cz + y),
            (cx - z, cy - x, cz),
            (cx + z, cy, cz - y),
            (cx + z, cy + x, cz),
            (cx + z, cy, cz + y),
            (cx + z, cy - x, cz),
        ]
    else:
        vertices = [
            (cx, cy - y, cz - z),
            (cx + x, cy, cz - z),
            (cx, cy + y, cz - z),
            (cx - x, cy, cz - z),
            (cx, cy - y, cz + z),
            (cx + x, cy, cz + z),
            (cx, cy + y, cz + z),
            (cx - x, cy, cz + z),
        ]
    faces = [
        (0, 1, 2), (0, 2, 3),
        (4, 6, 5), (4, 7, 6),
        (0, 4, 5), (0, 5, 1),
        (1, 5, 6), (1, 6, 2),
        (2, 6, 7), (2, 7, 3),
        (3, 7, 4), (3, 4, 0),
    ]
    return Mesh(vertices, faces)


def make_disc_plate_set(center: Vec3, radius: float, thickness: float, sides: int, plane: str, count: int, spacing: float) -> Mesh:
    count = max(1, int(count))
    if count == 1:
        return make_disc_plate(center, radius, thickness, sides, plane)
    cx, cy, cz = center
    meshes = []
    for index in range(count):
        offset = (index - (count - 1) / 2) * spacing
        if plane == "yz":
            child_center = (cx, cy + offset, cz)
        else:
            child_center = (cx + offset, cy, cz)
        meshes.append(make_disc_plate(child_center, radius, thickness, sides, plane))
    return combine_meshes(meshes)


def make_disc_plate(center: Vec3, radius: float, thickness: float, sides: int, plane: str = "xy") -> Mesh:
    sides = max(6, int(sides))
    radius = _positive(radius)
    thickness = _positive(thickness)
    cx, cy, cz = center
    vertices: list[Vec3] = []
    for side_offset in (-thickness / 2, thickness / 2):
        for index in range(sides):
            angle = math.tau * index / sides
            a = math.cos(angle) * radius
            b = math.sin(angle) * radius
            if plane == "xz":
                vertices.append((cx + a, cy + side_offset, cz + b))
            elif plane == "yz":
                vertices.append((cx + side_offset, cy + a, cz + b))
            else:
                vertices.append((cx + a, cy + b, cz + side_offset))
    center_a = len(vertices)
    if plane == "xz":
        vertices.append((cx, cy - thickness / 2, cz))
        center_b = len(vertices)
        vertices.append((cx, cy + thickness / 2, cz))
    elif plane == "yz":
        vertices.append((cx - thickness / 2, cy, cz))
        center_b = len(vertices)
        vertices.append((cx + thickness / 2, cy, cz))
    else:
        vertices.append((cx, cy, cz - thickness / 2))
        center_b = len(vertices)
        vertices.append((cx, cy, cz + thickness / 2))
    faces: list[Face] = []
    for index in range(sides):
        nxt = (index + 1) % sides
        a0, a1 = index, nxt
        b0, b1 = sides + index, sides + nxt
        faces.append((a0, a1, b1))
        faces.append((a0, b1, b0))
        faces.append((center_a, a1, a0))
        faces.append((center_b, b0, b1))
    return Mesh(vertices, faces)


def make_layer_stack(center: Vec3, width: float, depth: float, thickness: float) -> Mesh:
    cx, cy, cz = center
    meshes = [
        make_leaf_plate((cx, cy, cz - thickness), width, depth, thickness),
        make_leaf_plate((cx - width * 0.18, cy + depth * 0.08, cz), width * 0.82, depth * 0.82, thickness),
        make_leaf_plate((cx + width * 0.18, cy - depth * 0.08, cz + thickness), width * 0.82, depth * 0.82, thickness),
    ]
    return combine_meshes(meshes)


def make_base_stand(center: Vec3, width: float, depth: float, height: float) -> Mesh:
    cx, cy, cz = center
    return combine_meshes([
        make_box((cx, cy, cz), width, max(depth * 0.16, height), height),
        make_box((cx, cy, cz), max(width * 0.16, height), depth, height),
    ])


def _vec(value: Any) -> Vec3:
    values = list(value)
    return float(values[0]), float(values[1]), float(values[2])


def _positive(value: Any) -> float:
    return max(float(value), 1e-5)
