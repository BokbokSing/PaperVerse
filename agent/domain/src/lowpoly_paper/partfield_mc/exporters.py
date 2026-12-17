from __future__ import annotations

from pathlib import Path
import re
from typing import Sequence

import numpy as np
from PIL import Image
import trimesh

from .models import CuboidPart
from .texture import FACE_NAMES, cuboid_face_corners


def _safe_name(value: str, fallback: str) -> str:
    """Return a stable GLB/OBJ-friendly part name."""

    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("_")
    return cleaned or fallback


def _unique_part_names(parts: Sequence[CuboidPart]) -> list[str]:
    """Create unique names without mutating the source CuboidPart objects."""

    used: dict[str, int] = {}
    result: list[str] = []
    for index, part in enumerate(parts):
        base = _safe_name(part.name, f"part_{index:02d}")
        count = used.get(base, 0)
        used[base] = count + 1
        result.append(base if count == 0 else f"{base}_{count:02d}")
    return result


def _make_material(texture: Image.Image) -> trimesh.visual.material.SimpleMaterial:
    return trimesh.visual.material.SimpleMaterial(
        image=texture,
        diffuse=[255, 255, 255, 255],
        ambient=[255, 255, 255, 255],
        specular=[0, 0, 0, 255],
    )


def build_textured_part_mesh(
    part: CuboidPart,
    part_index: int,
    uv_rects: dict[tuple[int, str], tuple[float, float, float, float]],
    material: trimesh.visual.material.SimpleMaterial,
) -> trimesh.Trimesh:
    """Build one independently selectable cuboid mesh for one PartField part."""

    vertices: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []
    uvs: list[tuple[float, float]] = []

    for face in FACE_NAMES:
        base = len(vertices)
        corners = cuboid_face_corners(part, face)
        u0, v0, u1, v1 = uv_rects[(part_index, face)]
        vertices.extend(corners)
        uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
        faces.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(uvs, dtype=np.float64),
        material=material,
    )
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        visual=visual,
        process=False,
    )
    mesh.metadata.update(
        {
            "part_name": part.name,
            "segment_id": int(part.segment_id),
            "independent_part": True,
        }
    )
    return mesh


def build_textured_part_meshes(
    parts: Sequence[CuboidPart],
    uv_rects: dict[tuple[int, str], tuple[float, float, float, float]],
    texture: Image.Image,
) -> list[tuple[str, trimesh.Trimesh]]:
    """Build one textured mesh per part while sharing one texture atlas."""

    material = _make_material(texture)
    names = _unique_part_names(parts)
    return [
        (
            names[part_index],
            build_textured_part_mesh(part, part_index, uv_rects, material),
        )
        for part_index, part in enumerate(parts)
    ]


def build_textured_mesh(
    parts: Sequence[CuboidPart],
    uv_rects: dict[tuple[int, str], tuple[float, float, float, float]],
    texture: Image.Image,
) -> trimesh.Trimesh:
    """Build the legacy merged mesh.

    Kept for API compatibility. The normal GLB/OBJ exporters below now preserve
    independent parts instead of calling this function.
    """

    part_meshes = [mesh for _, mesh in build_textured_part_meshes(parts, uv_rects, texture)]
    if not part_meshes:
        raise ValueError("No parts were provided for export")
    merged = trimesh.util.concatenate(part_meshes)
    merged.metadata["independent_part"] = False
    return merged


def write_glb(
    parts: Sequence[CuboidPart],
    uv_rects: dict[tuple[int, str], tuple[float, float, float, float]],
    texture: Image.Image,
    output_path: Path,
) -> None:
    """Write one GLB containing one independently selectable node/mesh per part."""

    part_meshes = build_textured_part_meshes(parts, uv_rects, texture)
    if not part_meshes:
        raise ValueError("No parts were provided for GLB export")

    scene = trimesh.Scene(base_frame="world")
    for name, mesh in part_meshes:
        scene.add_geometry(
            mesh,
            node_name=name,
            geom_name=name,
            transform=np.eye(4, dtype=np.float64),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(scene.export(file_type="glb"))




def _points_inside_part(points: np.ndarray, part: CuboidPart, tolerance: float = 1e-8) -> np.ndarray:
    """Return a mask indicating which world-space points are inside a cuboid."""

    points = np.asarray(points, dtype=np.float64)
    local = (points - part.center) @ part.rotation
    half = np.asarray(part.size, dtype=np.float64) / 2.0 + tolerance
    return np.all(np.abs(local) <= half, axis=1)


def _cuboid_world_corners(part: CuboidPart) -> np.ndarray:
    half = np.asarray(part.size, dtype=np.float64) / 2.0
    local = np.asarray(
        [[x, y, z] for x in (-half[0], half[0]) for y in (-half[1], half[1]) for z in (-half[2], half[2])],
        dtype=np.float64,
    )
    return trimesh.transform_points(local, part.transform)


def _rect_union_covers(rects: list[tuple[float, float, float, float]], width: float, height: float, tol: float) -> bool:
    """Exactly test whether axis-aligned rectangles cover the whole target rectangle."""

    if not rects:
        return False
    xs = [0.0, width]
    ys = [0.0, height]
    clipped: list[tuple[float, float, float, float]] = []
    for x0, y0, x1, y1 in rects:
        x0, x1 = max(0.0, x0), min(width, x1)
        y0, y1 = max(0.0, y0), min(height, y1)
        if x1 - x0 <= tol or y1 - y0 <= tol:
            continue
        clipped.append((x0, y0, x1, y1))
        xs.extend((x0, x1))
        ys.extend((y0, y1))
    if not clipped:
        return False

    xs = sorted(set(round(v / tol) * tol if tol > 0 else v for v in xs))
    ys = sorted(set(round(v / tol) * tol if tol > 0 else v for v in ys))
    for xa, xb in zip(xs[:-1], xs[1:]):
        if xb - xa <= tol:
            continue
        cx = (xa + xb) * 0.5
        for ya, yb in zip(ys[:-1], ys[1:]):
            if yb - ya <= tol:
                continue
            cy = (ya + yb) * 0.5
            if not any(x0 - tol <= cx <= x1 + tol and y0 - tol <= cy <= y1 + tol for x0, y0, x1, y1 in clipped):
                return False
    return True


def _face_is_fully_hidden(
    part_index: int,
    part: CuboidPart,
    face: str,
    parts: Sequence[CuboidPart],
    samples_per_axis: int = 17,
) -> bool:
    """Return True only when the entire face is covered by other cuboids.

    For AABB/shared-axis cuboids this uses an exact 2D rectangle-union test, so a
    face covered by one or several neighbouring boxes is removed. For arbitrary
    OBB layouts it falls back to dense conservative sampling.
    """

    corners = np.asarray(cuboid_face_corners(part, face), dtype=np.float64)
    p0, p1, p2, p3 = corners
    u_vec = p1 - p0
    v_vec = p3 - p0
    width = float(np.linalg.norm(u_vec))
    height = float(np.linalg.norm(v_vec))
    if width <= 1e-12 or height <= 1e-12:
        return False
    u_hat = u_vec / width
    v_hat = v_vec / height
    normal = np.cross(u_hat, v_hat)
    normal /= max(float(np.linalg.norm(normal)), 1e-12)

    model_scale = max(float(np.max(np.asarray(p.size, dtype=np.float64))) for p in parts)
    tol = max(model_scale * 1e-7, 1e-9)
    plane = float(np.dot(p0, normal))
    coverage: list[tuple[float, float, float, float]] = []
    exact_parallel = True

    for other_index, other in enumerate(parts):
        if other_index == part_index:
            continue
        other_axes = np.asarray(other.rotation, dtype=np.float64)
        align = np.abs(np.asarray([[np.dot(u_hat, other_axes[:, j]) for j in range(3)],
                                   [np.dot(v_hat, other_axes[:, j]) for j in range(3)],
                                   [np.dot(normal, other_axes[:, j]) for j in range(3)]]))
        if not np.all(np.max(align, axis=1) > 1.0 - 1e-6):
            exact_parallel = False
            continue

        oc = _cuboid_world_corners(other)
        nvals = oc @ normal
        # The other cuboid must touch/cross the face plane and extend to the
        # outward side. This identifies an internal interface rather than a
        # cuboid merely behind the current face.
        if float(np.min(nvals)) > plane + tol or float(np.max(nvals)) < plane + tol:
            continue
        x = (oc - p0) @ u_hat
        y = (oc - p0) @ v_hat
        x0, x1 = float(np.min(x)), float(np.max(x))
        y0, y1 = float(np.min(y)), float(np.max(y))
        if x1 >= -tol and x0 <= width + tol and y1 >= -tol and y0 <= height + tol:
            coverage.append((x0, y0, x1, y1))

    if coverage and _rect_union_covers(coverage, width, height, tol):
        return True

    # Generic OBB fallback: sample the face itself and a tiny point immediately
    # outside it. Both are checked to handle touching and slightly overlapping boxes.
    coords = np.linspace(0.0, 1.0, max(3, samples_per_axis))
    samples = np.asarray([
        (1.0-u)*(1.0-v)*p0 + u*(1.0-v)*p1 + u*v*p2 + (1.0-u)*v*p3
        for u in coords for v in coords
    ], dtype=np.float64)
    probes = np.vstack((samples, samples + normal[None, :] * tol))
    covered = np.zeros(len(samples), dtype=bool)
    for other_index, other in enumerate(parts):
        if other_index == part_index:
            continue
        on_plane = _points_inside_part(samples, other, tolerance=tol)
        outside = _points_inside_part(samples + normal[None, :] * tol, other, tolerance=tol)
        covered |= on_plane & outside
        if np.all(covered):
            return True
    return False

def _visible_faces(parts: Sequence[CuboidPart], surface_only: bool) -> dict[int, list[str]]:
    if not surface_only:
        return {index: list(FACE_NAMES) for index in range(len(parts))}
    return {
        index: [
            face for face in FACE_NAMES
            if not _face_is_fully_hidden(index, part, face, parts)
        ]
        for index, part in enumerate(parts)
    }



def _is_axis_aligned_part(part: CuboidPart, atol: float = 1e-6) -> bool:
    """Return True when the cuboid axes are aligned to world XYZ (sign/permutation allowed)."""
    r = np.asarray(part.rotation, dtype=np.float64)
    a = np.abs(r)
    return bool(
        np.allclose(a.sum(axis=0), 1.0, atol=atol)
        and np.allclose(a.sum(axis=1), 1.0, atol=atol)
        and np.all((a < atol) | (np.abs(a - 1.0) < atol))
    )


def _aabb_bounds(part: CuboidPart) -> tuple[np.ndarray, np.ndarray]:
    corners = _cuboid_world_corners(part)
    return corners.min(axis=0), corners.max(axis=0)


def _find_source_face_for_patch(
    parts: Sequence[CuboidPart],
    axis: int,
    sign: int,
    plane: float,
    center: np.ndarray,
    tol: float,
) -> tuple[int, str]:
    """Find a cuboid face that owns an exposed union patch."""
    normal = np.zeros(3, dtype=np.float64)
    normal[axis] = float(sign)
    best = None
    best_area = float('inf')
    for i, part in enumerate(parts):
        lo, hi = _aabb_bounds(part)
        boundary = hi[axis] if sign > 0 else lo[axis]
        if abs(boundary - plane) > tol:
            continue
        other_axes = [a for a in range(3) if a != axis]
        if not all(lo[a] - tol <= center[a] <= hi[a] + tol for a in other_axes):
            continue
        # Map world normal to the cuboid's named local face.
        dots = np.asarray(part.rotation, dtype=np.float64).T @ normal
        local_axis = int(np.argmax(np.abs(dots)))
        local_sign = 1 if dots[local_axis] >= 0 else -1
        face = ("+" if local_sign > 0 else "-") + "XYZ"[local_axis]
        area = float(np.prod(np.delete(hi - lo, axis)))
        if area < best_area:
            best = (i, face)
            best_area = area
    if best is None:
        raise RuntimeError(f"Unable to map exposed patch at axis={axis}, sign={sign}, plane={plane}")
    return best


def _patch_uvs(
    part: CuboidPart,
    face: str,
    points: np.ndarray,
    uv_rect: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Map split union-surface vertices into the original face atlas rectangle."""
    fc = np.asarray(cuboid_face_corners(part, face), dtype=np.float64)
    p0, p1, _, p3 = fc
    uvec, vvec = p1 - p0, p3 - p0
    ulen2, vlen2 = float(np.dot(uvec, uvec)), float(np.dot(vvec, vvec))
    u0, v0, u1, v1 = uv_rect
    result = []
    for point in points:
        rel = point - p0
        u = float(np.dot(rel, uvec) / max(ulen2, 1e-30))
        v = float(np.dot(rel, vvec) / max(vlen2, 1e-30))
        result.append((u0 + u * (u1 - u0), v0 + v * (v1 - v0)))
    return result


def _greedy_rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Cover a boolean 2D mask with non-overlapping axis-aligned rectangles.

    Returns (row0, row1, col0, col1), with the upper bounds exclusive.
    """
    work = np.asarray(mask, dtype=bool).copy()
    rectangles: list[tuple[int, int, int, int]] = []
    rows, cols = work.shape
    for r0 in range(rows):
        for c0 in range(cols):
            if not work[r0, c0]:
                continue
            c1 = c0
            while c1 < cols and work[r0, c1]:
                c1 += 1
            r1 = r0 + 1
            while r1 < rows and np.all(work[r1, c0:c1]):
                r1 += 1
            work[r0:r1, c0:c1] = False
            rectangles.append((r0, r1, c0, c1))
    return rectangles


def _write_aabb_union_surface_obj(
    parts: Sequence[CuboidPart],
    uv_rects: dict[tuple[int, str], tuple[float, float, float, float]],
    obj_path: Path,
    mtl_filename: str,
) -> None:
    """Write a conforming rectilinear quad-only shell for AABB cuboids.

    The cuboids are unioned on their exact boundary-coordinate grid. Internal
    faces are removed. Exposed cells stay on the atomic global grid so adjacent
    planes share identical edge segments instead of producing T-junctions.
    Every OBJ ``f`` record has exactly four vertices, so no diagonal triangle
    edges are written.
    """
    if not parts:
        raise ValueError("No parts were provided for export")
    if not all(_is_axis_aligned_part(p) for p in parts):
        raise ValueError("Quad-only surface OBJ requires --fit-mode aabb")

    bounds = [_aabb_bounds(p) for p in parts]
    scale = max(float(np.max(hi - lo)) for lo, hi in bounds)
    tol = max(scale * 1e-7, 1e-9)

    def unique_coords(values: list[float]) -> np.ndarray:
        values = sorted(values)
        out: list[float] = []
        for value in values:
            if not out or abs(value - out[-1]) > tol:
                out.append(value)
            else:
                out[-1] = (out[-1] + value) * 0.5
        return np.asarray(out, dtype=np.float64)

    coords = [unique_coords([v for lo, hi in bounds for v in (lo[a], hi[a])]) for a in range(3)]
    nx, ny, nz = (len(c) - 1 for c in coords)
    dims = (nx, ny, nz)
    occupied = np.zeros(dims, dtype=bool)
    centers = [(c[:-1] + c[1:]) * 0.5 for c in coords]
    for ix, x in enumerate(centers[0]):
        for iy, y in enumerate(centers[1]):
            for iz, z in enumerate(centers[2]):
                point = np.array([x, y, z], dtype=np.float64)
                occupied[ix, iy, iz] = any(
                    np.all(point >= lo - tol) and np.all(point <= hi + tol)
                    for lo, hi in bounds
                )

    lines = [
        "# PartField exact AABB union surface",
        "# Quad-only rectilinear shell for Blender Export Paper Model.",
        "# Partial and fully covered internal faces removed; conforming atomic grid retained.",
        f"mtllib {mtl_filename}",
        "s off",
        "o union_surface",
        "g union_surface",
        "usemtl mc_material",
    ]
    # OBJ topology must share identical world-space vertices globally.
    # UV coordinates remain face-local because atlas seams may differ across faces.
    vertex_indices: dict[tuple[int, int, int], int] = {}
    vertex_values: list[np.ndarray] = []
    uv_offset = 1
    emitted_quads = 0

    quant_step = max(tol, 1e-12)

    def vertex_index(point: np.ndarray) -> int:
        key = tuple(int(round(float(value) / quant_step)) for value in point)
        existing = vertex_indices.get(key)
        if existing is not None:
            return existing
        index = len(vertex_values) + 1
        vertex_indices[key] = index
        vertex_values.append(np.asarray(point, dtype=np.float64).copy())
        return index

    # Process one world-axis direction and one grid plane at a time.
    for axis in range(3):
        plane_axes = [a for a in range(3) if a != axis]
        a0, a1 = plane_axes
        for sign in (-1, +1):
            plane_count = dims[axis] + 1
            for plane_index in range(plane_count):
                # Cells on this plane are indexed on the other two axes.
                shape = (dims[a0], dims[a1])
                owner = np.full(shape + (2,), -1, dtype=np.int64)
                exposed = np.zeros(shape, dtype=bool)

                for i0 in range(dims[a0]):
                    for i1 in range(dims[a1]):
                        cell = [0, 0, 0]
                        cell[a0] = i0
                        cell[a1] = i1
                        if sign < 0:
                            inside_axis = plane_index
                            if inside_axis >= dims[axis]:
                                continue
                            cell[axis] = inside_axis
                            neighbor_axis = inside_axis - 1
                        else:
                            inside_axis = plane_index - 1
                            if inside_axis < 0:
                                continue
                            cell[axis] = inside_axis
                            neighbor_axis = inside_axis + 1
                        if not occupied[tuple(cell)]:
                            continue
                        neighbor_inside = 0 <= neighbor_axis < dims[axis]
                        if neighbor_inside:
                            neighbor = cell.copy()
                            neighbor[axis] = neighbor_axis
                            if occupied[tuple(neighbor)]:
                                continue

                        plane_value = coords[axis][plane_index]
                        center = np.zeros(3, dtype=np.float64)
                        center[axis] = plane_value
                        center[a0] = (coords[a0][i0] + coords[a0][i0 + 1]) * 0.5
                        center[a1] = (coords[a1][i1] + coords[a1][i1 + 1]) * 0.5
                        part_index, face = _find_source_face_for_patch(
                            parts, axis, sign, plane_value, center, tol
                        )
                        face_index = FACE_NAMES.index(face)
                        exposed[i0, i1] = True
                        owner[i0, i1] = (part_index, face_index)

                # Keep every exposed global-grid cell atomic. Greedy coplanar
                # merging creates T-junctions where a large face meets several
                # smaller faces on an orthogonal plane; those look closed but
                # are topologically open to manifold validators and unfold tools.
                keys = sorted({tuple(v) for v in owner[exposed]})
                for part_index, face_index in keys:
                    key_mask = exposed & (owner[..., 0] == part_index) & (owner[..., 1] == face_index)
                    face = FACE_NAMES[int(face_index)]
                    for r0, c0 in np.argwhere(key_mask):
                        r1 = int(r0) + 1
                        c1 = int(c0) + 1
                        plane_value = coords[axis][plane_index]
                        low0, high0 = coords[a0][r0], coords[a0][r1]
                        low1, high1 = coords[a1][c0], coords[a1][c1]
                        raw: list[np.ndarray] = []
                        for q0, q1 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                            point = np.zeros(3, dtype=np.float64)
                            point[axis] = plane_value
                            point[a0] = high0 if q0 else low0
                            point[a1] = high1 if q1 else low1
                            raw.append(point)
                        points = np.asarray(raw, dtype=np.float64)
                        desired_normal = np.zeros(3, dtype=np.float64)
                        desired_normal[axis] = float(sign)
                        if float(np.dot(np.cross(points[1] - points[0], points[2] - points[0]), desired_normal)) < 0.0:
                            points = points[[0, 3, 2, 1]]

                        patch_uv = _patch_uvs(
                            parts[int(part_index)],
                            face,
                            points,
                            uv_rects[(int(part_index), face)],
                        )
                        lines.append(f"# source_part={part_index} source_face={face}")
                        v = [vertex_index(point) for point in points]
                        for uv in patch_uv:
                            lines.append(f"vt {uv[0]:.8f} {uv[1]:.8f}")
                        t = [uv_offset + i for i in range(4)]
                        lines.append(
                            f"f {v[0]}/{t[0]} {v[1]}/{t[1]} {v[2]}/{t[2]} {v[3]}/{t[3]}"
                        )
                        uv_offset += 4
                        emitted_quads += 1

    # Insert the pooled vertex table before texture coordinates and faces.
    vertex_lines = [
        f"v {point[0]:.8f} {point[1]:.8f} {point[2]:.8f}"
        for point in vertex_values
    ]
    first_payload = next((i for i, line in enumerate(lines) if line.startswith("# source_part=")), len(lines))
    lines[first_payload:first_payload] = vertex_lines
    lines.insert(3, f"# shared_vertices={len(vertex_values)} merged_quads={emitted_quads} triangles=0")
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def _write_obj_file(
    parts: Sequence[CuboidPart],
    uv_rects: dict[tuple[int, str], tuple[float, float, float, float]],
    obj_path: Path,
    mtl_filename: str,
    *,
    surface_only: bool = False,
) -> None:
    names = _unique_part_names(parts)
    visible = _visible_faces(parts, surface_only=surface_only)
    lines = [
        "# PartField Minecraft-style cuboid model",
        "# Internal fully-covered cuboid faces removed." if surface_only else "# All cuboid faces retained.",
        f"mtllib {mtl_filename}",
        "s off",
    ]
    vertex_offset = 1
    uv_offset = 1

    for part_index, (part, name) in enumerate(zip(parts, names)):
        lines.extend(["", f"# segment_id={int(part.segment_id)} source_name={part.name}", f"o {name}", f"g {name}", "usemtl mc_material"])
        for face in visible[part_index]:
            corners = cuboid_face_corners(part, face)
            u0, v0, u1, v1 = uv_rects[(part_index, face)]
            face_uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for vertex in corners:
                lines.append(f"v {vertex[0]:.8f} {vertex[1]:.8f} {vertex[2]:.8f}")
            for uv in face_uvs:
                lines.append(f"vt {uv[0]:.8f} {uv[1]:.8f}")
            v = [vertex_offset + i for i in range(4)]
            t = [uv_offset + i for i in range(4)]
            lines.append(f"f {v[0]}/{t[0]} {v[1]}/{t[1]} {v[2]}/{t[2]}")
            lines.append(f"f {v[0]}/{t[0]} {v[2]}/{t[2]} {v[3]}/{t[3]}")
            vertex_offset += 4
            uv_offset += 4

    obj_path.parent.mkdir(parents=True, exist_ok=True)
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_obj(
    parts: Sequence[CuboidPart],
    uv_rects: dict[tuple[int, str], tuple[float, float, float, float]],
    obj_path: Path,
    mtl_filename: str,
    *,
    surface_only: bool = False,
) -> None:
    """Write one merged OBJ, optionally culling fully covered internal faces."""

    if surface_only:
        _write_aabb_union_surface_obj(parts, uv_rects, obj_path, mtl_filename)
    else:
        _write_obj_file(parts, uv_rects, obj_path, mtl_filename, surface_only=False)


def write_split_objs(
    parts: Sequence[CuboidPart],
    uv_rects: dict[tuple[int, str], tuple[float, float, float, float]],
    output_dir: Path,
    mtl_filename: str = "../mc_model.mtl",
) -> list[Path]:
    """Write one OBJ file per PartField cuboid."""

    output_dir.mkdir(parents=True, exist_ok=True)
    names = _unique_part_names(parts)
    outputs: list[Path] = []
    for index, (part, name) in enumerate(zip(parts, names)):
        path = output_dir / f"{name}.obj"
        local_uvs = {(0, face): uv_rects[(index, face)] for face in FACE_NAMES}
        _write_obj_file([part], local_uvs, path, mtl_filename, surface_only=False)
        outputs.append(path)
    return outputs


def write_mtl(output_path: Path, texture_filename: str) -> None:
    output_path.write_text(
        f"""# PartField MC material
newmtl mc_material
Ka 1.000000 1.000000 1.000000
Kd 1.000000 1.000000 1.000000
Ks 0.000000 0.000000 0.000000
d 1.000000
illum 1
map_Kd {texture_filename}
""",
        encoding="utf-8",
    )
