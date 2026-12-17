from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]
Face = tuple[int, int, int]


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(v_dot(a, a))


def v_norm(a: Vec3) -> Vec3:
    length = v_len(a)
    if length == 0:
        return (0.0, 0.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


def distance(a: Vec3, b: Vec3) -> float:
    return v_len(v_sub(a, b))


@dataclass
class Mesh:
    vertices: list[Vec3]
    faces: list[Face]

    def bounds(self) -> tuple[Vec3, Vec3]:
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        zs = [v[2] for v in self.vertices]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def max_extent(self) -> float:
        lo, hi = self.bounds()
        return max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])

    def edge_faces(self) -> dict[tuple[int, int], list[int]]:
        edges: dict[tuple[int, int], list[int]] = {}
        for face_id, face in enumerate(self.faces):
            for edge in face_edges(face):
                edges.setdefault(edge_key(*edge), []).append(face_id)
        return edges

    def face_normal(self, face_id: int) -> Vec3:
        a, b, c = [self.vertices[i] for i in self.faces[face_id]]
        return v_norm(v_cross(v_sub(b, a), v_sub(c, a)))

    def face_area(self, face_id: int) -> float:
        a, b, c = [self.vertices[i] for i in self.faces[face_id]]
        return 0.5 * v_len(v_cross(v_sub(b, a), v_sub(c, a)))

    def edge_length(self, edge: tuple[int, int]) -> float:
        return distance(self.vertices[edge[0]], self.vertices[edge[1]])

    def validation_report(self) -> dict:
        edge_faces = self.edge_faces()
        boundary_edges = [e for e, faces in edge_faces.items() if len(faces) == 1]
        non_manifold_edges = [e for e, faces in edge_faces.items() if len(faces) > 2]
        degenerate_faces = [i for i in range(len(self.faces)) if self.face_area(i) <= 1e-10]
        tiny_edges = [e for e in edge_faces if self.edge_length(e) <= 1e-8]
        return {
            "vertices": len(self.vertices),
            "faces": len(self.faces),
            "edges": len(edge_faces),
            "boundary_edges": len(boundary_edges),
            "non_manifold_edges": len(non_manifold_edges),
            "degenerate_faces": len(degenerate_faces),
            "tiny_edges": len(tiny_edges),
            "max_extent": self.max_extent(),
            "watertight": len(boundary_edges) == 0 and len(non_manifold_edges) == 0,
        }


def edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def face_edges(face: Face) -> list[tuple[int, int]]:
    a, b, c = face
    return [(a, b), (b, c), (c, a)]


def parse_obj(text: str) -> Mesh:
    vertices: list[Vec3] = []
    faces: list[Face] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if parts[0] == "v" and len(parts) >= 4:
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f" and len(parts) >= 4:
            indices = [_parse_obj_index(part, len(vertices)) for part in parts[1:]]
            for i in range(1, len(indices) - 1):
                faces.append((indices[0], indices[i], indices[i + 1]))
    if not vertices:
        raise ValueError("OBJ has no vertices")
    if not faces:
        raise ValueError("OBJ has no faces")
    return Mesh(vertices, faces)


def read_obj(path: Path) -> Mesh:
    return parse_obj(path.read_text(encoding="utf-8", errors="replace"))


def read_mesh(path: Path) -> Mesh:
    """Read a triangular OBJ, GLB, or GLTF into the domain Mesh contract."""
    if path.suffix.lower() == ".obj":
        return read_obj(path)
    if path.suffix.lower() not in {".glb", ".gltf"}:
        raise ValueError(f"unsupported mesh format: {path.suffix or '<none>'}")

    import trimesh

    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        geometries = [geometry for geometry in loaded.geometry.values() if len(geometry.vertices) and len(geometry.faces)]
        if not geometries:
            raise ValueError(f"mesh scene has no geometry: {path}")
        loaded = trimesh.util.concatenate(geometries)
    if not isinstance(loaded, trimesh.Trimesh) or not len(loaded.vertices) or not len(loaded.faces):
        raise ValueError(f"mesh has no vertices or faces: {path}")
    vertices = [tuple(float(component) for component in vertex) for vertex in loaded.vertices]
    faces = [tuple(int(index) for index in face) for face in loaded.faces]
    if any(len(face) != 3 for face in faces):
        raise ValueError(f"mesh contains non-triangular faces: {path}")
    return Mesh(vertices=vertices, faces=faces)


def write_obj(mesh: Mesh, path: Path) -> None:
    lines = ["# lowpoly-paper generated OBJ"]
    for v in mesh.vertices:
        lines.append(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}")
    for f in mesh.faces:
        lines.append(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_obj_index(token: str, vertex_count: int) -> int:
    raw = token.split("/")[0]
    index = int(raw)
    if index < 0:
        return vertex_count + index
    return index - 1


def sample_lowpoly_house() -> str:
    return """# real sample mesh for smoke testing
v -1 -1 0
v 1 -1 0
v 1 1 0
v -1 1 0
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
v 0 -1 1.8
v 0 1 1.8
f 1 2 3 4
f 1 5 6 2
f 2 6 7 3
f 3 7 8 4
f 4 8 5 1
f 5 9 10 8
f 6 7 10 9
f 5 6 9
f 8 10 7
"""
