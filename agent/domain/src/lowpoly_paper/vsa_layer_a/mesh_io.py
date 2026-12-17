"""Repository-independent GLB admission and geometry output helpers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import trimesh


@dataclass(frozen=True)
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _joined_scene_mesh(path: Path) -> MeshData:
    loaded = trimesh.load(path, force="scene", process=False)
    if not isinstance(loaded, trimesh.Scene):
        loaded = trimesh.Scene(loaded)
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for node_name in loaded.graph.nodes_geometry:
        transform, geometry_name = loaded.graph[node_name]
        geometry = loaded.geometry[str(geometry_name)]
        part_vertices = np.asarray(geometry.vertices, dtype=np.float64)
        homogeneous = np.column_stack((part_vertices, np.ones(len(part_vertices))))
        part_vertices = (homogeneous @ np.asarray(transform, dtype=np.float64).T)[:, :3]
        part_faces = np.asarray(geometry.faces, dtype=np.int64)
        if part_faces.ndim != 2 or part_faces.shape[1] != 3:
            raise ValueError(f"non-triangle primitive in GLB node {node_name}")
        vertices.append(part_vertices)
        faces.append(part_faces + offset)
        offset += len(part_vertices)
    if not vertices:
        raise ValueError("GLB contains no triangle mesh nodes")
    joined_vertices = np.vstack(vertices)
    joined_faces = np.vstack(faces)
    if not np.isfinite(joined_vertices).all():
        raise ValueError("GLB geometry contains non-finite coordinates")
    return MeshData(joined_vertices, joined_faces)


def exact_float32_weld(mesh: MeshData) -> tuple[MeshData, dict[str, Any]]:
    """Weld UV-split vertices without changing ordered triangle coordinates."""

    key_to_index: dict[bytes, int] = {}
    welded_vertices: list[np.ndarray] = []
    old_to_new = np.empty(len(mesh.vertices), dtype=np.int64)
    for index, point in enumerate(np.asarray(mesh.vertices, dtype=np.float64)):
        key = np.asarray(point, dtype="<f4").tobytes()
        welded = key_to_index.get(key)
        if welded is None:
            welded = len(welded_vertices)
            key_to_index[key] = welded
            welded_vertices.append(point.copy())
        old_to_new[index] = welded
    vertices = np.asarray(welded_vertices, dtype=np.float64)
    faces = old_to_new[np.asarray(mesh.faces, dtype=np.int64)]
    ordered_coordinates_identical = np.array_equal(
        np.asarray(mesh.vertices, dtype=np.float64)[mesh.faces], vertices[faces]
    )
    degenerate = int(
        np.sum(np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0, axis=1))
    )
    owners: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for face_id, face in enumerate(faces):
        for left, right in ((0, 1), (1, 2), (2, 0)):
            a, b = int(face[left]), int(face[right])
            owners[tuple(sorted((a, b)))].append((face_id, 1 if a < b else -1))
    histogram: dict[str, int] = defaultdict(int)
    orientation_contradictions = 0
    for edge_owners in owners.values():
        histogram[str(len(edge_owners))] += 1
        if len(edge_owners) == 2 and edge_owners[0][1] == edge_owners[1][1]:
            orientation_contradictions += 1
    boundary = histogram.get("1", 0)
    nonmanifold = sum(
        count for owner_count, count in histogram.items() if int(owner_count) > 2
    )
    closed = bool(owners) and boundary == 0 and nonmanifold == 0
    report = {
        "method": "exact_float32_position_weld_preserving_ordered_triangles",
        "render_vertex_count": int(len(mesh.vertices)),
        "welded_vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "edge_count": int(len(owners)),
        "edge_owner_histogram": dict(sorted(histogram.items())),
        "ordered_triangle_coordinates_identical": bool(ordered_coordinates_identical),
        "degenerate_face_count": degenerate,
        "boundary_edge_count": int(boundary),
        "nonmanifold_edge_count": int(nonmanifold),
        "orientation_contradiction_edge_count": int(orientation_contradictions),
        "closed_two_manifold": closed,
        "oriented_two_manifold": bool(closed and orientation_contradictions == 0),
    }
    if (
        not ordered_coordinates_identical
        or degenerate
        or not closed
        or orientation_contradictions
    ):
        raise ValueError(
            f"recovered GLB topology is not an admissible closed oriented mesh: {report}"
        )
    return MeshData(vertices, faces), report


def load_and_admit_glb(
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[MeshData, dict[str, Any]]:
    path = path.resolve()
    if path.suffix.lower() != ".glb" or not path.is_file():
        raise ValueError(f"source must be an existing .glb file: {path}")
    before = sha256_path(path)
    if expected_sha256 is not None and before != expected_sha256:
        raise ValueError(
            f"source checksum mismatch: expected {expected_sha256}, received {before}"
        )
    render_mesh = _joined_scene_mesh(path)
    welded, topology = exact_float32_weld(render_mesh)
    after = sha256_path(path)
    if after != before:
        raise RuntimeError("source GLB changed while it was being admitted")
    receipt = {
        "schema_version": "1.0",
        "source_kind": "checksum_locked_real_hunyuan_glb",
        "path": str(path),
        "sha256_before": before,
        "sha256_after": after,
        "immutable": before == after,
        "geometry_only_consumer": True,
        "texture_used_by_layer_a": False,
        "fallback_used": False,
        "fixture_or_recipe_used": False,
        "scene_loader": "trimesh_scene_with_node_transforms_process_false",
        "topology": topology,
    }
    return welded, receipt


def write_geometry_glb(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    source_sha256: str,
) -> str:
    positions = np.asarray(vertices, dtype="<f4")
    face_array = np.asarray(faces, dtype=np.int64)
    index_dtype = np.dtype("<u4") if int(np.max(face_array)) >= 65536 else np.dtype("<u2")
    component_type = 5125 if index_dtype.itemsize == 4 else 5123
    indices = np.asarray(face_array.reshape(-1), dtype=index_dtype)

    def pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
        return data + fill * ((-len(data)) % 4)

    position_data = positions.tobytes()
    index_offset = len(pad4(position_data))
    binary = pad4(position_data) + pad4(indices.tobytes())
    document = {
        "asset": {
            "version": "2.0",
            "generator": "standalone_vsa_layer_a/1.0",
            "extras": {"source_glb_sha256": source_sha256},
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(position_data), "target": 34962},
            {"buffer": 0, "byteOffset": index_offset, "byteLength": len(indices.tobytes()), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": np.min(positions, axis=0).astype(float).tolist(),
                "max": np.max(positions, axis=0).astype(float).tolist(),
            },
            {"bufferView": 1, "componentType": component_type, "count": len(indices), "type": "SCALAR"},
        ],
    }
    json_chunk = pad4(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode(), b" "
    )
    binary_chunk = pad4(binary)
    total_length = 12 + 8 + len(json_chunk) + 8 + len(binary_chunk)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total_length)
        + struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + struct.pack("<II", len(binary_chunk), 0x004E4942)
        + binary_chunk
    )
    return sha256_path(path)


def write_artifact_manifest(root: Path) -> dict[str, Any]:
    destination = root / "artifact_manifest.json"
    files = [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_path(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != destination
    ]
    result = {"schema_version": "1.0", "file_count": len(files), "files": files}
    write_json(destination, result)
    return result
