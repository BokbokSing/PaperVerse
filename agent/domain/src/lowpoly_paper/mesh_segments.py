from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

from .mesh import Mesh


def segment_mesh(mesh: Mesh) -> dict[str, Any]:
    adjacency = _face_adjacency(mesh)
    seen: set[int] = set()
    segments = []
    for face_id in range(len(mesh.faces)):
        if face_id in seen:
            continue
        queue = deque([face_id])
        seen.add(face_id)
        faces = []
        while queue:
            current = queue.popleft()
            faces.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        segments.append({
            "id": f"seg_{len(segments) + 1:03d}",
            "face_ids": faces,
            "face_count": len(faces),
            "area": round(sum(mesh.face_area(fid) for fid in faces), 6),
            "bbox": _segment_bounds(mesh, faces),
            "method": "connected_component_baseline",
        })
    return {
        "stage": "mesh_segments",
        "algorithm": "connected-components-v1",
        "segments": segments,
    }


def write_mesh_segments(mesh: Mesh, reports_dir: Path) -> dict[str, Any]:
    result = segment_mesh(mesh)
    quality = {
        "stage": "mesh_segments",
        "segment_count": len(result["segments"]),
        "segment_coverage": 1.0 if mesh.faces else 0.0,
        "segment_purity": "not_semantic",
        "oversegmentation": "review_required",
        "undersegmentation": "review_required",
        "note": "V1 baseline uses connected components. Face graph weights will replace this for open textured meshes.",
    }
    (reports_dir / "whole_mesh_segments.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "whole_mesh_segments_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _face_adjacency(mesh: Mesh) -> dict[int, set[int]]:
    adjacency = {face_id: set() for face_id in range(len(mesh.faces))}
    for faces in mesh.edge_faces().values():
        if len(faces) == 2:
            a, b = faces
            adjacency[a].add(b)
            adjacency[b].add(a)
    return adjacency


def _segment_bounds(mesh: Mesh, face_ids: list[int]) -> dict[str, list[float] | float]:
    vertex_ids = sorted({vertex_id for face_id in face_ids for vertex_id in mesh.faces[face_id]})
    vertices = [mesh.vertices[vertex_id] for vertex_id in vertex_ids]
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    lo = (min(xs), min(ys), min(zs))
    hi = (max(xs), max(ys), max(zs))
    dims = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    center = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    return {
        "min": [round(v, 6) for v in lo],
        "max": [round(v, 6) for v in hi],
        "center": [round(v, 6) for v in center],
        "dimensions": [round(max(v, 1e-6), 6) for v in dims],
        "max_extent": round(max(dims), 6),
    }
