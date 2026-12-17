#!/usr/bin/env python3
"""Deterministic headless CPU rasterizer for the cross-view image contract."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh

VIEWS = {
    "front": (0.0, 0.0, -1.0),
    "left": (-1.0, 0.0, 0.0),
    "back": (0.0, 0.0, 1.0),
    "right": (1.0, 0.0, 0.0),
    "front_right": (1.0, 0.0, -1.0),
}


def _mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene", process=False)
    geometries = []
    for node in loaded.graph.nodes_geometry:
        transform, geometry_name = loaded.graph[node]
        geometry = loaded.geometry[geometry_name].copy()
        geometry.apply_transform(transform)
        geometries.append(geometry)
    if not geometries:
        raise ValueError("input GLB contains no mesh geometry")
    return trimesh.util.concatenate(geometries)


def _face_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    try:
        colors = np.asarray(mesh.visual.to_color().face_colors[:, :3], dtype=np.float64)
    except Exception:
        colors = np.empty((0, 3), dtype=np.float64)
    if colors.shape != (len(mesh.faces), 3) or float(colors.mean()) < 8.0:
        colors = np.tile(np.asarray([[176.0, 158.0, 137.0]]), (len(mesh.faces), 1))
    return colors


def _render(mesh: trimesh.Trimesh, colors: np.ndarray, direction_values: tuple[float, float, float], size: int) -> np.ndarray:
    direction = np.asarray(direction_values, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    horizontal = np.cross(direction, up)
    horizontal /= np.linalg.norm(horizontal)
    center = (mesh.bounds[0] + mesh.bounds[1]) * 0.5
    centered = mesh.vertices - center
    projected = np.column_stack((centered @ horizontal, centered @ up))
    extent = max(float(np.ptp(projected[:, 0])), float(np.ptp(projected[:, 1])), 1.0e-6)
    screen = projected / (extent * 1.15) * float(size) + float(size) * 0.5
    screen[:, 1] = float(size) - screen[:, 1]
    depths = centered @ direction
    face_depth = depths[mesh.faces].mean(axis=1)
    order = np.argsort(face_depth)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    light = np.asarray((0.35, -0.55, 0.75), dtype=np.float64)
    light /= np.linalg.norm(light)
    diffuse = np.clip(0.58 + 0.42 * np.abs(normals @ light), 0.45, 1.0)
    shaded = np.clip(colors * diffuse[:, None], 0.0, 255.0).astype(np.uint8)
    canvas = np.full((size, size, 3), 242, dtype=np.uint8)
    for face_index in order:
        polygon = np.rint(screen[mesh.faces[face_index]]).astype(np.int32)
        color = tuple(int(value) for value in shaded[face_index][::-1])
        cv2.fillConvexPoly(canvas, polygon, color, lineType=cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-mesh", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mesh = _mesh(args.input_mesh)
    colors = _face_colors(mesh)
    for name, direction in VIEWS.items():
        image = _render(mesh, colors, direction, args.resolution)
        if not cv2.imwrite(str(args.output_dir / f"{name}.png"), image):
            raise OSError(f"could not write {name} render")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
