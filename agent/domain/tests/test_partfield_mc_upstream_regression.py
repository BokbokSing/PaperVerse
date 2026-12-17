from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from src.lowpoly_paper.partfield_mc.cuboid_fit import (
    FitConfig,
    _resolve_parallel_overlaps,
    fit_cuboids_from_labels,
)
from src.lowpoly_paper.partfield_mc.exporters import write_glb, write_obj
from src.lowpoly_paper.partfield_mc.models import CuboidPart
from src.lowpoly_paper.partfield_mc.texture import (
    FACE_NAMES,
    ColoredSurfacePointCloud,
    build_texture_atlas,
)
from src.lowpoly_paper.mesh import read_obj


def _part(name: str, center: list[float], size: list[float], segment_id: int = 0) -> CuboidPart:
    transform = np.eye(4, dtype=float)
    transform[:3, 3] = np.asarray(center, dtype=float)
    return CuboidPart(
        name,
        segment_id,
        np.asarray(size, dtype=float),
        transform,
        12,
        1.0,
        np.asarray(center, dtype=float),
    )


def _uv_rects(part_count: int) -> dict[tuple[int, str], tuple[float, float, float, float]]:
    return {
        (index, face): (0.0, 0.0, 1.0, 1.0)
        for index in range(part_count)
        for face in FACE_NAMES
    }


def test_overlap_exports_exact_union_shell(tmp_path: Path) -> None:
    parts = [_part("a", [0, 0, 0], [2, 2, 2]), _part("b", [1, 0, 0], [2, 2, 2])]
    target = tmp_path / "surface.obj"
    write_obj(parts, _uv_rects(2), target, "mc_model.mtl", surface_only=True)
    mesh = trimesh.load(target, force="mesh", process=True)
    assert np.isclose(abs(mesh.volume), 12.0)
    validation = read_obj(target).validation_report()
    assert validation["watertight"] is True
    assert validation["boundary_edges"] == 0
    assert validation["non_manifold_edges"] == 0
    assert "Partial and fully covered internal faces removed" in target.read_text()


def test_union_shell_keeps_conforming_edges_at_t_junctions(tmp_path: Path) -> None:
    parts = [
        _part("body", [0, 0, 0], [4, 4, 4]),
        _part("right", [2.5, 0.75, 0], [1, 1.5, 2]),
        _part("top", [0.5, 2.5, 0.5], [1, 1, 1]),
    ]
    target = tmp_path / "conforming_surface.obj"

    write_obj(parts, _uv_rects(len(parts)), target, "mc_model.mtl", surface_only=True)
    validation = read_obj(target).validation_report()

    assert validation["watertight"] is True
    assert validation["boundary_edges"] == 0
    assert validation["non_manifold_edges"] == 0


def test_overlap_resolution_separates_parallel_parts() -> None:
    parts = [
        _part("body", [0, 0, 0], [2, 2, 2]),
        _part("head", [0.7, 0, 0], [1, 1, 1], segment_id=1),
    ]
    _resolve_parallel_overlaps(parts, gap=0.1)
    a, b = parts
    overlap = np.minimum(a.center + a.size / 2, b.center + b.size / 2) - np.maximum(
        a.center - a.size / 2,
        b.center - b.size / 2,
    )
    assert np.any(overlap <= 0)


def test_shared_mode_uses_one_rotation_for_all_parts() -> None:
    left = trimesh.creation.box(extents=[2, 1, 1])
    left.apply_translation([-1.2, 0, 0])
    right = trimesh.creation.box(extents=[1, 1, 1])
    right.apply_translation([1.2, 0, 0])
    mesh = trimesh.util.concatenate([left, right])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(30), [0, 1, 0]))
    labels = np.zeros(len(mesh.faces), dtype=np.int64)
    labels[len(left.faces) :] = 1
    parts = fit_cuboids_from_labels(mesh, labels, FitConfig(fit_mode="shared", min_faces=4))
    assert len(parts) == 2
    assert np.allclose(parts[0].rotation, parts[1].rotation, atol=1e-6)


def test_cuboid_fit_texture_and_glb_export(tmp_path: Path) -> None:
    mesh = trimesh.creation.box(extents=[2.0, 1.0, 1.0])
    vertices = np.asarray(mesh.vertices)
    uv = np.zeros((len(vertices), 2), dtype=float)
    uv[:, 0] = (vertices[:, 0] - vertices[:, 0].min()) / np.ptp(vertices[:, 0])
    uv[:, 1] = (vertices[:, 1] - vertices[:, 1].min()) / np.ptp(vertices[:, 1])
    image = np.zeros((32, 32, 4), dtype=np.uint8)
    image[..., 0] = np.arange(32, dtype=np.uint8)[None, :] * 8
    image[..., 1] = np.arange(32, dtype=np.uint8)[:, None] * 8
    image[..., 2:] = (80, 255)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.SimpleMaterial(image=Image.fromarray(image)),
    )
    labels = np.zeros(len(mesh.faces), dtype=np.int64)
    labels[mesh.triangles_center[:, 0] > 0] = 1
    parts = fit_cuboids_from_labels(mesh, labels, FitConfig(fit_mode="obb", min_faces=2))
    sampler = ColoredSurfacePointCloud([mesh], surface_samples=5000)
    texture, rects = build_texture_atlas(parts, sampler, face_resolution=8)
    output = tmp_path / "model.glb"
    write_glb(parts, rects, texture, output)
    assert len(parts) == 2
    assert output.stat().st_size > 0


def test_surface_obj_is_quad_only_axis_aligned_and_shared(tmp_path: Path) -> None:
    parts = [_part("a", [0, 0, 0], [2, 2, 2]), _part("b", [1, 0, 0], [2, 2, 2])]
    output = tmp_path / "surface.obj"
    write_obj(parts, _uv_rects(2), output, "mc_model.mtl", surface_only=True)
    lines = output.read_text().splitlines()
    vertices = [np.array(list(map(float, line.split()[1:4]))) for line in lines if line.startswith("v ")]
    faces = [line.split()[1:] for line in lines if line.startswith("f ")]
    assert faces and all(len(face) == 4 for face in faces)
    assert "triangles=0" in output.read_text()
    for face in faces:
        points = [vertices[int(token.split("/")[0]) - 1] for token in face]
        for start, end in zip(points, points[1:] + points[:1]):
            assert np.count_nonzero(np.abs(end - start) > 1e-8) == 1

    single = tmp_path / "single.obj"
    write_obj([_part("whole_model", [0, 0, 0], [2, 4, 6])], _uv_rects(1), single, "mc_model.mtl", surface_only=True)
    single_lines = single.read_text().splitlines()
    single_faces = [line.split()[1:] for line in single_lines if line.startswith("f ")]
    assert sum(line.startswith("v ") for line in single_lines) == 8
    assert len(single_faces) == 6
    edge_counts: dict[tuple[int, int], int] = {}
    for face in single_faces:
        ids = [int(token.split("/")[0]) for token in face]
        for start, end in zip(ids, ids[1:] + ids[:1]):
            edge = tuple(sorted((start, end)))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    assert len(edge_counts) == 12
    assert set(edge_counts.values()) == {2}
