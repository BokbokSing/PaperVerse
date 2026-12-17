from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .cuboid_fit import FitConfig, fit_cuboids_from_labels
from .exporters import write_glb, write_mtl, write_obj, write_split_objs
from .mesh_io import (
    load_triangle_mesh,
    load_world_meshes,
    normalize_meshes,
    partfield_normalization,
)
from .models import CuboidPart, ExportPaths, PartFieldArtifacts
from .partfield_runner import PartFieldRunConfig, run_partfield
from .texture import ColoredSurfacePointCloud, build_texture_atlas


@dataclass
class PipelineConfig:
    partfield_repo: Path
    checkpoint: Path
    clusters: int = 10
    clustering: str = "agglo"
    adjacency: str = "mst"
    n_point_per_face: int = 500
    n_sample_each: int = 5000
    preprocess_mesh: bool = False
    up_axis: str = "y"
    fit_mode: str = "obb"
    min_area_ratio: float = 0.0
    min_faces: int = 4
    grid_divisions: int = 0
    category: str = "generic"
    forward_axis: str = "auto"
    resolve_overlaps: bool = False
    part_gap_ratio: float = 0.0
    face_resolution: int = 64
    surface_samples: int = 500_000
    palette_size: int = 0
    texture_filter: str = "bilinear"
    uv_wrap: str = "repeat"
    padding: int = 1
    face_shading: bool = False
    obj_mode: str = "merged"
    force: bool = False


@dataclass
class PipelineResult:
    output_dir: str
    glb: str
    obj: str
    obj_parts_dir: str | None
    texture: str
    parts_json: str
    normalized_mesh: str
    labels: str
    part_count: int
    job_id: str


def _export_paths(output_dir: Path, segmented_source: Path | None) -> ExportPaths:
    return ExportPaths(
        output_dir=output_dir,
        glb=output_dir / "mc_model.glb",
        obj=output_dir / "mc_model.obj",
        mtl=output_dir / "mc_model.mtl",
        texture=output_dir / "mc_texture.png",
        parts_json=output_dir / "parts.json",
        segmented_ply=(output_dir / "partfield_segmented.ply") if segmented_source else None,
    )


def run_postprocess(
    input_path: str | Path,
    output_dir: str | Path,
    normalized_mesh_path: str | Path,
    labels_path: str | Path,
    config: PipelineConfig,
    artifacts: PartFieldArtifacts | None = None,
) -> PipelineResult:
    """Convert existing PartField labels into textured MC cuboids."""

    input_path = Path(input_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_mesh_path = Path(normalized_mesh_path).expanduser().resolve()
    labels_path = Path(labels_path).expanduser().resolve()

    # The canonical source passed to PartField is Y-up. Reproduce that same
    # source transform and PartField's exact normalization for texture baking.
    source_meshes = load_world_meshes(input_path, up_axis=config.up_axis)
    center, scale = partfield_normalization(source_meshes)
    normalized_sources = normalize_meshes(source_meshes, center, scale)

    segmented_mesh = load_triangle_mesh(normalized_mesh_path)
    labels = np.load(labels_path)
    fit_config = FitConfig(
        fit_mode=config.fit_mode,
        min_area_ratio=config.min_area_ratio,
        min_faces=config.min_faces,
        grid_divisions=config.grid_divisions,
        category=config.category,
        forward_axis=config.forward_axis,
        resolve_overlaps=config.resolve_overlaps,
        part_gap_ratio=config.part_gap_ratio,
    )
    parts = fit_cuboids_from_labels(segmented_mesh, labels, fit_config)

    sampler = ColoredSurfacePointCloud(
        normalized_sources,
        surface_samples=config.surface_samples,
        texture_filter=config.texture_filter,
        uv_wrap=config.uv_wrap,
    )
    texture, uv_rects = build_texture_atlas(
        parts,
        sampler,
        face_resolution=config.face_resolution,
        padding=config.padding,
        palette_size=config.palette_size,
        face_shading=config.face_shading,
    )

    segmented_source = artifacts.colored_segmentation if artifacts else None
    paths = _export_paths(output_dir, segmented_source)
    texture.save(paths.texture)
    write_glb(parts, uv_rects, texture, paths.glb)
    write_mtl(paths.mtl, paths.texture.name)
    obj_parts_dir: Path | None = None
    if config.obj_mode == "merged":
        write_obj(parts, uv_rects, paths.obj, paths.mtl.name, surface_only=False)
    elif config.obj_mode == "surface":
        write_obj(parts, uv_rects, paths.obj, paths.mtl.name, surface_only=True)
    elif config.obj_mode == "separate":
        obj_parts_dir = output_dir / "obj_parts"
        write_split_objs(parts, uv_rects, obj_parts_dir)
    elif config.obj_mode == "all":
        write_obj(parts, uv_rects, paths.obj, paths.mtl.name, surface_only=False)
        write_obj(parts, uv_rects, output_dir / "mc_model_surface.obj", paths.mtl.name, surface_only=True)
        obj_parts_dir = output_dir / "obj_parts"
        write_split_objs(parts, uv_rects, obj_parts_dir)
    else:
        raise ValueError(f"Unsupported obj_mode: {config.obj_mode}")
    if segmented_source and paths.segmented_ply:
        shutil.copy2(segmented_source, paths.segmented_ply)

    metadata = {
        "source": str(input_path),
        "partfield": {
            "normalized_mesh": str(normalized_mesh_path),
            "labels": str(labels_path),
            "job_id": artifacts.job_id if artifacts else None,
            "clusters_requested": config.clusters,
            "clustering": config.clustering,
            "adjacency": config.adjacency,
            "class_agnostic": True,
            "semantic_names_are_heuristic": config.category != "generic",
        },
        "normalization": {"center": center.tolist(), "scale": float(scale)},
        "conversion": {
            "fit_mode": config.fit_mode,
            "grid_divisions": config.grid_divisions,
            "category": config.category,
            "forward_axis": config.forward_axis,
            "resolve_overlaps": config.resolve_overlaps,
            "part_gap_ratio": config.part_gap_ratio,
            "face_resolution": config.face_resolution,
            "surface_samples": config.surface_samples,
            "palette_size": config.palette_size,
            "texture_filter": config.texture_filter,
            "uv_wrap": config.uv_wrap,
            "face_shading": config.face_shading,
            "obj_mode": config.obj_mode,
        },
        "parts": [part.to_json() for part in parts],
    }
    paths.parts_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    return PipelineResult(
        output_dir=str(output_dir),
        glb=str(paths.glb),
        obj=str(paths.obj) if paths.obj.exists() else "",
        obj_parts_dir=str(obj_parts_dir) if obj_parts_dir else None,
        texture=str(paths.texture),
        parts_json=str(paths.parts_json),
        normalized_mesh=str(normalized_mesh_path),
        labels=str(labels_path),
        part_count=len(parts),
        job_id=artifacts.job_id if artifacts else "postprocess_only",
    )



def run_single_aabb(
    input_path: str | Path, output_dir: str | Path, config: PipelineConfig
) -> PipelineResult:
    """Skip PartField and fit one world-axis-aligned cuboid to the whole model."""
    input_path = Path(input_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_meshes = load_world_meshes(input_path, up_axis=config.up_axis)
    center, scale = partfield_normalization(source_meshes)
    normalized_sources = normalize_meshes(source_meshes, center, scale)
    vertices = np.vstack([np.asarray(mesh.vertices, dtype=np.float64) for mesh in normalized_sources])
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    size = np.maximum(maxs - mins, 1e-5)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = (mins + maxs) * 0.5
    total_area = float(sum(float(mesh.area) for mesh in normalized_sources))
    total_faces = int(sum(len(mesh.faces) for mesh in normalized_sources))
    part = CuboidPart(
        name="whole_model", segment_id=0, size=size, transform=transform,
        face_count=total_faces, surface_area=total_area, source_center=vertices.mean(axis=0),
        metadata={"single_aabb": True, "shared_orientation": True},
    )
    parts = [part]

    sampler = ColoredSurfacePointCloud(
        normalized_sources, surface_samples=config.surface_samples,
        texture_filter=config.texture_filter, uv_wrap=config.uv_wrap,
    )
    texture, uv_rects = build_texture_atlas(
        parts, sampler, face_resolution=config.face_resolution, padding=config.padding,
        palette_size=config.palette_size, face_shading=config.face_shading,
    )
    paths = _export_paths(output_dir, None)
    texture.save(paths.texture)
    write_glb(parts, uv_rects, texture, paths.glb)
    write_mtl(paths.mtl, paths.texture.name)
    obj_parts_dir = None
    if config.obj_mode in {"merged", "surface"}:
        write_obj(parts, uv_rects, paths.obj, paths.mtl.name, surface_only=(config.obj_mode == "surface"))
    elif config.obj_mode == "separate":
        obj_parts_dir = output_dir / "obj_parts"
        write_split_objs(parts, uv_rects, obj_parts_dir)
    elif config.obj_mode == "all":
        write_obj(parts, uv_rects, paths.obj, paths.mtl.name, surface_only=False)
        write_obj(parts, uv_rects, output_dir / "mc_model_surface.obj", paths.mtl.name, surface_only=True)
        obj_parts_dir = output_dir / "obj_parts"
        write_split_objs(parts, uv_rects, obj_parts_dir)
    else:
        raise ValueError(f"Unsupported obj_mode: {config.obj_mode}")

    metadata = {
        "source": str(input_path),
        "partfield": {"skipped": True, "reason": "clusters=1 single AABB mode"},
        "normalization": {"center": center.tolist(), "scale": float(scale)},
        "conversion": {"fit_mode": "aabb", "clusters": 1, "obj_mode": config.obj_mode},
        "parts": [part.to_json()],
    }
    paths.parts_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return PipelineResult(
        output_dir=str(output_dir), glb=str(paths.glb),
        obj=str(paths.obj) if paths.obj.exists() else "",
        obj_parts_dir=str(obj_parts_dir) if obj_parts_dir else None,
        texture=str(paths.texture), parts_json=str(paths.parts_json),
        normalized_mesh="", labels="", part_count=1, job_id="single_aabb",
    )

def run_pipeline(input_path: str | Path, output_dir: str | Path, config: PipelineConfig) -> PipelineResult:
    if config.clusters < 1:
        raise ValueError("--clusters must be at least 1")
    if config.clusters == 1:
        return run_single_aabb(input_path, output_dir, config)

    runner_config = PartFieldRunConfig(
        repo=Path(config.partfield_repo).expanduser().resolve(),
        checkpoint=Path(config.checkpoint).expanduser().resolve(),
        clusters=config.clusters,
        clustering=config.clustering,
        adjacency=config.adjacency,
        n_point_per_face=config.n_point_per_face,
        n_sample_each=config.n_sample_each,
        preprocess_mesh=config.preprocess_mesh,
        up_axis=config.up_axis,
        force=config.force,
    )
    artifacts = run_partfield(input_path, output_dir, runner_config)
    return run_postprocess(
        input_path=input_path,
        output_dir=output_dir,
        normalized_mesh_path=artifacts.normalized_mesh,
        labels_path=artifacts.labels_path,
        config=config,
        artifacts=artifacts,
    )
