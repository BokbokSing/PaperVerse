from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import trimesh

from .models import CuboidPart


@dataclass
class FitConfig:
    fit_mode: str = "obb"
    min_area_ratio: float = 0.0
    min_faces: int = 4
    grid_divisions: int = 0
    category: str = "generic"
    forward_axis: str = "auto"
    resolve_overlaps: bool = False
    part_gap_ratio: float = 0.0


def _orthonormalize(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation


def _fit_obb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(points) < 4:
        raise ValueError("At least four points are required for OBB fitting")
    try:
        to_origin, extents = trimesh.bounds.oriented_bounds(points, angle_digits=1, ordered=True)
        local_to_world = np.linalg.inv(to_origin)
        local_to_world[:3, :3] = _orthonormalize(local_to_world[:3, :3])
        return local_to_world.astype(np.float64), np.asarray(extents, dtype=np.float64)
    except Exception:
        # PCA fallback for nearly planar or numerically unstable segments.
        center = points.mean(axis=0)
        centered = points - center
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        rotation = _orthonormalize(vt.T)
        local = centered @ rotation
        mins = local.min(axis=0)
        maxs = local.max(axis=0)
        extents = np.maximum(maxs - mins, 1e-5)
        local_center = (mins + maxs) * 0.5
        world_center = center + local_center @ rotation.T
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = world_center
        return transform, extents


def _fit_aabb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = (mins + maxs) * 0.5
    return transform, np.maximum(maxs - mins, 1e-5)


def _fit_shared_aabb(
    points: np.ndarray,
    shared_rotation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit an AABB in one shared rotated frame.

    Every returned cuboid uses exactly the same rotation matrix. This is
    tighter than a world-space AABB while preventing per-part rotations.
    """

    rotation = _orthonormalize(shared_rotation)
    local = np.asarray(points, dtype=np.float64) @ rotation
    mins = local.min(axis=0)
    maxs = local.max(axis=0)
    local_center = (mins + maxs) * 0.5

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = local_center @ rotation.T
    return transform, np.maximum(maxs - mins, 1e-5)


def _resolve_parallel_overlaps(
    parts: list[CuboidPart],
    gap: float,
    max_iterations: int = 12,
) -> int:
    """Move the smaller of two overlapping parallel cuboids until separated.

    This keeps cuboid sizes and their common orientation unchanged. The larger
    part (normally the body) stays fixed while limbs/head are moved outward.
    """

    if len(parts) < 2:
        return 0

    rotation = parts[0].rotation
    for part in parts[1:]:
        if not np.allclose(part.rotation, rotation, atol=1e-6):
            raise ValueError("Overlap resolution requires all cuboids to share one rotation")

    moves = 0
    for _ in range(max_iterations):
        changed = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a = parts[i]
                b = parts[j]
                ca = a.center @ rotation
                cb = b.center @ rotation
                amin = ca - a.size * 0.5
                amax = ca + a.size * 0.5
                bmin = cb - b.size * 0.5
                bmax = cb + b.size * 0.5
                overlap = np.minimum(amax, bmax) - np.maximum(amin, bmin)
                if np.any(overlap <= 1e-8):
                    continue

                axis = int(np.argmin(overlap))
                if a.volume <= b.volume:
                    moving, fixed = a, b
                    cm, cf = ca, cb
                else:
                    moving, fixed = b, a
                    cm, cf = cb, ca

                direction = float(np.sign(cm[axis] - cf[axis]))
                if direction == 0.0:
                    source_delta = moving.source_center @ rotation - fixed.source_center @ rotation
                    direction = float(np.sign(source_delta[axis]))
                if direction == 0.0:
                    direction = 1.0 if moving.segment_id > fixed.segment_id else -1.0

                local_delta = np.zeros(3, dtype=np.float64)
                local_delta[axis] = direction * (float(overlap[axis]) + max(float(gap), 0.0))
                world_delta = local_delta @ rotation.T
                moving.transform[:3, 3] += world_delta
                moving.metadata["overlap_adjusted"] = True
                moving.metadata["overlap_move"] = (
                    np.asarray(moving.metadata.get("overlap_move", [0.0, 0.0, 0.0]), dtype=float)
                    + world_delta
                ).tolist()
                moves += 1
                changed = True
        if not changed:
            break
    return moves


def _snap_parts(parts: list[CuboidPart], grid_divisions: int, global_extent: float) -> None:
    if grid_divisions <= 0:
        return
    step = global_extent / float(grid_divisions)
    if step <= 0:
        return
    for part in parts:
        part.size = np.maximum(step, np.round(part.size / step) * step)
        part.transform[:3, 3] = np.round(part.transform[:3, 3] / step) * step
        part.metadata["grid_step"] = step


def fit_cuboids_from_labels(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    config: FitConfig,
) -> list[CuboidPart]:
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    if len(labels) != len(mesh.faces):
        raise ValueError(
            f"Label count ({len(labels)}) does not match face count ({len(mesh.faces)}). "
            "Use PartField's normalized input_*.ply with its matching cluster_out/*.npy."
        )
    if config.fit_mode not in {"obb", "aabb", "shared"}:
        raise ValueError("fit_mode must be obb, aabb, or shared")
    if config.part_gap_ratio < 0:
        raise ValueError("part_gap_ratio must be >= 0")

    shared_rotation = np.eye(3, dtype=np.float64)
    if config.fit_mode == "shared":
        global_transform, _ = _fit_obb(np.asarray(mesh.vertices, dtype=np.float64))
        shared_rotation = global_transform[:3, :3]

    total_area = max(float(np.sum(mesh.area_faces)), 1e-12)
    parts: list[CuboidPart] = []
    for label_id in sorted(np.unique(labels).tolist()):
        face_ids = np.flatnonzero(labels == label_id)
        if len(face_ids) < config.min_faces:
            continue
        area = float(np.sum(mesh.area_faces[face_ids]))
        if area / total_area < config.min_area_ratio:
            continue

        vertex_ids = np.unique(np.asarray(mesh.faces[face_ids], dtype=np.int64).reshape(-1))
        points = np.asarray(mesh.vertices[vertex_ids], dtype=np.float64)
        if len(points) < 4:
            continue

        if config.fit_mode == "obb":
            transform, size = _fit_obb(points)
        elif config.fit_mode == "aabb":
            transform, size = _fit_aabb(points)
        else:
            transform, size = _fit_shared_aabb(points, shared_rotation)

        part = CuboidPart(
            name=f"part_{label_id:02d}",
            segment_id=int(label_id),
            size=np.maximum(size, 1e-5),
            transform=transform,
            face_count=int(len(face_ids)),
            surface_area=area,
            source_center=points.mean(axis=0),
            metadata={"area_ratio": area / total_area},
        )
        parts.append(part)

    if not parts:
        raise ValueError("No cuboids survived the segment filters")

    global_extent = float((mesh.bounds[1] - mesh.bounds[0]).max())
    _snap_parts(parts, config.grid_divisions, global_extent)
    overlap_moves = 0
    if config.resolve_overlaps:
        if config.fit_mode == "obb":
            raise ValueError(
                "--resolve-overlaps requires --fit-mode aabb or shared because "
                "independently rotated OBBs do not share one coordinate frame"
            )
        overlap_moves = _resolve_parallel_overlaps(
            parts,
            gap=global_extent * config.part_gap_ratio,
        )
    for part in parts:
        part.metadata["shared_orientation"] = config.fit_mode in {"aabb", "shared"}
        part.metadata["overlap_resolution_enabled"] = bool(config.resolve_overlaps)
        part.metadata["part_gap_ratio"] = float(config.part_gap_ratio)
        part.metadata["overlap_move_count_total"] = int(overlap_moves)
    assign_part_names(parts, category=config.category, forward_axis=config.forward_axis)
    return parts


def _axis_index(axis: str, parts: Iterable[CuboidPart]) -> tuple[int, float]:
    normalized = axis.lower()
    mapping = {"+x": (0, 1.0), "-x": (0, -1.0), "+z": (2, 1.0), "-z": (2, -1.0)}
    if normalized in mapping:
        return mapping[normalized]

    centers = np.vstack([part.center for part in parts])
    span_x = float(np.ptp(centers[:, 0]))
    span_z = float(np.ptp(centers[:, 2]))
    return (0, 1.0) if span_x >= span_z else (2, 1.0)


def assign_part_names(parts: list[CuboidPart], category: str, forward_axis: str = "auto") -> None:
    """Assign best-effort names; PartField itself is class-agnostic.

    Geometry is never changed by this function. Names are hints only and the
    segment_id remains the authoritative identity.
    """

    if category not in {"generic", "animal", "person", "auto"}:
        raise ValueError("category must be generic, animal, person, or auto")
    if category == "generic":
        return

    # Body is usually the segment with the largest fitted volume, using area as
    # a tie breaker.
    body = max(parts, key=lambda p: (p.volume, p.surface_area))
    body.name = "body"
    remaining = [part for part in parts if part is not body]
    if not remaining:
        return

    if category == "auto":
        all_centers = np.vstack([p.center for p in parts])
        y_span = float(np.ptp(all_centers[:, 1]))
        horizontal_span = max(float(np.ptp(all_centers[:, 0])), float(np.ptp(all_centers[:, 2])))
        category = "person" if y_span > 1.2 * horizontal_span else "animal"

    if category == "person":
        head = max(remaining, key=lambda p: p.center[1])
        head.name = "head"
        rest = [p for p in remaining if p is not head]
        left_right = sorted(rest, key=lambda p: p.center[0])
        low = [p for p in left_right if p.center[1] < body.center[1]]
        high = [p for p in left_right if p.center[1] >= body.center[1]]
        if low:
            low[0].name = "left_leg"
            if len(low) > 1:
                low[-1].name = "right_leg"
        if high:
            high[0].name = "left_arm"
            if len(high) > 1:
                high[-1].name = "right_arm"
        return

    axis_index, sign = _axis_index(forward_axis, parts)
    # Head candidate: sizeable part farthest from body along either end. We do
    # not know forward sign from PartField, so prefer the larger of both extremes.
    extreme = sorted(
        remaining,
        key=lambda p: abs((p.center[axis_index] - body.center[axis_index]) * sign),
        reverse=True,
    )
    head = max(extreme[: max(2, len(extreme) // 3)], key=lambda p: (p.volume, p.surface_area))
    head.name = "head"
    head_direction = np.sign(head.center[axis_index] - body.center[axis_index]) or 1.0

    rest = [p for p in remaining if p is not head]
    below = [p for p in rest if p.center[1] < body.center[1] - 0.05 * max(body.size)]
    below = sorted(
        below,
        key=lambda p: (
            -head_direction * (p.center[axis_index] - body.center[axis_index]),
            p.center[0 if axis_index == 2 else 2],
        ),
    )
    leg_names = ["back_left_leg", "back_right_leg", "front_left_leg", "front_right_leg"]
    for part, name in zip(below[:4], leg_names):
        part.name = name

    unassigned = [p for p in rest if p.name.startswith("part_")]
    above_head = [p for p in unassigned if p.center[1] > head.center[1]]
    above_head = sorted(above_head, key=lambda p: p.center[0 if axis_index == 2 else 2])
    if above_head:
        above_head[0].name = "left_ear"
        if len(above_head) > 1:
            above_head[-1].name = "right_ear"

    unassigned = [p for p in rest if p.name.startswith("part_")]
    if unassigned:
        opposite = [
            p
            for p in unassigned
            if (p.center[axis_index] - body.center[axis_index]) * head_direction < 0
        ]
        if opposite:
            tail = max(
                opposite,
                key=lambda p: abs(p.center[axis_index] - body.center[axis_index]) / max(p.volume, 1e-8),
            )
            tail.name = "tail"
