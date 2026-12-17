#!/usr/bin/env python3
"""Auditable hybrid proxy candidates fitted only from source region faces."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .core import PaperVSA, VSAResult, _round


def _sample_region_points(core: PaperVSA, face_ids: np.ndarray, maximum: int) -> np.ndarray:
    vertex_ids = np.unique(core.mesh.faces[face_ids].reshape(-1))
    if len(vertex_ids) > maximum:
        indices = np.linspace(0, len(vertex_ids) - 1, maximum, dtype=np.int64)
        vertex_ids = vertex_ids[indices]
    return core.mesh.vertices[vertex_ids]


def _sphere(points: np.ndarray) -> dict[str, Any]:
    matrix = np.column_stack((2.0 * points, np.ones(len(points))))
    target = np.einsum("ij,ij->i", points, points)
    solution, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    center = solution[:3]
    radii = np.linalg.norm(points - center, axis=1)
    radius = float(np.mean(radii))
    residual = float(np.sqrt(np.mean((radii - radius) ** 2)))
    return {"center": center.tolist(), "radius": radius, "rms_residual": residual}


def _cylinder(points: np.ndarray) -> dict[str, Any]:
    center = points.mean(axis=0)
    _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
    axis = vectors[0]
    axial = (points - center) @ axis
    radial_vectors = points - center - axial[:, None] * axis
    radii = np.linalg.norm(radial_vectors, axis=1)
    radius = float(np.mean(radii))
    residual = float(np.sqrt(np.mean((radii - radius) ** 2)))
    return {
        "center": center.tolist(),
        "axis": axis.tolist(),
        "radius": radius,
        "extent": [float(axial.min()), float(axial.max())],
        "rms_residual": residual,
    }


def _generalized_centerline(points: np.ndarray, bins: int = 8) -> dict[str, Any]:
    center = points.mean(axis=0)
    _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
    axis = vectors[0]
    parameter = (points - center) @ axis
    boundaries = np.linspace(float(parameter.min()), float(parameter.max()), bins + 1)
    centers = []
    radii = []
    residuals = []
    for index in range(bins):
        mask = (parameter >= boundaries[index]) & (
            parameter <= boundaries[index + 1] if index == bins - 1 else parameter < boundaries[index + 1]
        )
        if np.sum(mask) < 3:
            continue
        section = points[mask]
        section_center = section.mean(axis=0)
        section_radius = np.linalg.norm(section - section_center, axis=1)
        centers.append(section_center.tolist())
        radii.append(float(np.mean(section_radius)))
        residuals.extend((section_radius - np.mean(section_radius)).tolist())
    rms = float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None
    return {
        "axis": axis.tolist(),
        "section_centers": centers,
        "section_radii": radii,
        "rms_residual": rms,
        "fit_available": rms is not None,
        "diagnostic": (
            None
            if rms is not None
            else "insufficient sampled points in all centerline sections"
        ),
        "claim_boundary": "engineering piecewise centerline candidate; not a literal Wu/Kobbelt implementation",
    }


def fit_hybrid_candidates(
    core: PaperVSA,
    result: VSAResult,
    *,
    maximum_points_per_region: int = 4096,
) -> dict[str, Any]:
    diagonal = max(float(np.linalg.norm(np.ptp(core.mesh.vertices, axis=0))), 1.0e-15)
    regions = []
    for region_id, proxy in enumerate(result.proxies):
        face_ids = np.flatnonzero(result.labels == region_id)
        points = _sample_region_points(core, face_ids, maximum_points_per_region)
        signed = (points - proxy.center) @ proxy.normal
        plane_residual = float(np.sqrt(np.mean(signed * signed)))
        sphere = _sphere(points)
        cylinder = _cylinder(points)
        centerline = _generalized_centerline(points)
        candidates = [
            ("plane", plane_residual, 1.0),
            ("sphere", sphere["rms_residual"], 1.08),
            ("generalized_cylinder", cylinder["rms_residual"], 1.10),
            ("piecewise_centerline", centerline["rms_residual"], 1.18),
        ]
        scored = [
            (float(residual) / diagonal * penalty, name)
            for name, residual, penalty in candidates
            if residual is not None and np.isfinite(residual)
        ]
        selected_score, selected = min(scored, key=lambda value: (value[0], value[1]))
        checksum = hashlib.sha256(face_ids.astype("<i8").tobytes()).hexdigest()
        regions.append(
            {
                "region_id": region_id,
                "source_face_count": len(face_ids),
                "source_face_ids_sha256": checksum,
                "sample_point_count": len(points),
                "candidates": {
                    "plane": {
                        "center": proxy.center.tolist(),
                        "normal": proxy.normal.tolist(),
                        "rms_residual": plane_residual,
                    },
                    "sphere": sphere,
                    "generalized_cylinder": cylinder,
                    "piecewise_centerline": centerline,
                },
                "ranking": [
                    {"family": name, "penalized_normalized_score": _round(score, 16)}
                    for score, name in sorted(scored)
                ],
                "best_geometry_candidate": selected,
                "best_geometry_candidate_score": _round(selected_score, 16),
                "extraction_proxy": "plane",
                "extraction_reason": "current VSA remesh extraction is planar-proxy constrained",
            }
        )
    return {
        "schema_version": "1.0",
        "algorithm": "clean_room_hybrid_proxy_evidence",
        "paper_literal": False,
        "candidate_families": [
            "plane",
            "sphere_or_ellipsoid_seed",
            "generalized_cylinder",
            "piecewise_centerline_strip_seed",
        ],
        "selection_is_final_mesh_authority": False,
        "regions": regions,
    }
