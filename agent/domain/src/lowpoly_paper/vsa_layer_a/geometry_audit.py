#!/usr/bin/env python3
"""Geometry-only Layer-A audits with no semantic or papercraft dependency."""

from __future__ import annotations

from typing import Any

import numpy as np


EPSILON = 1.0e-12


def _segment_triangle_hit(
    start: np.ndarray,
    end: np.ndarray,
    triangle: np.ndarray,
    tolerance: float,
) -> bool:
    direction = end - start
    edge_left = triangle[1] - triangle[0]
    edge_right = triangle[2] - triangle[0]
    cross = np.cross(direction, edge_right)
    determinant = float(np.dot(edge_left, cross))
    if abs(determinant) <= tolerance:
        return False
    inverse = 1.0 / determinant
    delta = start - triangle[0]
    u = float(np.dot(delta, cross) * inverse)
    if u <= tolerance or u >= 1.0 - tolerance:
        return False
    q = np.cross(delta, edge_left)
    v = float(np.dot(direction, q) * inverse)
    if v <= tolerance or u + v >= 1.0 - tolerance:
        return False
    distance = float(np.dot(edge_right, q) * inverse)
    return tolerance < distance < 1.0 - tolerance


def _positive_triangle_overlap_2d(
    left: np.ndarray,
    right: np.ndarray,
    tolerance: float,
) -> bool:
    for polygon in (left, right):
        for index in range(3):
            edge = polygon[(index + 1) % 3] - polygon[index]
            axis = np.asarray([-edge[1], edge[0]], dtype=np.float64)
            length = float(np.linalg.norm(axis))
            if length <= tolerance:
                continue
            axis /= length
            left_projection = left @ axis
            right_projection = right @ axis
            overlap = min(float(np.max(left_projection)), float(np.max(right_projection))) - max(
                float(np.min(left_projection)), float(np.min(right_projection))
            )
            if overlap <= tolerance:
                return False
    return True


def audit_self_intersections(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    maximum_reported_pairs: int = 128,
) -> dict[str, Any]:
    """Audit positive-area intersections between non-adjacent triangles."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    triangles = vertices[faces]
    minima = np.min(triangles, axis=1)
    maxima = np.max(triangles, axis=1)
    diagonal = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 1.0)
    coordinate_tolerance = diagonal * 1.0e-10
    barycentric_tolerance = 1.0e-9
    pairs: list[list[int]] = []
    count = 0
    coplanar_pair_count = 0
    for left in range(len(triangles)):
        left_vertices = set(int(value) for value in faces[left])
        left_cross = np.cross(
            triangles[left, 1] - triangles[left, 0],
            triangles[left, 2] - triangles[left, 0],
        )
        left_normal = left_cross / max(float(np.linalg.norm(left_cross)), EPSILON)
        for right in range(left + 1, len(triangles)):
            if left_vertices.intersection(int(value) for value in faces[right]):
                continue
            if (
                np.any(maxima[left] < minima[right] - coordinate_tolerance)
                or np.any(maxima[right] < minima[left] - coordinate_tolerance)
            ):
                continue
            right_cross = np.cross(
                triangles[right, 1] - triangles[right, 0],
                triangles[right, 2] - triangles[right, 0],
            )
            right_normal = right_cross / max(float(np.linalg.norm(right_cross)), EPSILON)
            coplanar = bool(
                float(np.linalg.norm(np.cross(left_normal, right_normal))) <= 1.0e-8
                and float(
                    np.max(
                        np.abs((triangles[right] - triangles[left, 0]) @ left_normal)
                    )
                )
                <= coordinate_tolerance
            )
            if coplanar:
                drop_axis = int(np.argmax(np.abs(left_normal)))
                hit = _positive_triangle_overlap_2d(
                    np.delete(triangles[left], drop_axis, axis=1),
                    np.delete(triangles[right], drop_axis, axis=1),
                    coordinate_tolerance,
                )
                coplanar_pair_count += int(hit)
            else:
                hit = any(
                    _segment_triangle_hit(
                        triangles[left, index],
                        triangles[left, (index + 1) % 3],
                        triangles[right],
                        barycentric_tolerance,
                    )
                    for index in range(3)
                ) or any(
                    _segment_triangle_hit(
                        triangles[right, index],
                        triangles[right, (index + 1) % 3],
                        triangles[left],
                        barycentric_tolerance,
                    )
                    for index in range(3)
                )
            if hit:
                count += 1
                if len(pairs) < maximum_reported_pairs:
                    pairs.append([left, right])
    return {
        "method": "nonadjacent_aabb_filtered_segment_triangle_plus_coplanar_sat",
        "self_intersection_pair_count": count,
        "coplanar_positive_overlap_pair_count": coplanar_pair_count,
        "reported_pair_limit": maximum_reported_pairs,
        "face_pairs": pairs,
        "passed": count == 0,
    }
