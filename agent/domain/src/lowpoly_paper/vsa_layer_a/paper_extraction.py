#!/usr/bin/env python3
"""Literal Section 4 VSA extraction with no topology repair."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .core import (
    EPSILON,
    PaperVSA,
    VSAInvariantError,
    VSAResult,
    _round,
)


@dataclass
class Anchor:
    anchor_id: int
    source_vertex_id: int
    incident_regions: tuple[int, ...]
    position: np.ndarray
    origin: str


@dataclass
class LiteralExtractionResult:
    vertices: np.ndarray
    triangles: np.ndarray
    polygons: list[list[int]]
    anchors: list[Anchor]
    boundary_arcs: list[dict[str, Any]]
    constraint_edges: set[tuple[int, int]]
    refinement_events: list[dict[str, Any]]
    meta_triangle_provenance: list[dict[str, Any]]
    coloring_report: dict[str, Any]
    topology_report: dict[str, Any]
    postprocess_report: dict[str, Any]


class PaperLiteralExtractor:
    """Implement the paper-described anchor/CDT/polygon path literally.

    Flap deletion, orientation propagation, hole filling, anchor compaction,
    semantic constraints, and papercraft constraints are deliberately absent.
    """

    def __init__(
        self,
        core: PaperVSA,
        result: VSAResult,
        boundary_threshold: float = 0.06,
        polygon_normal_threshold_degrees: float = 20.0,
    ):
        if boundary_threshold < 0:
            raise ValueError("boundary_threshold must be non-negative")
        self.core = core
        self.result = result
        self.labels = np.asarray(result.labels, dtype=np.int64)
        self.proxies = list(result.proxies)
        self.boundary_threshold = float(boundary_threshold)
        self.polygon_normal_threshold_degrees = float(
            polygon_normal_threshold_degrees
        )
        self.vertex_regions = self._build_vertex_regions()
        self.vertex_neighbors = self._build_vertex_neighbors()
        self.boundary_edges = self._build_boundary_edges()
        self.anchors_by_source: dict[int, Anchor] = {}
        self.boundary_arcs: list[dict[str, Any]] = []
        self.refinement_events: list[dict[str, Any]] = []

    def _build_vertex_regions(self) -> list[tuple[int, ...]]:
        regions: list[set[int]] = [set() for _ in range(len(self.core.mesh.vertices))]
        for face_id, face in enumerate(self.core.mesh.faces):
            region_id = int(self.labels[face_id])
            for vertex_id in face:
                regions[int(vertex_id)].add(region_id)
        return [tuple(sorted(values)) for values in regions]

    def _build_vertex_neighbors(self) -> list[dict[int, float]]:
        neighbors: list[dict[int, float]] = [
            {} for _ in range(len(self.core.mesh.vertices))
        ]
        points = self.core.mesh.vertices
        for face in self.core.mesh.faces:
            for start, end in (
                (face[0], face[1]),
                (face[1], face[2]),
                (face[2], face[0]),
            ):
                left, right = int(start), int(end)
                length = float(np.linalg.norm(points[left] - points[right]))
                neighbors[left][right] = length
                neighbors[right][left] = length
        return neighbors

    def _build_boundary_edges(self) -> dict[tuple[int, int], list[tuple[int, int]]]:
        boundaries: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for edge, owners in self.core.edge_owners.items():
            if len(owners) != 2:
                continue
            regions = tuple(
                sorted({int(self.labels[owners[0]]), int(self.labels[owners[1]])})
            )
            if len(regions) == 2:
                boundaries.setdefault((regions[0], regions[1]), []).append(edge)
        return {
            pair: sorted(edges) for pair, edges in sorted(boundaries.items())
        }

    def _project_anchor(self, source_vertex_id: int, regions: Sequence[int]) -> np.ndarray:
        source = self.core.mesh.vertices[int(source_vertex_id)]
        projections = []
        for region_id in sorted(set(int(value) for value in regions)):
            proxy = self.proxies[region_id]
            signed = float(np.dot(source - proxy.center, proxy.normal))
            projections.append(source - signed * proxy.normal)
        if not projections:
            raise VSAInvariantError("anchor requires an incident proxy")
        return np.mean(projections, axis=0)

    def _add_anchor(self, source_vertex_id: int, origin: str) -> Anchor:
        source_vertex_id = int(source_vertex_id)
        existing = self.anchors_by_source.get(source_vertex_id)
        if existing is not None:
            return existing
        regions = self.vertex_regions[source_vertex_id]
        anchor = Anchor(
            anchor_id=len(self.anchors_by_source),
            source_vertex_id=source_vertex_id,
            incident_regions=regions,
            position=self._project_anchor(source_vertex_id, regions),
            origin=origin,
        )
        self.anchors_by_source[source_vertex_id] = anchor
        return anchor

    def _farthest_vertices(self, candidates: Sequence[int], count: int) -> list[int]:
        ordered = sorted(set(int(value) for value in candidates))
        if len(ordered) <= count:
            return ordered
        selected = [ordered[0]]
        points = self.core.mesh.vertices
        while len(selected) < count:
            selected.append(
                max(
                    (value for value in ordered if value not in selected),
                    key=lambda value: (
                        min(
                            float(np.linalg.norm(points[value] - points[item]))
                            for item in selected
                        ),
                        -value,
                    ),
                )
            )
        return selected

    def create_initial_anchors(self) -> None:
        for vertex_id, regions in enumerate(self.vertex_regions):
            if len(regions) >= 3:
                self._add_anchor(vertex_id, ">=3_region_intersection")
        for region_id in range(len(self.proxies)):
            attached = [
                anchor
                for anchor in self.anchors_by_source.values()
                if region_id in anchor.incident_regions
            ]
            if len(attached) >= 3:
                continue
            candidates = sorted(
                {
                    vertex_id
                    for pair, edges in self.boundary_edges.items()
                    if region_id in pair
                    for edge in edges
                    for vertex_id in edge
                }
            )
            origin = "paper_minimum_three_boundary_anchor_completion"
            if len(candidates) < 3:
                candidates = sorted(
                    {
                        int(vertex_id)
                        for face_id in np.flatnonzero(self.labels == region_id)
                        for vertex_id in self.core.mesh.faces[face_id]
                    }
                )
                origin = "paper_minimum_three_anchor_completion_no_boundary"
            needed = 3 - len(attached)
            already = {item.source_vertex_id for item in attached}
            available = [value for value in candidates if value not in already]
            for vertex_id in self._farthest_vertices(available, needed):
                self._add_anchor(vertex_id, origin)
            if sum(
                region_id in anchor.incident_regions
                for anchor in self.anchors_by_source.values()
            ) < 3:
                raise VSAInvariantError(f"region {region_id} has fewer than three anchors")

    @staticmethod
    def _edge_components(edges: Sequence[tuple[int, int]]) -> list[list[int]]:
        adjacency: dict[int, set[int]] = {}
        unused: set[tuple[int, int]] = set()
        for left, right in edges:
            edge = (min(int(left), int(right)), max(int(left), int(right)))
            unused.add(edge)
            adjacency.setdefault(edge[0], set()).add(edge[1])
            adjacency.setdefault(edge[1], set()).add(edge[0])
        paths: list[list[int]] = []
        while unused:
            seed = min(unused)
            component = set()
            stack = [seed[0]]
            while stack:
                vertex = stack.pop()
                if vertex in component:
                    continue
                component.add(vertex)
                stack.extend(adjacency.get(vertex, ()))
            endpoints = sorted(
                vertex
                for vertex in component
                if sum(
                    (min(vertex, neighbor), max(vertex, neighbor)) in unused
                    for neighbor in adjacency[vertex]
                )
                == 1
            )
            start = endpoints[0] if endpoints else min(component)
            path = [start]
            previous = None
            current = start
            while True:
                choices = sorted(
                    neighbor
                    for neighbor in adjacency[current]
                    if (min(current, neighbor), max(current, neighbor)) in unused
                    and neighbor != previous
                )
                if not choices:
                    break
                following = choices[0]
                unused.remove((min(current, following), max(current, following)))
                path.append(following)
                previous, current = current, following
                if current == start:
                    break
            if len(path) >= 2:
                paths.append(path)
        return paths

    def refine_boundaries(self) -> None:
        for region_pair, edges in self.boundary_edges.items():
            left, right = region_pair
            cosine = float(
                np.clip(
                    np.dot(self.proxies[left].normal, self.proxies[right].normal),
                    -1.0,
                    1.0,
                )
            )
            normal_sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
            for component_id, path in enumerate(self._edge_components(edges)):
                if path[0] == path[-1]:
                    unique = path[:-1]
                    present = [
                        index
                        for index, vertex_id in enumerate(unique)
                        if vertex_id in self.anchors_by_source
                    ]
                    if len(present) < 2:
                        for vertex_id in self._farthest_vertices(unique, 2):
                            self._add_anchor(vertex_id, "boundary_component_endpoint")
                    start = min(
                        index
                        for index, vertex_id in enumerate(unique)
                        if vertex_id in self.anchors_by_source
                    )
                    work_path = unique[start:] + unique[: start + 1]
                else:
                    self._add_anchor(path[0], "boundary_component_endpoint")
                    self._add_anchor(path[-1], "boundary_component_endpoint")
                    work_path = path
                indices = [
                    index
                    for index, vertex_id in enumerate(work_path)
                    if vertex_id in self.anchors_by_source
                ]
                for start, end in zip(indices, indices[1:]):
                    self._refine_arc(
                        work_path, start, end, region_pair, normal_sine
                    )
                final_indices = [
                    index
                    for index, vertex_id in enumerate(work_path)
                    if vertex_id in self.anchors_by_source
                ]
                self.boundary_arcs.append(
                    {
                        "region_pair": [left, right],
                        "component_id": component_id,
                        "source_vertex_path": list(work_path),
                        "anchor_source_vertices": [
                            work_path[index] for index in final_indices
                        ],
                    }
                )

    def _refine_arc(
        self,
        path: Sequence[int],
        start: int,
        end: int,
        region_pair: tuple[int, int],
        normal_sine: float,
    ) -> None:
        if end - start <= 1:
            return
        points = self.core.mesh.vertices
        point_a = points[path[start]]
        point_b = points[path[end]]
        chord = point_b - point_a
        chord_length = float(np.linalg.norm(chord))
        if chord_length <= EPSILON:
            return
        interior = np.asarray([points[path[index]] for index in range(start + 1, end)])
        along = np.einsum("ij,j->i", interior - point_a, chord) / (
            chord_length * chord_length
        )
        projected = point_a + along[:, None] * chord
        distances = np.linalg.norm(interior - projected, axis=1)
        local_index = int(np.argmax(distances))
        maximum = float(distances[local_index])
        criterion = maximum * normal_sine / chord_length
        if criterion <= self.boundary_threshold:
            return
        split = start + 1 + local_index
        source_vertex_id = int(path[split])
        anchor = self._add_anchor(
            source_vertex_id, "recursive_boundary_chord_refinement"
        )
        self.refinement_events.append(
            {
                "region_pair": list(region_pair),
                "source_vertex_id": source_vertex_id,
                "anchor_id": anchor.anchor_id,
                "max_distance": _round(maximum),
                "normal_sine": _round(normal_sine),
                "chord_length": _round(chord_length),
                "criterion": _round(criterion),
                "threshold": self.boundary_threshold,
            }
        )
        self._refine_arc(path, start, split, region_pair, normal_sine)
        self._refine_arc(path, split, end, region_pair, normal_sine)

    def _multi_source_dijkstra(
        self,
        allowed_vertices: set[int],
        sources: Iterable[tuple[int, int, float]],
        fixed_vertices: set[int] | None = None,
        allowed_edges: set[tuple[int, int]] | None = None,
    ) -> tuple[dict[int, int], dict[int, float]]:
        colors: dict[int, int] = {}
        distances: dict[int, float] = {}
        queue: list[tuple[float, int, int]] = []
        for vertex_id, anchor_id, distance in sources:
            vertex_id, anchor_id = int(vertex_id), int(anchor_id)
            if vertex_id not in allowed_vertices:
                continue
            candidate = (float(distance), anchor_id)
            previous = (
                distances.get(vertex_id, math.inf),
                colors.get(vertex_id, 2**63 - 1),
            )
            if candidate < previous:
                distances[vertex_id] = candidate[0]
                colors[vertex_id] = anchor_id
                heapq.heappush(queue, (candidate[0], anchor_id, vertex_id))
        fixed = set() if fixed_vertices is None else fixed_vertices
        while queue:
            distance, anchor_id, vertex_id = heapq.heappop(queue)
            if (distance, anchor_id) != (
                distances.get(vertex_id),
                colors.get(vertex_id),
            ):
                continue
            for neighbor, length in sorted(self.vertex_neighbors[vertex_id].items()):
                if neighbor not in allowed_vertices:
                    continue
                edge = (min(vertex_id, neighbor), max(vertex_id, neighbor))
                if allowed_edges is not None and edge not in allowed_edges:
                    continue
                if neighbor in fixed and neighbor in colors:
                    continue
                candidate = (distance + length, anchor_id)
                previous = (
                    distances.get(neighbor, math.inf),
                    colors.get(neighbor, 2**63 - 1),
                )
                if candidate < previous:
                    distances[neighbor] = candidate[0]
                    colors[neighbor] = anchor_id
                    heapq.heappush(queue, (candidate[0], anchor_id, neighbor))
        return colors, distances

    def color_regions(self) -> tuple[dict[int, dict[int, int]], dict[str, Any]]:
        region_colors: dict[int, dict[int, int]] = {}
        reports = []
        for region_id in range(len(self.proxies)):
            face_ids = np.flatnonzero(self.labels == region_id)
            allowed = {
                int(vertex_id)
                for face_id in face_ids
                for vertex_id in self.core.mesh.faces[face_id]
            }
            region_boundary_edges = {
                (min(int(edge[0]), int(edge[1])), max(int(edge[0]), int(edge[1])))
                for pair, edges in self.boundary_edges.items()
                if region_id in pair
                for edge in edges
            }
            boundary = {
                vertex_id
                for edge in region_boundary_edges
                for vertex_id in edge
            }
            anchors = [
                anchor
                for anchor in self.anchors_by_source.values()
                if anchor.source_vertex_id in allowed
                and region_id in anchor.incident_regions
            ]
            if len(anchors) < 3:
                raise VSAInvariantError(f"region {region_id} has fewer than three anchors")
            boundary_sources = [
                (anchor.source_vertex_id, anchor.anchor_id, 0.0)
                for anchor in anchors
                if anchor.source_vertex_id in boundary
            ]
            if boundary:
                boundary_colors, boundary_distances = self._multi_source_dijkstra(
                    boundary,
                    boundary_sources,
                    allowed_edges=region_boundary_edges,
                )
                if set(boundary_colors) != boundary:
                    raise VSAInvariantError(
                        f"region {region_id} literal boundary flood missed vertices"
                    )
            else:
                boundary_colors, boundary_distances = {}, {}
            interior_sources = [
                (vertex_id, anchor_id, boundary_distances[vertex_id])
                for vertex_id, anchor_id in boundary_colors.items()
            ]
            interior_sources.extend(
                (anchor.source_vertex_id, anchor.anchor_id, 0.0)
                for anchor in anchors
            )
            colors, _ = self._multi_source_dijkstra(
                allowed, interior_sources, fixed_vertices=boundary
            )
            if set(colors) != allowed:
                raise VSAInvariantError(
                    f"region {region_id} literal interior flood missed vertices"
                )
            region_colors[region_id] = colors
            reports.append(
                {
                    "region_id": region_id,
                    "source_face_count": len(face_ids),
                    "source_vertex_count": len(allowed),
                    "anchor_count": len(anchors),
                    "boundary_vertex_count": len(boundary),
                    "boundary_edge_count": len(region_boundary_edges),
                    "boundary_flood_restricted_to_region_boundary_edges": True,
                    "all_vertices_colored": True,
                }
            )
        disagreements = []
        boundary_vertices = sorted(
            {vertex for edges in self.boundary_edges.values() for edge in edges for vertex in edge}
        )
        for vertex_id in boundary_vertices:
            choices = {
                region_id: region_colors[region_id][vertex_id]
                for region_id in self.vertex_regions[vertex_id]
                if region_id in region_colors and vertex_id in region_colors[region_id]
            }
            if len(set(choices.values())) > 1:
                disagreements.append(
                    {"source_vertex_id": vertex_id, "region_anchor_colors": choices}
                )
        return region_colors, {
            "method": "paper_literal_per_region_boundary_then_interior_dijkstra",
            "edge_weight": "source edge Euclidean length",
            "boundary_edge_policy": "only actual region-boundary edges; no vertex-induced shortcut edges",
            "tie_break": ["geodesic_distance", "anchor_id", "source_vertex_id"],
            "shared_boundary_color_disagreement_count": len(disagreements),
            "shared_boundary_color_disagreements": disagreements,
            "repair_applied": False,
            "regions": reports,
        }

    def emit_meta_triangles(
        self, region_colors: dict[int, dict[int, int]]
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        anchors = {anchor.anchor_id: anchor for anchor in self.anchors_by_source.values()}
        output: list[list[int]] = []
        provenance: list[dict[str, Any]] = []
        seen: dict[tuple[int, int, int], int] = {}
        for source_face_id, face in enumerate(self.core.mesh.faces):
            region_id = int(self.labels[source_face_id])
            colors = [region_colors[region_id][int(vertex_id)] for vertex_id in face]
            if len(set(colors)) != 3:
                continue
            key = tuple(sorted(colors))
            if key in seen:
                item = provenance[seen[key]]
                item["source_face_ids"].append(source_face_id)
                item["source_region_ids"] = sorted(
                    {*item["source_region_ids"], region_id}
                )
                continue
            positions = np.asarray([anchors[anchor_id].position for anchor_id in colors])
            normal = np.cross(positions[1] - positions[0], positions[2] - positions[0])
            if float(np.dot(normal, self.core.face_normals[source_face_id])) < 0:
                colors[1], colors[2] = colors[2], colors[1]
            seen[key] = len(output)
            output.append(colors)
            provenance.append(
                {
                    "output_triangle_id": len(output) - 1,
                    "source_face_ids": [source_face_id],
                    "source_region_ids": [region_id],
                    "anchor_ids": list(colors),
                }
            )
        if not output:
            raise VSAInvariantError("literal discrete CDT emitted no meta-triangles")
        return np.asarray(output, dtype=np.int64), provenance

    @staticmethod
    def _triangle_min_angle(points: np.ndarray) -> float:
        lengths = [
            float(np.linalg.norm(points[(index + 1) % 3] - points[(index + 2) % 3]))
            for index in range(3)
        ]
        angles = []
        for index in range(3):
            side_a = lengths[(index + 1) % 3]
            side_b = lengths[(index + 2) % 3]
            opposite = lengths[index]
            cosine = np.clip(
                (side_a * side_a + side_b * side_b - opposite * opposite)
                / max(2.0 * side_a * side_b, EPSILON),
                -1.0,
                1.0,
            )
            angles.append(math.acos(float(cosine)))
        return min(angles)

    @staticmethod
    def _edge_map(triangles: np.ndarray) -> dict[tuple[int, int], list[int]]:
        owners: dict[tuple[int, int], list[int]] = {}
        for triangle_id, triangle in enumerate(triangles):
            for left, right in (
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ):
                edge = (min(int(left), int(right)), max(int(left), int(right)))
                owners.setdefault(edge, []).append(triangle_id)
        return owners

    def edge_swap_pass(
        self,
        triangles: np.ndarray,
        vertices: np.ndarray,
        provenance: list[dict[str, Any]],
        constraint_edges: set[tuple[int, int]],
    ) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
        result = np.asarray(triangles, dtype=np.int64).copy()
        updated = [dict(item) for item in provenance]
        initial_edges = self._edge_map(result)
        edge_owners: dict[tuple[int, int], set[int]] = {
            edge: set(owners) for edge, owners in initial_edges.items()
        }

        def triangle_edges(triangle: np.ndarray) -> list[tuple[int, int]]:
            return [
                (min(int(left), int(right)), max(int(left), int(right)))
                for left, right in (
                    (triangle[0], triangle[1]),
                    (triangle[1], triangle[2]),
                    (triangle[2], triangle[0]),
                )
            ]

        swaps = []
        blocked_constraints = []
        skipped_orientation = []
        for edge in sorted(initial_edges):
            if edge in constraint_edges:
                if len(initial_edges[edge]) == 2:
                    blocked_constraints.append(list(edge))
                continue
            owners = sorted(edge_owners.get(edge, set()))
            if len(owners) != 2:
                continue
            first, second = owners
            region_a = tuple(updated[first]["source_region_ids"])
            region_b = tuple(updated[second]["source_region_ids"])
            if len(region_a) != 1 or region_a != region_b:
                continue
            opposite_a = next(
                int(value) for value in result[first] if int(value) not in edge
            )
            opposite_b = next(
                int(value) for value in result[second] if int(value) not in edge
            )
            new_edge = (min(opposite_a, opposite_b), max(opposite_a, opposite_b))
            if opposite_a == opposite_b or edge_owners.get(new_edge):
                continue
            directed = []
            for triangle_id in owners:
                face = [int(value) for value in result[triangle_id]]
                direction = next(
                    (
                        (face[index], face[(index + 1) % 3])
                        for index in range(3)
                        if {face[index], face[(index + 1) % 3]} == set(edge)
                    ),
                    None,
                )
                directed.append(direction)
            if (
                directed[0] is None
                or directed[1] is None
                or directed[0] == directed[1]
            ):
                skipped_orientation.append(list(edge))
                continue
            point_u, point_v = directed[0]
            candidates = np.asarray(
                [
                    [opposite_a, point_u, opposite_b],
                    [opposite_a, opposite_b, point_v],
                ],
                dtype=np.int64,
            )
            old_score = min(
                self._triangle_min_angle(vertices[result[first]]),
                self._triangle_min_angle(vertices[result[second]]),
            )
            new_score = min(
                self._triangle_min_angle(vertices[candidates[0]]),
                self._triangle_min_angle(vertices[candidates[1]]),
            )
            if new_score <= old_score + 1.0e-12:
                continue
            contributors = sorted(
                {
                    int(face_id)
                    for triangle_id in owners
                    for face_id in updated[triangle_id]["source_face_ids"]
                }
            )
            for triangle_id in owners:
                for old_edge in triangle_edges(result[triangle_id]):
                    current_owners = edge_owners[old_edge]
                    current_owners.discard(triangle_id)
                    if not current_owners:
                        del edge_owners[old_edge]
            result[first], result[second] = candidates
            for triangle_id in owners:
                for inserted_edge in triangle_edges(result[triangle_id]):
                    edge_owners.setdefault(inserted_edge, set()).add(triangle_id)
            for triangle_id in owners:
                updated[triangle_id]["source_face_ids"] = contributors
                updated[triangle_id]["anchor_ids"] = result[triangle_id].tolist()
                updated[triangle_id]["literal_edge_swap"] = True
            swaps.append(
                {
                    "triangle_ids": [first, second],
                    "source_region_id": region_a[0],
                    "removed_edge": list(edge),
                    "inserted_edge": list(new_edge),
                    "minimum_angle_before_degrees": _round(math.degrees(old_score)),
                    "minimum_angle_after_degrees": _round(math.degrees(new_score)),
                }
            )
        return result, updated, {
            "method": "single deterministic all-original-internal-edge sweep",
            "constraint_edges_immutable": True,
            "attempted_original_edge_count": len(initial_edges),
            "blocked_constraint_edge_count": len(blocked_constraints),
            "blocked_constraint_edges": blocked_constraints,
            "skipped_orientation_conflict_edges": skipped_orientation,
            "swap_count": len(swaps),
            "swaps": swaps,
        }

    @staticmethod
    def pebay_quad_well_shapedness(points: np.ndarray) -> float:
        """Reciprocal maximum right-isosceles corner Frobenius aspect.

        Pébay defines the corner-triangle aspect as
        `(||e_prev||^2 + ||e_next||^2) / (4 * triangle_area)`.
        A square has four aspects equal to one.  VSA wants larger quality first,
        so this function returns the reciprocal of their maximum.
        """

        points = np.asarray(points, dtype=np.float64)
        if points.shape != (4, 3):
            raise ValueError("Pébay quad score requires four ordered 3D points")
        aspects = []
        for index in range(4):
            previous = points[index - 1] - points[index]
            following = points[(index + 1) % 4] - points[index]
            area = 0.5 * float(np.linalg.norm(np.cross(previous, following)))
            if area <= EPSILON:
                return 0.0
            aspects.append(
                (float(np.dot(previous, previous)) + float(np.dot(following, following)))
                / (4.0 * area)
            )
        return 1.0 / max(aspects)

    def polygon_edge_removal_pass(
        self,
        triangles: np.ndarray,
        vertices: np.ndarray,
        provenance: list[dict[str, Any]],
        constraint_edges: set[tuple[int, int]],
    ) -> tuple[list[list[int]], dict[str, Any]]:
        triangles = np.asarray(triangles, dtype=np.int64)
        vertices = np.asarray(vertices, dtype=np.float64)
        edge_map = self._edge_map(triangles)

        def oriented_boundary_loop(face_ids: set[int]) -> list[int] | None:
            counts: dict[tuple[int, int], int] = {}
            directed: dict[tuple[int, int], tuple[int, int]] = {}
            for face_id in sorted(face_ids):
                face = triangles[face_id]
                for left, right in (
                    (int(face[0]), int(face[1])),
                    (int(face[1]), int(face[2])),
                    (int(face[2]), int(face[0])),
                ):
                    edge = (min(left, right), max(left, right))
                    counts[edge] = counts.get(edge, 0) + 1
                    directed[edge] = (left, right)
            boundary = [directed[edge] for edge, count in counts.items() if count == 1]
            if len(boundary) < 3:
                return None
            outgoing: dict[int, int] = {}
            incoming: dict[int, int] = {}
            for left, right in boundary:
                if left in outgoing or right in incoming:
                    return None
                outgoing[left] = right
                incoming[right] = left
            if set(outgoing) != set(incoming):
                return None
            start = min(outgoing)
            loop = [start]
            current = start
            while True:
                following = outgoing.get(current)
                if following is None:
                    return None
                if following == start:
                    break
                if following in loop:
                    return None
                loop.append(following)
                current = following
            return loop if len(loop) == len(boundary) else None

        def safe_polygon(face_ids: set[int]) -> dict[str, Any] | None:
            loop = oriented_boundary_loop(face_ids)
            if loop is None:
                return None
            triangle_points = vertices[triangles[sorted(face_ids)]]
            crosses = np.cross(
                triangle_points[:, 1] - triangle_points[:, 0],
                triangle_points[:, 2] - triangle_points[:, 0],
            )
            lengths = np.linalg.norm(crosses, axis=1)
            if np.any(lengths <= EPSILON):
                return None
            reference = np.sum(crosses, axis=0)
            reference_length = float(np.linalg.norm(reference))
            if reference_length <= EPSILON:
                return None
            reference /= reference_length
            signed = (crosses / lengths[:, None]) @ reference
            if float(np.min(signed)) <= 0.0:
                return None
            maximum_angle = float(
                np.max(np.arccos(np.clip(signed, -1.0, 1.0)), initial=0.0)
            )
            if maximum_angle > math.radians(self.polygon_normal_threshold_degrees):
                return None
            helper = np.eye(3)[int(np.argmin(np.abs(reference)))]
            basis_x = np.cross(reference, helper)
            basis_x /= max(float(np.linalg.norm(basis_x)), EPSILON)
            basis_y = np.cross(reference, basis_x)
            boundary_points = vertices[loop]
            projected = np.column_stack(
                (boundary_points @ basis_x, boundary_points @ basis_y)
            )
            turns = []
            for index in range(len(loop)):
                before = projected[index] - projected[index - 1]
                after = projected[(index + 1) % len(loop)] - projected[index]
                turns.append(before[0] * after[1] - before[1] * after[0])
            nonzero = [value for value in turns if abs(value) > 1.0e-12]
            if not nonzero or (min(nonzero) < 0.0 < max(nonzero)):
                return None
            signed_area = 0.5 * float(
                np.sum(
                    projected[:, 0] * np.roll(projected[:, 1], -1)
                    - projected[:, 1] * np.roll(projected[:, 0], -1)
                )
            )
            if abs(signed_area) <= EPSILON:
                return None
            return {
                "polygon": loop,
                "projected_area": abs(signed_area),
                "maximum_normal_deviation_degrees": math.degrees(maximum_angle),
            }

        components: dict[int, set[int]] = {
            triangle_id: {triangle_id} for triangle_id in range(len(triangles))
        }
        component_of = np.arange(len(triangles), dtype=np.int64)
        region_keys: dict[int, tuple[int, ...]] = {
            triangle_id: tuple(provenance[triangle_id]["source_region_ids"])
            for triangle_id in range(len(triangles))
        }
        operations = []
        pass_reports = []
        blocked_constraint_pairs: set[tuple[int, int]] = set()

        def candidate_adjacency() -> dict[tuple[int, int], set[tuple[int, int]]]:
            adjacency: dict[tuple[int, int], set[tuple[int, int]]] = {}
            for edge, owners in edge_map.items():
                if len(owners) != 2:
                    continue
                left = int(component_of[owners[0]])
                right = int(component_of[owners[1]])
                if left == right:
                    continue
                pair = (min(left, right), max(left, right))
                adjacency.setdefault(pair, set()).add(edge)
            return adjacency

        def merge_selected(selected: list[dict[str, Any]], pass_name: str) -> None:
            for item in selected:
                left, right = item["pair"]
                merged = components[left] | components[right]
                components[left] = merged
                del components[right]
                region_keys[left] = region_keys[left]
                del region_keys[right]
                for triangle_id in merged:
                    component_of[triangle_id] = left
                operations.append(
                    {
                        "operation_id": f"literal_edge_remove_{len(operations) + 1:06d}",
                        "pass": pass_name,
                        "removed_edges": [list(edge) for edge in sorted(item["edges"])],
                        "source_region_id": region_keys[left][0],
                        "source_triangle_ids": sorted(merged),
                        "result_polygon": item["evidence"]["polygon"],
                        "projected_area": _round(item["evidence"]["projected_area"]),
                        "pebay_quad_well_shapedness": (
                            None if item.get("quality") is None else _round(item["quality"])
                        ),
                    }
                )

        adjacency = candidate_adjacency()
        quad_candidates = []
        for pair, shared_edges in sorted(adjacency.items()):
            if shared_edges & constraint_edges:
                blocked_constraint_pairs.add(pair)
                continue
            if region_keys[pair[0]] != region_keys[pair[1]] or len(region_keys[pair[0]]) != 1:
                continue
            merged = components[pair[0]] | components[pair[1]]
            evidence = safe_polygon(merged)
            if evidence is None or len(evidence["polygon"]) != 4:
                continue
            quality = self.pebay_quad_well_shapedness(
                vertices[evidence["polygon"]]
            )
            quad_candidates.append(
                {
                    "pair": pair,
                    "edges": shared_edges,
                    "evidence": evidence,
                    "quality": quality,
                }
            )
        selected = []
        touched: set[int] = set()
        for candidate in sorted(
            quad_candidates,
            key=lambda item: (-item["quality"], item["pair"]),
        ):
            if set(candidate["pair"]) & touched:
                continue
            selected.append(candidate)
            touched.update(candidate["pair"])
        merge_selected(selected, "pebay_well_shaped_quad_pass")
        pass_reports.append(
            {
                "pass": "pebay_well_shaped_quad_pass",
                "candidate_count": len(quad_candidates),
                "accepted_edge_removal_count": len(selected),
                "ordering": "descending reciprocal maximum corner Frobenius aspect",
            }
        )

        larger_pass = 0
        while True:
            larger_pass += 1
            candidates = []
            for pair, shared_edges in sorted(candidate_adjacency().items()):
                if shared_edges & constraint_edges:
                    blocked_constraint_pairs.add(pair)
                    continue
                if region_keys[pair[0]] != region_keys[pair[1]] or len(region_keys[pair[0]]) != 1:
                    continue
                merged = components[pair[0]] | components[pair[1]]
                evidence = safe_polygon(merged)
                if evidence is None:
                    continue
                candidates.append(
                    {
                        "pair": pair,
                        "edges": shared_edges,
                        "evidence": evidence,
                        "quality": None,
                    }
                )
            selected = []
            touched = set()
            for candidate in sorted(
                candidates,
                key=lambda item: (-item["evidence"]["projected_area"], item["pair"]),
            ):
                if set(candidate["pair"]) & touched:
                    continue
                selected.append(candidate)
                touched.update(candidate["pair"])
            pass_name = f"geometric_area_polygon_pass_{larger_pass:02d}"
            merge_selected(selected, pass_name)
            pass_reports.append(
                {
                    "pass": pass_name,
                    "candidate_count": len(candidates),
                    "accepted_edge_removal_count": len(selected),
                    "ordering": "strict descending projected geometric area",
                }
            )
            if not selected:
                break

        polygons = []
        polygon_records = []
        for component_id, face_ids in sorted(components.items()):
            evidence = safe_polygon(face_ids)
            if evidence is None:
                if len(face_ids) != 1:
                    raise VSAInvariantError("accepted polygon became invalid")
                polygon = triangles[next(iter(face_ids))].tolist()
                area = 0.5 * float(
                    np.linalg.norm(
                        np.cross(
                            vertices[polygon[1]] - vertices[polygon[0]],
                            vertices[polygon[2]] - vertices[polygon[0]],
                        )
                    )
                )
            else:
                polygon = evidence["polygon"]
                area = evidence["projected_area"]
            polygons.append(polygon)
            polygon_records.append(
                {
                    "polygon_id": len(polygons) - 1,
                    "source_region_id": region_keys[component_id][0]
                    if len(region_keys[component_id]) == 1
                    else None,
                    "source_region_ids": list(region_keys[component_id]),
                    "source_triangle_ids": sorted(face_ids),
                    "projected_area": _round(area),
                    "vertex_ids": polygon,
                }
            )
        removed_constraint_edges = [
            edge
            for item in operations
            for edge in map(tuple, item["removed_edges"])
            if edge in constraint_edges
        ]
        if removed_constraint_edges:
            raise VSAInvariantError("literal polygonization removed a region constraint")
        return polygons, {
            "method": "paper_two_stage_region_constrained_pebay_then_area",
            "pebay_reference": {
                "title": "Planar Quadrangle Quality Measures",
                "doi": "10.1007/s00366-004-0280-8",
                "metric": "reciprocal maximum right-isosceles corner Frobenius aspect",
                "corner_formula": "(||e_prev||^2+||e_next||^2)/(4*corner_triangle_area)",
                "selection_caveat": (
                    "CAD04 names Pébay only as a linked score source and does not "
                    "identify one of Pébay's several measures; this explicit "
                    "maximum-corner Frobenius choice is reproducible but cannot "
                    "establish private-code score parity"
                ),
            },
            "constraint_edges_immutable": True,
            "constraint_edge_count": len(constraint_edges),
            "removed_constraint_edge_count": 0,
            "blocked_constraint_pair_count": len(blocked_constraint_pairs),
            "normal_threshold_degrees": self.polygon_normal_threshold_degrees,
            "operations": operations,
            "edge_removal_count": len(operations),
            "pass_reports": pass_reports,
            "polygon_face_provenance": polygon_records,
            "polygon_count": len(polygons),
            "maximum_polygon_vertex_count": max(map(len, polygons), default=0),
        }

    @staticmethod
    def topology_report(
        triangles: np.ndarray, vertex_count: int | None = None
    ) -> dict[str, Any]:
        triangles = np.asarray(triangles, dtype=np.int64)
        owners: dict[tuple[int, int], list[tuple[int, int]]] = {}
        vertex_faces: dict[int, list[int]] = {}
        degenerate = []
        for triangle_id, triangle in enumerate(triangles):
            values = [int(value) for value in triangle]
            if len(set(values)) != 3:
                degenerate.append(triangle_id)
            for vertex_id in values:
                vertex_faces.setdefault(vertex_id, []).append(triangle_id)
            for left, right in (
                (values[0], values[1]),
                (values[1], values[2]),
                (values[2], values[0]),
            ):
                edge = (min(left, right), max(left, right))
                direction = 1 if (left, right) == edge else -1
                owners.setdefault(edge, []).append((triangle_id, direction))
        nonmanifold = [edge for edge, values in owners.items() if len(values) != 2]
        orientation_conflicts = [
            edge
            for edge, values in owners.items()
            if len(values) == 2 and values[0][1] == values[1][1]
        ]
        bad_vertex_links = []
        for vertex_id, incident in sorted(vertex_faces.items()):
            link: dict[int, set[int]] = {}
            for triangle_id in incident:
                others = [
                    int(value)
                    for value in triangles[triangle_id]
                    if int(value) != vertex_id
                ]
                if len(others) != 2:
                    continue
                link.setdefault(others[0], set()).add(others[1])
                link.setdefault(others[1], set()).add(others[0])
            if not link:
                bad_vertex_links.append(vertex_id)
                continue
            start = min(link)
            seen = {start}
            stack = [start]
            while stack:
                current = stack.pop()
                for neighbor in link[current]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        stack.append(neighbor)
            if len(seen) != len(link) or any(len(values) != 2 for values in link.values()):
                bad_vertex_links.append(vertex_id)
        active_vertices = sorted(vertex_faces)
        unused_vertices = (
            []
            if vertex_count is None
            else sorted(set(range(vertex_count)) - set(active_vertices))
        )
        histogram = {
            str(count): sum(len(values) == count for values in owners.values())
            for count in sorted({len(values) for values in owners.values()})
        }
        closed = (
            not nonmanifold
            and not degenerate
            and not bad_vertex_links
            and not unused_vertices
        )
        return {
            "edge_owner_histogram": histogram,
            "boundary_or_nonmanifold_edges": [list(edge) for edge in nonmanifold],
            "orientation_conflict_edges": [list(edge) for edge in orientation_conflicts],
            "degenerate_triangle_ids": degenerate,
            "vertex_link_nonmanifold": bad_vertex_links,
            "unused_vertex_ids": unused_vertices,
            "active_vertex_count": len(active_vertices),
            "closed_two_manifold": closed,
            "consistently_oriented": not orientation_conflicts,
            "passed": closed and not orientation_conflicts,
        }

    def _reindex_anchors(self) -> list[Anchor]:
        ordered = sorted(
            self.anchors_by_source.values(), key=lambda item: item.source_vertex_id
        )
        self.anchors_by_source = {
            item.source_vertex_id: Anchor(
                anchor_id=index,
                source_vertex_id=item.source_vertex_id,
                incident_regions=item.incident_regions,
                position=item.position,
                origin=item.origin,
            )
            for index, item in enumerate(ordered)
        }
        for event in self.refinement_events:
            event["anchor_id"] = self.anchors_by_source[
                event["source_vertex_id"]
            ].anchor_id
        return sorted(self.anchors_by_source.values(), key=lambda item: item.anchor_id)

    def _constraint_edges(self) -> set[tuple[int, int]]:
        constraints = set()
        for arc in self.boundary_arcs:
            anchor_ids = [
                self.anchors_by_source[source_vertex_id].anchor_id
                for source_vertex_id in arc["anchor_source_vertices"]
            ]
            for left, right in zip(anchor_ids, anchor_ids[1:]):
                if left != right:
                    constraints.add((min(left, right), max(left, right)))
        return constraints

    def extract(self) -> LiteralExtractionResult:
        self.create_initial_anchors()
        self.refine_boundaries()
        anchors = self._reindex_anchors()
        vertices = np.asarray([anchor.position for anchor in anchors], dtype=np.float64)
        constraint_edges = self._constraint_edges()
        colors, coloring_report = self.color_regions()
        raw_triangles, provenance = self.emit_meta_triangles(colors)
        raw_meta_edges = set(self._edge_map(raw_triangles))
        missing_raw_constraints = sorted(constraint_edges - raw_meta_edges)
        topology_before_swap = self.topology_report(raw_triangles, len(vertices))
        triangles, provenance, swap_report = self.edge_swap_pass(
            raw_triangles, vertices, provenance, constraint_edges
        )
        for triangle_id, triangle in enumerate(triangles):
            provenance[triangle_id]["output_triangle_id"] = triangle_id
            provenance[triangle_id]["anchor_ids"] = triangle.tolist()
        topology = self.topology_report(triangles, len(vertices))
        final_meta_edges = set(self._edge_map(triangles))
        missing_final_constraints = sorted(constraint_edges - final_meta_edges)
        polygons, polygon_report = self.polygon_edge_removal_pass(
            triangles, vertices, provenance, constraint_edges
        )
        topology.update(
            {
                "vertex_count": len(vertices),
                "triangle_count": len(triangles),
                "polygon_count_after_edge_removal": len(polygons),
                "region_boundary_constraint_count": len(constraint_edges),
                "missing_constraint_edges_before_swap": [
                    list(edge) for edge in missing_raw_constraints
                ],
                "missing_constraint_edges_after_swap": [
                    list(edge) for edge in missing_final_constraints
                ],
                "all_region_boundary_constraints_realized": not missing_final_constraints,
            }
        )
        topology["passed"] = bool(
            topology["passed"] and not missing_final_constraints
        )
        return LiteralExtractionResult(
            vertices=vertices,
            triangles=triangles,
            polygons=polygons,
            anchors=anchors,
            boundary_arcs=self.boundary_arcs,
            constraint_edges=constraint_edges,
            refinement_events=self.refinement_events,
            meta_triangle_provenance=provenance,
            coloring_report=coloring_report,
            topology_report=topology,
            postprocess_report={
                "repair_applied": False,
                "constraint_realization": {
                    "constraints_are_immutable": True,
                    "missing_before_swap": [list(edge) for edge in missing_raw_constraints],
                    "missing_after_swap": [list(edge) for edge in missing_final_constraints],
                    "passed": not missing_final_constraints,
                },
                "raw_topology_before_edge_swap": topology_before_swap,
                "literal_region_internal_edge_swap": swap_report,
                "literal_region_constrained_edge_removal": polygon_report,
            },
        )


def extraction_to_dict(result: LiteralExtractionResult) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "algorithm": "CAD04_Section4_literal_no_repair",
        "repair_applied": False,
        "anchors": [
            {
                "anchor_id": anchor.anchor_id,
                "source_vertex_id": anchor.source_vertex_id,
                "incident_regions": list(anchor.incident_regions),
                "position": [_round(value) for value in anchor.position],
                "origin": anchor.origin,
            }
            for anchor in result.anchors
        ],
        "boundary_arcs": result.boundary_arcs,
        "constraint_edges": [list(edge) for edge in sorted(result.constraint_edges)],
        "refinement_events": result.refinement_events,
        "coloring": result.coloring_report,
        "meta_triangle_provenance": result.meta_triangle_provenance,
        "topology": result.topology_report,
        "postprocess": result.postprocess_report,
        "polygons": result.postprocess_report[
            "literal_region_constrained_edge_removal"
        ]["polygon_face_provenance"],
    }


def write_obj(
    path: str | Path,
    vertices: np.ndarray,
    faces: Sequence[Sequence[int]],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"v {point[0]:.17g} {point[1]:.17g} {point[2]:.17g}" for point in vertices]
    lines.extend("f " + " ".join(str(int(value) + 1) for value in face) for face in faces)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
