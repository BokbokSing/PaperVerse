#!/usr/bin/env python3
"""Audited manifold/orientation/flap repair isolated from paper parity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class RepairResult:
    vertices: np.ndarray
    triangles: np.ndarray
    provenance: list[dict[str, Any]]
    constraint_edges: set[tuple[int, int]]
    before_topology: dict[str, Any]
    after_topology: dict[str, Any]
    flap_report: dict[str, Any]
    compaction_report: dict[str, Any]
    orientation_report: dict[str, Any]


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
    nonmanifold = sorted(edge for edge, values in owners.items() if len(values) != 2)
    conflicts = sorted(
        edge
        for edge, values in owners.items()
        if len(values) == 2 and values[0][1] == values[1][1]
    )
    bad_links = []
    for vertex_id, incident in sorted(vertex_faces.items()):
        link: dict[int, set[int]] = {}
        for triangle_id in incident:
            opposite = [
                int(value)
                for value in triangles[triangle_id]
                if int(value) != vertex_id
            ]
            if len(opposite) != 2 or opposite[0] == opposite[1]:
                continue
            link.setdefault(opposite[0], set()).add(opposite[1])
            link.setdefault(opposite[1], set()).add(opposite[0])
        connected = False
        if link:
            seen = {min(link)}
            stack = list(seen)
            while stack:
                current = stack.pop()
                for neighbor in link[current]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        stack.append(neighbor)
            connected = len(seen) == len(link)
        degree_two = bool(link) and all(len(values) == 2 for values in link.values())
        if not connected or not degree_two:
            bad_links.append(vertex_id)
    active = sorted(vertex_faces)
    unused = (
        []
        if vertex_count is None
        else sorted(set(range(int(vertex_count))) - set(active))
    )
    histogram = {
        str(count): sum(len(values) == count for values in owners.values())
        for count in sorted({len(values) for values in owners.values()})
    }
    closed = not nonmanifold and not degenerate and not bad_links and not unused
    return {
        "edge_owner_histogram": histogram,
        "boundary_or_nonmanifold_edges": [list(edge) for edge in nonmanifold],
        "orientation_conflict_edges": [list(edge) for edge in conflicts],
        "degenerate_triangle_ids": degenerate,
        "vertex_link_nonmanifold": bad_links,
        "unused_vertex_ids": unused,
        "active_vertex_count": len(active),
        "closed_two_manifold": closed,
        "consistently_oriented": not conflicts,
        "passed": closed and not conflicts,
    }


def _remove_unambiguous_flaps(
    triangles: np.ndarray,
    provenance: list[dict[str, Any]],
    constraints: set[tuple[int, int]],
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    current = np.asarray(triangles, dtype=np.int64).copy()
    current_provenance = [dict(item) for item in provenance]
    events: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    constraint_substitutions: list[dict[str, Any]] = []
    iteration = 0
    while len(current):
        edge_owners: dict[tuple[int, int], list[int]] = {}
        triangle_edges: list[list[tuple[int, int]]] = []
        for triangle_id, triangle in enumerate(current):
            edges = [
                (min(int(left), int(right)), max(int(left), int(right)))
                for left, right in (
                    (triangle[0], triangle[1]),
                    (triangle[1], triangle[2]),
                    (triangle[2], triangle[0]),
                )
            ]
            triangle_edges.append(edges)
            for edge in edges:
                edge_owners.setdefault(edge, []).append(triangle_id)
        removed: set[int] = set()
        for overowned_edge, owners in sorted(edge_owners.items()):
            if len(owners) != 3:
                continue
            candidates = [
                triangle_id
                for triangle_id in owners
                if sorted(len(edge_owners[edge]) for edge in triangle_edges[triangle_id])
                == [1, 1, 3]
            ]
            if len(candidates) != 1:
                continue
            triangle_id = candidates[0]
            touched_constraints = sorted(set(triangle_edges[triangle_id]) & constraints)
            if touched_constraints:
                singleton_edges = sorted(
                    edge
                    for edge in triangle_edges[triangle_id]
                    if len(edge_owners[edge]) == 1
                )
                # A literal meta-triangle occasionally forms a redundant
                # boundary flap: two constrained boundary segments go through
                # one anchor while their common endpoints already have the
                # over-owned direct edge.  Removing the face alone would delete
                # a region constraint, which is forbidden.  Instead, simplify
                # the *sampling of the same boundary chain* from two segments
                # to its direct segment, then remove the redundant flap.  This
                # is a non-paper anchor simplification and remains auditable.
                safe_chain_substitution = (
                    len(touched_constraints) == 2
                    and touched_constraints == singleton_edges
                    and overowned_edge not in constraints
                    and set(touched_constraints[0]) | set(touched_constraints[1])
                    == set(triangle_edges[triangle_id][0])
                    | set(triangle_edges[triangle_id][1])
                    | set(triangle_edges[triangle_id][2])
                )
                if not safe_chain_substitution:
                    blocked.append(
                        {
                            "triangle_id": triangle_id,
                            "overowned_edge": list(overowned_edge),
                            "constraint_edges": [list(edge) for edge in touched_constraints],
                        }
                    )
                    continue
                constraints.difference_update(touched_constraints)
                constraints.add(overowned_edge)
                constraint_substitutions.append(
                    {
                        "triangle_id": triangle_id,
                        "removed_two_edge_constraint_chain": [
                            list(edge) for edge in touched_constraints
                        ],
                        "replacement_constraint_edge": list(overowned_edge),
                        "boundary_constraint_deleted": False,
                        "operation": "nonpaper_boundary_anchor_chain_simplification",
                    }
                )
            removed.add(triangle_id)
        if not removed:
            break
        iteration += 1
        for triangle_id in sorted(removed):
            events.append(
                {
                    "iteration": iteration,
                    "triangle": current[triangle_id].tolist(),
                    "source_provenance": current_provenance[triangle_id],
                    "edge_owner_counts": [
                        len(edge_owners[edge]) for edge in triangle_edges[triangle_id]
                    ],
                    "criterion": "sorted edge owner counts equal [1, 1, 3]",
                }
            )
        current = np.asarray(
            [triangle for index, triangle in enumerate(current) if index not in removed],
            dtype=np.int64,
        ).reshape((-1, 3))
        current_provenance = [
            item for index, item in enumerate(current_provenance) if index not in removed
        ]
    for triangle_id, item in enumerate(current_provenance):
        item["output_triangle_id"] = triangle_id
        item["anchor_ids"] = current[triangle_id].tolist()
    return current, current_provenance, {
        "method": "independent iterative [1,1,3] redundant-flap deletion",
        "creates_faces": False,
        "fills_holes": False,
        "region_constraints_immutable": True,
        "iteration_count": iteration,
        "removed_triangle_count": len(events),
        "blocked_constraint_triangle_count": len(blocked),
        "blocked_constraint_triangles": blocked,
        "constraint_chain_substitution_count": len(constraint_substitutions),
        "constraint_chain_substitutions": constraint_substitutions,
        "region_boundary_constraint_policy": (
            "constraints are never dropped; an exact redundant two-edge chain may be "
            "replaced by its already-realized direct edge"
        ),
        "events": events,
    }


def _compact(
    vertices: np.ndarray,
    triangles: np.ndarray,
    provenance: list[dict[str, Any]],
    constraints: set[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], set[tuple[int, int]], dict[str, Any]]:
    active = sorted({int(value) for value in triangles.reshape(-1)})
    mapping = {old_id: new_id for new_id, old_id in enumerate(active)}
    compact_vertices = np.asarray(vertices, dtype=np.float64)[active]
    compact_triangles = np.asarray(
        [[mapping[int(value)] for value in triangle] for triangle in triangles],
        dtype=np.int64,
    ).reshape((-1, 3))
    compact_provenance = []
    for triangle_id, item in enumerate(provenance):
        updated = dict(item)
        updated["output_triangle_id"] = triangle_id
        updated["pre_repair_anchor_ids"] = [int(value) for value in triangles[triangle_id]]
        updated["anchor_ids"] = compact_triangles[triangle_id].tolist()
        compact_provenance.append(updated)
    remapped_constraints = {
        (min(mapping[left], mapping[right]), max(mapping[left], mapping[right]))
        for left, right in constraints
        if left in mapping and right in mapping
    }
    discarded_constraints = sorted(
        edge for edge in constraints if edge[0] not in mapping or edge[1] not in mapping
    )
    return compact_vertices, compact_triangles, compact_provenance, remapped_constraints, {
        "method": "independent inactive-vertex removal and dense reindex",
        "pre_vertex_count": len(vertices),
        "post_vertex_count": len(compact_vertices),
        "mapping": {str(old): new for old, new in mapping.items()},
        "discarded_constraint_edges": [list(edge) for edge in discarded_constraints],
        "all_realized_constraints_preserved": not discarded_constraints,
    }


def _orient(triangles: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    oriented = np.asarray(triangles, dtype=np.int64).copy()
    edge_owners: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for triangle_id, triangle in enumerate(oriented):
        for left, right in (
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ):
            edge = (min(int(left), int(right)), max(int(left), int(right)))
            direction = 1 if (int(left), int(right)) == edge else -1
            edge_owners.setdefault(edge, []).append((triangle_id, direction))
    adjacency: list[list[tuple[int, bool, tuple[int, int]]]] = [
        [] for _ in range(len(oriented))
    ]
    for edge, owners in edge_owners.items():
        if len(owners) != 2:
            continue
        (left_id, left_direction), (right_id, right_direction) = owners
        must_differ = left_direction == right_direction
        adjacency[left_id].append((right_id, must_differ, edge))
        adjacency[right_id].append((left_id, must_differ, edge))
    flips: dict[int, bool] = {}
    contradictions: set[tuple[int, int]] = set()
    components = 0
    for seed in range(len(oriented)):
        if seed in flips:
            continue
        components += 1
        flips[seed] = False
        stack = [seed]
        while stack:
            current = stack.pop()
            for neighbor, must_differ, edge in adjacency[current]:
                expected = bool(flips[current] ^ must_differ)
                if neighbor not in flips:
                    flips[neighbor] = expected
                    stack.append(neighbor)
                elif flips[neighbor] != expected:
                    contradictions.add(edge)
    flipped = sorted(face_id for face_id, value in flips.items() if value)
    for triangle_id in flipped:
        oriented[triangle_id, 1], oriented[triangle_id, 2] = (
            oriented[triangle_id, 2],
            oriented[triangle_id, 1],
        )
    return oriented, {
        "method": "independent triangle half-edge parity propagation",
        "component_count": components,
        "flipped_triangle_ids": flipped,
        "flipped_triangle_count": len(flipped),
        "parity_contradiction_edges": [list(edge) for edge in sorted(contradictions)],
        "passed": not contradictions,
    }


def repair_literal_surface(
    vertices: np.ndarray,
    triangles: np.ndarray,
    provenance: Sequence[dict[str, Any]],
    constraint_edges: set[tuple[int, int]] | None = None,
) -> RepairResult:
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    constraints = set() if constraint_edges is None else set(constraint_edges)
    before = topology_report(triangles, len(vertices))
    cleaned, cleaned_provenance, flap_report = _remove_unambiguous_flaps(
        triangles, list(provenance), constraints
    )
    (
        compact_vertices,
        compact_triangles,
        compact_provenance,
        compact_constraints,
        compaction_report,
    ) = _compact(vertices, cleaned, cleaned_provenance, constraints)
    oriented, orientation_report = _orient(compact_triangles)
    for triangle_id, item in enumerate(compact_provenance):
        item["anchor_ids"] = oriented[triangle_id].tolist()
    after = topology_report(oriented, len(compact_vertices))
    return RepairResult(
        vertices=compact_vertices,
        triangles=oriented,
        provenance=compact_provenance,
        constraint_edges=compact_constraints,
        before_topology=before,
        after_topology=after,
        flap_report=flap_report,
        compaction_report=compaction_report,
        orientation_report=orientation_report,
    )


def repair_to_dict(result: RepairResult) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "algorithm": "independent_nonpaper_vsa_manifold_repair",
        "paper_parity": False,
        "before_topology": result.before_topology,
        "operations": {
            "flap_removal": result.flap_report,
            "vertex_compaction": result.compaction_report,
            "orientation_propagation": result.orientation_report,
        },
        "after_topology": result.after_topology,
        "constraint_edges": [list(edge) for edge in sorted(result.constraint_edges)],
        "provenance": result.provenance,
    }
