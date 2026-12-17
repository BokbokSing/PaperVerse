#!/usr/bin/env python3
"""Deterministic VSA extensions kept separate from literal CAD04 parity.

The exact L2 and L2,1 integrals come from :mod:`paper_literal_partition`.
Hierarchical component allocation and the convergent face-switch pass are
post-paper research/engineering operations and are recorded as such.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any, Literal, Sequence

import numpy as np

from .core import (
    EPSILON,
    PaperVSA,
    Proxy,
    TriangleMesh,
    VSAConfig,
    VSAInvariantError,
    VSAResult,
    _round,
)


@dataclass(frozen=True)
class OptimizedConfig:
    metric: Literal["l2", "l21"] = "l21"
    max_proxy_count: int = 128
    random_seed: int = 2004
    warmup_lloyd_iterations: int = 2
    minimum_closed_component_proxies: int = 4
    minimum_relative_insertion_gain: float = 0.0
    switch_maximum_sweeps: int = 20
    switch_relative_tolerance: float = 1.0e-12
    switch_absolute_tolerance: float = 1.0e-14

    def __post_init__(self) -> None:
        if self.metric not in ("l2", "l21"):
            raise ValueError(f"unsupported metric: {self.metric}")
        if self.max_proxy_count < 1:
            raise ValueError("max_proxy_count must be positive")
        if not 0 <= self.warmup_lloyd_iterations <= 20:
            raise ValueError("warmup_lloyd_iterations must be in 0..20")
        if self.minimum_closed_component_proxies < 1:
            raise ValueError("minimum_closed_component_proxies must be positive")
        if self.minimum_relative_insertion_gain < 0:
            raise ValueError("minimum_relative_insertion_gain must be non-negative")
        if self.switch_maximum_sweeps < 1:
            raise ValueError("switch_maximum_sweeps must be positive")


@dataclass
class OptimizedResult:
    core: PaperVSA
    partition: VSAResult
    allocation_report: dict[str, Any]
    switch_report: dict[str, Any]


@dataclass
class _RegionStats:
    area: float
    first: np.ndarray
    second: np.ndarray
    normal_sum: np.ndarray
    face_count: int

    def copy(self) -> "_RegionStats":
        return _RegionStats(
            self.area,
            self.first.copy(),
            self.second.copy(),
            self.normal_sum.copy(),
            self.face_count,
        )


class OptimizedVSA:
    """Component-safe hierarchical initialization plus convergent switches."""

    def __init__(self, mesh: TriangleMesh, config: OptimizedConfig):
        if config.max_proxy_count > len(mesh.faces):
            raise ValueError("max_proxy_count cannot exceed face count")
        literal_iterations = max(2, config.warmup_lloyd_iterations)
        self.config = config
        self.core = PaperVSA(
            mesh,
            VSAConfig(
                metric=config.metric,
                proxy_count=config.max_proxy_count,
                seed_method="incremental_farthest",
                random_seed=config.random_seed,
                lloyd_iterations=literal_iterations,
            ),
        )
        self._face_second = self._build_face_second_moments()

    def _build_face_second_moments(self) -> np.ndarray:
        result = np.zeros((len(self.core.mesh.faces), 3, 3), dtype=np.float64)
        for face_id, (triangle, area) in enumerate(
            zip(self.core.triangles, self.core.areas, strict=True)
        ):
            summed = triangle.sum(axis=0)
            result[face_id] = float(area) / 12.0 * (
                triangle.T @ triangle + np.outer(summed, summed)
            )
        return result

    def _component_is_closed(self, component: np.ndarray) -> bool:
        members = set(int(value) for value in component)
        for owners in self.core.edge_owners.values():
            inside = sum(int(owner) in members for owner in owners)
            if inside and len(owners) != 2:
                return False
        return True

    def _face_proxy_error_column(self, seed_face: int) -> np.ndarray:
        return self.core.error_matrix([self.core.face_proxy(int(seed_face))])[:, 0]

    def hierarchical_seeds(self) -> tuple[list[int], dict[str, Any]]:
        """Allocate extractable component minima, then global farthest seeds.

        This is deliberately not the CAD04 incremental initializer: it inserts
        seeds without re-flooding after every insertion, which makes the large
        real mesh tractable and keeps the distinction machine-readable.
        """

        components = self.core.face_components
        closed = [self._component_is_closed(component) for component in components]
        minima = [
            min(
                len(component),
                self.config.minimum_closed_component_proxies if is_closed else 1,
            )
            for component, is_closed in zip(components, closed, strict=True)
        ]
        minimum_total = sum(minima)
        if minimum_total > self.config.max_proxy_count:
            raise VSAInvariantError(
                "max proxy count is smaller than the component extractability minimum: "
                f"{self.config.max_proxy_count} < {minimum_total}"
            )

        seeds: list[int] = []
        component_of_face = np.full(len(self.core.mesh.faces), -1, dtype=np.int64)
        for component_id, component in enumerate(components):
            component_of_face[component] = component_id
            first = int(
                min(
                    component,
                    key=lambda face_id: (-self.core.areas[int(face_id)], int(face_id)),
                )
            )
            seeds.append(first)
        minimum_error = np.full(len(self.core.mesh.faces), math.inf, dtype=np.float64)
        for seed in seeds:
            column = self._face_proxy_error_column(seed)
            component_id = int(component_of_face[seed])
            ids = components[component_id]
            minimum_error[ids] = np.minimum(minimum_error[ids], column[ids])

        insertion_events: list[dict[str, Any]] = []

        def insert(component_id: int, reason: str) -> bool:
            ids = components[component_id]
            used = set(seeds)
            candidates = [int(value) for value in ids if int(value) not in used]
            if not candidates:
                return False
            seed = min(candidates, key=lambda face_id: (-minimum_error[face_id], face_id))
            prior = float(np.sum(minimum_error[ids][np.isfinite(minimum_error[ids])]))
            column = self._face_proxy_error_column(seed)
            updated = np.minimum(minimum_error[ids], column[ids])
            after = float(updated.sum())
            gain = max(0.0, prior - after)
            minimum_error[ids] = updated
            seeds.append(seed)
            insertion_events.append(
                {
                    "proxy_count_after": len(seeds),
                    "component_id": component_id,
                    "seed_face": seed,
                    "reason": reason,
                    "surrogate_energy_before": _round(prior),
                    "surrogate_energy_after": _round(after),
                    "surrogate_gain": _round(gain),
                }
            )
            return True

        for component_id, minimum in enumerate(minima):
            while sum(int(component_of_face[seed]) == component_id for seed in seeds) < minimum:
                if not insert(component_id, "closed_component_extractability_minimum"):
                    break

        previous_surrogate = float(np.sum(minimum_error[np.isfinite(minimum_error)]))
        stopped_by_gain = False
        while len(seeds) < self.config.max_proxy_count:
            component_energy = [float(minimum_error[component].sum()) for component in components]
            component_id = min(
                range(len(components)),
                key=lambda value: (-component_energy[value], value),
            )
            before = previous_surrogate
            if not insert(component_id, "global_maximum_surrogate_distortion"):
                break
            after = float(np.sum(minimum_error[np.isfinite(minimum_error)]))
            relative_gain = (before - after) / max(abs(before), EPSILON)
            insertion_events[-1]["global_relative_gain"] = _round(relative_gain, 16)
            previous_surrogate = after
            if (
                len(seeds) >= minimum_total
                and relative_gain < self.config.minimum_relative_insertion_gain
            ):
                stopped_by_gain = True
                break

        return seeds, {
            "schema_version": "1.0",
            "method": "component_minimum_then_batched_global_farthest_face_proxy",
            "paper_literal": False,
            "source_component_count": len(components),
            "component_closed": closed,
            "component_face_counts": [len(value) for value in components],
            "component_minimum_proxy_counts": minima,
            "minimum_total_proxy_count": minimum_total,
            "requested_maximum_proxy_count": self.config.max_proxy_count,
            "actual_proxy_count": len(seeds),
            "minimum_relative_insertion_gain": self.config.minimum_relative_insertion_gain,
            "stopped_by_minimum_relative_gain": stopped_by_gain,
            "seed_faces": seeds,
            "insertions": insertion_events,
        }

    def initialize_partition(self) -> tuple[VSAResult, dict[str, Any]]:
        seeds, allocation = self.hierarchical_seeds()
        self.core.seed_faces = list(seeds)
        self.core.proxies = [self.core.face_proxy(face_id) for face_id in seeds]
        self.core.labels = self.core.flood(seeds, self.core.proxies)
        self.core.proxies = self.core._refit(self.core.labels)
        initial_energy = self.core.total_energy()
        self.core.energy_curve = [
            {
                "iteration": 0,
                "stage": "optimized_hierarchical_initial_partition_and_refit",
                "total_energy": _round(initial_energy),
                "accepted": True,
                "paper_literal": False,
            }
        ]
        self.core.events = [
            {
                "event": "optimized_hierarchical_initialization",
                "paper_literal": False,
                "seed_faces": list(seeds),
            }
        ]
        for iteration in range(1, self.config.warmup_lloyd_iterations + 1):
            self.core.lloyd_step(iteration)
        self.core.validate_partition()
        result = self._result("before_convergent_switch")
        return result, allocation

    def _stats_for_faces(self, face_ids: np.ndarray) -> _RegionStats:
        area = float(self.core.areas[face_ids].sum())
        return _RegionStats(
            area=area,
            first=np.sum(
                self.core.face_centroids[face_ids] * self.core.areas[face_ids, None],
                axis=0,
            ),
            second=np.sum(self._face_second[face_ids], axis=0),
            normal_sum=np.sum(
                self.core.face_normals[face_ids] * self.core.areas[face_ids, None],
                axis=0,
            ),
            face_count=len(face_ids),
        )

    def _face_stats(self, face_id: int) -> _RegionStats:
        area = float(self.core.areas[face_id])
        return _RegionStats(
            area=area,
            first=self.core.face_centroids[face_id] * area,
            second=self._face_second[face_id].copy(),
            normal_sum=self.core.face_normals[face_id] * area,
            face_count=1,
        )

    @staticmethod
    def _combine(left: _RegionStats, right: _RegionStats, sign: int) -> _RegionStats:
        return _RegionStats(
            area=left.area + sign * right.area,
            first=left.first + sign * right.first,
            second=left.second + sign * right.second,
            normal_sum=left.normal_sum + sign * right.normal_sum,
            face_count=left.face_count + sign * right.face_count,
        )

    def _stats_energy(self, stats: _RegionStats) -> float:
        if stats.face_count <= 0 or stats.area <= EPSILON:
            return math.inf
        if self.config.metric == "l21":
            return max(0.0, 2.0 * (stats.area - float(np.linalg.norm(stats.normal_sum))))
        center = stats.first / stats.area
        covariance = stats.second - stats.area * np.outer(center, center)
        covariance = 0.5 * (covariance + covariance.T)
        return max(0.0, float(np.linalg.eigvalsh(covariance)[0]))

    def _move_delta(
        self,
        face_id: int,
        source: int,
        destination: int,
        stats: Sequence[_RegionStats],
    ) -> float:
        face = self._face_stats(face_id)
        before = self._stats_energy(stats[source]) + self._stats_energy(stats[destination])
        after = self._stats_energy(self._combine(stats[source], face, -1)) + self._stats_energy(
            self._combine(stats[destination], face, 1)
        )
        return float(after - before)

    def _removal_keeps_connected(self, face_id: int, source: int, labels: np.ndarray) -> bool:
        members = int(np.sum(labels == source))
        if members <= 1:
            return False
        neighbors = [
            int(value)
            for value in self.core.face_neighbors[face_id]
            if int(value) != face_id and int(labels[int(value)]) == source
        ]
        if len(neighbors) <= 1:
            return True
        targets = set(neighbors[1:])
        seen = {neighbors[0]}
        stack = [neighbors[0]]
        while stack and targets - seen:
            current = stack.pop()
            for neighbor in self.core.face_neighbors[current]:
                neighbor = int(neighbor)
                if neighbor == face_id or neighbor in seen or int(labels[neighbor]) != source:
                    continue
                seen.add(neighbor)
                stack.append(neighbor)
        return targets <= seen

    def _boundary_moves(self, labels: np.ndarray) -> list[tuple[int, int, int]]:
        moves: set[tuple[int, int, int]] = set()
        for face_id, neighbors in enumerate(self.core.face_neighbors):
            source = int(labels[face_id])
            for neighbor in neighbors:
                destination = int(labels[int(neighbor)])
                if destination != source:
                    moves.add((face_id, source, destination))
        return sorted(moves)

    def convergent_switch(self) -> dict[str, Any]:
        labels = self.core.labels.copy()
        stats = [
            self._stats_for_faces(np.flatnonzero(labels == region_id))
            for region_id in range(len(self.core.proxies))
        ]
        initial_energy = float(sum(self._stats_energy(item) for item in stats))
        curve = [{"sweep": 0, "total_energy": _round(initial_energy), "accepted_moves": 0}]
        operations: list[dict[str, Any]] = []
        converged = False
        for sweep in range(1, self.config.switch_maximum_sweeps + 1):
            before = float(sum(self._stats_energy(item) for item in stats))
            tolerance = max(
                self.config.switch_absolute_tolerance,
                abs(before) * self.config.switch_relative_tolerance,
            )
            queue: list[tuple[float, int, int, int]] = []
            pending: set[tuple[int, int, int]] = set()

            def enqueue(face_id: int, source: int, destination: int) -> None:
                key = (int(face_id), int(source), int(destination))
                if key in pending or source == destination or stats[source].face_count <= 1:
                    return
                if int(labels[face_id]) != source:
                    return
                if not any(
                    int(labels[int(neighbor)]) == destination
                    for neighbor in self.core.face_neighbors[face_id]
                ):
                    return
                delta = self._move_delta(face_id, source, destination, stats)
                if delta < -tolerance:
                    heapq.heappush(queue, (delta, face_id, source, destination))
                    pending.add(key)

            for face_id, source, destination in self._boundary_moves(labels):
                enqueue(face_id, source, destination)
            accepted = 0
            while queue:
                _, face_id, recorded_source, destination = heapq.heappop(queue)
                pending.discard((face_id, recorded_source, destination))
                source = int(labels[face_id])
                if source != recorded_source or source == destination or stats[source].face_count <= 1:
                    continue
                if not any(int(labels[int(n)]) == destination for n in self.core.face_neighbors[face_id]):
                    continue
                delta = self._move_delta(face_id, source, destination, stats)
                current_energy = float(sum(self._stats_energy(item) for item in stats))
                current_tolerance = max(
                    self.config.switch_absolute_tolerance,
                    abs(current_energy) * self.config.switch_relative_tolerance,
                )
                if delta >= -current_tolerance:
                    continue
                if not self._removal_keeps_connected(face_id, source, labels):
                    continue
                face_stats = self._face_stats(face_id)
                stats[source] = self._combine(stats[source], face_stats, -1)
                stats[destination] = self._combine(stats[destination], face_stats, 1)
                labels[face_id] = destination
                accepted += 1
                operations.append(
                    {
                        "operation_id": f"switch_{len(operations) + 1:08d}",
                        "sweep": sweep,
                        "face_id": face_id,
                        "source_region": source,
                        "destination_region": destination,
                        "exact_energy_delta": _round(delta, 16),
                        "strictly_energy_decreasing": True,
                        "source_connected_after_move": True,
                    }
                )
                # Continue the switch front immediately.  This avoids delaying
                # newly exposed faces until another global sweep while keeping
                # every accepted operation individually audited.
                affected_faces = {face_id}
                affected_faces.update(int(value) for value in self.core.face_neighbors[face_id])
                for affected in sorted(affected_faces):
                    current_source = int(labels[affected])
                    destinations = sorted(
                        {
                            int(labels[int(neighbor)])
                            for neighbor in self.core.face_neighbors[affected]
                            if int(labels[int(neighbor)]) != current_source
                        }
                    )
                    for current_destination in destinations:
                        enqueue(affected, current_source, current_destination)
            after = float(sum(self._stats_energy(item) for item in stats))
            curve.append(
                {
                    "sweep": sweep,
                    "total_energy": _round(after),
                    "previous_total_energy": _round(before),
                    "signed_delta": _round(after - before, 16),
                    "accepted_moves": accepted,
                }
            )
            if accepted == 0:
                converged = True
                break

        self.core.labels = labels
        self.core.proxies = self.core._refit(labels)
        self.core.seed_faces = self.core.choose_region_seeds(labels, self.core.proxies)
        invariant = self.core.validate_partition()
        final_energy = self.core.total_energy(labels, self.core.proxies)
        curve[-1]["refit_exact_total_energy"] = _round(final_energy)
        monotonic = all(
            float(right["total_energy"]) <= float(left["total_energy"]) + max(
                self.config.switch_absolute_tolerance,
                abs(float(left["total_energy"])) * self.config.switch_relative_tolerance,
            )
            for left, right in zip(curve, curve[1:])
        )
        return {
            "schema_version": "1.0",
            "method": "deterministic_strict_exact_energy_boundary_face_switch",
            "paper_literal": False,
            "academic_basis": "post-paper convergent switch operation; clean-room implementation",
            "metric": self.config.metric,
            "initial_total_energy": _round(initial_energy),
            "final_total_energy": _round(final_energy),
            "energy_curve": curve,
            "operation_count": len(operations),
            "operations": operations,
            "converged_no_admissible_negative_move": converged,
            "maximum_sweeps_reached": not converged,
            "strict_energy_monotonic_non_increasing": monotonic,
            "partition_invariants": invariant,
        }

    def _result(self, stage: str) -> VSAResult:
        invariants = self.core.validate_partition()
        invariants.update(
            {
                "optimized_stage": stage,
                "paper_literal": False,
                "energy_monotonic_non_increasing": all(
                    float(right["total_energy"])
                    <= float(left["total_energy"])
                    + self.core._energy_tolerance(float(left["total_energy"]))
                    for left, right in zip(self.core.energy_curve, self.core.energy_curve[1:])
                ),
            }
        )
        return VSAResult(
            labels=self.core.labels.copy(),
            proxies=list(self.core.proxies),
            seed_faces=list(self.core.seed_faces),
            energy_curve=list(self.core.energy_curve),
            events=list(self.core.events),
            invariants=invariants,
            parameters={
                "metric": self.config.metric,
                "max_proxy_count": self.config.max_proxy_count,
                "random_seed": self.config.random_seed,
                "warmup_lloyd_iterations": self.config.warmup_lloyd_iterations,
                "algorithm": "vsa_optimized_research",
                "paper_literal": False,
            },
            region_adjacency=self.core.region_adjacency(),
        )

    def run(self) -> OptimizedResult:
        _, allocation = self.initialize_partition()
        switch = self.convergent_switch()
        partition = self._result("after_convergent_switch")
        partition.energy_curve.append(
            {
                "iteration": len(partition.energy_curve),
                "stage": "optimized_convergent_switch_final",
                "total_energy": _round(self.core.total_energy()),
                "accepted": switch["converged_no_admissible_negative_move"],
                "paper_literal": False,
            }
        )
        return OptimizedResult(self.core, partition, allocation, switch)
