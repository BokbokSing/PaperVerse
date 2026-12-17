#!/usr/bin/env python3
"""Literal paper partitioning without repair or monotonicity rollback.

This module implements the metric and partitioning stages described by
Cohen-Steiner, Alliez, and Desbrun (SIGGRAPH 2004).  It deliberately has no
dependency on semantic parts, texture, dielines, or papercraft constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
from typing import Any, Iterable, Literal, Sequence

import numpy as np


EPSILON = 1.0e-15
MetricName = Literal["l2", "l21"]
SeedMethod = Literal["random", "incremental_farthest"]


class VSAInvariantError(RuntimeError):
    """Raised when coverage, exclusivity, or connectedness is violated."""


@dataclass(frozen=True)
class TriangleMesh:
    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices, dtype=np.float64)
        faces = np.asarray(self.faces, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape (m, 3)")
        if len(vertices) < 3 or len(faces) < 1:
            raise ValueError("mesh must be non-empty")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("face index out of range")
        object.__setattr__(self, "vertices", np.ascontiguousarray(vertices))
        object.__setattr__(self, "faces", np.ascontiguousarray(faces))


@dataclass(frozen=True)
class Proxy:
    center: np.ndarray
    normal: np.ndarray

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=np.float64).reshape(3)
        normal = np.asarray(self.normal, dtype=np.float64).reshape(3)
        length = float(np.linalg.norm(normal))
        if not np.all(np.isfinite(center)) or not np.isfinite(length) or length <= EPSILON:
            raise ValueError("proxy must be finite and have a non-zero normal")
        normal = normal / length
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "normal", normal)


@dataclass(frozen=True)
class VSAConfig:
    metric: MetricName
    proxy_count: int
    seed_method: SeedMethod = "random"
    random_seed: int = 2004
    lloyd_iterations: int = 20
    teleport_interval: int = 0
    teleport_count: int = 0
    energy_relative_tolerance: float = 1.0e-11
    energy_absolute_tolerance: float = 1.0e-14

    def __post_init__(self) -> None:
        if self.metric not in ("l2", "l21"):
            raise ValueError(f"unsupported metric: {self.metric}")
        if self.seed_method not in ("random", "incremental_farthest"):
            raise ValueError(f"unsupported seed method: {self.seed_method}")
        if self.proxy_count < 1:
            raise ValueError("proxy_count must be positive")
        if not 2 <= self.lloyd_iterations <= 20:
            raise ValueError("paper convergence runs must use 2..20 Lloyd iterations")
        if self.teleport_interval < 0 or self.teleport_count < 0:
            raise ValueError("teleport settings must be non-negative")


@dataclass
class VSAResult:
    labels: np.ndarray
    proxies: list[Proxy]
    seed_faces: list[int]
    energy_curve: list[dict[str, Any]]
    events: list[dict[str, Any]]
    invariants: dict[str, Any]
    parameters: dict[str, Any]
    region_adjacency: list[list[int]]


def _round(value: float, digits: int = 12) -> float:
    result = round(float(value), digits)
    return 0.0 if abs(result) < 10.0 ** (-digits) else result


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(type(value).__name__)


def normalized_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class PaperVSA:
    """Deterministic paper-formula proxy fitting and Lloyd partitioning."""

    def __init__(self, mesh: TriangleMesh, config: VSAConfig):
        if config.proxy_count > len(mesh.faces):
            raise ValueError("proxy_count cannot exceed source face count")
        self.mesh = mesh
        self.config = config
        self.triangles = mesh.vertices[mesh.faces]
        cross = np.cross(
            self.triangles[:, 1] - self.triangles[:, 0],
            self.triangles[:, 2] - self.triangles[:, 0],
        )
        double_area = np.linalg.norm(cross, axis=1)
        if np.any(double_area <= EPSILON):
            bad = np.flatnonzero(double_area <= EPSILON)[:8].tolist()
            raise ValueError(f"degenerate source triangles: {bad}")
        self.areas = double_area * 0.5
        self.face_normals = cross / double_area[:, None]
        self.face_centroids = self.triangles.mean(axis=1)
        self.face_neighbors, self.edge_owners = self._build_face_adjacency(mesh.faces)
        self.face_components = self._build_face_components(self.face_neighbors)
        if len(self.face_components) > config.proxy_count:
            raise ValueError(
                f"proxy_count {config.proxy_count} is smaller than source connected-component count "
                f"{len(self.face_components)}"
            )
        self.vertex_faces = self._build_vertex_faces(len(mesh.vertices), mesh.faces)
        self.labels = np.full(len(mesh.faces), -1, dtype=np.int64)
        self.proxies: list[Proxy] = []
        self.seed_faces: list[int] = []
        self.energy_curve: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    @staticmethod
    def _build_face_adjacency(
        faces: np.ndarray,
    ) -> tuple[list[np.ndarray], dict[tuple[int, int], tuple[int, ...]]]:
        edge_to_faces: dict[tuple[int, int], list[int]] = {}
        for face_id, face in enumerate(faces):
            for start, end in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                edge = (int(min(start, end)), int(max(start, end)))
                edge_to_faces.setdefault(edge, []).append(face_id)
        neighbors: list[set[int]] = [set() for _ in range(len(faces))]
        frozen_owners: dict[tuple[int, int], tuple[int, ...]] = {}
        for edge, owners in sorted(edge_to_faces.items()):
            ordered = tuple(sorted(owners))
            frozen_owners[edge] = ordered
            for owner in ordered:
                neighbors[owner].update(other for other in ordered if other != owner)
        return [np.asarray(sorted(items), dtype=np.int64) for items in neighbors], frozen_owners

    @staticmethod
    def _build_vertex_faces(vertex_count: int, faces: np.ndarray) -> list[np.ndarray]:
        owners: list[list[int]] = [[] for _ in range(vertex_count)]
        for face_id, face in enumerate(faces):
            for vertex_id in face:
                owners[int(vertex_id)].append(face_id)
        return [np.asarray(items, dtype=np.int64) for items in owners]

    @staticmethod
    def _build_face_components(face_neighbors: Sequence[np.ndarray]) -> list[np.ndarray]:
        unseen = set(range(len(face_neighbors)))
        components: list[np.ndarray] = []
        while unseen:
            start = min(unseen)
            unseen.remove(start)
            members = [start]
            stack = [start]
            while stack:
                face_id = stack.pop()
                for neighbor in face_neighbors[face_id]:
                    neighbor_id = int(neighbor)
                    if neighbor_id in unseen:
                        unseen.remove(neighbor_id)
                        members.append(neighbor_id)
                        stack.append(neighbor_id)
            components.append(np.asarray(sorted(members), dtype=np.int64))
        return sorted(components, key=lambda values: (-len(values), int(values[0])))

    def face_proxy(self, face_id: int) -> Proxy:
        return Proxy(self.face_centroids[face_id], self.face_normals[face_id])

    def fit_proxy(self, face_ids: Sequence[int] | np.ndarray) -> Proxy:
        """Fit the exact paper proxy for one non-empty region."""

        ids = np.asarray(face_ids, dtype=np.int64)
        if ids.size == 0:
            raise VSAInvariantError("cannot fit an empty region")
        region_area = float(self.areas[ids].sum())
        center = (self.face_centroids[ids] * self.areas[ids, None]).sum(axis=0) / region_area
        average_normal = (self.face_normals[ids] * self.areas[ids, None]).sum(axis=0)
        if self.config.metric == "l21":
            length = float(np.linalg.norm(average_normal))
            if length <= EPSILON:
                normal = self.face_normals[int(ids.min())]
            else:
                normal = average_normal / length
            return Proxy(center, normal)

        # Exact integral covariance.  Barycentric integration gives
        # integral_T xx^T dA = A/12 * (sum(v_i v_i^T) + s s^T), s=sum(v_i).
        triangles = self.triangles[ids]
        second_moment = np.zeros((3, 3), dtype=np.float64)
        for triangle, area in zip(triangles, self.areas[ids], strict=True):
            summed = triangle.sum(axis=0)
            second_moment += float(area) / 12.0 * (
                triangle.T @ triangle + np.outer(summed, summed)
            )
        covariance = second_moment - region_area * np.outer(center, center)
        covariance = 0.5 * (covariance + covariance.T)
        values, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, int(np.argmin(values))]
        alignment = float(np.dot(normal, average_normal))
        if alignment < 0:
            normal = -normal
        elif abs(alignment) <= EPSILON:
            pivot = int(np.argmax(np.abs(normal)))
            if normal[pivot] < 0:
                normal = -normal
        return Proxy(center, normal)

    def face_error(self, face_id: int, proxy: Proxy) -> float:
        """Evaluate Appendix B Equation 3 or Equation 4 exactly."""

        if self.config.metric == "l21":
            delta = self.face_normals[face_id] - proxy.normal
            return float(self.areas[face_id] * np.dot(delta, delta))
        signed = (self.triangles[face_id] - proxy.center) @ proxy.normal
        d1, d2, d3 = (float(value) for value in signed)
        return float(
            self.areas[face_id]
            / 6.0
            * (d1 * d1 + d2 * d2 + d3 * d3 + d1 * d2 + d1 * d3 + d2 * d3)
        )

    def error_matrix(self, proxies: Sequence[Proxy] | None = None) -> np.ndarray:
        """Vectorized exact errors used by the tagged priority flood."""

        active = list(self.proxies if proxies is None else proxies)
        matrix = np.empty((len(self.mesh.faces), len(active)), dtype=np.float64)
        if self.config.metric == "l21":
            normals = np.vstack([proxy.normal for proxy in active])
            delta = self.face_normals[:, None, :] - normals[None, :, :]
            matrix[:] = self.areas[:, None] * np.einsum("fpi,fpi->fp", delta, delta)
            return matrix
        for proxy_id, proxy in enumerate(active):
            signed = np.einsum(
                "fvi,i->fv",
                self.triangles - proxy.center[None, None, :],
                proxy.normal,
            )
            d1, d2, d3 = signed.T
            matrix[:, proxy_id] = self.areas / 6.0 * (
                d1 * d1 + d2 * d2 + d3 * d3 + d1 * d2 + d1 * d3 + d2 * d3
            )
        return matrix

    def flood(
        self,
        seed_faces: Sequence[int],
        proxies: Sequence[Proxy] | None = None,
        precomputed_errors: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run the paper's global distortion-minimizing tagged face flood."""

        active = list(self.proxies if proxies is None else proxies)
        if len(seed_faces) != len(active):
            raise VSAInvariantError("one seed face is required per proxy")
        if len(set(int(value) for value in seed_faces)) != len(seed_faces):
            raise VSAInvariantError("seed faces must be unique")
        if precomputed_errors is None:
            errors = self.error_matrix(active)
        else:
            errors = np.asarray(precomputed_errors, dtype=np.float64)
            expected = (len(self.mesh.faces), len(active))
            if errors.shape != expected:
                raise ValueError(
                    f"precomputed error matrix has shape {errors.shape}, expected {expected}"
                )
        labels = np.full(len(self.mesh.faces), -1, dtype=np.int64)
        queue: list[tuple[float, int, int, int]] = []
        for region_id, seed in sorted(enumerate(seed_faces), key=lambda item: (item[1], item[0])):
            seed = int(seed)
            labels[seed] = region_id
        for region_id, seed in enumerate(seed_faces):
            for neighbor in self.face_neighbors[int(seed)]:
                neighbor_id = int(neighbor)
                if labels[neighbor_id] < 0:
                    heapq.heappush(
                        queue,
                        (float(errors[neighbor_id, region_id]), region_id, neighbor_id, int(seed)),
                    )
        while queue:
            distortion, region_id, face_id, parent_id = heapq.heappop(queue)
            del distortion, parent_id
            if labels[face_id] >= 0:
                continue
            labels[face_id] = region_id
            for neighbor in self.face_neighbors[face_id]:
                neighbor_id = int(neighbor)
                if labels[neighbor_id] < 0:
                    heapq.heappush(
                        queue,
                        (float(errors[neighbor_id, region_id]), region_id, neighbor_id, face_id),
                    )
        missing = np.flatnonzero(labels < 0)
        if missing.size:
            raise VSAInvariantError(
                f"priority flood did not cover {missing.size} faces; every connected component needs a seed"
            )
        return labels

    def _refit(self, labels: np.ndarray) -> list[Proxy]:
        return [
            self.fit_proxy(np.flatnonzero(labels == region_id))
            for region_id in range(len(self.proxies))
        ]

    def total_energy(
        self,
        labels: np.ndarray | None = None,
        proxies: Sequence[Proxy] | None = None,
    ) -> float:
        active_labels = self.labels if labels is None else labels
        active_proxies = self.proxies if proxies is None else list(proxies)
        errors = self.error_matrix(active_proxies)
        return float(errors[np.arange(len(active_labels)), active_labels].sum())

    def region_energies(
        self,
        labels: np.ndarray | None = None,
        proxies: Sequence[Proxy] | None = None,
    ) -> np.ndarray:
        active_labels = self.labels if labels is None else labels
        active_proxies = self.proxies if proxies is None else list(proxies)
        errors = self.error_matrix(active_proxies)
        result = np.zeros(len(active_proxies), dtype=np.float64)
        np.add.at(result, active_labels, errors[np.arange(len(active_labels)), active_labels])
        return result

    def initialize(self) -> None:
        if self.config.seed_method == "random":
            generator = np.random.default_rng(self.config.random_seed)
            component_seeds = [
                int(component[int(generator.integers(0, len(component)))])
                for component in self.face_components
            ]
            available = np.asarray(
                sorted(set(range(len(self.mesh.faces))) - set(component_seeds)),
                dtype=np.int64,
            )
            extra_count = self.config.proxy_count - len(component_seeds)
            extra = (
                generator.choice(available, size=extra_count, replace=False).astype(np.int64).tolist()
                if extra_count
                else []
            )
            self.seed_faces = component_seeds + [int(value) for value in extra]
            self.proxies = [self.face_proxy(face_id) for face_id in self.seed_faces]
            self.labels = self.flood(self.seed_faces, self.proxies)
        else:
            self._initialize_incremental_farthest()
        self.proxies = self._refit(self.labels)
        energy = self.total_energy()
        self.energy_curve = [
            {
                "iteration": 0,
                "stage": "initial_partition_and_refit",
                "total_energy": _round(energy),
                "accepted": True,
            }
        ]
        self.events.append(
            {
                "event": "initialized",
                "seed_method": self.config.seed_method,
                "random_seed": self.config.random_seed,
                "seed_faces": list(self.seed_faces),
            }
        )
        self.validate_partition()

    def _initialize_incremental_farthest(self) -> None:
        generator = np.random.default_rng(self.config.random_seed)
        seeds = [
            int(component[int(generator.integers(0, len(component)))])
            for component in self.face_components
        ]
        proxies = [self.face_proxy(face_id) for face_id in seeds]
        # Proxies are fixed face proxies throughout incremental insertion.  A
        # proxy's exact face-error column therefore never changes; retain it
        # instead of recomputing all historical columns after every insertion.
        # Flooding and the paper seed selection order remain identical.
        error_columns = np.empty(
            (len(self.mesh.faces), self.config.proxy_count), dtype=np.float64
        )
        error_columns[:, : len(proxies)] = self.error_matrix(proxies)
        labels = self.flood(
            seeds,
            proxies,
            precomputed_errors=error_columns[:, : len(proxies)],
        )
        insertions: list[dict[str, Any]] = []
        while len(proxies) < self.config.proxy_count:
            assigned_error = error_columns[
                np.arange(len(labels)), labels
            ]
            order = np.lexsort((np.arange(len(labels)), -assigned_error))
            new_seed = next(int(face_id) for face_id in order if int(face_id) not in set(seeds))
            insertions.append(
                {
                    "proxy_count_before": len(proxies),
                    "seed_face": new_seed,
                    "assigned_region": int(labels[new_seed]),
                    "face_error": _round(assigned_error[new_seed]),
                }
            )
            seeds.append(new_seed)
            new_proxy = self.face_proxy(new_seed)
            proxies.append(new_proxy)
            error_columns[:, len(proxies) - 1] = self.error_matrix([new_proxy])[:, 0]
            labels = self.flood(
                seeds,
                proxies,
                precomputed_errors=error_columns[:, : len(proxies)],
            )
        self.seed_faces = seeds
        self.proxies = proxies
        self.labels = labels
        self.events.append(
            {
                "event": "incremental_farthest_initialization",
                "insertions": insertions,
                "paper_note": "partition after each insertion; no proxy refit between insertions",
            }
        )

    def choose_region_seeds(
        self,
        labels: np.ndarray | None = None,
        proxies: Sequence[Proxy] | None = None,
    ) -> list[int]:
        active_labels = self.labels if labels is None else labels
        active_proxies = self.proxies if proxies is None else proxies
        seeds: list[int] = []
        for region_id, proxy in enumerate(active_proxies):
            face_ids = np.flatnonzero(active_labels == region_id)
            values = np.asarray([self.face_error(int(face_id), proxy) for face_id in face_ids])
            minimum = float(values.min())
            candidates = face_ids[np.flatnonzero(values <= minimum + self._energy_tolerance(minimum))]
            seeds.append(int(candidates.min()))
        return seeds

    def _energy_tolerance(self, energy: float) -> float:
        return max(
            self.config.energy_absolute_tolerance,
            abs(float(energy)) * self.config.energy_relative_tolerance,
        )

    def lloyd_step(self, iteration: int) -> bool:
        """Execute and retain one literal partition/refit step.

        The paper notes small oscillations for arbitrary surfaces.  An energy
        increase is evidence to record, not a reason to replace the candidate
        with the previous state.
        """

        previous_energy = self.total_energy()
        seeds = self.choose_region_seeds()
        candidate_labels = self.flood(seeds, self.proxies)
        candidate_proxies = [
            self.fit_proxy(np.flatnonzero(candidate_labels == region_id))
            for region_id in range(len(self.proxies))
        ]
        candidate_energy = self.total_energy(candidate_labels, candidate_proxies)
        tolerance = self._energy_tolerance(previous_energy)
        delta = float(candidate_energy - previous_energy)
        self.energy_curve.append(
            {
                "iteration": iteration,
                "stage": "lloyd_partition_then_refit",
                "total_energy": _round(candidate_energy),
                "previous_total_energy": _round(previous_energy),
                "signed_delta": _round(delta),
                "relative_delta": _round(delta / max(abs(previous_energy), EPSILON)),
                "tolerance": _round(tolerance, 16),
                "energy_increased": delta > tolerance,
                "retained_without_rollback": True,
            }
        )
        if delta > tolerance:
            self.events.append(
                {
                    "event": "lloyd_energy_increase_retained",
                    "iteration": iteration,
                    "previous_energy": _round(previous_energy),
                    "candidate_energy": _round(candidate_energy),
                    "signed_delta": _round(delta),
                    "tolerance": _round(tolerance, 16),
                }
            )
        self.labels = candidate_labels
        self.proxies = candidate_proxies
        self.seed_faces = seeds
        self.validate_partition()
        return True

    def region_adjacency(self, labels: np.ndarray | None = None) -> list[list[int]]:
        active = self.labels if labels is None else labels
        adjacent: set[tuple[int, int]] = set()
        for owners in self.edge_owners.values():
            if len(owners) != 2:
                continue
            left, right = (int(active[owners[0]]), int(active[owners[1]]))
            if left != right:
                adjacent.add((min(left, right), max(left, right)))
        return [[left, right] for left, right in sorted(adjacent)]

    def find_best_merge(self) -> dict[str, Any] | None:
        current = self.region_energies()
        best: dict[str, Any] | None = None
        for left, right in self.region_adjacency():
            ids = np.flatnonzero((self.labels == left) | (self.labels == right))
            merged = self.fit_proxy(ids)
            merged_error = sum(self.face_error(int(face_id), merged) for face_id in ids)
            increase = float(merged_error - current[left] - current[right])
            candidate = {
                "left": left,
                "right": right,
                "merged_proxy": merged,
                "merged_error": float(merged_error),
                "increase": increase,
            }
            if best is None or (increase, left, right) < (
                best["increase"],
                best["left"],
                best["right"],
            ):
                best = candidate
        return best

    def teleport_once(self, iteration: int) -> bool:
        if len(self.proxies) < 2:
            return False
        merge = self.find_best_merge()
        if merge is None:
            return False
        region_energy = self.region_energies()
        worst_region = int(np.argmax(region_energy))
        threshold = 0.5 * float(region_energy[worst_region])
        accepted = float(merge["increase"]) < threshold
        event = {
            "event": "region_teleportation_test",
            "iteration": iteration,
            "merge_regions": [merge["left"], merge["right"]],
            "merge_cost_increase": _round(merge["increase"]),
            "worst_region": worst_region,
            "worst_region_energy": _round(region_energy[worst_region]),
            "paper_half_worst_threshold": _round(threshold),
            "accepted": accepted,
        }
        if not accepted:
            self.events.append(event)
            return False

        old_energy = self.total_energy()
        left, right = int(merge["left"]), int(merge["right"])
        labels = self.labels.copy()
        labels[labels == right] = left
        labels[labels > right] -= 1
        proxies: list[Proxy] = []
        for region_id in range(len(self.proxies) - 1):
            proxies.append(self.fit_proxy(np.flatnonzero(labels == region_id)))
        base_seeds = self.choose_region_seeds(labels, proxies)
        post_merge_region_energy = self.region_energies(labels, proxies)
        insertion_region = None
        new_seed = None
        seed_set = set(base_seeds)
        for candidate_region in np.lexsort(
            (np.arange(len(proxies)), -post_merge_region_energy)
        ):
            candidate_region = int(candidate_region)
            insertion_faces = np.flatnonzero(labels == candidate_region)
            insertion_errors = np.asarray(
                [
                    self.face_error(int(face_id), proxies[candidate_region])
                    for face_id in insertion_faces
                ],
                dtype=np.float64,
            )
            insertion_order = np.lexsort((insertion_faces, -insertion_errors))
            new_seed = next(
                (
                    int(insertion_faces[index])
                    for index in insertion_order
                    if int(insertion_faces[index]) not in seed_set
                ),
                None,
            )
            if new_seed is not None:
                insertion_region = candidate_region
                break
        if new_seed is None:
            event["accepted"] = False
            event["executed"] = False
            event["execution_failure"] = "post-merge partition has no non-seed insertion face"
            event["state_was_never_committed"] = True
            self.events.append(event)
            return False
        base_seeds.append(new_seed)
        proxies.append(self.face_proxy(new_seed))
        candidate_labels = self.flood(base_seeds, proxies)
        candidate_proxies = [
            self.fit_proxy(np.flatnonzero(candidate_labels == region_id))
            for region_id in range(len(proxies))
        ]
        candidate_energy = self.total_energy(candidate_labels, candidate_proxies)
        self.labels = candidate_labels
        self.proxies = candidate_proxies
        self.seed_faces = base_seeds
        delta = float(candidate_energy - old_energy)
        tolerance = self._energy_tolerance(old_energy)
        event["insertion_region"] = insertion_region
        event["insertion_region_total_error"] = _round(
            post_merge_region_energy[insertion_region]
        )
        event["inserted_seed_face"] = new_seed
        event["total_energy_before"] = _round(old_energy)
        event["total_energy_after"] = _round(candidate_energy)
        event["signed_delta"] = _round(delta)
        event["energy_increased"] = delta > tolerance
        event["executed"] = True
        event["retained_without_rollback"] = True
        self.events.append(event)
        self.energy_curve.append(
            {
                "iteration": iteration,
                "stage": "paper_threshold_teleport",
                "total_energy": _round(candidate_energy),
                "previous_total_energy": _round(old_energy),
                "signed_delta": _round(delta),
                "relative_delta": _round(delta / max(abs(old_energy), EPSILON)),
                "tolerance": _round(tolerance, 16),
                "energy_increased": delta > tolerance,
                "retained_without_rollback": True,
            }
        )
        self.validate_partition()
        return True

    def validate_partition(self) -> dict[str, Any]:
        labels = np.asarray(self.labels, dtype=np.int64)
        unique, counts = np.unique(labels, return_counts=True)
        expected = np.arange(len(self.proxies), dtype=np.int64)
        coverage = len(labels) == len(self.mesh.faces) and np.all(labels >= 0)
        mutually_exclusive = labels.ndim == 1
        non_empty = np.array_equal(unique, expected) and np.all(counts > 0)
        connected: list[bool] = []
        for region_id in expected:
            members = set(int(value) for value in np.flatnonzero(labels == region_id))
            start = min(members)
            seen = {start}
            stack = [start]
            while stack:
                face_id = stack.pop()
                for neighbor in self.face_neighbors[face_id]:
                    neighbor_id = int(neighbor)
                    if neighbor_id in members and neighbor_id not in seen:
                        seen.add(neighbor_id)
                        stack.append(neighbor_id)
            connected.append(len(seen) == len(members))
        checks = {
            "face_count": len(labels),
            "region_count": len(self.proxies),
            "all_faces_covered": bool(coverage),
            "labels_mutually_exclusive": bool(mutually_exclusive),
            "all_regions_non_empty": bool(non_empty),
            "all_regions_connected": bool(all(connected)),
            "region_connectedness": connected,
        }
        if not all(
            checks[name]
            for name in (
                "all_faces_covered",
                "labels_mutually_exclusive",
                "all_regions_non_empty",
                "all_regions_connected",
            )
        ):
            raise VSAInvariantError(f"partition invariant failed: {checks}")
        return checks

    def run(self) -> VSAResult:
        self.initialize()
        for iteration in range(1, self.config.lloyd_iterations + 1):
            self.lloyd_step(iteration)
            if (
                self.config.teleport_interval
                and self.config.teleport_count
                and iteration % self.config.teleport_interval == 0
            ):
                for _ in range(self.config.teleport_count):
                    self.teleport_once(iteration)
        invariant_report = self.validate_partition()
        energies = [float(item["total_energy"]) for item in self.energy_curve]
        monotonic = all(
            current <= previous + self._energy_tolerance(previous)
            for previous, current in zip(energies, energies[1:])
        )
        invariant_report.update(
            {
                "energy_monotonic_non_increasing": monotonic,
                "lloyd_curve_length": len(self.energy_curve),
                "requested_lloyd_iterations": self.config.lloyd_iterations,
                "source_edge_owner_histogram": {
                    str(owner_count): sum(
                        1 for owners in self.edge_owners.values() if len(owners) == owner_count
                    )
                    for owner_count in sorted({len(value) for value in self.edge_owners.values()})
                },
            }
        )
        invariant_report["energy_increase_count"] = sum(
            bool(item.get("energy_increased")) for item in self.energy_curve
        )
        invariant_report["all_requested_lloyd_steps_executed"] = (
            sum(item["stage"] == "lloyd_partition_then_refit" for item in self.energy_curve)
            == self.config.lloyd_iterations
        )
        parameters = {
            "metric": self.config.metric,
            "proxy_count": self.config.proxy_count,
            "seed_method": self.config.seed_method,
            "random_seed": self.config.random_seed,
            "lloyd_iterations": self.config.lloyd_iterations,
            "teleport_interval": self.config.teleport_interval,
            "teleport_count": self.config.teleport_count,
            "source_connected_component_count": len(self.face_components),
            "disconnected_surface_seed_policy": "one fixed-RNG seed per component before remaining random/farthest seeds",
            "energy_relative_tolerance": self.config.energy_relative_tolerance,
            "energy_absolute_tolerance": self.config.energy_absolute_tolerance,
            "l2_face_error_formula": "A/6*(d1^2+d2^2+d3^2+d1*d2+d1*d3+d2*d3)",
            "l2_fit_formula": "triangle-area integrated centroid and covariance minimum eigenvector",
            "l21_face_error_formula": "A*||n_face-n_proxy||^2",
            "l21_fit_formula": "normalize(sum(A*n_face))",
            "flood_tie_break": ["distortion", "proxy_id", "face_id", "parent_face_id"],
            "energy_increase_policy": "retain_and_record_without_rollback",
            "teleport_insertion_policy": "highest_total_error_region_then_worst_face",
        }
        return VSAResult(
            labels=self.labels.copy(),
            proxies=list(self.proxies),
            seed_faces=list(self.seed_faces),
            energy_curve=list(self.energy_curve),
            events=list(self.events),
            invariants=invariant_report,
            parameters=parameters,
            region_adjacency=self.region_adjacency(),
        )


def result_to_dict(result: VSAResult, areas: np.ndarray | None = None) -> dict[str, Any]:
    labels = result.labels
    region_count = len(result.proxies)
    region_areas = None
    if areas is not None:
        region_areas = np.bincount(labels, weights=areas, minlength=region_count)
    value = {
        "schema_version": "1.0",
        "algorithm": "Cohen-Steiner_Alliez_Desbrun_2004_literal_partition",
        "parameters": result.parameters,
        "face_to_region": labels.tolist(),
        "seed_faces": result.seed_faces,
        "proxies": [
            {
                "region_id": region_id,
                "center": [_round(value) for value in proxy.center],
                "normal": [_round(value) for value in proxy.normal],
                "face_count": int(np.count_nonzero(labels == region_id)),
                "area": None if region_areas is None else _round(region_areas[region_id]),
            }
            for region_id, proxy in enumerate(result.proxies)
        ],
        "region_adjacency": result.region_adjacency,
        "energy_curve": result.energy_curve,
        "events": result.events,
        "invariants": result.invariants,
    }
    value["normalized_result_sha256"] = normalized_json_sha256(value)
    return value
